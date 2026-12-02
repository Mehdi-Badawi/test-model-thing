from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn

import tmt.util.validation as validation
from tmt.model.blocks import Block, BwdOutput, Config, FieldNames, Fields, FwdOutput, GradTree

HYBRID_ARMS: dict[str, tuple[str, ...]] = {
    'tmt0': ('tmt0', 'tmt0', 'tmt0', 'tmt0'),
    'gdn': ('gdn', 'gdn', 'gdn', 'gdn'),
    'cms': ('cms', 'cms', 'cms', 'cms'),
    'tmt0x3+swa': ('tmt0', 'tmt0', 'tmt0', 'swa'),
    'gdnx3+swa': ('gdn', 'gdn', 'gdn', 'swa'),
    'cmsx3+swa': ('cms', 'cms', 'cms', 'swa'),
}

ARM_ORDER: tuple[str, ...] = (
    'tmt0',
    'gdn',
    'cms',
    'tmt0x3+swa',
    'gdnx3+swa',
    'cmsx3+swa',
)

def _option(config: Config, name: str, default: int) -> int:
    if name not in config: return default

    value = config[name]
    validation.instance(value, int, name)
    validation.positive(value, name)
    return value

class CausalSWABlock(Block):
    """Causal sliding-window multi-head self-attention block with residual FFN.

    Maintains a fixed-size right-aligned FIFO cache `window_x` of the most
    recent `swa_window` residual-stream vectors `inputs['x']` and a binary
    right-aligned validity mask `window_filled`. Only tokens at steps `<= t`
    ever enter the window, guaranteeing strict future-token causality.
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        window = _option(config, 'swa_window', 32)
        heads = _option(config, 'swa_heads', 2 if dim >= 8 else 1)
        head_dim = _option(config, 'swa_head_dim', max(1, min(8, dim // heads)))
        inner = heads * head_dim

        self.window_size = window
        self.num_heads = heads
        self.head_dim = head_dim

        # Frozen runtime state buffers (right-aligned FIFO window of size W + 1:
        # slots [1:] are the W attended positions; slots [:-1] are their exact
        # causal predecessors x_{j-1} for the 2-tap causal key projection)
        self.window_x = mx.zeros((window + 1, dim))
        self.window_filled = mx.zeros((window + 1,))
        self.readout = mx.zeros((dim,))
        self.freezeall()

        # Trainable attention + causal 2-tap key shift + relative bias + residual FFN
        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, inner, bias = False)
        self.k_proj = nn.Linear(dim, inner, bias = False)
        self.k_prev_proj = nn.Linear(dim, inner, bias = False)
        self.v_proj = nn.Linear(dim, inner, bias = False)
        self.out_proj = nn.Linear(inner, dim, bias = False)
        self.rel_bias = mx.zeros((heads, window))

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()

    @property
    def statefields(self) -> FieldNames: return ('window_x', 'window_filled', 'readout')

    @property
    def tracefields(self) -> FieldNames: return ()

    def probe(self) -> mx.array: return mx.zeros_like(self.readout)

    def features(self, x: mx.array) -> mx.array: return self.readout

    def validate_runtime(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        for name, value in fields.items():
            validation.require(
                bool(mx.all(mx.isfinite(value)).item()),
                f'swa field {name} must be finite'
            )

        filled = fields['window_filled']
        is_binary = mx.all((filled == 0.0) | (filled == 1.0))
        validation.require(bool(is_binary.item()), 'swa field window_filled must contain only 0.0 or 1.0')

        if filled.shape[0] > 1:
            monotonic = mx.all(filled[:-1] <= filled[1:])
            validation.require(bool(monotonic.item()), 'swa field window_filled must be right-aligned monotonic')

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        cur_x = inputs['x']
        window = self.window_size
        heads = self.num_heads
        head_dim = self.head_dim

        buf_x = mx.concatenate([self.window_x[1:], cur_x[None, :]], axis = 0)
        buf_filled = mx.concatenate([self.window_filled[1:], mx.ones((1,), dtype = cur_x.dtype)], axis = 0)

        normed_buf = self.norm(buf_x)
        normed_win = normed_buf[1:]
        normed_prev = normed_buf[:-1] * buf_filled[:-1, None]
        win_filled = buf_filled[1:]
        normed_cur = normed_win[-1]

        q = self.q_proj(normed_cur).reshape((heads, head_dim))
        k = (self.k_proj(normed_win) + self.k_prev_proj(normed_prev)).reshape((window, heads, head_dim))
        v = self.v_proj(normed_win).reshape((window, heads, head_dim))

        k_hwd = mx.transpose(k, (1, 0, 2))
        v_hwd = mx.transpose(v, (1, 0, 2))

        scale = 1.0 / math.sqrt(float(head_dim))
        scores = mx.sum(k_hwd * q[:, None, :], axis = -1) * scale + self.rel_bias

        # Strictly mask unfilled slots so padding positions contribute exact 0.0
        masked_scores = mx.where(win_filled[None, :] > 0.5, scores, mx.array(-1e9, dtype = scores.dtype))
        weights = mx.softmax(masked_scores, axis = -1) * win_filled[None, :]
        weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)

        ctx = mx.sum(weights[:, :, None] * v_hwd, axis = 1).reshape((heads * head_dim,))
        readout = self.out_proj(ctx) + probe

        pred = cur_x + readout
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))

        return pred, {
            'window_x': buf_x,
            'window_filled': buf_filled,
            'readout': readout,
        }, {'weights': weights}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return grads, {}, {}

def validate_block_stack(config: Config, registry: dict[str, object] | None = None) -> tuple[str, ...]:
    if registry is None:
        from tmt.model.blocks import BLOCKS
        registry = BLOCKS

    if 'block_stack' not in config:
        name = config['block']
        validation.key_exists(name, registry)
        return tuple(name for _ in range(int(config['layers'])))

    raw = config['block_stack']
    validation.instance(raw, tuple, 'config key \'block_stack\'')
    validation.require(
        len(raw) == int(config['layers']),
        f'block_stack length ({len(raw)}) must match layers ({config["layers"]})'
    )
    for name in raw:
        validation.key_exists(name, registry)
    return raw

def estimate_block_params(kind: str, config: Config) -> int:
    dim = int(config['dim'])
    if kind == 'tmt0':
        return dim * dim + 3 * dim
    if kind == 'gdn':
        heads = _option(config, 'heads', 1)
        rank = _option(config, 'rank', 1 if dim < 8 else 4)
        inner = heads * rank
        return dim * dim + (4 * inner + heads + 4) * dim + 2 * heads
    if kind == 'cms':
        rank = _option(config, 'rank', 1 if dim < 8 else 4)
        return dim * dim + (6 * rank + 7) * dim + 6
    if kind == 'swa':
        window = _option(config, 'swa_window', 32)
        heads = _option(config, 'swa_heads', 2 if dim >= 8 else 1)
        head_dim = _option(config, 'swa_head_dim', max(1, min(8, dim // heads)))
        inner = heads * head_dim
        return dim * dim + (5 * inner + 4) * dim + heads * window
    raise validation.ValidationError(f'unknown block kind {kind!r}')

def estimate_stack_params(config: Config, vocab: int = 257) -> int:
    dim = int(config['dim'])
    stack = validate_block_stack(config)
    tied = bool(config.get('tie_weights', False))
    if not tied:
        enc_dec = 2 * vocab * dim + vocab
    else:
        mode = str(config.get('tied_head_mode', 'plain'))
        if mode == 'plain':
            head = 0
        elif mode == 'rmsnorm_scale':
            head = dim + vocab
        elif mode == 'lowrank_proj':
            rank = int(config.get('tied_head_rank', 4))
            head = 2 * dim * rank + vocab
        elif mode == 'grad_decoupled':
            rank = int(config.get('tied_head_rank', 0))
            head = vocab + 2 * dim * rank
        elif mode == 'partial_vocab':
            validation.require(
                'untied_vocab_prefix' in config,
                "tied_head_mode 'partial_vocab' requires config key 'untied_vocab_prefix'",
            )
            prefix_k = int(config['untied_vocab_prefix'])
            rank = int(config.get('tied_head_rank', 0))
            # Untied prefix output rows plus an optional residual adapter.
            # The shared tail is the embedding slice and is not added again.
            head = prefix_k * dim + 2 * dim * rank
        else:
            raise validation.ValidationError(f'unknown tied_head_mode {mode!r}')
        enc_dec = vocab * dim + head
    return enc_dec + sum(estimate_block_params(kind, config) for kind in stack)

def build_matched_stack_configs(
    *,
    base_dim: int = 56,
    spread: int = 32,
    loss: str = 'ceonly',
    lr: tuple[int, int, float] = (1, 1000, 3e-3),
    temp: float = 0.75,
    gdn_heads: int = 2,
    gdn_rank: int = 4,
    cms_rank: int = 4,
    swa_window: int = 48,
    swa_heads: int = 2,
    swa_head_dim: int = 8,
    vocab: int = 257,
    max_spread: float = 0.05,
) -> dict[str, Config]:
    """Build parameter-matched configs for all 6 Wave 25 arms within `max_spread`."""

    validation.positive(base_dim, 'base_dim')
    validation.positive(spread, 'spread')
    validation.positive(swa_window, 'swa_window')
    validation.positive(max_spread, 'max_spread')

    ref_config: Config = {
        'dim': base_dim,
        'layers': 4,
        'spread': spread,
        'block': 'tmt0',
        'block_stack': HYBRID_ARMS['tmt0'],
        'loss': loss,
        'temp': temp,
        'lr': lr,
    }
    target_params = estimate_stack_params(ref_config, vocab = vocab)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}

    for arm in ARM_ORDER:
        stack = HYBRID_ARMS[arm]
        best_cfg: Config | None = None
        best_count = 0
        best_err = float('inf')

        low = max(8, base_dim - 24)
        high = base_dim + 24
        for candidate_dim in range(low, high + 1):
            cfg: Config = {
                'dim': candidate_dim,
                'layers': len(stack),
                'spread': spread,
                'block': stack[0],
                'block_stack': stack,
                'loss': loss,
                'temp': temp,
                'lr': lr,
            }
            if 'gdn' in stack:
                cfg['heads'] = gdn_heads
                cfg['rank'] = gdn_rank
            if 'cms' in stack:
                cfg['rank'] = cms_rank
            if 'swa' in stack:
                cfg['swa_window'] = swa_window
                cfg['swa_heads'] = swa_heads
                cfg['swa_head_dim'] = swa_head_dim

            count = estimate_stack_params(cfg, vocab = vocab)
            err = abs(count - target_params)
            if err < best_err:
                best_err = err
                best_cfg = cfg
                best_count = count

        assert best_cfg is not None
        configs[arm] = best_cfg
        counts[arm] = best_count

    min_count = min(counts.values())
    max_count = max(counts.values())
    spread_ratio = (max_count - min_count) / float(min_count)
    validation.require(
        spread_ratio <= max_spread,
        f'parameter spread {spread_ratio:.4f} exceeds max_spread {max_spread:.4f}: {counts}'
    )
    return configs

def build_stack_model(config: Config, model_seed: int = 11, merges: Any = None):
    from tmt.model.model import Model
    from tmt.runtime.checkpoint import preserve_seed, seed, validate_config

    validate_config(config)
    with preserve_seed():
        seed(model_seed)
        return Model(config, merges)

def _register() -> None:
    from tmt.model.blocks import BLOCKS
    BLOCKS['swa'] = CausalSWABlock

_register()
