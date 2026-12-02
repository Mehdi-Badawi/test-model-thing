from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

import tmt.util.validation as validation
from tmt.model.blocks import Block, BwdOutput, Config, FieldNames, Fields, FwdOutput, GradTree

TAP_BUDGET = 24  # Wave 26 dense local window; the dilated block spends the same per-token attention budget

# name -> (lags, description). Every schedule has exactly `TAP_BUDGET` causal taps, lag 0 = the current token.
def _lags(*parts: range | tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for part in parts: out.extend(part)
    return tuple(out)

SCHEDULES: dict[str, tuple[int, ...]] = {
    'dense24': _lags(range(24)),  # identical receptive field to Wave 26 `CausalSWABlock(W=24)`
    'local12_stride8': _lags(range(12), range(12, 12 + 8 * 12, 8)),  # 0..11 + 12,20,...,100
    'local8_stride8': _lags(range(8), range(8, 8 + 8 * 16, 8)),  # 0..7 + 8,16,...,128 (stride-8 lattice)
    'local17_stride16': _lags(range(17), range(32, 129, 16)),  # 0..16 + 32,48,...,128 (stride-16 landmarks)
    'geometric': _lags(range(8), (8, 10, 12, 14, 17, 20, 24, 29, 35, 42, 51, 61, 73, 88, 106, 128)),  # log-spaced, not lattice-aligned
}

def validate_lags(lags: object, budget: int = TAP_BUDGET) -> tuple[int, ...]:
    validation.instance(lags, tuple, 'dswa_lags')
    checked = tuple(lags)  # type: ignore[arg-type]
    validation.require(len(checked) > 0, 'dswa_lags must be non-empty')
    for lag in checked: validation.instance(lag, int, 'dswa_lags entry')
    validation.require(len(checked) <= budget, f'dswa_lags has {len(checked)} taps, exceeding the per-token budget {budget}')
    validation.require(all(lag >= 0 for lag in checked), 'dswa_lags must be non-negative causal lags (no future tokens)')
    validation.require(len(set(checked)) == len(checked), 'dswa_lags must be distinct')
    validation.require(checked == tuple(sorted(checked)), 'dswa_lags must be sorted ascending')
    validation.require(checked[0] == 0, 'dswa_lags must include lag 0 (the current token)')
    return checked

def _option(config: Config, name: str, default: int) -> int:
    if name not in config: return default

    value = config[name]
    validation.instance(value, int, name)
    validation.positive(value, name)
    return value

class DilatedCausalSWABlock(Block):
    """Strictly causal bounded-tap attention over an explicit sparse set of lags (dilated / landmark SWA).

    Token `t` attends to at most `len(dswa_lags) <= 24` earlier-or-equal positions `t - lag`, so per-token
    attention FLOPs are `O(taps)` and independent of the reach `max(lag)`. The runtime cache is a right-aligned
    FIFO of the last `max(lag) + 2` residual vectors (the extra slot supplies the 2-tap causal key predecessor);
    only the gathered tap rows are projected. Mirrors `CausalSWABlock` (2-tap key, learned per-tap bias, residual
    FFN) so the only difference to the dense `W=24` block is *which* lags are attended.
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        lags = validate_lags(config['dswa_lags'] if 'dswa_lags' in config else SCHEDULES['dense24'])
        heads = _option(config, 'swa_heads', 2 if dim >= 8 else 1)
        head_dim = _option(config, 'swa_head_dim', max(1, min(8, dim // heads)))
        inner = heads * head_dim

        self.lags = lags
        self.num_taps = len(lags)
        self.max_lag = lags[-1]
        self.num_heads = heads
        self.head_dim = head_dim

        slots = self.max_lag + 2  # lag 0..max_lag plus the predecessor of the oldest tap
        self.window_x = mx.zeros((slots, dim))
        self.window_filled = mx.zeros((slots,))
        self.readout = mx.zeros((dim,))
        self.freezeall()

        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, inner, bias = False)
        self.k_proj = nn.Linear(dim, inner, bias = False)
        self.k_prev_proj = nn.Linear(dim, inner, bias = False)
        self.v_proj = nn.Linear(dim, inner, bias = False)
        self.out_proj = nn.Linear(inner, dim, bias = False)
        self.rel_bias = mx.zeros((heads, self.num_taps))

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
            validation.require(bool(mx.all(mx.isfinite(value)).item()), f'dswa field {name} must be finite')

        filled = fields['window_filled']
        validation.require(bool(mx.all((filled == 0.0) | (filled == 1.0)).item()), 'dswa field window_filled must contain only 0.0 or 1.0')
        if filled.shape[0] > 1:
            validation.require(bool(mx.all(filled[:-1] <= filled[1:]).item()), 'dswa field window_filled must be right-aligned monotonic')

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        cur_x = inputs['x']
        heads, head_dim, taps = self.num_heads, self.head_dim, self.num_taps
        slots = self.max_lag + 2

        buf_x = mx.concatenate([self.window_x[1:], cur_x[None, :]], axis = 0)
        buf_filled = mx.concatenate([self.window_filled[1:], mx.ones((1,), dtype = cur_x.dtype)], axis = 0)

        cur_idx = mx.array([slots - 1 - lag for lag in self.lags], dtype = mx.int32)  # attended rows
        prev_idx = cur_idx - 1  # their exact causal predecessors x_{j-1}

        tap_filled = buf_filled[cur_idx]
        normed_tap = self.norm(buf_x[cur_idx])
        normed_prev = self.norm(buf_x[prev_idx]) * buf_filled[prev_idx][:, None]
        normed_cur = normed_tap[0]  # lag 0 is the current token

        q = self.q_proj(normed_cur).reshape((heads, head_dim))
        k = (self.k_proj(normed_tap) + self.k_prev_proj(normed_prev)).reshape((taps, heads, head_dim))
        v = self.v_proj(normed_tap).reshape((taps, heads, head_dim))

        k_hwd = mx.transpose(k, (1, 0, 2))
        v_hwd = mx.transpose(v, (1, 0, 2))

        scale = 1.0 / math.sqrt(float(head_dim))
        scores = mx.sum(k_hwd * q[:, None, :], axis = -1) * scale + self.rel_bias

        masked_scores = mx.where(tap_filled[None, :] > 0.5, scores, mx.array(-1e9, dtype = scores.dtype))
        weights = mx.softmax(masked_scores, axis = -1) * tap_filled[None, :]
        weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)

        ctx = mx.sum(weights[:, :, None] * v_hwd, axis = 1).reshape((heads * head_dim,))
        readout = self.out_proj(ctx) + probe

        pred = cur_x + readout
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))

        return pred, {'window_x': buf_x, 'window_filled': buf_filled, 'readout': readout}, {'weights': weights}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return grads, {}, {}

def batched_forward(block: DilatedCausalSWABlock, x: mx.array) -> mx.array:
    """Vectorized causal forward over `(B, T, dim)`; equal to unrolling `DilatedCausalSWABlock.__call__` per token.

    Cost is `O(B * T * taps)`: each position gathers its `taps` source rows `t - lag`; no `T x T` score matrix exists.
    """

    bsz, seq_len = int(x.shape[0]), int(x.shape[1])
    heads, head_dim, taps = block.num_heads, block.head_dim, block.num_taps

    normed = block.norm(x)
    normed_prev = mx.concatenate([mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1)
    q = block.q_proj(normed).reshape((bsz, seq_len, heads, head_dim))
    k = (block.k_proj(normed) + block.k_prev_proj(normed_prev)).reshape((bsz, seq_len, heads, head_dim))
    v = block.v_proj(normed).reshape((bsz, seq_len, heads, head_dim))

    lags = mx.array(block.lags, dtype = mx.int32)
    pos = mx.arange(seq_len, dtype = mx.int32)
    src = pos[:, None] - lags[None, :]  # (T, taps) source position of each tap
    valid = (src >= 0).astype(x.dtype)  # (T, taps)
    src = mx.maximum(src, 0)

    k_g = k[:, src]  # (B, T, taps, H, D)
    v_g = v[:, src]

    scale = 1.0 / math.sqrt(float(head_dim))
    scores = mx.sum(q[:, :, None, :, :] * k_g, axis = -1) * scale  # (B, T, taps, H)
    scores = scores + mx.transpose(block.rel_bias)[None, None, :, :]  # (taps, H)

    mask = valid[None, :, :, None]
    masked = mx.where(mask > 0.5, scores, mx.array(-1e9, dtype = scores.dtype))
    weights = mx.softmax(masked, axis = 2) * mask
    weights = weights / mx.maximum(mx.sum(weights, axis = 2, keepdims = True), 1e-12)

    ctx = mx.sum(weights[..., None] * v_g, axis = 2).reshape((bsz, seq_len, heads * head_dim))
    pred = x + block.out_proj(ctx)
    return pred + block.silu(block.ffn(block.ffn_norm(pred)))

def estimate_block_params(config: Config) -> int:
    """Same trainable count as the dense `swa` block with `swa_window = len(dswa_lags)`."""

    dim = int(config['dim'])
    taps = len(validate_lags(config['dswa_lags'] if 'dswa_lags' in config else SCHEDULES['dense24']))
    heads = _option(config, 'swa_heads', 2 if dim >= 8 else 1)
    head_dim = _option(config, 'swa_head_dim', max(1, min(8, dim // heads)))
    inner = heads * head_dim
    return dim * dim + (5 * inner + 4) * dim + heads * taps

def _register() -> None:
    from tmt.model.blocks import BLOCKS
    BLOCKS['dilated_swa'] = DilatedCausalSWABlock

_register()
