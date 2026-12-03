from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

import tmt.util.validation as validation
from tmt.model.blocks import Block, BwdOutput, Config, FieldNames, Fields, FwdOutput, GradTree
from tmt.ops.protocol import BackendOps
from tmt.ops.registry import dispatch_salience_kv_attention, dispatch_salience_kv_step
from tmt.ops.salience import SalienceStep

LOCAL_WINDOW = 24  # dense local causal window (identical receptive field to Wave 26 `CausalSWABlock(W=24)`)
MAX_SLOTS = 16  # bounded memory bank: at most 16 (k, v) slots, so at most 24 + 16 = 40 attended keys per step
DEFAULT_STRIDE = 8

# `Config` values are never strings, so the bank variant is int-coded in `kv_mode`
MODE_SALIENCE = 1  # online top-M of strictly-past tokens ranked by a learned scalar salience; gate-weighted attention
MODE_SLOT = 2  # M soft-addressed recurrent KV slots written with `alpha_t = softmax(W_slot k_t) * sigmoid(w_gate k_t)`
MODE_STRIDE = 3  # non-content-addressed control: latest M tokens at positions `j % stride == 0`
MODES: dict[str, int] = {'salience': MODE_SALIENCE, 'slot': MODE_SLOT, 'stride': MODE_STRIDE}

NEG = -1e9
WRITE_CAP = 1.0 - 1e-6  # keeps `log(1 - alpha)` finite in both the step and the closed-form batched slot recurrence
MASS_EPS = 1e-6
STEP_FIELDS = ('window_x', 'window_filled', 'step_count', 'bank_k', 'bank_v', 'bank_s', 'bank_pos', 'bank_filled')

def _option(config: Config, name: str, default: int) -> int:
    if name not in config: return default

    value = config[name]
    validation.instance(value, int, name)
    validation.positive(value, name)
    return value

def block_options(config: Config) -> dict[str, int]:
    dim = int(config['dim'])
    heads = _option(config, 'swa_heads', 2 if dim >= 8 else 1)
    head_dim = _option(config, 'swa_head_dim', max(1, min(8, dim // heads)))
    window = _option(config, 'swa_window', LOCAL_WINDOW)
    slots = _option(config, 'kv_slots', MAX_SLOTS)
    mode = _option(config, 'kv_mode', MODE_SALIENCE)
    stride = _option(config, 'kv_stride', DEFAULT_STRIDE)

    validation.require(slots <= MAX_SLOTS, f'kv_slots {slots} exceeds the memory bank bound {MAX_SLOTS}')
    validation.require(window + slots <= LOCAL_WINDOW + MAX_SLOTS, f'window + slots {window + slots} exceeds the 40-key budget')
    validation.require(mode in MODES.values(), f'unknown kv_mode {mode}')
    return {'dim': dim, 'heads': heads, 'head_dim': head_dim, 'inner': heads * head_dim, 'window': window, 'slots': slots, 'mode': mode, 'stride': stride}

def estimate_block_params(config: Config) -> int:
    """Dense `swa` count plus the variant's memory parameters (salience scorer / slot writer / per-rank stride bias)."""

    o = block_options(config)
    dim, heads, inner = o['dim'], o['heads'], o['inner']
    total = dim * dim + (5 * inner + 4) * dim + heads * o['window']
    if o['mode'] == MODE_SALIENCE: return total + 2 * dim + 1 + heads
    if o['mode'] == MODE_SLOT: return total + inner * o['slots'] + o['slots'] + inner + 1 + heads
    return total + heads * o['slots']

def log_sigmoid(x: mx.array) -> mx.array: return -mx.logaddexp(mx.zeros_like(x), -x)

def slot_write(addr_logits: mx.array, gate_logit: mx.array) -> mx.array:
    """`alpha_t = softmax(W_slot k_t) * sigmoid(w_gate k_t)` over the last (slot) axis, capped strictly below 1."""

    return mx.minimum(mx.softmax(addr_logits, axis = -1) * mx.sigmoid(gate_logit), WRITE_CAP)

class SalienceKVSWABlock(Block):
    """Dense local causal SWA (`W = 24`) plus a bounded causal write-gated KV memory bank (`M <= 16` slots).

    Token `t` attends jointly over the `W` local taps `t - lag, lag in [0, W)` and the `M` bank slots, so at most
    `W + M <= 40` keys per step and `O(T * (W + M))` attention. A token is *offered* to the bank only once it has fallen
    out of the local window (the lag `W - 1` row at step `t`, usable from step `t + 1`), so the bank only ever holds
    tokens of lag `>= W`: strictly past, disjoint from the window, and independent of any future token.

    `kv_mode` selects how the bank is maintained: `salience` keeps the exact online top-`M` of offered tokens ranked by a
    learned scalar salience (ties: older wins) and weights attention to a slot by `sigmoid(salience)`; `slot` keeps `M`
    soft-addressed recurrent slots `slot_m <- (1 - alpha_m) slot_m + alpha_m (k, v)`; `stride` is the non-content-addressed
    control (latest `M` tokens at absolute positions `j % stride == 0`).
    """

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        o = block_options(config)
        dim, heads, head_dim, inner = o['dim'], o['heads'], o['head_dim'], o['inner']
        self.window = o['window']
        self.slots = o['slots']
        self.mode = o['mode']
        self.stride = o['stride']
        self.num_heads = heads
        self.head_dim = head_dim
        self._step_spec = SalienceStep(self.mode, self.stride, self.window, self.slots, heads, head_dim)
        self._fixed_buffer = config.get('kv_fixed_buffer', False)
        validation.instance(self._fixed_buffer, bool, 'kv_fixed_buffer')
        self._ops_backend = config.get('ops_backend')
        object.__setattr__(self, '_projected_window', None)
        slots = self.slots

        # frozen runtime state: right-aligned window FIFO + bank + absolute position counter
        self.window_x = mx.zeros((self.window + 1, dim))
        self.window_filled = mx.zeros((self.window + 1,))
        self.readout = mx.zeros((dim,))
        self.step_count = mx.zeros((1,))
        self.bank_k = mx.zeros((slots, inner))
        self.bank_v = mx.zeros((slots, inner))
        self.bank_s = mx.zeros((slots,))  # salience logit (salience) / written mass (slot) / unused (stride)
        self.bank_pos = mx.zeros((slots,))
        self.bank_filled = mx.zeros((slots,))
        self.freezeall()

        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, inner, bias = False)
        self.k_proj = nn.Linear(dim, inner, bias = False)
        self.k_prev_proj = nn.Linear(dim, inner, bias = False)
        self.v_proj = nn.Linear(dim, inner, bias = False)
        self.out_proj = nn.Linear(inner, dim, bias = False)
        self.rel_bias = mx.zeros((heads, self.window))

        if self.mode == MODE_SALIENCE:
            self.sal_cur = nn.Linear(dim, 1, bias = True)
            self.sal_prev = nn.Linear(dim, 1, bias = False)
            self.mem_bias = mx.zeros((heads,))
        elif self.mode == MODE_SLOT:
            self.addr = nn.Linear(inner, slots, bias = True)
            self.write_gate = nn.Linear(inner, 1, bias = True)
            self.mem_bias = mx.zeros((heads,))
        else:
            self.mem_bias = mx.zeros((heads, slots))  # indexed by recency rank (slot `M - 1` is the newest)

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()

    @property
    def statefields(self) -> FieldNames:
        return ('window_x', 'window_filled', 'readout', 'step_count', 'bank_k', 'bank_v', 'bank_s', 'bank_pos', 'bank_filled')

    @property
    def tracefields(self) -> FieldNames: return ()

    def probe(self) -> mx.array: return mx.zeros_like(self.readout)

    def features(self, x: mx.array) -> mx.array: return self.readout

    def validate(self, names: FieldNames, fields: Fields, strict: bool = True, *, batch_size: int | None = None):
        # The fixed step has a static scalar schema. Check it directly in the hot
        # path, with the standard validator supplying diagnostics on mismatch.
        if names == self.statefields and self.fixed_backend is not None and self.schema is not None:
            if batch_size in (None, 1) and fields.keys() == self.schema.keys() and all(
                isinstance(fields[name], mx.array) and (fields[name].shape, fields[name].dtype) == (shape, dtype)
                for name, (shape, dtype) in self.schema.items()
            ):
                return
        super().validate(names, fields, strict, batch_size=batch_size)

    def validate_runtime(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        for name, value in fields.items():
            validation.require(bool(mx.all(mx.isfinite(value)).item()), f'salience_kv field {name} must be finite')

        for name in ('window_filled', 'bank_filled'):
            filled = fields[name]
            validation.require(bool(mx.all((filled == 0.0) | (filled == 1.0)).item()), f'salience_kv field {name} must contain only 0.0 or 1.0')
        filled = fields['window_filled']
        if filled.shape[0] > 1:
            validation.require(bool(mx.all(filled[:-1] <= filled[1:]).item()), 'salience_kv field window_filled must be right-aligned monotonic')
        if self.mode == MODE_STRIDE:
            bank = fields['bank_filled']
            if bank.shape[0] > 1:
                validation.require(bool(mx.all(bank[:-1] <= bank[1:]).item()), 'salience_kv field bank_filled must be right-aligned monotonic')

    def salience(self, normed: mx.array, normed_prev: mx.array) -> mx.array:
        return (self.sal_cur(normed) + self.sal_prev(normed_prev))[..., 0]

    def memory_terms(self, bank_s: mx.array, bank_filled: mx.array) -> tuple[mx.array, mx.array]:
        """Per-slot additive attention logit `(H, M)` and validity mask `(M,)` for the current bank state."""

        if self.mode == MODE_SALIENCE: return self.mem_bias[:, None] + log_sigmoid(bank_s)[None, :], bank_filled
        if self.mode == MODE_SLOT:
            mask = (bank_s > 0.0).astype(bank_s.dtype)
            return self.mem_bias[:, None] + mx.log(bank_s + MASS_EPS)[None, :], mask
        return self.mem_bias, bank_filled

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        if self.fixed_backend is not None:
            return self.fixed_step(inputs['x'], probe, self.fields_for_step())

        cur_x = inputs['x']
        window, slots, heads, head_dim = self.window, self.slots, self.num_heads, self.head_dim

        buf_x = mx.concatenate([self.window_x[1:], cur_x[None, :]], axis = 0)
        buf_filled = mx.concatenate([self.window_filled[1:], mx.ones((1,), dtype = cur_x.dtype)], axis = 0)

        rows = mx.array([window - lag for lag in range(window)], dtype = mx.int32)  # tap `lag` lives at buffer row `W - lag`
        prev_rows = rows - 1  # exact causal predecessors x_{j-1}

        tap_filled = buf_filled[rows]
        normed_tap = self.norm(buf_x[rows])
        normed_prev = self.norm(buf_x[prev_rows]) * buf_filled[prev_rows][:, None]

        q = self.q_proj(normed_tap[0]).reshape((heads, head_dim))
        k_flat = self.k_proj(normed_tap) + self.k_prev_proj(normed_prev)  # (W, inner)
        v_flat = self.v_proj(normed_tap)
        k_hwd = mx.transpose(k_flat.reshape((window, heads, head_dim)), (1, 0, 2))
        v_hwd = mx.transpose(v_flat.reshape((window, heads, head_dim)), (1, 0, 2))

        scale = 1.0 / math.sqrt(float(head_dim))
        local_scores = mx.sum(k_hwd * q[:, None, :], axis = -1) * scale + self.rel_bias

        mem_k = mx.transpose(self.bank_k.reshape((slots, heads, head_dim)), (1, 0, 2))
        mem_v = mx.transpose(self.bank_v.reshape((slots, heads, head_dim)), (1, 0, 2))
        mem_extra, mem_mask = self.memory_terms(self.bank_s, self.bank_filled)
        mem_scores = mx.sum(mem_k * q[:, None, :], axis = -1) * scale + mem_extra

        scores = mx.concatenate([local_scores, mem_scores], axis = -1)  # (H, W + M)
        mask = mx.concatenate([tap_filled, mem_mask], axis = 0)
        masked = mx.where(mask[None, :] > 0.5, scores, mx.array(NEG, dtype = scores.dtype))
        weights = mx.softmax(masked, axis = -1) * mask[None, :]
        weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)

        ctx = mx.sum(weights[:, :window, None] * v_hwd, axis = 1) + mx.sum(weights[:, window:, None] * mem_v, axis = 1)
        readout = self.out_proj(ctx.reshape((heads * head_dim,))) + probe

        pred = cur_x + readout
        pred = pred + self.silu(self.ffn(self.ffn_norm(pred)))

        bank = self.update_bank(
            k_flat[window - 1], v_flat[window - 1], normed_tap[window - 1], normed_prev[window - 1], tap_filled[window - 1],
        )
        state = {
            'window_x': buf_x, 'window_filled': buf_filled, 'readout': readout, 'step_count': self.step_count + 1.0, **bank,
        }
        return pred, state, {'weights': weights}

    @property
    def fixed_backend(self) -> str | BackendOps | None:
        backend = self._ops_backend
        if self._fixed_buffer or getattr(backend, 'name', backend) == 'compiled_chunked':
            return backend if backend is not None else 'generic_mlx'
        return None

    def fields_for_step(self) -> Fields:
        return {name: getattr(self, name) for name in STEP_FIELDS}

    def _step_params(self) -> tuple[mx.array, ...]:
        params = (
            self.norm.weight, self.norm.bias, self.q_proj.weight, self.k_proj.weight,
            self.k_prev_proj.weight, self.v_proj.weight, self.out_proj.weight, self.rel_bias,
            self.mem_bias, self.ffn_norm.weight, self.ffn_norm.bias, self.ffn.weight,
        )
        if self.mode == MODE_SALIENCE:
            params += (self.sal_cur.weight, self.sal_cur.bias, self.sal_prev.weight)
        elif self.mode == MODE_SLOT:
            params += (self.addr.weight, self.addr.bias, self.write_gate.weight, self.write_gate.bias)
        return params

    def _fixed_transition(
        self, x: mx.array, probe: mx.array, state: Fields, params: tuple[mx.array, ...],
        projected: tuple[mx.array, ...] | None = None,
    ) -> tuple[FwdOutput, tuple[mx.array, ...]]:
        pred, next_state, readout, weights, projected = dispatch_salience_kv_step(
            self.fixed_backend, self._step_spec, x, probe, tuple(state[name] for name in STEP_FIELDS), params, projected,
        )
        return (pred, {**dict(zip(STEP_FIELDS, next_state)), 'readout': readout}, {'weights': weights}), projected

    def fixed_step(self, x: mx.array, probe: mx.array, state: Fields) -> FwdOutput:
        """Consume scalar or (B, dim) inputs with matching fixed-capacity state fields."""
        output, _ = self._fixed_transition(x, probe, state, self._step_params())
        return output

    def commit_frozen_step(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        """Reuse frozen projections while the runtime window and weights have the same owners."""
        params = self._step_params()
        cache = self._projected_window
        projected = ()
        if cache is not None:
            cached_x, cached_filled, cached_params, cached_projections = cache
            if cached_x is self.window_x and cached_filled is self.window_filled and all(
                a is b for a, b in zip(cached_params, params)
            ):
                projected = cached_projections
        output, projected = self._fixed_transition(inputs['x'], probe, self.fields_for_step(), params, projected)
        pred, state, _ = output
        validation.array_match(pred, inputs['enc'], 'model block output x')
        self.commit(state, {})
        object.__setattr__(self, '_projected_window', (
            self.window_x, self.window_filled, params, tuple(mx.stop_gradient(a) for a in projected),
        ))
        return output

    def update_bank(self, cand_k: mx.array, cand_v: mx.array, cand_normed: mx.array, cand_prev: mx.array, cand_filled: mx.array) -> Fields:
        """Offer the token that just left the local window (lag `W - 1`, absolute position `step_count - (W - 1)`)."""

        slots = self.slots
        cand_pos = self.step_count[0] - float(self.window - 1)
        bank_k, bank_v, bank_s, bank_pos, bank_filled = self.bank_k, self.bank_v, self.bank_s, self.bank_pos, self.bank_filled

        if self.mode == MODE_SLOT:
            alpha = slot_write(self.addr(cand_k), self.write_gate(cand_k)) * cand_filled  # (M,) * (1,)
            keep = (1.0 - alpha)[:, None]
            bank_k = keep * bank_k + alpha[:, None] * cand_k[None, :]
            bank_v = keep * bank_v + alpha[:, None] * cand_v[None, :]
            bank_s = (1.0 - alpha) * bank_s + alpha
        elif self.mode == MODE_STRIDE:
            on_lattice = mx.remainder(cand_pos, float(self.stride)) == 0.0
            write = (cand_filled > 0.5) & on_lattice
            bank_k = mx.where(write, mx.concatenate([bank_k[1:], cand_k[None, :]], axis = 0), bank_k)
            bank_v = mx.where(write, mx.concatenate([bank_v[1:], cand_v[None, :]], axis = 0), bank_v)
            bank_pos = mx.where(write, mx.concatenate([bank_pos[1:], cand_pos[None]], axis = 0), bank_pos)
            bank_filled = mx.where(write, mx.concatenate([bank_filled[1:], mx.ones((1,), dtype = bank_filled.dtype)], axis = 0), bank_filled)
        else:
            cand_s = self.salience(cand_normed, cand_prev)
            has_empty = mx.min(bank_filled) < 0.5
            first_empty = mx.argmax(1.0 - bank_filled)
            min_s = mx.min(mx.where(bank_filled > 0.5, bank_s, mx.array(float('inf'), dtype = bank_s.dtype)))
            ties = (bank_filled > 0.5) & (bank_s == min_s)
            victim = mx.argmax(mx.where(ties, bank_pos, mx.array(-1.0, dtype = bank_pos.dtype)))  # lowest priority = lowest s, newest
            target = mx.where(has_empty, first_empty, victim)
            beats_min = mx.where(has_empty, mx.array(True), cand_s > min_s)
            hot = (mx.arange(slots, dtype = mx.int32) == target) & beats_min & (cand_filled > 0.5)

            bank_k = mx.where(hot[:, None], cand_k[None, :], bank_k)
            bank_v = mx.where(hot[:, None], cand_v[None, :], bank_v)
            bank_s = mx.where(hot, cand_s, bank_s)
            bank_pos = mx.where(hot, cand_pos, bank_pos)
            bank_filled = mx.where(hot, mx.array(1.0, dtype = bank_filled.dtype), bank_filled)

        return {'bank_k': bank_k, 'bank_v': bank_v, 'bank_s': bank_s, 'bank_pos': bank_pos, 'bank_filled': bank_filled}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return grads, {}, {}

# Batched causal forward (training + frozen probe evaluation); equals unrolling `SalienceKVSWABlock.__call__` per token

def _gather_tokens(values: mx.array, index: mx.array) -> mx.array:
    """`values (B, T, F)`, `index (B, T, M)` int32 in `[0, T)` -> `(B, T, M, F)`."""

    bsz, seq_len, slots = (int(n) for n in index.shape)
    flat = mx.take_along_axis(values, index.reshape((bsz, seq_len * slots, 1)), axis = 1)
    return flat.reshape((bsz, seq_len, slots, int(values.shape[-1])))

def salience_selection(score: mx.array, window: int, slots: int) -> tuple[mx.array, mx.array]:
    """Exact online top-`slots` bank of every step, from per-token scores `(B, T)`.

    Position `t` may hold token `j` iff `j <= t - window` and fewer than `slots` tokens `i <= t - window` outrank it
    (`s_i > s_j`, ties won by the older token). Returns `(index (B, T, M), valid (B, T, M))`. The scalar rank counts cost
    `O(T^2)` per sequence; the attention itself only ever touches the `M` gathered rows per step.
    """

    bsz, seq_len = int(score.shape[0]), int(score.shape[1])
    pos = mx.arange(seq_len, dtype = mx.int32)

    s_i, s_j = score[:, :, None], score[:, None, :]
    beats = ((s_i > s_j) | ((s_i == s_j) & (pos[:, None] < pos[None, :])[None, :, :])).astype(mx.float32)  # [b, i, j]: i outranks j
    ranked = mx.cumsum(beats, axis = 1)  # [b, u, j]: tokens i <= u that outrank j

    if seq_len > window:
        ahead = mx.concatenate([mx.full((bsz, window, seq_len), float(slots)), ranked[:, :seq_len - window, :]], axis = 1)  # row t reads u = t - W
    else: ahead = mx.full((bsz, seq_len, seq_len), float(slots))
    eligible = pos[None, :] <= (pos[:, None] - window)  # (T_t, T_j)
    selected = (eligible[None, :, :] & (ahead < float(slots))).astype(mx.float32)

    width = max(seq_len, slots)
    if width > seq_len: selected = mx.concatenate([selected, mx.zeros((bsz, seq_len, width - seq_len))], axis = -1)
    index = mx.argpartition(-selected, kth = slots - 1, axis = -1)[..., :slots]
    valid = mx.take_along_axis(selected, index, axis = -1) > 0.5
    return mx.minimum(index, seq_len - 1).astype(mx.int32), valid

def stride_selection(seq_len: int, window: int, slots: int, stride: int) -> tuple[mx.array, mx.array]:
    """Latest `slots` multiples of `stride` that are `<= t - window`; ring order oldest -> newest. `(T, M)` each."""

    pos = mx.arange(seq_len, dtype = mx.int32)
    reach = pos - window
    newest = mx.floor_divide(reach, stride)  # floor division: negative while the bank is still empty
    rank = mx.arange(slots - 1, -1, -1, dtype = mx.int32)  # slot m is `slots - 1 - m` lattice steps behind the newest
    lattice = newest[:, None] - rank[None, :]
    valid = (reach[:, None] >= 0) & (lattice >= 0)
    return mx.maximum(lattice * stride, 0).astype(mx.int32), valid

def slot_bank(block: SalienceKVSWABlock, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Closed form of the soft-addressed slot recurrence, delayed by `W`: `(B, T, M, inner)` keys/values, `(B, T, M)` mass.

    `alpha_{j,m}` depends only on token `j`, so `bank_m(u) = sum_{j <= u} alpha_{jm} prod_{i in (j, u]} (1 - alpha_{im}) kv_j`.
    """

    bsz, seq_len = int(k.shape[0]), int(k.shape[1])
    window, slots, inner = block.window, block.slots, int(k.shape[-1])
    alpha = slot_write(block.addr(k), block.write_gate(k))  # (B, T, M)
    decay = mx.cumsum(mx.log(1.0 - alpha), axis = 1)
    decay = mx.transpose(decay, (0, 2, 1))  # (B, M, T)
    alpha_m = mx.transpose(alpha, (0, 2, 1))

    pos = mx.arange(seq_len, dtype = mx.int32)
    lower = (pos[:, None] >= pos[None, :])[None, None, :, :]  # row u sums tokens j <= u
    gap = mx.where(lower, decay[:, :, :, None] - decay[:, :, None, :], mx.array(NEG, dtype = decay.dtype))
    kernel = alpha_m[:, :, None, :] * mx.exp(gap)  # (B, M, T_u, T_j)

    bank_k = mx.matmul(kernel, k[:, None, :, :])  # (B, M, T, inner)
    bank_v = mx.matmul(kernel, v[:, None, :, :])
    mass = mx.sum(kernel, axis = -1)  # (B, M, T)

    def delayed(arr: mx.array) -> mx.array:
        if seq_len <= window: return mx.zeros_like(arr)
        pad = mx.zeros((*arr.shape[:2], window, *arr.shape[3:]), dtype = arr.dtype)
        return mx.concatenate([pad, arr[:, :, :seq_len - window]], axis = 2)

    return (
        mx.transpose(delayed(bank_k), (0, 2, 1, 3)),
        mx.transpose(delayed(bank_v), (0, 2, 1, 3)),
        mx.transpose(delayed(mass), (0, 2, 1)),
    )

def batched_forward(block: SalienceKVSWABlock, x: mx.array, *, backend: str | BackendOps | None = None) -> mx.array:
    """Vectorized causal forward over `(B, T, dim)`; equal to unrolling `SalienceKVSWABlock.__call__` per token."""

    bsz, seq_len = int(x.shape[0]), int(x.shape[1])
    window, slots, heads, head_dim = block.window, block.slots, block.num_heads, block.head_dim

    normed = block.norm(x)
    normed_prev = mx.concatenate([mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1)
    q = block.q_proj(normed).reshape((bsz, seq_len, heads, head_dim))
    k_flat = block.k_proj(normed) + block.k_prev_proj(normed_prev)  # (B, T, inner)
    v_flat = block.v_proj(normed)

    # local window: gather lags 0..W-1 (O(T * W))
    lags = mx.arange(window, dtype = mx.int32)
    pos = mx.arange(seq_len, dtype = mx.int32)
    src = pos[:, None] - lags[None, :]
    local_valid = (src >= 0).astype(x.dtype)
    src = mx.maximum(src, 0)
    k_local = k_flat.reshape((bsz, seq_len, heads, head_dim))[:, src]  # (B, T, W, H, D)
    v_local = v_flat.reshape((bsz, seq_len, heads, head_dim))[:, src]

    # bank: gather at most M rows per step (O(T * M))
    if block.mode == MODE_SLOT:
        mem_k_flat, mem_v_flat, mass = slot_bank(block, k_flat, v_flat)
        mem_valid = (mass > 0.0).astype(x.dtype)  # (B, T, M)
        mem_extra = block.mem_bias[None, None, None, :] + mx.log(mass + MASS_EPS)[..., None]  # (B, T, M, H)
    elif block.mode == MODE_STRIDE:
        index, valid = stride_selection(seq_len, window, slots, block.stride)
        mem_k_flat = k_flat[:, index]  # (B, T, M, inner)
        mem_v_flat = v_flat[:, index]
        mem_valid = mx.broadcast_to(valid.astype(x.dtype)[None], (bsz, seq_len, slots))
        mem_extra = mx.transpose(block.mem_bias)[None, None, :, :]  # (1, 1, M, H)
    else:
        score = block.salience(normed, normed_prev)  # (B, T)
        index, valid = salience_selection(mx.stop_gradient(score), window, slots)
        mem_k_flat, mem_v_flat = _gather_tokens(k_flat, index), _gather_tokens(v_flat, index)
        gate = mx.take_along_axis(score, index.reshape((bsz, seq_len * slots)), axis = 1).reshape((bsz, seq_len, slots))
        mem_valid = valid.astype(x.dtype)
        mem_extra = block.mem_bias[None, None, None, :] + log_sigmoid(gate)[..., None]

    mem_k = mem_k_flat.reshape((bsz, seq_len, slots, heads, head_dim))
    mem_v = mem_v_flat.reshape((bsz, seq_len, slots, heads, head_dim))
    local_valid = mx.broadcast_to(local_valid[None], (bsz, seq_len, window))
    rel_bias = block.rel_bias.T[None, None, :, :]
    selected = backend if backend is not None else block.fixed_backend
    if selected is not None:
        ctx = dispatch_salience_kv_attention(
            selected, q, k_local, v_local, rel_bias, local_valid, mem_k, mem_v, mem_extra, mem_valid,
        )
        pred = x + block.out_proj(ctx)
        return pred + block.silu(block.ffn(block.ffn_norm(pred)))

    scale = 1.0 / math.sqrt(float(head_dim))
    local_scores = mx.sum(q[:, :, None, :, :] * k_local, axis = -1) * scale + rel_bias
    mem_scores = mx.sum(q[:, :, None, :, :] * mem_k, axis = -1) * scale + mem_extra  # (B, T, M, H)

    scores = mx.concatenate([local_scores, mem_scores], axis = 2)  # (B, T, W + M, H)
    mask = mx.concatenate([local_valid, mem_valid], axis = 2)[..., None]
    masked = mx.where(mask > 0.5, scores, mx.array(NEG, dtype = scores.dtype))
    weights = mx.softmax(masked, axis = 2) * mask
    weights = weights / mx.maximum(mx.sum(weights, axis = 2, keepdims = True), 1e-12)

    values = mx.concatenate([v_local, mem_v], axis = 2)  # (B, T, W + M, H, D)
    ctx = mx.sum(weights[..., None] * values, axis = 2).reshape((bsz, seq_len, heads * head_dim))
    pred = x + block.out_proj(ctx)
    return pred + block.silu(block.ffn(block.ffn_norm(pred)))

def _register() -> None:
    from tmt.model.blocks import BLOCKS
    BLOCKS['salience_kv'] = SalienceKVSWABlock

_register()
