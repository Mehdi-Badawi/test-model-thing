from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn

import tmt.model.blocks as blocks
import tmt.model.model as model_mod
import tmt.model.modern_blocks as modern_blocks
import tmt.util.validation as validation


ARMS: tuple[str, ...] = (
    'tmt0',
    'tmt0_multiscale',
    'complex_diag_trace',
    'complex_rtrl_2x2',
    'gdn',
)

_PHASE_SCALE = 1.0
_ALPHA_EPS = 1e-6


def halflives_logspace(spread: float, count: int) -> mx.array:
    """Return log-spaced half-lives in [1.0, spread]."""
    spread = float(spread)
    validation.positive(spread, 'spread')
    validation.positive(count, 'count')
    if count == 1:
        return mx.array([math.sqrt(spread)], dtype=mx.float32)
    return mx.exp(mx.linspace(0.0, math.log(spread), count))


def learned_halflives(decay_logit: mx.array) -> dict[str, float]:
    """Compute min, median, max learned half-lives from decay logits."""
    rho = mx.sigmoid(decay_logit).reshape((-1,))
    mx.eval(rho)
    vals = [min(max(float(v), 1e-7), 1.0 - 1e-7) for v in rho.tolist()]
    hls = sorted(-math.log(2.0) / math.log(v) for v in vals)
    n = len(hls)
    median = hls[n // 2] if n % 2 == 1 else 0.5 * (hls[n // 2 - 1] + hls[n // 2])
    return {'min': hls[0], 'median': median, 'max': hls[-1]}


class ComplexRTRLBlock(blocks.Block):
    """2D rotational/complex multi-timescale recurrent block with online RTRL traces.

    Supports two trace modes:
    - 'exact_2x2': Exact persistent 2x2 structured online RTRL eligibility traces.
    - 'diag': Diagonal/local trace only (omits 2x2 off-diagonal rotation & phase/decay cross-coupling).
    """

    def __init__(self, config: blocks.Config, aux: blocks.Config) -> None:
        super().__init__(config, aux)

        dim = int(config['dim'])
        validation.positive(dim, 'dim')
        validation.require(dim % 2 == 0, f'ComplexRTRLBlock requires even dim, got {dim}')
        pairs = dim // 2

        spread = float(config.get('spread', 64.0))
        trace_mode = str(config.get('trace_mode', 'exact_2x2'))
        validation.require(trace_mode in ('exact_2x2', 'diag'), f'Invalid trace_mode: {trace_mode!r}')
        self.trace_mode = trace_mode
        self.pairs = pairs

        # Trainable recurrence & gating parameters
        halflives = halflives_logspace(spread, pairs)
        self.decay_logit = modern_blocks._retention_logit(halflives)
        self.theta_base = mx.linspace(0.1, math.pi / 2.0, pairs) if pairs > 1 else mx.array([0.4], dtype=mx.float32)
        self.w_g = mx.zeros((dim,), dtype=mx.float32)
        self.b_g = mx.zeros((dim,), dtype=mx.float32)
        self.w_theta = mx.zeros((pairs,), dtype=mx.float32)
        self.b_theta = mx.zeros((pairs,), dtype=mx.float32)

        # Frozen state and eligibility traces
        self.states = mx.zeros((pairs, 2), dtype=mx.float32)
        self.decaytrace = mx.zeros((pairs, 2), dtype=mx.float32)
        self.thetabasetrace = mx.zeros((pairs, 2), dtype=mx.float32)
        self.wthetatrace = mx.zeros((pairs, 2), dtype=mx.float32)
        self.bthetatrace = mx.zeros((pairs, 2), dtype=mx.float32)
        self.wgtrace = mx.zeros((pairs, 2, 2), dtype=mx.float32)
        self.bgtrace = mx.zeros((pairs, 2, 2), dtype=mx.float32)
        self.embedids = mx.zeros((0,), dtype=mx.int32)
        self.embedrows = mx.zeros((0, pairs, 2, 2), dtype=mx.float32)

        self._slots: dict[int, int] = {}
        self._pending: int | None = None

        self.freezeall()

        # Readout modules (matched to TMT0Block)
        self.norm = nn.LayerNorm(dim)
        self.weights = nn.Linear(dim, dim, bias=False)
        self.silu = nn.SiLU()

    @property
    def statefields(self) -> blocks.FieldNames:
        return ('states',)

    @property
    def tracefields(self) -> blocks.FieldNames:
        return (
            'decaytrace',
            'thetabasetrace',
            'wthetatrace',
            'bthetatrace',
            'wgtrace',
            'bgtrace',
            'embedids',
            'embedrows',
        )

    @property
    def dynamicfields(self) -> blocks.FieldNames:
        return ('embedids', 'embedrows')

    def probe(self) -> mx.array:
        return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array:
        return self.states.reshape((-1,))

    def __call__(self, inputs: blocks.Fields, probe: mx.array) -> blocks.FwdOutput:
        enc = inputs['enc']
        u = enc.reshape((self.pairs, 2))

        rho = mx.sigmoid(self.decay_logit)
        alpha = mx.sqrt(mx.maximum(1.0 - rho * rho, _ALPHA_EPS))

        wg = self.w_g.reshape((self.pairs, 2))
        bg = self.b_g.reshape((self.pairs, 2))
        g = mx.sigmoid(wg * u + bg)
        v = g * u

        m = 0.5 * (u[:, 0] + u[:, 1])
        pre_theta = self.w_theta * m + self.b_theta
        tanh_theta = mx.tanh(pre_theta)
        theta = self.theta_base + _PHASE_SCALE * tanh_theta

        c = mx.cos(theta)
        s = mx.sin(theta)
        prev = self.states
        rot_prev = mx.stack([c * prev[:, 0] - s * prev[:, 1], s * prev[:, 0] + c * prev[:, 1]], axis=-1)

        next_state = rho[:, None] * rot_prev + alpha[:, None] * v + probe
        flat_state = next_state.reshape((-1,))
        pred = inputs['x'] + self.silu(self.weights(self.norm(flat_state)))

        aux = {
            'u': u,
            'rho': rho,
            'alpha': alpha,
            'g': g,
            'v': v,
            'm': m,
            'tanh_theta': tanh_theta,
            'c': c,
            's': s,
            'rot_prev': rot_prev,
        }
        return pred, {'states': next_state}, aux

    def grads(self, output: blocks.FwdOutput, grads: blocks.GradTree, probegrad: mx.array) -> blocks.BwdOutput:
        token = int(output[0].item())
        aux = output[2]

        u = mx.stop_gradient(aux['u'])
        rho = mx.stop_gradient(aux['rho'])
        alpha = mx.stop_gradient(aux['alpha'])
        g = mx.stop_gradient(aux['g'])
        v = mx.stop_gradient(aux['v'])
        m = mx.stop_gradient(aux['m'])
        tanh_theta = mx.stop_gradient(aux['tanh_theta'])
        c = mx.stop_gradient(aux['c'])
        s = mx.stop_gradient(aux['s'])
        rot_prev = mx.stop_gradient(aux['rot_prev'])
        prev = mx.stop_gradient(self.states)

        if self.trace_mode == 'exact_2x2':
            def rot_vec(v_in: mx.array) -> mx.array:
                return rho[:, None] * mx.stack(
                    [c * v_in[:, 0] - s * v_in[:, 1], s * v_in[:, 0] + c * v_in[:, 1]], axis=-1
                )

            def rot_mat(m_in: mx.array) -> mx.array:
                return rho[:, None, None] * mx.stack(
                    [c[:, None] * m_in[:, 0, :] - s[:, None] * m_in[:, 1, :],
                     s[:, None] * m_in[:, 0, :] + c[:, None] * m_in[:, 1, :]],
                    axis=-2,
                )

            def rot_mat_batch(m_in: mx.array) -> mx.array:
                return rho[None, :, None, None] * mx.stack(
                    [c[None, :, None] * m_in[:, :, 0, :] - s[None, :, None] * m_in[:, :, 1, :],
                     s[None, :, None] * m_in[:, :, 0, :] + c[None, :, None] * m_in[:, :, 1, :]],
                    axis=-2,
                )

            drot_dtheta = mx.stack([-s * prev[:, 0] - c * prev[:, 1], c * prev[:, 0] - s * prev[:, 1]], axis=-1)
        else:
            rc = rho * c

            def rot_vec(v_in: mx.array) -> mx.array:
                return rc[:, None] * v_in

            def rot_mat(m_in: mx.array) -> mx.array:
                return rc[:, None, None] * m_in

            def rot_mat_batch(m_in: mx.array) -> mx.array:
                return rc[None, :, None, None] * m_in

            drot_dtheta = mx.stack([-s * prev[:, 0], -s * prev[:, 1]], axis=-1)

        # 1. decay_logit trace: shape (P, 2)
        sig_slope = rho * (1.0 - rho)
        dalpha_dlogit = -(rho * rho * (1.0 - rho)) / alpha
        instant_decay = sig_slope[:, None] * rot_prev + dalpha_dlogit[:, None] * v
        decaytrace = rot_vec(self.decaytrace) + instant_decay
        grads['decay_logit'] = mx.sum(probegrad * decaytrace, axis=-1)

        # 2. theta_base, w_theta, b_theta traces: shape (P, 2)
        ds_dtheta = rho[:, None] * drot_dtheta
        sech2 = _PHASE_SCALE * (1.0 - tanh_theta * tanh_theta)

        thetabasetrace = rot_vec(self.thetabasetrace) + ds_dtheta
        wthetatrace = rot_vec(self.wthetatrace) + ds_dtheta * (sech2 * m)[:, None]
        bthetatrace = rot_vec(self.bthetatrace) + ds_dtheta * sech2[:, None]

        grads['theta_base'] = mx.sum(probegrad * thetabasetrace, axis=-1)
        grads['w_theta'] = mx.sum(probegrad * wthetatrace, axis=-1)
        grads['b_theta'] = mx.sum(probegrad * bthetatrace, axis=-1)

        # 3. w_g, b_g 2x2 traces: shape (P, 2, 2)
        g_slope = g * (1.0 - g)
        dv_dwg = g_slope * (u * u)
        dv_dbg = g_slope * u
        eye2 = mx.eye(2)[None, :, :]
        instant_wg = (alpha[:, None] * dv_dwg)[:, :, None] * eye2
        instant_bg = (alpha[:, None] * dv_dbg)[:, :, None] * eye2

        wgtrace = rot_mat(self.wgtrace) + instant_wg
        bgtrace = rot_mat(self.bgtrace) + instant_bg

        grads['w_g'] = mx.sum(probegrad[:, :, None] * wgtrace, axis=1).reshape((-1,))
        grads['b_g'] = mx.sum(probegrad[:, :, None] * bgtrace, axis=1).reshape((-1,))

        # 4. Sparse 2x2 pair input Jacobian trace for encoder embeddings
        decayed = rot_mat_batch(self.embedrows)
        enc_rows = mx.sum(probegrad[None, :, :, None] * decayed, axis=2).reshape((decayed.shape[0], self.pairs * 2))

        wg = mx.stop_gradient(self.w_g).reshape((self.pairs, 2))
        dv_du = g + g_slope * wg * u
        jac_u = (alpha[:, None] * dv_du)[:, :, None] * eye2
        if self.trace_mode == 'exact_2x2':
            dtheta_du = (0.5 * mx.stop_gradient(self.w_theta) * sech2)[:, None]
            jac_u = jac_u + ds_dtheta[:, :, None] * dtheta_du[:, None, :]

        slot = self._slots.get(token)
        if slot is None:
            ids = mx.concatenate([self.embedids, mx.array([token], dtype=mx.int32)])
            rows = mx.concatenate([decayed, jac_u[None, :, :, :]], axis=0)
        else:
            ids = self.embedids
            rows = decayed.at[slot].add(jac_u)

        self._pending = token
        traces = {
            'decaytrace': decaytrace,
            'thetabasetrace': thetabasetrace,
            'wthetatrace': wthetatrace,
            'bthetatrace': bthetatrace,
            'wgtrace': wgtrace,
            'bgtrace': bgtrace,
            'embedids': ids,
            'embedrows': rows,
        }
        return grads, traces, {'encoder_ids': self.embedids, 'encoder_rows': enc_rows}

    def commit(self, states: blocks.Fields, traces: blocks.Fields) -> None:
        super().commit(states, traces)
        if traces:
            token, self._pending = self._pending, None
            if token is not None and token not in self._slots:
                self._slots[token] = len(self._slots)
            validation.require(
                len(self._slots) == self.embedids.shape[0] == self.embedrows.shape[0],
                'complex_rtrl embedding trace rows and token slots are out of sync',
            )

    def reset(self) -> None:
        super().reset()
        self._slots = {}
        self._pending = None

    def validate_runtime(self, fields: blocks.Fields) -> None:
        modern_blocks._validate_runtime(self, fields, 'complex_rtrl')
        ids, rows = fields['embedids'], fields['embedrows']
        validation.require(ids.shape[0] == rows.shape[0], 'complex_rtrl embedding trace ids and rows differ in length')
        values = ids.tolist()
        validation.require(len(set(values)) == len(values), 'complex_rtrl embedding trace ids are not unique')
        validation.require(
            all(0 <= value < self.aux['vocab'] for value in values),
            'complex_rtrl embedding trace id outside vocabulary',
        )

    def restore(self, fields: blocks.Fields) -> None:
        self.validate(self.fields(), fields)
        self.validate_runtime(fields)
        super().restore(fields)
        self._slots = {value: index for index, value in enumerate(self.embedids.tolist())}
        self._pending = None


blocks.BLOCKS['complex_rtrl_2x2'] = ComplexRTRLBlock
blocks.BLOCKS['complex_diag_trace'] = ComplexRTRLBlock


def arm_config(
    arm: str,
    *,
    dim: int = 32,
    layers: int = 1,
    lr: float = 1e-3,
    lr_steps: int = 2000,
    spread: int = 64,
) -> blocks.Config:
    """Return matched-parameter Model config for any of the 5 Issue #10 ablation arms."""
    validation.require(arm in ARMS, f'Unknown arm: {arm!r}')
    base: blocks.Config = {
        'dim': dim,
        'layers': layers,
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': (0, lr_steps, lr),
    }
    if arm == 'tmt0':
        return {**base, 'block': 'tmt0', 'spread': 4}
    if arm == 'tmt0_multiscale':
        return {**base, 'block': 'tmt0', 'spread': int(spread)}
    if arm == 'complex_diag_trace':
        return {**base, 'block': 'complex_diag_trace', 'spread': int(spread), 'trace_mode': 'diag'}
    if arm == 'complex_rtrl_2x2':
        return {**base, 'block': 'complex_rtrl_2x2', 'spread': int(spread), 'trace_mode': 'exact_2x2'}
    # gdn: rank=2, heads=1 keeps parameter count within <= 2% of tmt0 at dim=32
    return {**base, 'block': 'gdn', 'spread': int(spread), 'rank': 2, 'heads': 1}


def build_arm_model(arm: str, **kwargs: Any) -> model_mod.Model:
    """Instantiate a Model for the requested ablation arm."""
    return model_mod.Model(arm_config(arm, **kwargs))
