from __future__ import annotations

from tmt.ops.compiled import COMPILED_CHUNKED_BACKEND, CompiledChunkedBackend
from tmt.ops.forward import forward_batched_logits_direct, forward_batched_logits_ops
from tmt.ops.generic import (
    GENERIC_MLX_BACKEND,
    GenericMLXBackend,
    generic_batched_lm_head,
    generic_causal_swa_attention,
    generic_trace_scan_gdn,
    generic_trace_scan_tmt0,
)
from tmt.ops.protocol import BackendOps, DeviceInfo, UnsupportedOpError, probe_device
from tmt.ops.registry import (
    DEFAULT_BACKEND_NAME,
    dispatch_batched_lm_head,
    dispatch_causal_swa_attention,
    dispatch_salience_kv_attention,
    dispatch_salience_kv_step,
    dispatch_trace_scan,
    get_backend,
    get_dispatch_stats,
    has_backend,
    list_backends,
    register_backend,
    reset_dispatch_stats,
    resolve_backend,
    unregister_backend,
)

__all__ = [
    'BackendOps',
    'COMPILED_CHUNKED_BACKEND',
    'CompiledChunkedBackend',
    'DEFAULT_BACKEND_NAME',
    'DeviceInfo',
    'GENERIC_MLX_BACKEND',
    'GenericMLXBackend',
    'UnsupportedOpError',
    'dispatch_batched_lm_head',
    'dispatch_causal_swa_attention',
    'dispatch_salience_kv_attention',
    'dispatch_salience_kv_step',
    'dispatch_trace_scan',
    'forward_batched_logits_direct',
    'forward_batched_logits_ops',
    'generic_batched_lm_head',
    'generic_causal_swa_attention',
    'generic_trace_scan_gdn',
    'generic_trace_scan_tmt0',
    'get_backend',
    'get_dispatch_stats',
    'has_backend',
    'list_backends',
    'probe_device',
    'register_backend',
    'reset_dispatch_stats',
    'resolve_backend',
    'unregister_backend',
]
