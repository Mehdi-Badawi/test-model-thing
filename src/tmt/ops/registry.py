from __future__ import annotations

from typing import Any, Literal

import mlx.core as mx

import tmt.util.validation as validation
from tmt.ops.compiled import COMPILED_CHUNKED_BACKEND
from tmt.ops.generic import GENERIC_MLX_BACKEND
from tmt.ops.protocol import BackendOps, UnsupportedOpError

DEFAULT_BACKEND_NAME: str = 'generic_mlx'

_REGISTRY: dict[str, BackendOps] = {
    GENERIC_MLX_BACKEND.name: GENERIC_MLX_BACKEND,
    COMPILED_CHUNKED_BACKEND.name: COMPILED_CHUNKED_BACKEND,
}

_BUILTIN_NAMES: frozenset[str] = frozenset(_REGISTRY.keys())


def _validate_backend(backend: Any) -> None:
    validation.require(
        isinstance(backend, BackendOps),
        'backend must implement BackendOps protocol (name, supports, trace_scan, causal_swa_attention, batched_lm_head)',
    )


def register_backend(name: str, backend: BackendOps, *, overwrite: bool = False) -> None:
    """Dynamically register an operator backend plugin under `name`."""

    validation.instance(name, str, 'backend name')
    validation.require(bool(name.strip()), 'backend name must be non-empty')
    _validate_backend(backend)
    if not overwrite:
        validation.require(name not in _REGISTRY, f"ops backend '{name}' is already registered")
    _REGISTRY[name] = backend


def unregister_backend(name: str) -> BackendOps:
    """Remove a non-builtin registered backend plugin."""

    validation.instance(name, str, 'backend name')
    validation.require(name not in _BUILTIN_NAMES, f"cannot unregister built-in ops backend '{name}'")
    validation.key_exists(name, _REGISTRY)
    return _REGISTRY.pop(name)


def list_backends() -> tuple[str, ...]:
    """Return sorted registered backend names."""

    return tuple(sorted(_REGISTRY.keys()))


def has_backend(name: str) -> bool:
    return isinstance(name, str) and name in _REGISTRY


def resolve_backend(
    backend: str | BackendOps | None = None,
    *,
    fallback: bool = True,
) -> tuple[BackendOps, bool, str | None]:
    """Resolve `backend` name or instance with optional graceful fallback to `generic_mlx`."""

    if backend is None:
        return _REGISTRY[DEFAULT_BACKEND_NAME], False, None

    if isinstance(backend, str):
        found = _REGISTRY.get(backend)
        if found is not None:
            return found, False, None
        if fallback:
            return _REGISTRY[DEFAULT_BACKEND_NAME], True, f"unknown backend '{backend}'"
        raise validation.ValidationError(
            f"unknown ops backend '{backend}', valid backends: {validation.format_iterable(sorted(_REGISTRY))}"
        )

    _validate_backend(backend)
    return backend, False, None


def get_backend(name: str | None = None, *, fallback: bool = True) -> BackendOps:
    """Fetch a registered ops backend by name (defaulting or falling back to `generic_mlx`)."""

    resolved, _, _ = resolve_backend(name, fallback = fallback)
    return resolved


def dispatch_trace_scan(
    backend: str | BackendOps | None,
    inputs: mx.array,
    decay: mx.array,
    *,
    init_state: mx.array | None = None,
    mode: Literal['tmt0', 'gdn'] = 'tmt0',
    key: mx.array | None = None,
    query: mx.array | None = None,
    beta: mx.array | None = None,
) -> mx.array:
    """Dispatch `trace_scan` to `backend` with explicit fallback to `generic_mlx`."""

    ops = backend if not isinstance(backend, str) and backend is not None else get_backend(backend)
    if ops is GENERIC_MLX_BACKEND:
        return GENERIC_MLX_BACKEND.trace_scan(
            inputs, decay, init_state = init_state, mode = mode, key = key, query = query, beta = beta,
        )

    if not ops.supports('trace_scan', mode = mode, shape = inputs.shape, dtype = inputs.dtype):
        return GENERIC_MLX_BACKEND.trace_scan(
            inputs, decay, init_state = init_state, mode = mode, key = key, query = query, beta = beta,
        )

    try:
        return ops.trace_scan(
            inputs, decay, init_state = init_state, mode = mode, key = key, query = query, beta = beta,
        )
    except (NotImplementedError, UnsupportedOpError):
        return GENERIC_MLX_BACKEND.trace_scan(
            inputs, decay, init_state = init_state, mode = mode, key = key, query = query, beta = beta,
        )


def dispatch_causal_swa_attention(
    backend: str | BackendOps | None,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel_bias: mx.array,
    *,
    window: int,
    valid_mask: mx.array | None = None,
) -> mx.array:
    """Dispatch `causal_swa_attention` to `backend` with explicit fallback to `generic_mlx`."""

    ops = backend if not isinstance(backend, str) and backend is not None else get_backend(backend)
    if ops is GENERIC_MLX_BACKEND:
        return GENERIC_MLX_BACKEND.causal_swa_attention(
            q, k, v, rel_bias, window = window, valid_mask = valid_mask,
        )

    if not ops.supports(
        'causal_swa_attention',
        shape = q.shape,
        dtype = q.dtype,
        window = window,
        has_valid_mask = (valid_mask is not None),
    ):
        return GENERIC_MLX_BACKEND.causal_swa_attention(
            q, k, v, rel_bias, window = window, valid_mask = valid_mask,
        )

    try:
        return ops.causal_swa_attention(
            q, k, v, rel_bias, window = window, valid_mask = valid_mask,
        )
    except (NotImplementedError, UnsupportedOpError):
        return GENERIC_MLX_BACKEND.causal_swa_attention(
            q, k, v, rel_bias, window = window, valid_mask = valid_mask,
        )


def dispatch_batched_lm_head(
    backend: str | BackendOps | None,
    x: mx.array,
    weight: mx.array,
    bias: mx.array | None = None,
) -> mx.array:
    """Dispatch `batched_lm_head` to `backend` with explicit fallback to `generic_mlx`."""

    ops = backend if not isinstance(backend, str) and backend is not None else get_backend(backend)
    if ops is GENERIC_MLX_BACKEND:
        return GENERIC_MLX_BACKEND.batched_lm_head(x, weight, bias = bias)

    if not ops.supports('batched_lm_head', shape = x.shape, dtype = x.dtype):
        return GENERIC_MLX_BACKEND.batched_lm_head(x, weight, bias = bias)

    try:
        return ops.batched_lm_head(x, weight, bias = bias)
    except (NotImplementedError, UnsupportedOpError):
        return GENERIC_MLX_BACKEND.batched_lm_head(x, weight, bias = bias)
