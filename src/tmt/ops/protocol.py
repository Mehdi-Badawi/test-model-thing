from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import mlx.core as mx


class UnsupportedOpError(RuntimeError):
    """Raised by an ops backend when a shape, dtype, or device is unsupported."""


@dataclass(frozen = True)
class DeviceInfo:
    """Snapshot of the active MLX runtime device and backend capabilities."""

    device_type: str
    device_index: int
    mlx_version: str
    metal_available: bool
    cuda_available: bool
    compile_available: bool
    platform_machine: str
    cpu_count: int


def probe_device() -> DeviceInfo:
    """Probe the active MLX device and runtime backend capabilities."""

    dev = mx.default_device()
    dev_type = str(getattr(dev, 'type', 'cpu')).split('.')[-1].lower()
    dev_index = int(getattr(dev, 'index', 0))

    metal_mod = getattr(mx, 'metal', None)
    metal_avail = bool(metal_mod is not None and hasattr(metal_mod, 'is_available') and metal_mod.is_available())

    cuda_mod = getattr(mx, 'cuda', None)
    cuda_avail = bool(cuda_mod is not None and hasattr(cuda_mod, 'is_available') and cuda_mod.is_available())

    compile_avail = callable(getattr(mx, 'compile', None))
    return DeviceInfo(
        device_type = dev_type,
        device_index = dev_index,
        mlx_version = str(getattr(mx, '__version__', 'unknown')),
        metal_available = metal_avail,
        cuda_available = cuda_avail,
        compile_available = compile_avail,
        platform_machine = platform.machine(),
        cpu_count = int(os.cpu_count() or 1),
    )


@runtime_checkable
class BackendOps(Protocol):
    """Hardware-agnostic operator interface for TMT's core hot kernels."""

    name: str

    def supports(self, op_name: str, **meta: Any) -> bool:
        """Return True if this backend supports executing `op_name` for `meta`."""
        ...

    def trace_scan(
        self,
        inputs: mx.array,
        decay: mx.array,
        *,
        init_state: mx.array | None = None,
        mode: Literal['tmt0', 'gdn'] = 'tmt0',
        key: mx.array | None = None,
        query: mx.array | None = None,
        beta: mx.array | None = None,
    ) -> mx.array:
        """Causal sequence recurrence (`tmt0` diagonal EMA or `gdn` gated delta)."""
        ...

    def causal_swa_attention(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        rel_bias: mx.array,
        *,
        window: int,
        valid_mask: mx.array | None = None,
    ) -> mx.array:
        """Strictly causal sliding-window multi-head self-attention."""
        ...

    def batched_lm_head(
        self,
        x: mx.array,
        weight: mx.array,
        bias: mx.array | None = None,
    ) -> mx.array:
        """Untied language-model output projection."""
        ...
