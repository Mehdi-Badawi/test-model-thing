"""Wave 31 (D#47 ZK-bound gradient verification vs committed Freivalds / spot-check) launcher for the Host R WSL1 CPU environment.

Usage (from the repo root, inside the compiled-MLX CPU venv):
    PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/w31_d47_run.py dev|held_out <output.json> [benchmark flags...]

Held-out mode ignores tuning flags (frozen defaults only), requires the exact frozen seed cohort and takes a single-attempt
`O_EXCL` lock next to the output file (`<output>.lock`). The `--out` path must not exist (`FileExistsError`). Seed/cell workers
are capped at 4 and the process runs at `nice 10` so the shared Host R machine stays responsive.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MAX_WORKERS = 4
NICE = 10

def configure_environment() -> None:
    gxx = '/var/tmp/tmt-gated-gxx-74c392b3/bin'
    if os.path.isdir(gxx) and gxx not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = gxx + os.pathsep + os.environ.get('PATH', '')
    os.environ.setdefault('MLX_CPU_CACHE_DIR', '/var/tmp/tmt-mlx-cache')
    os.environ.setdefault('TMPDIR', '/var/tmp')
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')

    src = str(Path(__file__).resolve().parents[1] / 'src')
    if src not in sys.path: sys.path.insert(0, src)

def cap_workers(flags: list[str]) -> list[str]:
    """Return `flags` with `--workers` defaulted to (and rejected above) `MAX_WORKERS`."""

    if '--workers' not in flags: return [*flags, '--workers', str(MAX_WORKERS)]

    value = int(flags[flags.index('--workers') + 1])
    if not 1 <= value <= MAX_WORKERS: raise SystemExit(f'--workers must be in [1, {MAX_WORKERS}] on the shared Host R machine, got {value}')
    return flags

def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] not in ('dev', 'held_out'): raise SystemExit(__doc__)

    mode, output, flags = argv[0], argv[1], cap_workers(argv[2:])
    configure_environment()
    try: os.nice(NICE)
    except (AttributeError, OSError): pass  # not available on every platform

    from tmt.runtime.w31_d47_zk_bound_benchmark import main as benchmark_main
    benchmark_main(['--mode', mode, '--out', output, *flags])

if __name__ == '__main__':
    main(sys.argv[1:])
