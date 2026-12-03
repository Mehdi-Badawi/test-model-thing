"""Wave 30 (D#52 salience-KV overload / multi-binding / in-place overwrite) launcher for the Host R WSL1 CPU environment.

Usage (from the repo root, inside the compiled-MLX CPU venv):
    PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/w30_kv_overload_run.py dev|held_out <output.json> [benchmark flags...]

Held-out mode ignores tuning flags (frozen defaults only), requires the exact frozen seed cohort and takes a single-attempt
`O_EXCL` lock next to the output file (`<output>.lock`). Seed workers are capped at 4 and the process runs at `nice 10`
(BelowNormal) so the shared Host R machine stays responsive.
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
    """Return `flags` with `--workers` defaulted to `MAX_WORKERS`; every `--workers` occurrence must be an integer in `[1, MAX_WORKERS]`."""

    found = False
    for i, flag in enumerate(flags):
        name = flag.split('=', 1)[0]
        if name.startswith('--') and name != '--workers' and '--workers'.startswith(name):
            raise SystemExit(f'abbreviated option {name!r} is not accepted (use the full --workers); option prefix matching is disabled')
        if flag == '--workers': raw = flags[i + 1] if i + 1 < len(flags) else ''
        elif flag.startswith('--workers='): raw = flag.split('=', 1)[1]
        else: continue
        found = True
        try: value = int(raw)
        except ValueError: raise SystemExit(f'--workers must be an integer in [1, {MAX_WORKERS}], got {raw!r}') from None
        if not 1 <= value <= MAX_WORKERS: raise SystemExit(f'--workers must be in [1, {MAX_WORKERS}] on the shared Host R machine, got {value}')
    return flags if found else [*flags, '--workers', str(MAX_WORKERS)]

def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] not in ('dev', 'held_out'): raise SystemExit(__doc__)

    mode, output, flags = argv[0], argv[1], cap_workers(argv[2:])
    configure_environment()
    try: os.nice(NICE)
    except (AttributeError, OSError): pass  # not available on every platform

    from tmt.runtime.w30_kv_overload_benchmark import main as benchmark_main
    benchmark_main(['--mode', mode, '--output', output, *flags])

if __name__ == '__main__':
    main(sys.argv[1:])
