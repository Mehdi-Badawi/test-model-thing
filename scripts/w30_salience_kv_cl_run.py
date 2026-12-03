"""Wave 30 (I#48 x D#52 SalienceKV continual-learning consolidation) launcher for the Host R WSL1 CPU environment.

Usage (from the repo root, inside the compiled-MLX CPU venv):
    PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/w30_salience_kv_cl_run.py dev|held_out <output.json> [benchmark flags...]

Held-out mode ignores tuning flags (frozen defaults only), requires the exact frozen seed cohort and takes a single-attempt
`O_EXCL` lock next to the output file (`<output>.lock`). Seed workers are capped at 3 and the process runs at `nice 10`
so the shared Host R machine stays responsive.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MAX_WORKERS = 3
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
    """Return `flags` with exactly one canonical `--workers N` (defaulted to, and rejected above, `MAX_WORKERS`).

    The benchmark's own parser accepts `--workers=N`, prefix abbreviations (`--work 5`) and silently lets a later repeat win, so every
    spelling is collected here; a repeated or conflicting spelling is rejected instead of reaching the runtime.
    """

    rest: list[str] = []
    values: list[str] = []
    i = 0
    while i < len(flags):
        token = flags[i]
        name, eq, inline = token.partition('=')
        if name.startswith('--') and len(name) > 2 and '--workers'.startswith(name):
            if eq: values.append(inline)
            elif i + 1 < len(flags): values.append(flags[i + 1]); i += 1
            else: raise SystemExit('--workers requires a value')
        else: rest.append(token)
        i += 1

    if len(values) > 1: raise SystemExit(f'--workers given {len(values)} times ({", ".join(values)}); pass it exactly once (abbreviations and --workers=N count)')
    if not values: return [*rest, '--workers', str(MAX_WORKERS)]

    try: value = int(values[0])
    except ValueError: raise SystemExit(f'--workers must be an integer, got {values[0]!r}') from None
    if not 1 <= value <= MAX_WORKERS: raise SystemExit(f'--workers must be in [1, {MAX_WORKERS}] on the shared Host R machine, got {value}')
    return [*rest, '--workers', str(value)]

def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] not in ('dev', 'held_out'): raise SystemExit(__doc__)

    mode, output, flags = argv[0], argv[1], cap_workers(argv[2:])
    configure_environment()
    try: os.nice(NICE)
    except (AttributeError, OSError): pass  # not available on every platform

    from tmt.runtime.w30_salience_kv_cl import main as benchmark_main
    benchmark_main(['--mode', mode, '--output', output, *flags])

if __name__ == '__main__':
    main(sys.argv[1:])
