#!/usr/bin/env bash
# Wave 28 (I#48 beyond-window dilated/landmark causal SWA) benchmark launcher for the Host R WSL1 CPU environment.
# Usage: scripts/w28_run.sh dev|held_out <output.json> [extra benchmark flags...]
# Held-out mode ignores tuning flags (frozen defaults only), requires the exact frozen seed cohort and takes
# a single-attempt O_EXCL lock next to the output file (<output>.lock) unless the caller pins the lock path.
set -euo pipefail

mode="${1:?mode: dev|held_out}"
output="${2:?output json path}"
shift 2

export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=./src

exec /root/tmt-venv-cpu/bin/python -m tmt.runtime.w28_benchmark --mode "$mode" --output "$output" "$@"
