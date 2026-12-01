#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GRID="grid.json"
CONFIG="model.json"
OUTPUT_DIR="runs/sweep"
SEEDS="325"
VENV_DIR="${REPO_ROOT}/.venv"
DATA_GLOB=""
EVAL_DATA_GLOB=""
DEV_DATA_GLOB=""
UPDATES=""
MAX_BYTES=""
RUN_BENCHMARK=0
COLA_DATA=""
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: scripts/run_sweep_linux.sh [OPTIONS] [-- EXTRA_TMT_SWEEP_ARGS...]

Portable multi-seed TMT sweep (and optional benchmark) runner for Linux/WSL2.

Options:
  --grid PATH          Sweep grid JSON path (default: grid.json)
  --config PATH        Base model config JSON path (default: model.json)
  --output DIR         Base output directory (default: runs/sweep)
  --seeds LIST         Comma- or space-separated seeds (default: 325)
  --data GLOB          Optional training data glob forwarded to tmt sweep
  --eval-data GLOB     Optional eval data glob forwarded to tmt sweep
  --dev-data GLOB      Optional dev data glob forwarded to tmt sweep
  --updates N          Optional optimizer updates per run
  --max-bytes N        Optional input byte budget
  --benchmark          Run tmt benchmark on each produced run-*/model.safetensors
  --cola-data PATH     Optional CoLA TSV path forwarded to tmt benchmark
  --venv DIR           Virtualenv directory (default: <repo>/.venv)
  --dry-run            Print commands without executing them
  -h, --help           Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --grid)
            GRID="$2"
            shift 2
            ;;
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --seeds)
            SEEDS="$2"
            shift 2
            ;;
        --data)
            DATA_GLOB="$2"
            shift 2
            ;;
        --eval-data)
            EVAL_DATA_GLOB="$2"
            shift 2
            ;;
        --dev-data)
            DEV_DATA_GLOB="$2"
            shift 2
            ;;
        --updates)
            UPDATES="$2"
            shift 2
            ;;
        --max-bytes)
            MAX_BYTES="$2"
            shift 2
            ;;
        --benchmark)
            RUN_BENCHMARK=1
            shift
            ;;
        --cola-data)
            COLA_DATA="$2"
            shift 2
            ;;
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            echo "Error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Auto-configure CUDA_HOME from staged venv headers if unset
if [[ -z "${CUDA_HOME:-}" && -f "${VENV_DIR}/cuda_home/include/cuda_runtime.h" ]]; then
    export CUDA_HOME="${VENV_DIR}/cuda_home"
    export CUDA_PATH="${VENV_DIR}/cuda_home"
fi

# Resolve tmt command
TMT_CMD=()
if [[ -x "${VENV_DIR}/bin/tmt" ]]; then
    TMT_CMD=("${VENV_DIR}/bin/tmt")
elif command -v tmt >/dev/null 2>&1; then
    TMT_CMD=("tmt")
elif [[ -x "${VENV_DIR}/bin/python" ]]; then
    TMT_CMD=("${VENV_DIR}/bin/python" "-m" "tmt")
else
    TMT_CMD=("python3" "-m" "tmt")
fi

# Parse seeds (comma or whitespace separated)
SEEDS_NORMALIZED="${SEEDS//,/ }"
read -r -a SEED_LIST <<< "${SEEDS_NORMALIZED}"
if [[ "${#SEED_LIST[@]}" -eq 0 ]]; then
    echo "Error: at least one seed is required" >&2
    exit 2
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ ! -f "${GRID}" ]]; then
        echo "Error: grid file not found: ${GRID}" >&2
        exit 1
    fi
    if [[ ! -f "${CONFIG}" ]]; then
        echo "Error: config file not found: ${CONFIG}" >&2
        exit 1
    fi
    mkdir -p "${OUTPUT_DIR}"
fi

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

for seed in "${SEED_LIST[@]}"; do
    if [[ ! "${seed}" =~ ^-?[0-9]+$ ]]; then
        echo "Error: invalid integer seed '${seed}'" >&2
        exit 2
    fi

    seed_out="${OUTPUT_DIR}/seed-${seed}"
    echo "=== Running sweep seed=${seed} -> ${seed_out} ==="

    cmd=(
        "${TMT_CMD[@]}" sweep "${GRID}" "${seed_out}"
        --config "${CONFIG}"
        --seed "${seed}"
    )
    [[ -n "${DATA_GLOB}" ]] && cmd+=(--data "${DATA_GLOB}")
    [[ -n "${EVAL_DATA_GLOB}" ]] && cmd+=(--eval-data "${EVAL_DATA_GLOB}")
    [[ -n "${DEV_DATA_GLOB}" ]] && cmd+=(--dev-data "${DEV_DATA_GLOB}")
    [[ -n "${UPDATES}" ]] && cmd+=(--updates "${UPDATES}")
    [[ -n "${MAX_BYTES}" ]] && cmd+=(--max-bytes "${MAX_BYTES}")
    if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
        cmd+=("${EXTRA_ARGS[@]}")
    fi

    run_cmd "${cmd[@]}"

    if [[ "${RUN_BENCHMARK}" -eq 1 ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            bench_cmd=("${TMT_CMD[@]}" benchmark "${seed_out}/run-0000/model.safetensors" "${seed_out}/run-0000/benchmark.json" --seed "${seed}")
            [[ -n "${COLA_DATA}" ]] && bench_cmd+=(--cola-data "${COLA_DATA}")
            run_cmd "${bench_cmd[@]}"
        else
            shopt -s nullglob
            checkpoints=("${seed_out}"/run-*/model.safetensors)
            shopt -u nullglob
            for ckpt in "${checkpoints[@]}"; do
                run_dir="$(dirname "${ckpt}")"
                bench_out="${run_dir}/benchmark.json"
                bench_cmd=("${TMT_CMD[@]}" benchmark "${ckpt}" "${bench_out}" --seed "${seed}")
                [[ -n "${COLA_DATA}" ]] && bench_cmd+=(--cola-data "${COLA_DATA}")
                run_cmd "${bench_cmd[@]}"
            done
        fi
    fi
done

echo "Sweep complete: ${OUTPUT_DIR}"
