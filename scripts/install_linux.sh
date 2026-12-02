#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="auto"
VENV_DIR="${REPO_ROOT}/.venv"
SKIP_VERIFY=0

usage() {
    cat <<'EOF'
Usage: scripts/install_linux.sh [OPTIONS]

Install TMT and MLX on Linux or WSL2 (CPU or CUDA 12).

Options:
  --auto           Auto-detect CUDA via nvidia-smi, else install CPU (default)
  --cuda           Install MLX with CUDA 12 support and stage CUDA headers if needed
  --cpu            Install MLX with CPU support
  --venv PATH      Target virtualenv path (default: <repo>/.venv)
  --skip-verify    Skip post-install CLI and MLX smoke verification
  -h, --help       Show this help message and exit

Environment:
  PYTHON_BIN       Optional Python 3.12-3.14 executable override
  TMPDIR           Optional temp directory (auto-set to disk-backed dir if /tmp is small/tmpfs)
  CUDA_HOME        Optional existing CUDA toolkit directory
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --auto)
            MODE="auto"
            shift
            ;;
        --cuda)
            MODE="cuda"
            shift
            ;;
        --cpu)
            MODE="cpu"
            shift
            ;;
        --venv)
            if [[ $# -lt 2 ]]; then
                echo "Error: --venv requires a path argument" >&2
                exit 2
            fi
            VENV_DIR="$2"
            shift 2
            ;;
        --skip-verify)
            SKIP_VERIFY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# 1. Select Python 3.12 - 3.14
is_supported_python() {
    local py="$1"
    command -v "$py" >/dev/null 2>&1 || return 1
    "$py" -c 'import sys; raise SystemExit(0 if (3, 12) <= sys.version_info[:2] < (3, 15) else 1)' 2>/dev/null
}

PYTHON_SELECTED=""
if [[ -n "${PYTHON_BIN:-}" ]]; then
    if is_supported_python "${PYTHON_BIN}"; then
        PYTHON_SELECTED="${PYTHON_BIN}"
    else
        echo "Error: PYTHON_BIN='${PYTHON_BIN}' is not a supported Python (3.12-3.14)" >&2
        exit 1
    fi
else
    for candidate in python3.14 python3.13 python3.12 python3; do
        if is_supported_python "${candidate}"; then
            PYTHON_SELECTED="${candidate}"
            break
        fi
    done
fi

if [[ -z "${PYTHON_SELECTED}" ]]; then
    echo "Error: Python 3.12, 3.13, or 3.14 is required but was not found on PATH." >&2
    exit 1
fi
echo "Using Python: $(command -v "${PYTHON_SELECTED}") ($("${PYTHON_SELECTED}" --version))"

# 2. Ensure disk-backed TMPDIR for large CUDA wheels (WSL2 /tmp tmpfs is often ~1.5 GB)
ensure_tmpdir() {
    local current_tmp="${TMPDIR:-/tmp}"
    local fs_type=""
    local avail_kb=0

    if [[ -d "${current_tmp}" ]]; then
        fs_type="$(df -T "${current_tmp}" 2>/dev/null | awk 'NR==2 {print $2}' || true)"
        avail_kb="$(df -Pk "${current_tmp}" 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
    fi

    if [[ -n "${TMPDIR:-}" && "${current_tmp}" != "/tmp" && "${avail_kb:-0}" -ge 4194304 ]]; then
        mkdir -p "${TMPDIR}"
        export TMPDIR
        return 0
    fi

    if [[ "${fs_type}" == "tmpfs" || "${avail_kb:-0}" -lt 4194304 || -z "${TMPDIR:-}" ]]; then
        if [[ -d /var/tmp && -w /var/tmp ]]; then
            local var_fs
            var_fs="$(df -T /var/tmp 2>/dev/null | awk 'NR==2 {print $2}' || true)"
            if [[ "${var_fs}" != "tmpfs" ]]; then
                export TMPDIR="/var/tmp/tmt-pip-tmp"
                mkdir -p "${TMPDIR}"
                return 0
            fi
        fi
        export TMPDIR="${HOME}/.cache/tmt-pip-tmp"
        mkdir -p "${TMPDIR}"
    fi
}

ensure_tmpdir
echo "Using TMPDIR: ${TMPDIR}"

# 3. Resolve backend mode
if [[ "${MODE}" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        MODE="cuda"
    else
        MODE="cpu"
    fi
fi
echo "Selected MLX backend: ${MODE}"

# 4. Create or reuse virtual environment
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Creating virtual environment at ${VENV_DIR}..."
    "${PYTHON_SELECTED}" -m venv "${VENV_DIR}"
else
    echo "Reusing existing virtual environment at ${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
"${VENV_PY}" -m pip install --upgrade pip setuptools wheel

# 5. Install MLX backend (never bare `mlx` on Linux, which omits libmlx.so)
has_cuda_headers() {
    local dir="$1"
    [[ -n "${dir}" && -f "${dir}/include/cuda_runtime.h" && -f "${dir}/include/cuda_fp16.h" ]]
}

persist_cuda_home_in_activate() {
    local cuda_home="$1"
    local activate_file="${VENV_DIR}/bin/activate"
    [[ -f "${activate_file}" ]] || return 0

    local escaped_cuda_home
    escaped_cuda_home="$(printf '%q' "${cuda_home}")"

    local tmp_file
    tmp_file="$(mktemp "${TMPDIR:-/tmp}/tmt-activate.XXXXXX")"
    awk '
        /^# TMT_CUDA_HOME$/ { skip=1; next }
        /^# END_TMT_CUDA_HOME$/ { skip=0; next }
        !skip { print }
    ' "${activate_file}" > "${tmp_file}"

    # Trim trailing blank lines before appending fresh block
    while [[ -s "${tmp_file}" ]] && [[ -z "$(tail -n 1 "${tmp_file}")" ]]; do
        sed -i '$d' "${tmp_file}"
    done

    {
        printf '\n# TMT_CUDA_HOME\n'
        printf 'export CUDA_HOME=%s\n' "${escaped_cuda_home}"
        printf 'export CUDA_PATH=%s\n' "${escaped_cuda_home}"
        printf '# END_TMT_CUDA_HOME\n'
    } >> "${tmp_file}"

    mv "${tmp_file}" "${activate_file}"
}

if [[ "${MODE}" == "cuda" ]]; then
    echo "Installing mlx[cuda12]..."
    if ! "${VENV_PY}" -m pip install --upgrade "mlx[cuda12]"; then
        echo "mlx[cuda12] failed, falling back to mlx[cuda]..."
        "${VENV_PY}" -m pip install --upgrade "mlx[cuda]"
    fi

    RESOLVED_CUDA_HOME=""
    if has_cuda_headers "${CUDA_HOME:-}"; then
        RESOLVED_CUDA_HOME="${CUDA_HOME}"
    elif has_cuda_headers "${CUDA_PATH:-}"; then
        RESOLVED_CUDA_HOME="${CUDA_PATH}"
    elif has_cuda_headers "/usr/local/cuda"; then
        RESOLVED_CUDA_HOME="/usr/local/cuda"
    else
        echo "CUDA toolkit headers not found; installing nvidia-cuda-runtime-cu12 and nvidia-cuda-cccl-cu12..."
        "${VENV_PY}" -m pip install --upgrade nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12

        STAGED_CUDA_HOME="${VENV_DIR}/cuda_home"
        mkdir -p "${STAGED_CUDA_HOME}/include"
        "${VENV_PY}" - "${STAGED_CUDA_HOME}/include" <<'PYEOF'
import pathlib
import shutil
import site
import sys

dest = pathlib.Path(sys.argv[1])
candidates = []
for root in site.getsitepackages():
    p = pathlib.Path(root)
    for sub in ("nvidia/cuda_runtime/include", "nvidia/cuda_cccl/include"):
        src = p / sub
        if src.is_dir():
            candidates.append(src)

if not candidates:
    raise SystemExit("Error: could not locate nvidia CUDA header packages in site-packages")

for src in candidates:
    shutil.copytree(src, dest, dirs_exist_ok=True)
PYEOF
        if ! has_cuda_headers "${STAGED_CUDA_HOME}"; then
            echo "Error: failed to stage cuda_runtime.h and cuda_fp16.h into ${STAGED_CUDA_HOME}/include" >&2
            exit 1
        fi
        RESOLVED_CUDA_HOME="${STAGED_CUDA_HOME}"
    fi

    export CUDA_HOME="${RESOLVED_CUDA_HOME}"
    export CUDA_PATH="${RESOLVED_CUDA_HOME}"
    persist_cuda_home_in_activate "${RESOLVED_CUDA_HOME}"
    echo "Using CUDA_HOME: ${CUDA_HOME}"
else
    echo "Installing mlx[cpu]..."
    "${VENV_PY}" -m pip install --upgrade "mlx[cpu]"
fi

# 6. Install TMT with test extras
echo "Installing test-model-thing (.[test])..."
"${VENV_PY}" -m pip install -e "${REPO_ROOT}[test]"

# 7. Smoke verification
if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
    echo "Running CLI and MLX smoke verification..."
    "${VENV_DIR}/bin/tmt" --version
    "${VENV_DIR}/bin/tmt" help >/dev/null
    "${VENV_PY}" - "${MODE}" <<'PYEOF'
import sys
import mlx.core as mx

mode = sys.argv[1]
dev = mx.default_device()
print(f"MLX default device: {dev}")
if mode == "cuda" and dev.type != mx.DeviceType.gpu:
    raise SystemExit(f"Expected CUDA/GPU default device, got {dev}")

a = mx.array([1.0, 2.0, 3.0])
b = a * 2.0 + 1.0
mx.eval(b)
assert b.tolist() == [3.0, 5.0, 7.0], f"Unexpected tensor eval result: {b.tolist()}"

@mx.compile
def loss_fn(w, x):
    return mx.sum((w * x) ** 2)

w = mx.array([2.0, -3.0])
x = mx.array([1.5, 0.5])
val, grad = mx.value_and_grad(loss_fn)(w, x)
mx.eval(val, grad)
print(f"MLX JIT+grad check passed: loss={val.item():.4f}, grad={grad.tolist()}")
PYEOF
fi

echo "Done. Activate the environment with: source ${VENV_DIR}/bin/activate"
