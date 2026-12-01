> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/parallel-sweep-runtime` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `add8f3b29e53c343c9d55d014b43840955ed567d`
> - **Issue Reference:** Addresses Issue `#9` (parallel sweep execution)
> - **Cross-Family Audit Verdict:** **APPROVE** (`gemini-4-hydrogen`, **0 Critical / 0 High / 0 Medium / 0 Low**)

# PR Title: Add `spawn`-isolated multi-process parallel sweep runtime (`--workers`)

## Summary
- Adds configurable `--workers` support to hyperparameter sweeps (`src/tmt/runtime/parallel.py`, `src/tmt/runtime/runtime.py`, `src/tmt/cli/commands.py`, `src/tmt/cli/handlers.py`, `src/tmt/commands.md`) while keeping `--workers 1` completely backward-compatible:
  - **`spawn` Process Isolation:** Uses `multiprocessing.get_context('spawn')` and defers `mlx` / `tmt.model` / `tmt.runtime.benchmark` imports until child execution so parent CLI processes never initialize MLX prematurely.
  - **Exact Parity (`workers=1` vs `workers=2`):** Each spawned candidate initializes its own `TrainingRun`, deterministic `run_seed`, and checkpoint directory (`model_XXXX/model_XXXX.safetensors`), yielding identical `results.jsonl` metrics and exact `mx.array_equal` checkpoint tensors.
  - **Atomic `results.jsonl` & Fault Isolation:** Adds `write_atomic_text` (same-directory temp file + `flush` + `os.fsync` + `os.replace`) in `src/tmt/runtime/checkpoint.py`, isolates worker exceptions / `NaN` results / abrupt exits (`WorkerExit`) into `run.status = 'failed'` rows without dropping surviving candidates, and reaps active child processes cleanly on early exit or interrupt.
  - **CLI Validation:** Validates `--workers` is an integer `>= 1` before touching output directories.

## Diff Scope vs `experiments`
- 7 files changed (`461 insertions(+), 100 deletions(-)`): `src/tmt/cli/commands.py`, `src/tmt/cli/handlers.py`, `src/tmt/commands.md`, `src/tmt/runtime/checkpoint.py`, `src/tmt/runtime/parallel.py`, `src/tmt/runtime/runtime.py`, `test/runtime/test_parallel_sweep.py`.

## Verification
- **Full Pytest Suite:** `80 passed in 7.24s` (all 72 original baseline tests + 8 new tests in `test/runtime/test_parallel_sweep.py`).
- **Independent Audit Probes Verified:**
  - Exact tensor-level checkpoint equality (`mx.array_equal`) and metric parity between `--workers 1` and `--workers 2`.
  - Parent-process `sys.modules['mlx'] = None` import isolation verification.
  - Worker failure and abrupt `os._exit` fault isolation while writing valid atomic `results.jsonl` output.
  - `--workers 0`, `--workers -1`, and `--workers abc` rejection exiting cleanly before creating output files.

## Transparent Notes / Pre-Open Checklist for Maintainer Review
- Audit completed with **0 Critical, 0 High, 0 Medium, and 0 Low findings**; no known blockers remain.
