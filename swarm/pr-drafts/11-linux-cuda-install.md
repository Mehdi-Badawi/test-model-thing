> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/linux-cuda-install` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `b6daf29d694e7a1152dcfdace036dca4791a528a`
> - **Cross-Family Audit Verdict:** **APPROVE** (`cursor/grok-4.7` re-audit, **0 Critical / 0 High / 0 Medium / 0 Low**)

# PR Title: Add Linux/WSL MLX CUDA+CPU install and multi-seed sweep scripts with LF normalization

## Summary
- Adds turnkey Linux/WSL installation and multi-seed hyperparameter sweep automation (`scripts/install_linux.sh`, `scripts/run_sweep_linux.sh`, docs in `README.md`, tests in `test/runtime/test_linux_scripts.py`, and `.gitattributes`):
  - **Clean Line Endings (`.gitattributes`):** Pins `*.sh text eol=lf` so Windows checkouts never inject CRLF bytes into shell scripts (`0 CR` verified).
  - **Idempotent Safe `CUDA_HOME` Persistence:** `install_linux.sh` (`persist_cuda_home_in_activate`) rewrites a bounded `# TMT_CUDA_HOME` ... `# END_TMT_CUDA_HOME` block using `printf '%q'` escaping (shell-injection-safe with quotes, spaces, or `$()` command substitution literals), while `run_sweep_linux.sh` preserves pre-existing `CUDA_HOME`/`CUDA_PATH`.
  - **Actual `sweep()` Checkpoint Discovery:** `run_sweep_linux.sh` globs `${seed_out}/*/*.safetensors` matching `tmt`'s `{name}_{index:04d}/{name}_{index:04d}.safetensors` layout, forwards `--name`, and previews matching paths under `--dry-run`.
  - **Strict CLI Validation:** Enforces `require_arg` `$#` checks on every value-taking option and `is_valid_seed` (`0 <= seed < 2^64`).

## Diff Scope vs `experiments`
- 5 files changed (`+815/-1`): `.gitattributes`, `README.md`, `scripts/install_linux.sh`, `scripts/run_sweep_linux.sh`, `test/runtime/test_linux_scripts.py`. `LICENSE.md` untouched.

## Verification
- **Full Pytest Suite:** `95 passed in 2.75s` (independent cross-family audit in WSL1).
- **Syntax & EOL Verification:** `bash -n scripts/install_linux.sh scripts/run_sweep_linux.sh` exited `0`; `0 CR` bytes in both scripts.
- **Adversarial Audit Checks Passed:**
  - Live mock sweep with `--name custom` discovered `custom_0001/custom_0001.safetensors` and ignored decoy flat files.
  - `CUDA_HOME` payload `$(touch /tmp/tmt-pwned); echo INJECTED` stored and sourced literally without command execution.
  - Boundary seed validation accepted `0` and `2^64 - 1`, rejected `-1` and `>= 2^64`, and rejected missing option values with exit code `2`.

## Transparent Notes / Pre-Open Checklist for Maintainer Review
- Audit closed all 4 earlier issues with **0 Critical, 0 High, 0 Medium, and 0 Low open findings**.
