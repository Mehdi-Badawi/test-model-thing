> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/checkpoint-finite-all` -> **Target:** `jrz97619761/test-model-thing:experiments` *(local commit stacked on `feat/titans-episodic-meta` `9ca1ced` pending push/sync)*
> - **Commit SHA:** `c0e8404b92786eb3e8a832a96ffd2d4c014ac256`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium / 3 Low)

# PR Title: Harden atomic finiteness checks across all model, optimizer, and runtime checkpoint tensors

## Summary
- Hardens `checkpoint.save`, `checkpoint.load`, and `Model.restore` so EVERY floating-point model parameter (`m.*`), optimizer tensor (`o.*`, including `o.learning_rate` and float `o.step`), and runtime state tensor rejects `NaN`, `+Inf`, and `-Inf` with `ValidationError` atomically before overwriting checkpoint files or mutating live model/optimizer state.
- Scrubs environment-specific invocation blocks from `README.md` to portable generic `python -m tmt ...` commands.

## Diff Scope vs `experiments`
- Touches validation, checkpoint save/load, `Model.restore`, unit tests, and `README.md` on `feat/checkpoint-finite-all`. `LICENSE.md` untouched (MIT). Zero PII, local paths, or runtime artifacts committed.

## Verification
- **Full Pytest Suite:** `214 passed in 32.51s` (independent CPU audit).
- **Independent Adversarial Poison Probes (`774` checks, `0` failures):**
  - Poisoned `29` `titans` tensors and `11` `tmt0` tensors across `NaN`, `+Inf`, and `-Inf` on `checkpoint.save`, `checkpoint.load`, and multi-layer partial-failure `Model.restore` — all rejected with `ValidationError`, identical checkpoint SHA-256 hashes, byte-for-byte unchanged live tensors, no leftover temp files, and preserved uninitialized optimizer keys before `opt.init`.
  - NaN learning rates rejected by `validate_config`, and valid fresh/trained round-trips remain tensor-identical.

## Pre-Upstream Sync Note
- Push/sync local commit `c0e8404` to `Mehdi-Badawi/test-model-thing` before opening an upstream PR.
