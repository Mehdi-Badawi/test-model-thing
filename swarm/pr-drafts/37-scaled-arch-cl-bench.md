> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/scaled-arch-cl-bench` -> **Target:** `jrz97619761/test-model-thing:experiments` *(remediated from `308e5ba` -> `282222f` -> `0c21adc` -> `06b71d1`)*
> - **Commit SHA:** `06b71d170b76792b6779bbd037a2916a0c29e20a`
> - **Cross-Family Audit Verdict:** **APPROVE** (`codex/gpt-6.2-sol`, 0 Critical / 0 High / 0 Medium / 0 Low)

# PR Title: Benchmark scaled (`dim=128`, 2L) matched-parameter architectures on continual learning and Wake-to-Sleep

## Summary
- Scales the matched-parameter (`dim=128`, 2-layer) architecture and continual-learning benchmark across `tmt0`, `tmt1`, `gdn`, `cms`, and `titans`, adding `Wake-to-Sleep (token-matched)` (`256` updates / `4,096` opt tokens), clamped Titans `reset-M=0` references, and a `sleep_arm` non-finite loss guard.
- `Wake-to-Sleep (token-matched)` reached `100%` unchanged and `87.5–89.6%` new recall vs `6.2–8.3%` updated recall, alongside a `0.602 +/- 0.149` BPB delta on clamped Titans `reset-M=0` reference probes.
- Resolves all prior audit and re-audit findings cleanly, ending with a single-docstring clarification (`src/tmt/runtime/scaled_archs.py`) separating two-format warmup (`Save`+`Read`) from `Save`-only `sleep_arm` wake ingestion.

## Diff Scope vs `experiments`
- `33` files changed (`+5,268` insertions, `-325` deletions).
- Zero control bytes excluding line endings (`0` hits in AST-verified final diff `0c21adc..06b71d1`), zero untracked `runs/` artifacts, and zero matches for PII or credential patterns across all `52` tracked files.

## Verification
- **Full Pytest Suite:** `217 passed in 154.20s` (final CPU re-audit at `06b71d170b76792b6779bbd037a2916a0c29e20a`).
- **Final Re-Audit Parity:** Verified `0c21adc..06b71d1` is AST-identical and byte-identical outside the `sleep_arm` docstring, inline comment preserved intact, and zero residual audit findings (`0` Critical / `0` High / `0` Medium / `0` Low).
