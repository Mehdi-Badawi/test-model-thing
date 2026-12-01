> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-compiled-3tier-multisession` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/meta-titans-multisession` `9ed8bc6`)*
> - **Commit SHA:** `a8ed2f339bd9c90b837ee99a1a6cf3bdd5a73307`
> - **Cross-Family Audit Verdict:** **APPROVE** (`cursor/grok-4.7`, 0 Critical / 0 High / 0 Medium / 1 Low)

# PR Title: Unify compiled chunked Titans with 4-night 3-tier multisession sleep consolidation

## Summary
- Unifies compiled 8-token chunked Titans inference/training with the 4-night `Meta-Titans` Tier-2 `M` -> Tier-3 `Scoped Sleep KL` multisession workflow (`64` slow updates/night, `M=0` morning state, disjoint entity-ID guard enforced via `require`) and evaluates `Scoped + Rolling-LwF` revision boosting across seeds `11..55`.
- Reports both positive parity invariants and honest negative results: compiled steps match uncompiled references within `<= 1e-6`, Night-2 `--resume` is byte-identical, and untouched-prior logit drift is exact `0.0`; however, compiled CPU execution ran slower (`0.66–0.69x`), and `Scoped + Rolling-LwF` lowered S3 revised recall (`45.00 +/- 16.77%` vs `Scoped KL` `55.00 +/- 11.18%`, shared overall `82.14%` vs `83.57%`).

## Diff Scope vs `9ed8bc6`
- `16` files changed (`+678` insertions, `-82` deletions), including `src/tmt/runtime/titans_multisession.py` and `docs/titans-multisession-results.md`.
- `LICENSE.md` identical to `origin/experiments`, zero UTF-8 BOMs across all `16` files, zero `runs/` artifacts tracked, zero PII/local paths/machine labels.

## Verification
- **Full Pytest Suite:** `182 passed in 81.00s` (independent CPU audit).
- **Independent Audit Probes:**
  - **Compiled Parity (`<= 1e-6`):** Max abs error `6.52e-9` across `1,587` suite leaves and `4.47e-8` across `868` leaves against raw `_titans_advance`.
  - **CLI `--resume` & Budget Parity:** Night-2 direct vs `--resume` produced byte-identical JSON (`117,558 B`), `816/816` finite tensor matches across `16` checkpoint files (`max_abs M=0.0`), `64` slow updates/night across all `80` scoped arm-nights, `0/128` morning probe `TitansBlock` violations, and `60/60` exact `0.0` untouched-prior drift checks (`N2–N4`).
  - **5-Seed (`11..55`) Reproduction:** Every seed matched `docs/titans-multisession-results.md` to two decimal places (seed 11: `98.44` N4 disjoint / `92.86` N4 shared scoped / `87.50` N4 shared rolling / `62.50` S3 rev scoped / `25.00` S3 rev rolling).

## Low Audit Note (Non-Blocking)
- Documented parity leaf census (`825` tensors at `4.768e-7` max abs) reflects an earlier configuration vs the independent audit census (`1,587` / `868` leaves at `<= 4.47e-8`, both well below `1e-6`); end-to-end CPU wall-clock ratios (`70.76/107.19 = 0.6601`, `225.610/327.253 = 0.6894`) are arithmetically consistent and host-dependent.
