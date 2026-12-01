> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-adversarial-importance-gate` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/jack-distraction-wake-gate` `d2b9668`)*
> - **Commit SHA:** `14bfdaabe7a3a903ffa93525c37eb5d82884e32b` *(freeze commit `466f89f6aebf84928f7b0f2ab72e4c3d974d79bc` strictly precedes `docs/distraction-adversarial-eval.md` `+248` lines with zero `src`/`test` edits post-freeze)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 3 Medium provenance/repro/framing notes / 4 Low)

# PR Title: Add label-free R8 recurrence + learnability wake gate and Hard Adversarial distraction regime

## Summary
- Evaluates `R8` (`RecurrenceSleep` using causal sliding-window `(prompt[1:], answer)` recurrence + frozen-model learnability-drop gating, strictly stripping wrapper tokens and partition labels) on both the Standard regime and a new Hard Adversarial regime (frequent conflicting familiar chatter + rare novel important facts) across `2x`, `5x`, and `10x` distractor loads.
- On **Hard Held-Out `10x` `(44, 55, 66)`**, `R8` achieved **`96.67%` unchanged / `66.67%` familiar revision / `100.00%` novel important / `98.98%` familiar chatter rejected / `98.58%` novel chatter rejected / `0.9689` IFR** (`0.9118` CPU audit), compared to `R7`'s `64.17% / 54.17% / 0.00% / 0.00% familiar chatter rejected / 100.00% / 0.7271`.

## Regressions & Limitations (Disclosed Up Front)
1. **Standard `10x` regression:** `R8` does **not** solve the Standard regime uniformly — Standard Held-Out `10x` novel chatter rejection drops to **`41.60%`** (`41.62%` CPU audit vs `R7` `100%`), Standard `10x` IFR drops to **`0.3011`** (`0.233` CPU audit vs `R7` `1.0271`), and familiar revision falls to **`41.67%`** vs `R7` **`64.58%`** (follow-up unified `R9` gate in `feat/jack-r9-unified-gate`).
2. **Hard `5x` & dev regressions:** Hard Held-Out `5x` familiar revision drops to **`29.17%`** (including a `25.00%` seed), Hard Dev `10x` novel important scores **`91.67%`**, and Hard Dev `10x` unchanged scores **`76.67%`** / **`0.8125` IFR** (below `R2`'s `0.8329`). Per-seed Hard Held-Out `10x` IFR spans **`0.56–1.27`** (`0.620–1.130` CPU audit).

## Diff Scope vs `d2b9668`
- `8` files changed (`+732` insertions, `-33` deletions): `docs/distraction-adversarial-eval.md`, `src/tmt/cli/commands.py`, `src/tmt/cli/handlers.py`, `src/tmt/runtime/distraction_benchmark.py`, `src/tmt/runtime/distraction_data.py`, `src/tmt/runtime/distraction_gate.py`, `src/tmt/runtime/distraction_sleep.py`, `test/runtime/test_distraction_adversarial.py`.
- Zero tracked `runs/`, zero PII/emails/local paths/hardware names/control bytes.

## Verification
- **Full Pytest Suite:** `98 passed in 328s` (independent CPU audit).
- **Independent Audit Invariants & Reproduction:**
  - Verified causal, label-free `RecurrenceGate` isolation (`test_r8_is_causal_and_ignores_partition_and_wrapper`), exact `2,072` important / `79` chatter replay counts, exact Hard `10x` routing/rejection (`98.98%` / `98.58%`), unchanged `96.67%`, familiar rev `66.67%`, novel important `100%`, and Standard `10x` chatter rejection (`41.62%`).

## Audit Disclosures (`M1`–`M3`, `L1`–`L4`)
1. **Held-out seed reuse & freeze artifact note (`M1`, `L2`):** Standard seeds `44` and `55` overlapped `docs/distraction-wake-gate-eval.md` (only `66` was fresh for Standard; Hard streams are new but followed observation of `R7` failure); `runs/` artifacts are gitignored so the `466f89f..14bfdaa` doc-only freeze relies on commit timestamps (`~13` min window matching summed arm wall times).
2. **Cross-platform numerical variance (`M2`):** Independent CPU runs reproduced routing decisions bit-identically and confirmed qualitative conclusions while shifting recall/IFR (`R8` Hard `10x` IFR `0.9118` vs `0.9689`; `R8` Hard `5x` novel `95.83%` vs `100%`; Standard `10x` unchanged `83.33%` vs `89.58%`, `R7` `91.67%` vs `96.88%`).
3. **Additional low notes (`L1`, `L3`, `L4`):** Document `--adversarial`, `--budgets`, and `R8` in `src/tmt/commands.md`; note `R2` Hard Held-Out `10x` IFR (`0.9185`) already nearly matches `R8` (`0.9689`), so `R8`'s main Hard gain over `R2` is chatter rejection; fixed-target novel chatter rejection at Hard `10x` is `91.67%`.
