> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/scaled-lwf-arch-matrix` *(local approved branch; push to fork before opening PR)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/scaled-arch-cl-bench` `282222f`)*
> - **Commit SHA:** `f3240537eeaf27be435511833585cc40a00f3dbd`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 2 Medium framing & memory-comparison notes / 5 Low)

# PR Title: Evaluate buffer-free Plain LwF and 10%-buffer Hybrid Sleep across 5 scaled architectures (`dim=128`)

## Summary
- Evaluates buffer-free `Plain LwF` (`0%` prior buffer), `Rolling Plain LwF` (`0%` prior buffer), and `10%-Buffer Hybrid` (`51/512` = `56,100 B` prior episodes = `9.9609%` of the `563,200 B` Sleep KL payload) alongside `Online`, `CE Replay`, and `Wake-to-Sleep (token-matched)` across all 5 scaled `dim=128`, 2-layer architectures (`tmt0`, `tmt1`, `gdn`, `cms`, `titans`) over 5 seeds (`11, 22, 33, 44, 55`) under matched `16` optimizer updates / `4,096` shift targets (`1,024` wake targets where applicable).
- Shows that the Wave 9 `Plain LwF` / `10%-Hybrid` advantage **dropped out outside `titans`**: across `tmt0`, `tmt1`, `gdn`, and `cms`, `Plain LwF` unchanged recall fell `17.50–30.00 pp` below `CE Replay`, and frozen anchor weights add `398,340–404,532 B` (`~400 kB`).

## Diff Scope vs `282222f`
- `5` files modified: `src/tmt/runtime/consolidation.py`, `src/tmt/runtime/scaled_archs.py`, `swarm/SCALED-ARCH-CL-BENCH.md`, `swarm/SCALED-LWF-ARCH-MATRIX.md`, `test/runtime/test_scaled_archs.py`.
- `LICENSE.md` identical to `origin/experiments`. Zero tracked files under `runs/`. Zero PII, email addresses, local paths, machine identifiers, or non-ASCII control characters.

## Verification
- **Full Pytest Suite:** `223 passed in 263.89s` (`0:04:23`, independent CPU audit).
- **Independent Audit Spot-Checks:**
  - Verified zero prior episode reads in `Plain LwF` (`test_plain_lwf_reads_only_shift_windows`), exact `56,100 B` Hybrid buffer cap (`9.9609%` of `563,200 B`), exact `anchor_bytes` (`398,340–404,532 B`), `150/150` primary rows at `16` updates / `4,096` targets, and exact 5-seed paired statistics & seed-11 `tmt0`/`titans` reproduction (`tmt0` Plain vs CE unchanged `-17.50 +/- 17.34`, `titans` Plain vs CE updated `+61.25 +/- 8.15`).

## Audit Disclosures & Nuances (`M1`, `M2`, `L3`–`L6`)
1. **Titans reflects replay suppression rather than LwF beating Online (`M1`):** On `titans`, `Online` already holds `100%` unchanged recall and achieves `72.50%` updated recall with zero anchor or buffer, above `Plain LwF`'s `66.25%`. Thus `titans` shows `CE Replay` and `Sleep` suppressing updated recall rather than `Plain LwF` outperforming `Online`.
2. **Buffer percentage vs raw CE replay (`M2`):** The `56,100 B` (`9.9609%`) `10%-Buffer` figure is relative to the `563,200 B` Sleep KL episode payload (`1,100 B/episode`). Relative to raw `CE Replay` documents (`1,024 B`), `56,100 B` is ~`55x` larger (~`450x` including `398,340–404,532 B` frozen anchor weights), and `CE Replay` outperformed `10% Hybrid` on updated recall for `tmt0`, `tmt1`, `gdn`, and `cms`.
3. **Additional low notes (`L3`–`L6`):** `10% Hybrid` still streams all `512` prior episodes (`1,024` wake targets) through wake and only caps retained replay storage at 10%; seeds `11–33` were Wave 9 development seeds while `44–55` are held out (`n=5` descriptive means with SDs up to `+/- 35 pp`); `gdn`/`cms` seed-44 warmup begins at `87.5%/93.75%` unchanged recall; `distillation_kl` casts student logits to `float32` and detaches teacher logits.
