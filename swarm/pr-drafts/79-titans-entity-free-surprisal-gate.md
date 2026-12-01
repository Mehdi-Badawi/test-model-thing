> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-entity-free-surprisal-gate` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-entity-free-precision` `4f56e3738211aee3ea905c2649066af7745ed174`)*
> - **Commit SHA:** `0551a08592d215668f06beb47064c277a0317685` *(strict docs-only diff in `docs/titans-entity-free-surprisal-gate.md` over code/test freeze `bc46a8d9632c4c5b3ecebfdd8e677c3e88a03043`; zero `src/` or `test/` edits after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across all commits ahead of `experiments`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `3` non-blocking Low**, **`218 passed, 0 failed, 0 skipped in 77.63s`** VPS CPU; author run `259.54s`; independent pure-Python recomputation of dev `8,448`-point grid, held-out paired CIs, `dev.json` `3d22be79...fb74` & `held-out.json` `4e62fe11...2306` SHA-256 digests, and `no_exact_routing` invariants)

# PR Title: Add dual-signal strictly entity-free Titans conflict detector with active erasure (`docs/titans-entity-free-surprisal-gate.md`)

## Summary & Held-Out (`8` Fresh Seeds) VPS CPU Results
- **Conflict-Detection Breakthrough (Beats Tuned Gate-Off Control & Wave 17):** Combining a dense fixed-size trace of prior writes with pre-arrival Titans value readout under strict `no_exact_routing` (zero entity-ID lookup tables; keys computed from `encoder(prefix)[:, -1]`) achieved **`81.36%` F1 (`72.18%` precision / `93.23%` recall)** at `4N` and **`74.78%` F1 (`66.73%` precision / `85.04%` recall)** at `8N`, beating both separately tuned gate-off control and Wave 17 with all paired 95% CIs above zero:
  - **4N F1 Gains:** **`+19.83 pp [18.59, 21.06]`** vs tuned gate-off control; **`+24.27 pp [21.83, 26.72]`** vs Wave 17
  - **8N F1 Gains:** **`+18.03 pp [16.43, 19.64]`** vs tuned gate-off control; **`+22.37 pp [19.65, 25.08]`** vs Wave 17
- **Novel False-Flag Reduction:** Novel false conflict flags dropped **`134 -> 0`** (`4N`) and **`309 -> 4`** (`8N`) vs tuned gate-off (`143` / `320` matched-threshold removals), while unchanged false flags moved `61 -> 69` (`4N`) and `172 -> 186` (`8N`).
- **Active `beta = 1.0` Erasure & Exact Zero Untouched-Prior Drift:** Dev (`11, 22, 33`) selected **`beta = 1.0`** over `{0.0, 0.25, 0.5, 1.0}` via revised Morning NLL (`0.88971` -> `0.88485`). Active erasure changed Wake's initial `M` on **`56/56`** held-out post-first seed-nights (`0/56` for mask-only), while revised Morning recall vs mask-only was **`+3.12 pp [-1.71, +7.96]`** (`4N`) and **`-4.69 pp [-12.46, +3.09]`** (`8N`), honestly spanning zero. Untouched-prior Morning logit drift was **`0.0`** across all `224` held-out and `84` dev arm-nights.

## Independent Audit Verification & Non-Blocking Low Notes
- **`no_exact_routing` Verified:** Audited all detection/gating entry points (`wave.content_arrivals`, `precision.read_content`, `ContentRead.classify`, `base.run_content`, `wake_initial`), confirming `run_skyline` is never reached and all `7` entity-keyed methods in `titans_conflict_ablation` plus `base.run_skyline` are patched under test.
- **`3` Non-Blocking Low Observations Logged:**
  1. `titans_conflict_ablation.py:287` scopes Sleep to `trainable_tokens = tuple(data.queries[0][:, -1].tolist())` (disclosed in "Sleep parameter scoping" — outside detection/gating/erasure, label-independent, identical across arms).
  2. Doc pytest timing (`259.54s`) reflects author host load vs `77.63s` in audit (`218 passed` identical).
  3. Dev confidence lower edge (`0.20`) is nonbinding because `len(bench.VALUES) == 4` ensures max softmax probability `>= 0.25` (also noting findings are specific to the synthetic `1:3*GROUP_SIZE:3` trace layout and shared vocabulary, disclosed upfront).

## Diff Scope & Verification
- **Post-Freeze Diff (`bc46a8d..0551a08`):** Touches ONLY `docs/titans-entity-free-surprisal-gate.md` (`git diff bc46a8d..HEAD -- src/ test/` is empty).
- **Artifact SHA-256 Digests Verified on Disk:** `runs/wave22/dev.json` (`3d22be79500f268d17ac5302f01259622499e147ba6812849ae8d169881afb74`) and `runs/wave22/held-out.json` (`4e62fe119ebd5e80602a74b619cfefa8b172b6254d4f462449d7b406998d2306`).
- **Full Pytest Suite (VPS CPU):** **`218 passed, 0 failed, 0 skipped in 77.63s`** (`VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE`; author run `259.54s`).
- **Hygiene:** Zero tracked `runs/` files anywhere in branch history, zero PII or local filesystem paths in tracked files/diffs, and GitHub noreply identity verified on every commit ahead of `experiments`.
