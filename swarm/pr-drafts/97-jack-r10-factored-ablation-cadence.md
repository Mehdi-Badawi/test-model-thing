> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-r10-factored-ablation-cadence` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `262f2d95ed1ee6cc44669ecb227ae6676e2f4926` *(report over freeze `238609e70aec4e3d548f52f5479ddc05528fa386`, stacked on `f89cffb3df6e94aad237541c824322a8c8a5f6c3`; `git diff --binary 238609e70aec4e3d548f52f5479ddc05528fa386..HEAD -- src/ test/` is `0` bytes; post-freeze adds ONLY `docs/distraction-r10-factored-ablation-cadence.md`; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0` blockers)** (`R-AUDIT-CLAUDE-R10-FACTORED-ABLATION`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `3` Low**, **`127 passed in 499.01s (0:08:19)`** Host R WSL1 CPU; author run **`127 passed in 413.86s (0:06:53)`**; `57/57` saved artifact digests & all `1,334` paired Student-t/Holm tests independently recomputed to `<= 1e-14` p-value / `0` Holm diff)

# PR Title: Wave 24 Single-Factor R10-Stable Ablation & Cadence-Matched Chatter Control (`docs/distraction-r10-factored-ablation-cadence.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `6101, 6112, 6123, 6134, 6145`, `15` Dev / `25` Held-Out Shards, `1,334` Paired Tests per Split)
This branch cleanly isolates the two methodological findings flagged in Wave 21 (`feat/jack-r10-stability-multitoken`, PR Draft `#94`) using an honest negative/diagnostic factored ablation:

- **Single-Factor Separation (`R10` vs `R10-stable` vs `cadence-off` at `1.00x` & `0.60x` LR):**
  - On Hard `10x` stable recall (`1.00x -> 0.60x` LR), per-seed minima moved from `90.00% -> 95.00%` for `R10` (`+1.50 pp [-1.28, +4.28]`, `Holm p = 1`; `+94.50 pp` vs `Online` `Holm p = 0.00078`), `90.00% -> 92.50%` for `R10-stable` (`+2.00 pp`, `Holm p = 1`), and `90.00% -> 92.50%` for `cadence-off` (`+2.00 pp`, `Holm p = 1`).
  - Turning cadence on at fixed stable replay and caps (`12/6`, rotated replay) changed stable recall by **`+0.00 pp`** at both `1.00x` and `0.60x` learning rates (`Holm p = 1`). Thus, the 5-seed Hard benchmark does **not** statistically separate learning-rate scaling from cadence gating at the prespecified Holm threshold.
- **Cadence-Matched False-Claim Stress (`R10-stable 0.60x`):**
  - Cadence-matched false claims passed the `R10-stable 0.60x` gate on **`5/5`** held-out seeds across all three challenge patterns (`10/230` paid arrivals for coverage, `10/120` for stride-1, and `10/120` for stride-2 — cutting paid admission from `~39%` down to `4.35%`). Mean false-answer greedy recall was `40.00%`, `60.00%`, and `50.00%` when aligned.
  - Shifting each false claim by `12` arrival slots reduced paid arrivals to **`0/230`, `0/120`, and `0/120`** and dropped mean false-answer recall to **`0.00%`, `0.00%`, and `10.00%`**.

## Verification & Non-Blocking Low Findings (`0/0/0/3`)
- **Cross-Family Audit (`R-AUDIT-CLAUDE-R10-FACTORED-ABLATION`):** **`PASS WITH FINDINGS` (`0/0/0/3`, `0` blockers)**, **`127 passed in 499.01s (0:08:19)`** on Host R WSL1 CPU (author run **`127 passed in 413.86s (0:06:53)`**). Zero PII or local paths in docs/code; `git diff --binary 238609e70aec4e3d548f52f5479ddc05528fa386..HEAD -- src/ test/` is `0` bytes; `0` `.local` emails; `git ls-files runs` is empty.
- **Disclosed Non-Blocking Low Notes (`L1–L3`):**
  - `L1`: `docs/distraction-r10-factored-ablation-cadence.md` lists SHA-256 digests only for the `57` ignored `runs/wave24` artifacts (all `57/57` verified); LF git-blob SHA-256 digests of the frozen source/script/test files at `238609e70aec4e3d548f52f5479ddc05528fa386` are recorded below for auditability:
    - `src/tmt/runtime/distraction_cadence.py`: `999b26522c043461b1bb09aa6df16553e515be50a51cf0055170140131e363d9`
    - `src/tmt/runtime/distraction_benchmark.py`: `043a80b92cba043c762480483b6439c2d17a70cc7efb9c937141f27ced7f021c`
    - `scripts/run_distraction_r10_factored.py`: `47a93a00e3f410d948583615a2d8314d29d29e594e4aab3f1eea633734485bd0`
    - `test/runtime/test_distraction_factored.py`: `23bfe151218d175d960eba21e754c268fa22f514fdbff18ee8a95b27e29b641d`
  - `L2`: `runs/wave24/evaluation-dev/resume.log` records `6` shards from the original interrupted run + `9` resumed shards (`cadence-matched`, `phase-shifted`, `standard` on `11, 22, 33`); totals (`15` dev & `25` held-out shards) are complete and verified.
  - `L3`: The doc omits the explicit `1,334` test count and `15/25` shard counts in prose (`paired.json` verified intact), and clarifies `"Yes"` under `"Does cadence-matched chatter pass the gate?"` means false claims achieved paid admission (`10/230`, `10/120`, `10/120`), not that the gate blocked them.
