> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w30-r12-salience-kv-active-unlearning` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `2f2eb77fbb66468cf103bf2350ff15fb8a4673ca` *(docs-only disclosure closure over report `a7c578d3f1c4a26afc3486ce0db8f658d866c872`, freeze `9f56206b0838ae14bb35bb7176e15818e9997230`, showcase base `origin/mehdi/research-showcase` @ `35c8e37e84f9339961542de6dbbe96ca80f8270f`; `git diff --binary 9f56206b0838ae14bb35bb7176e15818e9997230..HEAD -- src/ test/ scripts/ docs/w30-r12-salience-kv-active-unlearning-prereg.md` is `0` bytes; `0` altered table values; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W30-R12-SALIENCE-KV-UNLEARNING`, `claudeAgent/claude-sonnet-5-5`, **`723 passed, 0 failed, 0 skipped in 452.39s`** VPS Linux CPU; closes prior `M1`/`L1`/`L2` from `VPS-AUDIT-CLAUDE-W30-R12-SALIENCE-KV-UNLEARNING` [`0/0/1/2`, `723 passed in 412.68s`]; Codex remediation `723 passed in 693.79s` Host R WSL1 `Ubuntu`)

# PR Title: `R12b` × `I#48`: Trust-Gated `SalienceKV` Slot Eviction / Supersession in Continual Unlearning (Honest Null)

## Summary & Held-Out Results (`(28501, 28512, 28523, 28534, 28545)`, `wall = 664.9 s` / `11m 05s`, `75` trajectories / `150` cadence rows, `--workers 4`, `nice -n 10`, `width = 48`, `24`-fact corpus, `df = 4`)
Evaluates trust-gated slot eviction / supersession on the `SalienceKVSWABlock` KV bank (`112,931` vs `115,046` params, `1.873%` spread, exact `0.0` future-token causality and `0.0` label-permutation invariance) behind a single-attempt `O_EXCL` lock (`runs/held_out_w30_r12_salience_kv.lock`):

- **Safety & Mechanism Accounting:** Trust-gated eviction removed **`39` obsolete KV slots** across cumulative `10x` (`3 × 13` per regime; `6/15` intervention trajectories had an eviction and `9/15` had no resident slot to evict in the untracked Host R `runs/` log) with **`0` wrong or stale pooled writes**, **`7,100/7,100` genuine arrival selections** at `10x`, peak preservation sidecar **`222 B <= 1,024 B`** (including `128 B` KV tags), and matched wake/sleep token budgets.
- **Honest Null Confirmatory Outcome (`0/4` confirmatory Holm, `0/22` exploratory Holm):** Under `5x` repeated stale arrivals, trust-gated eviction vs `KV R12b` control yielded **`25.0%`** vs **`25.0%`** revised recall and **`12.5%`** vs **`10.0%`** obsolete recall (**`P1 = +2.50 pp`**, 95% Paired CI `[−4.44, +9.44]`, **`p_holm = 0.8713`**). On `KV R12b` vs `KV R12`, `10.0%` vs `15.0%` obsolete came with unchanged-panel recall of `30.0%` vs `38.75%`. At `10x`, eviction vs `KV R12b` shifted revised recall `42.5% -> 40.0%` and obsolete `2.5% -> 5.0%` with unchanged recall `43.75%` vs `43.75%` (`IFR 0.794` vs `0.787`).
- **Low-Baseline Regime Scope:** Across this compact width-48 / 24-fact matrix, `salience_kv` arms trailed `tmt0` (`25.0%` vs `57.5%` revised at `5x`; `40.0–47.5%` vs `92.5–95.0%` at `10x`; unchanged-panel `28.75–50.0%` for KV vs `81.25–100%` for `tmt0`). The cause of the gap (e.g., ~16-slot bank, 4-dim heads, or width-48 capacity limits) was **not** tested, so the eviction null applies specifically to this low-baseline setting.

## Non-Blocking Audit Disclosure (`0/0/0/1` Low)
- **`L1` (`docs/w30-r12-salience-kv-active-unlearning.md`):** Most `tmt0` unchanged-panel rows fall in `87–100%` (`10/12` rows); the two lower rows in the committed table are `contested-fresh 5x tmt0+R12` (`86.25%`) and `false-high-spoof 5x tmt0+R12` (`81.25%`).

## LF-Normalized SHA-256 Digest Manifest (`9f56206b0838ae14bb35bb7176e15818e9997230`, `6/6` Verified)
- `docs/w30-r12-salience-kv-active-unlearning-prereg.md`: `8137f1c3e0b27ba9a1adbeaecb926246f6c09f430be29d667c559071d37cb1a3`
- `scripts/report_w30_unlearning.py`: `f1638ed9e68e7b5d4583e8fde5f32d2c41d01c58b3d462d68b20d2b8084e46f0`
- `scripts/run_w30_unlearning.py`: `01593cf85f2a2f356e92696948346f3b9d5cbb6e7587c67a6b61118e34c7a323`
- `src/tmt/model/w30_fact_kv.py`: `087822b2a11e61d0b57179e52fbfd85fb4daf9b5fa635ba892ab74ef5401004a`
- `src/tmt/runtime/w30_unlearning.py`: `2f86cec78a59ed5ccf5aae6b826f13ff4687a45af8d84a4fdefc80573c5fe09d`
- `test/runtime/test_w30_unlearning.py`: `d430026fe9541c8fb18203d7861c4313767cff3b64de37e5abcd07fca7189e13`
