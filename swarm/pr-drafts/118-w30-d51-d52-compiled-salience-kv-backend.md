> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w30-d51-d52-compiled-salience-kv-backend` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `d24544a5709bd9e0b1c2f16ef7847faa30d586da` *(report commit over freeze `f3a163dceec0a630847be7c13216f1b2db552391` and showcase base `origin/mehdi/research-showcase` @ `35c8e37e84f9339961542de6dbbe96ca80f8270f`; `git diff --binary f3a163dceec0a630847be7c13216f1b2db552391..HEAD -- src/ test/ scripts/ docs/w30-d51-d52-compiled-salience-kv-backend-prereg.md` is `0` bytes; `0` `.local` emails across `35c8e37e..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W30-D51-D52-COMPILED-SALIENCE-KV`, `claudeAgent/claude-sonnet-5-5`, **`729 passed, 0 failed, 0 skipped in 445.63s (0:07:25)`** VPS Linux CPU with `PYTHONPATH=$PWD/src`; verified `0.0` future-token causality across salience/slot/stride and generic/compiled, `0.0` forward delta / `<= 3.6e-7` step delta vs Wave 29 eager, bounded `OrderedDict(max_cache_size=64)` LRU compile cache + `0` fallbacks, `O_EXCL` held-out lock + `output.exists()` + `write_json(exclusive=True)`, all `14/14` LF freeze SHA-256 digests, and all `33` paired `df=4` Holm contrasts; Codex author `729 passed` pre- & post-report Host R WSL1 `Ubuntu`)

# PR Title: `D#51` × `D#52`: Compiled Fixed-Buffer `BackendOps` Dispatch for `SalienceKVSWABlock`

## Summary & Held-Out Results (`(28201, 28212, 28223, 28234, 28245)`, `wall = 5,281.1 s`, `workers = 2`, `nice -n 10`, MLX `0.32.5` CPU)
Unifying Wave 28's `BackendOps` dispatch (`241724ad`, [PR Draft #113](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/113-w28-d51-ops-backend-dispatch.md)) with Wave 29's `SalienceKVSWABlock` (`3f988770`, [PR Draft #116](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/116-w29-i48-d52-content-addressed-kv-swa.md)) adds opt-in pre-allocated fixed-capacity slot buffers (`_fixed_buffer` / `fixed_backend`) and compiled salience step kernels with a bounded `OrderedDict(max_cache_size=64)` LRU cache while keeping default `SalienceKVSWABlock` / `BackendOps` behavior backward-compatible:

- **End-to-End Streaming Eval (`df = 4` Holm):** Compiled fixed-buffer salience streamed at **`206.7 tok/s`** overall versus **`110.4`** for Wave 29 eager (**`+87.2%`**, faster on `5/5` seeds, mean `+96.3 tok/s`, `95% CI [7.0, 185.5]`, `p_holm = 0.08403`) and **`178.2`** for dense SWA (**`+16.0%`**, mean `+28.5 tok/s`, `95% CI [−53.9, 110.9]`, `p_holm = 0.39122`, inconclusive on shared Host R).
- **Controlled Suite A (`5`-Seed Medians across `B in {1, 8, 32}`, `T in {64, 128, 192}`):**
  - At `B = 1` (`T = 64` shown; full `3`-length sweep in `docs/w30-d51-d52-compiled-salience-kv-backend.md`): compiled fixed-buffer reached **`713.6 tok/s`** vs **`331.5`** Wave 29 eager (**`2.153x`**), though it still trailed dense generic **`777.5`** by `−4.5% to −9.8%` across lengths (`0.902–0.955x` dense).
  - At `B = 8`: compiled fixed-buffer reached **`5,864.7 tok/s`** (**`3.338x`** eager, **`1.66–1.95x`** dense).
  - At `B = 32`: compiled fixed-buffer reached **`20,850.3 tok/s`** (**`5.042x`** eager, **`3.65–3.76x`** dense) while lowering incremental step allocator peak at `B = 32, T = 192` from **`1,949 KiB`** to **`1,471 KiB`** (persistent `B = 1, T = 128` step state rises `9.2 -> 39.6 KiB` for packed projections).
- **Recall, Prose BPB & Numerical Parity (Honest Disclosures):**
  - Compiled and Wave 29 eager salience matched across **`35/35` seed × span measurements** and averaged **`84.74%`** beyond-window recall (missing the `99%` point-estimate gate due to shared weak seeds `28212` `49.48%` and `28245` `76.56%`; identical **`0.43659`** mean prose BPB).
  - Observed fallback dispatches = **`0`**.
  - Block tests pass exact `0.0` future-token causality and `<= 1e-5` forward/gradient parity (independent VPS audit: `0.0` fwd delta, `<= 3.6e-7` step delta vs eager). Trained full-stack step-vs-batch logits reached a maximum delta of **`1.34e-5`** in the compiled/dense arms (`1.43e-5` eager, report-only diagnostic) with `35/35` sampled probe decisions matching.

## Non-Blocking Audit Disclosures (`0/0/0/2` Low)
1. **`L1` (`docs/w30-d51-d52-compiled-salience-kv-backend.md:15`):** Clarify that the `<= 1e-5` preregistered parity gate applies to block-level backend tests, whereas the `1.34e-5` and `1.43e-5` trained full-stack step/batch logit deltas are report-only diagnostics.
2. **`L2` (`docs/w30-d51-d52-compiled-salience-kv-backend.md:12`):** The `+87.2%` streaming mean reflects noisy shared-host timings (`28.7–317.0 tok/s`, with seed `28234` at `28.7` eager vs `231.7` compiled), already properly hedged with `p_holm = 0.084`.

## LF-Normalized SHA-256 Digest Manifest (`f3a163dceec0a630847be7c13216f1b2db552391`, `14/14` Verified)
- `docs/w30-d51-d52-compiled-salience-kv-backend-prereg.md`: `9555a2d3fddbf981486c6513c5d5bafe54c4e9bc6180c8ac08180fc72a7d7004`
- `scripts/w30_salience_backend_report.py`: `328d1f6d1155bb9afb13697b3f7978fd9e5c302b589d5aec0025a05a99577a56`
- `scripts/w30_salience_backend_run.py`: `73588f832de21b553a096f87a78236bd49e2c684fd64e7bfa0fc73bf90231ce4`
- `src/tmt/model/model.py`: `cc78ca5aeb5a3de2772ff9967e68006ad5e9e0648cd3fdd2bce940a32976d418`
- `src/tmt/model/salience_kv.py`: `ba440dc473948f47f3ea69f5635e37738fdd0a83b18adf8e3f9800a67e09f4f7`
- `src/tmt/ops/__init__.py`: `65d1c41c5da565e39f6e817f18980c40bc67f75fa5ad6288dc8ddd9c99843df2`
- `src/tmt/ops/compiled.py`: `01ebaf2631c4b53fe4989788a18093ca42a58e4bd6f54ea6bf2bcb6ccd412a9e`
- `src/tmt/ops/forward.py`: `58fda65cb7d5bdd859b76aaa5cab11c11fc9b4a63d27177b8734a13adfcfc4e1`
- `src/tmt/ops/generic.py`: `7054a226927e41f7d50ebff259b91cdadbf0487b46f5ca24ee61eace028c380e`
- `src/tmt/ops/registry.py`: `f2ad14aa66ab421655effa4a47e51e1c29f4150aced5109b9ecbed60af9db4c7`
- `src/tmt/ops/salience.py`: `318215b4dd0ffab299effb5616c25ba59c30f4ffcf2eed059164a65f5ac5780b`
- `src/tmt/runtime/w30_salience_backend_benchmark.py`: `d4d4387b12969405d1e62e446a47c779dc304d16f920e9924bc332be0ff41d97`
- `test/model/test_salience_kv_backend.py`: `48eda88e78d460f18c1b023b61dbc39c183030c52528e781198f90dcff42f5b2`
- `test/runtime/test_w30_salience_backend_benchmark.py`: `0d70ce0b257e2d268499e2a4d5dd022168b9416061bd22f7840ca0028e20d90e`
