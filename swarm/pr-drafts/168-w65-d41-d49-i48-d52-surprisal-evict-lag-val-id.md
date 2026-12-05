> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `77743f50c0db9a0b5a5eb6327f1924520d30b78b` *(1-file report-only child of freeze `ad203d8367fe256104ea22c27db6123247faadd7`, certified Showcase base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `6`-file Showcase diff; exact `1`-file freeze diff; `0`-byte diff on prereg/model/runtime/script/test vs freeze; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`9/10`, `0 Blocker / 0 Major / 0 Minor / 4 Info`)** (`VPS-AUDIT-CLAUDE-W65`, `mcp:launch:9451551f093250a3c878b37ead95c3027f47ab56a177396a23554674eeec0e21`, `claudeAgent/claude-sonnet-5-5 medium`, live `--mode audit` `exit 0` against VPS `/var/tmp` evidence pins max error `1.11e-15`, independent stdlib closed-form odd-df Student-t/Holm recompute of all `48` cells + `96` recall + `12` prose tests max deviation `1.3e-14` recall / `1.8e-15` prose, exact `controls_sha256` reproduction [max untrained `33.71%`], `0.0` future-token influence across all 6 arms in float32 & float64, bitwise `w60_ref` parity, Day-1 `_terminate_pool`/lineage/CLI hygiene verified, `78 passed` under both `umask 0077` and `umask 0022`, `test/model/test_model.py::test_optimizer_traces_once 1 passed`, and **`4,838 passed, 0 failed, 0 skipped` in `19m 07s`** natively on Linux VPS CPU)

# PR Title: `D#41 × D#49 × I#48 × D#52`: Vectorized Backbone-Surprisal Hard 1-Slot Eviction & Lagged Tied-QK + Val-ID in Real `V = 1,025` BPE + Tied `ResHead` (`600` Updates, `tau_overwrite = 0.75`, `n = 8`)

## Summary & Held-Out Results (`(10007001, 10007012, 10007023, 10007034, 10007045, 10007056, 10007067, 10007078)`, `n = 8`, `df = 7`, `1,585.326 s <= 2,400 s` [proj `1,770.938 s`], `600` Updates, `tau_overwrite = 0.75` selected on dev `8888001..8888023`)
Wave 65 (`feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id`) tests a 2×2 factorial (`surprisal_evict × lag_qk_val_id`) at strictly matched **`16,988` parameters** across all four Soft-KV arms (`surprisal_evict`: vectorized strictly-causal next-token surprise from the model's backbone & tied `ResHead` driving hard 1-slot eviction above dev-selected `tau_overwrite = 0.75`; `lag_qk_val_id`: causal contextual lagged write key + bare tied query + W63 value-identity residual over `600` updates):
1. **Clean Negative Result Ruling Out Full-Vocab Backbone-Surprisal Hard Eviction in BPE Prose:** Joint `reshead_soft_kv_s16_surprisal_evict_lag_qk_val_id` averaged **`25.23%`** beyond-window recall (`+0.628 pp` vs `reshead_soft_kv_s16_w60_ref`'s `24.60%`, 95% CI `[-0.213, +1.469]`, `Holm p = 1`, `8/8` collapsed), missing the recall, collapse, and primary gates. Standalone `surprisal_evict` averaged `24.96%` (`8/8` collapsed) and `lag_qk_val_id` averaged `24.88%` (`8/8` collapsed), while the supervised oracle `sup_inplace_s16_reshead` scored **`100.00%`** (`0/8` collapsed). Full-vocab surprise computation doubled per-cell wall cost (capping calibration at `600` updates) and prioritized high-entropy real BPE prose tokens (`~4.5–6.5 nats`) over 4-choice value tokens (`<= ln(4) = 1.39 nats`).
2. **Prose BPB, State Accounting & Transparent Disclosures:** Joint prose BPB was **`3.47002 BPB`** (passing the one-sided 90% prose UCB vs `pure_gdn_untied` at `+0.012731` while failing vs `reshead_soft_kv_s16_w60_ref` at `+0.110485`). All four Soft-KV arms strictly matched **`16,988` parameters** with disclosed associative streaming state (`1,528 B` `w60_ref`, `1,593 B` `lag_qk_val_id`, `1,649 B` `surprisal_evict`, `1,713 B` joint, `1,536 B` oracle; controls max untrained recall `33.71% <= 45%`). Both the float32 sequence-vs-streaming surprise difference (`4.77e-7` to `9.54e-7` nats from inherited GDN evaluation order) and Factor B's bare tied query vs contextual write key initialization difference are disclosed honestly.

### Held-Out Summary Table (`n = 8`, `df = 7`, `600` Updates, `tau_overwrite = 0.75`, `10007001..10007078`)
| Arm | Params | Assoc. Bytes | `25–156` Recall | Prose BPB | Collapsed |
|---|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `31,087` | `0` | `24.29%` | `3.49567` | `8/8` |
| `reshead_soft_kv_s16_w60_ref` | `16,988` | `1,528` | `24.60%` | `3.39477` | `8/8` |
| `reshead_soft_kv_s16_surprisal_evict` | `16,988` | `1,649` | `24.96%` | `3.43870` | `8/8` |
| `reshead_soft_kv_s16_lag_qk_val_id` | `16,988` | `1,593` | `24.88%` | **`3.38739`** | `8/8` |
| `reshead_soft_kv_s16_surprisal_evict_lag_qk_val_id` *(primary)* | `16,988` | `1,713` | `25.23%` | `3.47002` | `8/8` |
| `sup_inplace_s16_reshead` *(oracle)* | `16,988` | `1,536` | **`100.00%`** | `3.41166` | **`0/8`** |

## Cross-Family Audit Verification & Info Notes (`APPROVED`, `9/10`, `0/0/0/4`)
- **Independent Verification (`VPS-AUDIT-CLAUDE-W65`):** `claudeAgent/claude-sonnet-5-5 medium` verified exact ancestry (`e58ef9e9 -> ad203d83 -> 77743f50`), `0`-byte freeze diff across all 5 frozen files, author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, zero `Co-Authored-By` trailers or `.local` emails, BOM-free LF and Git mode `100644` on all 6 files, bitwise `w60_ref` parity, `0.0` future-token influence at 6 cut points across all 6 arms in float32 & float64 (zero and noisy params), Day-1 `_terminate_pool` escalation / closure lineage / CLI (`--mode audit --out ''` exit `2`) / `type(verify_published) is bool` / `& 0o511 == 0o400` hygiene, live `--mode audit` (`exit 0`, byte-for-byte payload reconstruction, max Holm error `1.11e-15`), independent stdlib closed-form odd-df Student-t/Holm recomputation of all `48` cells + `96` recall + `12` prose tests + prose UCB90 bounds (max deviation `1.3e-14` recall, `1.8e-15` prose), exact 2-worker `controls_sha256` reproduction (`2c1c3c22...`, max untrained recall `33.71%`), `78 passed` under both `umask 0077` & `umask 0022`, `test_optimizer_traces_once 1 passed`, and **`4,838 passed, 0 failed, 0 skipped` in `19m 07s`** natively on Linux VPS CPU.
- **Non-Blocking Info Notes (`4` Info, `0` Blocker / `0` Major / `0` Minor):**
  1. `I1`: `--mode controls` CLI pins the controls output path and requires `nice -n 10` (literal `nice -n 15` CLI invocation is rejected by design; audit reproduced exact `controls_sha256` in a clean `/tmp` `0700` dir via in-process wrapper at `nice -n 15` and cleaned up cleanly).
  2. `I2`: Report states bitwise surprise parity was not established without quoting the `4.77e-7` to `9.54e-7` nats float32 rounding gap verified in tests.
  3. `I3`: `0o511` mask checks owner + execute bits matching `"owner-readable and non-executable"`.
  4. `I4`: Clean null result (`+0.628 pp` over `w60_ref`, CI `[-0.213, +1.469]`) with `100%` oracle validating benchmark integrity.

## Verified LF SHA-256 Manifest (`77743f50c0db9a0b5a5eb6327f1924520d30b78b`)
- **Freeze Commit:** `ad203d8367fe256104ea22c27db6123247faadd7` (direct child of certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w65-surprisal-evict-lag-val-id*`, live `--mode audit` `exit 0`, independent stdlib recompute max deviation `1.3e-14` recall / `1.8e-15` prose):**
  - `journal_sha256`: `240c8760eb7ca4c1b4f90669a066c3ffe009a4063503f9c4a10e0131315ae5f8`
  - `payload_sha256`: `4ff7997a69a2bb660e0040d44fafdaeec93e5ce12469d4adc24f85ae9a47d5e0`
  - `controls_sha256`: `2c1c3c225a83501853d9eb0765838010fe0d6941022e85a6f352007c12cc3485`
  - `calibration_sha256`: `777b4631d2b34c8b26fe2f7ace739bc1bb5ab8099877d910ceb39567bd845d32`
- **Tracked HEAD Files (`77743f50c0db9a0b5a5eb6327f1924520d30b78b`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id-prereg.md`: `a3ecc3b65f01379dc9815e9d4044dcc25c2140e6ee37ca4c49681bf28523404d`
  - `docs/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id.md`: `bd3abfe044e4f4d06e371926efe811505e8897650cb75000ce3aba4aede5c284`
  - `scripts/run_w65_surprisal_evict_lag_val_id.py`: `fd9499e41cc63bd39e17b9285e47493f13361b879115d143ccf6e1caebba7490`
  - `src/tmt/model/w65_surprisal_evict_lag_val_id.py`: `ab8cc1db81712bd2ec8820042d724f08783abb8953b9d75874eed12f8d09e5e1`
  - `src/tmt/runtime/w65_surprisal_evict_lag_val_id.py`: `b2b3de6f757212ab9e9bb0812ae089896513ae27d35bae42e08e5247bdac1818`
  - `test/runtime/test_w65_surprisal_evict_lag_val_id.py`: `ba5058802dab5ac639be6898f3f43125c1e7a99097ea7b41081bbfb77cb88989`
