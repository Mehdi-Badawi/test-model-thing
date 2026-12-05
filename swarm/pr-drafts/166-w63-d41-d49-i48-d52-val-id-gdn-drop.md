> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w63-d41-d49-i48-d52-val-id-gdn-drop` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `543221fc7963636109c916948a946a36a3d66e7b` *(1-file report-only child of freeze `b5e686ecef5c1c4c83258f4123c4b21ffe991ef7`, certified Showcase base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `6`-file Showcase diff; exact `1`-file freeze diff; `0`-byte diff on prereg/model/runtime/script/test vs freeze; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`9/10`, `0 Blocker / 0 Major / 2 Minor / 3 Info`)** (`VPS-AUDIT-CLAUDE-W63`, `mcp:51211265-9ce3-487b-8ecf-73c1ddcacc82`, `claudeAgent/claude-sonnet-5-5 medium`, live `--mode audit` `exit 0` against VPS `/var/tmp` evidence pins, full independent pure-Python recompute of all `48` cells + `96+12` Holm tests max error `4.44e-16`, exact `controls_sha256`, **`4,799 passed in 1278.11s`** natively on Linux VPS CPU with `0` failures and `0` skips, `test/model/test_model.py::test_optimizer_traces_once 1 passed`, `umask 0077`: `39 passed`, `umask 0022`: `39 passed`)

# PR Title: `D#41 × D#49 × I#48 × D#52`: Value-Identity Residual Readout & Recall-Only Local GDN Trunk Dropout in Real `V = 1,025` BPE + Tied `ResHead` (`val_id` `43.88%` / `+18.83 pp`, `1,100` Updates, `n = 8`)

## Summary & Held-Out Results (`(10002001, 10002012, 10002023, 10002034, 10002045, 10002056, 10002067, 10002078)`, `n = 8`, `df = 7`, `2,290.447 s <= 2,400 s`, `1,100` Updates, `p_drop = 0.75`)
Wave 63 (`feat/w63-d41-d49-i48-d52-val-id-gdn-drop`) tests an exact zero-extra-parameter 2×2 factorial (`val_id × gdn_drop`) at strictly matched **`16,988` parameters and `1,528 B` associative state** across all four Soft-KV arms (Option 2 6-coordinate value-identity residual: zero-init `v`/`out` weights, `v = h[..., :6] + self.v(h)`, `mem_out = pad(read_vec, +8) + self.out(read_vec)`, preserving bit-for-bit `w60_ref` parity; paired with recall-only GDN trunk dropout at `p_drop = 0.75` selected on dev `8888001..8888023`):
1. **Value-Identity Residual (`val_id`) Broke Out to `43.88%` (`+18.826 pp` vs `w60_ref`), While GDN Dropout Hurt:** Removing zero step-0 value-readout alignment allowed `reshead_soft_kv_s16_val_id` to escape the initial saddle on `2/8` held-out seeds (`6/8 < 40%`), lifting mean beyond-window recall to **`43.88%`** (`+18.826 pp` vs `w60_ref`'s `25.05%`, `Holm p = 1`) and improving prose BPB to `3.37656` (vs `3.38705` on `w60_ref` and `3.62709` on `pure_gdn_untied`). Conversely, recall-only GDN trunk dropout (`p_drop = 0.75`) destabilized recall (`gdn_drop`: `24.86%`, `8/8 < 40%`; primary `val_id+gdn_drop`: `26.04%`, `8/8 < 40%`), demonstrating cleanly that value-readout alignment—not local GDN suppression—unlocked escape.
2. **Honest Primary Gate Outcome:** The joint primary arm `reshead_soft_kv_s16_val_id_gdn_drop` achieved the lowest prose BPB (**`3.36299 BPB`**, passing both paired 90% prose BPB upper bounds) but scored `26.04%` beyond-window recall (`8/8 < 40%`), failing the recall clauses of the preregistered joint gate. `sup_inplace_s16_reshead` scored `100.00%` (`0/8 < 40%`, `3.40037 BPB`).

### Held-Out Summary Table (`n = 8`, `df = 7`, `1,100` Updates, `10002001..10002078`)
| Arm | Params | Assoc. Bytes | `25–156` Recall | Prose BPB | Seeds `< 40%` |
|---|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `31,087` | `0` | `25.06%` | `3.62709` | `8/8` |
| `reshead_soft_kv_s16_w60_ref` | `16,988` | `1,528` | `25.05%` | `3.38705` | `8/8` |
| `reshead_soft_kv_s16_val_id` | `16,988` | `1,528` | **`43.88%`** | `3.37656` | **`6/8`** |
| `reshead_soft_kv_s16_gdn_drop` | `16,988` | `1,528` | `24.86%` | `3.40200` | `8/8` |
| `reshead_soft_kv_s16_val_id_gdn_drop` *(primary)* | `16,988` | `1,528` | `26.04%` | **`3.36299`** | `8/8` |
| `sup_inplace_s16_reshead` *(oracle)* | `16,988` | `1,536` | **`100.00%`** | `3.40037` | **`0/8`** |

## Cross-Family Audit & Non-Blocking Disclosures (`APPROVED`, `9/10`, `0/0/2/3`)
- **Independent Verification (`VPS-AUDIT-CLAUDE-W63`):** `claudeAgent/claude-sonnet-5-5 medium` verified exact ancestry (`e58ef9e9 -> b5e686ec -> 543221fc`), `0`-byte freeze diff across all 5 frozen files, bit-for-bit `w60_ref` param/loss/grad parity, recall-only `gdn_drop` (`recall_scale = None` on prose/eval), strict `is not None` CLI checks, `type(verify_published) is bool`, live `--mode audit` (`exit 0`, byte-for-byte payload match), independent pure-Python recomputation of all 48 cells & `96+12` Holm tests (max error `4.44e-16`), `controls_sha256` reproduction (max untrained `30.67%`), `39 passed` (`umask 0077` & `0022`), `test_optimizer_traces_once 1 passed`, and **`4,799 passed in 1278.11s`** (`0` failed, `0` skipped) on native VPS Linux CPU.
- **Non-Blocking Minor Disclosures (`2` Minor, `0` Blocker/Major):**
  1. `m1`: `shutdown_pool` calls `terminate_workers()` without follow-up `kill_workers()`/`kill()` escalation on Python 3.14 (unused on Linux VPS Py3.12; later fixed via `_terminate_pool` in W61 `ace4ed00` and inherited in W64+).
  2. `m2`: `_verify_report_digests` enforces `HEAD` as a direct child of freeze (strict and safe for report-commit audits, brittle if follow-up closure commits are stacked later).

## Verified LF SHA-256 Manifest (`543221fc7963636109c916948a946a36a3d66e7b`)
- **Freeze Commit:** `b5e686ecef5c1c4c83258f4123c4b21ffe991ef7` (direct child of certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w63-*`, live `--mode audit` `exit 0`, independent recompute max abs error `4.44e-16`):**
  - `journal_sha256`: `bcfd71163586cd7d1c498e405657c91178d212f25d3d29b18f536c0ed9272ecf`
  - `payload_sha256`: `992fd290b0f4b4639d4e85ccaedb8bbaf2226334514fabab5a6352394cf638d7`
  - `controls_sha256`: `c465f17bbd7c5a25119499fa693174a0ddfc82334d461664ad925b0d5018e0b3`
  - `calibration_sha256`: `bee50b0bcfc853e43608dbcb8b949ee4ccb8c0e300ef79f3c07f552b15de6d2d`
- **Tracked HEAD Files (`543221fc7963636109c916948a946a36a3d66e7b`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w63-d41-d49-i48-d52-val-id-gdn-drop-prereg.md`: `3c8dcc09b61b14b4b4eea8111d5d6713a9a24a70241953feb713b4f655b775c2`
  - `docs/w63-d41-d49-i48-d52-val-id-gdn-drop.md`: `c3bd40b381689a9914d3cd6d89b4f3af30a3e4fc86fd219ebf6810ff4d82b6d5`
  - `scripts/run_w63_val_id_gdn_drop.py`: `a482f80bf208554a609ed325fc9ff2e713b1a81a90895ff26436b75d60e8a64b`
  - `src/tmt/model/w63_val_id_gdn_drop.py`: `93bf97d6d34bb8a49bb4839098f420d5a49bf1890a533ac4ab7102d7b0bbf763`
  - `src/tmt/runtime/w63_val_id_gdn_drop.py`: `53dae8a15113ea23e7e6218e8d6a9f60ab5e9a13f3a06e146938dc8d568059a0`
  - `test/runtime/test_w63_val_id_gdn_drop.py`: `89a7b195550038c5dbe4419415357079d1f683f57016d14a159b06bafae88ee8`
