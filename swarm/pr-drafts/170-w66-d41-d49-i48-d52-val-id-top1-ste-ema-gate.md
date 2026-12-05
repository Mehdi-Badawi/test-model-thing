> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate-v2` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `1bd96d56555c46fcc3fbcbb581181729c869e6b6` *(1-file report-only child directly over immutable freeze `eddd30aab420b80b654c22d8de2dc913276aef37`, certified Showcase base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files vs both `eddd30aa` & prior report `a8c93134bf055b3bddece9386ce571a7ee5fb70d`; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`10/10`, `0 Blocker / 0 Major / 0 Minor / 0 Info`)** (`VPS-REAUDIT-CODEX-W66`, `mcp:launch:fa1f39e6927afea4bbe85b777e59109b1b315e4798473a652cc7e044c4ce3841`, `codex/gpt-6.2-sol medium serviceTier=default`, verifying clean closure of both minor doc items `m1` & `m2` from `VPS-AUDIT-CODEX-W66` `mcp:launch:c69327865896e7940f3f0c1f664b4f9a531044d7821564df590980dc504e3976` which already passed **`4,849 passed, 0 failed, 0 skipped` in `18m 33s`** on the exact `0`-byte-identical frozen code; live `--mode audit` `exit 0` reproducing pinned payload `70bc08b2d338eec4ceafb6ef69782c36ad1f9468660780ea5224bc5145fd1941` byte-for-byte [`max error 1.11e-15`], stdlib recomputation of `48` cells + `96` recall + `12` prose tests [`5.55e-16` / `1.12e-15`], exact `controls_sha256` `265967ed...`, bitwise W63 parity, `0.0` future-token influence across all 16 causality cases, `89 passed, 0 skipped` under both `umask 0077` & `umask 0022`, `test/model/test_model.py::test_optimizer_traces_once 1 passed`)

# PR Title: `D#41 × D#49 × I#48 × D#52`: Straight-Through Top-1 Slot Routing & Causal EMA-Centered Sparse Write Gate over `val_id` in Real `V = 1,025` BPE + Tied `ResHead` (`1,000` Updates, `n = 8`)

## Summary & Held-Out Results (`(10008001..10008078)`, `n = 8`, `df = 7`, `1,856.98 s <= 2,400 s`, `1,000` Updates, `gamma_gate = 2.0`, `b_gate = -2.0`)
Wave 66 (`feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate-v2`) tests a 2×2 factorial (`top1_ste × ema_gate`) over Wave 63's `val_id` Soft-KV baseline at strictly matched **`16,988` parameters** across all four Soft-KV arms (`top1_ste`: straight-through top-1 discrete slot routing eliminating `1/16` soft attention dilution; `ema_gate`: causal EMA-centered sparse write gate preventing gate collapse):
1. **Strong Single-Factor Escape Gains Yet Null Joint Factorial vs `val_id` (`Holm p = 1.0` Across Tested Soft-KV Comparisons):** Straight-through **`val_id_top1_ste`** surged **`+14.46 pp`** over `val_id` to **`39.33%`** beyond-window recall (`3/8` seeds escaping at `88.24%`, `64.39%`, `34.88%`; `3.38253 BPB`, `16,988` params, `1,528 B`), and **`val_id_ema_gate`** lifted **`+5.20 pp`** to **`30.07%`** (`65.26%` peak single-seed breakout and best prose **`3.36578 BPB`**, `1,532 B`). However, combining both factors in **`val_id_top1_ste_ema_gate`** scored `24.77%` / `3.39030 BPB` (`8/8` collapsed, interaction `-19.76 pp`), missing the primary factorial gate (`Holm p = 1.0` across all 8 recall metrics for tested Soft-KV comparisons vs `val_id`).
2. **Scoped Significance & Supervised Skyline:** Supervised oracle `sup_inplace_s16_reshead` scored **`100.00%`** beyond-window recall (`0/8` collapsed) and remained Holm-significant over `val_id` across all 8 recall metrics (`p = 4.671653863616788e-15` beyond-window). Controls max untrained recall was `30.49%` (`controls_sha256` `265967ed...`).

### Held-Out Summary Table (`n = 8`, `df = 7`, `1,000` Updates, `10008001..10008078`)
| Arm | Params | Assoc. Bytes | `25–156` Recall | Prose BPB | Notes |
|---|---:|---:|---:|---:|---|
| `pure_gdn_untied` | — | `0` | `24.98%` | — | No Soft-KV control |
| `val_id` *(baseline)* | `16,988` | — | `24.88%` | — | W63 Soft-KV reference |
| **`val_id_top1_ste`** | `16,988` | `1,528` | **`39.33%`** | `3.38253` | `3/8` escaping (`88.24%` / `64.39%` / `34.88%`) |
| **`val_id_ema_gate`** | `16,988` | `1,532` | `30.07%` | **`3.36578`** | Peak seed `65.26%`; best prose |
| `val_id_top1_ste_ema_gate` *(primary)* | `16,988` | — | `24.77%` | `3.39030` | `8/8` collapsed (`-19.76 pp` interaction) |
| `sup_inplace_s16_reshead` *(oracle)* | `16,988` | — | **`100.00%`** | — | `Holm p = 4.67e-15` vs `val_id` |

## Cross-Family Closure Audit & Remediation (`APPROVED`, `10/10`, `0/0/0/0`)
- **Initial Audit (`VPS-AUDIT-CODEX-W66` on `a8c93134`, `9/10`, `0/0/2/0`):** Passed all technical, parity, causality, audit-mode, stdlib-recompute, and full-suite checks (**`4,849 passed, 0 failed, 0 skipped` in `18m 33s`** natively on Linux VPS CPU), flagging only two minor documentation clarifications (`m1`, `m2`).
- **Doc Remediation (`VPS-W66-FIX-CLAUDE-DOC-ERRATUM` -> `1bd96d56`) & Closure Re-Audit (`VPS-REAUDIT-CODEX-W66` -> `APPROVED 10/10`, `0/0/0/0`):**
  1. **`m1` Closed (`docs/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate.md:5`):** Report summary sentence strictly scopes the null-significance claim to tested Soft-KV comparisons vs `val_id` and explicitly discloses that supervised oracle `sup_inplace_s16_reshead` vs `val_id` was Holm-significant across all 8 recall metrics (`p = 4.67e-15` beyond-window).
  2. **`m2` Closed (`docs/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate.md:84`):** Added `## Post-Freeze Preregistration Erratum` clarifying that immutable `prereg.md:3` (`eddd30aa`) cites `1 - gate/16` as the uniform-routing special case while frozen code retains `1 - gate * softmax(logits)[slot]`.
  3. **Targeted Closure Checks on `1bd96d56`:** Verified `0 B` diff across all 5 frozen files vs both `eddd30aa` and `a8c93134`, BOM-free LF across all 6 files, live `--mode audit` `exit 0` (`max error 1.11e-15`, payload SHA-256 `70bc08b2...`), `89 passed, 0 skipped` under both `umask 0077` & `umask 0022`, and `test_optimizer_traces_once 1 passed, 4 deselected`.

## Verified LF SHA-256 Manifest (`1bd96d56555c46fcc3fbcbb581181729c869e6b6`)
- **Freeze Commit:** `eddd30aab420b80b654c22d8de2dc913276aef37` (direct child of certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w66-val-id-top1-ste-ema-gate*`, live `--mode audit` `exit 0`, stdlib max error `5.55e-16` / `1.12e-15`):**
  - `journal_sha256`: `aa8cf9d71007cbc3981830a00defea55962db0a524c69e588d9348f7cea87eb0`
  - `payload_sha256`: `70bc08b2d338eec4ceafb6ef69782c36ad1f9468660780ea5224bc5145fd1941`
  - `controls_sha256`: `265967edcfe20030ed4753a0ebbc509b9f862440b012e28e1d374fd73278d55f`
  - `calibration_sha256`: `94b58a6212311006889b0f6c80563389adff542c95dbe5b93f213d115867616b`
- **Tracked HEAD Files (`1bd96d56555c46fcc3fbcbb581181729c869e6b6`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `src/tmt/model/w66_val_id_top1_ste_ema_gate.py`: `d88b5f6f906531404e9baed7dfb5fa6f8a0b01cdbcd4f066f578bbe843eceaa8`
  - `src/tmt/runtime/w66_val_id_top1_ste_ema_gate.py`: `08c832c47a28c35d06c057e811c31be004b574422c1a901fa697b9a3c30f4da8`
  - `scripts/run_w66_val_id_top1_ste_ema_gate.py`: `206836202332f903bd8f853c6ab8cf8600f0982cbdb76f70cbd450371d0e712f`
  - `test/runtime/test_w66_val_id_top1_ste_ema_gate.py`: `7f84d58db328acd4c182520ac8edef430e7c283e5b0257e270cf4ee383f60e60`
  - `docs/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate-prereg.md`: `c571987d01f12b59e617862f7ed2c22193634804251a7f9599184fa7f22092c8`
  - `docs/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate.md`: `4a3b83044c92fb8e65b743998b77bf4efdfff2599517480478ddb46175fa6955`
