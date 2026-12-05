> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w71-d41-d49-i48-d52-top1-ste-stabilized-routing` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `ce404594797233ca5bee5fa9207daa3dcb3c9b30` *(1-file report-only child directly over immutable freeze `0e635a45e613e5117400bec2ddc61c4ff9432432`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 2 Minor / 3 Info`)** (`VPS-AUDIT-CLAUDE-W71`, `mcp:f131038e-ee8b-4b10-b0ab-ec9eac26a4b3`, `claudeAgent/claude-sonnet-5-5 medium`, **`4,867/4,867` passed under `nice -n 15` in `19m12s`**; live `--mode audit` `exit 0` reproducing `held_out.json` `22053f72dca62164697bd91c63457a01f989a1ddf18c5a82f1da8ab39080ef6f` byte-for-byte [`max error 1.14e-15`]; `--mode audit --out ''` `exit 2`; independent stdlib recompute across all `126` paired tests [`112` recall + `14` prose] matching within `8.3e-17` means / `7.8e-16` raw p / `1.5e-14` Holm p [Simpson cross-check `3.3e-16`]; `107/107` W71 pytest under `umask 0077` & `0022`; `test_optimizer_traces_once` passed)

# PR Title: `D#41 × D#49 × I#48 × D#52`: Temperature-Annealed Load-Balanced Top-1 STE Routing & Deferred Causal EMA Gate over `val_id_top1_ste` in Real `V = 1,025` BPE + Tied `ResHead` (`n = 8`)

## Summary & Honest Held-Out Results (`(10013001..10013078)`, `n = 8`, `df = 7`, `1,204.442 s <= 2,400 s`, `16,988` Trainable Routing Params)
Wave 71 (`feat/w71-d41-d49-i48-d52-top1-ste-stabilized-routing`) tests a `2x2` factorial (`temp_bal` temperature annealing `2.0 -> 0.5` + `0.05` load-balance entropy loss × `deferred_ema` causal EMA gate mixing `0.0` through `40%` progress to `1.0` from `60%`) over certified Wave 66's `16,988`-trainable-parameter `val_id_top1_ste` Soft-KV module (`31,087` trainable params on untied `Pure GDN` control; `0.0` future-token influence across all `48` held-out cells):

| Arm | Beyond-Window Recall | Seeds `> 40%` / `> 70%` | Prose BPB |
| --- | ---: | ---: | ---: |
| `pure_gdn_untied` (`31,087` params) | `24.75%` | `0 / 0` | `3.45503` |
| `val_id_top1_ste` (`16,988` params) | `28.58%` | `1 / 0` | `3.41729` |
| `val_id_top1_ste_deferred_ema` | `32.04%` | `1 / 0` | `3.51306` |
| `val_id_top1_ste_temp_bal` | `41.92%` | `2 / 2` | `3.42771` |
| `val_id_top1_ste_temp_bal_deferred_ema` (`joint`) | `44.57%` | `4 / 1` | `3.48195` |
| `sup_inplace_s16_reshead` (`oracle`) | `100.00%` | `8 / 8` | `3.41672` |

1. **Preregistered Hypothesis Missed (Negative / Exploratory Outcome):** The `joint` arm gained **`+16.00 pp`** over `val_id_top1_ste` (raw `p = 0.0987`, `Holm p = 1.0`), cleared `4/8 > 40%` and `1/8 > 70%` (mean `44.57% < 65%` threshold), had a **`-0.81 pp`** interaction (`Holm p = 1.0`), and exceeded the `+0.05 BPB` prose tolerance (`90%` upper confidence bounds `+0.118 BPB` vs `val_id_top1_ste` and `+0.063 BPB` vs `pure_gdn_untied`).
2. **Bimodal Seed-Dependent Escapes & `Oracle vs Temp + balance` (`Holm p = 0.10763`):** `joint` escaped ~25% 4-way chance on `4/8` seeds (`61.7%`, `69.8%`, `44.4%`, `83.6%`) and stayed at `23%–25%` on `4/8`. `oracle` significantly beat `val_id_top1_ste` (`+71.42 pp`, `Holm p = 6.8e-7`), `deferred_ema` (`+67.96 pp`, `Holm p = 3.3e-4`), and `joint` (`+55.43 pp`, `Holm p = 0.032`), whereas `oracle` vs `temp_bal` (`+58.08 pp`, raw `p = 0.00127`) gave `Holm p = 0.10763` because `temp_bal` scored `100.00%` on seed `10013001` (exact tie) and `85.64%` on `10013045`, inflating paired-difference variance alongside the `~85x` Holm multiplier.
3. **Prose Cost Direction on `deferred_ema`:** `deferred_ema` trended **`+0.096 BPB`** worse than `val_id_top1_ste` (raw `p = 0.018`, `Holm p = 0.24`), indicating deferred EMA gating did not preserve prose BPB cleanly.

## Audit Findings & Controls (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m2 / I3`)
- **Non-Blocking Findings (`VPS-AUDIT-CLAUDE-W71`):**
  - `m1`: Dev calibration grid on `(c, w)` was flat around 4-way chance (`24.82%`, `25.00%`, `25.00%`), selecting `(1.0, 0.05)` by `0.0006 pp` (disclosed in prereg/report).
  - `m2`: Two-worker held-out wall time ran `1,204.442 s` (11% above the `1,085.7 s` dev projection and `1,100 s` target, well inside the `2,400 s` cap; disclosed in report).
  - `I1`: Private `0700` staging dir holds `-rw-------` scratch helper scripts/logs alongside the 4 evidence files outside the repo.
  - `I2`: Hand-typed digests for `controls.json`/`held_out.rows.jsonl` in an earlier thread summary were malformed; independent file/report hashing verified all 4/4 digests below.
  - `I3`: `deferred_ema` prose direction (`+0.096 BPB`, `Holm p = 0.24`).

## Verified LF SHA-256 Manifest (`ce404594797233ca5bee5fa9207daa3dcb3c9b30`)
- **Freeze Commit:** `0e635a45e613e5117400bec2ddc61c4ff9432432` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w71-top1-ste-stabilized-routing.ySnEbf/*`, live `--mode audit` `exit 0` `max error 1.14e-15`):**
  - `calibration.json`: `2ccf48c1b97ba9169aa6c74253bcafa8a3b12c06ffb9d813a79b5d7f13fcdf47`
  - `controls.json`: `e452eefa58d277e669b1246e22417acd7c75e64d189ec68add01c58d34add3b6`
  - `held-out/held_out.rows.jsonl`: `82cd1cb865c41ac3f67c45f63e636e826691146202cfca36f77756f1404f1a95`
  - `held-out/held_out.json`: `22053f72dca62164697bd91c63457a01f989a1ddf18c5a82f1da8ab39080ef6f`
- **Tracked HEAD Files (`ce404594797233ca5bee5fa9207daa3dcb3c9b30`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w71-d41-d49-i48-d52-top1-ste-stabilized-routing.md`: `def683c0de77479926c13f58bc29944fa679a9051fa1a15b60cb64fa499b69a1`
  - `docs/w71-d41-d49-i48-d52-top1-ste-stabilized-routing-prereg.md`: `310176a8e3b90ab6dd666696dd617f99d4423f7924ce46cc2763d30979baceb1`
  - `scripts/run_w71_top1_ste_stabilized_routing.py`: `394fd0457211d1476e33b2ee671780d123673bb5a018ef1ae82b51c4b57e4674`
  - `src/tmt/model/w71_top1_ste_stabilized_routing.py`: `60c9df67010537139a57b2b7aadc9d22ceb0e14b1a67e355d643bf331d4bdb57`
  - `src/tmt/runtime/w71_top1_ste_stabilized_routing.py`: `c3f2a9f02d79bc437095f020db3f97cf67555d2a06b6cb7c95d3df2bd9c346c8`
  - `test/runtime/test_w71_top1_ste_stabilized_routing.py`: `f9a1a7ecf5dd71d5ed687b91ef5c8afc556a9e08e631d51340b909bf990cb0fc`
