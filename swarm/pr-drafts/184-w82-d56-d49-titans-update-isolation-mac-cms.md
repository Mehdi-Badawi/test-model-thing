> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w82-d56-d49-titans-update-isolation-mac-cms` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `0490d81c9dadb79a808805dab0c19192b97ae5f0` *(1-file report-only child directly over immutable freeze `1998fb1358c56feef34366a2bb5e49d5e2ea9ff6`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked seed collisions `8903001..8903023`, `10024001..10024078`, `10024xxx`, & `w82` on base)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9.3/10`, `0 Blocker / 0 Major / 3 Minor / 3 Info`)** (`VPS-AUDIT-CLAUDE-W82`, `mcp:30a18509-8a13-43e4-bf18-a4ea91b03a7f`, `claudeAgent/claude-sonnet-5-5 medium`, **`4,819 passed, 0 failed, 0 skipped` in `1,368 s`** under `nice -n 15`; `59/59` W82 pytest under BOTH `umask 0077` & `0022`; `test_optimizer_traces_once` passed; live `--mode audit` on `audit/w82-0490d81c` `exit 0` `max_error = 6.1e-16`; `--mode audit --out ''` `exit 2`; pure-stdlib replay `<= 5.4e-16` stats, `<= 3e-14` raw p, `<= 1.2e-13` Holm [`7/16` Holm]; `0.073%` param spread; `175`-update LR hitting exact `0.001` [`0.0010000000474974513` FP32])

# PR Title: `D#56 × D#49`: Isolating Titans Update Rule vs Write-Gate Init, MAC-NLMS Frontier & Pure `MAC + CMS-FFN` Without GDN (`n = 8`)

## Summary & Held-Out Results (`10024001..10024078`, `n = 8`, `df = 7`, `1,250.87 s <= 2,400 s`)
Wave 82 (`feat/w82-d56-d49-titans-update-isolation-mac-cms`) closes Wave 78 `m1–m2` and tests `Goshujinsama`'s pure `MAC + CMS-FFN` without `GDN` at equal parameter counts (`27,416` MAG / `27,396` MAC, `0.073%` spread; `54/54` controls exact `0.0`; `48/48` cells in `1,250.87 s <= 2,400 s` using `175` updates ending at exact `0.001` LR):

| Arm | Params | State Bytes | Prose BPB | Live Recall | Titans Reset | Seeds >= 40 pp | Seeds >= 98% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mag_nlms_std_init` | `27,416` | `1,264` | `3.512421` | `98.96%` | `24.80%` | `8/8` | `7/8` |
| `mag_nlms_marker_init` | `27,416` | `1,264` | `3.461976` | `99.41%` | `24.15%` | `8/8` | `8/8` |
| `mag_clipped_marker_init` | `27,416` | `1,264` | `3.449292` | `99.80%` | `24.06%` | `8/8` | `8/8` |
| `mac_nlms_momentum` | `27,396` | `1,264` | `3.403491` | `99.22%` | `24.64%` | `8/8` | `8/8` |
| `mac_clipped_momentum` | `27,396` | `1,264` | `3.410160` | `99.48%` | `25.00%` | `8/8` | `8/8` |
| `mac_cms_ffn_no_gdn` | `27,396` | `1,504` | `3.404040` | `99.22%` | `25.52%` | `8/8` | `8/8` |

1. **Conditional MAG Isolation (No Clipped Prose Penalty Under Marker Init):** Adding marker initialization to NLMS moved prose BPB by `-0.05045` (`Holm p = 0.166`, `8/8 >= 98%`). Switching from NLMS to clipping under marker init shifted BPB by `-0.01268` (`Holm p = 1.000`). Both prereg and report explicitly scope these as **two conditional effects** because omitting `mag_clipped_std_init` prevents estimating the rule-by-init interaction (subsequently completed in `Wave 84`).
2. **`MAC NLMS + Momentum` Pareto Frontier:** `mac_nlms_momentum` achieved `3.403491 BPB` with `>= 98%` recall on `8/8` seeds (`-0.00667` BPB lower than `mac_clipped_momentum`, though that pairwise BPB contrast is non-significant with 95% CI `[-0.018, +0.005]` and `Holm p = 1.0`).
3. **Pure `MAC + CMS-FFN` Without GDN (`mac_cms_ffn_no_gdn`):** At equal parameter count (`27,396`), `CMS-FFN` changed BPB by `+0.00055` and mean live recall by `0.00 pp`, while isolated resets showed recall reliance overwhelmingly comes from Titans (`+73.70 pp`) rather than CMS (`+0.10 pp`, `Holm p = 0.557`):

| `mac_cms_ffn_no_gdn` Probe | Recall | Live Minus Reset | Note |
| --- | ---: | ---: | --- |
| `reset_titans_only` | `25.52%` | `+73.70 pp` | Collapsed to ~25% floor |
| `reset_cms_only` | `99.12%` | `+0.10 pp` | `Holm p = 0.557` |
| `reset_both` | `25.55%` | `+73.67 pp` | Matches Titans-only |

## Audit Findings (`PASS WITH FINDINGS`, `9.3/10`, `B0 / M0 / m3 / I3`)
- **Non-Blocking Minors (`m1–m3`) & Info Notes (`I1–I3`) (`VPS-AUDIT-CLAUDE-W82`):**
  - `m1`: No automated unit test exercises all 175 LR schedule steps (`test_report_text_states_update_and_reset` checks only `LR * rate(1.0) == 0.001`; auditor manually verified all 175 updates).
  - `m2`: `init_seed` comment overstates collision check scope (`run()` checks the 11 `cell-init` seeds cleanly; control seeds keyed on arm/cutoff have `~2^-64` collision probability).
  - `m3`: "Registered frontier criterion passed" wording should be read alongside the printed `Holm p = 1.0` (`CI [-0.018, +0.005]`) on the MAC NLMS vs clipped BPB difference.
  - `I1–I3`: Seed-paired inference on 2 fixed held-out prose docs (`3,383` bytes); `175`-update choice documented after `200`-update `calibration-a1` (`8ddc21a6...d3f8`, `1,503.42 s`) exceeded timing target; detached audit omitted under read-only rule (branch-agnostic `lineage()` tests passed).

## Verified LF SHA-256 Manifest (`0490d81c9dadb79a808805dab0c19192b97ae5f0`)
- **Freeze Commit:** `1998fb1358c56feef34366a2bb5e49d5e2ea9ff6` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w82-titans-update-isolation/*`, `0700` dir, `0400` files, `--mode audit` `exit 0` `max_error = 6.1e-16`):**
  - `/var/tmp/tmt-w82-titans-update-isolation/calibration.json`: `e5b698b6ae66ffca5c9a57f1724c4efedae669b85b4e1e2f4c142e511eac4cc7`
  - `/var/tmp/tmt-w82-titans-update-isolation/controls.json`: `28fc2beb67ad7941c3dac8627c6f75338d7a553981f3e3481d15f471bdd43f21`
  - `/var/tmp/tmt-w82-titans-update-isolation/journal.jsonl`: `3ae3e73a38d2fe01296a1a5de688b231f219d74ca93e40e6fcbde4ec8b740b92`
  - `/var/tmp/tmt-w82-titans-update-isolation/lock.json`: `b4b56de095e9d71ed4ffca8509734c3170a8c147f8b4ba6b8c0e6e941e2346b1`
  - `/var/tmp/tmt-w82-titans-update-isolation/payload.json`: `bfec37e0201d1d5d300eabe60a1164e6d7ff87da4ea8212266109e8442991d1e`
- **Tracked HEAD Files (`0490d81c9dadb79a808805dab0c19192b97ae5f0`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w82-d56-d49-titans-update-isolation-mac-cms-prereg.md`: `aa03095d3b886c18b1ae43347094709293524b503aa00318a81829f21d075d9f`
  - `docs/w82-d56-d49-titans-update-isolation-mac-cms.md`: `f7e4bd0cfcb1f3fb4c1126a626833c54e6de3159a280737897a67104b8b105ee`
  - `scripts/run_w82_titans_update_isolation.py`: `4a956f7c5c72f4c64f45311e58a4878a4941a37cdfa0b32795aa4eef34a0dcb0`
  - `src/tmt/model/w82_titans_update_isolation.py`: `09e55d7c5ca3974868c178c0d6b753490345d0ba51c6611403821a9e38d6a91f`
  - `src/tmt/runtime/w82_titans_update_isolation.py`: `9a4f6a5d95e6b77076b7a081f4567c4720e45d3eeea29625153c8f182da47eb1`
  - `test/runtime/test_w82_titans_update_isolation.py`: `1598256cabad9ba4eba72c2c318089c9a42fce48491dd3b396cd5e1578b2fc24`
