> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w78-d56-d49-titans-stability-clipped-vs-nlms` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `7a21239a4277532326310fe89cc9febde5fb722b` *(1-file report-only child directly over immutable freeze `44f2edc15e67e39cb27776f8b5727600cf7756d6`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked seed collisions `8899001..8899023` & `10020001..10020078` on base)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`8.5/10`, `0 Blocker / 0 Major / 3 Minor / 4 Info`)** (`VPS-AUDIT-CLAUDE-W78`, `mcp:c175f446-44d3-4332-a0ae-fde3bb92bc93`, `claudeAgent/claude-sonnet-5-5`, **`4,814 passed, 0 failed, 0 skipped` in `1,481 s`** under `nice -n 15`; `54/54` W78 pytest under BOTH `umask 0077` & `0022`; `test_optimizer_traces_once` passed; live `--mode audit` on `audit/w78-7a21239a` `exit 0` `max_error = 1.55e-15`; `--mode audit --out ''` `exit 2`; pure-stdlib 20-contrast replay `max error = 4.1e-15`; `9/20` Holm tests significant; `0.124%` parameter spread [`34 / 27,382`])

# PR Title: `D#56 × D#49`: Titans Seed-Stability, Clipped-Gradient vs Layerwise-NLMS Recipes & Isolated Hybrid Pathway Ablation (`n = 8`)

## Summary & Held-Out Results (`10020001..10020078`, `n = 8`, `df = 7`, `1,077.02 s <= 2,400 s`)
Wave 78 (`feat/w78-d56-d49-titans-stability-clipped-vs-nlms`) tests whether complete clipped-gradient Titans recipes (`MAG`, `MAC+mom`, `MAL`) achieve `8/8` beyond-window recall stability (`>= +40 pp` live minus reset) alongside `MAG` layerwise-NLMS, and decomposes Wave 74's `gdn_titans_cms_hybrid` via isolated `reset_titans_only`, `reset_gdn_only`, `reset_cms_only`, and `reset_all_fast_state` interventions (`54/54` causality controls exact `0.0`; `48/48` held-out cells completed in `1,077.02 s` on 2 workers):

| Arm | Prose BPB | Live Recall | Titans Reset Recall | Live Minus Reset | Seeds >= +40 pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gdn_baseline` | `3.4785` | `99.80%` | — | — | — |
| `titans_mag_nlms` | `3.3931` | `98.14%` | `25.16%` | `+72.98 pp` | `8/8` |
| `titans_mag_clipped_grad` | `3.4809` | `99.74%` | `24.93%` | `+74.80 pp` | `8/8` |
| `titans_mac_clipped_grad` (`+mom`) | `3.4029` | `99.87%` | `24.90%` | `+74.97 pp` | `8/8` |
| `titans_mal_clipped_grad` | `3.4513` | `99.67%` | `26.07%` | `+73.60 pp` | `8/8` |
| `gdn_titans_cms_hybrid` | `3.5194` | `92.09%` | `76.63%` | `+15.46 pp` | `0/8` (`4.7–26.8 pp`) |

1. **8/8 Recipe Stability vs Prose Cost:** All three clipped recipes (`MAG`, `MAC+mom`, `MAL`) plus `MAG NLMS` exceeded `+40 pp` live-minus-reset recall gap on `8/8` held-out seeds (`8/8` vs hybrid `0/8`). Under Wave 78's coupled comparison, `titans_mag_clipped_grad` gained `+1.60 pp` recall over `titans_mag_nlms` (`Holm p = 0.849`, raw `p = 0.106` under GDN `0.9980` ceiling) while incurring `+0.0877` worse prose BPB (`Holm p = 0.00634`). Subsequent Wave 82 (`0490d81c`) isolates marker-init vs update rule directly without this confounding.
2. **Isolated Hybrid Pathway Decomposition (`gdn_titans_cms_hybrid`):** Zeroing only CMS EMAs produced `0.00 pp` mean change (per-seed diffs `[1,1,0,-2,-1,0,1,0] / 384`), while resetting `Titans` and `GDN` individually reduced recall moderately and removing all fast state collapsed recall to the `~25%` chance floor (`+35.51 pp` joint-minus-sum redundancy gap):

| Hybrid Intervention | Live / Reset Recall | Live Minus Reset | Holm p |
| --- | ---: | ---: | ---: |
| `reset_titans_only` | `76.63%` | `+15.46 pp` | `0.00961` |
| `reset_gdn_only` | `74.93%` | `+17.15 pp` | `0.01619` |
| `reset_cms_only` | `92.09%` | `0.00 pp` | `1.00000` |
| `reset_all_fast_state` | `23.96%` | `+68.13 pp` | `0.0000299` |

## Audit Findings (`PASS WITH FINDINGS`, `8.5/10`, `B0 / M0 / m3 / I4`)
- **Non-Blocking Minors (`m1–m3`) & Info Notes (`I1–I4`) (`VPS-AUDIT-CLAUDE-W78`):**
  - `m1`: `8/8` clipped stability cannot be credited to gradient clipping alone because `calibration-a1` without marker-aligned write-gate initialization scored `0/3` on every clipped arm, `MAG NLMS` also hit `8/8`, and no `NLMS MAC`/`MAL` arms were run in Wave 78 (subsequently isolated in Wave 82).
  - `m2`: The report's Scope notes complete recipes, while the rule prose lists the `-4` write-gate offset and `8·e_colon` tap without explicitly labeling them task-tied to the `:` binding marker (disclosed in preregistration).
  - `m3`: `run_controls(pool=None, deadline=...)` ignores deadline expiration on the unused serial fallback branch; both registered runs used the deadline-enforced pooled path.
  - `I1–I4`: GDN baseline ceiling (`0.9980`), clipped `MAG` prose penalty (`+0.0877` vs NLMS, `+0.0024` vs GDN), replay scope (saved losses/counts), and hybrid outlier seed `10020045` (`0.7` live recall).

## Verified LF SHA-256 Manifest (`7a21239a4277532326310fe89cc9febde5fb722b`)
- **Freeze Commit:** `44f2edc15e67e39cb27776f8b5727600cf7756d6` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w78-titans-stability/*`, `0700` dir, `0400` files, `--mode audit` `exit 0` `max_error = 1.55e-15`):**
  - `lock.json`: `ad908862e3ee832e44b8506260c50062febaa7f28ed97b64642b677b23321acd`
  - `journal.jsonl`: `7f82517b816cc5751aa25137e63f3b698818e6423cac2fbba66b00382a5311a6`
  - `controls.json`: `8e3dc9ef50fad462f723a4bac8de3b8102b7fe7a7147241cebf8534d1052b926`
  - `payload.json`: `538acaad314545b5dd45d5d18093d66a9dde11b9a037aed539367b58b4f30c82`
  - `calibration.json`: `7faf3c73a681e57e10f45e8557600df5128d3a0f33a2bfcfc701f49a0db1b0c1`
- **Tracked HEAD Files (`7a21239a4277532326310fe89cc9febde5fb722b`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w78-d56-d49-titans-stability-clipped-vs-nlms-prereg.md`: `99c850c7546f655b35ddf44be07f1e3969002d7bf1669729811f9c2cf9974dcc`
  - `docs/w78-d56-d49-titans-stability-clipped-vs-nlms.md`: `340c10607e66ba7bad4da3aacf8a31e2d86b2ec1041c55cbbc83d5608b0ec229`
  - `scripts/run_w78_titans_stability.py`: `710d9802da38e2b2a465dab30338a68a53fc9d5a159cb8dc82f8cdfac486759f`
  - `src/tmt/model/w78_titans_stability.py`: `e4c9ed82f9356569c56ac5adf7af11de5c8bf3999187f54afa776f31d1dbeebc`
  - `src/tmt/runtime/w78_titans_stability.py`: `a6584bf270dbe4a489bbc2193767167346deb4399cd9782c254470714caff780`
  - `test/runtime/test_w78_titans_stability.py`: `f0f4ed7c3ac17e391259ae849797fde830cc8b4bff9bde91520e52c196963ddd`
