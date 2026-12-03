> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w40-i15-ppr-ood-gate-preservation` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `04e6744afc66e619cd5e4d08814ad4715c5a3509` *(remediation Note 1 over `ae716e6326820c62f49939d268cd9124da804211` and freeze `e8e64728e70e31b49ea27727e5f5fcdf2a7265df` based on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d`; `9` Wave 40 files added, `0` bytes diff on Showcase, prereg & `src/tmt/runtime/w40_ppr_task.py`; report lines `1..158` byte-identical to `ae716e63` with SHA-256 `3be0c902b11330d9914febcd05c608203647f22afe035409bdab83fcb16f82da`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, Codex `9/10`, `0` blockers)** (`VPS-REAUDIT-CODEX-W40-I15-PPR-OOD-GATE`, `mcp:launch:38d820d41757b6491e459df5e3911c27e26b69d7f360cc6a078764b975f23026`, `codex/gpt-6.2-sol`, **`1,496 passed, 0 failed, 0 skipped in 639.77s (10:39)`** natively on VPS Linux CPU incl. `test_optimizer_traces_once` and `#131` `renameat2(RENAME_NOREPLACE)`)

# PR Title: `I#15 × D#52`: Confidence-Gated Personalized PageRank KG Lookup & OOD Prose Preservation Gate (`n = 8`)

## Summary & Held-Out Results (`(8913001..8913078)`, `n = 8`, `df = 7`, `192` Four-Choice Probes/Row)
Wave 40 (`feat/w40-i15-ppr-ood-gate-preservation`) evaluates three Personalized PageRank (PPR) KG-reader variants against `gdn_base` (`0.1204%` parameter spread across `21,597–21,623` trainable parameters, chance recall `25%`): unregularized PPR reinjection (`gdn_ppr_unreg`), prose-calibrated confidence-gated PPR (`gdn_ppr_prose_cal`), and fixed entropy-gated PPR (`gdn_ppr_entropy_gated`), under the pre-registered joint gate requiring both Holm-adjusted recall gain AND an unadjusted paired 95% Student-t CI upper bound `<= +0.10` BPB on held-out OOD prose (`arm - base`).

**Honest Outcome Headline:** **No arm passed the joint claim.** All three PPR arms substantially raised 1-hop, 2-hop, and revised KG recall over `gdn_base`, and `gdn_ppr_prose_cal` cut OOD gate openness to `0.009620` while removing `86%` of unregularized OOD BPB degradation (`Δ=+0.138492` vs `+1.009606` BPB, `p_holm=0.000192877`), but its paired 95% CI upper bound (`+0.300561` BPB) still exceeds the `+0.10` preservation margin. Fixed entropy gating failed to preserve OOD prose (`Δ=+0.955437` BPB, openness `0.281863`).

### Held-Out Means & Preservation Outcomes (`n = 8`, `df = 7`)
| Arm | Params | 1-hop | 2-hop | Revised | OOD BPB | `ΔBPB` vs `gdn_base` | `95% CI` | Preservation Gate (`<= +0.10` CI upper) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `gdn_base` | `21,619` | `0.242188` | `0.255208` | `0.265625` | `5.568722` | reference | reference | reference |
| `gdn_ppr_unreg` | `21,623` | `0.984375` | `0.877604` | `0.718750` | `6.578328` | `+1.009606` | `[+0.769051, +1.250162]` | fail (`p_holm=0.000337393`) |
| `gdn_ppr_prose_cal` | `21,623` | `0.976562` | `0.934896` | `0.726562` | `5.707213` | `+0.138492` | `[-0.023578, +0.300561]` | fail (`p_holm=0.913609`) |
| `gdn_ppr_entropy_gated` | `21,597` | `0.979167` | `0.906250` | `0.691406` | `6.524158` | `+0.955437` | `[+0.657325, +1.253549]` | fail (`p_holm=0.00167131`) |

### Key Holm-Adjusted Contrasts (`n = 8`, `df = 7`; `m = 24` Primary / `m = 12` Gate Family)
- **1-hop Recall vs `gdn_base`:** `gdn_ppr_unreg` `+0.742188` (`t=34.452927`, `p_holm=1.03508e-07`); `gdn_ppr_prose_cal` `+0.734375` (`t=34.197523`, `p_holm=1.04273e-07`); `gdn_ppr_entropy_gated` `+0.736979` (`t=36.065904`, `p_holm=7.85338e-08`).
- **2-hop Recall vs `gdn_base`:** `gdn_ppr_unreg` `+0.622396` (`t=7.979978`, `p_holm=0.00129667`); `gdn_ppr_prose_cal` `+0.679688` (`t=17.355977`, `p_holm=1.03661e-05`); `gdn_ppr_entropy_gated` `+0.651042` (`t=10.181993`, `p_holm=0.000303897`).
- **Revised Recall vs `gdn_base`:** `gdn_ppr_unreg` `+0.453125` (`t=13.610850`, `p_holm=4.89462e-05`); `gdn_ppr_prose_cal` `+0.460938` (`t=17.763555`, `p_holm=9.28181e-06`); `gdn_ppr_entropy_gated` `+0.425781` (`t=15.673304`, `p_holm=1.97893e-05`).
- **OOD BPB `gdn_ppr_prose_cal` vs `gdn_ppr_unreg`:** `-0.871115 BPB` (`t=-11.004427`, `95% CI [-1.058300, -0.683930]`, `p_holm=0.000192877`).

### Gate Openness (Count-Derived Mean Reinjection Multiplier)
| Arm | KG Query Openness | OOD Prose Openness | `OOD - KG` | `Δ OOD` vs `gdn_ppr_unreg` (`p_holm`) |
|---|---:|---:|---:|---|
| `gdn_base` | `0.000000` | `0.000000` | `0.000000` | — |
| `gdn_ppr_unreg` | `0.720659` | `0.258835` | `-0.461824` | reference |
| `gdn_ppr_prose_cal` | `0.710193` | `0.009620` | `-0.700573` | `-0.249216` (`1.26701e-07`) |
| `gdn_ppr_entropy_gated` | `0.914431` | `0.281863` | `-0.632568` | `+0.023027` (`0.177517`) |

## Honest Note 1 & Audit Disclosures (`PASS WITH FINDINGS 0/0/0/2`, `9/10`)
- **`H1` Training Objective Disclosure:** KG training in `src/tmt/runtime/w40_ppr_task.py` used 257-way next-byte cross-entropy while evaluation used 4-choice cross-entropy; frozen task code is untouched and Note 1 discloses this protocol deviation explicitly.
- **`M2` OOD Prose Corpus Caveat:** OOD prose evaluates fresh held-out seeds `(8913001..8913078)` over the same 8 prose sentences rather than a disjoint held-out text corpus.
- **`M3` Within-Arm Gate Separation:** Secondary Holm tests compare arms within KG openness and within OOD openness separately; the within-arm separation (`0.710193` vs `0.009620`) is descriptive only and not Holm-tested.
- **`L8` Architectural Width Confound:** `gdn_base` and PPR arms differ in residual MLP width (`WIDTHS = (128, 100, 100, 100)` at `src/tmt/model/w40_ppr_gate.py`) to match parameter counts, so `ΔBPB` against `gdn_base` captures the full end-to-end arm difference rather than reinjection alone.
- **Closure (`04e6744a`) & Non-Blocking Lows (`0/0/0/2`):** Closed `M4–M5` and `L6–L7` (raw 4,095-byte limit & strict UTF-8 encoding prior to `Path()` / `resolve_pinned_lock`, `.w40tmp.*` destination preservation before lock acquisition, rejecting non-zero `gdn_base` gate openness in journal validation, formatting `inf`/`-inf` t-stats; `34 passed` WSL1 targeted + **`1,496 passed, 0 failed, 0 skipped in 639.77s`** native Linux VPS CPU). Two minor non-blocking Lows remain from `VPS-REAUDIT-CODEX-W40`: (1) report line 54 describes the held-out interval (`[-0.023578, +0.300561]`, width `0.324139`) as "wider" than dev (`[-0.142775, +0.202633]`, width `0.345408`, though both upper bounds exceed `+0.10`); (2) surrogate regression checks `ValidationError`/exit `2` rather than asserting the strict UTF-8 diagnostic substring (strict UTF-8 rejection verified directly by audit).

## Verified LF SHA-256 Manifest (`04e6744afc66e619cd5e4d08814ad4715c5a3509`)
- **Freeze Commit:** `e8e64728e70e31b49ea27727e5f5fcdf2a7265df` (Showcase base `a1f64693db246e938c40bcdb194236f4fc7c889d`; prior audited commit `ae716e6326820c62f49939d268cd9124da804211`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/`, untracked):**
  - `dev.json`: `240e639a3286ceb2d040321d88bc60186d200ef5fda8c8c1414f7ba4087dbbcc`
  - `held_out_w40.lock`: `fad468b452f46e586cd6be36719c21521e4d45a844d1ce78dc7ec0d7b7684528`
  - `held_out.rows.jsonl`: `dd080b192e7177e465c62aea15620a3bb92c75625bcd26f998acb14246b7f858`
  - `held_out.json`: `8b126a9039a470a0a4d421619dabe289b43de2a2de1c01f5539a76a0c4e27de7`
- **Tracked HEAD Files (`04e6744afc66e619cd5e4d08814ad4715c5a3509`, LF-normalized SHA-256):**
  - `docs/w40-i15-ppr-ood-gate-preservation-prereg.md`: `e8d33ce90ecabbed40c8610b7b3b742233c9964c72f02e73001bd8d799b1adae`
  - `docs/w40-i15-ppr-ood-gate-preservation.md`: `0ec7957608e616564bade8c377407e9af18452f3ccb34e26ad7109a877ac0486` *(lines `1..158` SHA-256 `3be0c902b11330d9914febcd05c608203647f22afe035409bdab83fcb16f82da`)*
  - `scripts/run_w40_ppr_ood.py`: `029aa16f0832500eda84870513149ab85e3476d5e49b0722388bb6add50b5921`
  - `scripts/run_w40_report.py`: `879ce7151ce5f8f4ae5379ec1331dadec04259f4cbb12488fe55d99c9f331433`
  - `src/tmt/model/w40_ppr_gate.py`: `0e17edd1c01a69ee0b97109ca6ac95869f8af3e5cb1070ffc412f88f0cf3adec`
  - `src/tmt/runtime/w40_ppr_benchmark.py`: `4361c75521d6caac403bac88c7758e7421d81a7ff9a50e7810f99364e36f41be`
  - `src/tmt/runtime/w40_ppr_publication.py`: `401c6ac51482ce5a7d8c75625bcd26f99da0791c144a40c0839796cc7e27475`
  - `src/tmt/runtime/w40_ppr_task.py`: `0a0390039aba27abed935389a1cb611d910ec68088025efa90bea2d3b7778d44`
  - `test/runtime/test_w40_ppr_ood.py`: `e8a743f4c69377b18cd697d46ec26c6bd5b3490a39b04270cbffa081fea0dd15`
