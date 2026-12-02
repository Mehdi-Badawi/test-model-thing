> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w27-d51-unequal-blocks-hnet` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `266815eee11fd500bd84fa98e57ea820ae28b73f` *(docs-only report over freeze `f51865bb001a5e5b0a07def7e6604c9126632dc7`; built on [PR Draft #106](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/106-w26-d51-k-scaling-hnet.md); preregistration `docs/w27-d51-unequal-blocks-hnet-prereg.md` inside freeze; `git diff --binary f51865bb001a5e5b0a07def7e6604c9126632dc7..HEAD -- src/ test/ scripts/` is `0` bytes; `0` `.local` emails across `11` commits ahead of `origin/experiments`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`R-AUDIT-GROK-W27-D51-UNEQUAL-BLOCKS`, `cursor/grok-4.7`, **`175 passed in 15.19s`** Host R WSL1 CPU; Claude author `R-W27-CLAUDE-D51-UNEQUAL-BLOCKS-HNET` `175 passed, 0 failed, 0 skipped` pre- & post-freeze; `4/4` LF freeze SHA-256 digests + sibling held-out JSON `6c65ea56fd3915cbcea73ffdf8dd10593b5a8063dfa25db20ffad35194cd4963` + lock + `8` dev/held-out digests + all `df = 4` Holm contrasts verified)

# PR Title: Partner `D#51`: Unequal GPU Block Sizing (`[1,2,3]` / `[1,3,2]` / `[3,2,1]`) & H-Net Byte-Aligned Latent Bridge (`docs/w27-d51-unequal-blocks-hnet.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `(26701, 26712, 26723, 26734, 26745)`, `wall = 363.5 s`, `workers = 5`)
Directly answering `D#51` (`jrz97619761` `08:37Z` & `10:30Z`, `koda-dernet` `10:10Z`), this PR evaluates two core questions on top of `feat/w26-d51-k-scaling-hnet`:
1. **Part 1 — Heterogeneous GPU Unequal `K = 3` Block Sizing (`50` held-out runs, `0.0%` base-param diff):** Regroups identical 6-layer `tmt0` (`39,617` params) and `tmt0x5+swa` (`40,139` params) stacks across `[6]`, `[2,2,2]`, `[1,2,3]`, `[1,3,2]`, and `[3,2,1]` at `120` updates (`batch_mult = 2`).
2. **Part 2 — H-Net Symmetrical-I/O Bridge (`20` held-out runs):** Tests `hnet_dual_res_bridge_k3` (`66,497` params, inner latent `DiffusionBlocks` + detached byte-resolution alignment to merged target at weights `0.5/0.5`) against `hnet_e2e`, `hnet_env_adapter_k3`, and `hnet_latent_bridge_k3`.

### Part 1 Table (`5`-Seed Mean ± SD, `Peak Stage Mem (Analytic)` = W26 `max_s P_s × B × T × D × 4` vs Flat Measured Process `ru_maxrss`)
| Arch | Regime | Partition | Prose BPB | Live Recall (`1h / 2h`) | Bridge MSE | Grad Var | Analytic Stage Mem | Measured RSS | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[6]` | `2.687 ± 0.180` | `30.63 ± 1.50% (13.4 / 29.7%)` | `0.0000` | `3.96` | `399.6 KB` | `76.9 MB` | `2,773` |
| `tmt0` | `diff_k3_222` | `[2,2,2]` | `4.838 ± 0.831` | `28.59 ± 5.20% (11.6 / 28.7%)` | `0.1848` | `144.39` | `133.2 KB` | `78.6 MB` | `1,042` |
| `tmt0` | `diff_k3_123` | `[1,2,3]` | `3.692 ± 0.133` | `28.44 ± 3.15% (10.3 / 27.2%)` | `0.1753` | `74.39` | `199.8 KB` | `85.1 MB` | `1,006` |
| `tmt0` | `diff_k3_132` | `[1,3,2]` | `4.309 ± 0.293` | `26.09 ± 5.78% (10.3 / 27.2%)` | `0.1600` | `130.66` | `199.8 KB` | `86.0 MB` | `1,114` |
| `tmt0` | `diff_k3_321` | `[3,2,1]` | `6.483 ± 0.476` | `28.59 ± 3.01% (10.0 / 27.2%)` | `0.1457` | `311.67` | `199.8 KB` | `86.4 MB` | `1,176` |
| `tmt0x5+swa` | `e2e_k1` | `[6]` | `2.971 ± 0.086` | `40.78 ± 5.16% (11.9 / 35.0%)` | `0.0000` | `7.92` | `349.6 KB` | `87.6 MB` | `2,588` |
| `tmt0x5+swa` | `diff_k3_222` | `[2,2,2]` | `4.099 ± 0.512` | `30.31 ± 4.29% (11.2 / 33.4%)` | `0.2485` | `61.70` | `116.5 KB` | `87.7 MB` | `1,210` |
| `tmt0x5+swa` | `diff_k3_123` | `[1,2,3]` | `3.249 ± 0.105` | `30.31 ± 3.60% (10.3 / 31.6%)` | `0.2930` | `31.70` | `174.8 KB` | `87.7 MB` | `1,210` |
| `tmt0x5+swa` | `diff_k3_132` | `[1,3,2]` | `3.566 ± 0.399` | `27.81 ± 8.07% (13.1 / 26.9%)` | `0.2457` | `63.42` | `174.8 KB` | `87.7 MB` | `1,186` |
| `tmt0x5+swa` | `diff_k3_321` | `[3,2,1]` | `4.560 ± 0.831` | `25.94 ± 3.00% (12.5 / 26.9%)` | `0.2188` | `91.60` | `174.8 KB` | `87.7 MB` | `1,170` |

- **Part 1 Findings (`df = 4`, `m = 8` Holm):** Heavy-rear `[1,2,3]` preserves quality (`5/5` seeds lower than `[2,2,2]` on `tmt0`, `-1.146 BPB`, `p_raw = 0.03393`, `p_holm = 0.07032`; `4/5` on `tmt0x5+swa`, `-0.850`, `p_holm = 0.13106` — superiority unresolved at `n = 5`), heavy-middle `[1,3,2]` is also non-inferior (`-0.529` `tmt0`, `p_holm = 0.29344`), while heavy-front `[3,2,1]` significantly hurts `tmt0` (`+1.645 BPB`, `5/5`, `p_holm = 0.00487`). Unequal peak analytic stage memory is `1.5×` `[2,2,2]` (`0.5×` `e2e_k1`, tying `[2,2,2]` under `(1,1,2)` rear-big hypothetical VRAM fit `1.333`). `e2e_k1` leads overall quality.

### Part 2 Table (`H-Net` `K = 3` Symmetric-I/O Workarounds, `dim = 48` except `env` `dim = 38`, `<= 1.90%` Spread)
| Arm | `K` | `dim` | Base Params (Aux) | Prose BPB | Live Recall | Bridge MSE | Analytic Mem (W26 / Full Inv) | Measured RSS | Train tok/s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `hnet_e2e` | 1 | 48 | `66,497 (0)` | `2.720 ± 0.165` | `31.41 ± 8.31%` | `0.0000` | `334.8 KB / 334.8 KB` | `87.7 MB` | `1,932` |
| `hnet_env_adapter_k3` | 3 | 38 | `65,257 (30,458)` | `3.439 ± 0.284` | `26.88 ± 5.94%` | `0.1587` | `158.7 KB / 158.7 KB` | `87.7 MB` | `1,061` |
| `hnet_latent_bridge_k3` | 3 | 48 | `66,497 (50,626)` | `3.992 ± 0.305` | `27.03 ± 4.93%` | `0.0363` | `167.4 KB / 234.0 KB` | `87.7 MB` | `1,018` |
| `hnet_dual_res_bridge_k3` | 3 | 48 | `66,497 (55,426)` | `3.847 ± 0.228` | `25.00 ± 1.24%` | `0.0294` | `167.4 KB / 367.2 KB` | `87.7 MB` | `1,057` |

- **Part 2 Honest Negatives:** The Wave 26 latent-vs-env gap replicates and reaches Holm significance (`+0.553 BPB`, `p_holm = 0.0153`, `5/5`), yet `hnet_dual_res_bridge_k3` closes only `26.2%` (`-0.145 BPB`, `p_holm = 0.239`, still `+0.408` worse than `env` `p_holm = 0.0084` & `+1.128` worse than `hnet_e2e` `p_holm = 0.0053`, flipping sign from dev `+0.152`), while costing the highest full-inventory analytic stage memory (`367.2 KB`, `+9.7%` vs `hnet_e2e`, shrinking Wave 26 latent-bridge saving `-50.0% -> -30.1%`).

## Honest Caveats & Audit Disclosures
- `12` dual-res configs were tested on dev `(11, 22, 33)` (none beat plain latent `3.813`, best `merged 0.5/0.5 = 3.965`); a `13th` run (`merged 0.25/0.5`) was killed by a WSL background-process issue and is excluded & disclosed.
- All stage-memory metrics are analytic tensor inventories (`ru_maxrss` stayed `76.9–87.7 MB`); throughput is single-process CPU and heterogeneous GPU fit indices use hypothetical ratios. `env_adapter` `dim = 38` vs `48` width confound remains disclosed.

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`f51865bb001a5e5b0a07def7e6604c9126632dc7`)
- **Cross-Family Audit (`R-AUDIT-GROK-W27-D51-UNEQUAL-BLOCKS`):** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)**, **`175 passed in 15.19s`** Host R WSL1 CPU (`HEAD == 266815eee11fd500bd84fa98e57ea820ae28b73f`, `0B` diff `f51865bb..HEAD` in `src/ test/ scripts/`, `0` `.local` emails, `0` tracked `runs/`).
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests (`git show f51865bb001a5e5b0a07def7e6604c9126632dc7:<path> | sha256sum`):**
  - `src/tmt/runtime/d51_unequal_blocks_hnet.py`: `4480b6c75c5eec7a3d9ba2f528ebed4f4af323f956b91aaf644878057573ea2f`
  - `scripts/run_d51_unequal_blocks_hnet.py`: `87775bd4ab3ea54899c914e9859723c4d09cc8f721d8b409914758eae4d08f81`
  - `test/runtime/test_d51_unequal_blocks_hnet.py`: `2647f1be1cad8f79d6e3fde13c7be15b93aa5ac2110c770d7c7d2d506db6649e`
  - `docs/w27-d51-unequal-blocks-hnet-prereg.md`: `e1b9b9e5f9b18a96c23c47119b31e43d36e1ea1c0d5e03f2116567340ae1adea`
  - Gitignored `runs/held_out_w27_d51_unequal_hnet_f51865b.json` *(verified on sibling disk)*: `6c65ea56fd3915cbcea73ffdf8dd10593b5a8063dfa25db20ffad35194cd4963`
