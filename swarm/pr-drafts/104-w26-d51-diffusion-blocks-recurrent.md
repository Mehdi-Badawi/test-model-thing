> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w26-d51-diffusion-blocks-recurrent` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `6bb3fa811065eb72b4042b08d3eeb553d7f0db72` *(docs-only `M1` & `L2–L6` remediation over `022e8cea` and freeze `5a59caca26df5e68323a358934eba67816f29883`; `git diff --binary 5a59caca26df5e68323a358934eba67816f29883..HEAD -- src/ test/ scripts/` is `0` bytes; `git diff --stat 022e8cea..HEAD` modifies ONLY `docs/w26-d51-diffusion-blocks-recurrent.md` `+27/-20`; `0` `.local` ancestor emails across `origin/main..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `M1` & `L2–L6` closed)** (`VPS-REAUDIT-CLAUDE-W26-D51-DIFFUSION-BLOCKS`, `claudeAgent/claude-sonnet-5-5`, **`146 passed in 10.54s`** VPS Linux CPU; Neon docs fix `146 passed in 11.85s` Host R WSL1 CPU; prior Claude audit `0/0/1/6` `146 passed in 17.70s`; Hydrogen author `022e8cea` `146 passed in 27.54s`; `3/3` LF SHA-256 digests verified)

# PR Title: Wave 26 Partner D#51: `DiffusionBlocks` & `int8` `DiLoCo` on Non-Transformer vs Transformer Stacks (`docs/w26-d51-diffusion-blocks-recurrent.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `26101..26145`, `O_EXCL` Lock `runs/held_out_w26_d51.lock`)
Answering Partner **`D#51`** (`koda-dernet` + `jrz97619761`: *"whether DiffusionBlocks would work well with non-transformer-based architectures given it was built on transformers"*), we benchmark four parameter-matched (`42,257–42,641` base-stack params, `0.91%` spread, `<= 3.0%` budget) 4-layer causal stacks (`tmt0`, `gdn`, `tmt0x3+swa`, causal Transformer control `swax4`) across four training/sync regimes (`e2e_bptt`, `diffusion_blocks_k2`, `greedy_local_ce_k2`, `diloco_int8`), calibrated on dev seeds `(11, 22, 33)` and evaluated once behind `O_EXCL` (`runs/held_out_w26_d51.lock`) on fresh seeds `(26101, 26112, 26123, 26134, 26145)` (`paired Student-t`, `df = 4`, Holm-Bonferroni per family):

| Arm (`42,257–42,641` base params) | Prose BPB | 1-Hop Assoc | Live Recall | Comm Proxy (`B/tok`) | ActMem Proxy (`KB`) | Peak RSS | Train tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0__e2e_bptt` | 2.454 ± 0.458 | 31.87 ± 8.24% | 32.97 ± 5.99% | 448.0 | 312.2 | 63.0 MB | 3,777.9 |
| `tmt0__diffusion_blocks_k2` | 2.233 ± 0.092 | 33.44 ± 5.01% | 32.34 ± 3.77% | 224.0 | 156.1 | 68.7 MB | 1,763.0 |
| `tmt0__greedy_local_ce_k2` | 2.371 ± 0.283 | 32.50 ± 6.48% | 33.12 ± 4.61% | 224.0 | 156.1 | 68.8 MB | 2,287.8 |
| `tmt0__diloco_int8` | 2.397 ± 0.145 | 31.56 ± 7.19% | 31.09 ± 4.00% | **33.7** | 156.1 | 69.1 MB | 2,986.5 |
| `gdn__e2e_bptt` | **1.793 ± 0.256** | 25.31 ± 3.01% | 24.53 ± 1.42% | 392.0 | 273.2 | 73.7 MB | 921.3 |
| `gdn__diffusion_blocks_k2` | 2.355 ± 0.078 | 24.38 ± 0.86% | 25.16 ± 2.02% | 196.0 | 136.6 | 73.7 MB | 202.1 |
| `gdn__greedy_local_ce_k2` | 2.446 ± 0.253 | 25.31 ± 3.01% | 27.34 ± 2.76% | 196.0 | 136.6 | 73.7 MB | 220.4 |
| `gdn__diloco_int8` | 1.932 ± 0.131 | 26.25 ± 4.99% | 25.31 ± 4.23% | **34.0** | 136.6 | 73.7 MB | 154.0 |
| `tmt0x3+swa__e2e_bptt` | 2.248 ± 0.257 | 51.25 ± 4.19% | 44.84 ± 5.91% | 384.0 | 267.6 | 74.4 MB | 1,877.0 |
| `tmt0x3+swa__diffusion_blocks_k2` | 2.559 ± 0.242 | 41.88 ± 3.73% | 38.44 ± 3.38% | 192.0 | 133.8 | 74.9 MB | 927.7 |
| `tmt0x3+swa__greedy_local_ce_k2` | 2.342 ± 0.068 | 40.00 ± 7.04% | 38.91 ± 4.98% | 192.0 | 133.8 | 75.4 MB | 1,051.7 |
| `tmt0x3+swa__diloco_int8` | 2.290 ± 0.226 | 44.69 ± 6.40% | 41.72 ± 3.85% | **34.0** | 133.8 | 75.4 MB | 1,114.1 |
| `swax4__e2e_bptt` | 3.215 ± 0.138 | 80.62 ± 16.03% | 67.50 ± 19.62% | 256.0 | 178.4 | 75.4 MB | 1,297.7 |
| `swax4__diffusion_blocks_k2` | 3.854 ± 0.332 | **58.13 ± 21.72%** | **45.16 ± 12.67%** | 128.0 | 89.2 | 75.4 MB | 805.7 |
| `swax4__greedy_local_ce_k2` | 3.684 ± 0.205 | 49.69 ± 23.13% | 40.00 ± 16.10% | 128.0 | 89.2 | 75.4 MB | 1,201.5 |
| `swax4__diloco_int8` | 3.238 ± 0.199 | **80.94 ± 22.25%** | **69.53 ± 23.55%** | **34.0** | 89.2 | 75.4 MB | 1,012.0 |

- **Key Findings (`df = 4`, Holm–Bonferroni):**
  - **Non-transformers beat `swax4` on prose BPB under `diffusion_blocks_k2`:** `tmt0` (`-1.621` BPB, `p_holm = 0.00102`), `gdn` (`-1.498` BPB, `p_holm = 0.00096`), and `tmt0x3+swa` (`-1.294` BPB, `p_holm = 0.00104`) all beat `swax4` (`3.854 ± 0.332`), while `swax4` leads associative recall (`58.13%` 1-hop / `45.16%` live).
  - **Pure `tmt0` tolerates `diffusion_blocks_k2` vs `e2e_bptt`:** Held-out `tmt0` prose BPB is `2.233 ± 0.092` vs `2.454 ± 0.458` (`diff = -0.221`, `p_holm = 0.25228`, though dev flipped sign `2.596` vs `2.286`), while halving the boundary activation communication proxy (`224.0` vs `448.0 B/tok`) and activation memory proxy (`156.1` vs `312.2 KB`).
  - **Honest negatives & null:** `gdn` (`+0.563` BPB, `p_holm = 0.02384`, 5/5 worse) and `swax4` (`+0.638` BPB, `p_holm = 0.04402`, 5/5 worse) degrade significantly under `diffusion_blocks_k2` vs `e2e_bptt`; furthermore, this lightweight per-stage auxiliary denoising-bridge `diffusion_blocks_k2` variant shows **no statistically significant quality gain over `greedy_local_ce_k2`** across all `4` stacks (`all p_holm >= 0.437`), while running slower (`-18.3` to `-524.8 tok/s`, all `p_holm <= 0.02133`).
  - **Strongest low-communication regime:** `diloco_int8` (`H=10` local steps, 2 peers, `int8` outer delta sync) preserves `e2e_bptt` prose BPB and associative recall across all `4` architectures (`all p_holm >= 0.44191`) while reducing reported communication proxy bytes/token by `86.7%–92.5%` (`33.7–34.0 B/tok`).

## Honest Limitations & Closed Disclosures (`L2–L6`)
- `diffusion_blocks_k2` implements a lightweight per-stage auxiliary denoising-bridge approximation (`DiffusionBridgeHead` on `z_tau = f(embed(tgt))`, training-only with `0` eval leakage) rather than full Sakana `arXiv:2506.14202` noise-level partitioning across blocks.
- `0.91%` parameter parity (`42,257–42,641`) covers base stacks only and excludes uncounted training-only auxiliary heads (`DiffusionBridgeHead`, `LocalCEHead`); decoupled regimes clip per stage and forward Stage 1 twice per step, adding CPU slowdown beyond the bridge head alone.
- Communication proxy (`2*dim*4` B/tok for `e2e_bptt`, `dim*4` B/tok for decoupled `K=2`) compares data-parallel outer parameter deltas (`diloco_int8`) against pipeline activation boundary proxies excluding `enc` bytes consumed by `tmt0`/`gdn` Stage 2.

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`5a59caca26df5e68323a358934eba67816f29883`)
- **Final Cross-Family Re-Audit (`VPS-REAUDIT-CLAUDE-W26-D51-DIFFUSION-BLOCKS`):** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `M1` & `L2–L6` closed)**, **`146 passed in 10.54s`** VPS Linux CPU (`HEAD == 6bb3fa811065eb72b4042b08d3eeb553d7f0db72`, `0` bytes diff `5a59caca..HEAD` in `src/ test/ scripts/`, `0` `.local` ancestor emails, `0` tracked `runs/`).
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests (`git show 5a59caca26df5e68323a358934eba67816f29883:<path> | sha256sum`):**
  - `src/tmt/runtime/d51_diffusion_blocks.py`: `51c370d547c761f8a5d8a6e64e96fcceecf9f280a2fe724665d8529c070707d2`
  - `scripts/run_d51_benchmark.py`: `5deaae74fed70178ca5bb2400fa4d3e1a7b33b1f0c0a063901e4768bf93d844b`
  - `test/runtime/test_d51_diffusion_blocks.py`: `fd32da8908e6dfaec4ded2d4ca2c37e098e19d81c0b1c7439ec71baad1a323b7`
  - Gitignored `runs/dev_w26_d51_u160_lr5e3.json` *(original host)*: `658de03afff38b8df9ad9647080928d96260b051b5c18dee9eda30b3de621bc1`
  - Gitignored `runs/held_out_w26_d51.json` *(original host)*: `d65828baf77d107351cfde50a1c399695e84b41bcd9bdb6c18bd359a92d8d51c`
