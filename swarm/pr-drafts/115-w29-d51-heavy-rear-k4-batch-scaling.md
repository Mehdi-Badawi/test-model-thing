> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w29-d51-heavy-rear-k4-batch-scaling` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `1ed10eb23e16d89da0c3b166346f85c0641affbd` *(docs-only report over freeze `3f41a453c2e899d3805d19ab45acd8fefa776390`; built cleanly on [PR Draft #111](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/111-w28-d51-high-power-unequal-123.md) `2e096553` without modifying Wave 27/28 frozen files; preregistration `docs/w29-d51-heavy-rear-k4-batch-scaling-prereg.md` inside freeze; `git diff --binary 3f41a453c2e899d3805d19ab45acd8fefa776390..HEAD -- src/ test/ scripts/ docs/w29-d51-heavy-rear-k4-batch-scaling-prereg.md` is `0` bytes; `0` `.local` emails across `15` commits ahead of `origin/experiments`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 4 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W29-D51-HEAVY-REAR-K4`, `claudeAgent/claude-sonnet-5-5`, **`196 passed, 0 failed, 0 skipped in 20.63s`** VPS Linux CPU with `PYTHONPATH=$PWD/src`; Neon author `196 passed` pre- and post-freeze; `4/4` LF freeze SHA-256 digests, full-inventory peaks, DAG simulator, and Part 1/Part 2 `df=4` Holm statistics independently verified)

# PR Title: Partner `D#51`: `K = 4` Heavy-Rear Depth Scaling & Eager/Stale Pipeline Updates (`docs/w29-d51-heavy-rear-k4-batch-scaling.md`)

## Summary & Held-Out Results (`(27501, 27512, 27523, 27534, 27545)`, `wall = 1,759.1 s`, `workers = 2`, `110` Runs)
Directly extending Wave 28's `n = 10` `[1,2,3]` breakthrough (`2e096553`) to `K = 4` 8-layer models (`0.0%` intra-arch parameter change) and testing eager/stale overlapped boundary updates (`tau in {0, 1, 2}`):

### Part 1 — `K = 4` 8-Layer Unequal Depth Scaling (`50` Runs, `m = 9` Holm per Arch)
| Arch | Partition | Params | Prose BPB ↓ | Assoc / Live Recall | Full-Inv Peak | Layer-Only Peak | Train tok/s |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `tmt0` | `e2e_k1 [8]` | `44,513` | **`2.807 ± 0.137`** | `34.7%` / `32.8%` | `604.8 KB` | `537.6 KB` | **`4,256`** |
| `tmt0` | `diff_k4_2222 [2,2,2,2]` | `44,513` | `6.565 ± 0.740` | `32.2%` / `31.4%` | **`470.4 KB`** | **`134.4 KB`** | `1,687` |
| `tmt0` | `diff_k4_1223 [1,2,2,3]` | `44,513` | `4.629 ± 0.495` | `29.4%` / `30.6%` | **`470.4 KB`** | `201.6 KB` | `1,600` |
| `tmt0` | `diff_k4_1124 [1,1,2,4]` | `44,513` | **`3.887 ± 0.617`** | `31.6%` / `31.1%` | **`470.4 KB`** | `268.8 KB` | `1,577` |
| `tmt0` | `diff_k4_4211 [4,2,1,1]` | `44,513` | `8.243 ± 1.541` | `28.1%` / `29.2%` | `604.8 KB` | `268.8 KB` | `1,658` |
| `gdn` | `e2e_k1 [8]` | `44,359` | **`2.157 ± 0.102`** | `27.5%` / `26.9%` | `491.4 KB` | `436.8 KB` | **`760`** |
| `gdn` | `diff_k4_2222 [2,2,2,2]` | `44,359` | `5.412 ± 0.497` | `24.4%` / `26.6%` | **`382.2 KB`** | **`109.2 KB`** | `480` |
| `gdn` | `diff_k4_1223 [1,2,2,3]` | `44,359` | `4.543 ± 0.471` | `25.9%` / `26.9%` | **`382.2 KB`** | `163.8 KB` | `478` |
| `gdn` | `diff_k4_1124 [1,1,2,4]` | `44,359` | **`3.995 ± 0.611`** | `30.3%` / `27.8%` | **`382.2 KB`** | `218.4 KB` | `455` |
| `gdn` | `diff_k4_4211 [4,2,1,1]` | `44,359` | `7.233 ± 1.109` | `24.4%` / `25.0%` | `491.4 KB` | `218.4 KB` | `484` |

- **Decisive `tmt0` Heavy-Rear Generalization (`9/9` BPB contrasts Holm-sig, `5/5` seeds each):** `[1,2,2,3] - [2,2,2,2]` = **`-1.936` BPB** (`p_holm = 0.00674`); `[1,1,2,4] - [2,2,2,2]` = **`-2.678` BPB** (`p_holm = 0.00739`); steep vs mild `[1,1,2,4] - [1,2,2,3]` = **`-0.743` BPB** (`p_holm = 0.04516`); heavy-front `[4,2,1,1] - [2,2,2,2]` = **`+1.678` BPB** worse (`p_holm = 0.04947`).
- **`gdn` Directional Match (`5/9` Holm-sig at `n=5`, `m=9`):** Strict mean ordering matches `tmt0` (`[1,1,2,4]` `3.995 < [1,2,2,3] 4.543 < [2,2,2,2] 5.412 < [4,2,1,1] 7.233`); both heavy-rear partitions beat `[4,2,1,1]` with Holm significance (`p_holm <= 0.03183`, `5/5`), while vs `[2,2,2,2]` they stay directional (`-1.416`, `p_raw=0.02857`, `p_holm=0.08572`; `-0.869`, `p_holm=0.20942`; `4/5` each). Zero Holm-significant recall penalties (`p_holm >= 0.081`); RSS flat at `89–95 MB`.

### Part 2 — Eager/Stale Overlapped Pipeline (`tau in {0, 1, 2}` on 8-Layer `tmt0`)
- **High Staleness Tolerance & Sync-Bubble Elimination:** `0/12` staleness BPB degradations are Holm-significant despite rising boundary drift MSE (`0.0000 -> 0.0003–0.0006 -> 0.0013–0.0026`), while `tau >= 1` eliminates `100%` of simulated cross-node sync bubbles (`1.90x` simulated speedup on `[1,2,2,3]` and `2.68x` on `[2,2,2,2]` at `comm_lat = 4`).
- **Honest Null/Negative on `diffusion` vs Greedy `local_ce`:** Paired `DiD(tau)` is **null (`0/4` significant, `p_holm >= 0.29882`)**, and greedy `local_ce` had lower absolute BPB point estimates than `diffusion` in **`6/6` `(partition, tau)` cells** (`-0.536` to `-1.248` BPB, `25/30` seed-cell wins, `0/6` Holm-sig) at `43%` lower full-inventory peak stage memory at `tau = 0` (`268.8 KB` vs `470.4 KB`).

## Non-Blocking Audit Disclosures (`0/0/0/4` Low)
1. **`L1` Rounding:** Exact P1-H4 cutoff is `p_holm <= 0.04516` (printed `"<= 0.045"`) and `DiD` minimum is `p_holm = 0.29882` (printed `">= 0.299"`).
2. **`L2` Shared Baseline:** Part 2 `tau = 0` diffusion cells reuse Part 1's `[2,2,2,2]` and `[1,2,2,3]` runs (`4/6` & `29/30` include that replicate).
3. **`L3` Emulator vs Analytic Ring:** Emulator recomputes boundaries from `tau`-lagged snapshots; `+tau` ring tensors model hypothetical pipeline deployment (`runs/` simulator + analytic full inventory).
4. **`L4` Unit-Test Coverage:** `_paired_did_family` / runner held-out override guard / non-tautological trainer gradient detach tests are left for follow-up hardening.
*(Gitignored raw held-out JSON SHA-256: `c83e307c3af2e841c7ff027f8337151964d2a50b4b420aa4241e8894997fd012`, lock: `d03c275767a63ed458af6acea5fc1a6ac51c647315e9dd5319b9cac3c074c97b` on Host R.)*

## LF-Normalized SHA-256 Digest Manifest (`3f41a453c2e899d3805d19ab45acd8fefa776390`, `4/4` Verified)
- `src/tmt/runtime/d51_heavy_rear_k4_eager.py`: `18ae2449ba5a083f8918aee7d9ca6d46c9ea67bb177fa1b902cb418e70cfb31a`
- `scripts/run_d51_heavy_rear_k4_eager.py`: `57afd3a6a6e36523f850a3624770de78961906fe684705d5fc11983761e8819a`
- `test/runtime/test_d51_heavy_rear_k4_eager.py`: `fbe29ed8c73fe5350d49d6db355e5e1ad059f32d8615c64a5646aa6f8b72cd7a`
- `docs/w29-d51-heavy-rear-k4-batch-scaling-prereg.md`: `e9ef572fc645ee1eff00003350dad6134bc08ade841a5bd5235668f018f282ee`
