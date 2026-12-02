> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/i10-complex-rtrl-traces` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `bdf4a837489cb4636d8a414a33d7e651c875cb16` *(report over freeze `9ef62c80a5fcfcb61499573b83c317e52086e2c0`, stacked on `origin/feat/gdn-cms-block` `62e0a46107b8bcadef1b71fd180e1927d38dae5e`; `git diff --binary 9ef62c80a5fcfcb61499573b83c317e52086e2c0..HEAD -- src/ test/` is `0` bytes; post-freeze adds ONLY `docs/i10-complex-rtrl-traces.md`; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0` blockers)** (`R-AUDIT-CLAUDE-I10-COMPLEX-RTRL`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `4` Low**, **`118 passed in 9.24s`** Host R WSL1 CPU; author run **`118 passed in 18.42s`**; `3/3` frozen LF SHA-256 digests matched; `--mode grad` parity & `df=4` Student-t + Holm math independently verified)

# PR Title: Partner `I#10` Strictly-Online Multi-Timescale Complex Recurrence & `2x2` Structured RTRL Traces (`docs/i10-complex-rtrl-traces.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `7601, 7612, 7623, 7634, 7645`, `0` BPTT, `O(1)` Sequence State)
Addressing `I#10` (`dino65-dev`, `jrz97619761`) under strict online updates (`0` BPTT, constant `O(1)` sequence state; sparse per-token input Jacobian trace bounded by vocab `257`), five parameter-matched arms (`17,825–18,147` params, `<= 1.81%` spread at `dim=32, layers=1, vocab=257`) calibrated exclusively on dev seeds `(11, 22, 33)` were evaluated once behind an `O_EXCL` lock (`runs/i10_heldout.lock`) on fresh held-out seeds `(7601, 7612, 7623, 7634, 7645)`:

### 1. Exact `2x2` RTRL Gradient Parity vs Unrolled BPTT (`--mode grad`, `8`-Step Sequence)
| Arm | Cosine Sim vs BPTT | Relative L2 Error | Max Abs Diff |
| :--- | ---: | ---: | ---: |
| `tmt0` | `1.00000005` | `1.522e-08` | `1.490e-08` |
| `tmt0_multiscale` | `0.99999994` | `1.928e-08` | `2.980e-08` |
| `complex_diag_trace` | `0.91582559` | `4.035e-01` | `4.488e-01` |
| `complex_rtrl_2x2` | `1.00000003` | `5.034e-08` | `5.960e-08` |

`complex_rtrl_2x2` matches unrolled BPTT to float32 precision (`max_abs_diff = 5.960e-08`), whereas omitting off-diagonal `2x2` rotation/phase cross-coupling (`complex_diag_trace`) produces `40.35%` relative L2 gradient error.

### 2. Held-Out Recall (`4`-Choice, Chance = `25%`), Next-Byte BPB, Learned Half-Lives & CL Shift
| Arm | Recall@4 | Recall@16 | Recall@64 | Recall Mean | Next-Byte BPB | Half-Life (Min/Med/Max) | FormatControl | Throughput (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `0.3400` | `0.3100` | `0.3000` | `0.3167` | `6.7709` | `0.80 / 1.87 / 9.61` | `1.0000` | `1,242.9` |
| `tmt0_multiscale` | `0.8800` | `0.7900` | `0.7000` | `0.7900` | `7.6336` | `0.85 / 8.84 / 172.49` | `0.4000` | `1,112.3` |
| `complex_diag_trace` | `0.7300` | `0.2900` | `0.2800` | `0.4333` | `6.4903` | `0.96 / 9.56 / 79.29` | `0.8000` | `273.4` |
| `complex_rtrl_2x2` | **`1.0000`** | **`0.8900`** | **`0.7500`** | **`0.8800`** | `6.8050` | `0.97 / 11.24 / 61.88` | **`1.0000`** | `157.9` |
| `gdn` | `0.3000` | `0.3000` | `0.2700` | `0.2900` | **`6.1943`** | `12.91 / 12.91 / 12.91` | `0.8000` | `321.0` |

- **Holm-Bonferroni Paired Student-t Highlights (`df=4`, `m=4` Comparators per Metric Family):**
  - `recall_mean`: `complex_rtrl_2x2` beats `tmt0` (**`+56.33 pp`**, `p_holm = 0.0022`), `gdn` (**`+59.00 pp`**, `p_holm = 0.0023`), and `complex_diag_trace` (**`+44.67 pp`**, `p_holm = 0.0103`).
  - `recall_16`: beats `tmt0` (`+58.00 pp`, `p_holm = 0.0001`), `complex_diag_trace` (`+60.00 pp`, `p_holm = 0.0091`), and `gdn` (`+59.00 pp`, `p_holm = 0.0130`); `recall_64`: beats `complex_diag_trace` (`+47.00 pp`, `p_holm = 0.0467`).
  - `bpb` & `FormatControl`: beats `tmt0_multiscale` on streaming BPB (**`-0.8286 BPB`**, `6.8050` vs `7.6336`, `p_holm = 0.0202`) while restoring `FormatControl` (`1.0000` vs `0.4000`).

## Honest Tradeoffs, Null Results & Audit Low Findings (`0/0/0/4`, `0` Blockers)
1. **Multi-Timescale Real Init Drives Most Recall Gain vs `tmt0`:** `tmt0_multiscale` reaches `0.7900` recall mean; `complex_rtrl_2x2`'s `+9.00 pp` recall advantage over `tmt0_multiscale` is **not statistically significant** (`p_holm = 0.4034`). Its clean advantage over `tmt0_multiscale` is streaming BPB (`-0.8286`, `p_holm = 0.0202`) and `FormatControl`.
2. **`~7.9x` CPU Throughput Overhead & CL Shift Null:** `complex_rtrl_2x2` runs at `157.9 tok/s` (`~7.9x` slower than `tmt0` `1,242.9 tok/s`, `~2.0x` slower than `gdn` `321.0 tok/s`). All `cl_unchanged` and `cl_revised` contrasts are null (`p_holm = 1.0000`), and `gdn` holds the lowest raw BPB (`6.1943` vs `6.8050`, `p_holm = 0.2392`).
3. **Audit Non-Blocking Low Findings (`L1–L4`, Claude `R-AUDIT-CLAUDE-I10-COMPLEX-RTRL`):**
   - `L1`: Gitignored `runs/i10_heldout_results.json` & `runs/i10_heldout.lock` are absent from checkout (digests `aebf7936...` / `0d9c1022...` & raw CL JSON rows could not be re-derived from disk; `recall_*` & `bpb` rows verified from published tables).
   - `L2`: Reported `peak_mb` (`28.1–41.2 MB`) reflects single-process `ru_maxrss` high-water mark, not per-arm incremental RSS.
   - `L3`: Runner helpers (`paired_stats`, `holm_bonferroni`, `O_EXCL` lock, seed guard) lack dedicated unit tests and were verified via inspection & independent recomputation.
   - `L4`: Holm is applied per metric (`m=4`) rather than globally across all `24` contrasts; `--mode grad` checks one 8-step sequence / seed with `w_g` & `w_theta` perturbed from zero; `embedrows` trace grows with distinct tokens up to `vocab=257` (`O(1)` in sequence length).

## Verification & LF-Normalized SHA-256 Digests (`9ef62c80a5fcfcb61499573b83c317e52086e2c0`)
- **Cross-Family Audit (`R-AUDIT-CLAUDE-I10-COMPLEX-RTRL`):** **`PASS WITH FINDINGS` (`0/0/0/4`, `0` blockers)**, **`118 passed in 9.24s`** on Host R WSL1 CPU (author run **`118 passed in 18.42s`**), plus verbatim `--mode grad` reproduction.
- **LF Git-Blob & Disclosed Artifact SHA-256 Digests:**
  - `src/tmt/runtime/complex_rtrl_i10.py`: `2490cb66bf3bcf87084af74d7cd51ef8e8bd5d16e69ad47ade2acc0ead0471d3`
  - `test/runtime/test_complex_rtrl_i10.py`: `487dcfcdb33c1ab0e19f09b1997b65b2f082508eb3ff61483e4ca34ac588fe58`
  - `scripts/run_complex_rtrl_i10.py`: `0047f083269a9a65fe9d0189399639687a7346e5911fb62a23c6aa4f74253dbe`
  - Gitignored `runs/i10_heldout_results.json`: `aebf7936e0d8448a729c4bb245357b72ab0ec01ffd0060a5db68c92ac2470001`
  - Gitignored `runs/i10_heldout.lock`: `0d9c10229ff2820a454bddba17e818769700475adfea5649fd9b6b567a4dd9a9`
- **Hygiene:** `git diff --binary 9ef62c80a5fcfcb61499573b83c317e52086e2c0..HEAD -- src/ test/` is `0` bytes; `0` `.local` ancestor emails; empty `git ls-files runs`; clean working tree; zero PII or local paths.
