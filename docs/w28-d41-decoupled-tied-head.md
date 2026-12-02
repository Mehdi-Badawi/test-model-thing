# Wave 28 `D#41`: Decoupled Tied Output Heads (`R-W28-HYDROGEN-D41-DECOUPLED-TIED-HEAD`)

**Date:** 2026-12-02  
**Branch:** `feat/w28-d41-decoupled-tied-head`  
**Base Wave 27 SHA (untouched frozen benchmark/docs):** `97871bdcd30c6f01908621fa3761a4d1d982faa6` (`origin/feat/w27-d41-weight-tying-batch`)  
**Wave 28 Freeze SHA:** `73a7982f3bb1df05aa0ea76672bc7e3b49c32c5f`  
**Preregistration:** [docs/w28-d41-decoupled-tied-head-prereg.md](docs/w28-d41-decoupled-tied-head-prereg.md)  
**Lock File:** `runs/held_out_w28_d41_decoupled_tied_head.lock` (single uninterrupted atomic `O_EXCL` held-out run)  
**Raw Held-Out JSON:** `runs/held_out_w28_d41_decoupled_tied_head.json`  
**Raw Held-Out JSON SHA-256:** `f4d25539288ad97ec071ddeff854ebb1d20bc51f801fabecf97f763d52a42354`  
**Held-Out Seeds:** `(27101, 27112, 27123, 27134, 27145)` (`5` seeds x `16` arms = `80` runs, `wall = 2364.80s`, `workers = 1`, `opt_step = 320`)  
**Frozen Hyperparameters:** `rmsnorm_init_scale = 1.5`, `lowrank_rank = 4`, `lowrank_init_scale = 0.5` (`bpe_vocab_size = 1025`, `bpe_merges_count = 768`)  
**Statistical Families:** `10` metric families, `m = 24` pairwise contrasts per family (`4` cells x `6` pairwise variant contrasts), paired two-sided Student-t (`df = 4`), `alpha = 0.05` Holm-Bonferroni per family.

---

## 1. Executive Summary & Honest Scientific Verdict

Wave 28 tested two lightweight, opt-in decoupled tied output heads (`<= 2%` extra parameters vs. `untied`, preserving `> 40%` parameter savings on `bpe1025`) to determine whether small output-side projections before the shared transposed embedding $E^T$ can close plain `tie_weights=True`'s two Wave 27 regressions:
1. **`byte` prose BPB degradation** (Wave 27 `byte:tmt0`: `+0.894` BPB, $p_{\text{Holm}}=0.027$; Wave 28 held-out `tied_plain - untied`: `+0.399` BPB on `byte:tmt0` and `+0.229` BPB on `byte:tmt0x3+swa`, neither Holm-significant on the fresh 5-seed held-out set).
2. **`bpe1025:tmt0x3+swa` live recall collapse** (Wave 27: `-21.72 pp`, `77.50% -> 55.78%`; Wave 28 held-out `tied_plain - untied`: **`-37.66 pp`**, `92.66% -> 55.00%`, 95% CI `[-47.72, -27.59]`, $t_4 = -10.385$, $p_{\text{raw}} = 0.00049$, $p_{\text{Holm}} = 0.01116$).

**Verdict:** Neither decoupled tied head resolved the combined Wave 28 target under the preregistered `<= 2%` extra-parameter constraint (`rmsnorm_init_scale = 1.5`, `lowrank_rank = 4`, `lowrank_init_scale = 0.5`). Both modes cleanly met every parameter budget constraint (`<= 1.85%` extra params vs. `untied`; `45.00%` / `42.14%` savings for `tied_rmsnorm_scale` and `44.70%` / `41.85%` savings for `tied_lowrank_proj` on `bpe1025`) and preserved plain tying's parameter, optimizer-state, training peak-memory, and `B32` inference peak-memory savings on `bpe1025`. However, neither head closed both task regressions simultaneously, and both exhibited concrete tradeoffs or nulls:

| Question | `tied_rmsnorm_scale` Result | `tied_lowrank_proj` (`r=4`) Result | Outcome |
| --- | --- | --- | --- |
| **Keeps `> 40%` param savings on `bpe1025` & `<= 2%` extra vs. `untied`?** | Yes (`45.00%` / `42.14%` savings; `+0.87%` to `+0.98%` extra params; `< 1%` budget met) | Yes (`44.70%` / `41.85%` savings; `+1.27%` to `+1.85%` extra params; `<= 2%` budget met) | **Pass (exact)** |
| **Closes `byte` prose BPB gap vs. `untied`?** | Improved `byte:tmt0` vs. `tied_plain` across `5/5` seeds (`2.980 -> 2.799`, `-0.182` BPB, $p_{\text{raw}}=0.01822$, $p_{\text{Holm}}=0.34611$), leaving `+0.218` BPB vs. `untied` (`2.581`); flat vs. `tied_plain` on `byte:tmt0x3+swa` (`2.831` vs. `2.855`). | **Regressed** vs. `untied` (`+0.668` on `byte:tmt0`, `5/0/0`, $p_{\text{raw}}=0.01438$, $p_{\text{Holm}}=0.30205$; `+0.480` on `byte:tmt0x3+swa`, `5/0/0`, $p_{\text{raw}}=0.01483$, $p_{\text{Holm}}=0.30205$) and numerically worse than `tied_plain`. | **Partial (`rmsnorm` on `tmt0`) / Negative (`lowrank`)** |
| **Closes `bpe1025:tmt0x3+swa` live recall drop?** | **Worse:** `49.22%` vs. `55.00%` `tied_plain` (`-5.78 pp`, `0/5/0`, $p_{\text{Holm}}=0.76210$) and `92.66%` `untied` (`-43.44 pp`, $p_{\text{Holm}}=0.00138$). | **Null vs. `tied_plain`:** `56.56%` vs. `55.00%` (`+1.56 pp`, 95% CI `[-17.58, +20.71]`, $p_{\text{Holm}}=1.00000$, `2/3/0`), still `-36.09 pp` below `untied` ($p_{\text{raw}}=0.00417$, $p_{\text{Holm}}=0.08754$). | **Negative / Null** |
| **Preserves `byte:tmt0x3+swa` live recall?** | **Severe collapse:** `58.75%` (`1h=72.5% / 2h=45.0%`, `hop1=31.6%`) vs. `97.81%` `tied_plain` and `100.00%` `untied` (`multihop` `-50.94 pp` vs. `tied_plain`, $p_{\text{Holm}}=0.00354$; `-55.00 pp` vs. `untied`, $p_{\text{Holm}}=0.00530$). | **Preserved:** `98.59%` (`1h=100.0% / 2h=97.2%`, `hop1=100.0%`), no regression vs. `tied_plain` (`+0.78 pp`, $p_{\text{Holm}}=1.00000$). | **`rmsnorm` collapses / `lowrank` safe** |
| **Side effects on `bpe1025` prose BPB?** | **Degrades** `bpe1025` prose BPB vs. `tied_plain` (`1.182` vs. `0.973` on `tmt0`, `+0.209`, `5/0/0`, $p_{\text{raw}}=0.01224$; `1.170` vs. `1.025` on `tmt0x3+swa`, `+0.146`, $p_{\text{raw}}=0.04319$). | Matches `tied_plain` (`0.978` vs. `0.973` on `tmt0`; `1.044` vs. `1.025` on `tmt0x3+swa`) and improves `bpe1025:tmt0` vs. `untied` (`-0.074`, `0/5/0`, $p_{\text{raw}}=0.02320$). | **`rmsnorm` hurts / `lowrank` neutral** |

### Mechanistic Interpretation

1. **`tied_rmsnorm_scale` trades scalar norm expressiveness for `tmt0` calibration:** Inserting pre-head `nn.RMSNorm(dim)` before $E^T$ removes hidden-vector radial norm degrees of freedom at the output head. On `byte:tmt0` that consistently lowered `prose_bpb` relative to `tied_plain` (`-0.182` on `5/5` seeds) and gave a small numerical `live_recall_choice` bump on `tmt0` (`4/5` seeds higher on both `byte` `+2.19 pp` and `bpe1025` `+6.25 pp`). On `tmt0x3+swa`, however, stripping radial magnitude information severely damaged SWA/recurrent induction readout on `byte:tmt0x3+swa` (`100.00% -> 58.75%`, `multihop_choice` `-55.00 pp` vs. `untied`, $p_{\text{Holm}}=0.00530$) and hurt `bpe1025` prose BPB (`+0.209` on `tmt0`, `+0.146` on `tmt0x3+swa` vs. `tied_plain`).
2. **`tied_lowrank_proj` (`r=4`) is SWA-safe on bytes but leaves shared-embedding BPE interference intact:** Because $h + (hA)B$ preserves the residual path without RMS normalization, `byte:tmt0x3+swa` live recall stayed near ceiling (`98.59%`, significantly beating `tied_rmsnorm_scale` on `multihop_choice` by `+52.19 pp`, $p_{\text{Holm}}=0.01161$), and `bpe1025` prose BPB matched `tied_plain`. Yet a `<= 2%`-parameter rank-4 residual rotation before the same $1025 \times 45$ embedding transpose $E^T$ cannot separate input-token embedding lookup gradients from output-softmax classification competition under short `opt_step=320` training—resulting in a `bpe1025:tmt0x3+swa` live recall null (`56.56%` vs. `55.00%` `tied_plain`, `+1.56 pp`, $p_{\text{Holm}}=1.00000$; `1/5` seed `27101` reached `98.4%` 1-hop while `4/5` stayed in `40.6%–73.4%`) and consistent `byte` BPB degradation (`3.249` vs. `2.581` `untied` on `tmt0`, `3.106` vs. `2.626` on `tmt0x3+swa`).

---

## 2. Freeze Digests & Reproducibility Verification

LF-normalized SHA-256 digests (`git show 73a7982f3bb1df05aa0ea76672bc7e3b49c32c5f:<path> | sha256sum`):

| Frozen File | LF-Normalized SHA-256 |
| --- | --- |
| `src/tmt/model/model.py` | `dee7f4f53df935a4714ff4eab3b0e56040369e3ce541da1a4e0c0ffdaa1cd7e0` |
| `src/tmt/model/hybrid.py` | `9110ae9a13524fa655368e8b05701f5f54199cf82cbf2c513c92eacbda7c8c16` |
| `src/tmt/runtime/checkpoint.py` | `2f9a6f7710070d4237460930b11e0fda4236cec9207ed0ed84213f6dfecbf675` |
| `src/tmt/runtime/w28_decoupled_tied_head_benchmark.py` | `53fdbfb9a7691f5747631507d3743183b9b55cd0914c5991bcd5af92252493c0` |
| `test/model/test_decoupled_tied_head.py` | `a289037d93cdd85aa47b1cc32e24c8f85c849f3c69b24117d3d32a76f61d1bfd` |
| `scripts/w28_d41_report.py` | `818db98b45f79059e95140af40eae27e58ab6614da3864a51f6f7fd086224506` |
| `scripts/w28_d41_digests.py` | `f6f70b2008b52be78014ee866dd47dc02e9e81c57fdae2f7f02077d27a6e77b1` |
| `docs/w28-d41-decoupled-tied-head-prereg.md` | `a3eb28b3dbc945e929fb0147e2a427aba793347e69bef3b9e23222ae31ae9234` |

### Exact-Choice Parity Audit

Across all `80` held-out runs, `exact_choice_mismatches = 1/80`:
- **`seed=27101`, `byte:tmt0x3+swa:tied_plain`:** `live_recall_choice = 0.984375` (`98.4%`) vs. `live_recall_exact = 0.9765625` (`97.7%`), driven by `multihop_choice = 0.96875` (`96.9%`) vs. `multihop_exact = 0.953125` (`95.3%`), with `assoc_choice = assoc_exact = 1.0`.
- All remaining `79/80` held-out runs had `0` difference between candidate-restricted choice accuracy and unconstrained greedy argmax (`|choice - exact| <= 1e-9`), including every `tied_rmsnorm_scale` and `tied_lowrank_proj` run.

### Protocol Note (`L2`)

In the frozen held-out runner, `acquire_held_out_lock` precedes `build_w28_arm_specs` parameter-budget validation, which is intentionally conservative because it claims the atomic `O_EXCL` lock (`runs/held_out_w28_d41_decoupled_tied_head.lock`) up front before launching or validating any held-out execution.

---

## 3. Dev Calibration vs. Held-Out Comparison

Comparing the 3-seed frozen-hyperparameter dev baseline (`runs/dev_cal_w28_final.json`, seeds `(11, 22, 33)`) against the 5-seed held-out evaluation (`runs/held_out_w28_d41_decoupled_tied_head.json`, seeds `(27101, 27112, 27123, 27134, 27145)`):

| Arm | Dev Prose BPB (`n=3`) | Held-Out Prose BPB (`n=5`) | Dev Live Recall | Held-Out Live Recall |
| --- | ---: | ---: | ---: | ---: |
| `byte:tmt0:untied` | 2.412 ± 0.515 | 2.581 ± 0.435 | 46.35% | 55.62% |
| `byte:tmt0:tied_plain` | 2.879 ± 0.550 | 2.980 ± 0.328 | 40.62% | 45.16% |
| `byte:tmt0:tied_rmsnorm_scale` | 2.621 ± 0.271 | 2.799 ± 0.413 | 46.09% | 47.34% |
| `byte:tmt0:tied_lowrank_proj` | 3.004 ± 0.739 | 3.249 ± 0.174 | 36.72% | 43.59% |
| `byte:tmt0x3+swa:untied` | 2.507 ± 0.318 | 2.626 ± 0.085 | 99.74% | 100.00% |
| `byte:tmt0x3+swa:tied_plain` | 2.941 ± 0.333 | 2.855 ± 0.272 | 99.48% | 97.81% |
| `byte:tmt0x3+swa:tied_rmsnorm_scale` | 2.916 ± 0.272 | 2.831 ± 0.270 | 73.70% | 58.75% |
| `byte:tmt0x3+swa:tied_lowrank_proj` | 2.790 ± 0.296 | 3.106 ± 0.272 | 97.66% | 98.59% |
| `bpe1025:tmt0:untied` | 1.027 ± 0.051 | 1.051 ± 0.055 | 48.96% | 53.44% |
| `bpe1025:tmt0:tied_plain` | 0.987 ± 0.058 | 0.973 ± 0.055 | 38.80% | 45.62% |
| `bpe1025:tmt0:tied_rmsnorm_scale` | 1.251 ± 0.040 | 1.182 ± 0.100 | 46.09% | 51.88% |
| `bpe1025:tmt0:tied_lowrank_proj` | 1.069 ± 0.049 | 0.978 ± 0.061 | 42.71% | 44.84% |
| `bpe1025:tmt0x3+swa:untied` | 1.083 ± 0.029 | 1.046 ± 0.026 | 97.14% | 92.66% |
| `bpe1025:tmt0x3+swa:tied_plain` | 1.081 ± 0.073 | 1.025 ± 0.102 | 50.52% | 55.00% |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 1.186 ± 0.155 | 1.170 ± 0.134 | 39.84% | 49.22% |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 1.045 ± 0.054 | 1.044 ± 0.036 | 50.00% | 56.56% |

The qualitative patterns from dev held up on held-out: `tied_rmsnorm_scale` consistently collapsed `byte:tmt0x3+swa` live recall (`73.70%` dev -> `58.75%` held-out) and worsened `bpe1025` prose BPB, while `tied_lowrank_proj` matched `tied_plain` on `bpe1025:tmt0x3+swa` live recall (`50.00%` vs `50.52%` dev; `56.56%` vs `55.00%` held-out) while performing worst on `byte:tmt0` BPB (`3.004` dev; `3.249` held-out). Note also that `tied_lowrank_proj`'s apparent dev BPB edge on `byte:tmt0x3+swa` (`2.790` vs `2.941`) reversed on held-out (`3.106` vs `2.855`).

---

## 4. Held-Out 16-Arm Summary Tables (`opt_step = 320`, `n = 5`)

### 4.1 Task Performance, Parameter Budgets & Inference Throughput

| Arm | `dim` | Params | Save % | Extra % | Prose BPB | Live Recall (`1h / 2h`, Hop-1) | B8 / B32 tok/s | Param+Opt MB | Train Peak / B32 Peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `byte:tmt0:untied` | 48 | 34,721 | 0.00% | 0.00% | 2.581 ± 0.435 | 55.62% (55.6% / 55.6%, 16.6%) | 8,040 / 11,937 | 0.397 | 12.63 / 14.95 |
| `byte:tmt0:tied_plain` | 48 | 22,128 | 36.27% | 0.00% | 2.980 ± 0.328 | 45.16% (46.6% / 43.8%, 15.3%) | 9,419 / 12,079 | 0.253 | 12.73 / 14.65 |
| `byte:tmt0:tied_rmsnorm_scale` | 48 | 22,433 | 35.39% | 0.88% | 2.799 ± 0.413 | 47.34% (47.2% / 47.5%, 18.4%) | 9,368 / 12,186 | 0.257 | 12.59 / 15.00 |
| `byte:tmt0:tied_lowrank_proj` | 48 | 22,769 | 34.42% | 1.85% | 3.249 ± 0.174 | 43.59% (40.6% / 46.6%, 13.8%) | 9,591 / 12,047 | 0.261 | 12.67 / 14.93 |
| `byte:tmt0x3+swa:untied` | 40 | 34,329 | 0.00% | 0.00% | 2.626 ± 0.085 | 100.00% (100.0% / 100.0%, 100.0%) | 9,015 / 10,989 | 0.393 | 10.91 / 14.55 |
| `byte:tmt0x3+swa:tied_plain` | 40 | 23,792 | 30.69% | 0.00% | 2.855 ± 0.272 | 97.81% (99.7% / 95.9%, 98.4%) | 9,150 / 11,241 | 0.272 | 10.77 / 14.58 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale` | 40 | 24,089 | 29.83% | 0.87% | 2.831 ± 0.270 | 58.75% (72.5% / 45.0%, 31.6%) | 8,748 / 11,354 | 0.276 | 10.71 / 14.53 |
| `byte:tmt0x3+swa:tied_lowrank_proj` | 40 | 24,369 | 29.01% | 1.68% | 3.106 ± 0.272 | 98.59% (100.0% / 97.2%, 100.0%) | 9,069 / 10,614 | 0.279 | 10.69 / 14.63 |
| `bpe1025:tmt0:untied` | 48 | 109,217 | 0.00% | 0.00% | 1.051 ± 0.055 | 53.44% (55.0% / 51.9%, 20.6%) | 3,097 / 3,409 | 1.250 | 13.27 / 23.65 |
| `bpe1025:tmt0:tied_plain` | 48 | 58,992 | 45.99% | 0.00% | 0.973 ± 0.055 | 45.62% (48.4% / 42.8%, 15.0%) | 4,354 / 5,221 | 0.675 | 12.69 / 23.07 |
| `bpe1025:tmt0:tied_rmsnorm_scale` | 48 | 60,065 | 45.00% | 0.98% | 1.182 ± 0.100 | 51.88% (52.2% / 51.6%, 19.4%) | 4,076 / 4,927 | 0.687 | 12.75 / 22.52 |
| `bpe1025:tmt0:tied_lowrank_proj` | 48 | 60,401 | 44.70% | 1.29% | 0.978 ± 0.061 | 44.84% (43.1% / 46.6%, 13.4%) | 4,770 / 5,208 | 0.691 | 12.74 / 22.97 |
| `bpe1025:tmt0x3+swa:untied` | 45 | 109,352 | 0.00% | 0.00% | 1.046 ± 0.026 | 92.66% (95.9% / 89.4%, 87.2%) | 4,432 / 4,873 | 1.251 | 13.21 / 25.10 |
| `bpe1025:tmt0x3+swa:tied_plain` | 45 | 62,202 | 43.12% | 0.00% | 1.025 ± 0.102 | 55.00% (56.2% / 53.8%, 21.2%) | 4,928 / 5,289 | 0.712 | 12.83 / 24.86 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 45 | 63,272 | 42.14% | 0.98% | 1.170 ± 0.134 | 49.22% (50.9% / 47.5%, 14.1%) | 4,622 / 5,207 | 0.724 | 12.51 / 24.41 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 45 | 63,587 | 41.85% | 1.27% | 1.044 ± 0.036 | 56.56% (62.5% / 50.6%, 25.6%) | 4,687 / 5,096 | 0.728 | 12.48 / 24.26 |

### 4.2 Parameter Breakdown, Training Throughput & B1 Latency/Memory Footprint

| Arm | `enc_dec` | `trunk` | `head` | Train tok/s (mean ± sd) | B1 tok/s | Param+Opt MB | Active B1 / B8 / B32 MB | Peak B1 / B8 / B32 MB | Train Peak MB | Worker RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `byte:tmt0:untied` | 24,929 | 9,792 | 12,593 | 9,171.2 ± 1,631.3 | 2,879.7 | 0.397 | 0.40 / 0.40 / 0.40 | 3.66 / 6.04 / 14.95 | 12.63 | 87.2 |
| `byte:tmt0:tied_plain` | 12,336 | 9,792 | 0 | 8,938.2 ± 1,995.5 | 2,813.4 | 0.253 | 0.25 / 0.25 / 0.25 | 3.75 / 6.03 / 14.65 | 12.73 | 87.4 |
| `byte:tmt0:tied_rmsnorm_scale` | 12,641 | 9,792 | 305 | 8,389.1 ± 1,350.3 | 2,868.3 | 0.257 | 0.26 / 0.26 / 0.26 | 3.52 / 5.94 / 15.00 | 12.59 | 87.4 |
| `byte:tmt0:tied_lowrank_proj` | 12,977 | 9,792 | 641 | 8,843.0 ± 1,718.1 | 2,921.7 | 0.261 | 0.26 / 0.26 / 0.27 | 3.59 / 6.02 / 14.93 | 12.67 | 87.5 |
| `byte:tmt0x3+swa:untied` | 20,817 | 13,512 | 10,537 | 8,194.5 ± 2,111.5 | 2,892.0 | 0.393 | 0.40 / 0.40 / 0.40 | 2.95 / 5.21 / 14.55 | 10.91 | 87.5 |
| `byte:tmt0x3+swa:tied_plain` | 10,280 | 13,512 | 0 | 8,635.3 ± 1,673.6 | 3,154.9 | 0.272 | 0.28 / 0.28 / 0.28 | 2.81 / 5.06 / 14.58 | 10.77 | 87.5 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale` | 10,577 | 13,512 | 297 | 8,308.3 ± 1,694.7 | 2,989.7 | 0.276 | 0.29 / 0.29 / 0.29 | 2.66 / 5.00 / 14.53 | 10.71 | 87.5 |
| `byte:tmt0x3+swa:tied_lowrank_proj` | 10,857 | 13,512 | 577 | 8,525.4 ± 1,692.6 | 3,000.7 | 0.279 | 0.29 / 0.29 / 0.29 | 2.53 / 4.99 / 14.63 | 10.69 | 87.5 |
| `bpe1025:tmt0:untied` | 99,425 | 9,792 | 50,225 | 2,423.5 ± 530.8 | 2,133.7 | 1.250 | 1.26 / 1.25 / 1.25 | 5.42 / 8.96 / 23.65 | 13.27 | 87.8 |
| `bpe1025:tmt0:tied_plain` | 49,200 | 9,792 | 0 | 2,636.7 ± 500.1 | 2,212.0 | 0.675 | 0.68 / 0.68 / 0.68 | 4.68 / 8.36 / 23.07 | 12.69 | 88.0 |
| `bpe1025:tmt0:tied_rmsnorm_scale` | 50,273 | 9,792 | 1,073 | 2,409.9 ± 560.6 | 1,931.5 | 0.687 | 0.69 / 0.69 / 0.69 | 4.73 / 8.29 / 22.52 | 12.75 | 88.0 |
| `bpe1025:tmt0:tied_lowrank_proj` | 50,609 | 9,792 | 1,409 | 2,385.8 ± 593.8 | 2,167.0 | 0.691 | 0.70 / 0.69 / 0.69 | 4.49 / 8.36 / 22.97 | 12.74 | 88.0 |
| `bpe1025:tmt0x3+swa:untied` | 93,275 | 16,077 | 47,150 | 2,371.1 ± 508.7 | 2,189.0 | 1.251 | 1.27 / 1.27 / 1.27 | 4.80 / 8.60 / 25.10 | 13.21 | 88.1 |
| `bpe1025:tmt0x3+swa:tied_plain` | 46,125 | 16,077 | 0 | 2,435.1 ± 472.3 | 2,298.6 | 0.712 | 0.72 / 0.72 / 0.73 | 4.03 / 7.90 / 24.86 | 12.83 | 88.1 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 47,195 | 16,077 | 1,070 | 2,348.1 ± 493.1 | 2,123.5 | 0.724 | 0.74 / 0.74 / 0.74 | 3.93 / 7.82 / 24.41 | 12.51 | 88.1 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 47,510 | 16,077 | 1,385 | 2,474.5 ± 402.1 | 2,164.5 | 0.728 | 0.74 / 0.75 / 0.74 | 3.90 / 7.84 / 24.26 | 12.48 | 88.1 |

---

## 5. Per-Family Paired Student-t & Holm-Bonferroni Tables (`df = 4`, `m = 24` per family)

### 5.1 `prose_bpb`
| Comparison | Mean Diff (BPB) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | +0.399 | [−0.462, +1.261] | [−1.174, +1.972] | +1.287 | 0.26762 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | +0.218 | [−0.719, +1.155] | [−1.419, +1.854] | +0.646 | 0.55373 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | +0.668 | [+0.220, +1.116] | [−0.437, +1.772] | +4.139 | 0.01438 | 0.30205 | No | 5/0/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | −0.182 | [−0.312, −0.051] | [−0.496, +0.132] | -3.856 | 0.01822 | 0.34611 | No | 0/5/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | +0.268 | [−0.268, +0.805] | [−0.748, +1.285] | +1.389 | 0.23722 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | +0.450 | [−0.194, +1.094] | [−0.811, +1.711] | +1.940 | 0.12436 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | +0.229 | [−0.060, +0.517] | [−0.353, +0.811] | +2.200 | 0.09266 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | +0.205 | [−0.049, +0.459] | [−0.321, +0.730] | +2.240 | 0.08859 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | +0.480 | [+0.155, +0.804] | [−0.311, +1.270] | +4.102 | 0.01483 | 0.30205 | No | 5/0/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −0.024 | [−0.213, +0.165] | [−0.294, +0.246] | -0.351 | 0.74346 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | +0.251 | [−0.057, +0.559] | [−0.402, +0.903] | +2.262 | 0.08645 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +0.275 | [−0.051, +0.601] | [−0.446, +0.996] | +2.339 | 0.07950 | 1.00000 | No | 5/0/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | −0.079 | [−0.125, −0.033] | [−0.195, +0.037] | -4.760 | 0.00891 | 0.20482 | No | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | +0.130 | [+0.028, +0.232] | [−0.108, +0.368] | +3.537 | 0.02409 | 0.41754 | No | 4/1/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | −0.074 | [−0.131, −0.017] | [−0.209, +0.062] | -3.579 | 0.02320 | 0.41754 | No | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | +0.209 | [+0.075, +0.342] | [−0.125, +0.542] | +4.342 | 0.01224 | 0.26923 | No | 5/0/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | +0.005 | [−0.056, +0.066] | [−0.072, +0.081] | +0.220 | 0.83639 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | −0.204 | [−0.286, −0.122] | [−0.413, +0.005] | -6.918 | 0.00229 | 0.05499 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | −0.021 | [−0.142, +0.100] | [−0.209, +0.167] | -0.485 | 0.65335 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | +0.125 | [−0.026, +0.276] | [−0.203, +0.452] | +2.290 | 0.08386 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | −0.002 | [−0.058, +0.055] | [−0.058, +0.055] | -0.083 | 0.93810 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | +0.146 | [+0.007, +0.284] | [−0.172, +0.463] | +2.921 | 0.04319 | 0.69107 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | +0.019 | [−0.084, +0.123] | [−0.153, +0.191] | +0.521 | 0.63007 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | −0.126 | [−0.261, +0.008] | [−0.429, +0.177] | -2.607 | 0.05958 | 0.89369 | No | 0/5/0 |

### 5.2 `live_recall_choice`
| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | −10.47 | [−16.74, −4.20] | [−25.08, +4.14] | -4.634 | 0.00977 | 0.17493 | No | 0/5/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | −8.28 | [−12.08, −4.49] | [−17.76, +1.19] | -6.060 | 0.00374 | 0.08237 | No | 0/5/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | −12.03 | [−20.72, −3.34] | [−31.61, +7.55] | -3.843 | 0.01842 | 0.28953 | No | 0/5/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | +2.19 | [−1.47, +5.84] | [−4.97, +9.35] | +1.661 | 0.17195 | 1.00000 | No | 4/1/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | −1.56 | [−7.26, +4.14] | [−10.42, +7.29] | -0.761 | 0.48884 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | −3.75 | [−10.45, +2.95] | [−16.45, +8.95] | -1.554 | 0.19514 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | −2.19 | [−5.78, +1.40] | [−9.43, +5.05] | -1.692 | 0.16599 | 1.00000 | No | 0/3/2 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | −41.25 | [−63.49, −19.01] | [−94.65, +12.15] | -5.149 | 0.00675 | 0.12820 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | −1.41 | [−4.79, +1.98] | [−7.59, +4.78] | -1.152 | 0.31337 | 1.00000 | No | 0/2/3 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −39.06 | [−59.07, −19.05] | [−87.77, +9.64] | -5.420 | 0.00562 | 0.11233 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | +0.78 | [−4.12, +5.68] | [−6.21, +7.77] | +0.443 | 0.68080 | 1.00000 | No | 2/1/2 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +39.84 | [+16.01, +63.67] | [−16.54, +96.23] | +4.642 | 0.00972 | 0.17493 | No | 5/0/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | −7.81 | [−13.43, −2.20] | [−20.68, +5.06] | -3.863 | 0.01810 | 0.28953 | No | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | −1.56 | [−5.44, +2.32] | [−8.34, +5.22] | -1.118 | 0.32616 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | −8.59 | [−17.27, +0.08] | [−27.78, +10.59] | -2.750 | 0.05137 | 0.71924 | No | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | +6.25 | [−1.54, +14.04] | [−10.26, +22.76] | +2.227 | 0.08987 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | −0.78 | [−8.51, +6.95] | [−10.51, +8.95] | -0.281 | 0.79293 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | −7.03 | [−16.34, +2.27] | [−26.29, +12.23] | -2.098 | 0.10387 | 1.00000 | No | 1/3/1 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | −37.66 | [−47.72, −27.59] | [−63.09, −12.22] | -10.385 | 0.00049 | 0.01116 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | −43.44 | [−50.18, −36.70] | [−60.67, −26.21] | -17.889 | 0.00006 | 0.00138 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | −36.09 | [−53.12, −19.06] | [−78.09, +5.90] | -5.885 | 0.00417 | 0.08754 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −5.78 | [−11.90, +0.34] | [−19.04, +7.48] | -2.623 | 0.05862 | 0.76210 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | +1.56 | [−17.58, +20.71] | [−17.58, +20.71] | +0.227 | 0.83184 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | +7.34 | [−11.86, +26.54] | [−24.50, +39.18] | +1.062 | 0.34814 | 1.00000 | No | 3/2/0 |

### 5.3 `assoc_choice` (`1-hop`)
| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | −9.06 | [−14.62, −3.51] | [−22.76, +4.64] | -4.529 | 0.01059 | 0.22229 | No | 0/5/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | −8.44 | [−13.68, −3.20] | [−21.20, +4.32] | -4.469 | 0.01108 | 0.22229 | No | 0/5/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | −15.00 | [−23.19, −6.81] | [−35.44, +5.44] | -5.088 | 0.00704 | 0.15491 | No | 0/5/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | +0.62 | [−4.24, +5.49] | [−5.51, +6.76] | +0.356 | 0.73958 | 1.00000 | No | 2/1/2 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | −5.94 | [−14.33, +2.45] | [−22.85, +10.98] | -1.965 | 0.12087 | 1.00000 | No | 1/3/1 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | −6.56 | [−14.95, +1.83] | [−24.74, +11.61] | -2.172 | 0.09562 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | −0.31 | [−1.18, +0.56] | [−1.83, +1.20] | -1.000 | 0.37390 | 1.00000 | No | 0/1/4 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | −27.50 | [−61.18, +6.18] | [−103.36, +48.36] | -2.267 | 0.08599 | 1.00000 | No | 0/4/1 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −27.19 | [−60.19, +5.81] | [−102.83, +48.45] | -2.287 | 0.08409 | 1.00000 | No | 0/4/1 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | +0.31 | [−0.56, +1.18] | [−1.13, +1.75] | +1.000 | 0.37390 | 1.00000 | No | 1/0/4 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +27.50 | [−6.18, +61.18] | [−46.95, +101.95] | +2.267 | 0.08599 | 1.00000 | No | 4/0/1 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | −6.56 | [−15.06, +1.94] | [−24.58, +11.46] | -2.143 | 0.09872 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | −2.81 | [−6.54, +0.92] | [−10.54, +4.91] | -2.092 | 0.10454 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | −11.88 | [−22.73, −1.02] | [−37.56, +13.81] | -3.038 | 0.03849 | 0.69289 | No | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | +3.75 | [−6.39, +13.89] | [−14.75, +22.25] | +1.027 | 0.36242 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | −5.31 | [−15.90, +5.28] | [−26.05, +15.43] | -1.393 | 0.23613 | 1.00000 | No | 1/3/1 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | −9.06 | [−17.56, −0.56] | [−28.87, +10.75] | -2.960 | 0.04156 | 0.70657 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | −39.69 | [−50.01, −29.37] | [−65.77, −13.61] | -10.676 | 0.00044 | 0.01003 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | −45.00 | [−52.44, −37.56] | [−64.01, −25.99] | -16.797 | 0.00007 | 0.00177 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | −33.44 | [−61.71, −5.17] | [−101.31, +34.43] | -3.284 | 0.03038 | 0.57725 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −5.31 | [−20.87, +10.24] | [−29.49, +18.86] | -0.948 | 0.39676 | 1.00000 | No | 2/2/1 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | +6.25 | [−23.11, +35.61] | [−35.63, +48.13] | +0.591 | 0.58627 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | +11.56 | [−17.40, +40.52] | [−43.31, +66.44] | +1.109 | 0.32978 | 1.00000 | No | 3/2/0 |

### 5.4 `multihop_choice` (`2-hop`)
| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | −11.88 | [−23.40, −0.35] | [−38.73, +14.98] | -2.860 | 0.04592 | 0.78057 | No | 0/4/1 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | −8.12 | [−14.01, −2.24] | [−22.05, +5.80] | -3.833 | 0.01856 | 0.33413 | No | 0/5/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | −9.06 | [−19.27, +1.15] | [−32.47, +14.34] | -2.464 | 0.06938 | 1.00000 | No | 1/4/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | +3.75 | [−4.08, +11.58] | [−12.46, +19.96] | +1.329 | 0.25452 | 1.00000 | No | 4/1/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | +2.81 | [−3.38, +9.01] | [−9.32, +14.95] | +1.260 | 0.27609 | 1.00000 | No | 3/1/1 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | −0.94 | [−6.36, +4.48] | [−8.67, +6.79] | -0.480 | 0.65605 | 1.00000 | No | 1/3/1 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | −4.06 | [−10.44, +2.31] | [−17.88, +9.75] | -1.769 | 0.15160 | 1.00000 | No | 0/3/2 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | −55.00 | [−67.15, −42.85] | [−85.69, −24.31] | -12.571 | 0.00023 | 0.00530 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | −2.81 | [−9.59, +3.96] | [−15.18, +9.56] | -1.152 | 0.31337 | 1.00000 | No | 0/2/3 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −50.94 | [−60.98, −40.89] | [−76.61, −25.27] | -14.081 | 0.00015 | 0.00354 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | +1.25 | [−7.79, +10.29] | [−10.13, +12.63] | +0.384 | 0.72051 | 1.00000 | No | 2/1/2 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +52.19 | [+37.76, +66.61] | [+16.61, +87.77] | +10.043 | 0.00055 | 0.01161 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | −9.06 | [−21.05, +2.93] | [−35.57, +17.45] | -2.098 | 0.10384 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | −0.31 | [−6.81, +6.18] | [−6.81, +6.18] | -0.134 | 0.90015 | 1.00000 | No | 1/2/2 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | −5.31 | [−18.08, +7.45] | [−29.50, +18.88] | -1.155 | 0.31226 | 1.00000 | No | 2/2/1 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | +8.75 | [−1.20, +18.70] | [−13.66, +31.16] | +2.442 | 0.07108 | 1.00000 | No | 4/0/1 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | +3.75 | [−4.32, +11.82] | [−12.52, +20.02] | +1.290 | 0.26650 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | −5.00 | [−18.81, +8.81] | [−29.14, +19.14] | -1.005 | 0.37179 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | −35.62 | [−52.84, −18.41] | [−76.95, +5.70] | -5.747 | 0.00454 | 0.08634 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | −41.88 | [−51.71, −32.04] | [−66.43, −17.32] | -11.821 | 0.00029 | 0.00645 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | −38.75 | [−55.29, −22.21] | [−79.02, +1.52] | -6.504 | 0.00288 | 0.05767 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −6.25 | [−17.97, +5.47] | [−31.10, +18.60] | -1.480 | 0.21286 | 1.00000 | No | 1/3/1 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | −3.12 | [−15.92, +9.67] | [−24.34, +18.09] | -0.678 | 0.53493 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | +3.12 | [−14.60, +20.85] | [−24.43, +30.68] | +0.489 | 0.65018 | 1.00000 | No | 2/3/0 |

### 5.5 `tput_b8_tok_s`
| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | +1379.2 | [+101.8, +2656.7] | [−1730.3, +4488.7] | +2.998 | 0.04003 | 0.80067 | No | 4/1/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | +1327.8 | [+695.1, +1960.6] | [−289.3, +2944.9] | +5.826 | 0.00432 | 0.10374 | No | 5/0/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | +1550.4 | [+417.1, +2683.8] | [−1279.6, +4380.4] | +3.798 | 0.01913 | 0.42092 | No | 5/0/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | −51.4 | [−922.2, +819.4] | [−1147.7, +1044.9] | -0.164 | 0.87774 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | +171.2 | [−1150.5, +1492.9] | [−1882.7, +2225.1] | +0.360 | 0.73729 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | +222.6 | [−863.2, +1308.4] | [−1759.2, +2204.4] | +0.569 | 0.59964 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | +135.7 | [−333.3, +604.8] | [−809.9, +1081.4] | +0.803 | 0.46677 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | −266.9 | [−1675.7, +1141.8] | [−2728.4, +2194.5] | -0.526 | 0.62665 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | +54.3 | [−965.7, +1074.4] | [−965.7, +1074.4] | +0.148 | 0.88960 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −402.7 | [−1736.6, +931.3] | [−3163.6, +2358.3] | -0.838 | 0.44914 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | −81.4 | [−1042.1, +879.3] | [−1451.9, +1289.1] | -0.235 | 0.82556 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +321.3 | [−1793.5, +2436.0] | [−3185.6, +3828.1] | +0.422 | 0.69487 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | +1256.5 | [+297.6, +2215.3] | [−1108.2, +3621.1] | +3.638 | 0.02200 | 0.46199 | No | 5/0/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | +978.4 | [−410.6, +2367.5] | [−2308.4, +4265.3] | +1.956 | 0.12216 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | +1672.2 | [+824.8, +2519.6] | [−468.9, +3813.4] | +5.479 | 0.00540 | 0.12424 | No | 5/0/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | −278.0 | [−1468.0, +911.9] | [−2532.9, +1976.8] | -0.649 | 0.55190 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | +415.7 | [−453.1, +1284.6] | [−1466.6, +2298.1] | +1.329 | 0.25470 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | +693.8 | [−625.3, +2012.9] | [−2277.6, +3665.1] | +1.460 | 0.21800 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | +495.1 | [−64.8, +1055.1] | [−849.3, +1839.5] | +2.455 | 0.07007 | 1.00000 | No | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | +189.5 | [−200.1, +579.2] | [−671.9, +1050.9] | +1.350 | 0.24826 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | +255.0 | [−217.3, +727.3] | [−845.5, +1355.4] | +1.499 | 0.20831 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −305.6 | [−880.7, +269.5] | [−1623.9, +1012.6] | -1.475 | 0.21412 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | −240.2 | [−924.7, +444.3] | [−1691.1, +1210.7] | -0.974 | 0.38510 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | +65.4 | [−168.7, +299.6] | [−393.1, +524.0] | +0.776 | 0.48111 | 1.00000 | No | 4/1/0 |

### 5.6 `tput_b32_tok_s`
| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | +142.3 | [−1212.6, +1497.3] | [−1963.3, +2248.0] | +0.292 | 0.78504 | 1.00000 | No | 4/1/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | +249.0 | [−258.4, +756.4] | [−933.3, +1431.2] | +1.362 | 0.24477 | 1.00000 | No | 4/1/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | +110.0 | [−462.0, +681.9] | [−889.4, +1109.3] | +0.534 | 0.62179 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | +106.6 | [−1151.7, +1364.9] | [−1688.4, +1901.7] | +0.235 | 0.82557 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | −32.4 | [−1294.1, +1229.4] | [−1620.9, +1556.1] | -0.071 | 0.94661 | 1.00000 | No | 1/4/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | −139.0 | [−677.7, +399.7] | [−1193.9, +915.9] | -0.716 | 0.51338 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | +252.8 | [−752.4, +1257.9] | [−1651.8, +2157.4] | +0.698 | 0.52351 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | +365.9 | [−1239.8, +1971.6] | [−2564.8, +3296.6] | +0.633 | 0.56133 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | −374.6 | [−1489.9, +740.7] | [−2683.0, +1933.8] | -0.932 | 0.40387 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | +113.1 | [−821.7, +1047.9] | [−1437.0, +1663.2] | +0.336 | 0.75379 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | −627.4 | [−1659.8, +405.1] | [−3106.2, +1851.5] | -1.687 | 0.16687 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | −740.5 | [−2429.7, +948.7] | [−4545.5, +3064.6] | -1.217 | 0.29047 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | +1811.9 | [+990.6, +2633.1] | [−287.0, +3910.8] | +6.125 | 0.00360 | 0.08637 | No | 5/0/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | +1517.8 | [+501.8, +2533.8] | [−1019.2, +4054.8] | +4.148 | 0.01429 | 0.31431 | No | 5/0/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | +1799.1 | [+664.6, +2933.6] | [−1067.6, +4665.8] | +4.403 | 0.01167 | 0.26831 | No | 5/0/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | −294.1 | [−955.3, +367.2] | [−1809.8, +1221.7] | -1.235 | 0.28451 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | −12.8 | [−662.9, +637.3] | [−662.9, +637.3] | -0.055 | 0.95902 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | +281.3 | [−497.9, +1060.4] | [−1406.8, +1969.4] | +1.002 | 0.37292 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | +416.3 | [−256.5, +1089.1] | [−1221.4, +2053.9] | +1.718 | 0.16095 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | +333.6 | [−285.0, +952.1] | [−1130.0, +1797.1] | +1.497 | 0.20866 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | +222.9 | [−289.9, +735.7] | [−910.7, +1356.5] | +1.207 | 0.29397 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −82.7 | [−328.8, +163.4] | [−604.4, +438.9] | -0.933 | 0.40349 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | −193.4 | [−437.9, +51.1] | [−796.3, +409.6] | -2.196 | 0.09306 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | −110.7 | [−478.8, +257.5] | [−852.9, +631.6] | -0.835 | 0.45094 | 1.00000 | No | 1/4/0 |

### 5.7 `train_tokens_per_sec`
| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | −232.9 | [−692.2, +226.4] | [−1319.8, +853.9] | -1.408 | 0.23186 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | −782.0 | [−2870.8, +1306.7] | [−5209.6, +3645.6] | -1.040 | 0.35728 | 1.00000 | No | 1/4/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | −328.2 | [−1147.2, +490.7] | [−2172.9, +1516.5] | -1.113 | 0.32820 | 1.00000 | No | 1/4/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | −549.1 | [−2920.8, +1822.6] | [−5043.1, +3945.0] | -0.643 | 0.55535 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | −95.3 | [−1080.4, +889.8] | [−1626.1, +1435.6] | -0.268 | 0.80160 | 1.00000 | No | 1/4/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | +453.8 | [−1557.0, +2464.6] | [−3216.3, +4123.9] | +0.627 | 0.56490 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | +440.7 | [−213.6, +1095.0] | [−1130.1, +2011.5] | +1.870 | 0.13480 | 1.00000 | No | 5/0/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | +113.8 | [−757.3, +984.9] | [−1330.8, +1558.3] | +0.363 | 0.73519 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | +330.9 | [−532.9, +1194.7] | [−1540.6, +2202.3] | +1.064 | 0.34748 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −326.9 | [−1017.8, +364.0] | [−1936.8, +1283.0] | -1.314 | 0.25922 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | −109.8 | [−457.0, +237.3] | [−828.3, +608.6] | -0.878 | 0.42928 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +217.1 | [−797.2, +1231.4] | [−1555.0, +1989.2] | +0.594 | 0.58433 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | +213.2 | [−30.9, +457.2] | [−403.5, +829.8] | +2.425 | 0.07236 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | −13.6 | [−426.3, +399.1] | [−426.3, +399.1] | -0.091 | 0.93160 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | −37.7 | [−512.2, +436.9] | [−714.6, +639.3] | -0.220 | 0.83640 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | −226.7 | [−513.4, +59.9] | [−942.5, +489.0] | -2.196 | 0.09304 | 1.00000 | No | 0/5/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | −250.8 | [−568.5, +66.9] | [−1034.3, +532.6] | -2.192 | 0.09347 | 1.00000 | No | 0/5/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | −24.1 | [−125.1, +77.0] | [−221.9, +173.8] | -0.662 | 0.54436 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | +64.0 | [−4.6, +132.5] | [−111.2, +239.1] | +2.592 | 0.06056 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | −23.0 | [−353.6, +307.6] | [−439.2, +393.2] | -0.193 | 0.85604 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | +103.3 | [−44.8, +251.5] | [−257.4, +464.0] | +1.936 | 0.12493 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −87.0 | [−432.8, +258.8] | [−784.2, +610.2] | -0.699 | 0.52327 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | +39.4 | [−59.7, +138.4] | [−179.6, +258.3] | +1.103 | 0.33192 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | +126.4 | [−181.6, +434.4] | [−579.7, +832.4] | +1.139 | 0.31825 | 1.00000 | No | 4/1/0 |

### 5.8 `train_peak_mlx_mb`
| Comparison | Mean Diff (MB) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | +0.10 | [−0.06, +0.26] | [−0.17, +0.37] | +1.699 | 0.16449 | 0.82246 | No | 3/2/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | −0.05 | [−0.23, +0.14] | [−0.28, +0.19] | -0.704 | 0.52047 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | +0.04 | [−0.11, +0.19] | [−0.17, +0.25] | +0.749 | 0.49551 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | −0.15 | [−0.25, −0.05] | [−0.36, +0.07] | -4.051 | 0.01546 | 0.18555 | No | 0/5/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | −0.06 | [−0.10, −0.02] | [−0.15, +0.03] | -4.021 | 0.01585 | 0.18555 | No | 0/5/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | +0.09 | [−0.01, +0.18] | [−0.09, +0.26] | +2.578 | 0.06148 | 0.49188 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | −0.14 | [−0.25, −0.02] | [−0.36, +0.09] | -3.299 | 0.02995 | 0.26958 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | −0.20 | [−0.35, −0.05] | [−0.50, +0.11] | -3.636 | 0.02204 | 0.22040 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | −0.22 | [−0.33, −0.11] | [−0.45, +0.02] | -5.535 | 0.00521 | 0.06770 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −0.06 | [−0.16, +0.03] | [−0.22, +0.10] | -1.874 | 0.13428 | 0.80566 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | −0.08 | [−0.12, −0.04] | [−0.17, +0.01] | -5.662 | 0.00480 | 0.06717 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | −0.02 | [−0.08, +0.04] | [−0.12, +0.08] | -0.813 | 0.46181 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | −0.57 | [−0.63, −0.51] | [−0.72, −0.43] | -26.919 | 0.00001 | 0.00023 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | −0.52 | [−0.56, −0.47] | [−0.64, −0.40] | -29.833 | <0.00001 | 0.00017 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | −0.53 | [−0.58, −0.48] | [−0.66, −0.40] | -27.547 | 0.00001 | 0.00022 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | +0.06 | [−0.01, +0.12] | [−0.06, +0.17] | +2.353 | 0.07822 | 0.54752 | No | 4/1/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | +0.04 | [+0.03, +0.06] | [+0.01, +0.07] | +9.672 | 0.00064 | 0.01087 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | −0.01 | [−0.07, +0.05] | [−0.07, +0.05] | -0.578 | 0.59427 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | −0.38 | [−0.55, −0.20] | [−0.77, +0.02] | -5.961 | 0.00398 | 0.05963 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | −0.71 | [−0.88, −0.53] | [−1.13, −0.28] | -10.948 | 0.00040 | 0.00712 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | −0.73 | [−0.90, −0.55] | [−1.15, −0.30] | -11.404 | 0.00034 | 0.00641 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −0.33 | [−0.33, −0.32] | [−0.34, −0.31] | -135.164 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | −0.35 | [−0.35, −0.34] | [−0.36, −0.34] | -230.962 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | −0.02 | [−0.03, −0.01] | [−0.04, −0.01] | -9.319 | 0.00074 | 0.01181 | Yes | 0/5/0 |

### 5.9 `peak_mlx_mb_b32`
| Comparison | Mean Diff (MB) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | −0.30 | [−0.65, +0.05] | [−1.00, +0.41] | -2.342 | 0.07922 | 0.79220 | No | 1/4/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | +0.05 | [−0.26, +0.36] | [−0.43, +0.53] | +0.478 | 0.65756 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | −0.02 | [−0.29, +0.25] | [−0.29, +0.25] | -0.218 | 0.83825 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | +0.35 | [+0.08, +0.62] | [−0.22, +0.92] | +3.589 | 0.02297 | 0.27569 | No | 5/0/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | +0.27 | [+0.08, +0.47] | [−0.14, +0.69] | +3.952 | 0.01680 | 0.21834 | No | 5/0/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | −0.07 | [−0.21, +0.06] | [−0.33, +0.18] | -1.554 | 0.19517 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | +0.03 | [−0.22, +0.27] | [−0.32, +0.37] | +0.291 | 0.78571 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | −0.02 | [−0.26, +0.22] | [−0.33, +0.29] | -0.241 | 0.82123 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | +0.08 | [−0.20, +0.36] | [−0.39, +0.55] | +0.804 | 0.46631 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −0.05 | [−0.05, −0.04] | [−0.06, −0.04] | -27.780 | <0.00001 | 0.00018 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | +0.06 | [−0.05, +0.16] | [−0.14, +0.25] | +1.482 | 0.21243 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +0.10 | [−0.01, +0.21] | [−0.12, +0.33] | +2.602 | 0.05993 | 0.65921 | No | 5/0/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | −0.58 | [−0.58, −0.58] | [−0.58, −0.58] | -inf | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | −1.13 | [−1.13, −1.13] | [−1.13, −1.13] | -92803.062 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | −0.68 | [−0.88, −0.48] | [−1.15, −0.22] | -9.513 | 0.00068 | 0.01159 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | −0.55 | [−0.55, −0.55] | [−0.55, −0.55] | -45397.438 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | −0.10 | [−0.30, +0.09] | [−0.45, +0.24] | -1.456 | 0.21910 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | +0.45 | [+0.25, +0.65] | [+0.00, +0.90] | +6.259 | 0.00332 | 0.04985 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | −0.25 | [−0.58, +0.09] | [−0.90, +0.41] | -2.061 | 0.10830 | 0.97472 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | −0.70 | [−1.04, −0.36] | [−1.45, +0.05] | -5.725 | 0.00461 | 0.06450 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | −0.85 | [−1.19, −0.51] | [−1.63, −0.07] | -6.942 | 0.00226 | 0.03618 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −0.45 | [−0.46, −0.44] | [−0.47, −0.43] | -151.734 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | −0.60 | [−0.61, −0.59] | [−0.62, −0.58] | -238.915 | <0.00001 | <0.00001 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | −0.15 | [−0.15, −0.15] | [−0.16, −0.14] | -159.874 | <0.00001 | <0.00001 | Yes | 0/5/0 |

### 5.10 `tput_b1_tok_s`
| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_plain - byte:tmt0:untied` | −66.3 | [−497.9, +365.3] | [−884.1, +751.6] | -0.426 | 0.69184 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:untied` | −11.4 | [−731.7, +709.0] | [−731.7, +709.0] | -0.044 | 0.96710 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:untied` | +42.0 | [−553.8, +637.7] | [−807.9, +891.8] | +0.196 | 0.85452 | 1.00000 | No | 1/4/0 |
| `byte:tmt0:tied_rmsnorm_scale - byte:tmt0:tied_plain` | +54.9 | [−555.5, +665.2] | [−957.2, +1067.0] | +0.250 | 0.81516 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_plain` | +108.2 | [−468.2, +684.6] | [−1113.5, +1330.0] | +0.521 | 0.62970 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_lowrank_proj - byte:tmt0:tied_rmsnorm_scale` | +53.3 | [−328.2, +434.8] | [−643.0, +749.6] | +0.388 | 0.71765 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_plain - byte:tmt0x3+swa:untied` | +262.9 | [−89.2, +615.0] | [−626.8, +1152.6] | +2.073 | 0.10687 | 1.00000 | No | 5/0/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:untied` | +97.7 | [−214.1, +409.5] | [−591.5, +786.9] | +0.870 | 0.43340 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:untied` | +108.7 | [−112.4, +329.9] | [−422.3, +639.7] | +1.365 | 0.24402 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_rmsnorm_scale - byte:tmt0x3+swa:tied_plain` | −165.2 | [−319.2, −11.2] | [−558.8, +228.4] | -2.978 | 0.04082 | 0.97963 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_plain` | −154.2 | [−400.5, +92.2] | [−769.3, +461.0] | -1.737 | 0.15732 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_lowrank_proj - byte:tmt0x3+swa:tied_rmsnorm_scale` | +11.0 | [−117.8, +139.9] | [−189.2, +211.3] | +0.238 | 0.82384 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_plain - bpe1025:tmt0:untied` | +78.3 | [−349.6, +506.3] | [−807.4, +964.1] | +0.508 | 0.63799 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:untied` | −202.1 | [−616.4, +212.2] | [−1182.5, +778.2] | -1.355 | 0.24702 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:untied` | +33.4 | [−569.0, +635.8] | [−725.0, +791.8] | +0.154 | 0.88519 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_rmsnorm_scale - bpe1025:tmt0:tied_plain` | −280.5 | [−773.4, +212.4] | [−1496.1, +935.2] | -1.580 | 0.18930 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_plain` | −45.0 | [−512.9, +423.0] | [−862.6, +772.6] | -0.267 | 0.80279 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0:tied_lowrank_proj - bpe1025:tmt0:tied_rmsnorm_scale` | +235.5 | [−318.0, +789.0] | [−1054.3, +1525.3] | +1.181 | 0.30293 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_plain - bpe1025:tmt0x3+swa:untied` | +109.5 | [−164.6, +383.7] | [−518.9, +738.0] | +1.109 | 0.32949 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:untied` | −65.5 | [−371.2, +240.3] | [−727.9, +596.9] | -0.595 | 0.58414 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:untied` | −24.6 | [−183.0, +133.9] | [−334.8, +285.7] | -0.430 | 0.68916 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale - bpe1025:tmt0x3+swa:tied_plain` | −175.0 | [−676.0, +326.0] | [−1303.5, +953.4] | -0.970 | 0.38699 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_plain` | −134.1 | [−401.9, +133.7] | [−786.0, +517.8] | -1.390 | 0.23684 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj - bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | +40.9 | [−207.3, +289.1] | [−459.4, +541.3] | +0.458 | 0.67086 | 1.00000 | No | 3/2/0 |

---

## 6. Per-Seed Held-Out Records (`80` runs)

| Seed | Arm | Prose BPB | Live (1h / 2h, Hop-1) | B8 / B32 tok/s | Train Peak / B32 Peak MB |
| ---: | --- | ---: | --- | --- | --- |
| 27101 | `byte:tmt0:untied` | 2.314 | 51.6% (53.1% / 50.0%, 14.1%) | 4,721 / 8,938 | 12.70 / 15.03 |
| 27101 | `byte:tmt0:tied_plain` | 3.496 | 39.8% (40.6% / 39.1%, 9.4%) | 7,031 / 9,422 | 12.65 / 14.70 |
| 27101 | `byte:tmt0:tied_rmsnorm_scale` | 3.416 | 43.8% (42.2% / 45.3%, 15.6%) | 6,150 / 9,038 | 12.55 / 15.12 |
| 27101 | `byte:tmt0:tied_lowrank_proj` | 3.193 | 43.0% (40.6% / 45.3%, 7.8%) | 6,006 / 8,357 | 12.65 / 14.93 |
| 27101 | `byte:tmt0x3+swa:untied` | 2.543 | 100.0% (100.0% / 100.0%, 100.0%) | 6,728 / 8,643 | 10.98 / 14.69 |
| 27101 | `byte:tmt0x3+swa:tied_plain` | 2.711 | 98.4% (100.0% / 96.9%, 98.4%) | 6,645 / 8,047 | 10.75 / 14.58 |
| 27101 | `byte:tmt0x3+swa:tied_rmsnorm_scale` | 2.525 | 56.2% (70.3% / 42.2%, 14.1%) | 4,492 / 7,357 | 10.78 / 14.53 |
| 27101 | `byte:tmt0x3+swa:tied_lowrank_proj` | 3.218 | 99.2% (100.0% / 98.4%, 100.0%) | 7,322 / 8,337 | 10.71 / 14.57 |
| 27101 | `bpe1025:tmt0:untied` | 1.104 | 52.3% (53.1% / 51.6%, 23.4%) | 2,411 / 2,642 | 13.35 / 23.65 |
| 27101 | `bpe1025:tmt0:tied_plain` | 0.986 | 43.0% (46.9% / 39.1%, 15.6%) | 3,027 / 4,173 | 12.70 / 23.07 |
| 27101 | `bpe1025:tmt0:tied_rmsnorm_scale` | 1.213 | 51.6% (54.7% / 48.4%, 20.3%) | 4,126 / 3,643 | 12.81 / 22.52 |
| 27101 | `bpe1025:tmt0:tied_lowrank_proj` | 0.970 | 51.6% (51.6% / 51.6%, 12.5%) | 4,357 / 4,697 | 12.74 / 23.11 |
| 27101 | `bpe1025:tmt0x3+swa:untied` | 1.018 | 100.0% (100.0% / 100.0%, 100.0%) | 4,379 / 4,039 | 13.36 / 25.40 |
| 27101 | `bpe1025:tmt0x3+swa:tied_plain` | 1.104 | 52.3% (54.7% / 50.0%, 18.8%) | 4,985 / 5,105 | 12.84 / 24.85 |
| 27101 | `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 1.075 | 50.8% (54.7% / 46.9%, 12.5%) | 4,259 / 4,816 | 12.50 / 24.41 |
| 27101 | `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 1.050 | 75.8% (98.4% / 53.1%, 51.6%) | 4,051 / 4,768 | 12.49 / 24.25 |
| 27112 | `byte:tmt0:untied` | 2.454 | 52.3% (59.4% / 45.3%, 9.4%) | 7,244 / 11,493 | 12.44 / 15.03 |
| 27112 | `byte:tmt0:tied_plain` | 2.771 | 49.2% (53.1% / 45.3%, 14.1%) | 8,476 / 12,305 | 12.65 / 14.88 |
| 27112 | `byte:tmt0:tied_rmsnorm_scale` | 2.425 | 46.9% (53.1% / 40.6%, 21.9%) | 8,596 / 12,315 | 12.45 / 14.93 |
| 27112 | `byte:tmt0:tied_lowrank_proj` | 3.391 | 50.8% (54.7% / 46.9%, 18.8%) | 10,141 / 12,049 | 12.58 / 14.94 |
| 27112 | `byte:tmt0x3+swa:untied` | 2.566 | 100.0% (100.0% / 100.0%, 100.0%) | 9,422 / 11,014 | 10.83 / 14.69 |
| 27112 | `byte:tmt0x3+swa:tied_plain` | 2.448 | 100.0% (100.0% / 100.0%, 100.0%) | 9,820 / 12,313 | 10.68 / 14.57 |
| 27112 | `byte:tmt0x3+swa:tied_rmsnorm_scale` | 2.577 | 80.5% (100.0% / 60.9%, 62.5%) | 9,774 / 13,126 | 10.55 / 14.52 |
| 27112 | `byte:tmt0x3+swa:tied_lowrank_proj` | 2.762 | 100.0% (100.0% / 100.0%, 100.0%) | 9,972 / 11,883 | 10.55 / 14.73 |
| 27112 | `bpe1025:tmt0:untied` | 1.015 | 51.6% (59.4% / 43.8%, 17.2%) | 3,543 / 3,640 | 13.26 / 23.65 |
| 27112 | `bpe1025:tmt0:tied_plain` | 0.983 | 46.9% (43.8% / 50.0%, 14.1%) | 4,880 / 5,966 | 12.70 / 23.07 |
| 27112 | `bpe1025:tmt0:tied_rmsnorm_scale` | 1.013 | 53.9% (56.2% / 51.6%, 21.9%) | 3,361 / 5,784 | 12.69 / 22.52 |
| 27112 | `bpe1025:tmt0:tied_lowrank_proj` | 0.911 | 44.5% (40.6% / 48.4%, 15.6%) | 5,847 / 6,453 | 12.74 / 22.92 |
| 27112 | `bpe1025:tmt0x3+swa:untied` | 1.066 | 89.1% (96.9% / 81.2%, 81.2%) | 5,285 / 5,976 | 13.11 / 24.90 |
| 27112 | `bpe1025:tmt0x3+swa:tied_plain` | 0.979 | 57.8% (54.7% / 60.9%, 18.8%) | 5,497 / 5,996 | 12.83 / 24.85 |
| 27112 | `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 1.125 | 53.1% (56.2% / 50.0%, 20.3%) | 5,246 / 6,028 | 12.51 / 24.41 |
| 27112 | `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 1.003 | 42.2% (43.8% / 40.6%, 26.6%) | 5,569 / 6,018 | 12.48 / 24.26 |
| 27123 | `byte:tmt0:untied` | 3.105 | 53.1% (51.6% / 54.7%, 23.4%) | 9,652 / 14,828 | 12.44 / 14.64 |
| 27123 | `byte:tmt0:tied_plain` | 2.668 | 42.2% (37.5% / 46.9%, 21.9%) | 11,480 / 13,038 | 12.65 / 14.69 |
| 27123 | `byte:tmt0:tied_rmsnorm_scale` | 2.449 | 46.9% (43.8% / 50.0%, 17.2%) | 10,909 / 14,899 | 12.45 / 14.93 |
| 27123 | `byte:tmt0:tied_lowrank_proj` | 3.222 | 39.1% (31.2% / 46.9%, 18.8%) | 11,508 / 14,708 | 12.58 / 14.93 |
| 27123 | `byte:tmt0x3+swa:untied` | 2.755 | 100.0% (100.0% / 100.0%, 100.0%) | 10,798 / 12,899 | 10.84 / 14.69 |
| 27123 | `byte:tmt0x3+swa:tied_plain` | 2.967 | 93.0% (98.4% / 87.5%, 93.8%) | 11,467 / 12,809 | 10.70 / 14.57 |
| 27123 | `byte:tmt0x3+swa:tied_rmsnorm_scale` | 3.035 | 35.2% (34.4% / 35.9%, 20.3%) | 10,919 / 12,455 | 10.61 / 14.53 |
| 27123 | `byte:tmt0x3+swa:tied_lowrank_proj` | 3.091 | 100.0% (100.0% / 100.0%, 100.0%) | 11,082 / 12,785 | 10.62 / 14.57 |
| 27123 | `bpe1025:tmt0:untied` | 1.103 | 50.0% (51.6% / 48.4%, 25.0%) | 3,365 / 4,045 | 13.20 / 23.65 |
| 27123 | `bpe1025:tmt0:tied_plain` | 1.049 | 48.4% (54.7% / 42.2%, 14.1%) | 5,909 / 6,546 | 12.69 / 23.07 |
| 27123 | `bpe1025:tmt0:tied_rmsnorm_scale` | 1.254 | 43.8% (45.3% / 42.2%, 14.1%) | 5,827 / 6,673 | 12.69 / 22.52 |
| 27123 | `bpe1025:tmt0:tied_lowrank_proj` | 1.076 | 44.5% (39.1% / 50.0%, 12.5%) | 5,576 / 6,440 | 12.71 / 22.74 |
| 27123 | `bpe1025:tmt0x3+swa:untied` | 1.079 | 77.3% (82.8% / 71.9%, 56.2%) | 5,564 / 6,254 | 13.10 / 24.91 |
| 27123 | `bpe1025:tmt0x3+swa:tied_plain` | 1.149 | 45.3% (40.6% / 50.0%, 23.4%) | 5,727 / 6,100 | 12.83 / 24.86 |
| 27123 | `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 1.353 | 37.5% (45.3% / 29.7%, 4.7%) | 5,627 / 6,190 | 12.50 / 24.41 |
| 27123 | `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 1.075 | 55.5% (54.7% / 56.2%, 15.6%) | 5,708 / 5,901 | 12.48 / 24.26 |
| 27134 | `byte:tmt0:untied` | 2.077 | 61.7% (62.5% / 60.9%, 15.6%) | 10,533 / 13,933 | 13.11 / 14.84 |
| 27134 | `byte:tmt0:tied_plain` | 3.092 | 44.5% (53.1% / 35.9%, 12.5%) | 10,204 / 14,398 | 13.07 / 14.50 |
| 27134 | `byte:tmt0:tied_rmsnorm_scale` | 2.979 | 48.4% (48.4% / 48.4%, 18.8%) | 11,120 / 13,702 | 12.86 / 15.12 |
| 27134 | `byte:tmt0:tied_lowrank_proj` | 3.001 | 43.8% (42.2% / 45.3%, 12.5%) | 10,946 / 14,224 | 12.98 / 14.93 |
| 27134 | `byte:tmt0x3+swa:untied` | 2.606 | 100.0% (100.0% / 100.0%, 100.0%) | 9,904 / 12,252 | 11.20 / 14.34 |
| 27134 | `byte:tmt0x3+swa:tied_plain` | 3.081 | 97.7% (100.0% / 95.3%, 100.0%) | 9,712 / 11,995 | 11.04 / 14.57 |
| 27134 | `byte:tmt0x3+swa:tied_rmsnorm_scale` | 2.890 | 71.9% (96.9% / 46.9%, 45.3%) | 9,745 / 13,007 | 10.92 / 14.53 |
| 27134 | `byte:tmt0x3+swa:tied_lowrank_proj` | 2.969 | 93.8% (100.0% / 87.5%, 100.0%) | 10,134 / 10,660 | 10.95 / 14.57 |
| 27134 | `bpe1025:tmt0:untied` | 1.057 | 53.9% (56.2% / 51.6%, 17.2%) | 3,658 / 3,656 | 13.25 / 23.65 |
| 27134 | `bpe1025:tmt0:tied_plain` | 0.944 | 42.2% (46.9% / 37.5%, 20.3%) | 4,399 / 4,503 | 12.69 / 23.07 |
| 27134 | `bpe1025:tmt0:tied_rmsnorm_scale` | 1.250 | 51.6% (51.6% / 51.6%, 20.3%) | 3,685 / 4,709 | 12.78 / 22.52 |
| 27134 | `bpe1025:tmt0:tied_lowrank_proj` | 0.982 | 34.4% (34.4% / 34.4%, 15.6%) | 4,436 / 4,247 | 12.74 / 23.13 |
| 27134 | `bpe1025:tmt0x3+swa:untied` | 1.030 | 99.2% (100.0% / 98.4%, 100.0%) | 3,924 / 4,410 | 13.37 / 25.41 |
| 27134 | `bpe1025:tmt0x3+swa:tied_plain` | 0.994 | 53.9% (56.2% / 51.6%, 26.6%) | 4,179 / 4,654 | 12.83 / 24.87 |
| 27134 | `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 1.265 | 52.3% (50.0% / 54.7%, 17.2%) | 4,512 / 4,346 | 12.50 / 24.40 |
| 27134 | `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 1.082 | 46.1% (42.2% / 50.0%, 17.2%) | 4,555 / 4,634 | 12.48 / 24.26 |
| 27145 | `byte:tmt0:untied` | 2.955 | 59.4% (51.6% / 67.2%, 20.3%) | 8,050 / 10,492 | 12.49 / 15.22 |
| 27145 | `byte:tmt0:tied_plain` | 2.875 | 50.0% (48.4% / 51.6%, 18.8%) | 9,905 / 11,232 | 12.65 / 14.50 |
| 27145 | `byte:tmt0:tied_rmsnorm_scale` | 2.725 | 50.8% (48.4% / 53.1%, 18.8%) | 10,066 / 10,974 | 12.62 / 14.93 |
| 27145 | `byte:tmt0:tied_lowrank_proj` | 3.437 | 41.4% (34.4% / 48.4%, 10.9%) | 9,352 / 10,896 | 12.58 / 14.93 |
| 27145 | `byte:tmt0x3+swa:untied` | 2.661 | 100.0% (100.0% / 100.0%, 100.0%) | 8,222 / 10,135 | 10.69 / 14.34 |
| 27145 | `byte:tmt0x3+swa:tied_plain` | 3.068 | 100.0% (100.0% / 100.0%, 100.0%) | 8,107 / 11,042 | 10.70 / 14.58 |
| 27145 | `byte:tmt0x3+swa:tied_rmsnorm_scale` | 3.127 | 50.0% (60.9% / 39.1%, 15.6%) | 8,807 / 10,827 | 10.70 / 14.53 |
| 27145 | `byte:tmt0x3+swa:tied_lowrank_proj` | 3.488 | 100.0% (100.0% / 100.0%, 100.0%) | 6,834 / 9,405 | 10.62 / 14.73 |
| 27145 | `bpe1025:tmt0:untied` | 0.979 | 59.4% (54.7% / 64.1%, 20.3%) | 2,510 / 3,060 | 13.26 / 23.65 |
| 27145 | `bpe1025:tmt0:tied_plain` | 0.902 | 47.7% (50.0% / 45.3%, 10.9%) | 3,555 / 4,915 | 12.70 / 23.07 |
| 27145 | `bpe1025:tmt0:tied_rmsnorm_scale` | 1.177 | 58.6% (53.1% / 64.1%, 20.3%) | 3,379 / 3,823 | 12.78 / 22.52 |
| 27145 | `bpe1025:tmt0:tied_lowrank_proj` | 0.948 | 49.2% (50.0% / 48.4%, 10.9%) | 3,633 / 4,202 | 12.75 / 22.92 |
| 27145 | `bpe1025:tmt0x3+swa:untied` | 1.035 | 97.7% (100.0% / 95.3%, 98.4%) | 3,011 / 3,687 | 13.11 / 24.91 |
| 27145 | `bpe1025:tmt0x3+swa:tied_plain` | 0.896 | 65.6% (75.0% / 56.2%, 18.8%) | 4,250 / 4,592 | 12.83 / 24.85 |
| 27145 | `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 1.033 | 52.3% (48.4% / 56.2%, 15.6%) | 3,466 / 4,654 | 12.51 / 24.41 |
| 27145 | `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 1.010 | 63.3% (73.4% / 53.1%, 17.2%) | 3,554 / 4,159 | 12.49 / 24.25 |
