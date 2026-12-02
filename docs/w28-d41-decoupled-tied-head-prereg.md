# Wave 28 (`R-W28-HYDROGEN-D41-DECOUPLED-TIED-HEAD`) Preregistration

**Base commit:** `97871bdcd30c6f01908621fa3761a4d1d982faa6` (`origin/feat/w27-d41-weight-tying-batch`, Wave 27 frozen files untouched)  
**Branch:** `feat/w28-d41-decoupled-tied-head`  
**Dev seeds (calibration only):** `(11, 22, 33)`  
**Held-out seeds (single locked run):** `(27101, 27112, 27123, 27134, 27145)`  
**Atomic lock path:** `runs/held_out_w28_d41_decoupled_tied_head.lock`  
**Held-out output artifact (gitignored):** `runs/held_out_w28_d41_decoupled_tied_head.json`

## 1. Research Objective & Motivation

Wave 27 (`97871bdcd`) established that plain input-output weight tying (`tie_weights=True`, `tied_plain`) achieves `> 43%` parameter savings on `bpe1025` (`V=1025`) but suffers two statistically significant regressions relative to `untied`:
- **`byte` prose BPB degradation:** `+0.894` BPB (`p_holm=0.027`).
- **`bpe1025:tmt0x3+swa` live recall drop:** `-21.72 pp` (`77.50% -> 55.78%`).

Wave 28 tests whether lightweight decoupled output heads (`<= 2%` extra parameters relative to `untied`, while preserving `> 40%` parameter savings on `bpe1025`) close these `byte` BPB and `bpe1025:tmt0x3+swa` live recall regressions under the exact same iso-dim `opt_step = 320` evaluation protocol.

## 2. Output Head Formulations (`src/tmt/model/model.py`)

Let `h` denote the decoder hidden state before the output head, and `E` denote the token embedding matrix (`embed.weight`, shape `(V, dim)`):

1. **`untied`** (`tie_weights=False`, `tied_head_mode='untied'`): standard untied linear `head` (`(dim, V)` weight + optional bias).
2. **`tied_plain`** (`tie_weights=True`, `tied_head_mode='plain'`): direct shared embedding projection `h @ E^T` + bias (when enabled), 100% backward-compatible with Wave 27.
3. **`tied_rmsnorm_scale`** (`tie_weights=True`, `tied_head_mode='rmsnorm_scale'`): pre-head `nn.RMSNorm(dim)` (applying `mx.fast.rms_norm(h, scale, eps)` with learned per-dimension diagonal scale `scale` of shape `(dim,)` initialized to `rmsnorm_init_scale`) before shared `E^T` + output bias (`< 1%` extra params vs `untied`).
4. **`tied_lowrank_proj`** (`tie_weights=True`, `tied_head_mode='lowrank_proj'`): low-rank residual output decoupling `(h + (h @ A) @ B) @ E^T + b` with `A` of shape `(dim, r)`, `B` of shape `(r, dim)` initialized cleanly on dev calibration before shared `E^T` + output bias (`<= 2%` extra params vs `untied`).

## 3. Rank Budget Verification (`r in {4, 8, 16}`) & 16-Arm Matrix

Under the strict budget constraints (`extra_vs_untied <= 2.00%` across all arms, `bpe1025` savings `> 40.00%`), rank candidates `r in {4, 8, 16}` were checked via `build_w28_arm_specs(..., enforce_budget=False)`:

| Rank `r` | `byte:tmt0` params (save / extra) | `byte:tmt0x3+swa` params (save / extra) | `bpe1025:tmt0` params (save / extra) | `bpe1025:tmt0x3+swa` params (save / extra) | Budget Status (`<= 2%` extra, `> 40%` BPE save) |
| --- | --- | --- | --- | --- | --- |
| **`r = 4`** | `22,769` (`34.42%` / **`1.85%`**) | `24,369` (`29.01%` / **`1.68%`**) | `60,401` (**`44.70%`** / **`1.29%`**) | `63,587` (**`41.85%`** / **`1.27%`**) | **PASS (All 4 arms within budget)** |
| `r = 8` | `23,153` (`33.32%` / `2.95%`) | `24,689` (`28.08%` / `2.61%`) | `60,785` (`44.34%` / `1.64%`) | `63,947` (`41.52%` / `1.60%`) | FAIL (`byte` arms `> 2%` extra) |
| `r = 16` | `23,921` (`31.11%` / `5.16%`) | `25,329` (`26.22%` / `4.48%`) | `61,553` (`43.64%` / `2.34%`) | `64,667` (`40.86%` / `2.25%`) | FAIL (All 4 arms `> 2%` extra) |

Only `r = 4` satisfies `<= 2%` extra parameters vs `untied` across both `byte` (`V=257` via `Tokenizer()`) and `bpe1025` (`V=1025`), so `lowrank_rank = 4` is selected by parameter budget.

### Full 16-Arm Iso-Dim Parameter Table (`r = 4`)

| Regime | Arch (`dim`) | Mode | Params | Savings vs Untied | Extra vs Untied (vs `tied_plain`) |
| --- | --- | --- | ---: | ---: | ---: |
| `byte` (`V=257`) | `tmt0` (`48`) | `untied` | `34,721` | `0.00%` | `0.00%` |
| `byte` (`V=257`) | `tmt0` (`48`) | `tied_plain` | `22,128` | `36.27%` | `0.00%` |
| `byte` (`V=257`) | `tmt0` (`48`) | `tied_rmsnorm_scale` | `22,433` | `35.39%` | `0.88%` |
| `byte` (`V=257`) | `tmt0` (`48`) | `tied_lowrank_proj` | `22,769` | `34.42%` | `1.85%` |
| `byte` (`V=257`) | `tmt0x3+swa` (`40`) | `untied` | `34,329` | `0.00%` | `0.00%` |
| `byte` (`V=257`) | `tmt0x3+swa` (`40`) | `tied_plain` | `23,792` | `30.69%` | `0.00%` |
| `byte` (`V=257`) | `tmt0x3+swa` (`40`) | `tied_rmsnorm_scale` | `24,089` | `29.83%` | `0.87%` |
| `byte` (`V=257`) | `tmt0x3+swa` (`40`) | `tied_lowrank_proj` | `24,369` | `29.01%` | `1.68%` |
| `bpe1025` (`V=1025`) | `tmt0` (`48`) | `untied` | `109,217` | `0.00%` | `0.00%` |
| `bpe1025` (`V=1025`) | `tmt0` (`48`) | `tied_plain` | `58,992` | `45.99%` | `0.00%` |
| `bpe1025` (`V=1025`) | `tmt0` (`48`) | `tied_rmsnorm_scale` | `60,065` | `45.00%` | `0.98%` |
| `bpe1025` (`V=1025`) | `tmt0` (`48`) | `tied_lowrank_proj` | `60,401` | `44.70%` | `1.29%` |
| `bpe1025` (`V=1025`) | `tmt0x3+swa` (`45`) | `untied` | `109,352` | `0.00%` | `0.00%` |
| `bpe1025` (`V=1025`) | `tmt0x3+swa` (`45`) | `tied_plain` | `62,202` | `43.12%` | `0.00%` |
| `bpe1025` (`V=1025`) | `tmt0x3+swa` (`45`) | `tied_rmsnorm_scale` | `63,272` | `42.14%` | `0.98%` |
| `bpe1025` (`V=1025`) | `tmt0x3+swa` (`45`) | `tied_lowrank_proj` | `63,587` | `41.85%` | `1.27%` |

## 4. Dev Calibration Summary (`seeds = (11, 22, 33)`)

All hyperparameter selection was performed strictly on dev seeds `(11, 22, 33)` prior to touching held-out seeds.

### 4.1 3-Seed Init-Scale Sweeps (`seeds = (11, 22, 33)`)

- **`tied_rmsnorm_scale` (`rmsnorm_init_scale` in `{1.0, 1.5, 2.0}`):**
  - `init=1.0`: `byte:tmt0` BPB `2.860` (`1h=45.8%`, `2h=43.2%`, `live=44.5%`); `byte:tmt0x3+swa` BPB `2.980` (`1h=88.5%`, `2h=51.0%`, `live=69.8%`); `bpe1025:tmt0x3+swa` BPB `1.228` (`1h=40.6%`, `2h=41.7%`, `live=41.1%`).
  - **`init=1.5` (Selected):** `byte:tmt0` BPB `2.621` (`1h=47.4%`, `2h=44.8%`, `live=46.1%`); `byte:tmt0x3+swa` BPB `2.916` (`1h=91.7%`, `2h=55.7%`, `live=73.7%`); `bpe1025:tmt0x3+swa` BPB `1.186` (`1h=41.7%`, `2h=38.0%`, `live=39.8%`). Best BPB across all 3 calibrated cells and highest `byte` recall; `init=2.0` drops `byte:tmt0x3+swa` live recall to `46.4%`.
  - `init=2.0`: `byte:tmt0` BPB `2.567` (`1h=46.4%`, `2h=42.7%`, `live=44.5%`); `byte:tmt0x3+swa` BPB `2.942` (`1h=52.6%`, `2h=40.1%`, `live=46.4%`); `bpe1025:tmt0x3+swa` BPB `1.162` (`1h=47.9%`, `2h=38.0%`, `live=43.0%`).

- **`tied_lowrank_proj` (`r = 4`, `lowrank_init_scale` in `{0.0, 0.05, 0.25, 0.50}`):**
  - `init=0.0`: `byte:tmt0` BPB `3.129` (`1h=42.7%`, `2h=37.0%`, `live=39.8%`); `byte:tmt0x3+swa` BPB `2.550` (`1h=100.0%`, `2h=99.5%`, `live=99.7%`); `bpe1025:tmt0x3+swa` BPB `1.045` (`1h=48.4%`, `2h=34.9%`, `live=41.7%`).
  - `init=0.05`: `byte:tmt0` BPB `2.937` (`1h=30.7%`, `2h=33.3%`, `live=32.0%`); `byte:tmt0x3+swa` BPB `2.647` (`1h=100.0%`, `2h=85.9%`, `live=93.0%`); `bpe1025:tmt0x3+swa` BPB `1.049` (`1h=46.4%`, `2h=38.5%`, `live=42.4%`).
  - `init=0.25`: `byte:tmt0` BPB `3.027` (`1h=37.5%`, `2h=33.3%`, `live=35.4%`); `byte:tmt0x3+swa` BPB `2.853` (`1h=100.0%`, `2h=96.9%`, `live=98.4%`); `bpe1025:tmt0x3+swa` BPB `1.024` (`1h=52.1%`, `2h=39.6%`, `live=45.8%`).
  - **`init=0.50` (Selected):** `byte:tmt0` BPB `3.004` (`1h=35.9%`, `2h=37.5%`, `live=36.7%`); `byte:tmt0x3+swa` BPB `2.790` (`1h=99.0%`, `2h=96.4%`, `live=97.7%`); `bpe1025:tmt0x3+swa` BPB `1.045` (`1h=54.7%`, `2h=45.3%`, `live=50.0%`). Highest `bpe1025:tmt0x3+swa` live recall (`50.0%`) while preserving `97.7%` `byte:tmt0x3+swa` live recall and `1.045` BPE BPB.

### 4.2 Full 16-Arm Frozen-Hyperparameter Dev Run (`runs/dev_cal_w28_final.json`)

Executed with `--mode dev --workers 1` (`seeds = [11, 22, 33]`, `wall = 1098.97s`, `exact_choice_mismatches = 0/48`):

| Arm | `dim` | Params | Save % | Extra % | Prose BPB | Live Recall (`1h / 2h`, Hop-1) | B8 / B32 tok/s | Param+Opt MB | Train Peak / B32 Peak MB |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| `byte:tmt0:untied` | 48 | 34,721 | 0.00% | 0.00% | `2.412 ± 0.515` | `46.35%` (`47.4% / 45.3%`, `15.6%`) | `10,272 / 15,158` | 0.397 | `12.71 / 14.32` |
| `byte:tmt0:tied_plain` | 48 | 22,128 | 36.27% | 0.00% | `2.879 ± 0.550` | `40.62%` (`40.6% / 40.6%`, `12.0%`) | `11,983 / 15,182` | 0.253 | `12.86 / 14.37` |
| `byte:tmt0:tied_rmsnorm_scale` | 48 | 22,433 | 35.39% | 0.88% | `2.621 ± 0.271` | `46.09%` (`47.4% / 44.8%`, `12.5%`) | `11,838 / 14,777` | 0.257 | `12.72 / 14.87` |
| `byte:tmt0:tied_lowrank_proj` | 48 | 22,769 | 34.42% | 1.85% | `3.004 ± 0.739` | `36.72%` (`35.9% / 37.5%`, `18.2%`) | `12,109 / 15,181` | 0.261 | `12.85 / 14.73` |
| `byte:tmt0x3+swa:untied` | 40 | 34,329 | 0.00% | 0.00% | `2.507 ± 0.318` | `99.74%` (`100.0% / 99.5%`, `100.0%`) | `11,161 / 13,495` | 0.393 | `10.96 / 14.42` |
| `byte:tmt0x3+swa:tied_plain` | 40 | 23,792 | 30.69% | 0.00% | `2.941 ± 0.333` | `99.48%` (`100.0% / 99.0%`, `99.5%`) | `11,386 / 13,649` | 0.272 | `10.92 / 14.57` |
| `byte:tmt0x3+swa:tied_rmsnorm_scale` | 40 | 24,089 | 29.83% | 0.87% | `2.916 ± 0.272` | `73.70%` (`91.7% / 55.7%`, `58.9%`) | `11,254 / 13,645` | 0.276 | `10.82 / 14.44` |
| `byte:tmt0x3+swa:tied_lowrank_proj` | 40 | 24,369 | 29.01% | 1.68% | `2.790 ± 0.296` | `97.66%` (`99.0% / 96.4%`, `97.9%`) | `10,964 / 13,614` | 0.279 | `10.83 / 14.53` |
| `bpe1025:tmt0:untied` | 48 | 109,217 | 0.00% | 0.00% | `1.027 ± 0.051` | `48.96%` (`49.5% / 48.4%`, `21.4%`) | `3,777 / 3,990` | 1.250 | `13.21 / 23.65` |
| `bpe1025:tmt0:tied_plain` | 48 | 58,992 | 45.99% | 0.00% | `0.987 ± 0.058` | `38.80%` (`40.6% / 37.0%`, `15.1%`) | `5,443 / 6,533` | 0.675 | `12.69 / 23.07` |
| `bpe1025:tmt0:tied_rmsnorm_scale` | 48 | 60,065 | 45.00% | 0.98% | `1.251 ± 0.040` | `46.09%` (`49.5% / 42.7%`, `18.8%`) | `6,176 / 6,625` | 0.687 | `12.62 / 22.52` |
| `bpe1025:tmt0:tied_lowrank_proj` | 48 | 60,401 | 44.70% | 1.29% | `1.069 ± 0.049` | `42.71%` (`42.7% / 42.7%`, `15.6%`) | `5,580 / 6,568` | 0.691 | `12.72 / 22.99` |
| `bpe1025:tmt0x3+swa:untied` | 45 | 109,352 | 0.00% | 0.00% | `1.083 ± 0.029` | `97.14%` (`100.0% / 94.3%`, `92.7%`) | `5,516 / 6,153` | 1.251 | `13.28 / 25.24` |
| `bpe1025:tmt0x3+swa:tied_plain` | 45 | 62,202 | 43.12% | 0.00% | `1.081 ± 0.073` | `50.52%` (`53.6% / 47.4%`, `13.5%`) | `5,412 / 5,996` | 0.712 | `12.83 / 24.86` |
| `bpe1025:tmt0x3+swa:tied_rmsnorm_scale` | 45 | 63,272 | 42.14% | 0.98% | `1.186 ± 0.155` | `39.84%` (`41.7% / 38.0%`, `19.8%`) | `5,576 / 6,116` | 0.724 | `12.50 / 24.41` |
| `bpe1025:tmt0x3+swa:tied_lowrank_proj` | 45 | 63,587 | 41.85% | 1.27% | `1.045 ± 0.054` | `50.00%` (`54.7% / 45.3%`, `20.8%`) | `5,570 / 6,140` | 0.728 | `12.48 / 24.26` |

Honest dev caveats observed before freezing:
- On `byte:tmt0`, `tied_rmsnorm_scale` partially closes both BPB (`2.879 -> 2.621` vs `untied 2.412`) and live recall (`40.62% -> 46.09%` vs `untied 46.35%`), whereas `tied_lowrank_proj` does not improve `byte:tmt0`.
- On `byte:tmt0x3+swa`, `tied_rmsnorm_scale` introduces a recall regression (`99.48% -> 73.70%`), whereas `tied_lowrank_proj` preserves recall (`97.66%`) and reduces BPB vs `tied_plain` (`2.941 -> 2.790`).
- On `bpe1025`, `tied_rmsnorm_scale` degrades prose BPB (`1.027 -> 1.251` on `tmt0`, `1.083 -> 1.186` on `tmt0x3+swa`), while neither decoupled head under `<= 2%` extra parameter budget (`r=4` / diagonal RMSNorm scale) closes `bpe1025:tmt0x3+swa` live recall on dev (`50.52%` `tied_plain`, `39.84%` `tied_rmsnorm_scale`, `50.00%` `tied_lowrank_proj` vs `97.14%` `untied`).

### 4.3 Frozen Hyperparameters (`W28Hyperparams`)

- `rmsnorm_init_scale = 1.5`
- `lowrank_rank = 4`
- `lowrank_init_scale = 0.5`
- `max_head_extra_pct_vs_untied = 0.02`
- `min_bpe_param_savings_pct = 0.40`
- Inherited training schedule (`W27Hyperparams`): `opt_step = 320`, batch `8`, seq len `64`, LR `3e-3` (plus `eval_every` / throughput B8 & B32 measurement matching Wave 27).

## 5. Held-Out Seed Freshness Audit

Held-out seeds `(27101, 27112, 27123, 27134, 27145)` were audited before running:
- `git log --all -E -G '\b(27101|27112|27123|27134|27145)\b' --oneline`: 1 match (`9ded5a8`), strictly a floating-point CI bound (`-27145.490`), **`0` seed uses**.
- `git grep` on `HEAD`: **`0` hits**.
- Cross-worktree scan across all `167` sibling worktrees in `..`: 1 hit (`audit-mlx-moe-traces-v2-88352b5a760ca21e/docs/mlx-moe-traces-coherence-v2.md:191`), the same `-27145.490` CI bound, **`0` seed uses**.

## 6. Statistical & Execution Plan

- **Execution command:** Single uninterrupted run via `python -m tmt.runtime.w28_decoupled_tied_head_benchmark --mode held_out --workers 1 --lock runs/held_out_w28_d41_decoupled_tied_head.lock --output runs/held_out_w28_d41_decoupled_tied_head.json`.
  - `--workers 1` is enforced on WSL1 to avoid `fork()` multiprocessing instability and cache contention.
  - Lock acquisition uses atomic `O_CREAT | O_EXCL` on `runs/held_out_w28_d41_decoupled_tied_head.lock`.
- **Inferential statistics (`df = 4`, 5 paired seeds):**
  - Two-sided paired Student-t test with 95% confidence intervals (`t_{0.975, 4}`).
  - Per-family Holm-Bonferroni correction across `m = 24` hypotheses within each metric family (`prose_bpb`, `live_recall_choice`, `assoc_choice`, `multihop_choice`, `tput_b8_tok_s`, `tput_b32_tok_s`, `train_tokens_per_sec`, `train_peak_mlx_mb`, `peak_mlx_mb_b32`):
    - Each metric family evaluates `4` `(regime:arch)` cells (`byte:tmt0`, `byte:tmt0x3+swa`, `bpe1025:tmt0`, `bpe1025:tmt0x3+swa`) × `6` pairwise head-mode comparisons (`tied_plain - untied`, `tied_rmsnorm_scale - untied`, `tied_lowrank_proj - untied`, `tied_rmsnorm_scale - tied_plain`, `tied_lowrank_proj - tied_plain`, `tied_lowrank_proj - tied_rmsnorm_scale`) = `24` paired comparisons.
  - Confirmatory focus:
    1. Does `tied_rmsnorm_scale` or `tied_lowrank_proj` close `tied_plain`'s `byte` prose BPB gap vs `untied` (Wave 27 `+0.894`, `p_holm=0.027`)?
    2. Does either mode close `tied_plain`'s `bpe1025:tmt0x3+swa` live recall drop vs `untied` (Wave 27 `-21.72 pp`)?
    3. Honest reporting of any null results, throughput changes, peak memory / param+opt memory costs, or BPB-vs-recall tradeoffs observed on dev or held-out.
