# Wave 26 (`I#10` × `I#48`): Log-Spaced Complex-Rotation Recurrence + Causal SWA Beyond the Window Wall

## Executive Summary

Wave 25 (`I#48`, `docs/i48-hybrid-recall-headroom.md`) showed that a causal sliding-window attention layer (`CausalSWABlock`) lifts associative recall from chance to `~99%`, but only while the binding stays inside the window `W` (its `W = 20` ablation fell back to the recurrent backbone). Wave 26 asks the direct follow-up: **can the `I#10` log-spaced multi-timescale rotational (complex-pair) recurrence carry recall past the window wall, and does it do so better than a diagonal multi-timescale `TMT0Block`?**

We implement `ComplexRotBlock` (`src/tmt/model/complex_rot.py`, registered as `complex_rot`), a `tmt.model.blocks.Block` with half-lives log-spaced in `[1, 96]` tokens and an input-dependent 2D rotation per complex pair, and benchmark six parameter-matched 4-layer stacks (spread `1.70%`, bound `<= 3%`) at SWA window `W = 24` on associative recall whose binding→query distance (`span`) is exactly `16` (inside the window) or `48`/`80` (beyond it), plus streaming prose BPB, learned half-life spectra and throughput. Hyperparameters were tuned only on dev seeds `(11, 22, 33)`, frozen at commit `169c5c0`, and evaluated once on held-out seeds `(26201, 26212, 26223, 26234, 26245)` (`n = 5`, paired Student-*t* `df = 4`, Holm–Bonferroni within each metric family of `7` comparisons).

**Key held-out findings (chance floor `25%`):**

1. **The window wall is breached, not solved.** Every arm that has a multi-timescale (or learned-to-stretch) recurrent state recalls `~2×` chance beyond the window: `43–51%` at `span = 48` and `span = 80`, all significantly above `25%` (Holm `p <= 0.012`, 5/5 seeds). No arm exceeds `51.1%` aggregate at any beyond-window span, and the best single seed-level beyond-window score is `59.4%`. The only arm that cannot see past the window is pure narrow-spread `tmt0` (`27.6%`, `p_holm = 0.40`/`0.23` vs chance).
2. **`I#10` rotation is not significantly better than diagonal multi-timescale decay at matched parameters.** `complex_rotx3+swa − tmt0_multiscalex3+swa`: `−2.50 pp` @48 (`p_holm = 1.000`), `−3.12 pp` @80 (`p_holm = 0.384`), in-window `+1.25 pp` (`p_holm = 0.931`). Point estimates for beyond-window recall are slightly *negative*; the null is honest. Rotation gives a nominal BPB gain (`−0.055` BPB hybrid, raw `p = 0.032`, `p_holm = 0.128`; `−0.176` BPB pure, raw `p = 0.011`, `p_holm = 0.074`) that does not survive Holm.
3. **SWA still owns in-window recall; multi-timescale state does not add to it, it competes with it.** `tmt0x3+swa` reaches `94.4 ± 8.4%` at `span = 16` and `47.2% / 44.5%` at `48 / 80`: the best all-round stack. Swapping in multi-timescale layers lowers in-window recall (`tmt0_multiscalex3+swa` `65.3 ± 17.7%`, `−29.1 pp`, raw `p = 0.018`, `p_holm = 0.089`; `complex_rotx3+swa` `66.6 ± 17.5%`) because the recurrent partial solution (`~50%`) competes with the attention circuit in 800 updates; seeds that fall into the partial solution stay near `50–56%` at all spans.
4. **Initialization is not destiny.** The narrow-init hybrid `tmt0x3+swa` stretches its learned half-lives from `max = 4` to `max = 86.6` and recalls `47.2% / 44.5%` beyond the window, statistically indistinguishable from the `[1, 96]`-init hybrids (`+3.9 pp`, `+6.4 pp`, `p_holm = 1.000 / 0.497`). Multi-scale initialization is decisive only for the pure recurrent stack (`tmt0_multiscale − tmt0`: `+23.1 pp` @48, `+22.2 pp` @80, `p_holm = 0.012 / 0.016`).
5. **`I#10`'s rotation speed had to be tuned.** The `I#10` default `theta_max = π/2` rotates content too fast to be read back by a position-independent readout; on dev seeds `theta_max = 0.3` lifted `complex_rotx3+swa` beyond-window recall from `22–24%` to `47–52%` (table below). That is the one knob we departed from `I#10` on, and the tuning budget (five `theta_max` values + input-normalization toggle) was only spent on the complex arm, which favours it relative to baselines.
6. **Throughput tradeoff.** `complex_rot` stacks train faster (`4,097` vs `3,385` tok/s for the hybrids, `+711.6 tok/s`, `p_holm = 0.00009`) because the pair-wise decay kernel is half the size of the diagonal one, but stream slower step-by-step (`265` vs `431` tok/s, `−166.5 tok/s`, `p_holm = 0.0024`). All runs shared the host with other jobs; absolute numbers move with load.

---

## `I#10` Design Extracted (read-only from `origin/feat/i10-complex-rtrl-traces`)

`src/tmt/runtime/complex_rtrl_i10.py` (`ComplexRTRLBlock`) defines, per channel pair `p` (`dim = 2 * pairs`, state `s_p ∈ R^2`):

- **Log-spaced half-lives:** `H_i = exp(linspace(0, ln spread, pairs))`, retention `rho_i = exp(-ln 2 / H_i)`, stored as `decay_logit = logit(rho)` (via `modern_blocks._retention_logit`), so `H_i = -ln 2 / ln sigmoid(decay_logit_i)`.
- **Input-dependent rotation:** `theta_t = theta_base + tanh(w_theta · mean(u_t) + b_theta)`, `theta_base = linspace(0.1, π/2, pairs)`, with `u_t` the encoder embedding reshaped `(pairs, 2)`.
- **Recurrence:** `s_t = rho · R(theta_t) s_{t-1} + alpha · (g_t ⊙ u_t)`, `alpha = sqrt(1 − rho²)`, `g_t = sigmoid(w_g ⊙ u_t + b_g)`; readout `x + SiLU(W · LayerNorm(s_t))` exactly like `TMT0Block`.
- `I#10` additionally maintains exact 2×2 online RTRL eligibility traces (`exact_2x2` vs `diag`). Wave 26 trains every arm with vectorized BPTT (the Wave 25 protocol), so `ComplexRotBlock` keeps the forward mechanics and drops the traces (`tracefields = ()`; online `train_step` gets single-step autodiff gradients, like `CausalSWABlock`).

### `ComplexRotBlock` (`src/tmt/model/complex_rot.py`)

- **Half-lives:** log-spaced exactly over `[1, rot_halflife_max = 96]` tokens (unit-tested: first `1.0`, last `96.0` within `1e-3`, constant geometric ratio).
- **Config knobs (defaults = `I#10`):** `rot_halflife_max = 96.0`, `rot_theta_max = π/2`, `rot_input_norm = True` (`alpha = sqrt(1 − rho²)`; `False` gives unit-gain TMT0-style integration). The benchmark's dev-tuned value is `rot_theta_max = 0.3`.
- **Vectorized forward (BPTT):** with `Φ_t = Σ_{k<=t} theta_k`, the recurrence has the closed form `z_t = e^{iΦ_t} Σ_{j<=t} rho^{t−j} e^{−iΦ_j} alpha v_j`, so a single causal decay-kernel matmul (all phase factors unit modulus) replaces the sequential scan. Parity against step-by-step `Model.step`: `<= 1e-4` enforced in tests (`2.4e-6` observed).
- **Causality:** at step `t` only token `t`'s embedding enters the state; verified `0.0` max delta at every prefix position when all future tokens are changed, for both `Model.step(frozen=True)` and the vectorized forward, on all six arms.
- **`Model`/checkpoint compatibility:** registered in `BLOCKS` with the same guarded-import pattern as `swa`/`gdn`/`cms` (fresh-interpreter import order tested for six entry modules); snapshot/restore, `save`/`load` round-trip, runtime-state validation (NaN/Inf/shape/dtype) and online `train_step` are unit-tested.

---

## Arms, Parameter Parity & Protocol

Six 4-layer stacks (`base_dim = 56`, SWA: `W = 24`, `4` heads × `8`-dim, `swa_window = 24`), parameters matched by searching `dim` (even for complex arms) to the `tmt0` reference:

| Arm | Stack | `TMT0` `spread` / complex `H_max` | Notes |
| --- | --- | ---: | --- |
| `tmt0` | `tmt0 × 4` | `4` | narrow short-memory baseline (half-lives `[1, 4]`) |
| `tmt0_multiscale` | `tmt0 × 4` | `96` | log-spaced `H_i ∈ [1, 96]` |
| `tmt0x3+swa` | `tmt0 × 3 + swa(W=24)` | `4` | `I#48` hybrid |
| `tmt0_multiscalex3+swa` | `tmt0(96) × 3 + swa(W=24)` | `96` | |
| `complex_rotx3+swa` | `complex_rot × 3 + swa(W=24)` | `96`, `theta_max = 0.3` | flagship `I#10 × I#48` |
| `complex_rot` | `complex_rot × 4` | `96`, `theta_max = 0.3` | pure-complex diagnostic |

### Span-controlled associative recall (exact `25.0%` chance floor)

Four fresh keys from `a..h` are bound to **i.i.d. uniform** values in `{1,2,3,4}` (`kv;` triples), followed by filler words of a computed length and a query `?k`. The queried binding is placed so that **the distance from its value token to the query-key token (the answer-prediction position) is exactly `span` tokens** (unit-tested over `200` random episodes per span for `span ∈ {8, 16, 24, 48, 80, 96}`). Held-out probes use `span ∈ {16, 48, 80}` with `128` balanced probes each (queried slot × answer value fully crossed). With `W = 24`, a value at distance `<= 23` and its key one token earlier (2-tap causal key shift) are inside the window, so `span = 16` is **in-window** and `span = 48`, `span = 80` are **beyond-window**: attention cannot see the binding at all, and recall must come from the recurrent state. Accuracy is reported 4-choice (restricted to `{1,2,3,4}`) plus an **unrestricted 257-way argmax check**; the two were identical for every arm and span (no choice-masking artifact).

### Training and streaming evaluation

- **Training (all arms identical token/update budget, asserted per seed):** `800` vectorized-BPTT updates, `8` recall episodes + `8` train-prose documents per update (`16` sequences), AdamW `lr = 5e-3` linearly decayed to `0.5e-3` over the last `30%`, grad-clip `2.0`. Recall episodes draw `span ~ U[8, top]` with a curriculum that ramps `top` from `8` to `96` over the first `40%` of updates; each episode carries `4` queries (first query at the controlled span, three more on the other bindings). Answer-token weight `1.0` per episode vs `0.05` total for context tokens; prose documents carry total weight `1.0`.
- **Streaming prose BPB:** `8` eval documents of `6` sentences (`~240` bytes each) from sentence combinations disjoint from training, scored through `benchmark.bpb_score` (step-by-step frozen `Model.step`, stream length `~10×` the SWA window).
- **Throughput:** training tokens/s (BPTT updates incl. optimizer) and streaming-eval tokens/s (step-by-step prose scoring).
- **Half-life spectra:** `H = −ln 2 / ln sigmoid(decay)` over all channels of all recurrent layers, pooled; `min / q25 / median / q75 / max`, averaged over seeds, at init and after training.

### Statistics

Paired Student-*t* over seeds (`df = n − 1`; `95%` CI uses `t_{0.975,df}`), Holm–Bonferroni step-down on the raw `p` within each metric family (`7` comparisons: `tmt0_multiscale − tmt0`, `tmt0_multiscalex3+swa − tmt0x3+swa`, `complex_rotx3+swa − tmt0_multiscalex3+swa`, `complex_rotx3+swa − tmt0x3+swa`, `tmt0x3+swa − tmt0`, `complex_rot − tmt0_multiscale`, `complex_rotx3+swa − complex_rot`). A second family per span tests every arm against the `25%` chance floor (`6` comparisons). Holm-adjusted CIs use per-rank `alpha_k = 0.05 / (m − k + 1)`.

### Seed freshness audit

Held-out seeds `(26201, 26212, 26223, 26234, 26245)` were scanned with a word-bounded regex across all `673` git refs (`git log --all -G`) and the `.md/.json/.jsonl/.py/.sh` files of the `151` sibling worktrees: **`0`** prior uses (a plain substring search matches digit fragments inside unrelated floats/hashes in three historical JSON results; none is a seed). Dev/held-out disjointness and the exact-cohort guard are unit-tested.

---

## Dev Calibration (Strictly Seeds `(11, 22, 33)`)

Mean 4-choice recall (`@16 / @48 / @80`, `%`) and prose BPB over the three dev seeds. Dev runs before the freeze used the same benchmark code except for (i) a filler-length off-by-one in round 1 only (exact-fit filler was one byte short, so a few round-1 spans were off by one token; fixed before round 2) and (ii) hyperparameter defaults.

| Round (all other settings shared) | `tmt0` | `tmt0_multiscale` | `tmt0x3+swa` | `tmt0_multiscalex3+swa` | `complex_rotx3+swa` | `complex_rot` |
| --- | --- | --- | --- | --- | --- | --- |
| R1: `lr 5e-3`, `300` upd, no curriculum, `2` queries, `theta_max = π/2` | 25.5 / 24.2 / 26.8 (0.328) | 57.8 / 46.4 / 53.6 (0.469) | 29.7 / 22.4 / 25.8 (0.324) | 54.4 / 49.5 / 53.4 (0.448) | 27.3 / 24.2 / 22.9 (0.325) | 25.3 / 26.6 / 22.7 (0.323) |
| R2a: `lr 8e-3`, `500` upd, curriculum `0.4`, `2` queries | 27.1 / 22.9 / 24.5 (0.317) | 56.0 / 53.6 / 50.5 (0.523) | 67.4 / 30.2 / 26.6 (0.322) | 57.0 / 54.2 / 52.3 (0.486) | 41.4 / 22.4 / 22.7 (0.319) | 24.0 / 24.5 / 24.5 (0.314) |
| R2b: `lr 5e-3`, `500` upd, curriculum `0.4`, `2` queries | 26.0 / 26.0 / 26.0 (0.316) | 58.6 / 50.8 / 51.0 (0.529) | 79.4 / 23.7 / 26.3 (0.319) | 57.6 / 57.0 / 51.6 (0.430) | 69.0 / 24.0 / 24.0 (0.322) | 24.0 / 26.6 / 22.9 (0.318) |
| R3a: `lr 5e-3`, `800` upd, curriculum `0.4`, `4` queries, `theta_max = π/2` | 32.0 / 31.0 / 27.3 (0.329) | 50.3 / 53.9 / 52.6 (0.559) | 97.4 / 47.7 / 44.8 (0.375) | 72.9 / 56.5 / 53.4 (0.504) | 84.4 / 40.6 / 35.7 (0.366) | 23.4 / 23.2 / 27.1 (0.310) |

`complex_rotx3+swa` block-knob sweep at R2b settings (`lr 5e-3`, `500` updates, curriculum `0.4`, `2` queries, complex arm only):

| Variant | @16 | @48 | @80 | BPB | learned `H` median / max |
| --- | ---: | ---: | ---: | ---: | ---: |
| `theta_max = π/2` (`I#10` default; R2b) | 69.0 | 24.0 | 24.0 | 0.322 | 4.5 / 107 |
| `theta_max = 0.6` | 53.9 | 34.4 | 29.9 | 0.321 | 5.5 / 120 |
| **`theta_max = 0.3`** | **78.9** | **52.1** | **46.9** | 0.360 | 5.7 / 116 |
| `theta_max = 0.2` | 76.8 | 43.2 | 37.2 | 0.399 | 6.0 / 146 |
| `theta_max = 0.1` | 71.4 | 40.4 | 34.6 | 0.374 | 6.6 / 146 |
| `theta_max = π/2`, no input norm | 47.7 | 36.5 | 32.8 | 0.321 | 4.6 / 91 |
| `theta_max = 0.3`, no input norm | 53.6 | 45.1 | 38.3 | 0.331 | 5.4 / 149 |

**Selected (frozen) defaults:** `lr = 5e-3`, `800` updates, `batch_mult = 8`, curriculum `0.4`, `4` train queries, `theta_max = 0.3`, `input_norm = True`, `H_max = 96`. Round selection used the best stable mean across arms (R3a), and the complex-block knob sweep picked `theta_max = 0.3`. Dev artifacts are in `runs/` (gitignored; digests below). A full-arm dev run on the **frozen commit** reproduced R3a's non-complex arms to the reported precision (e.g. seed `22` `tmt0` `43.0 / 46.1 / 35.2` in both), confirming run-to-run determinism:

#### Frozen-commit dev run (`runs/dev_final_169c5c0.json`, seeds `11 22 33`)

##### Parameter parity

| Arm | Block stack | dim | Params | Delta vs min |
| --- | --- | ---: | ---: | ---: |
| `tmt0` | tmt0 + tmt0 + tmt0 + tmt0 | 56 | 42,257 | +0.00% |
| `tmt0_multiscale` | tmt0 + tmt0 + tmt0 + tmt0 | 56 | 42,257 | +0.00% |
| `tmt0x3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.68% |
| `tmt0_multiscalex3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.68% |
| `complex_rotx3+swa` | complex_rot + complex_rot + complex_rot + swa | 48 | 42,977 | +1.70% |
| `complex_rot` | complex_rot + complex_rot + complex_rot + complex_rot | 56 | 42,929 | +1.59% |

Parameter spread: **1.70%**; seeds [11, 22, 33]; wall 1728.4s; workers 3.

##### Aggregate (mean ± SD over 3 seeds)

| Arm | recall @16 (4-choice) | recall @48 (4-choice) | recall @80 (4-choice) | in-window | beyond-window | 257-way exact @16 / @48 / @80 | Prose BPB | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | 32.03 ± 10.25% | 30.99 ± 13.10% | 27.34 ± 6.77% | 32.03 ± 10.25% | 29.17 ± 9.93% | 32.03 / 30.99 / 27.34 | 0.329 ± 0.027 | 3,080 ± 30 | 911 ± 4 |
| `tmt0_multiscale` | 50.26 ± 3.52% | 53.91 ± 4.75% | 52.60 ± 2.39% | 50.26 ± 3.52% | 53.26 ± 2.93% | 50.26 / 53.91 / 52.60 | 0.559 ± 0.054 | 4,206 ± 190 | 786 ± 98 |
| `tmt0x3+swa` | 97.40 ± 3.85% | 47.66 ± 7.16% | 44.79 ± 7.38% | 97.40 ± 3.85% | 46.22 ± 7.26% | 97.40 / 47.66 / 44.79 | 0.375 ± 0.044 | 4,523 ± 22 | 572 ± 17 |
| `tmt0_multiscalex3+swa` | 72.92 ± 23.05% | 56.51 ± 3.16% | 53.39 ± 4.30% | 72.92 ± 23.05% | 54.95 ± 3.69% | 72.92 / 56.51 / 53.39 | 0.504 ± 0.016 | 4,370 ± 71 | 493 ± 8 |
| `complex_rotx3+swa` | 81.77 ± 27.53% | 54.95 ± 5.08% | 52.08 ± 4.30% | 81.77 ± 27.53% | 53.52 ± 4.69% | 81.77 / 54.95 / 52.08 | 0.412 ± 0.026 | 4,673 ± 21 | 345 ± 6 |
| `complex_rot` | 54.69 ± 3.12% | 55.21 ± 5.54% | 51.04 ± 3.61% | 54.69 ± 3.12% | 53.12 ± 4.50% | 54.69 / 55.21 / 51.04 | 0.384 ± 0.015 | 4,742 ± 79 | 379 ± 16 |

##### Learned half-life spectra (tokens; pooled over recurrent channels in all layers, mean over seeds)

| Arm | init min / q25 / median / q75 / max | learned min / q25 / median / q75 / max |
| --- | --- | --- |
| `tmt0` | 1.00 / 1.41 / 2.00 / 2.83 / 4.00 | 0.44 / 1.14 / 1.80 / 2.57 / 51.14 |
| `tmt0_multiscale` | 1.00 / 3.13 / 9.81 / 30.69 / 96.00 | 0.42 / 2.91 / 7.92 / 22.05 / 1467.53 |
| `tmt0x3+swa` | 1.00 / 1.41 / 2.00 / 2.83 / 4.00 | 0.50 / 1.08 / 1.59 / 2.55 / 99.56 |
| `tmt0_multiscalex3+swa` | 1.00 / 3.13 / 9.81 / 30.70 / 96.00 | 0.58 / 2.01 / 5.85 / 29.73 / 176.64 |
| `complex_rotx3+swa` | 1.00 / 3.14 / 9.85 / 30.79 / 96.00 | 0.70 / 1.85 / 5.17 / 18.57 / 141.69 |
| `complex_rot` | 1.00 / 3.14 / 9.83 / 30.75 / 96.00 | 0.64 / 2.33 / 6.73 / 20.92 / 178.20 |

---

## Frozen Held-Out Results (`(26201, 26212, 26223, 26234, 26245)`)

Executed **once** on frozen commit `169c5c0` (`runs/held_out_w26_169c5c0.json`, `wall = 2,132.9 s`, `5` workers, `O_EXCL` lock `runs/held_out_w26_169c5c0.lock` consumed, exact-cohort seed guard enforced in code, all six arms trained on identical per-seed token counts and `800` updates). The host (Host R WSL1 CPU, MLX `0.32.5`) was shared with unrelated jobs, so absolute tok/s are load-dependent while within-seed arm ratios are comparable (arms ran sequentially inside each seed worker). Tables below are generated verbatim by `scripts/w26_report.py runs/held_out_w26_169c5c0.json --per-seed`.

### Parameter parity

| Arm | Block stack | dim | Params | Delta vs min |
| --- | --- | ---: | ---: | ---: |
| `tmt0` | tmt0 + tmt0 + tmt0 + tmt0 | 56 | 42,257 | +0.00% |
| `tmt0_multiscale` | tmt0 + tmt0 + tmt0 + tmt0 | 56 | 42,257 | +0.00% |
| `tmt0x3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.68% |
| `tmt0_multiscalex3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.68% |
| `complex_rotx3+swa` | complex_rot + complex_rot + complex_rot + swa | 48 | 42,977 | +1.70% |
| `complex_rot` | complex_rot + complex_rot + complex_rot + complex_rot | 56 | 42,929 | +1.59% |

Parameter spread: **1.70%**; seeds [26201, 26212, 26223, 26234, 26245]; wall 2132.9s; workers 5.

### Aggregate (mean ± SD over 5 seeds)

| Arm | recall @16 (4-choice) | recall @48 (4-choice) | recall @80 (4-choice) | in-window | beyond-window | 257-way exact @16 / @48 / @80 | Prose BPB | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | 29.06 ± 6.38% | 27.03 ± 4.87% | 28.12 ± 4.94% | 29.06 ± 6.38% | 27.58 ± 4.63% | 29.06 / 27.03 / 28.12 | 0.334 ± 0.048 | 3,073 ± 86 | 495 ± 76 |
| `tmt0_multiscale` | 51.25 ± 3.77% | 50.16 ± 4.73% | 50.31 ± 6.26% | 51.25 ± 3.77% | 50.23 ± 3.83% | 51.25 / 50.16 / 50.31 | 0.563 ± 0.086 | 2,933 ± 122 | 631 ± 39 |
| `tmt0x3+swa` | 94.38 ± 8.44% | 47.19 ± 5.11% | 44.53 ± 8.16% | 94.38 ± 8.44% | 45.86 ± 5.95% | 94.38 / 47.19 / 44.53 | 0.367 ± 0.038 | 3,253 ± 154 | 338 ± 28 |
| `tmt0_multiscalex3+swa` | 65.31 ± 17.69% | 51.09 ± 4.37% | 50.94 ± 2.73% | 65.31 ± 17.69% | 51.02 ± 3.34% | 65.31 / 51.09 / 50.94 | 0.461 ± 0.030 | 3,385 ± 66 | 431 ± 32 |
| `complex_rotx3+swa` | 66.56 ± 17.45% | 48.59 ± 6.55% | 47.81 ± 4.86% | 66.56 ± 17.45% | 48.20 ± 5.37% | 66.56 / 48.59 / 47.81 | 0.406 ± 0.015 | 4,097 ± 20 | 265 ± 11 |
| `complex_rot` | 47.66 ± 7.37% | 47.81 ± 5.34% | 43.28 ± 4.83% | 47.66 ± 7.37% | 45.55 ± 4.35% | 47.66 / 47.81 / 43.28 | 0.387 ± 0.019 | 4,030 ± 41 | 335 ± 44 |

### Learned half-life spectra (tokens; pooled over recurrent channels in all layers, mean over seeds)

| Arm | init min / q25 / median / q75 / max | learned min / q25 / median / q75 / max |
| --- | --- | --- |
| `tmt0` | 1.00 / 1.41 / 2.00 / 2.83 / 4.00 | 0.46 / 1.17 / 1.74 / 2.55 / 83.37 |
| `tmt0_multiscale` | 1.00 / 3.13 / 9.81 / 30.69 / 96.00 | 0.34 / 2.55 / 7.97 / 22.74 / 1440.32 |
| `tmt0x3+swa` | 1.00 / 1.41 / 2.00 / 2.83 / 4.00 | 0.48 / 1.14 / 1.71 / 2.65 / 86.63 |
| `tmt0_multiscalex3+swa` | 1.00 / 3.13 / 9.81 / 30.70 / 96.00 | 0.51 / 2.24 / 5.87 / 26.20 / 211.67 |
| `complex_rotx3+swa` | 1.00 / 3.14 / 9.85 / 30.79 / 96.00 | 0.72 / 2.10 / 5.95 / 15.20 / 152.44 |
| `complex_rot` | 1.00 / 3.14 / 9.83 / 30.75 / 96.00 | 0.69 / 2.27 / 6.91 / 17.74 / 141.92 |

### `recall_span16` vs 25% chance floor (df=4, Holm over 6 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - chance` | +69.38 | [+58.90, +79.85] | [+51.07, +87.68] | +18.381 | 0.00005 | 0.00031 | Yes | 5/0/0 |
| `tmt0_multiscale - chance` | +26.25 | [+21.57, +30.93] | [+18.49, +34.01] | +15.565 | 0.00010 | 0.00050 | Yes | 5/0/0 |
| `complex_rot - chance` | +22.66 | [+13.50, +31.81] | [+8.43, +36.88] | +6.874 | 0.00235 | 0.00939 | Yes | 5/0/0 |
| `complex_rotx3+swa - chance` | +41.56 | [+19.90, +63.23] | [+10.66, +72.47] | +5.327 | 0.00598 | 0.01793 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +40.31 | [+18.35, +62.28] | [+12.66, +67.97] | +5.095 | 0.00701 | 0.01793 | Yes | 5/0/0 |
| `tmt0 - chance` | +4.06 | [−3.86, +11.98] | [−3.86, +11.98] | +1.424 | 0.22763 | 0.22763 | No | 4/1/0 |

### `recall_span48` vs 25% chance floor (df=4, Holm over 6 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa - chance` | +26.09 | [+20.67, +31.52] | [+16.61, +35.58] | +13.349 | 0.00018 | 0.00109 | Yes | 5/0/0 |
| `tmt0_multiscale - chance` | +25.16 | [+19.28, +31.03] | [+15.41, +34.90] | +11.885 | 0.00029 | 0.00144 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +22.19 | [+15.84, +28.53] | [+12.33, +32.05] | +9.707 | 0.00063 | 0.00252 | Yes | 5/0/0 |
| `complex_rot - chance` | +22.81 | [+16.18, +29.44] | [+13.36, +32.27] | +9.555 | 0.00067 | 0.00252 | Yes | 5/0/0 |
| `complex_rotx3+swa - chance` | +23.59 | [+15.47, +31.72] | [+13.36, +33.83] | +8.060 | 0.00129 | 0.00257 | Yes | 5/0/0 |
| `tmt0 - chance` | +2.03 | [−4.01, +8.07] | [−4.01, +8.07] | +0.933 | 0.40348 | 0.40348 | No | 3/1/1 |

### `recall_span80` vs 25% chance floor (df=4, Holm over 6 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa - chance` | +25.94 | [+22.55, +29.33] | [+20.02, +31.86] | +21.254 | 0.00003 | 0.00017 | Yes | 5/0/0 |
| `complex_rotx3+swa - chance` | +22.81 | [+16.78, +28.85] | [+12.81, +32.82] | +10.496 | 0.00047 | 0.00233 | Yes | 5/0/0 |
| `tmt0_multiscale - chance` | +25.31 | [+17.53, +33.09] | [+13.22, +37.40] | +9.035 | 0.00083 | 0.00333 | Yes | 5/0/0 |
| `complex_rot - chance` | +18.28 | [+12.28, +24.28] | [+9.72, +26.85] | +8.455 | 0.00107 | 0.00333 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +19.53 | [+9.40, +29.66] | [+6.78, +32.28] | +5.354 | 0.00587 | 0.01174 | Yes | 5/0/0 |
| `tmt0 - chance` | +3.12 | [−3.01, +9.26] | [−3.01, +9.26] | +1.414 | 0.23020 | 0.23020 | No | 4/1/0 |

### In-window recall @16 (pp, higher better): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - tmt0` | +65.31 | [+54.20, +76.43] | [+45.02, +85.60] | +16.314 | 0.00008 | 0.00058 | Yes | 5/0/0 |
| `tmt0_multiscale - tmt0` | +22.19 | [+15.88, +28.50] | [+11.16, +33.21] | +9.764 | 0.00062 | 0.00370 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | −29.06 | [−49.83, −8.30] | [−63.50, +5.37] | -3.886 | 0.01775 | 0.08876 | No | 0/5/0 |
| `complex_rotx3+swa - complex_rot` | +18.91 | [−1.50, +39.32] | [−12.81, +50.62] | +2.572 | 0.06186 | 0.24743 | No | 5/0/0 |
| `complex_rotx3+swa - tmt0x3+swa` | −27.81 | [−58.83, +3.20] | [−72.06, +16.43] | -2.490 | 0.06751 | 0.24743 | No | 1/4/0 |
| `complex_rot - tmt0_multiscale` | −3.59 | [−12.53, +5.34] | [−14.84, +7.65] | -1.117 | 0.32657 | 0.65313 | No | 2/3/0 |
| `complex_rotx3+swa - tmt0_multiscalex3+swa` | +1.25 | [−36.68, +39.18] | [−36.68, +39.18] | +0.092 | 0.93149 | 0.93149 | No | 2/3/0 |

### Beyond-window recall @48 (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - tmt0` | +20.16 | [+14.08, +26.23] | [+9.07, +31.24] | +9.214 | 0.00077 | 0.00540 | Yes | 5/0/0 |
| `tmt0_multiscale - tmt0` | +23.12 | [+14.11, +32.14] | [+7.38, +38.87] | +7.125 | 0.00205 | 0.01231 | Yes | 5/0/0 |
| `complex_rot - tmt0_multiscale` | −2.34 | [−4.16, −0.53] | [−5.35, +0.67] | -3.586 | 0.02305 | 0.11525 | No | 0/4/1 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +3.91 | [−4.30, +12.11] | [−8.84, +16.65] | +1.322 | 0.25664 | 1.00000 | No | 3/2/0 |
| `complex_rotx3+swa - tmt0_multiscalex3+swa` | −2.50 | [−8.13, +3.13] | [−10.53, +5.53] | -1.233 | 0.28522 | 1.00000 | No | 2/3/0 |
| `complex_rotx3+swa - tmt0x3+swa` | +1.41 | [−4.67, +7.48] | [−6.24, +9.05] | +0.643 | 0.55531 | 1.00000 | No | 3/1/1 |
| `complex_rotx3+swa - complex_rot` | +0.78 | [−8.47, +10.03] | [−8.47, +10.03] | +0.234 | 0.82618 | 1.00000 | No | 3/2/0 |

### Beyond-window recall @80 (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscale - tmt0` | +22.19 | [+13.25, +31.12] | [+5.88, +38.49] | +6.896 | 0.00232 | 0.01623 | Yes | 5/0/0 |
| `tmt0x3+swa - tmt0` | +16.41 | [+9.18, +23.63] | [+3.78, +29.03] | +6.303 | 0.00324 | 0.01943 | Yes | 5/0/0 |
| `complex_rot - tmt0_multiscale` | −7.03 | [−12.56, −1.50] | [−16.20, +2.14] | -3.530 | 0.02423 | 0.12114 | No | 0/5/0 |
| `complex_rotx3+swa - tmt0_multiscalex3+swa` | −3.12 | [−7.12, +0.87] | [−9.34, +3.09] | -2.169 | 0.09588 | 0.38354 | No | 0/5/0 |
| `complex_rotx3+swa - complex_rot` | +4.53 | [−2.90, +11.96] | [−6.07, +15.13] | +1.693 | 0.16576 | 0.49727 | No | 3/1/1 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +6.41 | [−5.38, +18.20] | [−8.44, +21.25] | +1.509 | 0.20587 | 0.49727 | No | 3/2/0 |
| `complex_rotx3+swa - tmt0x3+swa` | +3.28 | [−8.69, +15.25] | [−8.69, +15.25] | +0.761 | 0.48892 | 0.49727 | No | 2/3/0 |

### Mean beyond-window recall (@48, @80) (pp): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - tmt0` | +18.28 | [+13.10, +23.46] | [+8.82, +27.74] | +9.793 | 0.00061 | 0.00427 | Yes | 5/0/0 |
| `tmt0_multiscale - tmt0` | +22.66 | [+15.82, +29.49] | [+10.72, +34.60] | +9.205 | 0.00077 | 0.00464 | Yes | 5/0/0 |
| `complex_rot - tmt0_multiscale` | −4.69 | [−8.24, −1.14] | [−10.57, +1.20] | -3.669 | 0.02142 | 0.10710 | No | 0/5/0 |
| `complex_rotx3+swa - tmt0_multiscalex3+swa` | −2.81 | [−6.91, +1.28] | [−9.17, +3.55] | -1.908 | 0.12904 | 0.51617 | No | 1/4/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +5.16 | [−4.16, +14.48] | [−8.14, +18.45] | +1.536 | 0.19931 | 0.59793 | No | 3/1/1 |
| `complex_rotx3+swa - complex_rot` | +2.66 | [−4.92, +10.23] | [−6.88, +12.19] | +0.974 | 0.38520 | 0.77040 | No | 3/2/0 |
| `complex_rotx3+swa - tmt0x3+swa` | +2.34 | [−6.11, +10.79] | [−6.11, +10.79] | +0.770 | 0.48419 | 0.77040 | No | 3/2/0 |

### Streaming prose BPB (lower better): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (BPB) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `complex_rot - tmt0_multiscale` | −0.176 | [−0.284, −0.068] | [−0.373, +0.021] | -4.533 | 0.01055 | 0.07385 | No | 0/5/0 |
| `tmt0_multiscale - tmt0` | +0.230 | [+0.086, +0.373] | [−0.021, +0.480] | +4.450 | 0.01125 | 0.07385 | No | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +0.093 | [+0.029, +0.158] | [−0.013, +0.200] | +4.044 | 0.01555 | 0.07777 | No | 5/0/0 |
| `complex_rotx3+swa - tmt0_multiscalex3+swa` | −0.055 | [−0.102, −0.008] | [−0.128, +0.018] | -3.233 | 0.03188 | 0.12751 | No | 0/5/0 |
| `complex_rotx3+swa - tmt0x3+swa` | +0.039 | [+0.003, +0.074] | [−0.012, +0.089] | +3.051 | 0.03798 | 0.12751 | No | 5/0/0 |
| `complex_rotx3+swa - complex_rot` | +0.019 | [−0.003, +0.041] | [−0.009, +0.047] | +2.416 | 0.07308 | 0.14615 | No | 5/0/0 |
| `tmt0x3+swa - tmt0` | +0.034 | [−0.051, +0.118] | [−0.051, +0.118] | +1.100 | 0.33293 | 0.33293 | No | 4/1/0 |

### Training throughput (tok/s): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `complex_rot - tmt0_multiscale` | +1,097.4 | [+985.6, +1,209.1] | [+893.4, +1,301.4] | +27.262 | 0.00001 | 0.00008 | Yes | 5/0/0 |
| `complex_rotx3+swa - tmt0_multiscalex3+swa` | +711.6 | [+632.0, +791.2] | [+572.5, +850.6] | +24.823 | 0.00002 | 0.00009 | Yes | 5/0/0 |
| `complex_rotx3+swa - tmt0x3+swa` | +843.1 | [+642.1, +1,044.1] | [+509.8, +1,176.4] | +11.646 | 0.00031 | 0.00155 | Yes | 5/0/0 |
| `complex_rotx3+swa - complex_rot` | +66.3 | [+1.9, +130.6] | [−33.7, +166.3] | +2.859 | 0.04597 | 0.18390 | No | 4/1/0 |
| `tmt0x3+swa - tmt0` | +180.6 | [−0.5, +361.7] | [−77.8, +439.0] | +2.768 | 0.05043 | 0.18390 | No | 4/1/0 |
| `tmt0_multiscale - tmt0` | −140.0 | [−293.6, +13.7] | [−333.4, +53.5] | -2.529 | 0.06474 | 0.18390 | No | 0/5/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +131.5 | [−121.8, +384.8] | [−121.8, +384.8] | +1.442 | 0.22281 | 0.22281 | No | 4/1/0 |

### Streaming eval throughput (tok/s): paired Student-t (df=4) with Holm over 7 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `complex_rot - tmt0_multiscale` | −295.3 | [−362.3, −228.2] | [−417.6, −172.9] | -12.227 | 0.00026 | 0.00180 | Yes | 0/5/0 |
| `complex_rotx3+swa - tmt0_multiscalex3+swa` | −166.5 | [−208.9, −124.1] | [−240.6, −92.4] | -10.901 | 0.00040 | 0.00241 | Yes | 0/5/0 |
| `complex_rotx3+swa - tmt0x3+swa` | −73.1 | [−115.0, −31.1] | [−142.6, −3.5] | -4.837 | 0.00842 | 0.04209 | Yes | 0/5/0 |
| `tmt0_multiscale - tmt0` | +135.6 | [+46.5, +224.7] | [−2.8, +274.0] | +4.226 | 0.01341 | 0.05364 | No | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +93.4 | [+21.6, +165.3] | [−9.1, +195.9] | +3.610 | 0.02256 | 0.06767 | No | 5/0/0 |
| `tmt0x3+swa - tmt0` | −157.2 | [−279.2, −35.1] | [−310.8, −3.5] | -3.575 | 0.02328 | 0.06767 | No | 0/5/0 |
| `complex_rotx3+swa - complex_rot` | −70.5 | [−129.0, −12.1] | [−129.0, −12.1] | -3.353 | 0.02849 | 0.06767 | No | 0/5/0 |

### Per-seed

| Seed | Arm | @16 | @48 | @80 | BPB | train tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 26201 | `tmt0` | 26.56% | 26.56% | 25.78% | 0.308 | 3,040 |
| 26201 | `tmt0_multiscale` | 46.88% | 47.66% | 59.38% | 0.490 | 2,866 |
| 26201 | `tmt0x3+swa` | 100.00% | 48.44% | 34.38% | 0.372 | 3,217 |
| 26201 | `tmt0_multiscalex3+swa` | 91.41% | 55.47% | 54.69% | 0.433 | 3,440 |
| 26201 | `complex_rotx3+swa` | 59.38% | 54.69% | 53.91% | 0.408 | 4,125 |
| 26201 | `complex_rot` | 43.75% | 45.31% | 48.44% | 0.406 | 4,036 |
| 26212 | `tmt0` | 21.88% | 28.12% | 26.56% | 0.312 | 3,152 |
| 26212 | `tmt0_multiscale` | 47.66% | 42.97% | 46.09% | 0.545 | 3,139 |
| 26212 | `tmt0x3+swa` | 80.47% | 46.88% | 50.00% | 0.381 | 3,485 |
| 26212 | `tmt0_multiscalex3+swa` | 50.78% | 45.31% | 47.66% | 0.461 | 3,289 |
| 26212 | `complex_rotx3+swa` | 96.88% | 40.62% | 46.88% | 0.396 | 4,082 |
| 26212 | `complex_rot` | 50.00% | 39.84% | 36.72% | 0.375 | 4,093 |
| 26223 | `tmt0` | 30.47% | 25.00% | 24.22% | 0.312 | 2,958 |
| 26223 | `tmt0_multiscale` | 55.47% | 53.12% | 42.97% | 0.697 | 2,890 |
| 26223 | `tmt0x3+swa` | 100.00% | 39.06% | 37.50% | 0.318 | 3,128 |
| 26223 | `tmt0_multiscalex3+swa` | 52.34% | 53.12% | 49.22% | 0.502 | 3,447 |
| 26223 | `complex_rotx3+swa` | 65.62% | 43.75% | 42.19% | 0.388 | 4,076 |
| 26223 | `complex_rot` | 57.03% | 53.12% | 42.19% | 0.383 | 4,032 |
| 26234 | `tmt0` | 27.34% | 21.09% | 27.34% | 0.319 | 3,049 |
| 26234 | `tmt0_multiscale` | 53.12% | 53.91% | 51.56% | 0.592 | 2,940 |
| 26234 | `tmt0x3+swa` | 99.22% | 48.44% | 47.66% | 0.420 | 3,323 |
| 26234 | `tmt0_multiscalex3+swa` | 56.25% | 47.66% | 50.78% | 0.477 | 3,395 |
| 26234 | `complex_rotx3+swa` | 55.47% | 48.44% | 44.53% | 0.427 | 4,091 |
| 26234 | `complex_rot` | 50.00% | 51.56% | 47.66% | 0.407 | 4,003 |
| 26245 | `tmt0` | 39.06% | 34.38% | 36.72% | 0.419 | 3,165 |
| 26245 | `tmt0_multiscale` | 53.12% | 53.12% | 51.56% | 0.491 | 2,830 |
| 26245 | `tmt0x3+swa` | 92.19% | 53.12% | 53.12% | 0.346 | 3,114 |
| 26245 | `tmt0_multiscalex3+swa` | 75.78% | 53.91% | 52.34% | 0.432 | 3,354 |
| 26245 | `complex_rotx3+swa` | 55.47% | 55.47% | 51.56% | 0.412 | 4,110 |
| 26245 | `complex_rot` | 37.50% | 49.22% | 41.41% | 0.365 | 3,987 |


---

## Honest Trade-Offs, Nulls & Limitations

1. **The headline hypothesis is not confirmed.** Replacing the diagonal multi-timescale decay with `I#10` rotation did not significantly improve beyond-window recall (`−2.5 / −3.1 pp`, Holm `p = 1.000 / 0.384`) or in-window recall (`+1.25 pp`, `p_holm = 0.93`) at matched parameters. The CIs are wide (`n = 5`; e.g. `@80`: `[−7.1, +0.9] pp` unadjusted), so a rotation effect of a few points in either direction is not excluded, but there is no evidence of the large gain a "solves the wall" claim would need.
2. **No arm solves the wall.** Beyond-window recall saturates at `~50%` (`2×` chance) for every arm with a long-memory state, while `tmt0x3+swa` alone reaches `94%` in-window. A 4-pair associative store in a diagonal/rotational linear state (no key-value outer-product memory) apparently caps recall at a lossy age-coded partial solution; closing the gap likely needs a state with real binding capacity (e.g. the `gdn` delta-rule memory from Wave 25) rather than a different decay/rotation schedule. We did not test that combination.
3. **Recall–BPB and in-window costs of long memory.** Multi-timescale stacks cost prose BPB (`0.461` hybrid / `0.563` pure vs `0.367` / `0.334` narrow, raw `p = 0.016` / `0.011`, Holm `0.078` / `0.074`: directionally consistent, not Holm-significant at `n = 5`) and destabilise the attention circuit (in-window SD `17–18 pp` vs `8 pp`). `complex_rot` stacks have the best BPB among the long-memory arms (`0.387` pure, `0.406` hybrid), but not significantly so after Holm.
4. **Unequal tuning budget.** The shared training recipe (`lr`, updates, curriculum, queries) was selected on mean dev performance of all arms (R1–R3a), but `theta_max` and the input-normalization toggle were swept only for the complex arm (`7` variants on `3` seeds). Baselines had no analogous knob; the complex arm's held-out performance is therefore if anything optimistic relative to the baselines, and it still did not win. The held-out complex hybrid (`66.6 / 48.6 / 47.8`) is also below its dev numbers (`81.8 / 55.0 / 52.1`) — a selection-effect shrinkage consistent with `n = 3` dev tuning.
5. **Rotation speed is a real hyperparameter.** At the `I#10` default (`theta_max = π/2`) the complex hybrid sits at chance beyond the window after `500` updates (`24.0%`), and only reaches `35–41%` after `800` updates; a 5× slower ceiling (`0.3`) doubled beyond-window recall at the same budget. Any future `I#10` transfer should treat `theta_max` as tunable.
6. **Learned half-life spectra drift away from their init.** All arms collapse the shortest channels below `1` token (`min H = 0.34–0.72`) and stretch a few channels far past `96` (`tmt0_multiscale` mean `max = 1,440`, i.e. effectively non-decaying channels; `complex_rotx3+swa` `152`), while the median shrinks (`9.8 → 5.9–8.0`). The drift is not confined to one depth: per-layer mean medians/maxima (held-out) are `5.7–6.6 / 148–185` for `tmt0_multiscalex3+swa`, `6.0–6.6 / 109–149` for `complex_rotx3+swa` and `7.0–9.1 / 813–1,344` for pure `tmt0_multiscale`; per-layer quantiles are in the JSON artifacts (`halflives_final.layers`).
7. **Scale and task.** `~42K` parameters, `800` updates, synthetic prose and 4-pair single-token-value recall (`chance = 25%`), `n = 5` held-out seeds, `128` probes per span per seed. The recall protocol does not test multi-hop or parametric continual learning (covered in Wave 25).
8. **Throughput caveats.** Training throughput measures batched BPTT with a dense `(pairs, T, T)` decay kernel (half the size of the diagonal kernel for complex arms); streaming-eval throughput is the python step loop. Neither is a fused-kernel benchmark, and both include shared-host load. Complex arms train `1.2–1.4×` faster and stream `1.3–1.9×` slower than their diagonal counterparts.

---

## Reproduce

All commands run from the repository root in the Host R WSL1 CPU environment (`TMPDIR=/var/tmp`; no `/tmp`, no `sudo`).

```bash
# frozen code
git checkout 169c5c0

# dev (seeds 11 22 33) at the frozen defaults, then the single held-out attempt
bash scripts/w26_run.sh dev runs/dev_final_169c5c0.json --workers 3
bash scripts/w26_run.sh held_out runs/held_out_w26_169c5c0.json --workers 5     # takes an O_EXCL lock; a second attempt is refused

# tables (generates every table in this document from the JSON artifacts)
PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/w26_report.py runs/held_out_w26_169c5c0.json --per-seed

# dev tuning rounds (examples)
bash scripts/w26_run.sh dev runs/dev_r3v_th03.json --workers 3 --lr 5e-3 --updates 500 --curriculum-frac 0.4 --arms complex_rotx3+swa --theta-max 0.3

# full test suite
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```

Tests added: `test/model/test_complex_rot.py` (registry/fresh import in six import orders, log-spaced `[1, 96]` half-lives, input-dependent phase, **exact `0.0` future-token causality for step-by-step and vectorized paths on all six arms**, vectorized-vs-step parity, snapshot/restore/checkpoint round-trip, runtime-state validation, online training gradients, BPTT gradients to decay/phase/gate parameters) and `test/runtime/test_w26_benchmark.py` (seed cohorts, `O_EXCL` single-attempt lock, stubbed end-to-end held-out lifecycle, Holm/chance families, `<= 3%` parameter parity with estimator == actual count, exact span placement, probe balance and determinism, half-life quantiles, tiny end-to-end dev run).

---

## Frozen Artifacts & SHA-256 Digests

- **Freeze commit SHA:** `169c5c0` (full: see `git rev-parse 169c5c0`; the final report records the full SHA).
- **Post-freeze code/test diff:** `git diff --binary 169c5c0..HEAD -- src/ test/` is **`0` bytes**. After the freeze only `scripts/w26_report.py` (table-separator typo), `.gitattributes` (`*.sh text eol=lf`) and this document changed.
- **Digest convention:** source/test/script digests are LF-normalized git-blob SHA-256s: `git show 169c5c0:<path> | sha256sum`. `runs/` artifacts are gitignored byte files hashed as stored on disk.

| File / Artifact | SHA-256 Digest |
| --- | --- |
| `src/tmt/model/blocks.py` | `e5db0909675af21d659ff616d926fa0e9a4c98144546dde4a2ef8dc69ce143f4` |
| `src/tmt/model/complex_rot.py` | `add4ea35288c0b29eea0a1c5e5af162acc75ec887be611ac42a97fbd166f8e7a` |
| `src/tmt/runtime/i48_benchmark.py` | `fcc1546a6839f9ff9141b90f46af444c621fad8c627afb903bf2c9f73dafafb3` |
| `src/tmt/runtime/w26_benchmark.py` | `a79f296aebc44a0a0b7c856076acae454b69026dd1339bc01c9e9dd4062f7cdd` |
| `test/model/test_complex_rot.py` | `435d5d6568512bc42202d3220e5b4a0cf5887df82e88e305b29bd5d10d0398c3` |
| `test/runtime/test_w26_benchmark.py` | `3ca40c2e77b47540fbc02962103810f8535d77d1a24a4fffdf2878475f642ddd` |
| `scripts/w26_run.sh` | `7f05958a3cae6a15f7b4eb7602e1b95e17704c6239a5608251f705dc72ec81a8` |
| `scripts/w26_digests.sh` | `a7cf089740a8d62ea6e49b23fd5e03ba38f53356d4dd87fefbb3342e7e78bda4` |
| `scripts/w26_report.py` *(at freeze)* | `d57f04c2012d83839e4e40b9c3ef22a3baac3a5c7db3ddf80290a925a7717c8a` |
| `scripts/w26_report.py` *(post-freeze separator fix, `06a40f2`)* | `b5c643a7a401b298612323a6aa97d9efc6f2aff4f6d72796812e3d24353abb03` |
| `.gitattributes` *(post-freeze, `06a40f2`)* | `1d5d71dcc6ccd28ab46a335349ecc74742ca4b81f4fcad212f8d134f70f1f13e` |
| `runs/held_out_w26_169c5c0.json` *(gitignored)* | `4f51278b2d7ed10f851f13d32e088f377ffd28fcb4cf090a930fa26af3cd2cdb` |
| `runs/dev_final_169c5c0.json` *(gitignored)* | `86d3ff71310e341f04ccf7d8fa79ab81a4dc5ae9055c97c7b962eaa16de5a1dc` |
| `runs/dev_r1_lr5e-3_u300.json` *(gitignored)* | `ea7ab7979c25426a0f333b29a9844a85c1ea8052da3f43f8443c64bbf40d3d5f` |
| `runs/dev_r2a_lr8e-3_u500_c04.json` *(gitignored)* | `1f3e5ba34362b29b24d3244671fef7dae152cc95308a3527dcbbaa2c5a93f40e` |
| `runs/dev_r2b_lr5e-3_u500_c04.json` *(gitignored)* | `510fcbc484a8ae128248e26e7bee47100a564c828f85cb6d26e17a24eee020ca` |
| `runs/dev_r3a_u800_q4.json` *(gitignored)* | `18f66722b437070ecad015fff0bfd6baf8061fbbef4cbd3bdbecec7e09c7b0c1` |
| `runs/dev_r3v_th0.1.json` *(gitignored)* | `dc11251b6a76734077a7a4926ed7f6d5efb23245af2c0d8fae5a3e99d7ea162e` |
| `runs/dev_r3v_th0.2.json` *(gitignored)* | `ab543ec20b9d24a5f612c0fb607e60ce98289c810420ed892023d15fe9a8780a` |
| `runs/dev_r3v_th03.json` *(gitignored)* | `0fa551b255f30e64da41c768b2d1785733f0a0c53927319f870edc7b3e581777` |
| `runs/dev_r3v_th0.6.json` *(gitignored)* | `12b2da7bee4ae512508e6777562dc3ccf4e904065322738a7dbea7b9d50d5f56` |
| `runs/dev_r3v_nonorm.json` *(gitignored)* | `875e50b80e40a2498c0e5162bf7b98cb1af23729998ed82c9d261bf977922409` |
| `runs/dev_r3v_nonorm_th03.json` *(gitignored)* | `f9f614424c5e75b563c937d836b991e775afcfdee54525722bc152b5e29a80a1` |
