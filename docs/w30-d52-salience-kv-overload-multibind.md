# Wave 30 (`D#52` / `I#48`): Salience-KV Capacity Overload, Multi-Binding Definitions and In-Place Key Revision

## Executive Summary

Wave 29's `salience_kv` bank (`M = 16` slots) reached `99.7%` beyond-window recall, but only with `K = 4` definitions (`K ≪ M`). Wave 30 asks what happens when `K` approaches and exceeds `M`, and whether a content-addressed **in-place overwrite** (`salience_kv_overwrite`, zero extra parameters) helps when a definition is *revised*. Four parameter-matched arms (spread `0.24%`) were trained to identical budgets (`800` updates × `8` episodes + `8` prose docs, `lr 8e-3`) and evaluated **once** on fresh held-out seeds `(27901, 27912, 27923, 27934, 27945)` (`n = 5`, paired Student-*t* `df = 4`, Holm over `m = 6` contrasts per metric). Chance is `25%`.

**Preregistered verdict for `overwrite_wins`: NO.** Four of six clauses pass (beats dense SWA and stride, no collateral damage, no capacity regression, prose BPB not collapsed), but the two clauses that compare against `salience_kv` fail after Holm correction: latest-value recall `+19.8 pp` (`5/0/0` seeds, raw `p = 0.067`, `p_holm = 0.134`) and obsolete-value intrusion `−14.3 pp` (`0/5/0`, raw `p = 0.023`, `p_holm = 0.091`). The direction is the same on every seed, but with `n = 5`, `m = 6` and a `salience_kv` arm that failed to train on one seed (`SD 21–24 pp`) the margin is not statistically established.

1. **Capacity (beyond-window recall, `@48/80/128`, `M = 16`).** `salience_kv`: `88.0 / 85.4 / 77.9 / 67.2%` at `K = 4 / 8 / 16 / 24` (all four classed `degraded`, `60–90%`); `salience_kv_overwrite`: `99.0 / 97.0 / 90.8 / 76.1%` (`holds` through `K = M = 16`, `degraded` at `K = 24 > M`); dense SWA `48.6 / 44.8 / 36.5 / 34.1%`; stride control `46.0 / 41.0 / 37.0 / 34.3%`. The overwrite arm beats both dense and stride at every `K` with `p_holm ≤ 0.0006`; `salience_kv` beats them with Holm significance only at `K = 4` (`p_holm = 0.040`; `K = 8`: `0.052`, `K = 16`: `0.077`, `K = 24`: `0.079`) because of the failed seed.
2. **Saturation and overload.** Recall degrades smoothly with `K` (not a cliff at `K = M`): for the overwrite arm `99.0 → 97.0 → 90.8 → 76.1%`. At `K = 24 > M = 16` the overwrite arm sits at `102%` of the bank-only capacity reference (`75%`) and `salience_kv` at `90%` of it; the reference is **not a hard ceiling** (the TMT0 trunk and the 2-tap key add recall) — dev already showed `K = 24` above `75%`. Recall *within* the window (`@16`) is `100.0%` at every `K` for the overwrite arm and `86–91%` for `salience_kv` (again pulled down by the failed seed).
3. **Revision (K = 8, 4 symbols re-defined).** Latest-value recall beyond the window: overwrite `95.3 ± 6.7%`, `salience_kv` `75.5 ± 23.8%`, dense `37.1%`, stride `35.1%`; obsolete-value intrusion: `1.8 ± 2.4%` vs `16.1 ± 11.1%` vs `32.3%` / `31.6%`. The overwrite arm beats dense and stride on both (`p_holm ≤ 0.0003`). The mechanism is visible in the bank: the latest value token is present `92.4%` of the time and the obsolete one only `6.6%` (clean overwrite `86.1%`), versus `68.0%` / `69.0%` (`7.2%` clean) for `salience_kv`, which keeps both definitions in separate slots and still answers with the latest value `75.5%` of the time — it recovers recency from the multi-scale TMT0 trunk rather than from the bank.
4. **Collateral damage: none detected.** Unrevised-symbol recall beyond the window: overwrite `96.4%` vs `salience_kv` `82.7%` (`+13.7 pp`, `p_holm = 0.16`); prose BPB `0.491` vs `0.506` (`salience_kv`) and `0.537` (dense; `−0.046`, `p_holm = 0.038`).
5. **Throughput losses (reported, not gating).** Training `1,765 ± 432` tok/s for the overwrite arm vs `2,068 ± 240` (`salience_kv`, `−302`, `0/5/0`, raw `p = 0.040`, `p_holm = 0.20`) and `2,077 ± 253` (dense); streaming eval (the Wave 29 `40–45%` overhead path) `132 ± 64` vs `143 ± 59` (`salience_kv`) vs `207 ± 111` (dense) tok/s; batched probe forward `7,669 ± 1,691` vs `8,571 ± 614` vs `9,234 ± 869`. The per-step overwrite scan costs `~15%` training and `~10%` probe throughput relative to `salience_kv`, and the bank arms are `~30–36%` slower than dense SWA in streaming eval; none of these differences is Holm-significant at `n = 5` on this shared, load-varying host.
6. **Clean instrumentation.** `bank hit` is now reported with accuracy conditional on hit and on miss. For `salience_kv` at `K = 4`, `@48`: value token in bank `84.8%`, accuracy given hit `88.4%`, given miss `43.0%` (above `25%` chance: a non-bank route, as Wave 29 suspected). For the overwrite arm: `99.8%`, `100.0%`, and given miss `1/1 (100%, only 1 miss in 640 probes — too little evidence to establish bank-only vs non-bank route)`. (The frozen report script averaged that single `1/1` miss with four zero-miss seeds scored as `0%` and printed `20.0%`; that figure was an artefact and is withdrawn.) The `99.8%` figure measures bank availability (the queried value token is present in the bank at the answer position), not which retrieval route (the bank, the local window, the 2-tap key or the TMT0 trunk) actually solved the query, so it does not show that the overwrite arm is bank-only; its miss-conditional accuracy is not informative at `K = 4`, `@48`.

### Caveats (read before citing)

- **Training is bimodal on this task.** `salience_kv` failed to leave the `~50%` plateau on seed `27901` (`K = 4`: `49.5%`) and trained on the other four seeds (`94.5–99.7%`); the overwrite arm trained on all five (`95.6–100%`). The `salience_kv` standard deviations (`20–30 pp`) and the missing Holm significance of the `salience_kv − baseline` and `overwrite − salience_kv` contrasts come from that single seed. The result is therefore partly a statement about *reliability of optimisation* (overwrite arm `5/5`, `salience_kv` `4/5`, `lr` and budget chosen on three dev seeds), not only about representational capacity. Dev saw the opposite pattern at `lr 5e-3` (salience trains on 1/3 seeds), so optimisation fragility of this task family is real for both bank arms.
- **Dense and stride baselines never learn the recall task at this budget.** They reach only `~50%` even at `@16` (`52.8%` dense, `48.3%` stride at `K = 4`), the same level as Wave 29's dense arm (`@16 = 53.1%`) — so this is consistent with earlier waves, but it means the `+40–55 pp` contrasts against dense/stride compare a trained bank model with models that never acquired associative recall in `800` updates (their `~45–50%` is the 4-choice prior plus partial trunk information, not a capacity limit measured). `lr 8e-3` and the training mix were calibrated on the two bank arms only; a dev-seed sensitivity check at `lr 5e-3` (below, not part of the held-out statistics) gives the same dense/stride numbers, so `lr` does not explain it. Whether a much longer budget would let dense SWA learn in-window recall was not tested.
- **Code-like distractors were dropped.** The task brief asked for prose/code distractor spans; code snippets (even at a `15%` share) made the task unlearnable for the salience arm at this budget on dev (`K = 4`: `57–64%` vs `99.7%` with prose only; see the dev table in the preregistration). The frozen benchmark uses prose distractors only, so "distracting code spans" remains untested.
- **`τ = 0.95` is a high threshold.** `τ ≤ 0.80` never trained on dev; the winning rule only works at `τ ≥ 0.9`, and the address is `k_prev_proj` of the previous-token key component (task-agnostic but tied to the 2-tap key), so this does not show that arbitrary content addresses can be overwritten.
- **Wall-clock `4,264.7 s` (71.1 min) with `4` workers**, above the `~20–35 min` target: the `800`-update budget was needed for the bank arms to train reliably (`500` updates trained 1 of 6 dev runs), and Host R was shared with other jobs (all tok/s are load-dependent; within-seed arm ratios are comparable but noisy — SDs up to `430 tok/s`).
- `n = 5` seeds, `df = 4`; Holm is applied within each metric over `m = 6` contrasts and not across metrics; the per-cell recalls have `128` probes per `(K, span)` cell per seed.
- Hardware/software: Host R WSL1 Ubuntu CPU, MLX CPU; absolute numbers are not comparable to other hosts.

## Protocol as executed

- Freeze commit `844e2af510905cf58ab5ba51875ba163158d0914` (`src/ test/ scripts/ prereg` diff from freeze to the report commit is `0 B`; full `pytest -q` at freeze: **320 passed, 0 failed, 0 skipped**). Held-out run on the freeze commit (`runs/held_out_w30_d52_kv_overload.json`, wall `4,264.7 s`, `4` workers `nice 10`, `O_EXCL` lock `runs/held_out_w30_d52_kv_overload.lock` consumed; exact-cohort and all-arms guards enforced; one execution, no restart).
- LF-normalised git-blob SHA-256 at the freeze commit (`scripts/w30_digests.sh 844e2af`) and the on-disk artifact/lock digests:

```
12650f619d12d9752246622cda7649d6c77a0e33206516bf1727a5a087a30f6c  src/tmt/model/salience_kv_v2.py
958baeef6e2fb0193413e1733b36c93ae20e34d0368a1be8ca31c2d32e6f9d0c  src/tmt/runtime/w30_kv_overload_benchmark.py
cc5c53f2486ce25c9863968a1054817329906c89b1201f26be18385ddb274059  test/model/test_salience_kv_v2.py
9a48023e9e463993fa2b79395e6cf7516e1d4ec4a5e15c4c88fb43ba07de465e  test/runtime/test_w30_kv_overload.py
36e396a54c1a89146a35b3fa01480dc1f828721082ad15551fa1d2994659bf8e  scripts/w30_kv_overload_run.py
87bc49b817b8669a2ea0522602eede149540f6403e012c3eff5bd872e4fbe921  scripts/w30_digests.sh
6f75ccaf436271fce788df8148e17deb56dd0517bc7071f5a1005fc4dcd70337  scripts/w30_report.py
67f1ba6cb399b61cc6c784a058e179ba0bf1d2c26f6b12df3cc7cede25a385fe  docs/w30-d52-salience-kv-overload-multibind-prereg.md
ab628e285f6d2fb11acbab38ce60f58d30baaa96cbe2529b20bb2a09cd495fe7  runs/held_out_w30_d52_kv_overload.json
e019015036729fe4031f92557696a6e66e842435737c49cd901f39cb88924bb7  runs/held_out_w30_d52_kv_overload.lock
```

- Design, dev calibration (including every failed setting), statistics and the verdict rules are in `docs/w30-d52-salience-kv-overload-multibind-prereg.md` (committed before the run). Frozen settings: `lr 8e-3`, `800 × 8`, `τ = 0.95`, prose distractors, `K` curriculum, `25%` revision episodes, `128` probes per cell.
- Wave 26/28/29 files are untouched; Wave 30 is additive (`salience_kv_v2.py`, `w30_kv_overload_benchmark.py`, tests, scripts, docs).

## Results

Tables below are generated verbatim by `scripts/w30_report.py runs/held_out_w30_d52_kv_overload.json --per-seed`.

#### Parameter parity

| Arm | Block stack | dim | Params | Delta vs min |
| --- | --- | ---: | ---: | ---: |
| `tmt0_multiscalex3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.00% |
| `tmt0_multiscalex3+swa+stride_kv` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,609 | +0.15% |
| `tmt0_multiscalex3+swa+salience_kv` | tmt0 + tmt0 + tmt0 + salience_kv | 48 | 42,646 | +0.24% |
| `tmt0_multiscalex3+swa+salience_kv_overwrite` | tmt0 + tmt0 + tmt0 + salience_kv_ow | 48 | 42,646 | +0.24% |

Parameter spread: **0.24%**; seeds [27901, 27912, 27923, 27934, 27945]; wall 4264.7s; workers 4; overwrite threshold `τ = 0.950`; updates 800; lr 0.008; Holm family size m = 6.

#### Aggregate 4-choice recall by `K` and span (mean ± SD over seeds; chance 25%)

| Arm | K | @16 | @48 | @80 | @128 | beyond | in-window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swa` | 4 | 52.8 ± 5.8% | 51.1 ± 5.0% | 49.2 ± 2.8% | 45.6 ± 4.8% | 48.6 ± 2.7% | 52.8 ± 5.8% |
| `swa` | 8 | 44.1 ± 2.7% | 43.9 ± 5.2% | 47.5 ± 6.0% | 43.1 ± 4.7% | 44.8 ± 3.2% | 44.1 ± 2.7% |
| `swa` | 16 | 38.9 ± 6.4% | 35.0 ± 5.5% | 34.2 ± 4.9% | 40.2 ± 1.9% | 36.5 ± 3.1% | 38.9 ± 6.4% |
| `swa` | 24 | 31.6 ± 6.3% | 33.1 ± 4.4% | 34.2 ± 1.5% | 35.0 ± 5.5% | 34.1 ± 2.2% | 31.6 ± 6.3% |
| `swa+stride_kv` | 4 | 48.3 ± 4.6% | 49.1 ± 1.9% | 48.3 ± 4.5% | 40.8 ± 5.8% | 46.0 ± 3.3% | 48.3 ± 4.6% |
| `swa+stride_kv` | 8 | 43.0 ± 4.4% | 40.0 ± 8.3% | 42.8 ± 3.2% | 40.3 ± 1.8% | 41.0 ± 3.2% | 43.0 ± 4.4% |
| `swa+stride_kv` | 16 | 39.1 ± 7.6% | 35.3 ± 4.7% | 36.2 ± 2.7% | 39.4 ± 1.3% | 37.0 ± 2.0% | 39.1 ± 7.6% |
| `swa+stride_kv` | 24 | 33.1 ± 2.3% | 32.8 ± 2.8% | 33.9 ± 6.4% | 36.1 ± 2.8% | 34.3 ± 2.1% | 33.1 ± 2.3% |
| `swa+salience_kv` | 4 | 90.6 ± 20.1% | 89.5 ± 19.5% | 88.9 ± 19.7% | 85.5 ± 25.8% | 88.0 ± 21.6% | 90.6 ± 20.1% |
| `swa+salience_kv` | 8 | 88.8 ± 24.3% | 85.0 ± 22.6% | 85.5 ± 25.4% | 85.8 ± 23.2% | 85.4 ± 23.7% | 88.8 ± 24.3% |
| `swa+salience_kv` | 16 | 86.4 ± 30.4% | 79.2 ± 26.1% | 77.7 ± 24.1% | 76.9 ± 23.4% | 77.9 ± 24.5% | 86.4 ± 30.4% |
| `swa+salience_kv` | 24 | 87.2 ± 28.6% | 69.4 ± 21.1% | 65.8 ± 22.5% | 66.6 ± 19.0% | 67.2 ± 20.8% | 87.2 ± 28.6% |
| `swa+salience_kv_overwrite` | 4 | 100.0 ± 0.0% | 100.0 ± 0.0% | 98.9 ± 2.4% | 98.1 ± 3.3% | 99.0 ± 1.9% | 100.0 ± 0.0% |
| `swa+salience_kv_overwrite` | 8 | 100.0 ± 0.0% | 98.4 ± 2.6% | 96.4 ± 5.5% | 96.2 ± 6.8% | 97.0 ± 5.0% | 100.0 ± 0.0% |
| `swa+salience_kv_overwrite` | 16 | 100.0 ± 0.0% | 92.0 ± 7.6% | 90.9 ± 6.1% | 89.5 ± 5.2% | 90.8 ± 6.1% | 100.0 ± 0.0% |
| `swa+salience_kv_overwrite` | 24 | 100.0 ± 0.0% | 79.2 ± 4.8% | 76.6 ± 1.7% | 72.7 ± 5.6% | 76.1 ± 2.0% | 100.0 ± 0.0% |

#### Revision (K = 8, R = 4 re-defined): latest-value recall vs obsolete-value intrusion (chance 25% each)

| Arm | latest @16 | latest @48 | latest @80 | latest @128 | latest beyond | obsolete beyond | unrevised beyond |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swa` | 31.9 ± 3.8% | 35.3 ± 3.5% | 37.3 ± 4.3% | 38.6 ± 4.4% | 37.1 ± 3.6% | 32.3 ± 2.6% | 41.2 ± 1.9% |
| `swa+stride_kv` | 32.3 ± 5.0% | 36.4 ± 3.6% | 32.3 ± 6.3% | 36.4 ± 4.3% | 35.1 ± 3.8% | 31.6 ± 2.3% | 39.1 ± 2.2% |
| `swa+salience_kv` | 83.1 ± 33.5% | 74.5 ± 22.4% | 76.7 ± 23.8% | 75.2 ± 26.0% | 75.5 ± 23.8% | 16.1 ± 11.1% | 82.7 ± 22.8% |
| `swa+salience_kv_overwrite` | 99.4 ± 1.0% | 95.6 ± 5.2% | 94.8 ± 8.7% | 95.5 ± 6.4% | 95.3 ± 6.7% | 1.8 ± 2.4% | 96.4 ± 6.0% |

#### Throughput and BPB (mean ± SD)

| Arm | Prose BPB | Train tok/s | Streaming eval tok/s | Batched probe tok/s |
| --- | ---: | ---: | ---: | ---: |
| `swa` | 0.537 ± 0.011 | 2,077 ± 253 | 207 ± 111 | 9,234 ± 869 |
| `swa+stride_kv` | 0.477 ± 0.062 | 2,025 ± 228 | 152 ± 55 | 8,994 ± 1,194 |
| `swa+salience_kv` | 0.506 ± 0.020 | 2,068 ± 240 | 143 ± 59 | 8,571 ± 614 |
| `swa+salience_kv_overwrite` | 0.491 ± 0.015 | 1,765 ± 432 | 132 ± 64 | 7,669 ± 1,691 |

#### Bank diagnostics (mean over seeds; value token / definition neighbourhood in the bank at the answer position; accuracy given hit / miss)

| Arm | K | span | value in bank | neighbourhood in bank | acc given hit | acc given miss | ≈ misses (of 640 probes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swa+stride_kv` | 4 | 48 | 0.0% | 52.7% | n/a (0 hits) | 49.1% | ≈640 |
| `swa+stride_kv` | 4 | 128 | 0.0% | 52.3% | n/a (0 hits) | 40.8% | ≈640 |
| `swa+stride_kv` | 8 | 48 | 15.8% | 37.5% | 46.0% | 38.8% | ≈539 |
| `swa+stride_kv` | 8 | 128 | 10.2% | 39.2% | 42.4% | 40.0% | ≈575 |
| `swa+stride_kv` | 16 | 48 | 12.3% | 33.8% | 35.8% | 35.2% | ≈561 |
| `swa+stride_kv` | 16 | 128 | 9.5% | 36.9% | 40.1% | 39.4% | ≈579 |
| `swa+stride_kv` | 24 | 48 | 10.9% | 37.8% | 37.5% | 32.1% | ≈570 |
| `swa+stride_kv` | 24 | 128 | 11.7% | 36.6% | 28.0% | 37.2% | ≈565 |
| `swa+salience_kv` | 4 | 48 | 84.8% | 97.3% | 88.4% | 43.0% | ≈97 |
| `swa+salience_kv` | 4 | 128 | 76.4% | 90.9% | 86.2% | 69.2% | ≈151 |
| `swa+salience_kv` | 8 | 48 | 76.4% | 92.0% | 90.6% | 51.9% | ≈151 |
| `swa+salience_kv` | 8 | 128 | 72.5% | 86.1% | 99.8% | 66.1% | ≈176 |
| `swa+salience_kv` | 16 | 48 | 69.4% | 83.6% | 86.4% | 47.6% | ≈196 |
| `swa+salience_kv` | 16 | 128 | 60.3% | 73.8% | 86.7% | 47.2% | ≈254 |
| `swa+salience_kv` | 24 | 48 | 53.9% | 67.2% | 88.0% | 37.2% | ≈295 |
| `swa+salience_kv` | 24 | 128 | 50.6% | 60.6% | 85.0% | 33.4% | ≈316 |
| `swa+salience_kv_overwrite` | 4 | 48 | 99.8% | 100.0% | 100.0% | **1/1 (100%; 1 miss in 640 probes, n/a on the 4 zero-miss seeds)** | 1 (exact) |
| `swa+salience_kv_overwrite` | 4 | 128 | 97.0% | 97.8% | 99.7% | 28.9% | ≈19 |
| `swa+salience_kv_overwrite` | 8 | 48 | 97.5% | 99.2% | 99.8% | 40.0% | ≈16 |
| `swa+salience_kv_overwrite` | 8 | 128 | 93.9% | 95.2% | 100.0% | 34.2% | ≈39 |
| `swa+salience_kv_overwrite` | 16 | 48 | 87.8% | 89.7% | 100.0% | 43.0% | ≈78 |
| `swa+salience_kv_overwrite` | 16 | 128 | 82.8% | 84.1% | 100.0% | 34.4% | ≈110 |
| `swa+salience_kv_overwrite` | 24 | 48 | 68.4% | 69.1% | 100.0% | 34.1% | ≈202 |
| `swa+salience_kv_overwrite` | 24 | 128 | 62.2% | 62.7% | 100.0% | 28.1% | ≈242 |

*Reading `acc given miss` (post-audit correction): a conditional accuracy is defined only on seeds with ≥ 1 probe in the conditioning set and is averaged over those seeds only; the frozen report script instead scored an empty set as `0%` and averaged it in. The raw artifact is gitignored, so per-seed `n_miss` cannot be re-read here; `≈ misses` is `(1 − value in bank) × 640` (5 seeds × 128 probes) from the committed hit rates, rounded to the printed `0.1%`. The only cell known to be affected is overwrite `K = 4`, `@48` (1 miss in 640, `1/1` correct, four seeds with no miss). Every other cell has ≳ 16 pooled misses (overwrite `K = 8`, `@48` the fewest at ≈ 16), so zero-miss seeds, if any, could shift those means only through seed weighting; they are retained unchanged, to be read with the `≈ misses` column as the evidence size. No recall, intrusion or BPB number is affected.*

#### Overwrite diagnostics, revision cells beyond the window (mean over seeds)

| Arm | latest in bank | obsolete still in bank | clean overwrite (latest ∧ ¬obsolete) |
| --- | ---: | ---: | ---: |
| `swa+stride_kv` | 11.1% | 8.9% | 10.2% |
| `swa+salience_kv` | 68.0% | 69.0% | 7.2% |
| `swa+salience_kv_overwrite` | 92.4% | 6.6% | 86.1% |

#### Capacity verdicts

#### Capacity: mean beyond-window recall (@48/80/128) by number of bindings `K` (slots `M = 16`); reference = bank-only capacity line (not a hard ceiling)

| K | reference | `swa+salience_kv` | `swa+salience_kv_overwrite` | `swa` | `swa+stride_kv` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 100.0% | 88.0% (degraded, 88% of ref) | 99.0% (holds, 99% of ref) | 48.6% | 46.0% |
| 8 | 100.0% | 85.4% (degraded, 85% of ref) | 97.0% (holds, 97% of ref) | 44.8% | 41.0% |
| 16 | 100.0% | 77.9% (degraded, 78% of ref) | 90.8% (holds, 91% of ref) | 36.5% | 37.0% |
| 24 | 75.0% | 67.2% (degraded, 90% of ref) | 76.1% (degraded, 102% of ref) | 34.1% | 34.3% |

| K | arm | in-window @16 | Δ vs dense (pp) | p_holm | Δ vs stride (pp) | p_holm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | `swa+salience_kv` | 90.6% | +39.3 | 0.03954 | +41.9 | 0.03954 |
| 4 | `swa+salience_kv_overwrite` | 100.0% | +50.4 | <0.00001 | +53.0 | 0.00001 |
| 8 | `swa+salience_kv` | 88.8% | +40.6 | 0.05180 | +44.4 | 0.05180 |
| 8 | `swa+salience_kv_overwrite` | 100.0% | +52.2 | 0.00008 | +56.0 | 0.00014 |
| 16 | `swa+salience_kv` | 86.4% | +41.5 | 0.07670 | +40.9 | 0.07670 |
| 16 | `swa+salience_kv_overwrite` | 100.0% | +54.4 | 0.00057 | +53.9 | 0.00057 |
| 24 | `swa+salience_kv` | 87.2% | +33.1 | 0.07856 | +33.0 | 0.07856 |
| 24 | `swa+salience_kv_overwrite` | 100.0% | +42.0 | <0.00001 | +41.9 | 0.00003 |

#### Preregistered overwrite criterion

| Clause | `salience_kv_overwrite` |
| --- | :---: |
| latest recall beats `salience_kv` (Holm p<0.05) | FAIL |
| obsolete intrusion below `salience_kv` (Holm p<0.05) | FAIL |
| latest recall beats dense SWA and stride (Holm p<0.05) | PASS |
| unrevised recall ≥ `salience_kv` − 5 pp | PASS |
| beyond recall at K=4,8,16 ≥ `salience_kv` − 5 pp | PASS |
| prose BPB ≤ dense SWA + 0.10 | PASS |
| **all clauses** | **FAIL** |

**`overwrite_wins`: NO**

#### `recall_K4_beyond` vs 25% chance floor (df=4, Holm over 4 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − chance` | +74.01 | [+71.62, +76.40] | +85.924 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `swa − chance` | +23.65 | [+20.35, +26.94] | +19.938 | 0.00004 | 0.00011 | Yes | 5/0/0 |
| `swa+stride_kv − chance` | +21.04 | [+16.96, +25.13] | +14.297 | 0.00014 | 0.00028 | Yes | 5/0/0 |
| `swa+salience_kv − chance` | +62.97 | [+36.15, +89.79] | +6.518 | 0.00286 | 0.00286 | Yes | 5/0/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K8_beyond` vs 25% chance floor (df=4, Holm over 4 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − chance` | +72.03 | [+65.85, +78.21] | +32.360 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `swa − chance` | +19.84 | [+15.85, +23.84] | +13.789 | 0.00016 | 0.00048 | Yes | 5/0/0 |
| `swa+stride_kv − chance` | +16.04 | [+12.03, +20.06] | +11.089 | 0.00038 | 0.00075 | Yes | 5/0/0 |
| `swa+salience_kv − chance` | +60.42 | [+30.95, +89.88] | +5.693 | 0.00470 | 0.00470 | Yes | 5/0/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K16_beyond` vs 25% chance floor (df=4, Holm over 4 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − chance` | +65.83 | [+58.22, +73.44] | +24.023 | 0.00002 | 0.00007 | Yes | 5/0/0 |
| `swa+stride_kv − chance` | +11.98 | [+9.48, +14.47] | +13.335 | 0.00018 | 0.00055 | Yes | 5/0/0 |
| `swa − chance` | +11.46 | [+7.67, +15.25] | +8.390 | 0.00110 | 0.00221 | Yes | 5/0/0 |
| `swa+salience_kv − chance` | +52.92 | [+22.53, +83.30] | +4.835 | 0.00843 | 0.00843 | Yes | 5/0/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K24_beyond` vs 25% chance floor (df=4, Holm over 4 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − chance` | +51.15 | [+48.71, +53.58] | +58.271 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `swa+stride_kv − chance` | +9.27 | [+6.70, +11.84] | +10.005 | 0.00056 | 0.00168 | Yes | 5/0/0 |
| `swa − chance` | +9.11 | [+6.44, +11.79] | +9.456 | 0.00070 | 0.00168 | Yes | 5/0/0 |
| `swa+salience_kv − chance` | +42.24 | [+16.41, +68.06] | +4.541 | 0.01049 | 0.01049 | Yes | 5/0/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `rev_latest_beyond` vs 25% chance floor (df=4, Holm over 4 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − chance` | +70.31 | [+61.99, +78.64] | +23.456 | 0.00002 | 0.00008 | Yes | 5/0/0 |
| `swa − chance` | +12.08 | [+7.55, +16.61] | +7.405 | 0.00177 | 0.00532 | Yes | 5/0/0 |
| `swa+stride_kv − chance` | +10.05 | [+5.37, +14.73] | +5.966 | 0.00396 | 0.00793 | Yes | 5/0/0 |
| `swa+salience_kv − chance` | +50.47 | [+20.89, +80.05] | +4.737 | 0.00906 | 0.00906 | Yes | 5/0/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `unrev_beyond` vs 25% chance floor (df=4, Holm over 4 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − chance` | +71.35 | [+63.88, +78.83] | +26.513 | 0.00001 | 0.00005 | Yes | 5/0/0 |
| `swa − chance` | +16.25 | [+13.89, +18.61] | +19.112 | 0.00004 | 0.00013 | Yes | 5/0/0 |
| `swa+stride_kv − chance` | +14.11 | [+11.41, +16.82] | +14.465 | 0.00013 | 0.00027 | Yes | 5/0/0 |
| `swa+salience_kv − chance` | +57.71 | [+29.43, +85.99] | +5.666 | 0.00478 | 0.00478 | Yes | 5/0/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K4_beyond`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +50.36 | [+48.35, +52.38] | +69.427 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +52.97 | [+49.21, +56.73] | +39.101 | <0.00001 | 0.00001 | Yes | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +41.93 | [+16.73, +67.13] | +4.619 | 0.00989 | 0.03954 | Yes | 5/0/0 |
| `swa+salience_kv − swa` | +39.32 | [+14.79, +63.86] | +4.450 | 0.01125 | 0.03954 | Yes | 5/0/0 |
| `swa+stride_kv − swa` | −2.60 | [−6.23, +1.02] | -1.996 | 0.11665 | 0.23329 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +11.04 | [−13.42, +35.50] | +1.253 | 0.27833 | 0.27833 | No | 4/0/1 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K8_beyond`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +52.19 | [+46.66, +57.72] | +26.210 | 0.00001 | 0.00008 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +55.99 | [+48.79, +63.19] | +21.597 | 0.00003 | 0.00014 | Yes | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +44.38 | [+15.52, +73.23] | +4.270 | 0.01295 | 0.05180 | No | 5/0/0 |
| `swa+salience_kv − swa` | +40.57 | [+12.28, +68.87] | +3.981 | 0.01638 | 0.05180 | No | 5/0/0 |
| `swa+stride_kv − swa` | −3.80 | [−9.71, +2.11] | -1.787 | 0.14849 | 0.29698 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +11.61 | [−12.09, +35.32] | +1.360 | 0.24531 | 0.29698 | No | 4/1/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K16_beyond`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +54.37 | [+44.80, +63.95] | +15.768 | 0.00009 | 0.00057 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +53.85 | [+44.33, +63.38] | +15.698 | 0.00010 | 0.00057 | Yes | 5/0/0 |
| `swa+salience_kv − swa` | +41.46 | [+11.13, +71.78] | +3.796 | 0.01918 | 0.07670 | No | 4/1/0 |
| `swa+salience_kv − swa+stride_kv` | +40.94 | [+9.69, +72.19] | +3.637 | 0.02202 | 0.07670 | No | 4/1/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +12.92 | [−11.28, +37.11] | +1.482 | 0.21238 | 0.42476 | No | 4/1/0 |
| `swa+stride_kv − swa` | +0.52 | [−1.42, +2.46] | +0.745 | 0.49747 | 0.49747 | No | 3/2/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K24_beyond`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +42.03 | [+40.18, +43.88] | +63.016 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +41.88 | [+38.26, +45.49] | +32.199 | <0.00001 | 0.00003 | Yes | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +32.97 | [+8.67, +57.26] | +3.768 | 0.01964 | 0.07856 | No | 4/1/0 |
| `swa+salience_kv − swa` | +33.12 | [+7.10, +59.15] | +3.534 | 0.02415 | 0.07856 | No | 4/1/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +8.91 | [−15.84, +33.65] | +0.999 | 0.37423 | 0.74846 | No | 3/2/0 |
| `swa+stride_kv − swa` | +0.16 | [−3.79, +4.11] | +0.110 | 0.91786 | 0.91786 | No | 2/3/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K4_inwin`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa+stride_kv` | +51.72 | [+46.00, +57.43] | +25.129 | 0.00001 | 0.00009 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa` | +47.19 | [+39.97, +54.40] | +18.162 | 0.00005 | 0.00027 | Yes | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +42.34 | [+12.28, +72.40] | +3.911 | 0.01738 | 0.06951 | No | 4/1/0 |
| `swa+salience_kv − swa` | +37.81 | [+9.56, +66.07] | +3.716 | 0.02055 | 0.06951 | No | 4/1/0 |
| `swa+stride_kv − swa` | −4.53 | [−10.94, +1.88] | -1.962 | 0.12129 | 0.24259 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +9.38 | [−15.57, +34.32] | +1.043 | 0.35572 | 0.35572 | No | 3/0/2 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K8_inwin`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +55.94 | [+52.61, +59.27] | +46.608 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +57.03 | [+51.59, +62.48] | +29.084 | <0.00001 | 0.00004 | Yes | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +45.78 | [+19.67, +71.89] | +4.869 | 0.00823 | 0.03291 | Yes | 5/0/0 |
| `swa+salience_kv − swa` | +44.69 | [+15.15, +74.23] | +4.200 | 0.01369 | 0.04107 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +11.25 | [−18.91, +41.41] | +1.036 | 0.35890 | 0.71780 | No | 2/0/3 |
| `swa+stride_kv − swa` | −1.09 | [−7.33, +5.14] | -0.487 | 0.65166 | 0.71780 | No | 2/3/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K16_inwin`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +61.09 | [+53.11, +69.08] | +21.252 | 0.00003 | 0.00017 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +60.94 | [+51.51, +70.37] | +17.942 | 0.00006 | 0.00028 | Yes | 5/0/0 |
| `swa+salience_kv − swa` | +47.50 | [+13.31, +81.69] | +3.857 | 0.01819 | 0.07275 | No | 4/1/0 |
| `swa+salience_kv − swa+stride_kv` | +47.34 | [+11.74, +82.95] | +3.692 | 0.02099 | 0.07275 | No | 4/1/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +13.59 | [−24.15, +51.34] | +1.000 | 0.37390 | 0.74780 | No | 1/0/4 |
| `swa+stride_kv − swa` | +0.16 | [−4.15, +4.46] | +0.101 | 0.92459 | 0.92459 | No | 3/2/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `recall_K24_inwin`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa+stride_kv` | +66.88 | [+64.08, +69.67] | +66.438 | <0.00001 | <0.00001 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa` | +68.44 | [+60.60, +76.28] | +24.240 | 0.00002 | 0.00009 | Yes | 5/0/0 |
| `swa+salience_kv − swa` | +55.62 | [+25.20, +86.05] | +5.076 | 0.00710 | 0.02840 | Yes | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +54.06 | [+20.27, +87.86] | +4.442 | 0.01132 | 0.03396 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +12.81 | [−22.76, +48.39] | +1.000 | 0.37390 | 0.74780 | No | 1/0/4 |
| `swa+stride_kv − swa` | +1.56 | [−4.65, +7.77] | +0.698 | 0.52338 | 0.74780 | No | 3/2/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `rev_latest_beyond`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +58.23 | [+50.66, +65.79] | +21.372 | 0.00003 | 0.00017 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +60.26 | [+51.27, +69.25] | +18.613 | 0.00005 | 0.00025 | Yes | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +40.42 | [+11.99, +68.85] | +3.947 | 0.01686 | 0.06744 | No | 4/1/0 |
| `swa+salience_kv − swa` | +38.39 | [+10.00, +66.77] | +3.755 | 0.01986 | 0.06744 | No | 4/1/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +19.84 | [−2.23, +41.92] | +2.496 | 0.06707 | 0.13413 | No | 5/0/0 |
| `swa+stride_kv − swa` | −2.03 | [−6.80, +2.74] | -1.182 | 0.30264 | 0.30264 | No | 2/3/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `rev_obsolete_beyond`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | −30.47 | [−34.61, −26.33] | -20.429 | 0.00003 | 0.00020 | Yes | 0/5/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | −29.79 | [−34.29, −25.30] | -18.399 | 0.00005 | 0.00026 | Yes | 0/5/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | −14.32 | [−25.35, −3.29] | -3.605 | 0.02266 | 0.09065 | No | 0/5/0 |
| `swa+salience_kv − swa` | −16.15 | [−29.46, −2.83] | -3.367 | 0.02811 | 0.09065 | No | 0/5/0 |
| `swa+salience_kv − swa+stride_kv` | −15.47 | [−29.13, −1.81] | -3.145 | 0.03469 | 0.09065 | No | 1/4/0 |
| `swa+stride_kv − swa` | −0.68 | [−2.80, +1.45] | -0.884 | 0.42686 | 0.42686 | No | 2/3/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `rev_latest_inwin`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +67.50 | [+62.62, +72.38] | +38.409 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +67.03 | [+61.04, +73.03] | +31.041 | <0.00001 | 0.00003 | Yes | 5/0/0 |
| `swa+salience_kv − swa` | +51.25 | [+10.62, +91.88] | +3.502 | 0.02485 | 0.09939 | No | 4/1/0 |
| `swa+salience_kv − swa+stride_kv` | +50.78 | [+9.51, +92.06] | +3.416 | 0.02688 | 0.09939 | No | 4/1/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +16.25 | [−24.17, +56.67] | +1.116 | 0.32686 | 0.65371 | No | 3/1/1 |
| `swa+stride_kv − swa` | +0.47 | [−5.29, +6.23] | +0.226 | 0.83242 | 0.83242 | No | 3/1/1 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `unrev_beyond`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | +55.10 | [+48.40, +61.81] | +22.809 | 0.00002 | 0.00013 | Yes | 5/0/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +57.24 | [+48.14, +66.33] | +17.473 | 0.00006 | 0.00031 | Yes | 5/0/0 |
| `swa+salience_kv − swa` | +41.46 | [+13.85, +69.07] | +4.169 | 0.01405 | 0.05618 | No | 5/0/0 |
| `swa+salience_kv − swa+stride_kv` | +43.59 | [+13.97, +73.21] | +4.086 | 0.01502 | 0.05618 | No | 5/0/0 |
| `swa+stride_kv − swa` | −2.14 | [−4.70, +0.42] | -2.316 | 0.08153 | 0.16306 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | +13.65 | [−8.12, +35.41] | +1.741 | 0.15665 | 0.16306 | No | 4/1/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `prose_bpb`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (BPB) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | −0.046 | [−0.071, −0.022] | -5.228 | 0.00639 | 0.03835 | Yes | 0/5/0 |
| `swa+salience_kv − swa` | −0.031 | [−0.066, +0.003] | -2.505 | 0.06643 | 0.33216 | No | 0/5/0 |
| `swa+stride_kv − swa` | −0.060 | [−0.144, +0.024] | -1.984 | 0.11827 | 0.47309 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | −0.015 | [−0.038, +0.008] | -1.810 | 0.14454 | 0.47309 | No | 1/4/0 |
| `swa+salience_kv − swa+stride_kv` | +0.029 | [−0.032, +0.090] | +1.307 | 0.26117 | 0.52233 | No | 4/1/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | +0.014 | [−0.057, +0.085] | +0.546 | 0.61400 | 0.61400 | No | 3/2/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `train_tokens_per_sec`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv_overwrite − swa` | −312.0 | [−575.1, −48.9] | -3.293 | 0.03013 | 0.18080 | No | 0/5/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | −302.5 | [−582.0, −23.1] | -3.005 | 0.03973 | 0.19863 | No | 0/5/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | −260.2 | [−568.9, +48.4] | -2.341 | 0.07931 | 0.31723 | No | 0/5/0 |
| `swa+stride_kv − swa` | −51.8 | [−174.7, +71.1] | -1.170 | 0.30704 | 0.92113 | No | 2/3/0 |
| `swa+salience_kv − swa+stride_kv` | +42.3 | [−122.1, +206.7] | +0.714 | 0.51461 | 1.00000 | No | 4/1/0 |
| `swa+salience_kv − swa` | −9.5 | [−95.4, +76.4] | -0.308 | 0.77379 | 1.00000 | No | 3/2/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `eval_tokens_per_sec`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv − swa` | −64.5 | [−133.8, +4.8] | -2.585 | 0.06099 | 0.36591 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa` | −75.0 | [−173.1, +23.1] | -2.123 | 0.10101 | 0.50503 | No | 1/4/0 |
| `swa+stride_kv − swa` | −55.1 | [−130.8, +20.6] | -2.022 | 0.11323 | 0.50503 | No | 1/4/0 |
| `swa+salience_kv − swa+stride_kv` | −9.4 | [−26.1, +7.3] | -1.568 | 0.19195 | 0.57584 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | −19.9 | [−79.2, +39.4] | -0.932 | 0.40413 | 0.80825 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | −10.5 | [−75.5, +54.5] | -0.447 | 0.67770 | 0.80825 | No | 1/4/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### `probe_tokens_per_sec`: paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `swa+salience_kv − swa` | −662.8 | [−1,088.3, −237.3] | -4.325 | 0.01240 | 0.07438 | No | 0/5/0 |
| `swa+salience_kv_overwrite − swa` | −1,565.0 | [−3,084.9, −45.1] | -2.859 | 0.04598 | 0.22992 | No | 0/5/0 |
| `swa+salience_kv_overwrite − swa+stride_kv` | −1,324.8 | [−2,833.3, +183.6] | -2.438 | 0.07133 | 0.28531 | No | 1/4/0 |
| `swa+salience_kv_overwrite − swa+salience_kv` | −902.2 | [−2,357.2, +552.9] | -1.721 | 0.16027 | 0.48082 | No | 1/4/0 |
| `swa+stride_kv − swa` | −240.2 | [−670.7, +190.3] | -1.549 | 0.19631 | 0.48082 | No | 1/4/0 |
| `swa+salience_kv − swa+stride_kv` | −422.7 | [−1,233.2, +387.9] | -1.448 | 0.22127 | 0.48082 | No | 1/4/0 |

*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*

#### Per-seed

| Seed | Arm | K4 | K8 | K16 | K24 | latest | obsolete | unrevised | BPB | train tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27901 | `swa` | 45.1% | 42.7% | 35.9% | 35.2% | 35.4% | 34.6% | 40.1% | 0.555 | 1,774 |
| 27901 | `swa+stride_kv` | 43.5% | 40.6% | 38.0% | 32.3% | 34.6% | 32.3% | 41.1% | 0.480 | 1,814 |
| 27901 | `swa+salience_kv` | 49.5% | 43.8% | 35.2% | 32.0% | 34.4% | 34.4% | 43.0% | 0.496 | 1,833 |
| 27901 | `swa+salience_kv_overwrite` | 95.6% | 88.3% | 81.2% | 75.3% | 83.9% | 5.7% | 85.9% | 0.493 | 1,243 |
| 27912 | `swa` | 48.7% | 41.4% | 37.8% | 33.3% | 32.0% | 28.1% | 39.8% | 0.540 | 1,954 |
| 27912 | `swa+stride_kv` | 50.0% | 41.1% | 36.7% | 37.8% | 33.3% | 27.9% | 38.5% | 0.391 | 1,863 |
| 27912 | `swa+salience_kv` | 98.4% | 98.7% | 95.1% | 79.9% | 84.4% | 14.3% | 98.4% | 0.476 | 1,882 |
| 27912 | `swa+salience_kv_overwrite` | 99.7% | 97.7% | 93.8% | 75.3% | 95.1% | 2.3% | 96.4% | 0.479 | 1,398 |
| 27923 | `swa` | 47.4% | 49.7% | 32.8% | 35.2% | 41.4% | 31.5% | 41.1% | 0.531 | 2,018 |
| 27923 | `swa+stride_kv` | 44.3% | 41.4% | 34.9% | 33.9% | 35.2% | 32.3% | 37.0% | 0.491 | 1,905 |
| 27923 | `swa+salience_kv` | 99.7% | 99.0% | 91.9% | 82.8% | 85.7% | 14.1% | 94.3% | 0.517 | 2,070 |
| 27923 | `swa+salience_kv_overwrite` | 99.7% | 99.5% | 94.8% | 78.9% | 97.9% | 1.0% | 99.5% | 0.473 | 1,868 |
| 27934 | `swa` | 52.1% | 44.5% | 40.9% | 30.7% | 39.6% | 34.1% | 44.5% | 0.526 | 2,202 |
| 27934 | `swa+stride_kv` | 49.2% | 45.6% | 39.8% | 33.3% | 41.1% | 31.5% | 41.7% | 0.564 | 2,268 |
| 27934 | `swa+salience_kv` | 97.7% | 97.7% | 85.9% | 65.1% | 95.3% | 4.2% | 93.2% | 0.520 | 2,112 |
| 27934 | `swa+salience_kv_overwrite` | 100.0% | 99.7% | 88.3% | 74.0% | 99.7% | 0.0% | 100.0% | 0.504 | 2,062 |
| 27945 | `swa` | 50.0% | 45.8% | 34.9% | 36.2% | 37.0% | 33.1% | 40.6% | 0.535 | 2,438 |
| 27945 | `swa+stride_kv` | 43.2% | 36.5% | 35.4% | 34.1% | 31.0% | 34.1% | 37.2% | 0.462 | 2,277 |
| 27945 | `swa+salience_kv` | 94.5% | 88.0% | 81.5% | 76.3% | 77.6% | 13.8% | 84.6% | 0.522 | 2,441 |
| 27945 | `swa+salience_kv_overwrite` | 100.0% | 100.0% | 96.1% | 77.3% | 100.0% | 0.0% | 100.0% | 0.508 | 2,255 |


## Addendum: dev-seed baseline sensitivity (post-hoc, **not** part of the held-out statistics)

To check whether the weak dense/stride baselines are an artefact of the bank-arm-calibrated `lr 8e-3`, the two baselines were trained once more on the **dev** seeds `(11, 22, 33)` at the Wave 25–29 `lr 5e-3` with the otherwise frozen protocol (`800 × 8`, same data). Raw artifact `runs/dev_w30_k1.json` (gitignored). Beyond-window recall `@48/80/128`, mean over the three dev seeds:

| Arm (`lr 5e-3`, dev seeds) | K = 4 | K = 8 | K = 16 | K = 24 | `@16` at K = 4 (per seed) | latest (rev.) | obsolete (rev.) | prose BPB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `tmt0_multiscalex3+swa` | 52.9% | 44.1% | 37.3% | 39.5% | 51.6 / 57.0 / 56.2% | 38.6% | 34.8% | 0.506 |
| `tmt0_multiscalex3+swa+stride_kv` | 53.5% | 42.9% | 37.1% | 38.7% | 50.0 / 57.8 / 55.5% | 41.1% | 30.0% | 0.449 |

The numbers are close to the held-out dense/stride results at `lr 8e-3` (`48.6%` / `46.0%` at `K = 4`). **This comparison confounds two factors:** both the learning rate (`5e-3` here vs `8e-3` held-out) **and** the seed cohort (dev `(11, 22, 33)` vs held-out `(27901..27945)`) differ, so it does not isolate the learning-rate effect; isolating it would require a same-cohort comparison (the same seeds at both learning rates), which was not run. Read it only as weak, post-hoc evidence that the baselines stay at the `~50%` level that Wave 29 also measured for dense SWA (`@16 = 53.1%`) at both settings. A longer budget for the baselines was not tried.


## Post-Audit Remediation Note (`VPS-AUDIT-CODEX-W30-D52-SALIENCE-KV-OVERLOAD`: 0 Critical / 0 High / 2 Medium / 2 Low)

Closed on top of report commit `21b7939` (freeze `844e2af`); remediation code commit `0e2dfa5`. No primary held-out recall, intrusion, BPB, `t`, `p_raw`, `p_holm`, `Sig` or `W/L/T` number was changed, and `src/tmt/model/salience_kv_v2.py`, `src/tmt/runtime/i48_benchmark.py` and the preregistration are byte-identical to `844e2af`.

- **M1.** `score_cell` returns `acc_given_hit` / `acc_given_miss` = `None` (not `0.0`) when the conditioning set is empty; `summarize` averages them only over seeds with `n > 0` and records `n_total` / `n_seeds_defined`; `scripts/w30_report.py` prints `n/a (0 misses)` or `<acc>% (<correct>/<n> misses)`. The overwrite `K = 4`, `@48` miss-conditional figure `20.0%` is replaced by `1/1 (100%, only 1 miss in 640 probes)`; the bank-diagnostics table gains an `≈ misses` column. Model/eval math is unchanged.
- **M2.** The rank-local `Holm-Adjusted CI` column is removed from `holm_table` and from every Holm table here; each table carries a note that `95% Paired CI` is unadjusted and multiplicity is controlled by the monotone step-down `p_holm` (e.g. `salience_kv` vs stride `[+1.34, +85.85]` with `p_holm = 0.05618`).
- **L1.** `cap_workers` validates every `--workers` / `--workers=<val>` occurrence (range `[1, 4]`, integer, present).
- **L2.** The dev sensitivity addendum states that both learning rate and seed cohort differ.
- **Tests.** Full Host R WSL1 `Ubuntu` suite after the change: `332 passed, 0 failed, 0 skipped` (`pytest -q -p no:cacheprovider`, `87.47 s` in-pytest, `105.6 s` wall).

LF SHA-256 of git blobs at `0e2dfa5` (`git cat-file blob 0e2dfa5:<path> | sha256sum`; this document's own digest cannot be embedded, so the value below is the blob **before** this note was appended):

| Path | SHA-256 |
| --- | --- |
| `src/tmt/runtime/w30_kv_overload_benchmark.py` | `9cb1ec14ac253dc1c44c70570c7cc58299d8c2e32bfcf3fd89610feb9e4d6068` |
| `test/runtime/test_w30_kv_overload.py` | `c266422de6b75a9cdf6c58a9ed226b3c8298f9e396eb8dd2f275292030528bd9` |
| `scripts/w30_kv_overload_run.py` | `e030b7dc8450deb74700bc91d7e4290297f7395ba4661d449eaf9978e9fe550a` |
| `scripts/w30_report.py` | `691f744c81e380ee23b6e666c8cb3e71c32ddf0609ed139ab5f22dbf0dc9dbcf` |
| `docs/w30-d52-salience-kv-overload-multibind.md` (pre-note) | `18dad0a866732d2e4497edfb367ef8e4577369817f35e4fb8c72c329dd8ef32a` |
| `src/tmt/model/salience_kv_v2.py` (unchanged) | `12650f619d12d9752246622cda7649d6c77a0e33206516bf1727a5a087a30f6c` |
| `docs/w30-d52-salience-kv-overload-multibind-prereg.md` (unchanged) | `67f1ba6cb399b61cc6c784a058e179ba0bf1d2c26f6b12df3cc7cede25a385fe` |

## Post-Audit Remediation Note 2 (`VPS-REAUDIT-CODEX-W30-D52-OVERLOAD`: 0 Critical / 0 High / 1 Medium / 1 Low)

Closed on top of `9b99111` (freeze `844e2af`). No primary held-out recall, intrusion, BPB, `t`, `p_raw`, `p_holm`, `Sig` or `W/L/T` number was changed (`git diff 844e2af..HEAD` is `0` bytes on `src/tmt/model/salience_kv_v2.py`, `src/tmt/runtime/i48_benchmark.py` and the preregistration).

- **M1.** The two `swa+stride_kv`, `K = 4` (`@48`, `@128`) bank-diagnostics rows have `0` bank hits, so their `acc given hit` is undefined and is now `n/a (0 hits)` instead of `0.0%`; `cond_acc` in `scripts/w30_report.py` treats an empty hit set exactly like an empty miss set (`n/a (0 hits)` / `<acc>% (<correct>/<n> hits)`, also when the pooled count is `0`). The Summary item 6 no longer calls the overwrite arm "nearly bank-only": `99.8%` measures bank availability (the value token is present in the bank at the answer position), not which route (bank, local window, 2-tap key, TMT0 trunk) solved the query.
- **L1.** Option-prefix matching is disabled (`ArgumentParser(allow_abbrev = False)` in the benchmark CLI), `cap_workers` rejects any abbreviation of `--workers` (`--work=9`, `--workers 3 --work=9`, `--w`, ...) as well as out-of-range / repeated `--workers`, and `run_benchmark` itself requires an integer `1 <= workers <= MAX_WORKERS = 4`.
- **Tests.** `14` new tests (`0`-hit `None` / `n/a (0 hits)`; abbreviation rejection in the launcher and the benchmark parser; `workers` in `{0, -1, 5, 9}` rejected). Full Host R WSL1 `Ubuntu` suite: `346 passed, 0 failed, 0 skipped` (`pytest -q -p no:cacheprovider`, `44.02 s`).

LF SHA-256 of the files (`tr -d '\r' < <path> | sha256sum`, equal to the git blob digest) in the remediation commit; the document's own digest is the value **before** this note was appended:

| Path | SHA-256 |
| --- | --- |
| `src/tmt/runtime/w30_kv_overload_benchmark.py` | `7e99a1db064f757da711b43368a4fa8f2e4ca8c8fed00aef316899ef3818d1a7` |
| `test/runtime/test_w30_kv_overload.py` | `137d603e9ee207d418139d06f33d67dc7c6f81837af26a2591500c2204e19ae2` |
| `scripts/w30_kv_overload_run.py` | `892c4ba17eff84e6b2b4b15b38ff559c24c38b11294d2bda81ad864af5d481d1` |
| `scripts/w30_report.py` | `0b145a4d9c2d4ccc1c749d3eb0fe8f613763962726c092cc9ff0db0fd0dfe183` |
| `docs/w30-d52-salience-kv-overload-multibind.md` (pre-note) | `c8ce882c3c7c7370623d1d5979e2f1e6086c7e2b14190883d846fe7134ec2f8b` |
| `src/tmt/model/salience_kv_v2.py` (unchanged) | `12650f619d12d9752246622cda7649d6c77a0e33206516bf1727a5a087a30f6c` |
| `src/tmt/runtime/i48_benchmark.py` (unchanged) | `fcc1546a6839f9ff9141b90f46af444c621fad8c627afb903bf2c9f73dafafb3` |
| `docs/w30-d52-salience-kv-overload-multibind-prereg.md` (unchanged) | `67f1ba6cb399b61cc6c784a058e179ba0bf1d2c26f6b12df3cc7cede25a385fe` |
