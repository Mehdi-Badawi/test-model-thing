# Titans fast-kernel benchmark

The four-night comparison uses seed 11, both curricula, the original seven arms, 192 clipped pretraining updates of 48 episodes each, and 64 slow updates per trained arm-night. Timings exclude CLI startup, JSON serialization, and checkpoint writes. The profiler uses synthetic tokens and emits backend and MLX version without device identifiers.

## Reproduce

Run from the repository root in a Python environment with the corresponding MLX backend. CPU compilation requires a working C++ toolchain. Replace `--device cpu` with `--device metal` on Apple Silicon or `--device cuda` on a CUDA host. An unavailable backend exits with an error. GPU timings and parity need to be measured on their respective backends.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src
python scripts/benchmark_titans_fast_kernel.py micro --device cpu --baseline legacy \
  --batch-size 16 --dim 32 --length 44 --repeats 25
python scripts/benchmark_titans_fast_kernel.py micro --device cpu --baseline legacy \
  --batch-size 48 --dim 32 --length 44 --gradient --repeats 20
python scripts/benchmark_titans_fast_kernel.py multisession --device cpu --baseline legacy --counters
python scripts/benchmark_titans_fast_kernel.py multisession --device cpu --baseline eager-chunk --counters
python scripts/benchmark_titans_fast_kernel.py multisession --device cpu --audit
```

`legacy` reconstructs the exact-length compiled chunk, serial Wake, and per-token working-memory projection from `a8ed2f3`. `eager-chunk` holds that workload fixed and bypasses Titans compilation. `eager-token` calls the raw `_titans_advance` once per token. `bucket-serial` uses the packed buckets with the old Wake and working-memory schedule.

Microbenchmarks report median wall time, lazy graph construction time, and synchronized evaluation time, plus both timings on the first call. Counters run separately from the microbenchmark timings. For multisession, `--counters` records graph cache statistics during the timed run. Wake and Sleep timings are components of the night total. A miss means MLX traced and cached a guarded graph. Calls made inside differentiation are reported as bypasses because MLX runs the original function on tracer inputs. The counters describe the Titans chunk graph, while the timings also include surrounding projection and training work. Use `--profile` for Python cumulative timings and run wall-time comparisons without it. Use a fresh process and an empty `MLX_CPU_CACHE_DIR` to include backend kernel generation from scratch.

## Implementation

Each compiled call advances a full bucket of 8, 16, 32, or 64 tokens. A sequence consumes the largest fitting buckets first, with the final 1–7 tokens advanced eagerly. Packing inputs time-major makes each step's batch slice contiguous. The module-level compiled function reuses MLX's thread-local cache across models and nights. The incoming state and projections remain live inputs. MLX guards on stream, shape, dtype, and static options. [MLX 0.32.5 compile cache and tracing](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/compile.cpp)

Each Wake call advances 32 distinct contexts covering eight presentations, then scores 128 independent queries in one batch. The previous schedule advanced 128 context rows across eight calls, including four copies of each context, and scored live, reset, and slow-only arms to build a live-only replay cache. The new path gathers the context state for each query before scoring. Working memory retains its causal state updates and projects the stacked states together.

The parity audit compares tensor leaves for the same input state and parameters with the raw token recurrence. It checks fast rollouts across all four nights and the first pretraining loss, state, and gradient tree for each episode shape. Pytest also checks the bucket boundaries, reused graphs with changed parameters, hybrid working-memory gradients, and replay logits against independent serial presentations.

## CPU diagnosis

The historical runs reported 0.6601× and 0.6894× against `9ed8bc6`. An exact-revision spot check under variable shared load reversed the ordering at 183.39 s for `a8ed2f3` and 248.67 s for `9ed8bc6`. The portable legacy emulation produced the same JSON report as the exact `a8ed2f3` checkout. The historical ratio could not be attributed to a single cause from these measurements. [Historical timings](titans-multisession-results.md#cpu-wall-time)

The previous forward path traced three inference shapes, with chunk lengths 8, 4, and 3. All three misses occurred on night 1. The costly phase was synchronized kernel execution, with 42.98 ms of the 44.89 ms warm 44-token forward microbenchmark spent in evaluation. The 960 calls inside pretraining differentiation rebuilt the unfused graph because MLX bypasses compilation for traced inputs. Those calls caused zero cache misses. [MLX 0.32.5 compile dispatch](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/compile.cpp#L1066-L1116)

A cold backend kernel adds a separate first-evaluation cost. In a 17-token, batch-3 legacy smoke profile, the first evaluation took 6.01 s and warm evaluation took 6.45 ms. MLX's CPU backend chooses separate generated kernels for contiguous and strided inputs. The graph counters count traces, while the evaluation timer captures generation and loading of those kernels. [MLX 0.32.5 CPU evaluation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/cpu/compiled.cpp#L292-L336)

## CPU timings

The results use MLX 0.32.5. A speed ratio divides the baseline wall time by the bucketed wall time.

| Workload | Raw token loop | Legacy | Bucketed | Legacy / bucketed | Raw / bucketed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward, width 32, B=16, T=44 | 0.09574 s | 0.04489 s | 0.04109 s | 1.09× | 2.33× |
| Loss and gradient, width 32, B=48, T=44 | 0.41414 s | 0.31304 s | 0.24853 s | 1.26× | 1.67× |

| Workload | Legacy hits / misses | Bucketed hits / misses | Legacy / bucketed autodiff bypasses | Bucketed max abs error |
| --- | ---: | ---: | ---: | ---: |
| Forward, 25 warm repeats | 154 / 2 | 50 / 2 | 0 / 0 | 0 |
| Loss and gradient, 20 warm repeats | 0 / 0 | 0 / 0 | 126 / 42 | 5.59e-9 |
| Four nights, both curricula | 2,045 / 3 | 62 / 2 | 960 / 240 | 1.07e-8 |

| Four-night phase | Legacy | Bucketed | Speed ratio |
| --- | ---: | ---: | ---: |
| Clipped pretraining | 17.45 s | 17.83 s | 0.98× |
| Wake replay, within nights | 5.48 s | 0.99 s | 5.53× |
| Sleep updates, within nights | 38.47 s | 32.36 s | 1.19× |
| All four nights | 44.63 s | 33.98 s | 1.31× |
| Total | 62.09 s | 51.86 s | 1.20× |

In a second pair against the eager-chunk ablation, the bucketed path took 47.69 s versus 62.99 s, a 1.32× speedup. Wake took 0.91 s versus 8.77 s.

The bucketed run compiled both graphs on night 1 and reused them through night 4. Inference chunk calls fell from 2,048 to 64, and graph build calls during differentiation fell from 960 to 240. The four-night gain came primarily from the Wake batching and vectorized scoring path. Pretraining showed comparable wall time in both paired runs.

The parity audit checked 64 Wake rollouts and all four pretraining shapes. The separately trained reports differed by up to 3.125 accuracy points on individual metrics. The audit holds parameters and incoming state fixed for each tensor comparison.

## Verification

The full pytest suite passed using the required CPU environment and disabled pytest cache.

```text
187 passed in 47.91s
```
