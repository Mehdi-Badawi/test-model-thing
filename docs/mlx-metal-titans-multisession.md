# Native Metal Meta-Titans scaling

This synthetic four-choice recall experiment extends `a8ed2f3` with configurable fixed-shape recurrence buckets
(`C = 8, 16, 32, 64`), presentation batching, live-teacher-only wake caching,
native chunk-gradient checkpointing, and eight-night scoped consolidation. The
original four-night curriculum is an exact prefix. Model and optimizer equations are unchanged.

The recurrence is 1.32–1.45x faster on this GPU, but complete eight-night runs
average only 1.061x at dimension 128 and 1.019x at dimension 256, with individual
slowdowns. Checkpointing is the larger practical memory improvement. All budgets,
fresh-M checks, and exact untouched-prior drift checks pass. Accuracy remains
seed-sensitive: at N8 sequential recall averages 55.78% at dimension 128 and
32.19% at dimension 256; revised-value recall is near the 25% chance level.
These results do not establish an accuracy benefit from increasing dimension.

## Protocol

Run on native Apple Silicon with MLX's `Device(gpu, 0)`. The benchmark refuses a
CPU fallback. Device metadata records architecture, memory size, and MLX version;
it does not collect host identifiers.

Both dimensions, 128 and 256, use seeds `(11, 22, 33, 44, 55)`, 192 clipped
meta-pretraining updates with 48 episodes per update, and 64 slow updates per
night. Both scoped Sleep arms use 32 replay rows per update. All wake
presentations have independent local fast state. Morning probes use held-out
wrappers, fresh working state, and disabled fast memory (`M = 0`). Untouched
prior logits must have exactly `0.0` maximum absolute drift on every night.

The sequential curriculum has 16 new entities per night, hence 128 distinct
entities at N8. The original held-out pool has only 72 IDs. Nights 5–8 therefore
add unused byte IDs from `24:32`, `48:64`, `216:220`, and `224:256`, excluding all
pretraining entities, support markers, distractors, labels, and morning wrappers.
The conflicting curriculum revises eight entities on N3, N5, and N7. Each revision
changes the latest label while retaining the sequential arm's label balance and
presentation positions. It has 104 distinct entities at N8. The rolling-LwF arm
mixes 10% prior slow predictions into live teachers on revised rows.

Four-night results are the exact N4 prefix of the eight-night run. Prefix timings
sum pretraining and the measured first four nights of every arm and curriculum;
they exclude the later nights. Eight-night wall timings include benchmark
orchestration and report construction, with checkpoint writes disabled.

## Reproduce

Use a Python environment outside the checkout. Inspect the existing environment
before installing anything:

```bash
python3 -c 'import mlx.core as mx, pytest; print(mx.default_device(), mx.__version__)'
# Only if required packages are absent:
python3 -m venv "$HOME/tmt-venv-mlx"
"$HOME/tmt-venv-mlx/bin/pip" install mlx pytest
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=./src
PYTHON="$HOME/tmt-venv-mlx/bin/python"
mkdir -p /tmp/tmt-metal-results
"$PYTHON" scripts/benchmark_titans_metal.py kernels \
  --output /tmp/tmt-metal-results/kernels.json
"$PYTHON" - <<'PYTHON_RUNS'
from pathlib import Path
import subprocess
import sys
pairs = [(128, "compiled"), (128, "eager"), (256, "eager"), (256, "compiled")]
for index, seed in enumerate((11, 22, 33, 44, 55)):
    for dim, mode in (pairs if index % 2 == 0 else pairs[::-1]):
        output = Path("/tmp/tmt-metal-results") / f"{mode}-{dim}-{seed}.json"
        subprocess.run([
            sys.executable, "scripts/benchmark_titans_metal.py", "scaling",
            "--dims", str(dim), "--seeds", str(seed), "--execution", mode,
            "--checkpoint-chunks", "--wake-batch-size", "2" if mode == "compiled" else "1",
            "--output", str(output),
        ], check=True)
PYTHON_RUNS
"$PYTHON" -m pytest -q -p no:cacheprovider
```

Run GPU experiments serially. Shared GPU load and unified-memory pressure can
invalidate a comparison. The kernel benchmark alternates variant order across
five synchronized repetitions. It evaluates all returned tensor leaves, reports
first-call latency separately, and compares the raw uncompiled
`_titans_advance` recurrence against each compiled bucket. First-call timings are
not a guaranteed cold disk-cache compilation measurement. The eager scaling mode
disables compilation during both graph construction and evaluation. Both scaling
configurations enable native per-chunk gradient checkpointing, which recomputes
intermediates during backward propagation without detaching the recurrent state.
Use `--no-checkpoint-chunks` on the benchmark script to disable it.
The benchmark caps MLX's free allocation cache at 256 MiB for every variant and
records peak active allocation bytes, limiting retained pools on small GPUs.

For ordinary CLI runs and resumable night-boundary checkpoints:

```bash
"$PYTHON" -m tmt titans-multisession /tmp/tmt-metal-results/scoped.json \
  --device gpu --dim 256 --through-night 8 --chunk-size 8 --wake-batch-size 2 --checkpoint-chunks \
  --seeds 11 22 33 44 55 --arms sleep_kl_scoped sleep_kl_scoped_rolling_lwf \
  --checkpoint-dir /tmp/tmt-metal-results/checkpoints
```

Resume with the same dimension, bucket, Wake batch size, chunk-checkpointing flag,
pretraining settings, seeds, and arms. Protocol version 2 rejects older checkpoint identities and
changed recorded settings. The default CLI remains CPU, dimension 32, four
nights, C8, serial presentations, and chunk checkpointing disabled. Larger Wake
batches are opt-in because performance depends on GPU memory and workload.

## Numerical verification

The strict operation-level oracle compares tensor names, shapes, dtypes, and
maximum absolute error at every leaf; nonfinite differences fail. The GPU tests
cover both widths and all four buckets, a nonzero incoming state, a partial final
bucket, logits, recurrent state, loss, and every parameter gradient. Batched
teachers are compared against serial teachers, and wake must preserve the source
model, optimizer, and runtime state. Separate tests exercise repeated conflicting
revisions and exact untouched-prior equality through eight nights.

A 64-update N1 comparison additionally checks every model parameter, optimizer
tensor, and runtime tensor against eager serial Wake. Both dimensions pass the
strict `1e-6` bound with two presentations per batch. Eight presentations passed
the teacher-logit bound but reached `2.387911081314087e-6` error in the dimension
256 encoder after 64 updates on the seed-11 initialized-model regression. Small
teacher differences can accumulate through Adam; operation-level tolerance does
not certify arbitrary training trajectories. Batching eight presentations is
therefore an experimental option, rather than the qualified scaling setting.

## Measurements

Preliminary samples taken under concurrent GPU load are excluded. Final kernel
measurements below ran without another detected Metal benchmark. The runtime was
MLX 0.32.5 on `applegpu_g13g`, with 8 GiB unified memory. Peak active MLX
allocation during the kernel/batching sweep was 2,532,157,656 bytes.

### Synchronized recurrence

Each sample advances 16 independent rows through 65 tokens from nonzero M/S/key,
with projections materialized before timing. A 65-token sequence exercises every
bucket and its exact one-token remainder. Times are medians of five alternating
repetitions; speedup is eager time divided by compiled time.

| Dimension | C | Eager (ms) | Compiled (ms) | Speedup | Max leaf error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 8 | 28.295 | 19.763 | 1.432x | 0.0 |
| 128 | 16 | 28.295 | 19.588 | 1.445x | 0.0 |
| 128 | 32 | 28.295 | 19.725 | 1.435x | 0.0 |
| 128 | 64 | 28.295 | 19.845 | 1.426x | 0.0 |
| 256 | 8 | 134.161 | 101.577 | 1.321x | 0.0 |
| 256 | 16 | 134.161 | 99.912 | 1.343x | 0.0 |
| 256 | 32 | 134.161 | 100.600 | 1.334x | 0.0 |
| 256 | 64 | 134.161 | 101.299 | 1.324x | 0.0 |

Compilation gives a real recurrence speedup at both widths with exact equality
of all four returned leaves (reads, M, S, and previous key). C16 is slightly faster
in this sweep, but the small difference does not justify changing the established
C8 default or accepting larger differentiation graphs. These are GPU recurrence
timings; the earlier 0.66–0.69x CPU result measured a different, full benchmark
with seven arms and is not a direct hardware-to-hardware comparison.

### Wake caching

The reference computes all intervention arms separately for eight presentations.
The optimized cache requests only live teachers. Times include context and query
rollouts, validation, and materialization of every cached teacher. Ratios against
the optimized serial cache isolate the effect of presentation batching.

| Dimension | Presentations/batch | Time (ms) | Versus original cache | Versus live-only serial | Max teacher error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 146.052 | 1.093x | 1.000x | 0 |
| 128 | 2 | 157.924 | 1.010x | 0.925x | 2.98e-08 |
| 128 | 4 | 164.645 | 0.969x | 0.887x | 4.47e-08 |
| 128 | 8 | 174.290 | 0.916x | 0.838x | 4.47e-08 |
| 256 | 1 | 578.004 | 1.082x | 1.000x | 0 |
| 256 | 2 | 621.219 | 1.007x | 0.930x | 0 |
| 256 | 4 | 569.233 | 1.099x | 1.015x | 2.24e-08 |
| 256 | 8 | 573.271 | 1.091x | 1.008x | 3.73e-08 |

Skipping unused interventions helps the serial cache. Batching two presentations
does not deliver a meaningful additional gain here; larger batches also vary by
width and increase memory use. The qualified two-presentation setting is retained
for the requested combined compilation/batching experiment, while the normal CLI
keeps serial Wake as its default. No custom Metal shader was introduced: the
measured improvement uses MLX compilation and avoids discarded query work.

### Profiling and checks

A separate native-GPU `cProfile` run at dimension 128 took 2.034 s. It attributed
1.526 s to `TitansBlock.validate_runtime`, whose scalar checks synchronize pending
GPU work. This includes queued rollout execution and must not be interpreted as
1.526 s of removable validation overhead. Rollout graph construction accounted
for 0.038 s. The profile recorded 13 Python `_titans_chunk` traces and 191 Python
`_titans_advance` calls, including the eager reference and tracing; these are not
GPU kernel invocation counts. The synchronized comparison above measures the
actual completed recurrence work. Safety checks remain enabled in every arm.

```text
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src <python> -m pytest -q -p no:cacheprovider
225 passed in 50.17s
```

The 37 new Metal cases plus six expanded boundary-gradient cases include the strict all-leaf oracle, every bucket at both widths,
serial-versus-batched teachers, 64-update optimizer/runtime parity with batches
of two, eight-night drift/update budgets, curriculum isolation across all five
seeds, invalid buckets, nonfinite negative cases, and empty runtime tensors.
The existing direct-versus-resumed checkpoint comparison also passes.

### Gradient memory qualification

An exploratory uncheckpointed seed-11 dimension-128 run completed in 58.187 s
eager and 56.961 s compiled/batched. The uncheckpointed dimension-256 eager run
was stopped after 530.46 s without finishing pretraining. It supplies no completed
accuracy or speedup result and is excluded from the final scaling matrix.

Native `mx.checkpoint` around each chunk was then qualified without changing the
192-update, 48-episode pretraining budget. Every width/bucket gradient test runs
with checkpointing both enabled and disabled; incoming-state gradients also match
the token loop across multiple chunks, including detach and ungated variants.
The final eager and compiled scaling configurations both use checkpointing, so
the timing comparison does not give only one arm the memory optimization.

A controlled four-update seed-11 pilot covers all four pretraining shapes,
including the 71-token chatter episode. All configurations use batch 48, clip
norm 1.0, and the same data and initialization:

| Configuration | Completed time (s) | Peak active allocation (bytes) | Maximum saved-tensor error versus eager plain |
| --- | ---: | ---: | ---: |
| Eager, no checkpointing | 36.064 | 6,474,848,375 | 0 |
| Eager, chunk checkpointing | 4.503 | 2,008,513,863 | 2.742744982242584e-7 |
| Compiled, chunk checkpointing | 4.722 | 2,008,544,693 | 2.3096799850463867e-7 |

The comparison includes all 38 saved parameter, optimizer, and runtime leaves.
Checkpointing reduces peak allocation by about 69% and is about 8.01x faster in
this bounded eager pilot. This is a four-update memory qualification, not an
8.01x claim for the complete curriculum. No clipping, detach, replay, or optimizer
rule changes are involved.

### Five-seed scaling

All 640 arm-nights completed with 64 slow updates each (40,960 updates total).
Every one of the 560 applicable untouched-prior checks was exactly 0.0. All 640
persisted-M assertions passed. Both disjoint arms produced identical metrics.
These counts include both execution modes, both dimensions, both curricula,
both scoped arms, all five seeds, and all eight nights.

The table uses completed phase sums, including pretraining. N4 sums the common
four-night prefix; N8 sums all phases. Values are mean ± sample SD across five
seeds. Speedups are paired eager/compiled ratios per seed; ratios below 1 mean
the compiled/batched configuration was slower. Night-only ratios exclude
pretraining. The compiled arm uses C8 and batches two presentations; the eager
arm disables compilation and uses serial presentations. Neither uses checkpoint
writes during timing. Each mode was run once per seed, so the sample SD
includes both seed effects and ordinary runtime variability. Full-run gains are
modest and include individual slowdowns; the recurrence microbenchmark does not
establish a universal end-to-end acceleration.

| Dimension | Nights | Eager (s) | Compiled + batch 2 (s) | Paired total speedup | Night-only speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 68.68 ± 5.52 | 65.07 ± 6.84 | 1.060 ± 0.078x | 1.128 ± 0.333x |
| 128 | 8 | 77.54 ± 4.87 | 73.73 ± 9.74 | 1.061 ± 0.100x | 1.120 ± 0.334x |
| 256 | 4 | 258.62 ± 14.54 | 256.39 ± 14.59 | 1.011 ± 0.081x | 1.177 ± 0.143x |
| 256 | 8 | 277.42 ± 15.94 | 272.86 ± 15.57 | 1.019 ± 0.082x | 1.160 ± 0.116x |

The runs used fresh processes for every dimension/execution/seed combination.
Within each seed the sequence was compiled-128, eager-128, eager-256, compiled-256;
that order was reversed on alternate seeds. The execution ledger detected no
overlap with the other Metal benchmark. First-call graph costs are included
in the full-run timings. The individual process wall times include startup and
are retained separately in the machine-readable results.

### Per-seed morning accuracy

Percent correct on the latest value of each entity, with fresh working state
and M disabled. The compiled configuration is shown below; paired eager results,
NLL, retained-prior metrics, and revision diagnostics for every night are in
[`mlx-metal-titans-multisession-results.json`](mlx-metal-titans-multisession-results.json).

| Dimension | Seed | Sequential N4 | Sequential N8 | Conflicting scoped N4 | Conflicting scoped N8 | Conflicting rolling N4 | Conflicting rolling N8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 11 | 89.06 | 85.94 | 85.71 | 81.73 | 85.71 | 81.73 |
| 128 | 22 | 96.88 | 96.88 | 91.07 | 91.35 | 91.07 | 93.27 |
| 128 | 33 | 32.81 | 29.69 | 33.93 | 29.81 | 33.93 | 28.85 |
| 128 | 44 | 31.25 | 39.06 | 32.14 | 40.38 | 32.14 | 40.38 |
| 128 | 55 | 29.69 | 27.34 | 30.36 | 25.96 | 30.36 | 25.00 |
| 256 | 11 | 31.25 | 28.12 | 30.36 | 29.81 | 30.36 | 29.81 |
| 256 | 22 | 29.69 | 28.91 | 23.21 | 28.85 | 23.21 | 29.81 |
| 256 | 33 | 50.00 | 53.12 | 50.00 | 51.92 | 48.21 | 50.00 |
| 256 | 44 | 25.00 | 25.00 | 28.57 | 25.96 | 28.57 | 25.96 |
| 256 | 55 | 25.00 | 25.78 | 25.00 | 25.00 | 25.00 | 24.04 |

### Paired accuracy and conflicting revisions

Mean ± sample SD across five seeds. Revision scores use the latest revised
labels (N3 at N4 and N7 at N8), rather than obsolete historical labels.
In the raw revision diagnostics, `old_*` scores the first recorded label and
`new_*` scores the latest label; `old_*` does not mean the immediately preceding
label after multiple revisions.

| Dimension | Nights | Curriculum/arm | Eager latest (%) | Compiled latest (%) | Eager revised (%) | Compiled revised (%) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 128 | 4 | Sequential, either arm | 55.94 ± 33.94 | 55.94 ± 33.94 | — | — |
| 128 | 4 | Conflicting, scoped | 54.64 ± 30.89 | 54.64 ± 30.89 | 47.50 ± 13.69 | 47.50 ± 13.69 |
| 128 | 4 | Conflicting, rolling | 54.64 ± 30.89 | 54.64 ± 30.89 | 47.50 ± 13.69 | 47.50 ± 13.69 |
| 128 | 8 | Sequential, either arm | 55.78 ± 33.04 | 55.78 ± 33.04 | — | — |
| 128 | 8 | Conflicting, scoped | 53.85 ± 30.50 | 53.85 ± 30.50 | 25.00 ± 0.00 | 25.00 ± 0.00 |
| 128 | 8 | Conflicting, rolling | 53.85 ± 31.50 | 53.85 ± 31.50 | 25.00 ± 15.31 | 25.00 ± 15.31 |
| 256 | 4 | Sequential, either arm | 32.19 ± 10.34 | 32.19 ± 10.34 | — | — |
| 256 | 4 | Conflicting, scoped | 31.43 ± 10.76 | 31.43 ± 10.76 | 27.50 ± 20.54 | 27.50 ± 20.54 |
| 256 | 4 | Conflicting, rolling | 31.07 ± 9.99 | 31.07 ± 9.99 | 25.00 ± 17.68 | 25.00 ± 17.68 |
| 256 | 8 | Sequential, either arm | 32.19 ± 11.81 | 32.19 ± 11.81 | — | — |
| 256 | 8 | Conflicting, scoped | 32.31 ± 11.14 | 32.31 ± 11.14 | 25.00 ± 8.84 | 25.00 ± 8.84 |
| 256 | 8 | Conflicting, rolling | 31.92 ± 10.41 | 31.92 ± 10.41 | 20.00 ± 11.18 | 20.00 ± 11.18 |

### Curriculum night-phase timing

These phase sums exclude the shared pretraining cost and include both scoped
arms. Curriculum labels follow the recorded, verified run order. Values are mean
± sample SD over five seeds; ratios are paired per seed.

| Dimension | Nights | Curriculum | Eager nights (s) | Compiled nights (s) | Paired speedup |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 128 | 4 | disjoint | 4.82 ± 0.62 | 4.86 ± 2.28 | 1.137 ± 0.391x |
| 128 | 4 | shared | 4.42 ± 0.36 | 4.15 ± 1.16 | 1.127 ± 0.282x |
| 128 | 8 | disjoint | 9.33 ± 1.24 | 9.08 ± 3.74 | 1.149 ± 0.381x |
| 128 | 8 | shared | 8.78 ± 0.82 | 8.59 ± 2.63 | 1.096 ± 0.316x |
| 256 | 4 | disjoint | 9.69 ± 1.14 | 8.14 ± 0.81 | 1.199 ± 0.172x |
| 256 | 4 | shared | 9.34 ± 0.84 | 8.12 ± 0.84 | 1.157 ± 0.121x |
| 256 | 8 | disjoint | 18.96 ± 2.03 | 16.34 ± 1.48 | 1.169 ± 0.168x |
| 256 | 8 | shared | 18.86 ± 1.44 | 16.38 ± 1.64 | 1.158 ± 0.111x |

The maximum paired latest-accuracy difference over all recorded nights was
0.000000 percentage points. Strict tensor parity is verified at the operation
and 64-update regression boundaries described above; accuracy agreement does not
assert that independently pretrained, multi-night parameter trajectories remain
within 1e-6. Compilation/batching is a measured optimization, not an accuracy
improvement or a guarantee that conflicting labels consolidate perfectly.
