# Wave 21 · Unified continual-learning suite v4

## Held-out results

Decoupled EWC had the highest mean night-8 latest recall at **16 updates/night (38.50%)**. CE Replay led at **one shift epoch (35.91%)** and **two shift epochs (42.25%)**. These are descriptive ranks over five seeds. The two pointwise champion contrasts that excluded zero both favored CE Replay at two shift epochs. All six champion contrasts against Online spanned zero.

| Item | Value |
| --- | --- |
| Base | `891610c0a55409c075c7c63ff8c27bc661bd1627` |
| Frozen code | `61527b1a0fbdc6e1ba543683ee470064c9f56e4e` |
| Held-out seeds | 495, 506, 517, 528, 539 |
| Host R WSL1 CPU pytest | 269 passed in 657.85 s (10:57), 0 failed, 0 skipped |
| Held-out batch wall time | 1,752 s |
| Distinct trajectories | 320 |
| Adapter night checks | 320, each with exactly `0.0` maximum absolute detach-logit delta |
| Maximum parameter gap | 4.647286% |
| Timing-free summary SHA-256 | `c6957b031452abc82f800a27b9670da7f06fdcde916d7978f82ec9b003496ba6` |
| Timing-free content SHA-256 | `14133bf0060211e4c2df923c444a2ac72dd300822dab85735e84c1293847414f` |

## Frozen comparison

The matrix keeps v3's causal byte documents, 32-update warmup, eight nights, and probes held out by prompt format. Each night introduces 16 facts and revises 16. Every architecture starts each arm from the same seed-specific warmup. The four two-layer architectures are tmt0, tmt1, gdn, and cms. Each slow update has 16 lanes and eight targets per lane. A complete document spans two windows.

- **Online and replay baselines.** Online uses incoming documents. CE Replay and Full Sleep Uniform KL give half the lanes to a 64-document reservoir. Full Sleep captures slow-plus-fast teacher and arrival logits on the retained documents and the complete incoming stream, then applies both KL losses at unit weight during the matched slow updates. Wake scoring advances zero optimizer steps.
- **Decoupled EWC.** Fit the diagonal empirical Fisher as the mean of squared per-document CE gradients on the 64 warmup documents. After each AdamW step, pull each coordinate toward the warmup reference by the step's learning rate times the Fisher times 50,000, capped at one.
- **Modular Adapter.** Optimize a rank-eight decoder residual while keeping the base weights and base optimizer step frozen. The nightly runtime guard compares detached logits with the warmup logits and raises `RuntimeError` on any nonzero delta, base parameter change, or base optimizer-step change.
- **Selective Rolling LwF.** Port the VPS `replay12-strong` settings from freeze `fa48a20`, confirmed at `a590dd7`. KL weight is 2, opposition-mask gamma is 2, and the origin teacher gets 10% of the KL after night 1. The frozen source reserved 12 of 64 single-target slots for replay and selected rare observed targets. This matrix uses the same fraction at matched updates, with three replay lanes out of 16. It uses whole-document replay from six history documents selected by their rarest observed targets. The warmup prefills the pool, and later arrivals replace matching single-token revisions at the buffer boundary. The epoch-matched cycle rounds replay up to 16 lanes per 64 incoming documents so all optimizer windows remain full and shift exposure is exact.
- **Token-ID-Agnostic Salience Micro-Replay.** The Wave 18 TemporalWiki freeze `1fa8e1f9` defined salience in `temporal_wiki_micro_replay.py` with fixed offsets. The Wave 20 freeze `5057e4b` moved adaptive offsets into `temporal_wiki_adaptive_salience.py`. V4 transfers pooled contextual association and removes both kinds of offsets. The scorer subtracts `1` from the contextual pair and target-marginal counts for the scored document. The denominator `contexts[token] + 3` still includes that document in the per-context-token document count. The scorer pools support over every observed context token and subtracts marginal prevalence. The whole-document score uses the strongest next-target contribution. Admission keeps up to five salience-ranked documents plus seeded background fill in a six-document buffer. Historical lanes use fourfold CE weight, as in the TemporalWiki replay configuration. Admission uses opaque token equality and observed context/target pairs. The vocabulary relabeling test covers scorer input IDs including the stop ID, and a second check verifies identical replay selection after relabeling the byte documents. This transfer uses the v3 byte corpus and evaluates recall.

The cited commits `fa48a20`, `a590dd7`, `1fa8e1f9`, and `5057e4b` reside on sibling swarm branches outside this branch's Git object graph.

### Budget per night

| Method | 16 updates/night · updates / incoming / replay | 1 shift epoch · updates / incoming / replay | 2 shift epochs · updates / incoming / replay |
| --- | --- | --- | --- |
| Online | 16 / 128 / 0 | 8 / 64 / 0 | 16 / 128 / 0 |
| 1:1 CE Replay | 16 / 64 / 64 | 16 / 64 / 64 | 32 / 128 / 128 |
| Full Sleep Uniform KL | 16 / 64 / 64 | 16 / 64 / 64 | 32 / 128 / 128 |
| Decoupled EWC | 16 / 128 / 0 | 8 / 64 / 0 | 16 / 128 / 0 |
| Modular Adapter | 16 / 128 / 0 | 8 / 64 / 0 | 16 / 128 / 0 |
| Selective Rolling LwF | 16 / 104 / 24 | 10 / 64 / 16 | 20 / 128 / 32 |
| Token-ID-Agnostic Salience Micro-Replay | 16 / 103 / 25 | 10 / 64 / 16 | 20 / 128 / 32 |

The update-matched view fixes 2,048 optimizer targets per method per night. The epoch-matched views give every incoming document one or two exposures. Any repeated budget path for a method shares the same trajectory. Replay intensity, loss weighting, and wake or teacher work can differ at a matched boundary.

## Paired 95% Student-t intervals

For each seed, average latest recall over the same four architectures and subtract the paired baseline. Each cell is the mean difference in percentage points followed by the two-sided pointwise 95% interval, using a Student-t critical value of 2.776445 and the sample standard deviation of the five differences. All intervals are nominal.

| Budget | Champion | vs Online (pp) | vs CE Replay (pp) |
| --- | --- | --- | --- |
| 16 updates/night | Selective Rolling LwF | +0.81 [-4.26, +5.88] | +1.03 [-2.80, +4.86] |
| 16 updates/night | Token-ID-Agnostic Salience Micro-Replay | -0.88 [-5.22, +3.47] | -0.66 [-3.79, +2.48] |
| 1 shift epoch | Selective Rolling LwF | +0.44 [-6.34, +7.21] | -2.22 [-8.66, +4.22] |
| 1 shift epoch | Token-ID-Agnostic Salience Micro-Replay | -1.84 [-7.91, +4.22] | -4.50 [-9.80, +0.80] |
| 2 shift epochs | Selective Rolling LwF | +3.19 [-1.48, +7.86] | -2.94 [-5.01, -0.87] |
| 2 shift epochs | Token-ID-Agnostic Salience Micro-Replay | +0.62 [-4.64, +5.89] | -5.50 [-9.32, -1.68] |

At night 8, the same paired calculation gives these secondary cohort intervals.

| Budget | Champion | Retained vs Online | Retained vs CE Replay | Updated vs Online | Updated vs CE Replay |
| --- | --- | --- | --- | --- | --- |
| 16 updates/night | Selective Rolling LwF | +4.38 [+0.47, +8.28] | +0.59 [-1.84, +3.01] | -15.94 [-25.18, -6.69] | -0.62 [-16.89, +15.64] |
| 16 updates/night | Token-ID-Agnostic Salience Micro-Replay | +1.60 [-1.06, +4.27] | -2.19 [-3.81, -0.57] | -12.50 [-22.77, -2.23] | +2.81 [-16.70, +22.33] |
| 1 shift epoch | Selective Rolling LwF | +1.72 [-5.72, +9.16] | -1.41 [-7.54, +4.73] | -4.69 [-18.74, +9.37] | -5.00 [-21.77, +11.77] |
| 1 shift epoch | Token-ID-Agnostic Salience Micro-Replay | -1.84 [-7.59, +3.91] | -4.96 [-9.54, -0.38] | -0.94 [-12.30, +10.42] | -1.25 [-21.24, +18.74] |
| 2 shift epochs | Selective Rolling LwF | +5.82 [+2.34, +9.30] | -0.16 [-2.12, +1.81] | -10.62 [-22.54, +1.29] | -16.25 [-22.48, -10.02] |
| 2 shift epochs | Token-ID-Agnostic Salience Micro-Replay | +0.74 [-2.19, +3.67] | -5.23 [-7.70, -2.76] | +0.62 [-11.69, +12.94] | -5.00 [-18.68, +8.68] |

## Recall by budget and horizon

Cells are averages of seed means, with equal weight for the four architectures within each seed. The reversal denominator is the set of updated facts whose obsolete value beat the latest value before training that night. Undefined architecture-level reversal rates are omitted from the corresponding seed mean. Latest, retained, new, updated, and obsolete are four-choice probe accuracy.

### Night 4 · 16 updates/night

| Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 39.32 | 31.80 | 53.12 | 55.62 | 30.00 | 58.65 |
| 1:1 CE Replay | 38.91 | 38.98 | 38.12 | 39.38 | 34.38 | 39.60 |
| Full Sleep Uniform KL | 36.04 | 36.80 | 31.56 | 37.50 | 29.69 | 35.37 |
| Decoupled EWC | 42.50 | 35.31 | 55.94 | 57.81 | 25.62 | 65.47 |
| Modular Adapter | 35.42 | 33.36 | 40.94 | 38.12 | 30.31 | 42.13 |
| Selective Rolling LwF | 37.92 | 38.05 | 37.19 | 38.12 | 38.75 | 28.81 |
| Token-ID-Agnostic Salience Micro-Replay | 37.55 | 32.34 | 49.38 | 46.56 | 28.12 | 54.75 |

### Night 4 · 1 shift epoch

| Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 35.73 | 35.70 | 35.31 | 36.25 | 35.31 | 40.48 |
| 1:1 CE Replay | 38.91 | 38.98 | 38.12 | 39.38 | 34.38 | 39.60 |
| Full Sleep Uniform KL | 36.04 | 36.80 | 31.56 | 37.50 | 29.69 | 35.37 |
| Decoupled EWC | 40.62 | 41.48 | 37.19 | 40.62 | 36.56 | 33.35 |
| Modular Adapter | 33.85 | 34.92 | 29.06 | 34.38 | 32.50 | 31.47 |
| Selective Rolling LwF | 35.73 | 37.97 | 28.44 | 34.06 | 39.06 | 18.97 |
| Token-ID-Agnostic Salience Micro-Replay | 35.16 | 33.83 | 36.88 | 38.75 | 31.56 | 41.39 |

### Night 4 · 2 shift epochs

| Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 39.32 | 31.80 | 53.12 | 55.62 | 30.00 | 58.65 |
| 1:1 CE Replay | 46.20 | 41.02 | 54.69 | 58.44 | 20.94 | 63.27 |
| Full Sleep Uniform KL | 41.98 | 41.02 | 40.00 | 47.81 | 31.56 | 47.59 |
| Decoupled EWC | 42.50 | 35.31 | 55.94 | 57.81 | 25.62 | 65.47 |
| Modular Adapter | 35.42 | 33.36 | 40.94 | 38.12 | 30.31 | 42.13 |
| Selective Rolling LwF | 41.77 | 40.16 | 41.56 | 48.44 | 35.31 | 42.40 |
| Token-ID-Agnostic Salience Micro-Replay | 39.43 | 32.11 | 55.00 | 53.12 | 24.38 | 62.19 |

### Night 8 · 16 updates/night

| Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 36.12 | 32.70 | 53.75 | 45.94 | 31.88 | 52.31 |
| 1:1 CE Replay | 35.91 | 36.48 | 36.56 | 30.62 | 41.25 | 31.16 |
| Full Sleep Uniform KL | 35.69 | 36.21 | 34.06 | 33.12 | 34.69 | 28.06 |
| Decoupled EWC | 38.50 | 34.73 | 60.62 | 46.56 | 27.19 | 57.55 |
| Modular Adapter | 33.22 | 33.52 | 34.06 | 30.00 | 30.31 | 32.19 |
| Selective Rolling LwF | 36.94 | 37.07 | 42.81 | 30.00 | 38.44 | 28.64 |
| Token-ID-Agnostic Salience Micro-Replay | 35.25 | 34.30 | 44.69 | 33.44 | 34.06 | 35.17 |

### Night 8 · 1 shift epoch

| Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 33.25 | 33.36 | 35.31 | 30.31 | 34.38 | 39.50 |
| 1:1 CE Replay | 35.91 | 36.48 | 36.56 | 30.62 | 41.25 | 31.16 |
| Full Sleep Uniform KL | 35.69 | 36.21 | 34.06 | 33.12 | 34.69 | 28.06 |
| Decoupled EWC | 35.75 | 36.21 | 38.44 | 29.38 | 39.38 | 32.63 |
| Modular Adapter | 33.34 | 34.92 | 30.00 | 24.06 | 29.38 | 24.46 |
| Selective Rolling LwF | 33.69 | 35.08 | 30.62 | 25.62 | 34.38 | 19.96 |
| Token-ID-Agnostic Salience Micro-Replay | 31.41 | 31.52 | 32.50 | 29.38 | 33.44 | 26.37 |

### Night 8 · 2 shift epochs

| Method | Latest % | Retained % | New % | Updated % | Obsolete % | Reversed % |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 36.12 | 32.70 | 53.75 | 45.94 | 31.88 | 52.31 |
| 1:1 CE Replay | 42.25 | 38.67 | 61.56 | 51.56 | 28.75 | 60.06 |
| Full Sleep Uniform KL | 38.12 | 37.11 | 45.00 | 39.38 | 36.88 | 32.85 |
| Decoupled EWC | 38.50 | 34.73 | 60.62 | 46.56 | 27.19 | 57.55 |
| Modular Adapter | 33.22 | 33.52 | 34.06 | 30.00 | 30.31 | 32.19 |
| Selective Rolling LwF | 39.31 | 38.52 | 49.69 | 35.31 | 38.12 | 33.89 |
| Token-ID-Agnostic Salience Micro-Replay | 36.75 | 33.44 | 53.44 | 46.56 | 25.31 | 57.79 |

### Night 8 latest recall by architecture

| Architecture | Method | 16 updates/night | 1 shift epoch | 2 shift epochs |
| --- | --- | --- | --- | --- |
| tmt0 | Online | 38.12% | 37.00% | 38.12% |
| tmt0 | 1:1 CE Replay | 38.38% | 38.38% | 47.50% |
| tmt0 | Full Sleep Uniform KL | 38.50% | 38.50% | 41.38% |
| tmt0 | Decoupled EWC | 41.00% | 37.00% | 41.00% |
| tmt0 | Modular Adapter | 33.00% | 34.62% | 33.00% |
| tmt0 | Selective Rolling LwF | 39.25% | 36.62% | 42.38% |
| tmt0 | Token-ID-Agnostic Salience Micro-Replay | 35.88% | 32.12% | 39.75% |
| tmt1 | Online | 37.38% | 34.12% | 37.38% |
| tmt1 | 1:1 CE Replay | 37.25% | 37.25% | 47.38% |
| tmt1 | Full Sleep Uniform KL | 38.00% | 38.00% | 43.00% |
| tmt1 | Decoupled EWC | 40.88% | 36.50% | 40.88% |
| tmt1 | Modular Adapter | 33.50% | 33.12% | 33.50% |
| tmt1 | Selective Rolling LwF | 38.38% | 35.38% | 40.88% |
| tmt1 | Token-ID-Agnostic Salience Micro-Replay | 37.00% | 32.38% | 39.88% |
| gdn | Online | 32.38% | 30.62% | 32.38% |
| gdn | 1:1 CE Replay | 34.38% | 34.38% | 37.50% |
| gdn | Full Sleep Uniform KL | 36.00% | 36.00% | 33.62% |
| gdn | Decoupled EWC | 39.38% | 36.62% | 39.38% |
| gdn | Modular Adapter | 33.75% | 32.50% | 33.75% |
| gdn | Selective Rolling LwF | 37.88% | 31.88% | 38.00% |
| gdn | Token-ID-Agnostic Salience Micro-Replay | 34.50% | 31.38% | 34.00% |
| cms | Online | 36.62% | 31.25% | 36.62% |
| cms | 1:1 CE Replay | 33.62% | 33.62% | 36.62% |
| cms | Full Sleep Uniform KL | 30.25% | 30.25% | 34.50% |
| cms | Decoupled EWC | 32.75% | 32.88% | 32.75% |
| cms | Modular Adapter | 32.62% | 33.12% | 32.62% |
| cms | Selective Rolling LwF | 32.25% | 30.88% | 36.00% |
| cms | Token-ID-Agnostic Salience Micro-Replay | 33.62% | 29.75% | 33.38% |

## Retained memory

Retained bytes count the logical tensor and replay payload at the end of each night before probing. The total includes parameters, live optimizer and recurrent tensors, retained prior or anchor state, replay RNG bookkeeping, and the persistent fast decoder allocation where present. The adapter's frozen base parameters enter the total once. Both rolling teachers are present across nights, and identical origin and rolling tensors on the first night count once. The salience pool includes both its scores and tie-breaking keys. Python object overhead, allocator overhead, and peak RSS are outside this accounting.

The tables report night-8 means across architectures and seeds for each budget. The final column sums materialized wake or teacher recurrent tensors separately from across-night retention.

Salience Micro-Replay's auxiliary byte ratio of 5.67% (200 B / 3,528 B) reflects CE Replay's 2,504 B of Mersenne Twister RNG state and arrival-count bookkeeping, as well as the six-document Salience buffer versus the 64-document CE Replay reservoir. The ratio describes these measured configurations.

The budget schedules leave different recurrent state layouts across the final lanes. This accounts for the small changes in total retained bytes across budgets (1,377,992 / 1,375,704 / 1,375,184 B for Salience and 2,188,476 / 2,185,668 / 2,185,668 B for Rolling). Auxiliary bytes stay constant for each method.

### 16 updates/night

| Method | Total B | Total / Online | Auxiliary B | Aux / CE | Aux / Full Sleep | Temporary tensor B |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 1,373,424 | 1.000× | 0 | 0.00% | 0.00% | 0 |
| 1:1 CE Replay | 1,379,136 | 1.004× | 3,528 | 100.00% | 2.61% | 0 |
| Full Sleep Uniform KL | 1,510,720 | 1.100× | 135,112 | 3829.71% | 100.00% | 2,105,344 |
| Decoupled EWC | 2,175,768 | 1.584× | 802,344 | 22742.18% | 593.84% | 0 |
| Modular Adapter | 500,616 | 0.365× | 0 | 0.00% | 0.00% | 0 |
| Selective Rolling LwF | 2,188,476 | 1.593× | 811,308 | 22996.26% | 600.47% | 124,928 |
| Token-ID-Agnostic Salience Micro-Replay | 1,377,992 | 1.003× | 200 | 5.67% | 0.15% | 0 |

### 1 shift epoch

| Method | Total B | Total / Online | Auxiliary B | Aux / CE | Aux / Full Sleep | Temporary tensor B |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 1,373,424 | 1.000× | 0 | 0.00% | 0.00% | 0 |
| 1:1 CE Replay | 1,379,136 | 1.004× | 3,528 | 100.00% | 2.61% | 0 |
| Full Sleep Uniform KL | 1,510,720 | 1.100× | 135,112 | 3829.71% | 100.00% | 2,105,344 |
| Decoupled EWC | 2,175,768 | 1.584× | 802,344 | 22742.18% | 593.84% | 0 |
| Modular Adapter | 500,616 | 0.365× | 0 | 0.00% | 0.00% | 0 |
| Selective Rolling LwF | 2,185,668 | 1.591× | 811,308 | 22996.26% | 600.47% | 124,928 |
| Token-ID-Agnostic Salience Micro-Replay | 1,375,704 | 1.002× | 200 | 5.67% | 0.15% | 0 |

### 2 shift epochs

| Method | Total B | Total / Online | Auxiliary B | Aux / CE | Aux / Full Sleep | Temporary tensor B |
| --- | --- | --- | --- | --- | --- | --- |
| Online | 1,373,424 | 1.000× | 0 | 0.00% | 0.00% | 0 |
| 1:1 CE Replay | 1,379,136 | 1.004× | 3,528 | 100.00% | 2.61% | 0 |
| Full Sleep Uniform KL | 1,510,720 | 1.100× | 135,112 | 3829.71% | 100.00% | 2,105,344 |
| Decoupled EWC | 2,175,768 | 1.584× | 802,344 | 22742.18% | 593.84% | 0 |
| Modular Adapter | 500,616 | 0.365× | 0 | 0.00% | 0.00% | 0 |
| Selective Rolling LwF | 2,185,668 | 1.591× | 811,308 | 22996.26% | 600.47% | 124,928 |
| Token-ID-Agnostic Salience Micro-Replay | 1,375,184 | 1.001× | 200 | 5.67% | 0.15% | 0 |

## Reproduction and artifact hashes

The PowerShell launcher targets Windows hosts with WSL. For a new run, invoke it once from a clean checkout that contains the parameterized launcher and pass that checkout's full HEAD SHA as `-Freeze`. It checks the SHA and clean tree before starting and again after merge. It reserves the ignored run directory and starts one WSL CPU process per seed. The tracked CLI verifies protocol equality and full seed coverage, recomputes the parameter gap and endpoint summaries, and writes the reports atomically.

Set `TMT_PYTHON` to the Python executable, `TMT_GXX_BIN` to the compiler bin directory, `MLX_CPU_CACHE_DIR` to the MLX CPU cache location, and `TMT_TMPDIR` to a writable temporary directory. All four values must be absolute paths in the default WSL distribution. The launcher reads these variables by default. The corresponding parameters take precedence when supplied.

```powershell
./scripts/run-cl-suite-v4.ps1 -Freeze (git rev-parse HEAD) `
    -Python $env:TMT_PYTHON -GxxBin $env:TMT_GXX_BIN `
    -MlxCpuCacheDir $env:MLX_CPU_CACHE_DIR -TmpDir $env:TMT_TMPDIR
```

To recompute the merged report from existing shards without training, invoke `cl-suite-v4 merge` with the five shard paths and a new output path.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m tmt cl-suite-v4 merge \
  runs/cl-suite-v4-held-out/seed-{495,506,517,528,539}.json \
  --json runs/cl-suite-v4-held-out/rebuilt.json
```

The summary SHA-256 hashes the canonical JSON endpoint summaries. The content SHA-256 also covers all nightly scientific rows, the freeze, and the protocol. Both omit wall time. Merging the archived shards in reverse order reproduced the JSON byte for byte. The batch duration measures elapsed time across the concurrent processes, while the merged timing field sums their individually measured runtimes.

All files below are under the ignored directory `runs/cl-suite-v4-held-out/`. Their SHA-256 hashes identify the files from the recorded Host R WSL1 execution at `61527b1a0fbdc6e1ba543683ee470064c9f56e4e`, including the original generated `launch.sh`.

| Artifact | SHA-256 |
| --- | --- |
| `batch-wall-seconds.txt` | `e6dabd8143e5d87a55f5bbeb7bd349b462f52f063258c03914eb6a6cd35fd600` |
| `launch.sh` | `b22f88ad3662dea2835db025a0360bf24e5a868c4eb3b5b3d2d93bb65958618b` |
| `merge.log` | `239503b609caa149b3c4b57d27f1ca5dd719504eef8a7fa85664d7e3fb188a84` |
| `merged.json` | `b38892cf8a67ee946fac98f598942a56420127da4dcb7897aad438641b06cdda` |
| `merged.md` | `c102eb005e1a0f96fa46df47422dbf929c0d49173b42464a843c6cb7770d29e5` |
| `seed-495.json` | `5c24e9fbd28824ab4926c34671f00f9193a8cd441aaf5159099931e115134a1e` |
| `seed-495.log` | `531884a8bbc75c4c4ce93c5c20b1ab5d8526b010fa86b384198d36f3d610cdf7` |
| `seed-506.json` | `a9059966e4825d44663d8671defadf6387e99af2f4abf5eb5d623150abdc0aaa` |
| `seed-506.log` | `d6ee16bada3c247dde6c4fec814a89ecb414572c350158a2d56f63442e5f017d` |
| `seed-517.json` | `45fd9f48957ffb536f571b203b89c6d40e08c87474bfa80967061cf58d7ea9a7` |
| `seed-517.log` | `757168fec21ba94a036ed0b7b54fdcefb32a0652c68951223a65a454e0f9e144` |
| `seed-528.json` | `fd8a60da549fa3d4f1c85e6ecef107d70c4e455fec80f7a93fcef1c829ab1e33` |
| `seed-528.log` | `409af9795b02593a25421b00a936084aa920541e37facda2dcb44bc9f532ab7e` |
| `seed-539.json` | `6ad92058b419d654ba58037b5806a13f54d85416a76ae41df6e94c89308f6c83` |
| `seed-539.log` | `0529e2df9681b2a19f8ab0d12a50de4eda68de20140ce543f1787f97f1e60f80` |

## Audit provenance

Claude audit `R-AUDIT-CLAUDE-UNIFIED-CL-SUITE-V4` reviewed results commit `6edf1684c229713087709dd4d891c9979097524d` and issued **APPROVED WITH RESERVATIONS**, with zero Critical or High findings, one Medium finding (`M1`), and four Low findings (`L1`–`L4`). Its Host R WSL1 CPU pytest run reported `269 passed in 547.24s`.
