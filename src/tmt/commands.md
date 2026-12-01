# TMT command manual

Command manual is WIP.

## init

(WIP)

## tokenizer-convert

(WIP)

## train

Use `--updates N` for a fixed number of optimizer updates or `--wall-clock-seconds S` for an elapsed training budget. With both flags, training stops at the first limit reached. With neither flag, the default is 10,000 updates.

The timer starts at the training loop and includes data reads, tokenization, and periodic reporting. Model setup, final sleep consolidation (when configured), evaluation, and checkpointing are outside the budget. The loop checks the deadline between updates, so an update or periodic report in flight may finish after the deadline. A timed run records its requested budget, completed updates, elapsed training seconds, and stop reason in the manifest.

Use `--batch-size B --seq-len T` for up to `B * T` tokens per optimizer update. Both values are positive integers and default to 1. A model JSON can set them under `custom` as `batch_size` and `seq_len`. Resume uses the saved settings unless a flag overrides them.

Each lane reads one document at a time, in seeded file order. A window takes up to `T` consecutive input/target pairs per lane, including the stop target at the end of each document. Short lanes are right-padded and padding contributes no loss. The next document starts on the following update with that lane's state and traces cleared. A data pass starts all lanes from zero. The optimizer updates once per window using the mean loss over real tokens. The update budget, learning-rate schedule, and report intervals count optimizer updates.

### TMT0 eligibility across windows

Let `r = sigmoid(decay)` and `s` be a lane's state. Each real token updates the state to `r * s + embedding[token]`. Its decay eligibility becomes `r * decaytrace + r * (1 - r) * s`, using the previous state. The embedding eligibility for each observed token is multiplied by `r`, then the current token's row receives `+1`. Padding leaves state and eligibility unchanged.

Weights are fixed for the duration of a window. Autodiff follows the recurrence within that window, including the current token's direct embedding gradient. A probe at the initial state multiplies the incoming decay and embedding eligibility to account for history before the window. The block commits the final valid state and updated traces for the next window, with a sparse row per observed lane/token pair. The `(1, 1)` configuration uses the original scalar update.

TMT1 follows the same window and reset semantics. Its retention and write gates vary by token, so each trace contribution is weighted by the retention gates at subsequent valid positions in that lane. The probe carries all four gate eligibilities and the sparse embedding eligibility across windows. Wake/sleep training uses `(1, 1)` because it records one observed target and context per arrival.

Version 2 checkpoints store the parameters and optimizer state with the existing single-lane runtime tensor layout. A batched save writes lane zero's runtime fields. Evaluation, generation, and CoLA use fresh scalar state. Resume starts a fresh document pass and can use a different window shape.

Each `loss.jsonl` row has the fields `completed`, `opt_step`, `loss`, `loss_mean`, `loss_components`, `train_bpb`, `train_scored_bytes`, `interval`, `elapsed`, and `updates_per_sec`. `loss` is the last update's loss. `loss_mean` and `loss_components` are means over the interval. `train_bpb` is the online cross-entropy of the interval in bits per byte of the target tokens, and `train_scored_bytes` is the number of target bytes it covers. It excludes stop targets, and it is `null` when the interval has no scored bytes or the loss has no next-token term. Compare `train_bpb` across byte and BPE runs. Do not compare it with `eval.jsonl` scores, which use frozen weights.

## sweep

Sweep candidates each get the same `--updates` and/or `--wall-clock-seconds` limits as `train`. Use a time-only limit and the same reporting intervals to compare architectures by elapsed training time. Timed rows in `results.jsonl` include each candidate's elapsed training time, completed updates, and stop reason alongside its development BPB.

## evaluate

(WIP)

## benchmark

```sh
tmt benchmark model.safetensors scores.json --cola-data data/cola/dev.tsv --seeds 11 22 33
```

Use `--seed N` for the original single-run JSON with `bpb` and `cola` fields. With `--seeds`, BPB is shared because it uses the same frozen checkpoint. Each seed independently initializes a CoLA classifier over the same contiguous split. The report includes each seed's confusion counts and Matthews correlation coefficient (MCC) for train and held-out data at every epoch. Aggregates contain `mean`, sample `std`, and the number of defined values `n`. Sample standard deviation is `null` with fewer than two observations.

## cl-benchmark

```sh
tmt cl-benchmark cl.json --config model.json --seeds 11 22 33 --warmup-updates 2048 --updates 1024
tmt cl-benchmark timed.json --checkpoint model.safetensors --seed 11 --wall-clock-seconds 10
```

The suite generates synthetic code assignments to fictional entities. Each seed independently partitions names into unchanged, new, and updated facts, with balanced candidate values in each partition. The warm-up stream contains unchanged facts and the old assignments for updated facts. The shift stream contains new facts and replacement assignments. Held-out stream sentences and forced-choice probes each use their own wording. Neither wording appears in the training streams. The dataset tests retention and adaptation on a controlled domain.

Every arm starts from the same per-seed warmed parameters and optimizer step. A fresh model is initialized per seed with `--config` or the bundled settings. `--checkpoint` starts each seed from the same parameters and optimizer state and supports both byte and BPE tokenizers. Use `--warmup-updates 0` to skip training on the prior stream.

| Arm | Update procedure |
| --- | --- |
| R0 | Frozen reference |
| R1 | Continue training on shift clauses |
| R2 | Alternate one shift clause with one prior-stream clause, sharing the same total update or time limit |
| R3 | Train only the low-rank decoder residual, with a frozen encoder, recurrent blocks, and base decoder. Set its rank with `--rank` |
| FormatControl | Train on unchanged prior clauses at each corresponding shift slot, with the same template, byte length, and target value |

Fixed-budget runs default to 1,024 updates per active arm. Time-only runs let each arm complete as many updates as it can within the given seconds. If both limits are set, the first one reached applies. Arm timing includes resets and synchronized training steps and excludes tokenization, warm-up, adapter initialization, and before/after evaluation. Reported replay updates count only prior-stream steps in R2. BPE clause lengths can vary in tokens, and a budget can end mid-clause. Use fixed updates for reproducible scores and keep device, tokenizer, and model settings fixed across repetitions.

The JSON report contains per-seed `before` scores and each arm's `after` scores, budget usage, and trainable parameter count. It also includes cross-seed means and sample standard deviations. Each partition reports held-out bits per byte (BPB), mean target-span negative log-likelihood (NLL) in nats, mean forced-choice margin, and recall. For scoring, prompt, value (with its leading space), and punctuation are tokenized separately to give target spans exact boundaries in BPE. BPB excludes the first token, which has no left context. A positive margin means the correct value has lower NLL than the alternative. For updated facts, the alternative is the obsolete value. Ties count as misses.

`forgetting_delta` is unchanged BPB after minus before. `acquisition_delta` is new BPB after minus before. The obsolete reversal rate counts updated facts that strictly preferred the old value before and strictly prefer the new value after, divided by the number that preferred the old value before. It is `null` when there were no such facts. Compare R1 with FormatControl to see how much the factual scores move when template, target frequencies, and update budget are held fixed while the subject–value associations differ.

### Wave 3 comparison matrix

```bash
PYTHONPATH=./src python -m tmt.runtime.cl_matrix --json cl-matrix.json
```

The module prints a Markdown comparison and optionally saves the per-seed measurements and aggregates as JSON. It defaults to seeds `11 22 33`, 1,824 prior-stream warmup updates per architecture, and 912 optimizer updates per active arm. The frozen R0 reference uses zero optimizer updates. Both architectures use the same byte corpus, TMT0 loss, `dim=64`, `layers=2`, `spread=16`, learning rate `0.002`, and `(B, T) = (1, 1)`. Each arm starts from its architecture's warmup weights and optimizer state. The optional `--seeds`, `--warmup-updates`, and `--updates` flags support shorter runs. The update budget must be a positive multiple of 38 so R2 uses equally many old and shift updates.

FormatControl Δ BPB subtracts the paired control's forgetting Δ from the arm's forgetting Δ on each seed. Online arms use the same architecture's old-stream-only control. Each sleep arm has a prior-reservoir control with the same wake history and sleep update budget. Sleep scores use the consolidated weights after the fast decoder residual is cleared.

Arm timing includes synchronized post-warmup adaptation and excludes held-out evaluation and shared warmup. For each sleep arm this includes 304 prior wake arrivals, one shift wake arrival per budgeted update, and the slow optimizer steps. The parameter column counts weights updated by the optimizer. Each sleep arm also adapts a temporary 16,448-parameter fast decoder during wake. The JSON records both counts and the wake and sleep timings. The Markdown reports sample standard deviations and marks any reversal rate with fewer contributing seeds.

## cl-suite

```sh
PYTHONPATH=./src python -m tmt cl-suite --markdown runs/cl-suite.md
```

Runs a fixed-budget synthetic fact-shift comparison at dimension 128, two layers, and `(B, T) = (16, 8)`.
All five architectures run Online, 1:1 CE Replay, Wake-to-Sleep Uniform KL, Plain LwF, and Selective Conflict-Masked LwF.
TMT0 also runs K=8 TBPTT and a rank-8 detachable adapter from the same warmup reference.

| Option | Default | Effect |
| --- | --- | --- |
| `--seeds N [N ...]` | `11 22 33 44 55` | Use distinct seeds for paired trials. |
| `--warmup-updates N` | `32` | Prior-stream optimizer updates per architecture and seed. |
| `--shift-updates N` | `16` | Adaptation optimizer updates per method and seed. |
| `--json PATH` | `runs/cl-suite.json` | Save strict JSON with per-seed rows, accounting checks, and summary statistics. |
| `--markdown PATH` | Unset | Also save the Markdown table printed to standard output. |

Both update counts must be positive and even so each run consumes complete two-window documents.
Every adaptation update optimizes 128 real targets, including stop targets, and the JSON records wake arrivals separately.
The Markdown table uses sample standard deviation across seeds. See [the suite protocol and results](../../docs/integrated-cl-suite-v2.md).

## cl-suite-v3

```sh
PYTHONPATH=./src python -m tmt cl-suite-v3 --markdown runs/cl-suite-v3.md
```

Run all six methods on seven architecture configurations with matched optimizer steps,
one full shift epoch, and two full shift epochs. The default eight-night trajectory reports
both nights 4 and 8. JSON and optional Markdown are each replaced atomically.

| Option | Default | Effect |
| --- | --- | --- |
| `--seeds N [N ...]` | `99 110 121 132 143` | Use distinct seeds for paired trials. |
| `--nights {4,8}` | `8` | Stop at the specified night. |
| `--json PATH` | `runs/cl-suite-v3.json` | Save every night, per-seed outcomes, and endpoint summaries. |
| `--markdown PATH` | Unset | Save the endpoint tables printed to standard output. |

## cl-suite-v4

```sh
PYTHONPATH=./src python -m tmt cl-suite-v4 run --seeds 11 --nights 4 --json runs/v4-seed-11.json
PYTHONPATH=./src python -m tmt cl-suite-v4 merge runs/v4-seed-11.json --json runs/v4-dev.json
```

Run seven methods across four architectures at matched updates and matched shift epochs.
Create the output directory before running either command. Use `--markdown PATH` to
save the endpoint tables. A held-out shard requires eight nights and the full
`--freeze SHA` checked in PowerShell before and after the batch. Keep each shard in a
new output file.

On Host R, run `./scripts/run-cl-suite-v4.ps1 -Freeze <full SHA>` from the frozen
checkout for the one-shot five-seed batch and merge. The launcher reserves one
ignored output directory before starting any shard.

Compare night 8 latest recall under each budget using an equal mean across the
four architectures per seed. For each champion, pair the five seed means with
Online and CE Replay and report pointwise two-sided 95% Student-t intervals on
the differences. Night 4 and the retention, learning, and revision measures
provide secondary comparisons.

Merge checks the protocol, horizon, freeze, and unique seed coverage. It recomputes
the parameter gap and endpoint summaries from the raw nights and replaces reports
atomically. The summary and content SHA-256 fields exclude wall times, and the
source shard hashes identify the exact input files.

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
