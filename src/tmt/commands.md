# TMT command manual

Command manual is WIP.

## init

(WIP)

## tokenizer-convert

(WIP)

## train

Use `--updates N` for a fixed number of optimizer updates or `--wall-clock-seconds S` for an elapsed training budget. With both flags, training stops at the first limit reached. With neither flag, the default is 10,000 updates.

The timer starts at the training loop and includes data reads, tokenization, and periodic reporting. Model setup and final evaluation and checkpointing are outside the budget. The loop checks the deadline between updates, so an update or periodic report in flight may finish after the deadline. A timed run records its requested budget, completed updates, elapsed training seconds, and stop reason in the manifest.

Use `--batch-size B --seq-len T` for up to `B * T` tokens per optimizer update. Both values are positive integers and default to 1. A model JSON can set them under `custom` as `batch_size` and `seq_len`. Resume uses the saved settings unless a flag overrides them.

Each lane reads one document at a time, in seeded file order. A window takes up to `T` consecutive input/target pairs per lane, including the stop target at the end of each document. Short lanes are right-padded and padding contributes no loss. The next document starts on the following update with that lane's state and traces cleared. A data pass starts all lanes from zero. The optimizer updates once per window using the mean loss over real tokens. The update budget, learning-rate schedule, and report intervals count optimizer updates.

### TMT0 eligibility across windows

Let `r = sigmoid(decay)` and `s` be a lane's state. Each real token updates the state to `r * s + embedding[token]`. Its decay eligibility becomes `r * decaytrace + r * (1 - r) * s`, using the previous state. The embedding eligibility for each observed token is multiplied by `r`, then the current token's row receives `+1`. Padding leaves state and eligibility unchanged.

Weights are fixed for the duration of a window. Autodiff follows the recurrence within that window, including the current token's direct embedding gradient. A probe at the initial state multiplies the incoming decay and embedding eligibility to account for history before the window. The block commits the final valid state and updated traces for the next window, with a sparse row per observed lane/token pair. The `(1, 1)` configuration uses the original scalar update.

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

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
