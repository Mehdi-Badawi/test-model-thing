# TMT command manual

Command manual is WIP.

## init

(WIP)

## tokenizer-convert

(WIP)

## train

Use `--batch-size B --seq-len T` for up to `B * T` tokens per optimizer update. Both values are positive integers and default to 1. A model JSON can set them under `custom` as `batch_size` and `seq_len`. Resume uses the saved settings unless a flag overrides them.

Each lane reads one document at a time, in seeded file order. A window takes up to `T` consecutive input/target pairs per lane, including the stop target at the end of each document. Short lanes are right-padded and padding contributes no loss. The next document starts on the following update with that lane's state and traces cleared. A data pass starts all lanes from zero. The optimizer updates once per window using the mean loss over real tokens. The update budget, learning-rate schedule, and report intervals count optimizer updates.

### TMT0 eligibility across windows

Let `r = sigmoid(decay)` and `s` be a lane's state. Each real token updates the state to `r * s + embedding[token]`. Its decay eligibility becomes `r * decaytrace + r * (1 - r) * s`, using the previous state. The embedding eligibility for each observed token is multiplied by `r`, then the current token's row receives `+1`. Padding leaves state and eligibility unchanged.

Weights are fixed for the duration of a window. Autodiff follows the recurrence within that window, including the current token's direct embedding gradient. A probe at the initial state multiplies the incoming decay and embedding eligibility to account for history before the window. The block commits the final valid state and updated traces for the next window, with a sparse row per observed lane/token pair. The `(1, 1)` configuration uses the original scalar update.

Version 2 checkpoints store the parameters and optimizer state with the existing single-lane runtime tensor layout. A batched save writes lane zero's runtime fields. Evaluation, generation, and CoLA use fresh scalar state. Resume starts a fresh document pass and can use a different window shape.

Each `loss.jsonl` row has the fields `completed`, `opt_step`, `loss`, `loss_mean`, `loss_components`, `train_bpb`, `train_scored_bytes`, `interval`, `elapsed`, and `updates_per_sec`. `loss` is the last update's loss. `loss_mean` and `loss_components` are means over the interval. `train_bpb` is the online cross-entropy of the interval in bits per byte of the target tokens, and `train_scored_bytes` is the number of target bytes it covers. It excludes stop targets, and it is `null` when the interval has no scored bytes or the loss has no next-token term. Compare `train_bpb` across byte and BPE runs. Do not compare it with `eval.jsonl` scores, which use frozen weights.

## sweep

`tmt sweep GRID OUTPUT --seed SEED [--workers N]` runs one training job per grid candidate.
The default of one worker runs in sequence and stops at the first failure.
With two or more workers, each candidate runs in a fresh process with its own checkpoint directory.

The coordinator updates `results.jsonl` as candidates finish, keeping rows in grid order.
Parallel rows include `run.status`, `run.error`, and `run.elapsed` in seconds.
`sweep.json` reports `complete_with_errors` when some candidates fail.
The sweep selects the successful candidate with the lowest development bits per byte and exits with an error if every candidate fails.

## evaluate

(WIP)

## benchmark

(WIP)

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
