# TMT command manual

Command manual is WIP.

## init

(WIP)

## tokenizer-convert

(WIP)

## train

(WIP)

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
