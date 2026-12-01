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

(WIP)

## evaluate

(WIP)

## benchmark

(WIP)

## titans-consolidate

```bash
python -m tmt titans-consolidate results.json --diagnose-pretraining
```

Runs the synthetic three-tier benchmark locally and writes per-seed and aggregate JSON.
The default run uses seeds 11, 22, and 33. Every trained arm gets 64 slow updates
with 32 queries per update. The frozen Wake arms take zero updates.
`--diagnose-pretraining` adds paired clipping, warmup, and initialization experiments.
Use `--seeds`, `--pretrain-steps`, `--batch-size`, `--eval-count`, and `--sleep-steps`
to change the experiment budget. See the README for the evaluation protocol.

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
