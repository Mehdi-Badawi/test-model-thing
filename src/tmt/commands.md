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

## titans-multisession

```bash
python -m tmt titans-multisession results.json
```

Runs the paired disjoint and shared-entity curricula for up to eight nights and writes
per-seed and aggregate JSON. The defaults use seeds 11, 22, and 33 and clipped
Meta-Titans pretraining. Every trained arm uses 64 slow updates per night.
Use `--seeds 11 22 33 44 55 --arms sleep_kl_scoped sleep_kl_scoped_rolling_lwf`
for the paired five-seed scoped comparison. Without `--arms`, the benchmark runs all arms.
Use `--checkpoint-dir` to save each arm after each completed night and
`--through-night` to stop at a particular night. Continue with `--resume`
and the same checkpoint directory, arms, seeds, and pretraining options.
The default is four nights at dimension 32 on CPU. Use `--device gpu --dim 128`
or `--dim 256` for native Metal, `--through-night 8` for scaling, and
`--chunk-size 8|16|32|64` to choose a fixed compilation bucket. Use
`--wake-batch-size 1|2|4|8` to batch independent presentations (default: 1).
Resume also requires the same dimension, chunk size, and Wake batch size.
Use `--checkpoint-chunks` to reduce differentiation memory by recomputing chunk
intermediates during the backward pass. Resume requires the same setting.

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
