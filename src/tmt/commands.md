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

## distraction-benchmark

Run the Focus → Distraction benchmark locally with Python and MLX. It needs
no dataset, checkpoint, or network connection. All records are generated
from synthetic object IDs and a fixed vocabulary under the repo's MIT license.

```sh
tmt distraction-benchmark --seeds 11 22 33 --output distraction.json
PYTHONPATH=./src python scripts/run_distraction_benchmark.py --seeds 11 22 33
```

The command defaults to seeds 11, 22, and 33, six warmup passes, and twelve
focus passes. Use `--warmup-epochs` (zero or more) and `--focus-epochs` (two
or more) to change the phase lengths. Output goes to stdout or to a new JSON
file with `--output`. Progress goes to stderr. On Host R WSL1, use the
preinstalled CPU environment and set `PATH` to include the compiler shim,
`MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache`, and `TMPDIR=/var/tmp`.

A small TMT0 with a fixed byte BPE vocabulary learns 24 synthetic board
facts after warmup on reserved IDs. Eight board facts receive different
values in the shift. Party chatter uses 16 separate object IDs. Another 16
IDs have the same answer distribution and are held out from training. Two
exam-style prompt templates use disjoint wrappers and share the local
record syntax, status vocabulary, and fact keys. The task measures recall
and revision under changes to the framing of synthetic facts.

For each seed all arms share the immediate 0x checkpoint, including AdamW
state. Each later point is a nested prefix of one fixed incoming stream.
One unit of budget is the actual number of predicted training tokens in
the entire focus phase, including repeated passes. Every nonfrozen arm
processes exactly that many optimizer steps per multiple at 1x, 2x, 5x,
and 10x. Records reset recurrent state and have equal length. The first
token supplies context and all subsequent tokens count toward the budget.

| Arm | Training after focus |
| --- | --- |
| R0 | Frozen reference throughout. |
| FormatControl | Neutral records match the incoming wrappers slot by slot with separate keys and reshuffled values. |
| R1 | Train on every incoming record including chatter and revisions. |
| R2 | Alternate incoming records with rehearsal from the focus phase. Replay replaces noise-only slots so every revision has the same training exposure as R1 and R3. |
| R3 | Weight each incoming record by `exp(min(0, answer_nll - 2))`. The pre-update answer NLL uses the training context and no importance labels. All steps count. |

Answer NLL is in nats per answer token under teacher forcing. Contrastive
margin subtracts target NLL from the equal-length alternative's NLL.
Greedy prefix accuracy checks the entire answer using unconstrained
autoregressive argmax. The report includes all original answers, unchanged
answers, and revised answers as separate score panels. Obsolete reversal
measures the share of revised probes whose greedy answer changes from the
original at 0x to the new value. It is null when no original answer qualified.

For the seen and held-out party probes the report includes answer NLL and
perplexity. The seen cohort is fixed before training so its 0x scores use
the same probes as later points. Noise memorization gain is the increase in
the held-out-minus-seen NLL gap relative to 0x. The importance-filtering ratio
is `exp(stable_nll_0x - stable_nll - max(0, noise_memorization_gain))`. It
starts at 1 and penalizes both deteriorating stable recall and increasing
seen-party advantage. Read it alongside the revision scores.

JSON includes raw per-seed rows, cross-seed means and sample SDs,
per-partition training counts and mean weights, and cumulative training
throughput and evaluation time. Budget counters are monotone. The measured
learning curves can rise or fall between successive budgets.

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
