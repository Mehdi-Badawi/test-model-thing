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
PYTHONPATH=./src python -m tmt distraction-benchmark --seeds 11 22 33 --output distraction.json
PYTHONPATH=./src python -m tmt distraction-benchmark --seeds 44 55 --arms R5 R7 R7_ungated_backfill --matched-syntax --output matched.json
```

The command defaults to seeds 11, 22, and 33, six warmup passes, and twelve
focus passes. Use `--warmup-epochs` (zero or more) and `--focus-epochs` (two
or more) to change the phase lengths. Use `--arms` to select a subset or
to include the opt-in `R7_ungated_backfill` control.
Output goes to stdout or to a new JSON file with `--output`. Both use strict
JSON, with non-finite values represented as `null`. Metric summaries use
finite values and report their count. Progress goes to stderr.

A small TMT0 with a fixed byte BPE vocabulary learns 24 synthetic board
facts after warmup on reserved IDs. Eight board facts receive different
values in the shift. Party chatter uses 16 separate object IDs. Another 16
IDs have the same answer distribution and are held out from training. Two
exam-style prompt templates use disjoint wrappers and share the local
record syntax, status vocabulary, and fact keys. The task measures recall
and revision under changes to the framing of synthetic facts.

With `--matched-syntax`, incoming chatter uses the revision wrapper. Every
chatter prompt then differs from a revision prompt only in the entity token.
The corresponding neutral control slots match the new wrapper. The tokenizer,
warmup, focus, entity IDs, answers, stream order, and probes are paired across
the two conditions. Entity IDs are atomic BPE tokens in the scored prompts.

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
| R4 | Sleep KL. Train during wake, then replay recent arrivals and focus examples. Add forward KL from the frozen post-focus model on focus replay. |
| R5 | Salience-gated Sleep KL. Use the R4 schedule with a frozen-model context-surprisal cutoff for recent replay. |
| R6 | Elastic Anchor + Sleep KL. Add a squared distance penalty on the post-focus parameters during R4 sleep updates. |
| R7 | Dual-Gated Wake + Sleep KL. Use the same cutoff for wake arrivals and for recent replay, with focus replay filling spare slots. |
| R7_ungated_backfill | Preserve R7's revision and focus replay schedule and add the arrivals from R5's ungated wake draw that R7 skipped. |

The sleep arms share a 24-arrival cycle. A seeded draw chooses 12 wake
records for cross-entropy training in arrival order. The remaining 12
update slots are sleep replay. A separate seeded order selects up to six
recent records from the 24 arrivals, and a draw from distinct focus
records fills all other sleep slots. Sleep alternates replay sources while
both are available. Each focus replay token uses cross-entropy plus
`KL(teacher || student)` with weight 1 and temperature 1. The frozen
teacher is the 0x model, reset before every context. Recent replay uses
cross-entropy. R6 adds `0.01 * ||weights - focus_weights||² / 2` to each
sleep update. Wake, replay, and the regularizers share one AdamW schedule.

R5 and R7 admit an arrival when the 0x teacher's mean next-token NLL over its
prompt body is at most the maximum measured on the distinct focus prompts.
The gate drops the leading wrapper token and scores the remaining prompt
from a reset state. It uses the prompt tokens and the teacher's predictions.
The admission decision is independent of the answer, partition labels,
replay and neutral slot metadata, and held-out probes. The same context
can pass after its answer changes. If fewer than six arrivals pass, focus
replay fills the open sleep positions.

R5's wake draw can train any arrival. R7 keeps admitted records from that draw
and fills vacant wake slots from other admitted arrivals in the seeded order.
If fewer than twelve arrivals pass, R7 uses cross-entropy on randomly drawn
focus records for the remaining wake slots, then trains the selected arrivals
in stream order. This keeps twelve wake and twelve sleep records per cycle.
R5 and R7 use the same sleep selections. The audit counts wake arrivals,
buffer admissions, and recent replays by partition after routing, and reports
wake focus replay records and actual wake and sleep updates.

`R7_ungated_backfill` pairs additional arrivals with the primary R7 wake
records, starting with wake focus replay. At each paired token position
it sums both cross-entropy gradients before one optimizer update. Each
record has separate recurrent state and traces. The schedule retains
R7's sleep gate and exact optimizer budget while using extra gradient
computations during wake. `wake_arrival_records` covers primary arrivals,
and `wake_paired_arrival_records` counts additional arrivals by partition.
`trained_records` includes both, so the count can exceed the number of
stream slots.

Answer NLL is in nats per answer token under teacher forcing. Contrastive
margin subtracts target NLL from the equal-length alternative's NLL.
Greedy prefix accuracy checks the entire answer using unconstrained
autoregressive argmax. The report includes all original answers, unchanged
answers, and revised answers as separate score panels. Obsolete reversal
measures the share of revised probes whose greedy answer changes from the
original at 0x to the new value. It is null when no original answer qualified.

For the seen and held-out party probes the report includes exact greedy-prefix
accuracy, answer NLL, and perplexity. Seen-party greedy-prefix accuracy is the
distraction memorization percentage. The seen cohort is fixed before training
so its 0x scores use the same probes as later points. Noise memorization gain
is the increase in the held-out-minus-seen NLL gap relative to 0x. The importance-filtering ratio
is `exp(stable_nll_0x - stable_nll - max(0, noise_memorization_gain))`. It
starts at 1 and penalizes both deteriorating stable recall and increasing
seen-party advantage. Read it alongside the revision scores.

The original wake-gate tables used the MLX CPU backend under the
first-generation Windows Subsystem for Linux. In an independent Linux CPU
rerun at 10x, unchanged recall differed by about 15 percentage points
for one R5 seed (seed 44, 93.75% originally and 78.12% on Linux) and about
7 points for a cohort mean (the matched-syntax development control). The
largest control cohort IFR difference was 0.044. Both runs showed that
restoring wake chatter at matched rehearsal exposure raises seen-chatter
recall and lowers IFR relative to R7. The exact routing checks
also reproduced, including 25,920 optimizer steps per seed and 1,386
revision exposures and 1,494 focus replays for seed 11 in both R7 and
the control. See the [evaluation tables](../../docs/distraction-wake-gate-eval.md#exposure-matched-wake-control)
for the original and Linux CPU results by cohort and syntax.

JSON includes raw per-seed rows, cross-seed means and sample SDs,
per-partition training counts and mean weights, and cumulative training
throughput and evaluation time. Arm wall time is cumulative training time
(including sleep setup and forward passes) plus cumulative evaluation
time after 0x. Shared warmup, focus, 0x evaluation and initial branch
restoration are outside that total. Budget counters are monotone. The
measured learning curves can rise or fall between successive budgets.

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
