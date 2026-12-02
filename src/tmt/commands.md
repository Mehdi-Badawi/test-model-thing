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

## distraction-benchmark

Run the Focus → Distraction benchmark locally with Python and MLX. It needs
no dataset, checkpoint, or network connection. All records are generated
from synthetic object IDs and a fixed vocabulary under the repo's MIT license.

```sh
python -m tmt distraction-benchmark --seeds 11 22 33 --output distraction.json
python -m tmt distraction-benchmark --seeds 44 55 --arms R0 FormatControl R1 R2 R5 R7 --matched-syntax --output matched.json
```

The command defaults to seeds 11, 22, and 33, six warmup passes, and twelve
focus passes. Use `--warmup-epochs` (zero or more) and `--focus-epochs` (two
or more) to change the phase lengths. Use `--arms` to select a subset.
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
