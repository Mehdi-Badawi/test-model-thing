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
python -m tmt distraction-benchmark --seeds 11 22 33 --output distraction.json
PYTHONPATH=./src python scripts/run_distraction_benchmark.py --seeds 11 22 33
```

The command defaults to seeds 11, 22, and 33, six warmup passes, and twelve
focus passes. Use `--warmup-epochs` (zero or more) and `--focus-epochs` (two
or more) to change the phase lengths. Output goes to stdout or to a new JSON
file with `--output`. Progress goes to stderr. The source-checkout script
accepts the same options as the CLI command.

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
| R4 | Sleep KL. Train during wake, then replay recent arrivals and focus examples. Add forward KL from the frozen post-focus model on focus replay. |
| R5 | Prompt-surprisal-gated Sleep KL. Use the R4 wake schedule with a frozen-model cutoff for recent replay. |
| R6 | Elastic Anchor + Sleep KL. Add a squared distance penalty on the post-focus parameters during R4 sleep updates. |
| R5-Matched | Use R5 on the standard fixture, applying the cutoff to R4's six recent replay selections. This keeps R4's exact wake and revision replay records. Focus replay fills the sleep slots freed by rejected chatter. |
| R5-Stress | Use the R5 schedule on an adversarial stream. Chatter reports conflicting values on familiar board entities, and one previously unseen entity carries a new important fact. |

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

R5 admits an arrival when the 0x teacher's mean next-token NLL over its
prompt body is at most the maximum measured on the distinct focus prompts.
The gate drops the leading wrapper token and scores the remaining prompt
from a reset state. It uses the prompt tokens and the teacher's predictions.
The admission decision is independent of the answer, partition labels,
replay and neutral slot metadata, and held-out probes. The same context
can pass after its answer changes. Chatter can still receive wake updates.
If fewer than six arrivals pass, focus replay fills the open positions.
On the standard fixture at 1x, all 72/72 revision prompts are bit-identical
to focus prompts. Chatter uses entity IDs absent from warmup and focus
(0/216 arrivals match focus prompt bodies). At 10x, R5 admits 720/720
revision arrivals and 0/2,160 chatter arrivals per measured seed. This is
a familiar-prompt / entity-membership test. The standard fixture provides
no evidence of general semantic importance detection.

R5-Stress holds the focus checkpoint, original revisions, arrival count,
and update budget fixed. It replaces 15 chatter entities with familiar
unchanged board entities and repurposes the remaining chatter entity's
slots for the new fact. After wrapper stripping, the familiar chatter
prompts match focus exactly and pass the cutoff by construction. The
new important fact has no such guarantee. Its recall and NLL use the
same two held-out wrappers as the other facts. The sleep audit reports
arrivals, admission, wake, and recent replay counts by partition alongside
the wake and sleep optimizer counts.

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
seen-party advantage. Read it alongside the revision scores. The stress
arm uses a different seen chatter cohort that conflicts with stable
facts, so its ratio describes a different probe population.

JSON includes raw per-seed rows, cross-seed means and sample SDs,
per-partition training counts and mean weights, and cumulative training
throughput and evaluation time. Arm wall time is cumulative training time
(including sleep setup and forward passes) plus cumulative evaluation
time after 0x. Shared warmup, focus, 0x evaluation and initial branch
restoration are outside that total. Budget counters are monotone. The
measured learning curves can rise or fall between successive budgets.
Later accuracies vary by CPU and MLX build even when 0x scores and
schedule counts reproduce. See the [sleep evaluation report](../../docs/distraction-sleep-eval.md)
for the measured stress and matched-control outcomes and run conditions.

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
