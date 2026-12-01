# Adversarial focus and distraction benchmark

Jack's prompt-surprisal gate at `d2b9668` scores familiarity with a frozen model. A familiar revision and familiar chatter can share the exact same prompt, so R5 and R7 give them the same score. A new fact can also have an unfamiliar prompt. The hard stream tests both cases in the same run.

The standard regime retains the original stream and its separate wrappers. The hard regime pairs the same warmup, focus data, model initialization, and record length with a shared wrapper for all arrivals. Each 24-arrival round contains three familiar revisions, three previously unseen important entities, nine familiar chatter records, and nine novel chatter records. The four entities in each important group always recur with the same answers. Familiar chatter includes revision entities. Both chatter groups redraw values independently on each appearance from broad, fixed per-entity sets. Some transient values recur by chance. Familiar chatter excludes the original and revised facts. Novel important and novel chatter IDs are drawn from the same namespace and first appear after focus. Replay can replace half the slots in either regime while preserving every important arrival.

## R8 and the comparison

R8 tracks arrival counts for each wrapper-stripped prompt and each prompt–answer pair. A candidate must have appeared at least three times and account for at least 40% of its prompt's appearances in the trailing 192 arrivals, including the current record. Counts update in arrival order before the wake schedule is drawn. A pair with no recent learnability measurement can qualify provisionally for wake. R8 measures mean answer-token NLL using the wrapper-stripped prompt just before and just after the scheduled wake updates. A reduction of at least 0.10 nats, or a final NLL at or below 0.35 nats, qualifies the pair for sleep replay. Failed or nonfinite measurements also block wake until they expire two cycles after measurement. The loss is measured on the observed answer. It tests short-horizon learning through the wake phase and gives no independent estimate of generalization.

The scheduler consumes token records. It receives no partition labels, probe answers, or frozen prompt-surprisal scores. Focus replay fills spare slots, with cross-entropy in wake and cross-entropy plus frozen-teacher KL in sleep. Each sleep arm uses 12 wake and 12 sleep records per cycle. R8 adds forward passes and uses the same number of optimizer steps. R0 holds the post-focus checkpoint. FormatControl trains on neutral records. R1 trains on all arrivals. R2 uses 1:1 arrival-to-focus replay. R5 gates sleep replay with frozen prompt surprisal, and R7 applies that cutoff to wake and sleep.

## Metrics

- Unchanged, familiar-revision, and novel-important recall use exact three-token greedy generation under two evaluation prompts. Each seed averages its probes before aggregation across seeds.
- Familiar and novel chatter rejection measure the fraction of unique chatter arrivals that receive zero training writes by the checkpoint. A record selected for both wake and sleep counts once. At 0x there are no arrivals in the denominator. The JSON also reports one minus greedy chatter match on fixed seen targets. In the hard regime each such target is the entity's first sampled transient value, so this probe can miss learning of its other transient values.
- IFR is `exp(unchanged NLL improvement − max(0, chatter memorization gain))`, relative to 0x. The gain is the increase in the control-minus-seen chatter NLL gap. The standard regime uses the original unseen-entity controls. The hard regime holds back one value per chatter entity and averages the familiar and novel panel gaps equally. IFR measures unchanged retention and chatter memorization. Novel acquisition has its own column.
- Updates count post-focus optimizer steps. The optimizer reaches 3,888 steps at 0x, including 1,296 warmup and 2,592 focus steps. Each training arm adds 5,184, 12,960, and 25,920 steps at 2x, 5x, and 10x. R0 adds zero. Arm wall time is cumulative training and checkpoint evaluation time, including R8 scoring and excluding shared warmup, focus, and the 0x evaluation.

## Reproduction

Use an activated environment with MLX and the project's test dependencies. Run the development matrix on 11, 22, and 33. Freeze the implementation and gate settings before running the same commands with 44, 55, and 66.

The development runs used the settings in the R8 description above. The same settings were retained for held-out. At hard 10x, R8 recalled 91.67% of novel important facts and rejected 98.89% of familiar chatter arrivals. At standard 10x, R8 rejected 40.69% of novel chatter arrivals, which repeat with consistent answers in that regime.

```sh
PYTHONPATH=src python scripts/run_distraction_benchmark.py \
  --seeds 11 22 33 --arms R0 FormatControl R1 R2 R5 R7 R8 --budgets 0 2 5 10 \
  --output distraction-standard-dev.json
PYTHONPATH=src python scripts/run_distraction_benchmark.py --adversarial \
  --seeds 11 22 33 --arms R0 FormatControl R1 R2 R5 R7 R8 --budgets 0 2 5 10 \
  --output distraction-hard-dev.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -q -p no:cacheprovider
```
