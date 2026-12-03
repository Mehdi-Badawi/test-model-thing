# TMT command manual

Use `tmt help` for the whole manual and `tmt help COMMAND` for one command. The same commands are available through `python -m tmt`.

## Data, configuration, and checkpoints

- Pass data as a quoted glob so TMT expands it. Each nonempty file is one raw-byte document. Model state resets at document boundaries. Train, held-out evaluation, and sweep development data use separate globs.
- Byte mode is the default. Token IDs 0 through 255 represent bytes. ID 256 marks stop and BPE merge IDs start at 257. A fresh train run can opt into BPE with `--bpe`. A resumed run reads its tokenizer from the checkpoint.
- Commands that require `--seed` accept integers from 0 through `2**64 - 1`. Put command options after the command name.
- A model JSON file has required `core.modules` (`block`, `loss`), `core.dimensions` (`dim`, `layers`, `spread`), `hparams.opt` (`lower`, `upper`, `rate`), and `hparams.temp`. Put extension settings in the optional `custom` object. The bundled block is `tmt0`, and the bundled losses are `tmt0` and `ceonly`. Use `tmt init` to see the default values.
- TMT writes version-2 Safetensors checkpoints with the resolved model config, tokenizer merges, model parameters, block state and traces, and optimizer state. Loading checks the metadata and tensor names, shapes, and dtypes. The checkpoint supplies the model and tokenizer settings for evaluation, generation, inspection, and resume.

## init

```text
tmt init [--output PATH]
```

With no arguments, write `model.json`, `grid.json`, and `run.example.json` in the current directory. Create `data/train/`, `data/eval/`, `data/dev/`, and `runs/`. Add your data before training. The example run manifest shows the output schema.

Use `--output PATH` to write only the default model config at that path. TMT creates parent directories for the templates and opens each template exclusively. Run workspace initialization in an empty directory to avoid collisions.

## tokenizer-convert

```text
tmt tokenizer-convert {huggingface,tiktoken} INPUT OUTPUT
```

Convert a byte-level BPE merge source to a TMT JSON file with a nonempty `merges` list of token ID pairs. The destination must be new and its parent directory must exist.

- `huggingface` reads a JSON object with `model.type` set to `BPE` and `model.merges` containing pairs. The converter rejects top-level `normalizer`, `pre_tokenizer`, and `added_tokens` keys.
- `tiktoken` reads base64 token and integer rank pairs from a rank file. The file must include all 256 single bytes, and each additional token must resolve to one BPE merge.

Pass the converted file to `tmt train --bpe PATH` when starting a fresh run.

## train

```text
tmt train [CHECKPOINT] --seed SEED [--run NAME] [--config PATH | --resume] [--bpe PATH] [TRAIN_OPTIONS]
```

Use `--batch-size B --seq-len T` for up to `B * T` tokens per optimizer update. Both values are positive integers and default to 1. A model JSON can set them under `custom` as `batch_size` and `seq_len`. Resume uses the saved settings unless a flag overrides them.

Each lane reads one document at a time, in seeded file order. A window takes up to `T` consecutive input/target pairs per lane, including the stop target at the end of each document. Short lanes are right-padded and padding contributes no loss. The next document starts on the following update with that lane's state and traces cleared. A data pass starts all lanes from zero. The optimizer updates once per window using the mean loss over real tokens. The update budget, learning-rate schedule, and report intervals count optimizer updates.

### TMT0 eligibility across windows

Let `r = sigmoid(decay)` and `s` be a lane's state. Each real token updates the state to `r * s + embedding[token]`. Its decay eligibility becomes `r * decaytrace + r * (1 - r) * s`, using the previous state. The embedding eligibility for each observed token is multiplied by `r`, then the current token's row receives `+1`. Padding leaves state and eligibility unchanged.

Weights are fixed for the duration of a window. Autodiff follows the recurrence within that window, including the current token's direct embedding gradient. A probe at the initial state multiplies the incoming decay and embedding eligibility to account for history before the window. The block commits the final valid state and updated traces for the next window, with a sparse row per observed lane/token pair. The `(1, 1)` configuration uses the original scalar update.

Version 2 checkpoints store the parameters and optimizer state with the existing single-lane runtime tensor layout. A batched save writes lane zero's runtime fields. Evaluation, generation, and CoLA use fresh scalar state. Resume starts a fresh document pass and can use a different window shape.

A fresh run reads `model.json` by default. Use `--config PATH` to select another grouped model config. Pass a new checkpoint path explicitly or let TMT create `runs/<run>/<name>.safetensors`. The default run directory name is a UTC timestamp. Use `--run NAME` to choose one relative directory name and `--name NAME` to change the generated checkpoint basename from `model`.

Resume requires an explicit checkpoint and uses its model, tokenizer, runtime arrays, and optimizer state. Each invocation starts a new pass over the seeded training file order and adds `--updates` optimizer steps. The first training document resets block state and traces. A checkpoint carries no data cursor or RNG position. Resume excludes `--run`, `--config`, and `--bpe`. An explicit checkpoint path also excludes `--run` for fresh training.

Train and sweep share these options.

| Option | Default | What it controls |
| --- | --- | --- |
| `--seed` | Required | Model initialization and seeded training file order. Resume uses the checkpoint weights. |
| `--data` | `data/train/**` | Training document glob. |
| `--eval-data` | `data/eval/**` | Required held-out document glob. Held-out scoring needs at least one next-token target within the byte budget. |
| `--updates` | `10000` | Positive number of target-token optimizer updates per run, including stop targets. |
| `--max-bytes` | `8192` | Positive input-byte budget for held-out and sweep development evaluation. |
| `--log-interval` | `100` | Write loss at this many updates per interval. |
| `--save-interval` | `500` | Save a checkpoint at multiples of this update count. |
| `--eval-interval` | `1000` | Evaluate held-out BPB at multiples of this update count. A successful run also evaluates at completion if needed. |
| `--sample-interval` | `500` | Save samples at multiples of this update count. |
| `--sample-prompt` | `'The '` | Nonempty UTF-8 prompt for training samples. |
| `--sample-seed` | `11` | Seed for training samples. |
| `--sample-length` | `256` | Positive maximum number of generated bytes in each sample. Stop can end the sample early. |

All intervals must be positive integers. A successful run saves a final checkpoint. Find the companion `manifest/<checkpoint-stem>/` next to the checkpoint. It contains `manifest.json`, `loss.jsonl`, `eval.jsonl`, and `samples.jsonl`. Generated sample files go under its `samples/` directory. Resume archives the prior manifest when present and appends to the JSONL logs.

Each `loss.jsonl` row contains `completed`, `opt_step`, `loss`, `loss_mean`, `loss_components`, `train_bpb`, `train_scored_bytes`, `interval`, `elapsed`, and `updates_per_sec`. `loss` is the last update's objective. `loss_mean` and `loss_components` are interval averages. To compute online `train_bpb`, TMT sums next-token cross-entropy over the interval and divides by `log(2) * train_scored_bytes`. Stop targets contribute to the training objective but are excluded from these two fields. `train_bpb` is `null` when the interval has no scored bytes or the loss has no next-token term. Use this metric for online byte and BPE comparisons. Compare held-out scores separately because they use frozen weights.

## sweep

```text
tmt sweep GRID OUTPUT_DIR --seed SEED [--config PATH] [--dev-data GLOB] [--workers N] [TRAIN_OPTIONS]
```

Supply a JSON object whose keys are model settings such as `dim`, `layers`, or `loss`. Each key maps to a nonempty array of candidate values. A `seed` axis overrides the required CLI seed for those candidates. TMT runs the Cartesian product in byte mode, starting each model from scratch. The default base config is `model.json`.

Use the shared train options and provide separate development data with `--dev-data` (default `data/dev/**`). Each candidate trains on `--data`. TMT reports held-out BPB on `--eval-data` during the run and scores the finished candidate on `--dev-data`. `OUTPUT_DIR` must be new or empty. It receives a `sweep.json` manifest, a `results.jsonl` row per completed candidate, and directories such as `model_0001/`. Each result row's `eval` field contains the development score. `--name` changes the candidate prefix.

The default of one worker runs in sequence and stops at the first failure.
With two or more workers, each candidate runs in a fresh process with its own checkpoint directory.

The coordinator updates `results.jsonl` as candidates finish, keeping rows in grid order.
Parallel rows include `run.status`, `run.error`, and `run.elapsed` in seconds.
`sweep.json` reports `complete_with_errors` when some candidates fail.
The sweep selects the successful candidate with the lowest development bits per byte and exits with an error if every candidate fails.

## evaluate

```text
tmt evaluate CHECKPOINT OUTPUT [--data GLOB] [--max-bytes N] [--windows N ...]
```

Score frozen next-token predictions on `data/eval/**` by default. TMT reads a single prefix budget across sorted files (`--max-bytes`, default 8192). The selected bytes must yield at least one next-token target within a document after tokenization.

The JSON result records input bytes and full-context BPB with target and scored-byte counts. Optional positive `--windows` values are context lengths in input bytes. When windows are requested, the `common` result covers targets with room for the largest window. The window rows include BPB on those common targets and the difference against full-context BPB there. Use an existing parent directory for `OUTPUT`. An existing output file is replaced.

## benchmark

```text
tmt benchmark CHECKPOINT OUTPUT --seed SEED [--cola-data PATH] [--epochs N] [--split FRACTION]
```

Score the built-in byte documents and train a separate CoLA classifier on features from the frozen model. The default CoLA path is `data/cola/dev.tsv`. Supply a UTF-8 TSV with at least two valid rows, no header, four tab-separated columns, a binary label in column 2, and a nonempty sentence in column 4. The default split is 0.5 and uses a contiguous prefix to train the head. `--split` accepts values between 0 and 1 inclusive. `--epochs` is positive and defaults to 1.

The JSON result contains `bpb` for the fixed byte suite and `cola` for the per-epoch train and held-out classifier scores. CoLA's Matthews correlation coefficient is reported on a scale of −100 to 100. Use an existing parent directory for `OUTPUT`. An existing output file is replaced.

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

```text
tmt generate CHECKPOINT OUTPUT PROMPT --seed SEED --temperature TEMPERATURE [--steps N]
```

Provide a nonempty UTF-8 prompt and a finite, nonnegative temperature. Pass `--temperature` explicitly because the current default fails validation. The sampler computes an effective temperature with a floor of 0.1.

`--steps` defaults to 512 and accepts zero. It caps both decoding iterations and generated bytes. Stop can end generation early. The output contains raw bytes without the prompt. Use an existing parent directory for `OUTPUT`. An existing output file is replaced.

## inspect

```text
tmt inspect CHECKPOINT
```

Print JSON to standard output with `opt_step`, `param_count`, the grouped `config`, and `run`. When a companion manifest is present, `run` includes the recorded status, seed, and completed updates. Otherwise `run` is `null`.

## help

```text
tmt help [COMMAND]
tmt COMMAND --help
tmt --help
tmt --version
```

Use `tmt help` to print this manual, or add one command name to show its section. `tmt COMMAND --help` is another way to open the same section. `tmt --help` lists the top-level commands and `tmt --version` prints the installed package version.
