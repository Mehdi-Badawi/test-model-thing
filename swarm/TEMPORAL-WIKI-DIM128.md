# Mini-TemporalWiki at dim 128

## Protocol

The corpus is a fictional gazetteer with 20 entities, five possible emblems, two training sentence templates, and two unseen cloze templates. Ten entities keep the same value at T0, T1, and T2. The other ten take three distinct values across the snapshots. Every cohort and stage balances the five answers. T0 trains on all 20 entities. T1 and T2 expose the ten updated entries in two templates. FormatControl substitutes unchanged entries in the same slots while preserving the template, answer token, and number of optimized tokens. This experiment compares assimilation of revised facts about known entities.

The repository's byte-pair tokenizer fits deterministic merges on the seed-independent, unpaired name and answer glossary and words from the two training templates. The snapshots never supply the merges. Each name and answer maps to one token. Both paraphrases are excluded from the tokenizer reference and all training streams. Each evaluation uses two probes per entity. Recall is top-1 among the five answer tokens. Answer NLL uses the full vocabulary. The obsolete gap is `log P(T2 value) − log P(obsolete value)` on the revised cohort, with T1 and T0 reported separately. Positive values favor the current fact. Unrelated prose drift is the change from the arm's T0 BPB on four held-out sentences, counting the bytes of the predicted BPE tokens.

All configurations use two layers, dim 128, the existing scaled FFN widths, AdamW, and five independent article lanes per update. The shared T0 budget is 12 passes over 40 articles, or 96 optimizer updates. Each shift uses six passes worth of target tokens and 24 updates. All seven methods for each configuration and seed start from the same T0 weights. Full-model arms also share the T0 optimizer state. For the modular adapter, the exact seeded tmt0 warmup is reproduced and its base is frozen for T1/T2. Each method starts with the same rank-8 decoder adapter and zero output residual. The adapter uses its own AdamW state at the T0 step count.

| Arm | T1 and T2 objective and memory |
| --- | --- |
| Online | CE on the current articles |
| Plain LwF | Current CE and logit KL to a frozen T0 teacher |
| Rolling Plain LwF | Current CE and logit KL to a teacher copied before each shift |
| 10%-Buffer Hybrid LwF-Sleep | CE and post-write teacher KL on sleep-sampled articles, plus T0 teacher KL. Retains 10% of historical article payload per stage and template. |
| Full Sleep Uniform KL | CE, post-write KL, and arrival KL on sleep-sampled articles. Retains the full historical payload. |
| Decoupled EWC | Current CE followed by a clipped, learning-rate-scaled post-AdamW parameter pull. The diagonal empirical Fisher averages squared per-article T0 answer NLL gradients. |
| FormatControl | CE on template- and answer-matched unchanged articles |

The two sleep arms record pre-write and post-write FP16 logits during a current-stream pass with a transient fast decoder. They discard the fast decoder before sleep and score the slow model or slow base plus modular adapter. Sleep shuffles the pooled historical and current documents without replacement within each template until the pool wraps. Historical records retain the labels available at their arrival, so replay can reinforce an obsolete value. Both sleep arms can hold one full transient current-stage buffer in addition to historical storage. `Episode.nbytes` conservatively charges one int32 length, int32 token IDs, and both FP16 logit arrays per episode, including the arrival logits that the hybrid stores but never uses in its loss. The hybrid's replay-read count charges only the post-write array and token payload. Teacher and Fisher/weight bytes count weight tensors. These budgets exclude optimizer state, general workspace, and object overhead.

The comparisons pair seeds, the initial model within each configuration, optimizer steps, and total optimized tokens. Sleep trades some fresh optimization for replay and adds a forward-only wake pass. Teacher inference adds work in the LwF arms. The 0%, 10%, and 100% methods also have different objectives. Their differences compare complete methods under the stated budgets.

## Development and freeze

Development used seeds 11, 22, and 33 across all six configurations. We compared two hybrid anchor settings and two EWC strengths. Selection used the mean of T2 unchanged and revised recall, weighting the six configurations and three seeds equally. The Plain and Rolling arms use the preselected weight 1 and temperature 1. The selected hybrid matches that T0 anchor scale and adds the sleep teacher term and replay.

| Development candidate | Mean unchanged % | Mean revised % | Balanced % |
| --- | ---: | ---: | ---: |
| Hybrid weight 4, temperature 0.5 | 59.17 | 27.50 | 43.33 |
| **Hybrid weight 1, temperature 1** | **55.56** | **39.17** | **47.36** |
| EWC strength 100 | 30.00 | 59.17 | 44.58 |
| **EWC strength 1,000** | **33.06** | **58.06** | **45.56** |

The setting choices are common across configurations. They were committed before any evaluation on seeds 44, 55, or 66. Tuning was asymmetric. Hybrid and EWC each had two candidates, while Online, Plain LwF, Rolling LwF, Full Sleep, and FormatControl used preselected settings. The comparison therefore applies to these settings and budgets.

The [development JSONL](TEMPORAL-WIKI-DIM128-DEV-RESULTS.jsonl) concatenates the original 18 default-protocol rows and 18 alternative-protocol rows from seeds 11, 22, and 33. The `protocol` and `arms` fields identify the candidates. Re-running the development commands from the freeze commit produces the same matrix with new timing measurements.

## Reproduce

Run from the repository root in a Linux Git checkout at the exact freeze commit with a clean `src/` tree. Use a provisioned MLX CPU environment. The WSL1 run used Python 3.14.4, MLX and MLX CPU 0.32.5, and a working GCC 15 C++ compiler. Set `PYTHON` to that environment's Python executable, `COMPILER_BIN` to the directory containing the WSL1-compatible `g++` launcher, and `MLX_CPU_CACHE_DIR` and `TMPDIR` to writable Linux-local directories. The compiler directory goes first in `PATH` for MLX CPU compilation.

```bash
export PATH="${COMPILER_BIN:?Set COMPILER_BIN}:$PATH"
export MLX_CPU_CACHE_DIR="${MLX_CPU_CACHE_DIR:?Set MLX_CPU_CACHE_DIR}"
export TMPDIR="${TMPDIR:?Set TMPDIR}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src
test -x "${PYTHON:?Set PYTHON}" || exit 1
FREEZE_SHA=d339dd87db3ae27181709dff85957757002912d1
test "$(git rev-parse HEAD)" = "$FREEZE_SHA" || exit 1
test -z "$(git status --porcelain --untracked-files=all -- src)" || exit 1
OUT_DIR=$(mktemp -d "$TMPDIR/temporal-wiki.XXXXXXXX")

"$PYTHON" -m tmt.runtime.temporal_wiki dev --output "$OUT_DIR/dev-default.jsonl"
"$PYTHON" -m tmt.runtime.temporal_wiki dev --dev-grid --output "$OUT_DIR/dev-alternative.jsonl"
cat "$OUT_DIR/dev-default.jsonl" "$OUT_DIR/dev-alternative.jsonl" > "$OUT_DIR/TEMPORAL-WIKI-DIM128-DEV-RESULTS.jsonl"

"$PYTHON" -m tmt.runtime.temporal_wiki held-out \
  --freeze-sha "$FREEZE_SHA" --output "$OUT_DIR/TEMPORAL-WIKI-DIM128-RESULTS.jsonl"
"$PYTHON" scripts/report_temporal_wiki.py "$OUT_DIR/TEMPORAL-WIKI-DIM128-RESULTS.jsonl"
```

The CLI selects the seeds by phase and requires new output paths. The held-out freeze gate is procedural. It checks `HEAD` and the cleanliness of `src/` only. Use the held-out CLI to load `FROZEN`. Direct calls to `run_configuration` must pass `FROZEN` explicitly because `Protocol()` defaults to the development settings.

### Check the report validators

The report validator smoke check runs separately from pytest. It accepts a valid held-out matrix, then uses temporary copies to exercise the matrix, parameter, optimizer-budget, and replay-budget checks. Run it after the commands above or pass the committed held-out JSONL path in place of the generated one.

```bash
"$PYTHON" - "$OUT_DIR/TEMPORAL-WIKI-DIM128-RESULTS.jsonl" <<'PY'
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys

from scripts.report_temporal_wiki import report
from tmt.runtime.temporal_wiki import HYBRID, ONLINE

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
with redirect_stdout(StringIO()):
    report(rows)

checks = (
    ("expected exactly one row", lambda data: data.pop()),
    ("parameter spread exceeds", lambda data: data[0].update(parameters=1)),
    ("paired optimizer budgets differ", lambda data: data[0]["arms"][ONLINE]["T1"].update(updates=0)),
    ("hybrid historical payload", lambda data: data[0]["arms"][HYBRID]["T1"].update(prior_buffer_bytes=0)),
)
for expected, damage in checks:
    invalid = deepcopy(rows)
    damage(invalid)
    try:
        report(invalid)
    except ValueError as exc:
        if expected not in str(exc):
            raise
    else:
        raise AssertionError(f"missing validation: {expected}")
print("Report smoke check passed")
PY
```

## Held-out results

The final evaluation completed all 126 configuration × arm × seed trials on seeds 44, 55, and 66 from the frozen revision. Tables use the mean ± sample standard deviation across the three seeds. Paired deltas subtract Online within the same seed and configuration. With `n=3`, deltas whose magnitude is comparable to or smaller than their seed SD are directional observations. Each cohort uses two correlated probes per entity across ten entities, so per-seed recall moves in 5-point increments. The [per-seed JSONL](TEMPORAL-WIKI-DIM128-RESULTS.jsonl) includes T0, T1, T2, setup time, and both shifts' runtimes.

T0 prose scores of 15.7–36.3 BPB on the affected configurations indicate overconfidence on this small out-of-distribution probe. A uniform distribution over the 346-token vocabulary gives about 8.4 bits per token, or 6.4 BPB after normalizing by the predicted bytes of the same four sentences. A drop in prose BPB means the model assigns more probability to those sentences. The probe provides limited evidence about general retention.

The six configurations ran in concurrent WSL1 processes. Each process ran its arms serially across the three seeds. Adaptation time includes buffer setup or Fisher estimation where applicable, both shifts, and their wake passes and teacher inference. It excludes warmup and scoring. The recorded times include any concurrent system load. The per-shift wake-token column counts only the current stream of each shift. The sleep arms also process 340 wake tokens at T0 to initialize history, included in setup time.

The full WSL1 regression suite passed **239 tests** using the prescribed environment and pytest flags.

### Findings

- The Titans-only Plain LwF result from the byte benchmark did not carry over. On GDN the paired Plain LwF means were **+16.7 ± 16.1 percentage points for unchanged recall and +15.0 ± 20.0 for revised recall**, both directional. Its current-versus-T1 gap rose from 0.42 to 0.89 nats. Titans reached 8.3% revised recall under both Online and Plain LwF, with mean gaps near zero. Its T0 unchanged recall was 70.0% ± 30.0% and later-revised recall was 78.3%. Its T2 revised recall was below the 20% uniform-guess rate in every arm. Warmup competence also varied on GDN and CMS, limiting cross-architecture comparisons of retention.
- Plain LwF averaged higher unchanged recall and lower revised top-1 recall on tmt0, tmt1, CMS, and the modular adapter. The CMS revised delta of −8.3 ± 37.5 points is directional. The adapter gained 48.3 points of unchanged recall and lost 43.3 points of revised recall. Its current value beat T1 by 3.85 nats on average, while the T0 value still led by 0.89 nats. The two obsolete comparisons distinguish suppression of the latest revision from suppression of older history.
- Rolling LwF averaged higher recall on both cohorts than Online on GDN and CMS. The CMS revised delta of +6.7 ± 15.3 points is directional. On tmt0, tmt1, and the modular adapter it recovered some revised recall relative to Plain while retaining fewer unchanged answers. On all non-Titans configurations it had a smaller current-versus-T1 gap than Plain.
- Full Sleep had the highest unchanged recall among the adaptation arms on five configurations. At T2 it reached near-parity with T1 (gap ≈ 0) on tmt0, tmt1, gdn, and cms, and clearly favored T1 on the adapter (−0.80 nats). All Titans arms had negative mean current-versus-T1 gaps. At T2, 529 of Full Sleep's 1,020 optimized tokens came from historical articles with obsolete labels. The hybrid used fewer tokens from stale articles and had a positive T2 current-versus-T1 gap on five configurations. Charging the frozen teacher and current buffer, the hybrid's T1 footprint was **773,080–779,272 B** on the five full-model configurations, above **708,120 B** for Full Sleep.[^adapter-accounting] At T2 the measured hybrid footprint across all six configurations was **796,684–811,852 B**, below Full Sleep's **944,160 B**.
- EWC was effectively inert at the tested strengths (100/1,000) on T0-converged models with tiny gradients. Held-out recall was unchanged from Online on tmt0, tmt1, and the adapter. The GDN deltas of +13.3 unchanged and +8.3 revised points were smaller than their seed SDs. CMS showed +16.7 unchanged points and a mean revised delta of zero. FormatControl's revised recall ranged from 0% to 10%, despite seeing the same templates and target frequencies as the revision stream.

[^adapter-accounting]: The frozen `Anchor` implementation deep-copies the base and adapter, charging **505,000 B** and putting the measured adapter hybrid at **788,248 B** at T1. Sharing the frozen base would leave a minimal adapter-only teacher delta of **15,168 B**, equal to EWC's **15,168 B** adapter reference. EWC also stores a separate **15,168 B** Fisher. Charging the minimal teacher plus the same history and current buffers puts the adapter hybrid at **298,416 B** (about **298 KB**) at T1. The T1 hybrid footprint remains at least as large as Full Sleep's on all five full-model configurations.

## Detailed tables

Frozen commit `d339dd87db3ae27181709dff85957757002912d1`. Vocabulary 346. Total parameter spread across configurations 3.10%.

### Warmup and parameter payload

| Config | Total parameters | T1/T2 trainable | LwF teacher B | EWC reference + Fisher B | T0 unchanged % | T0 later-revised % | Warmup s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | 122,458 | 122,458 | 489,832 | 489,832 + 489,832 | 93.3 ± 11.5 | 96.7 ± 5.8 | 2.7 ± 0.3 |
| tmt1 | 123,226 | 123,226 | 492,904 | 492,904 + 492,904 | 100.0 ± 0.0 | 96.7 ± 5.8 | 3.6 ± 0.2 |
| gdn | 122,974 | 122,974 | 491,896 | 491,896 + 491,896 | 66.7 ± 15.3 | 75.0 ± 22.9 | 5.3 ± 1.0 |
| cms | 124,006 | 124,006 | 496,024 | 496,024 + 496,024 | 63.3 ± 35.1 | 63.3 ± 31.8 | 4.9 ± 1.1 |
| titans | 122,464 | 122,464 | 489,856 | 489,856 + 489,856 | 70.0 ± 30.0 | 78.3 ± 29.3 | 10.1 ± 2.4 |
| tmt0+modular_adapter | 126,250 | 3,792 | 505,000 | 15,168 + 15,168 | 93.3 ± 11.5 | 96.7 ± 5.8 | 3.1 ± 0.4 |

### Replay and optimizer budget per shift

Fractional token and read counts are means across seeds. Buffer bytes are exact.

| Shift | Arm | Updates | Opt. tokens | Wake tokens | Historical B | Current B | Fresh opt. | Replay opt. | Stale replay opt. | Historical B read |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | Online | 24 | 1020 | 0 | 0 | 0 | 1,020.0 | 0.0 | 0.0 | 0.0 |
| T1 | 10%-Buffer Hybrid LwF-Sleep | 24 | 1020 | 170 | 47,208 | 236,040 | 850.0 | 170.0 | 101.7 | 118,400.0 |
| T1 | Full Sleep Uniform KL | 24 | 1020 | 170 | 472,080 | 236,040 | 340.0 | 680.0 | 340.0 | 944,160.0 |
| T2 | Online | 24 | 1020 | 0 | 0 | 0 | 1,020.0 | 0.0 | 0.0 | 0.0 |
| T2 | 10%-Buffer Hybrid LwF-Sleep | 24 | 1020 | 170 | 70,812 | 236,040 | 787.7 | 232.3 | 164.0 | 161,813.3 |
| T2 | Full Sleep Uniform KL | 24 | 1020 | 170 | 708,120 | 236,040 | 246.0 | 774.0 | 529.0 | 1,074,676.0 |

### tmt0

| Arm | Unch. % | Rev. % | Paired Δ unch. pp | Paired Δ rev. pp | Unch. NLL | Rev. NLL | Current − T1 nats | Current − T0 nats | Prose Δ BPB | Adapt s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 5.0 ± 5.0 | 96.7 ± 5.8 | +0.0 ± 0.0 | +0.0 ± 0.0 | 3.14 ± 0.22 | 0.47 ± 0.08 | 2.44 ± 0.27 | 3.64 ± 0.90 | -2.27 ± 0.52 | 1.4 ± 0.3 |
| Plain LwF | 51.7 ± 15.3 | 66.7 ± 15.3 | +46.7 ± 18.9 | -30.0 ± 17.3 | 1.19 ± 0.48 | 0.87 ± 0.21 | 3.39 ± 0.25 | 0.29 ± 0.15 | -1.52 ± 0.08 | 2.0 ± 0.4 |
| Rolling Plain LwF | 35.0 ± 5.0 | 71.7 ± 2.9 | +30.0 ± 10.0 | -25.0 ± 5.0 | 1.43 ± 0.28 | 0.91 ± 0.11 | 1.40 ± 0.05 | 0.70 ± 0.12 | -1.97 ± 0.34 | 2.0 ± 0.3 |
| 10%-Buffer Hybrid LwF-Sleep | 61.7 ± 7.6 | 56.7 ± 11.5 | +56.7 ± 7.6 | -40.0 ± 10.0 | 1.16 ± 0.32 | 1.04 ± 0.22 | 2.67 ± 0.01 | 0.23 ± 0.18 | -1.20 ± 0.33 | 2.8 ± 0.9 |
| Full Sleep Uniform KL | 96.7 ± 5.8 | 15.0 ± 8.7 | +91.7 ± 2.9 | -81.7 ± 12.6 | 0.24 ± 0.06 | 2.14 ± 0.34 | -0.03 ± 0.57 | -1.33 ± 0.43 | -1.99 ± 0.79 | 2.1 ± 0.3 |
| Decoupled EWC | 5.0 ± 5.0 | 96.7 ± 5.8 | +0.0 ± 0.0 | +0.0 ± 0.0 | 3.14 ± 0.22 | 0.47 ± 0.08 | 2.44 ± 0.27 | 3.64 ± 0.90 | -2.26 ± 0.52 | 1.8 ± 0.6 |
| FormatControl | 95.0 ± 8.7 | 0.0 ± 0.0 | +90.0 ± 13.2 | -96.7 ± 5.8 | 0.09 ± 0.15 | 12.64 ± 1.33 | -0.59 ± 0.47 | -12.50 ± 1.11 | -0.03 ± 0.25 | 1.4 ± 0.0 |

### tmt1

| Arm | Unch. % | Rev. % | Paired Δ unch. pp | Paired Δ rev. pp | Unch. NLL | Rev. NLL | Current − T1 nats | Current − T0 nats | Prose Δ BPB | Adapt s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 11.7 ± 2.9 | 91.7 ± 7.6 | +0.0 ± 0.0 | +0.0 ± 0.0 | 2.93 ± 0.24 | 0.52 ± 0.09 | 2.07 ± 0.33 | 3.34 ± 0.36 | -2.49 ± 0.60 | 2.0 ± 0.4 |
| Plain LwF | 58.3 ± 22.5 | 63.3 ± 10.4 | +46.7 ± 20.2 | -28.3 ± 15.3 | 1.11 ± 0.35 | 0.84 ± 0.18 | 3.40 ± 0.08 | 0.37 ± 0.06 | -1.89 ± 0.57 | 2.2 ± 0.3 |
| Rolling Plain LwF | 40.0 ± 8.7 | 68.3 ± 2.9 | +28.3 ± 7.6 | -23.3 ± 7.6 | 1.35 ± 0.12 | 0.93 ± 0.07 | 1.36 ± 0.11 | 0.66 ± 0.12 | -2.33 ± 0.51 | 2.3 ± 0.8 |
| 10%-Buffer Hybrid LwF-Sleep | 63.3 ± 10.4 | 50.0 ± 13.2 | +51.7 ± 7.6 | -41.7 ± 17.6 | 1.03 ± 0.15 | 1.02 ± 0.18 | 2.73 ± 0.30 | 0.25 ± 0.07 | -1.82 ± 0.29 | 2.9 ± 0.6 |
| Full Sleep Uniform KL | 95.0 ± 5.0 | 11.7 ± 10.4 | +83.3 ± 2.9 | -80.0 ± 13.2 | 0.24 ± 0.03 | 2.10 ± 0.27 | -0.03 ± 0.60 | -1.29 ± 0.30 | -2.37 ± 0.48 | 2.7 ± 0.6 |
| Decoupled EWC | 11.7 ± 2.9 | 91.7 ± 7.6 | +0.0 ± 0.0 | +0.0 ± 0.0 | 2.93 ± 0.24 | 0.52 ± 0.09 | 2.06 ± 0.33 | 3.34 ± 0.36 | -2.49 ± 0.60 | 1.9 ± 0.0 |
| FormatControl | 98.3 ± 2.9 | 0.0 ± 0.0 | +86.7 ± 2.9 | -91.7 ± 7.6 | 0.04 ± 0.05 | 13.03 ± 0.27 | -0.42 ± 0.50 | -12.95 ± 0.22 | +0.08 ± 0.24 | 1.7 ± 0.2 |

### gdn

| Arm | Unch. % | Rev. % | Paired Δ unch. pp | Paired Δ rev. pp | Unch. NLL | Rev. NLL | Current − T1 nats | Current − T0 nats | Prose Δ BPB | Adapt s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 26.7 ± 5.8 | 36.7 ± 16.1 | +0.0 ± 0.0 | +0.0 ± 0.0 | 1.56 ± 0.13 | 1.47 ± 0.27 | 0.42 ± 0.62 | 0.38 ± 0.59 | -3.03 ± 4.46 | 2.7 ± 0.4 |
| Plain LwF | 43.3 ± 10.4 | 51.7 ± 7.6 | +16.7 ± 16.1 | +15.0 ± 20.0 | 1.29 ± 0.08 | 1.25 ± 0.09 | 0.89 ± 0.42 | 0.36 ± 0.10 | -2.15 ± 2.74 | 4.0 ± 1.1 |
| Rolling Plain LwF | 41.7 ± 7.6 | 50.0 ± 10.0 | +15.0 ± 13.2 | +13.3 ± 7.6 | 1.37 ± 0.11 | 1.31 ± 0.15 | 0.46 ± 0.16 | 0.43 ± 0.31 | -1.00 ± 1.28 | 3.9 ± 0.5 |
| 10%-Buffer Hybrid LwF-Sleep | 43.3 ± 5.8 | 45.0 ± 8.7 | +16.7 ± 11.5 | +8.3 ± 24.7 | 1.35 ± 0.07 | 1.29 ± 0.11 | 0.76 ± 0.33 | 0.17 ± 0.10 | -3.61 ± 3.17 | 4.1 ± 0.2 |
| Full Sleep Uniform KL | 60.0 ± 20.0 | 20.0 ± 0.0 | +33.3 ± 25.2 | -16.7 ± 16.1 | 0.93 ± 0.28 | 1.72 ± 0.07 | -0.01 ± 0.09 | -0.13 ± 0.05 | -2.79 ± 3.39 | 3.6 ± 0.5 |
| Decoupled EWC | 40.0 ± 20.0 | 45.0 ± 22.9 | +13.3 ± 15.3 | +8.3 ± 28.4 | 1.33 ± 0.17 | 1.47 ± 0.16 | 0.27 ± 0.26 | 0.24 ± 0.26 | -1.80 ± 2.82 | 3.8 ± 0.2 |
| FormatControl | 86.7 ± 11.5 | 6.7 ± 11.5 | +60.0 ± 17.3 | -30.0 ± 22.9 | 0.25 ± 0.22 | 6.80 ± 4.15 | -1.11 ± 1.15 | -5.86 ± 5.03 | +0.88 ± 0.55 | 2.4 ± 0.2 |

### cms

| Arm | Unch. % | Rev. % | Paired Δ unch. pp | Paired Δ rev. pp | Unch. NLL | Rev. NLL | Current − T1 nats | Current − T0 nats | Prose Δ BPB | Adapt s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 30.0 ± 13.2 | 50.0 ± 26.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | 1.75 ± 0.32 | 1.27 ± 0.44 | 0.84 ± 1.17 | 1.40 ± 1.90 | -1.92 ± 2.73 | 2.3 ± 0.6 |
| Plain LwF | 48.3 ± 20.8 | 41.7 ± 20.8 | +18.3 ± 12.6 | -8.3 ± 37.5 | 1.42 ± 0.19 | 1.32 ± 0.40 | 1.38 ± 1.51 | 0.07 ± 0.22 | -2.46 ± 1.77 | 3.5 ± 1.1 |
| Rolling Plain LwF | 50.0 ± 21.8 | 56.7 ± 38.8 | +20.0 ± 18.0 | +6.7 ± 15.3 | 1.35 ± 0.28 | 1.22 ± 0.48 | 0.73 ± 0.76 | 0.43 ± 0.44 | -2.26 ± 1.95 | 3.6 ± 1.0 |
| 10%-Buffer Hybrid LwF-Sleep | 38.3 ± 20.8 | 43.3 ± 23.6 | +8.3 ± 18.9 | -6.7 ± 5.8 | 1.41 ± 0.26 | 1.23 ± 0.44 | 1.34 ± 1.44 | 0.27 ± 0.27 | -4.01 ± 3.36 | 3.8 ± 0.4 |
| Full Sleep Uniform KL | 60.0 ± 36.1 | 21.7 ± 7.6 | +30.0 ± 32.8 | -28.3 ± 18.9 | 1.08 ± 0.56 | 2.03 ± 0.25 | -0.05 ± 0.04 | -0.45 ± 0.26 | -2.00 ± 8.25 | 3.3 ± 0.8 |
| Decoupled EWC | 46.7 ± 12.6 | 50.0 ± 26.5 | +16.7 ± 2.9 | +0.0 ± 5.0 | 1.61 ± 0.33 | 1.29 ± 0.45 | 0.84 ± 1.15 | 1.37 ± 1.88 | -1.60 ± 2.69 | 3.6 ± 0.4 |
| FormatControl | 73.3 ± 23.6 | 10.0 ± 8.7 | +43.3 ± 28.4 | -40.0 ± 34.6 | 0.89 ± 0.78 | 7.63 ± 3.21 | -0.06 ± 0.90 | -5.53 ± 4.43 | +1.46 ± 0.76 | 2.1 ± 0.1 |

### titans

| Arm | Unch. % | Rev. % | Paired Δ unch. pp | Paired Δ rev. pp | Unch. NLL | Rev. NLL | Current − T1 nats | Current − T0 nats | Prose Δ BPB | Adapt s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 70.0 ± 21.8 | 8.3 ± 10.4 | +0.0 ± 0.0 | +0.0 ± 0.0 | 1.48 ± 0.07 | 1.63 ± 0.03 | -0.05 ± 0.02 | -0.13 ± 0.09 | +0.00 ± 0.00 | 5.2 ± 0.8 |
| Plain LwF | 68.3 ± 29.3 | 8.3 ± 14.4 | -1.7 ± 20.2 | -0.0 ± 5.0 | 1.42 ± 0.13 | 1.63 ± 0.02 | -0.05 ± 0.04 | -0.17 ± 0.12 | +0.00 ± 0.00 | 7.3 ± 1.2 |
| Rolling Plain LwF | 68.3 ± 29.3 | 11.7 ± 12.6 | -1.7 ± 20.2 | +3.3 ± 2.9 | 1.42 ± 0.13 | 1.63 ± 0.02 | -0.06 ± 0.04 | -0.17 ± 0.12 | +0.00 ± 0.00 | 7.3 ± 2.1 |
| 10%-Buffer Hybrid LwF-Sleep | 40.0 ± 13.2 | 13.3 ± 12.6 | -30.0 ± 31.2 | +5.0 ± 5.0 | 1.45 ± 0.11 | 1.67 ± 0.04 | -0.07 ± 0.04 | -0.20 ± 0.13 | -0.02 ± 0.01 | 8.2 ± 2.5 |
| Full Sleep Uniform KL | 53.3 ± 15.3 | 10.0 ± 10.0 | -16.7 ± 7.6 | +1.7 ± 16.1 | 1.41 ± 0.12 | 1.75 ± 0.06 | -0.08 ± 0.05 | -0.32 ± 0.18 | -0.03 ± 0.01 | 5.8 ± 1.4 |
| Decoupled EWC | 75.0 ± 13.2 | 15.0 ± 17.3 | +5.0 ± 10.0 | +6.7 ± 7.6 | 1.48 ± 0.07 | 1.63 ± 0.03 | -0.02 ± 0.02 | -0.14 ± 0.09 | +0.00 ± 0.00 | 6.7 ± 1.7 |
| FormatControl | 100.0 ± 0.0 | 3.3 ± 5.8 | +30.0 ± 21.8 | -5.0 ± 5.0 | 1.23 ± 0.12 | 1.70 ± 0.06 | -0.02 ± 0.06 | -0.33 ± 0.18 | +0.01 ± 0.01 | 5.0 ± 1.0 |

### tmt0+modular_adapter

| Arm | Unch. % | Rev. % | Paired Δ unch. pp | Paired Δ rev. pp | Unch. NLL | Rev. NLL | Current − T1 nats | Current − T0 nats | Prose Δ BPB | Adapt s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 10.0 ± 5.0 | 78.3 ± 2.9 | +0.0 ± 0.0 | +0.0 ± 0.0 | 16.16 ± 0.62 | 1.44 ± 1.34 | 12.60 ± 0.78 | 16.09 ± 2.46 | +1.53 ± 2.26 | 0.7 ± 0.3 |
| Plain LwF | 58.3 ± 5.8 | 35.0 ± 5.0 | +48.3 ± 2.9 | -43.3 ± 2.9 | 1.35 ± 0.52 | 2.50 ± 0.66 | 3.85 ± 0.38 | -0.89 ± 0.18 | +0.28 ± 0.71 | 1.3 ± 0.6 |
| Rolling Plain LwF | 50.0 ± 15.0 | 45.0 ± 8.7 | +40.0 ± 13.2 | -33.3 ± 10.4 | 1.60 ± 0.76 | 2.26 ± 0.61 | 2.61 ± 0.46 | -0.18 ± 0.77 | +0.27 ± 1.08 | 1.3 ± 0.3 |
| 10%-Buffer Hybrid LwF-Sleep | 50.0 ± 8.7 | 45.0 ± 13.2 | +40.0 ± 13.2 | -33.3 ± 10.4 | 1.55 ± 0.53 | 2.07 ± 0.99 | 3.17 ± 1.08 | 0.04 ± 0.43 | +0.56 ± 0.90 | 2.4 ± 0.7 |
| Full Sleep Uniform KL | 70.0 ± 13.2 | 10.0 ± 8.7 | +60.0 ± 10.0 | -68.3 ± 10.4 | 1.73 ± 1.23 | 5.34 ± 1.02 | -0.80 ± 0.10 | -3.14 ± 1.24 | -0.41 ± 2.25 | 1.7 ± 0.3 |
| Decoupled EWC | 10.0 ± 5.0 | 78.3 ± 2.9 | +0.0 ± 0.0 | +0.0 ± 0.0 | 16.15 ± 0.62 | 1.44 ± 1.34 | 12.60 ± 0.77 | 16.08 ± 2.47 | +1.53 ± 2.26 | 1.1 ± 0.4 |
| FormatControl | 95.0 ± 8.7 | 3.3 ± 5.8 | +85.0 ± 10.0 | -75.0 ± 8.7 | 0.20 ± 0.33 | 13.25 ± 1.44 | -0.66 ± 0.80 | -13.07 ± 1.17 | -0.21 ± 0.88 | 0.6 ± 0.0 |
