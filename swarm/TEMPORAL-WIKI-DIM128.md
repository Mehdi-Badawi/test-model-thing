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

The two sleep arms record pre-write and post-write FP16 logits during a current-stream pass with a transient fast decoder. They discard the fast decoder before sleep and score the slow model or slow base plus modular adapter. Sleep shuffles the pooled historical and current documents without replacement within each template until the pool wraps. Historical records retain the labels available at their arrival, so replay can reinforce an obsolete value. Both sleep arms can hold one full transient current-stage buffer in addition to historical storage. Historical payload uses one int32 length, int32 token IDs, and both FP16 logit arrays. The hybrid reads just the post-write array and token payload during replay. Teacher and Fisher/weight bytes count weight tensors. These budgets exclude optimizer state, general workspace, and object overhead.

The comparisons pair seeds, the initial model within each configuration, optimizer steps, and total optimized tokens. Sleep trades some fresh optimization for replay and adds a forward-only wake pass. Teacher inference adds work in the LwF arms. The 0%, 10%, and 100% methods also have different objectives. Their differences compare complete methods under the stated budgets.

## Development and freeze

Development used seeds 11, 22, and 33 across all six configurations. We compared two hybrid anchor settings and two EWC strengths. Selection used the mean of T2 unchanged and revised recall, weighting the six configurations and three seeds equally. The Plain and Rolling arms use the preselected weight 1 and temperature 1. The selected hybrid matches that T0 anchor scale and adds the sleep teacher term and replay.

| Development candidate | Mean unchanged % | Mean revised % | Balanced % |
| --- | ---: | ---: | ---: |
| Hybrid weight 4, temperature 0.5 | 59.17 | 27.50 | 43.33 |
| **Hybrid weight 1, temperature 1** | **55.56** | **39.17** | **47.36** |
| EWC strength 100 | 30.00 | 59.17 | 44.58 |
| **EWC strength 1,000** | **33.06** | **58.06** | **45.56** |

The setting choices are common across configurations. They were committed before any evaluation on seeds 44, 55, or 66.

## Reproduce

Use the provisioned WSL1 CPU environment with the required compiler and cache settings. Use a Linux Git checkout at the freeze commit with a clean source tree. Set `PYTHON` to the existing environment's Python executable, `FREEZE_SHA` to the frozen commit, and `RESULTS` to a new output filename.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src "$PYTHON" -m tmt.runtime.temporal_wiki dev --output "$DEV_RESULTS"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src "$PYTHON" -m tmt.runtime.temporal_wiki dev --dev-grid --output "$GRID_RESULTS"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src "$PYTHON" -m tmt.runtime.temporal_wiki held-out \
  --freeze-sha "$FREEZE_SHA" --output "$RESULTS"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src "$PYTHON" scripts/report_temporal_wiki.py "$RESULTS"
```

Use unused paths for `DEV_RESULTS` and `GRID_RESULTS`. The CLI selects the seeds by phase and checks the Git revision and source status before opening held-out output. Each JSONL record contains all arms and phase metrics for one seed and configuration. The report script checks the full matrix, parameter matching, and paired replay/optimizer budgets before tabulating results.
