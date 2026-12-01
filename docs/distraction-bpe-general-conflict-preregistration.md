# Wave 22 preregistration

Host R, WSL CPU, branch `feat/jack-bpe-prose-general-conflict`. The experiment starts directly from `origin/feat/jack-bpe-prose-strong-base` at `eb25302113fc15ea5660e401ff14060306b73635`. Freeze the gate, fixtures, analysis, tests and this preregistration in a single commit before generating any held-out corpus. Record that commit as `freeze_commit` in each raw result. The runner verifies the exact checkout HEAD, direct parent, preregistration and clean Git status through Windows PowerShell, including when Python runs under WSL. Store raw outputs and logs under ignored `runs/`. After the freeze the sole tracked change is `docs/distraction-bpe-general-conflict.md`.

## Gate and input contract

The ingestion layer supplies a verified nonnegative revision bound to the prompt and answer of a source observation. The synthetic corpus simulates that contract with sidecar data. Unverified arrivals carry no revision. Source authentication and binding are deployment prerequisites. Benchmark partition labels are stored separately and joined to plans for auditing. The two baselines have their original text-only input and use the same BPE text as R11. The comparison therefore measures the value of this input contract together with the gating rule.

R11 starts with cached focus facts at revision zero. It retains the highest observed verified revision per prompt. Incompatible verified answers at the same highest revision fence that revision until a newer verified revision arrives. A cached revision-zero focus fact is already in replay and does not qualify for additional incoming writes. All arrivals advance a rolling 192-arrival window. R11 pays for an eligible candidate only if that record has the current verified revision and enough matching verified observations in the window. It resolves each 24-arrival cycle before its wake phase. It uses the same wake/recent caps, focus replay, optimizer and seed-specific starting state as the baselines. R11 uses verified corroboration for admission. R8 and R8-Conflict use their existing recurrence and wake-learnability checks.

## Development calibration

Only seeds `(11, 22, 33)` enter calibration. Sweep minimum verified support over `(1, 2, 3, 4)` with the original 192-arrival window fixed. At full exposure, minimize the sum of wrong and stale candidates, then maximize eligible current revisions and novel facts, then choose the stronger corroboration threshold on a tie. Calibration inspects scheduler eligibility without fitting the model or peeking at held-out metrics.

| Minimum verified support | Current edit candidates | Novel candidates | Wrong candidates | Stale candidates |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6,336 | 8,640 | 0 | 0 |
| 2 | 6,336 | 8,640 | 0 | 0 |
| 3 | 2,880 | 8,640 | 0 | 0 |
| 4 | 0 | 576 | 0 | 0 |

Freeze minimum support at **2**. Development artifact `calibration.json` SHA-256 is `2ef38de5a8f61d087f24ae8513bedf22e4c1830cec84e53e4cf175365e6e74fa`.

## Held-out matrix and outcomes

The only held-out seeds are `(601, 612, 623, 634, 645, 656)`. The held-out runtime rejects seeds at or below 599 and requires exact membership. Restore the same strong BPE focus checkpoint for every arm within a seed. Use dimension 96, 12 warmup and 12 focus epochs, and base learning rate 0.0015 as in Wave 16. Score at 5x and 10x, with 4,800 and 9,600 paid target-token updates per arm. Use the original Wave 16 standard, high-entropy and persistent-answer fixtures, including two true and four wrong same-prompt arrivals per familiar visit in the latter.

- For persistent-single, each familiar visit carries exactly one instance of the persistent wrong answer. Each 5x block includes all 32 original paired visits. Eight extra visits precede four ordinary visits, including two three-visit bursts. Precursor visits have the same persistent wrong answer and no current edit. The removed familiar slots become novel-prompt high-entropy chatter at the same token cost.
- For contested-fresh, substitute repeated copies of the verified obsolete answer at revision zero for the four wrong claims in each persistent-answer visit. The two verified current arrivals compete with those obsolete mentions from the first visit.
- For contested-repeated-stale, use the same stale/current contest at ordinary visits. The precursor schedule mirrors persistent-single and starts with six stale same-prompt arrivals per entity per precursor visit. The subsequent current revision competes with multiple prior stale visits inside the rolling window.

Use the held-out seed as the unit of analysis. Report arithmetic, median and geometric IFR, unchanged, revised, novel and obsolete top-1 recall, and unique wrong and stale arrivals selected for wake or recent sleep. Count an arrival selected at both phases once. Wrong counts combine the two chatter partitions. Stale has its own denominator. For every regime and budget, compute two-sided 95% paired Student-t intervals (df=5) for R11 less each comparator on arithmetic IFR, unchanged recall, revised recall, novel recall and wrong writes. Pair log IFR and exponentiate the difference and endpoints to report the geometric IFR ratio. Intervals are descriptive and unadjusted across comparisons. Retain both budgets regardless of the result.

The primary 10x predictions are zero R11 wrong arrivals written in every regime, including both persistent variants, and higher revised top-1 recall for R11 than R8-Conflict in both contested regimes. Report baseline and R11 means together with paired intervals and any retention or novel-recall trade-offs. Also report same-prompt wrong behavior and the stale-write results. The evidence is specific to this synthetic source contract and these arrival processes.

Run the full standalone Host R WSL pytest command before pushing. Invariance audits replay four cycles after permuting partition labels and compare the schedule, model weights, optimizer and runtime state exactly. The held-out report will record the full freeze SHA, raw SHA-256 digests, and full pytest count and time.
