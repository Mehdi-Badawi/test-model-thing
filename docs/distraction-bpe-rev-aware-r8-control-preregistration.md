# Wave 24 preregistration

Host R WSL1 CPU. Wave 24 starts at Wave 22 commit `6db8108d0136267db7bafbd0c82a18f85b38fecb` and addresses the Claude audit's M1 comparator and L3 ingestion assumptions. Freeze the code, tests, and this protocol together before starting the held-out matrix. The runner verifies the full freeze SHA, direct parent and clean tree immediately before and after execution. It creates an exclusive start marker in ignored `runs/` before launching the five seeds.

## Matched conditions

Each arm starts from the same seed's Wave 22 BPE focus checkpoint. All arms see the same ordered prose within a regime and pay for the same number of target-token updates. Use 5x and 10x exposure checkpoints at 4,800 and 9,600 paid updates. Partition and cohort labels are available only to reporting. Audit the first four cycles for label invariance across all arms and regimes.

- R8-Conflict uses the original text-only recurrence, ambiguity and paid wake feedback rules.
- R8-Conflict+RevMeta and R11 receive identical `Observation` sequences. Both screen for the current verified answer after resolving the entire cycle, fence same-revision conflicts and exclude cached revision-zero focus answers. R8-Conflict+RevMeta applies its existing recurrence, ambiguity and wake feedback rules to the screened observations. Screened-out arrivals still age the 192-arrival window. R11 instead uses corroboration of matching verified observations in that same window. Thus the two adjacent comparisons estimate the sidecar screen effect under R8-Conflict and the scheduler rule effect conditional on the same sidecar policy.
- R11-Bounded additionally rejects advances greater than one from the last observed in-range head, using zero for unseen prompts. The fixture's genuine sequence advances from zero to one. Rejected observations age the support window without updating counts or the head. This policy assumes contiguous source revisions and can reject legitimate skips. Forged in-range revisions remain possible if source verification fails.

The three clean regimes are the Wave 22 contested-fresh, contested-repeated-stale and persistent-single fixtures. The bounded gate also runs on clean persistent-single as a matched control.

## Metadata stress

- **20% unsigned genuine revisions** inherits contested-fresh. For 16 randomly selected familiar prompts with four genuine edit arrivals each, remove verification from all 64 edit arrivals, out of 320. The 20% denominator is genuine familiar edit arrivals at 10x. New facts retain their verified metadata. Both clean and stress panels identify the same 16 edited prompts.
- **1% false-high spoofing** inherits persistent-single. For 19 distinct randomly selected familiar prompts, set the first existing same-prompt wrong observation's sidecar to revision 1,000,000. This is 19 of 1,920 total arrivals, nearest integer to 1%, with one injected mark per target. The fixture represents corrupted ingestion output. Both clean and stress panels identify the same 19 edited prompts and count writes to the same injection slots.

Within each clean/stress pair the full ordered text, corruption cohorts and labels are identical. The changed metadata is the only intervention. Measure the effect on overall revised recall, target cohort recall and genuine writes. In particular, a false-high singleton may fence genuine revisions without receiving any paid writes itself.

## Calibration and analysis

The only calibration seeds are `(11, 22, 33)`. Sweep R11 support over 1 to 4 on scheduler eligibility across the five regimes. At 10x first minimize eligible wrong and stale rows, then maximize eligible genuine revisions and novel facts, then prefer higher support on ties. Set maximum advance to one from the fixture's contiguous version contract.

| Support | Genuine edit candidates | Novel candidates | Wrong or stale candidates |
| ---: | ---: | ---: | ---: |
| 1 | 3,804 | 7,200 | 57 |
| 2 | 3,804 | 7,200 | 0 |
| 3 | 0 | 7,200 | 0 |
| 4 | 0 | 864 | 0 |

Freeze minimum support at two. The development calibration JSON SHA-256 is `7f330cea5c525c872aeec3d55ecd52df24e3c0ec4af9bf3576847105382bc4e1`.

The only held-out seeds are `(6201, 6212, 6223, 6234, 6245)`. Use the seed as the unit of analysis. Report mean Wave 22 IFR, unchanged, revised, novel and obsolete top-1 recall, wrong and stale writes, and the relevant cohort results. A write is a unique incoming record selected for paid wake or recent sleep.

The pre-freeze seed audit checked Git history and reflogs, origin refs, and 128 registered worktrees, including ignored text artifacts. The only history match was the advance allocation of this experiment in the swarm board at `eb8f89f`. No prior execution or result used the five seeds.

Use two-sided paired Student-t tests and 95% intervals with four degrees of freedom. Report sidecar screen (R8-Conflict+RevMeta minus R8-Conflict) and R11 rule (R11 minus R8-Conflict+RevMeta) at both budgets in every regime. Include stress minus clean for each stress arm, and bounded minus R11 on clean persistent-single and its stress version. Test revised recall, arithmetic IFR, and combined wrong plus stale writes throughout. Add target revised recall and target genuine writes for contrasts in the two stress regimes. Holm-adjust all 162 p-values as one family. Confidence intervals are pointwise. Identical paired differences use a point interval and a p-value of one for zero difference or zero for nonzero difference, the zero-variance limit.

Run the full standalone Host R WSL1 CPU pytest suite before pushing. The held-out report records the freeze SHA, artifact digests, and verification results. After freeze, limit tracked changes to the report.
