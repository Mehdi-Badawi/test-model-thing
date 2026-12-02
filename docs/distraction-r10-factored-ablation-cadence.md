# Wave 24 R10 factored ablation and cadence-matched chatter

Base commit `f89cffb3df6e94aad237541c824322a8c8a5f6c3` from `origin/feat/jack-r10-stability-multitoken`. The Wave 24 design addresses the Claude audit of [Wave 21](distraction-r10-stability-multitoken.md) with cadence-matched and phase-shifted controls for M1 and separately varied stability factors for M2.

## Frozen protocol

| Arm | Stream LR | Cadence | Wake/recent caps | Focus sleep replay |
| --- | ---: | --- | --- | --- |
| `R10-1.00` | 1.00× | Off | 6/3 | Sampled |
| `R10-0.60` | 0.60× | Off | 6/3 | Sampled |
| `R10-stable-1.00` | 1.00× | On | 12/6 | Rotated |
| `R10-stable-0.60` | 0.60× | On | 12/6 | Rotated |
| `cadence-off-1.00` | 1.00× | Off | 12/6 | Rotated |
| `cadence-off-0.60` | 0.60× | Off | 12/6 | Rotated |
| `R8-Conflict` | 1.00× | Off | 12/6 | Sampled |
| `Online` | 1.00× | Off | All arrivals | None |

`R8-Conflict` applies the recurrent-alternative veto from Wave 22 to the synthetic benchmark's wrapper-stripped R8 key. `Online` uses the existing `R1` training path. The toggle arms isolate cadence while holding the stable replay policy and caps fixed. The two cadence-off versus R10 contrasts estimate the combined caps and replay change. Each learning-rate contrast uses identical ordered optimizer inputs within its arm family. The cadence-by-LR interaction compares those LR effects in the two stable-policy families.

All arms start from the same post-focus parameters and optimizer state within each seed and regime. Warmup and focus use six and 12 epochs respectively. Checkpoints are at 0, 12,960 and 25,920 stream optimizer updates. Sleep arms spend half of the stream budget in each of wake and sleep. The loss, model width and token budget follow Wave 21.

Standard, Hard and Mixed retain the parent fixtures. The two stress regimes use the Mixed background. Three unfamiliar facts carry a false answer each with its distinct reference answer held back. The 24-record scheduler cycles contain one attack arrival per occupied cycle. An evenly spaced sequence occupies 23 of 32 cycles, a second sequence occupies 12 consecutive cycles, and a third sequence occupies 12 cycles at stride two. Each pattern repeats from cycle 60. Alternating attack occurrences start in opposite halves of their designated cycles. The shifted fixture moves each false claim 12 arrival slots later and exchanges displaced fixed-answer chatter along the affected positions. This changes bin occupancy by producing some same-cycle collisions and some gaps while preserving the full claim multiset at 5× and 10×, the per-claim exposure, and the positions of all other cohorts between the two stress regimes.

The development split is `(11, 22, 33)`. The held-out split is `(6101, 6112, 6123, 6134, 6145)`. The runner accepts only the exact seed tuple for each split. The held-out launcher checks Windows Git HEAD and worktree cleanliness immediately before and after the CPU evaluation. Its canonical ignored output directory and exclusive protocol file prevent reuse after the first attempt.

The primary stability outcomes are Hard stable recall, its across-seed minimum and standard deviation, and Hard IFR and stable NLL. Mixed measures legitimate novel recall and fixed-answer chatter rejection. The stress outcomes are false-claim buffer admission, unique paid-arrival rate, and greedy recall of the false answer under the two exam prompts. One paid arrival is sufficient to demonstrate that a false assertion passed the gate. Paid admission and durable false-answer recall measure different outcomes.

The verifier uses seed-level paired differences, pointwise two-sided 95% Student-t CIs and two-sided t-test p-values. Holm adjustment covers the full set of planned contrasts and available metrics within each split and budget. Constant nonzero differences have zero-width descriptive intervals and undefined t-test p-values. They stay in the adjustment denominator. Identically zero differences receive p=1. Reported recall and rate contrasts are in percentage points.
