# Adaptive rolling LwF over eight nights

This experiment starts from `d71bcd5` and uses the same scoped-fact streams, pretrained model, optimizer, probes, and 64 slow updates per arm per night. Online and the previously frozen Selective Rolling mask are the controls.

## Protocol

- Dev seeds were 11, 22, 33, 101, and 102. The test split uses legacy held-out seeds 44, 55, 66, 77, and 88 plus fresh seeds 99, 111, and 122. The previous report is historical context for the diagnosis.
- Each candidate uses one pre-night rolling teacher. The benchmark scores each seen fact with a held-out prompt wrapper and two delimiters. Revised latest and obsolete use the 16 versioned probes at N8. S3 and S4 each contain 16 unchanged probes.
- Dev selection maximizes N8 revision accuracy minus the summed shortfalls from 90% disjoint, 90% revised-latest, and at most 10% obsolete, then subtracts one quarter of the sample SD of the per-seed revision delta against Online. Exact ties use the declared rule order. The development ablations cross the earlier exponential masks A (`gamma=0.5`) and B (`gamma=2`) with rolling and dual teachers at unit KL weight.
- The test matrix reruns the controls and the single frozen candidate on both tracks. The runner rejects buffer reads and writes, verifies that each arm has no episode buffer, and validates the slow-update count and zero prior-buffer bytes on every night.

## Why the original masks dropped

In the previous report, Selective Rolling fell 6.55 pp and Selective Dual fell 12.98 pp on N8 revision accuracy from dev to legacy held-out. Online rose 8.22 pp across the same panels. Disjoint and revised-latest accuracy changed by at most 2.50 pp for both selective masks, and both reached 100% S3 and S4 recall at N4 on the legacy panel. The S3/S4 losses followed the onset of revisions at N5. [Previous eight-night comparison](selective-lwf-8night.md)

Rolling's N8 S3 recall fell 13.75 pp, while S4 rose 1.25 pp. Dual lost 19.58 pp on S3 and 42.92 pp on S4. These two unchanged cohorts account for 8.93 pp of Dual's 12.98 pp overall drop. S4 alone accounts for 6.13 pp. S4 facts themselves never change, so their loss measures interference with unchanged facts while the model learns and retains newer values.

The old opposition mask divides teacher pressure on the observed token by the CE pressure `1 - p(y)`. As the student becomes confident in a token the teacher scores poorly, this ratio grows and the exponential weight approaches zero. Seed differences in confidence can therefore make the same mask strength yield very different effective KL weights.

The five-seed ablation shows an interaction between the anchor and mask strength. Adding the origin teacher raised mean S4 recall by 25.00 pp at A and lowered it by 7.50 pp at B. At fixed dual anchoring, switching A to B changed S4 by between −100.00 and +25.00 pp across seeds. At fixed rolling anchoring, the change ranged from −25.00 to +25.00 pp. Dual A still had a 30.75 pp sample SD on S4. This supports seed-sensitive mask strength and an anchor interaction. The ablation did not vary anchors on the legacy test seeds, so it cannot identify the origin teacher as the cause of their S4 loss.

## Adaptive rules

For student and teacher probabilities `p` and `q`, the CE logit gradient for the observed byte `y` is `g = p - one_hot(y)`. The forward-KL logit gradient is `k = p - q`. The weights are detached. Logit offsets cancel in the probabilities, and the conflict rules use relative magnitudes or angles with no fitted thresholds.

| Rule | Distillation rule |
| --- | --- |
| Overlap | Weight forward KL by the shared probability mass, `1 - TV(p,q)`. |
| KL balance | Weight forward KL by `min(1, 2 KL(p || q) / (KL(q || p) + KL(p || q)))`. |
| Cosine | Weight forward KL by `1 + min(0, cos(g,k))`. |
| Projection | Subtract the component of `k` along `g` when `g · k < 0`. |
| Target ratio | Weight forward KL by the CE target-logit magnitude divided by that magnitude plus opposing KL target-logit pressure. |
| Gradient budget | Weight forward KL by `(1 + max(0, -g · k) / ‖g‖²)⁻²`. This bounds the opposing component to a quarter of the CE component along `g`. |
| Rank projection | Use the running midrank of the teacher's observed-token probability to interpolate between projection at rank zero and full KL at rank one. Rank state is cleared after every night. |

Overlap and KL balance are prediction-only divergence controls. The other rules use the ordinary next-token CE target. Revision tags, probe prompts, and cohort identities enter only the benchmark scoring. Projection and its variants operate in logit space, where the direction is a proxy for interference in the shared model parameters.

## Dev selection

The first pass compared five rules. The second pass evaluated gradient budget and rank projection on the same five seeds. Gradient budget had the highest penalized score (71.08 pp), followed by projection (70.11 pp). Gradient budget reached 72.86% revision overall, 8.21 pp above Online and 5.00 pp below Selective Rolling on dev. Selection was among the seven new rules. The earlier masks stayed as controls and diagnostic ablations.

N8 accuracy in percent, shown as mean ± sample SD over five dev seeds.

| Arm | Disjoint | Revision overall | Revised latest | Obsolete | S3 | S4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 98.75 ± 1.31 | 64.64 ± 10.76 | 97.50 ± 5.59 | 2.50 ± 5.59 | 25.00 ± 29.32 | 31.25 ± 39.03 |
| Selective Rolling | 99.06 ± 1.40 | 77.86 ± 13.04 | 97.50 ± 5.59 | 2.50 ± 5.59 | 57.50 ± 40.12 | 55.00 ± 33.77 |
| Rolling A | 96.88 ± 4.42 | 76.79 ± 14.51 | 95.00 ± 6.85 | 5.00 ± 6.85 | 53.75 ± 44.98 | 51.25 ± 36.55 |
| Selective Dual | 98.44 ± 1.10 | 81.61 ± 13.18 | 95.00 ± 6.85 | 5.00 ± 6.85 | 65.00 ± 38.93 | 76.25 ± 30.75 |
| Dual B | 100.00 ± 0.00 | 73.93 ± 13.47 | 100.00 ± 0.00 | 0.00 ± 0.00 | 42.50 ± 38.38 | 47.50 ± 37.91 |
| overlap | 88.91 ± 8.24 | 71.25 ± 6.57 | 97.50 ± 5.59 | 2.50 ± 5.59 | 28.75 ± 27.81 | 56.25 ± 35.36 |
| kl-balance | 88.28 ± 5.85 | 69.82 ± 11.85 | 92.50 ± 11.18 | 7.50 ± 11.18 | 32.50 ± 33.48 | 42.50 ± 30.43 |
| cosine | 98.44 ± 1.91 | 70.54 ± 8.70 | 100.00 ± 0.00 | 0.00 ± 0.00 | 22.50 ± 27.10 | 52.50 ± 35.79 |
| projection | 96.09 ± 2.92 | 72.50 ± 11.19 | 100.00 ± 0.00 | 0.00 ± 0.00 | 33.75 ± 27.81 | 53.75 ± 36.34 |
| target-ratio | 97.66 ± 2.34 | 69.46 ± 10.23 | 97.50 ± 5.59 | 2.50 ± 5.59 | 35.00 ± 22.36 | 38.75 ± 40.12 |
| gradient-budget | 99.06 ± 0.86 | 72.86 ± 13.49 | 100.00 ± 0.00 | 0.00 ± 0.00 | 51.25 ± 46.01 | 43.75 ± 39.53 |
| rank-projection | 96.09 ± 3.03 | 66.96 ± 9.17 | 100.00 ± 0.00 | 0.00 ± 0.00 | 22.50 ± 26.00 | 35.00 ± 33.25 |

## Reproduction

```sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=./src
python -m tmt.runtime.adaptive_lwf_8night dev --jobs 5 > dev.jsonl
python -m tmt.runtime.adaptive_lwf_8night select --dev-results dev.jsonl
# Run the fixed comparison from the documented freeze commit.
python -m tmt.runtime.adaptive_lwf_8night test --jobs 5 > test.jsonl
python -m pytest -q -p no:cacheprovider
```

Each JSON line contains all arm results for one seed and track. To summarize, use N8 from each track and compute the sample SD across seeds. Compute each paired delta within the same seed and track before taking its mean and sample SD. Positive deltas favor the adaptive arm except for obsolete accuracy, where lower is better.
