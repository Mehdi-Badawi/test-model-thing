# Wave 24: IDF two-stage OOD rejection and fact-weighted adapter recall on Host R CPU

Wave 24 asks two questions on the Wave 22 contextual byte-key task, dimension 256 only. (A) Does a late-interaction (MaxSim) rejector with IDF weighting, background suppression, a top-1 minus top-2 slot margin and a first-stage floor reject near-collision, trained and untrained-byte OOD keys better than Wave 22's calibrated cosine gate? (B) Does a frozen-trunk routed readout, with the loss up-weighted at the answer position, recall revised multi-byte facts at a matched update and target budget against Online and Selective Conflict-Masked LwF?

**Summary.** Both answers are mostly negative or mixed, and the intervals are wide because there are three held-out seeds.

- The pooled-context rejector (`new_contextual`) selected on development is Wave 22's score plus a first-stage floor. It ranks identically to Wave 22 on every held-out metric (AUROC difference exactly 0). It lowered near-collision activations by 12.5 percentage points (paired CI −65.5 to +40.5 points), which is not distinguishable from zero.
- The Read-matched IDF two-stage rule (`new_read`) did not reduce near-collision activations versus the plain-cosine control (193/768 vs 189/768). It gained trained-OOD and background ranking but lost near-collision AUPRC and untrained-byte ranking. It routes **0/96** paraphrase probes, so it gives up paraphrase recall.
- The adapter beat Selective LwF on updated Read recall (80/96 vs 62/96, paired difference +18.75 points, CI +11.0 to +26.5). It was statistically tied with Online (80/96 vs 75/96, CI −14.3 to +24.7 points). Raising the fact-position weight from 1 to 8 gave 80/96 vs 78/96 (CI −14.1 to +18.2 points), so no benefit of the weighting is demonstrated.
- Detached logits were exactly `0.0` in all three held-out runs, over 448 probes each.

## Setup

Every key is two three-byte segments joined by a hyphen, with a one-byte answer from `1234`. Each seed has 32 enrolled keys, 16 background, 16 disjoint trained-OOD, 16 untrained-byte controls and 128 near-collision keys (four edit types per enrolled key). A TMT0 model with dimension 256, four blocks and four slots receives 48 warmup updates over all trained entities with their original codes, and the warmup base is the shared starting point. The probe set is 448 rows per seed: Save, Read and paraphrase templates for enrolled keys, and Read and paraphrase for every negative group. All runs used the MLX CPU stream on Host R WSL1 (MLX 0.32.5). Development ran three seeds in parallel workers and held-out ran three. Another agent's pytest was active on the shared host, so wall seconds (176 to 201 per held-out seed) are not meaningful performance measurements.

### Part A rejector

For each query the router computes per-byte contrast vectors over the seven key positions (features minus the same row with the key replaced by `?`), normalized per byte. Three score sources share one forward pass:

- `final`: the Wave 22 cosine of the last key byte against enrolled prototypes. This reproduces the Wave 22 scores exactly (tested to 1e-6).
- `flat`: MaxSim over the seven key bytes. Each query byte takes its best cosine over a prototype's bytes, averaged with equal weights.
- `idf`: the same MaxSim with weights `ln((N+1)/(df+1))+1`. The document frequency uses the 48 enrolled and background keys, so the shared hyphen weighs least and bytes never seen at enrollment weigh most. This uses byte statistics of the enrolled set, not a key-to-label lookup.

A rule is `top1 − w_bg · background + w_margin · (top1 − top2)`, where `top2` is the best score among prototypes in a different slot than the winner. An optional first stage requires `top1 ≥ stage1`, set to the `ceil(0.995 n)`-th highest dev positive score. The second-stage threshold is the largest value that keeps at least 99% of dev positives. The development grid is 3 sources × 3 background weights × 3 margin weights × {single, two-stage} = 54 rules per operating point. Two operating points were calibrated: `contextual` (positives are Read plus paraphrase, as in Wave 22) and `read` (Read only). Selection minimized the macro mean false-activation rate over near-collision, trained-OOD and untrained-byte negatives in matching templates. Ties went to more correct slots, then single-stage, then smaller weights, then source order. Controls fit the plain top-1 cosine threshold (`final`, no background, no margin) at the same 99% rate.

Frozen rules (selected on seeds 11, 22, 33):

| Name | Source | Background weight | Margin weight | Two-stage floor | Threshold |
| --- | --- | --- | --- | --- | --- |
| `new_contextual` | final | 1.0 | 0.0 | 0.868790328502655 | −0.007993519306182861 |
| `control_contextual` | final | 0.0 | 0.0 | none | 0.8693578839302063 |
| `new_read` | idf | 1.0 | 0.0 | 0.9514443278312683 | 0.008335649967193604 |
| `control_read` | final | 0.0 | 0.0 | none | 0.9871507287025452 |

`wave22` is the frozen Wave 22 dimension-256 rule (`1.0 × background`, threshold −0.007993519306182861) and `raw` is its 0.99 floor with a background veto. Both were also evaluated on the new held-out keys. The development macro false-activation rates were 0.680 for `new_contextual` vs 0.784 for its control, and 0.237 for `new_read` vs 0.431 for its control. The `new_contextual` threshold equals Wave 22's because the winning candidate is the same cosine-minus-background score fit at the same 99% rate on identical development probes, so the only change is the first-stage floor.

### Part B recall

For each seed the 32 enrolled keys receive revised codes (each code advances one step in `1234`, wrapping). All arms train on the 32 revised Save rows only, for exactly 32 optimizer updates over batches of 16 rows, which is 8,192 presented targets per arm (checked and logged). Evaluation uses held-in Save, held-out Read and the paraphrase template, so Read and paraphrase test template shift.

- **Adapter arm.** A rank-32 gated readout (65,664 parameters, four slots) on the contrast between the key and a neutral key span, zero-initialized, constant-rate AdamW from step 0. Its cross-entropy weights the answer position by `w` and renormalizes the total token weight, and slot losses are summed per active slot. The base is frozen. Training gates use each enrolled key's enrollment slot. At test time a probe's gate comes from a rule, or from `forced` (enrolled probes forced onto their enrollment slot, an upper bound that ignores rejection).
- **Online** and **Selective Conflict-Masked LwF** reuse `train_method` with the model's own optimizer at a rate chosen from the equal three-candidate grids of the trained-OOD eight-night wave (`Online` 0.0015, 0.003, 0.006; LwF `(rate, teacher weight)` of (0.0015, 0.25), (0.003, 1), (0.006, 4)). The observed learning rate and update counts were asserted.
- Adapter candidates were weight `{1, 8, 32}` × rate `{0.003, 0.006}`. Every arm was selected by mean forced updated-Read recall over the dev seeds, then Read retention, then smaller weight and rate.

Selected: adapter weight 8, rate 0.003 (dev mean forced updated-Read recall 61.5%); Online rate 0.006 (71.9%); Selective LwF rate 0.003 and weight 1 (66.7%). On development, Online at its selected rate **exceeded** the adapter, so the adapter was not tuned into a win. Held-out runs the selected adapter plus a weight-1 control at the same rate.

## Held-out results

Seeds were `6601, 6612, 6623`. Percentages pool the three seeds, each of which has 96 enrolled and 96 paraphrase probes per template and (for negatives) 768 near-collision, 96 trained-OOD and 96 untrained-byte probes across both templates. Ranking metrics compare each group with matched-template enrolled positives.

### Rejection and ranking (pooled over both templates)

| Group | Arm | Active | AUROC | AUPRC | FPR@99% TPR |
| --- | --- | --- | --- | --- | --- |
| near-collision | raw | 148/768 (19.27%) | 0.6356 | 0.4583 | 96.48% |
| near-collision | wave22 | 716/768 (93.23%) | 0.6435 | 0.2849 | 98.05% |
| near-collision | control_contextual | 654/768 (85.16%) | 0.6356 | 0.4583 | 96.48% |
| near-collision | new_contextual | 620/768 (80.73%) | 0.6435 | 0.2849 | 98.05% |
| near-collision | control_read | 189/768 (24.61%) | 0.6356 | 0.4583 | 96.48% |
| near-collision | new_read | 193/768 (25.13%) | 0.7067 | 0.4131 | 95.57% |
| trained-OOD | raw | 9/96 (9.38%) | 0.6395 | 0.8287 | 98.96% |
| trained-OOD | wave22 | 83/96 (86.46%) | 0.7767 | 0.8744 | 95.83% |
| trained-OOD | control_contextual | 81/96 (84.38%) | 0.6395 | 0.8287 | 98.96% |
| trained-OOD | new_contextual | 72/96 (75.00%) | 0.7767 | 0.8744 | 95.83% |
| trained-OOD | control_read | 16/96 (16.67%) | 0.6395 | 0.8287 | 98.96% |
| trained-OOD | new_read | 15/96 (15.62%) | 0.8016 | 0.9027 | 94.79% |
| untrained bytes | raw | 0/96 (0.00%) | 0.9092 | 0.9620 | 71.88% |
| untrained bytes | wave22 | 78/96 (81.25%) | 0.7641 | 0.8187 | 91.67% |
| untrained bytes | control_contextual | 43/96 (44.79%) | 0.9092 | 0.9620 | 71.88% |
| untrained bytes | new_contextual | 41/96 (42.71%) | 0.7641 | 0.8187 | 91.67% |
| untrained bytes | control_read | 0/96 (0.00%) | 0.9092 | 0.9620 | 71.88% |
| untrained bytes | new_read | 0/96 (0.00%) | 0.8407 | 0.9314 | 95.83% |
| background | new_read | 0/96 (0.00%) | 0.9709 | 0.9853 | 22.92% |
| background | control_read | 19/96 (19.79%) | 0.6397 | 0.8298 | 98.96% |

The `new_contextual` and `wave22` rows have identical ranking because they score identically. The same holds for `control_*` and `raw`, whose score is the cosine. Differences in activations come only from thresholds and the floor.

Routing of enrolled probes (pooled over seeds, correct slot of total 96):

| Arm | Read active / correct slot | Paraphrase active / correct slot / correct prototype |
| --- | --- | --- |
| raw | 95/96, 95 | 0, 0, 0 |
| wave22 | 96/96, 96 | 91, 67, 37 |
| control_contextual | 96/96, 96 | 67, 55, 32 |
| new_contextual | 96/96, 96 | 66, 55, 32 |
| control_read | 96/96, 96 | 0, 0, 0 |
| new_read | 96/96, 96 | 0, 0, 0 |

Per seed, near-collision activations and AUROC for the Read-matched pair, and the context pair, were:

| Seed | wave22 near | control_ctx near | new_ctx near | control_read near | new_read near | control_read AUROC | new_read AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6601 | 247/256 | 255/256 | 246/256 | 74/256 | 69/256 | 0.6880 | 0.8032 |
| 6612 | 243/256 | 256/256 | 243/256 | 85/256 | 73/256 | 0.6557 | 0.6675 |
| 6623 | 226/256 | 143/256 | 131/256 | 30/256 | 51/256 | 0.6418 | 0.6926 |

### Paired Student-t intervals

Seed differences are paired over the three held-out seeds, with a two-sided 95% interval from the t distribution with 2 degrees of freedom (critical value 4.3027). With n = 3 the intervals are wide, and per-seed values are in the raw JSON. Mean rates are in absolute proportion, so −0.0443 is 4.43 percentage points.

| Comparison | Metric | Mean | 95% CI |
| --- | --- | --- | --- |
| new_contextual − wave22 | near activations | −0.1250 | −0.6545, +0.4045 |
| new_contextual − wave22 | near / trained / untrained AUROC | 0.0000 each | 0.0000, 0.0000 |
| new_contextual − wave22 | paraphrase correct-slot rate | −0.1250 | −0.6628, +0.4128 |
| new_contextual − control_contextual | near activations | −0.0443 | −0.0645, −0.0241 |
| new_contextual − control_contextual | near AUPRC | −0.2260 | −0.4170, −0.0350 |
| new_contextual − control_contextual | trained-OOD activations | −0.0938 | −0.1714, −0.0161 |
| new_contextual − control_contextual | untrained AUROC | −0.1839 | −0.2995, −0.0683 |
| new_contextual − control_contextual | untrained FPR@99% TPR | +0.7083 | +0.2340, +1.1827 |
| new_read − control_read | near activations | +0.0052 | −0.1635, +0.1739 |
| new_read − control_read | near AUROC | +0.0593 | −0.0704, +0.1890 |
| new_read − control_read | near AUPRC | −0.0786 | −0.1518, −0.0053 |
| new_read − control_read | trained-OOD AUROC | +0.1413 | −0.1590, +0.4416 |
| new_read − control_read | untrained AUROC | −0.1554 | −0.5145, +0.2036 |
| new_read − control_read | untrained FPR@99% TPR | +0.6875 | −0.1304, +1.5054 |
| new_read − raw | near AUPRC | −0.0786 | −0.1518, −0.0053 |
| new_contextual − raw | near activations | +0.6146 | +0.2585, +0.9706 |

Several intervals extend past the unit range because n = 3 and the paired differences are large. Only a minority exclude zero, and the ones that do mostly favor the controls (lower near AUPRC, lower untrained AUROC, higher untrained FPR@99% TPR). The one clearly favorable interval is fewer activations than `control_contextual`, which comes from the first-stage floor lowering all activations, including paraphrase activations (66 vs 67).

### Recall closure

Counts pool three seeds. "Near leak→new" counts near-collision probes (768 over both templates) whose predicted code equals the original key's **revised** code. The unmodified base already scores 162/768 on this measure by chance, so excess over the base is the signal. "Changed" counts near-collision predictions that differ from the base prediction.

| Arm / gate | Save new | Read new | Paraphrase new | Retained Read old | Near leak→new | Near changed | Untrained changed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base (no update) | 19/96 | 19/96 | 20/96 | 31/96 | 162/768 | 0/768 | 0/96 |
| online lr=0.006 | 75/96 | 75/96 | 58/96 | 26/96 | 372/768 | 591/768 | 85/96 |
| lwf lr=0.003 weight=1 | 64/96 | 62/96 | 47/96 | 32/96 | 322/768 | 550/768 | 49/96 |
| adapter w=1 [forced] | 80/96 | 78/96 | 54/96 | 31/96 | 162/768 | 0/768 | 0/96 |
| adapter w=8 [forced] | 83/96 | 80/96 | 53/96 | 31/96 | 162/768 | 0/768 | 0/96 |
| adapter w=8 [raw gate] | 83/96 | 80/96 | 20/96 | 31/96 | 226/768 | 114/768 | 0/96 |
| adapter w=8 [wave22] | 83/96 | 80/96 | 42/96 | 32/96 | 337/768 | 545/768 | 44/96 |
| adapter w=8 [new_contextual] | 83/96 | 80/96 | 42/96 | 32/96 | 334/768 | 454/768 | 26/96 |
| adapter w=8 [new_read] | 83/96 | 80/96 | 20/96 | 32/96 | 188/768 | 135/768 | 0/96 |

Paired differences, adapter w=8 minus the comparison (seed means with 95% t intervals, as proportions of each seed's 32 probes per cell or 256 near probes per template):

| Gate | Comparison | Read new | Paraphrase new | Retained Read old | Near leak→new |
| --- | --- | --- | --- | --- | --- |
| forced | Online | +0.0521 (−0.1433, +0.2474) | −0.0521 (−0.4796, +0.3755) | +0.0521 (−0.0665, +0.1707) | −0.2734 (−0.3719, −0.1750) |
| forced | Selective LwF | +0.1875 (+0.1099, +0.2651) | +0.0625 (−0.5236, +0.6486) | −0.0104 (−0.2058, +0.1849) | −0.2083 (−0.3879, −0.0288) |
| forced | adapter w=1 | +0.0208 (−0.1408, +0.1824) | −0.0104 (−0.2476, +0.2267) | 0.0000 | 0.0000 |
| new_read | Online | +0.0521 (−0.1433, +0.2474) | −0.3958 (−0.7544, −0.0373) | +0.0625 (−0.0720, +0.1970) | −0.2396 (−0.2544, −0.2248) |
| new_contextual | Online | +0.0521 (−0.1433, +0.2474) | −0.1667 (−0.6658, +0.3324) | +0.0625 (−0.0928, +0.2178) | −0.0495 (−0.1872, +0.0882) |

## Findings and tradeoffs

1. **IDF/MaxSim did not fix near-collision rejection.** At the Read-matched operating point `new_read` activated 25.13% of near-collision probes against 24.61% for the control, with AUPRC 0.4131 against 0.4583. The development ranking (macro false-activation 0.237 vs 0.431, including trained-OOD 16.7% vs 64.6%) did not transfer. On held-out seeds the control rule was already at 16.7% trained-OOD activation, so the margin of improvement vanished. This is a development-to-held-out regression to the mean, and it also shows that three seeds select noisily.
2. **Better background and trained-OOD ranking, worse untrained bytes.** `new_read` ranked background keys much better (AUROC 0.9709 vs 0.6397, FPR@99% TPR 22.9% vs 99.0%) and trained-OOD keys moderately better (0.8016 vs 0.6395), but untrained-byte ranking fell from 0.9092 to 0.8407 and its FPR@99% TPR rose from 71.9% to 95.8%. The latter intervals include zero for the Read-matched pair.
3. **The pooled-context rule is a restatement of Wave 22.** `new_contextual` activates 81% of near-collision probes, 75% of trained-OOD probes and 43% of untrained-byte probes. The score, and therefore the ranking, equals Wave 22. Only 66 of 96 paraphrases are routed, and 55 of those to the correct slot. Wave 22's gate routed 91 and 67. Accepting paraphrases and rejecting lookalikes remain in direct conflict in this representation.
4. **Paraphrase routing is the cost of the Read-matched rule.** Neither `raw`, `control_read` nor `new_read` activates any paraphrase probe, so a gated adapter recalls only 20/96 paraphrases, which equals the un-updated base. Online recalls 58/96 because it edits the shared weights, at the price of changing 591/768 near-collision predictions and 85/96 untrained-byte predictions.
5. **Adapter vs Online and LwF.** Under forced gating the adapter reached 80/96 updated Read recall, 75/96 for Online and 62/96 for Selective LwF. Only the LwF difference excludes zero. Under the `new_read` gate the adapter's paraphrase recall is 0.3958 lower than Online's (CI −0.7544 to −0.0373). Adapter side effects on non-enrolled probes are exactly zero when forced (162/768 matches the base) and 135/768 changed predictions under `new_read`, but 454 to 545 changed under the two pooled-context gates because those gates activate most near-collision probes.
6. **Fact-position weighting is not shown to help.** Weight 8 against weight 1 gave 80/96 against 78/96 on Read and no difference on paraphrase. On development, mean forced updated-Read recall for weights 1, 8 and 32 at rate 0.003 was 59.4%, 61.5% and 59.4%, a spread of 2.1 points. The Wave 17 benefit of heavy fact weighting is not reproduced for these multi-byte keys under Save-only training.
7. **Retention is not interpretable.** After 48 warmup updates the base recalls retained old codes at 31/96 (32%), close to the 25% chance level of a four-way choice. Retention differences are therefore noise around chance, and the near-leak counts above must be read relative to the base's 162/768.

## Limits

- The task is synthetic: four-way codes, seven-byte uppercase keys and a hyphen delimiter, with the answer position fixed at the end of the row. Results characterize this routing stress test, not natural language.
- Three held-out seeds give 2 degrees of freedom. The t intervals are valid under paired-difference normality, which cannot be checked with three points, and they are much wider than the proportions' binomial error. Probes within a seed are not independent samples.
- The 54-rule grid and the three baseline grids were selected on three development seeds. The adapter had a 6-point grid against 3 points for each baseline, a modest search advantage that did not produce a development win over Online.
- The first-stage floor uses the `ceil(0.995 n)` quantile, which with 192 and 96 dev positives equals the minimum dev positive score, so it only rejects scores below every dev positive.
- The adapter arm reuses cached frozen-base features (the base never changes), whereas Online and LwF update the base, and the arms differ in objective, parameter count (65,664 adapter vs 921,345 base parameters), compute and the shared update count. Equal updates and targets do not imply equal FLOPs.
- Training uses Save rows only for all arms, with Read and paraphrase as template shifts. Online and Selective LwF did not use the fact weight.

## Freeze, evidence and reproduction

The branch starts at `23e0cc8` (`origin/feat/adapter-ood-margin-near-collision`, PR draft #89) and nothing was pushed, opened or commented on at `upstream`. Code, tests and runner were committed at **`d44391dc5079f8bafcdcae5b14af9ac6ec0f461d`** after the development run and before any held-out run. The first development run crashed on a list-versus-bytes bug and was re-run after the fix. Before freezing, the frozen held-out path (frozen rules, held-out arm plan, isolation audit, paired analysis, strict-JSON dump) was rehearsed on development seeds 11 and 22 only. The held-out evaluation ran once, with an exclusive single-attempt marker, from the frozen commit. The runner verified `HEAD == freeze` and a clean tree through Windows Git before and after (the run passed both checks), and `git diff d44391d..HEAD -- src/ test/` is empty.

Seeds 6601, 6612 and 6623 were scanned before use. The scan searched every commit on every ref (670 commits), every readable sibling worktree and the main checkout for standalone integers 6600 to 6630 (excluding decimals such as `0.6601`) and found none. The largest earlier held-out seed found was 6245, which the runtime guard enforces as a lower bound.

SHA-256 digests of frozen files (as committed at `d44391d`):

- `src/tmt/runtime/adapter_ood_negative_margin.py` — `74d92c1ef8af9d13ead048c68ebadb6cca9788dd5f13cbd057cbe524d15bf76f`
- `test/runtime/test_adapter_ood_negative_margin.py` — `56cfe8c237cf6a77ad0489d2000e737224940b41bc26f2c8fffdb87fed5b72ca`
- `scripts/run_adapter_ood_negative_margin.py` — `8d93f5a4a62c03962eb1d6100fce4695251d71bee0e09565504499ed0ef6704f`

Ignored artifacts and SHA-256 digests:

- `runs/wave24-dev.json` — `30665afe12becb977ca5d0fbbbed4bb67bdf0c3157bb04d7c8913d69ca3fbd04`
- `runs/wave24-heldout.json` — `d30634159f8da15a7585e980625847b50b1a714c802583924f8d602c44d02d19`

The tables above were transcribed from these two files by a throwaway script that is not part of the frozen code. All tracked paths exclude `runs/`.

Detach and isolation checks held in every held-out run: base parameters equal the warmup snapshot and the maximum detached logit difference was exactly `0.0` over 448 probes per seed. Rows an adapter gate leaves inactive received exactly zero residual under all six rules, and forced-active residuals were nonzero (maximum absolute residual 48.6 to 133.9). Every arm made exactly 32 optimizer updates over 8,192 presented targets, and the baselines' observed rates were 0.006 and 0.003.

Reproduce from the repository root at the frozen commit in the Host R WSL CPU environment, with fresh output names (the single-attempt marker `runs/wave24-heldout.attempt` must be removed first to rerun held-out):

```sh
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/run_adapter_ood_negative_margin.py dev \
  --seeds 11 22 33 --workers 3 --output runs/new-wave24-dev.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/run_adapter_ood_negative_margin.py heldout \
  --seeds 6601 6612 6623 --workers 3 \
  --freeze d44391dc5079f8bafcdcae5b14af9ac6ec0f461d --output runs/new-wave24-heldout.json
```

## Provenance requiring owner action before upstream

Five ancestor commits inherited from earlier Mac-hosted work carry a local-hostname author address (`Mehdi Badawi <...@Mehdis-MacBook-Air.local>`) instead of the repository's noreply identity: `30b1762`, `7519f31`, `e50a855`, `f9e217d` and `84cfb17`. They are ancestors of this branch and were not rewritten here. They need an owner-authorized squash or rewrite before anything is proposed to `upstream`. All Wave 24 commits use the noreply identity, and no tracked file contains local paths or `runs/` artifacts (`git ls-files runs` is empty).
