# Three-tier sleep Pareto comparison

## Protocol

Every arm uses the Two-Stage Recovery wake gate from `091ac29`. It applies a 0.5-nat surprise threshold, a one-step learnability trial for first arrivals, and slow-model surprise for recurring context/target pairs. The fast learning rate is 4.0. The gate sees context and observed next tokens. The benchmark uses fact, format, routine and rare labels to count outcomes after each gate decision.

Every arm starts from the same warmup checkpoint for a given seed and takes exactly 128 slow optimizer updates in sleep. The unchanged `94/34` reference uses the saved immediate post-write wake teacher and the original prior anchors. Balanced CE replay trains on observed next tokens from the same bounded prior and wake reservoirs. The Prior Anchor KL arms rescore the prior contexts after warmup and capture wake logits with the final live `M` at sleep entry. Each KL step matches the distribution of its frozen replay source, using the respective temperature and a temperature-squared loss multiplier. Sleep trains the slow student and the post-sleep probe runs with `M=0`.

Development uses seeds `11, 22, 33` exclusively. The first sweep varies the prior quota, wake teacher weight, wake teacher temperature and wake deduplication. The second varies the prior temperature with wake temperature 1 and deduplication enabled. All arms share the gate, prior anchor weight of 0.25 and slow optimizer settings. The frozen comparison includes the prescribed CE splits and compares mean prior and post-sleep wake accuracy with targets of 85% and 72% respectively, subject to at least 65% fact writes and zero rare writes. The fixed gate also has a separate fact-write objective above 70%.

The dev sweep compared 98 Anchor KL settings. The frozen `94/34` KL arm (teacher weight 0.25) maximized mean wake accuracy among KL candidates with at least 85% mean prior accuracy, using higher prior accuracy to break the tie. The frozen `72/56` KL arm (teacher weight 0.5) maximized the smaller of prior accuracy divided by 85% and wake accuracy divided by 72%, using the larger wake quota to break the tie. Both use prior and wake temperatures of 1 and distinct wake contexts and targets. The test split is `44, 55, 66, 77, 88, 99, 111`.

Run from the repository root in an environment with the package and MLX available. The commands emit per-seed JSON, including write and promotion counts, live and reset scores, and realized sleep updates.

```bash
python -m tmt.runtime.three_tier_pareto search-dev
python -m tmt.runtime.three_tier_pareto search-prior-dev
python -m tmt.runtime.three_tier_pareto dev
python -m tmt.runtime.three_tier_pareto test
python -m pytest -q -p no:cacheprovider
```
