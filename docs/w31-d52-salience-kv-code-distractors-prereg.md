# Wave 31 D#52. Sparse salience KV under code distractors

Run `R-W31-CODEX-D52-SALIENCE-KV-CODE-DISTRACTORS-OVERWRITE`. Partner discussion `D#52` (`jnh08xx`, `reyvvon`, `jrz97619761`). Base `21b793934c2652a5bec8c69988414e2eb30028b7`. Wave 28–30 files are frozen.

## Questions

1. Do code-like fillers take up salience KV slots and displace function values? Does sparse write admission with an address margin reduce those writes and preserve recall under code load? Wave 30 development pilots reached roughly 57–64% recall with code fillers and 99.7% with prose alone in their isolated K = 4 comparison.
2. Does ordinary in-place overwrite improve latest-value recall and reduce obsolete-value intrusion relative to the salience bank on eight fresh seeds? Wave 30 found both directions on all five seeds, with Holm-adjusted `p = 0.134` for latest recall and `p = 0.091` for obsolete intrusion.

## Episodes and arms

The task is four-way recall of the return value of a synthetic nullary Python function. A fixed four-token encoding `~A1\n` represents `def A():return 1\n`. It preserves the uppercase function name immediately before its value for the existing two-tap key. Distractor text remains byte-level and uses the Wave 30 prose words and Python-like snippets, sampled at the per-piece code probabilities `0.0`, `0.15`, and `0.40`. Fragments are cut to length. Distractors contain none of the uppercase names, answer digits, or query markers. This controlled grammar allows explicit training labels and tests resistance to code-like distractors within that grammar.

Each probe starts with 8 or 16 distinct function definitions drawn from 26 names and ends at a `?A` query. In the revision layout, four of eight functions receive a new value after a gap. Revised and unrevised probes query one of the redefined functions and one of the other functions, respectively. The target value is exactly 48, 80, or 128 tokens before the query position. The answer choices are balanced within each cell. The seed, layout, values, and queried function are aligned across ratios and arms. A separate RNG generates the distractors. K = 16 reaches nominal bank capacity, so any occupied slot assigned to a distractor or a second token from the same definition can leave a value unrepresented.

All arms use three TMT0 blocks with spread 96, a causal local window of 24, and four attention heads of width eight. The last block is `dense_swa`, `salience_kv`, `salience_kv_overwrite`, or `salience_kv_sparse_overwrite`. The bank arms have 16 slots. The first three arms use the Wave 30 rules, including cosine threshold 0.95 for ordinary overwrite. The sparse arm uses the same weights as ordinary overwrite, with two changes.

- An offer enters the bank only if its learned salience logit is at least zero. At admission, it replaces a matching slot only if the best cosine exceeds 0.95 and leads the runner-up by at least 0.05. An admitted offer without a unique match follows the ordinary salience insertion rule.
- Training uses the same recall loss plus a balanced definition-value versus background admission loss, an L1 penalty on mean sigmoid gate mass, and a contrastive hinge penalty on the projected previous-token addresses of definition values. Same-key cosine is pushed toward at least 0.99 and different-key cosine toward at most 0.75. Both auxiliaries use synthetic layout labels during training. Inference takes only the causal token stream. The experiment compares the combined intervention and has no ablation that isolates the contributions of supervision, L1 pressure, or the address margin.

Bank maintenance sees each token when it leaves the local window. The batched path uses a causal TMT0 prefix scan and evaluates last-block attention at the requested positions. Tests check exact zero future dependence in both paths, streaming–batch logit agreement within `1e-5`, and actual trainable-parameter spread within `2%`.

## Development and frozen budget

Development is restricted to seeds `11, 22, 33`. The initial 480-update pilot used fixed code-byte shares and a 48-token minimum training span. It was stopped after the first seed's four fits and two additional control fits had returned. The sparse seed-11 run produced chance-level recall at all ratios, and a subsequent regression check isolated non-finite gradients in the reused address normalization at a zero input. The corrected version floors the squared norm before the square root. The final dev calibration uses Wave 30's per-piece code probability and the shorter/easier start described below.

All arms get the same episodes and update budget. Each fit trains on a balanced mixture of the three ratios, with two episodes per ratio per update and four queries per episode. The recall objective is next-token cross-entropy at those query positions. In the first 40% of updates the maximum span increases from 32 to 128, with a fixed minimum of 32. The cell pool starts with K = 4 and 8, grows to K = 8 plain and revised, and then uses the full four-cell mix. The optimizer uses a peak learning rate of 0.008 and the Wave 30 schedule, with gradient clipping at 2.0. The sparse gate and address losses each receive a weight of 0.25, with gate L1 weighted 0.1 within the gate loss.

One fit per seed and arm is evaluated at all three ratios. This estimates sensitivity to test-time distractor load after mixed-ratio training and keeps the run within the four-worker budget. The protocol differs from training separate models at each ratio and from Wave 30's prose auxiliary objective. Wave 30 prose-only rates are historical context.

**Frozen budget.** Use 1,200 updates and six episodes per update. Dev ran the full four-arm, three-seed grid for 586.7 seconds with 32 probes per span and layout. The sparse arm reached 100% on both calibration recall metrics at each ratio on all three seeds. The ordinary overwrite arm learned on seeds 11 and 22 and struggled on seed 33. The four worst dev fit durations by arm sum to 752.5 seconds. Twice that sum estimates about 25 minutes of four-worker fit time for eight seeds before the increase from 32 to 64 probes per cell. The held-out budget reserves the rest of the 35-minute cap for the larger evaluation and scheduling variance.

| Dev seed | Arm | K16 recall at 0 / .15 / .40 | Latest recall at 0 / .15 / .40 | Code write rate at .15 / .40 |
| --- | --- | --- | --- | --- |
| 11 | Dense | 34.38% / 34.38% / 34.38% | 33.33% / 32.29% / 34.38% | — |
| 11 | Salience | 58.33% / 57.29% / 63.54% | 48.96% / 52.08% / 51.04% | 5.47% / 5.27% |
| 11 | Overwrite | 80.21% / 73.96% / 78.12% | 82.29% / 81.25% / 80.21% | 74.90% / 74.44% |
| 11 | Sparse | 100% / 100% / 100% | 100% / 100% / 100% | 0% / 0% |
| 22 | Dense | 31.25% / 28.12% / 26.04% | 42.71% / 38.54% / 41.67% | — |
| 22 | Salience | 31.25% / 29.17% / 34.38% | 30.21% / 35.42% / 32.29% | 28.49% / 30.52% |
| 22 | Overwrite | 83.33% / 81.25% / 81.25% | 85.42% / 79.17% / 82.29% | 70.20% / 71.54% |
| 22 | Sparse | 100% / 100% / 100% | 100% / 100% / 100% | 0% / 0% |
| 33 | Dense | 38.54% / 43.75% / 42.71% | 33.33% / 29.17% / 31.25% | — |
| 33 | Salience | 43.75% / 43.75% / 43.75% | 31.25% / 35.42% / 34.38% | 7.90% / 8.01% |
| 33 | Overwrite | 39.58% / 42.71% / 38.54% | 31.25% / 30.21% / 30.21% | 46.40% / 50.12% |
| 33 | Sparse | 100% / 100% / 100% | 100% / 100% / 100% | 0% / 0% |

At the 0.40 ratio, pooled code offers had nonnegative gate logits on 65.5% of salience and 85.8% of ordinary overwrite offers. The banks wrote 14.4% and 65.3% of those 36,839 eligible code-origin offers, respectively. Code then occupied 14.6% and 28.0% of their filled slots at queries. The sparse arm wrote zero code-origin tokens and held the K = 16 target value in every probe. The baseline recall rates were generally similar across ratios despite rising occupancy, so the calibration supports a write-flood diagnosis and leaves its accuracy impact to the preregistered load contrasts.

## Held-out protocol and decision rules

- Exact seeds `(28601, 28612, 28623, 28634, 28645, 28656, 28667, 28678)`, all four arms, all three ratios, 64 probes per cell and span. Reserve the requested output with `O_EXCL`, then take the permanent Host R `O_EXCL` lock at `/var/tmp/tmt-w31-d52-code-distractors-21b79393.lock` before starting model or dataset work. A failed attempt still consumes the lock. The output contains the completed fits as the matrix runs.
- Run once on Host R WSL1 `Ubuntu`, four spawned workers at `nice -n 10`, with a 35-minute wall-clock cap. Record the freeze commit and LF-normalized SHA-256 hashes of all five frozen files. Only the report may be added after the run.
- The five metrics are mean recall over the three spans for K = 8, K = 16, revised and unrevised queries, plus mean obsolete-value intrusion on revised queries. Report each seed. Use two-sided paired Student t tests over eight seeds (`df = 7`), with 95% unadjusted confidence intervals. For each metric, Holm–Bonferroni adjusts all six arm pairs across all three ratios (18 tests). A separate family per metric adjusts four load contrasts, comparing the sparse arm's change from zero code with each other bank arm's change at each nonzero ratio. There is no additional correction across metrics or between the two kinds of contrasts.
- At each ratio the Wave 30 overwrite result is supported if ordinary overwrite improves latest recall and reduces obsolete intrusion versus the salience bank, with both Holm-adjusted `p < 0.05`. Zero code is the closest comparison to Wave 30. Report both contrasts at each ratio regardless of significance.
- For the sparse arm, require at least 90% mean K = 16 and revised recall at both nonzero ratios, code-origin writes at most 1% of eligible code-origin offers, and fewer such writes than both bank baselines. Use the load contrasts to judge whether the sparse variant specifically reduces code sensitivity. A stable sparse arm or a large absolute advantage can coexist with little detectable code-induced decline in the baselines.
- Bank telemetry reports the target value's presence at the query, obsolete presence on revised probes, latest present with obsolete absent, the number of code-origin offers and writes, definition values displaced by those writes, and code occupancy among filled slots. An offer is a write if its token position enters the bank at the corresponding timestep, including replacements. Denominators include only offers eligible by the query. A no-code cell has zero code-origin offers and an undefined code write rate. Gate logit positivity and mean sigmoid mass describe the learned score and are distinct from actual writes.

## Reproduction

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:$PATH MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache TMPDIR=/var/tmp PYTHONPATH=src
/root/tmt-venv-cpu/bin/pytest -q -ra
timeout 35m nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w31_code_distractors.py \
  --mode held_out --workers 4 --out runs/w31_d52_held_out.json
```
