# Wave 31 D#52 label-free sparse writes under code distractors

Run `R-W31-CODEX-D52-UNSUPERVISED-CODE-DISTRACTORS` starts at `9b991119da2fec77838c964c96e6377b0a075ab1`. The four arms are `dense_swa`, `salience_kv`, `salience_kv_overwrite`, and `salience_kv_unsup_sparse_overwrite`. The three bank arms have 16 slots. They share a 24-token causal sliding window, three TMT0 trunk blocks, and four attention heads of width eight with the dense arm. Check actual trainable counts for a spread of at most 2% of the smallest model.

## Data and label boundary

The inherited synthetic grammar encodes a nullary function definition as four bytes, for example `~A1\n`, and queries its latest return value with `?A`. Plain episodes have eight or sixteen keys. Revision episodes redefine four of eight keys and probe revised and untouched keys in distinct cells. The primary definition-value byte is exactly 48, 80, or 128 tokens behind the end of the evaluation prefix. Each cell has balanced alternatives from the four answer values. Definitions and queries align across arms and load conditions. The code ratios `0.0`, `0.15`, and `0.40` are probabilities per filler fragment. The realized code-byte share can differ because fragment lengths vary. The uppercase names and four answer digits are reserved in this synthetic grammar.

Every arm trains from raw byte streams with four in-stream query continuations per episode. It predicts every next non-padding byte, with inverse-square-root within-batch frequency weighting computed directly from the shifted bytes. Each target is also weighted by `1 + 32 exp(-d / 12)`, where `d` is its distance in bytes from the end of the unpadded stream. This gives the synthetic completion suffix more influence without identifying any individual target as a query answer or definition. Updates mix six episodes, two per ratio. The span ceiling grows from 32 to 128 during the first 40% of updates. Layouts progress from K = 4 and 8, through K = 8 and revision, to the full cell mix. Use the Wave 30 optimizer schedule with peak learning rate 0.008 and gradient clipping at 2.0.

Training consumes raw bytes and derives continuation targets by shifting those bytes. Zero definition positions, code/prose provenance, token-type indicators, query positions, or answer annotations enter the model or training loss. The continuation weights are a positional prior about where the synthetic generator places its completion. Frozen evaluation receives raw prefixes through the final query byte. After inference, the scorer uses the four answer choices and joins definition positions and code/prose provenance to the frozen predictions and bank traces. It also reports unrestricted vocabulary recall and probability mass on the four alternatives. A unit test poisons training annotations and perturbs evaluation annotations while checking that the model and loss inputs are identical or derived from raw bytes.

## Sparse admission and overwrite

The sparse arm adds zero parameters to ordinary overwrite. A token is eligible when it leaves the sliding window. The gate's smooth admission mass is `sigmoid(2 * (score - cutoff))`. The budget penalty is squared deviation from the target plus 0.02 times the estimated admission rate. The hard-rate estimator uses the realized fraction of eligible scores at or above the cutoff for its value and the derivative of mean smooth admission mass for its gradient. Actual writes can be fewer because offers compete for slots.

The auxiliary raw cache predictor estimates next-byte likelihood at each position from all eligible past offers whose preceding byte equals the current byte. It assigns each offer its smooth admission mass times `exp(-lag / 32)`, and combines the weighted successors with a uniform byte prior of mass 0.10. Its loss averages next-byte negative log-likelihood over positions with eligible matching contexts, using the same frequency and continuation weighting as the main loss. Equality and targets come from the raw stream. This objective favors repeated context–successor associations, which suits the synthetic task's two-tap key structure.

For exploration, the sparse arm uses relaxed causal attention over old tokens with log smooth admission mass added to their attention score for the first fifth of training and every fourth update thereafter. The remaining updates and all inference use the hard bounded bank with the inherited `log(sigmoid(score))` attention bias on occupied slots. Relaxed updates give excluded offers next-byte gradients and can attend more than 16 old tokens during training. The hard bank admits and selects at most 16 slots at each position.

The hard gate accepts offers at or above the cutoff. A cosine match above the threshold may replace a slot only when it leads the runner-up by the margin. Otherwise the candidate can fill a free slot or displace the lowest-salience entry by beating its score. No auxiliary key-identity targets train the address projection. Zero future-token dependence and streaming–batch agreement within `1e-5` are required.

## Calibration and frozen decision rules

Development uses only `(11, 22, 33)`. Hyperparameters are chosen by K = 16 and revised recall and pooled code-origin write rates at the two nonzero ratios, with a preference for lower code writes at comparable recall.

All completed calibrations below use 16 probes per layout and span. The first pilot uses frequency weighting throughout the stream. The following trials include the smooth continuation emphasis. The default ordinary overwrite threshold is 0.950. The first sparse pilot uses threshold 0.950 and margin 0.050. Subsequent pilots use 0.925 and 0.035. All hard admission cutoffs are 0.

| Trial | Seeds | Updates | Budget estimator, target, weight | Cache weight | K16 recall at .15 / .40 | Revised recall at .15 / .40 | Code write rate at .15 / .40 | Definition write rate at .15 / .40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frequency-weighted raw LM | 11, 22, 33 | 480 | Soft, 0.10, 1 | 0 | 31.25% / 23.61% | 27.78% / 23.61% | 1.24% / 1.26% | 0.14% / 0.14% |
| Continuation-weighted raw LM | 11, 22, 33 | 800 | Soft, 0.18, 1 | 0 | 19.44% / 20.83% | 21.53% / 26.39% | 2.03% / 2.25% | 0% / 0% |
| Hard admission budget | 11 | 480 | Hard, 0.12, 4 | 0 | 22.92% / 25.00% | 29.17% / 25.00% | 3.28% / 3.14% | 0% / 0% |
| Raw cache objective | 11, 22, 33 | 800 | Hard, 0.12, 4 | 0.5 | 24.31% / 27.08% | 25.69% / 22.92% | 0.24% / 0.30% | 100% / 100% |
| Higher raw cache weight | 11 | 480 | Hard, 0.12, 4 | 2 | 25.00% / 25.00% | 20.83% / 18.75% | 1.77% / 1.86% | 100% / 100% |
| Aligned query and previous-key initialization | 11 | 480 | Hard, 0.10, 4 | 0 | 33.33% / 33.33% | 33.33% / 33.33% | 2.08% / 1.96% | 0.09% / 0.09% |
| Aligned initialization plus raw cache | 11, 22, 33 | 800 | Hard, 0.10, 4 | 2 | 22.92% / 24.31% | 31.25% / 26.39% | 1.72% / 1.98% | 100% / 100% |

The aligned-initialization trials initialized the query and previous-token key projections from the same learned-weight initialization scaled by 2.5 and multiplied the current-token key initialization by 0.25. The raw-cache configuration at weight 0.5 had the lowest code-write rates among trials that admitted every definition. At code ratio 0.40 it retained 93.06% of K = 16 targets and 100% of revised targets at query time. Four-choice recall remained near 25% even when the target was present. This makes suppression of code writes and successful reading separate empirical questions. The trials changed several factors and do not isolate any one component.

Freeze the raw-cache configuration at 800 updates, no aligned initialization, hard admission target 0.12, budget weight 4, cache weight 0.5, cutoff 0, cosine threshold 0.925, and margin 0.035. The 0.12 target is a development-tuned prior on useful offer density. The four-arm comparison estimates the combined effect of the sparse gate, margin, relaxed exploration, write budget, and raw cache objective. Four-update smoke tests exercised the runner. A control-only run with the initial loss was stopped before its first completed fit after adopting continuation weighting.

Eight held-out seeds `(33101, 33112, 33123, 33134, 33145, 33156, 33167, 33178)` give seven degrees of freedom. Train one fit per seed and arm and evaluate all three ratios on 64 probes per layout and span. Code-origin telemetry counts eligible offers, actual writes (including overwrites), definition values displaced, and filled-slot code occupancy. Report target membership, obsolete membership, and recall conditional on hit or miss. Empty conditional denominators yield `None`.

After calibration, audit seed usage in reachable Git history, prior Host R benchmark metadata under `/var/tmp`, and local worktree `runs/` and `.local/` results. The matches were current-experiment code checkpoints, temporary files from the lock unit test, a package SHA-256 string, and a Wave 28 throughput decimal. The audit found zero preexisting benchmark uses of the eight seed IDs and the permanent run lock was absent. Held-out generation was excluded from development.

The sparse arm meets the practical criterion if its seed-mean K = 16 and revised recall both reach 90% at each nonzero ratio and its pooled code-origin write rate is at most 1% and lower than both bank baselines at each nonzero ratio. Also report whether every probe is recalled and whether the observed code-write count is zero. A low write rate alone can arise from suppressing useful writes too. Recall and bank-hit rates distinguish that case. Comparing ratio-induced changes against both bank baselines addresses code sensitivity.

Use paired two-sided Student t tests over seeds for K = 8 recall, K = 16 recall, revised recall, untouched recall, and obsolete-value intrusion. The primary inferential contrasts are sparse versus ordinary overwrite for K = 16 and revised recall at code ratio 0.40. Each metric has a Holm family of 18 arm-pair contrasts across three ratios and a separate family of four load contrasts for the sparse arm versus the other bank arms. For load contrasts subtract the zero-code metric before comparing arms. Report monotone step-down `p_holm` beside unadjusted 95% paired CIs. The families do not adjust across metrics. For a zero-variance sample of paired differences, the inherited helper reports a point interval and uses the limiting p-value. Report both ordinary-overwrite versus ordinary-salience contrasts for revised recall and obsolete intrusion at each ratio. Code rates are pooled offer-level ratios. Also report the maximum seed rate and the descriptive t interval of the equal-weight seed mean.

## Freeze and execution

Run the full suite before committing the freeze. The freeze adds only this preregistration, the model, runtime, runner, and tests. Record the freeze commit and LF-normalized SHA-256 digests of those five files in the run and report. Add only the report after execution, then run the full suite again.

Use Host R WSL1 `Ubuntu`. Run at niceness 10 with at most four workers. Refuse an existing output before reserving the requested path and check actual parameter counts on dev-seeded initializations before acquiring the held-out lock. Reserve the output and the permanent single-attempt lock with `O_EXCL`. The lock lives at `runs/held_out_w31_d52_unsupervised_code_distractors.lock` under the host-global run root `/var/tmp/tmt-w31-d52-unsupervised`. Keep this lock after success or failure. Fsync every finished fit to a separate exclusively created row journal. Publish the complete JSON by linking an fsynced, exclusively created staged file to the output path atomically. The external run root holds the lock, row journal, and completed JSON.

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:$PATH MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache TMPDIR=/var/tmp PYTHONPATH=src
nice -n 10 /root/tmt-venv-cpu/bin/pytest -q -ra
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w31_unsup_code_distractors.py \
  --mode held_out --workers 4 --freeze <freeze-commit> \
  --out /var/tmp/tmt-w31-d52-unsupervised/runs/w31-d52-held-out.json
```
