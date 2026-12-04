# Wave 58 preregistration · D#41 × D#49 × I#48 × D#52

Test whether a shifted-key, tied-query delta-rule fast-weight matrix supports label-free associative recall with exchangeable all-colon bindings and a real 1,025-token BPE vocabulary. The certified Showcase base is `e58ef9e9729b2bb5854ba57b4555a02e0a243709`. Earlier waves showed seed-sensitive label-free recall. The Wave 56 normalized-key curriculum collapsed on seven of eight seeds. That experiment and Wave 58 use different query syntax and seeds.

## Recall distribution

Draw twelve nonoverlapping `K:V.` quartets in 159-token episodes. Draw 12 uniformly sampled compressed value coordinates, sort, and add three times each sorted rank to produce uniformly distributed valid layouts. Shuffle eight key identities A–H and four uniformly selected repeated identities across those positions. Give each of W–Z exactly two latest bindings and draw each stale value uniformly from the three alternatives. Place twelve uniformly distributed unbound value bytes outside the quartet and query windows. Fill unused positions from the Wave 56 filler alphabet. The scored read is at the colon of the final `K:` prefix. The queried key is uniformly drawn independently of the layout. Its input prefix uses the same two tokens as a write prefix.

Recall episodes are generated directly in token space using the byte IDs of the fitted byte-BPE vocabulary. This preserves the position and separation of the synthetic filler and every symbol in the quartet. Prose uses the fitted BPE encoder throughout. Lag is the distance in tokens between the latest value and the terminal colon, spanning 16–156. There is no role-specific delimiter or label-conditioned position grid. The terminal query position and evaluation length are fixed across all arms.

Training draws query-answer-revision cells independently. Evaluation balances the 64 such cells with 16 draws each. Matched arms see the same 1,024 full-range episodes per seed. Report inclusive bands of 16–24, 25–64, 65–104 and 105–156, with 25–156 pooled by counts. For revised examples, Latest-4 and Stale-4 count four-choice predictions and Latest-2 compares latest and stale logits. Ties favor the lower value index.

## Models and memory

| Arm | Associative rule | Total parameters | Backbone parameters | Associative state bytes |
| --- | --- | ---: | ---: | ---: |
| `pure_gdn_untied` | Two recurrent blocks and untied vocabulary head | 31,087 | 1,334 | 0 |
| `reshead_soft_kv_s16` | Sixteen-slot Hadamard Soft-KV | 16,988 | 1,459 | 1,528 |
| `reshead_delta_fwm_same` | Same-step key, independent query, fixed schedule | 16,793 | 1,264 | 569 |
| `reshead_delta_fwm_shifted` | Previous-step key, tied query, fixed schedule | 16,681 | 1,152 | 569 |
| `reshead_delta_fwm_shifted_curr` | Shifted, tied, with lag curriculum and regularization | 16,681 | 1,152 | 569 |
| `sup_inplace_s16_reshead` | Supervised lexical in-place writer | 16,988 | 1,459 | 1,536 |

All models use width 14 and feed-forward spread 128. Pure GDN uses two rank-seven blocks. All ResHead models use one rank-five GDN block, a tied input/output embedding, a rank-four residual adapter, and vocabulary bias. The pure baseline differs in its head, depth and parameter count. The two shifted arms have identical architectures and initializations. The same-step arm starts from the same values for common tensors and adds a separately initialized query projection.

The capped slot baseline retains Wave 56's sixteen Hadamard key dimensions, admission, mass-biased read with a null slot, and soft interpolation. It uses six value dimensions. Both slot arms project every query from the current token embedding plus half the previous embedding so that the key letter can inform the terminal-colon query. The bank snapshot contains 16 × (16 keys + 6 values + 1 occupancy) floats and 14 floats of prior lexical context, for 1,528 bytes. The oracle stores two additional integer token IDs. It uses exact causal lexical write slots at inference, supervised admission and address losses during recall training, and a learned read scale. Its comparison reflects all of these changes. The inherited GDN and lexical encoder state is counted separately.

For shifted arms, let `h_t` be the GDN output before the associative residual. Use `k_t = unit(W_k h_{t-1})`, `q_t = unit(W_k h_t)`, `v_t = W_v h_t`, and `β_t = sigmoid(W_g [h_{t-1}, h_t] + b_g)`. Clamp the normalizing squared norm below by `1e-12`. Initialize `b_g = −1.2` and force `β_0 = 0`. In the same-step arm use `k_t = unit(W_k h_t)` and an independent `q_t = unit(W_q h_t)`. All delta arms initialize `M_(-1) = 0` and learn a scalar retention `γ = 0.98 + 0.02 sigmoid(θ)` initialized at 0.998. The value correction uses the pre-decay matrix.

```text
v_old = M_(t−1)^T k_t
M_t   = γ M_(t−1) + β_t k_t (v_t − v_old)^T
r_t   = M_t^T q_t
```

One 8 × 16 matrix uses 512 float32 bytes. The preceding GDN output and start flag bring the total to 569 bytes. With `N_t = M_t^T`, the update is the right-acting affine map `N_t = N_(t?1) (?I ? ?_t k_t k_t^T) + ?_t v_t k_t^T`. The sequence scan composes only the affine maps through t for its t-th state. Streaming applies the same recurrence one token at a time. The streaming check uses absolute tolerance 1e-5 in float32 at initialization and 1e-12 in float64. After parameter noise of standard deviation 0.5, the float32 check scales absolute error by 1 plus the magnitude of the sequence result and requires a maximum of 5e-5. The vocabulary projection follows the associative read. The associative recurrence uses projections of causal hidden states and no vocabulary probes, write labels, role flags or position coordinates beyond the first-step boundary. At a write value, the shifted key is exactly the tied query that would have been read at the preceding colon in that same history. Matching lexical prefixes at different positions can still have different GDN states.

The primary arm trains at lags 16–72 through update index 200, raises the maximum lag by the floor of 84 times elapsed ramp steps divided by 500, and uses the full distribution from update index 700. The ramp changes only the permitted layout bounds. Add `0.01 × mean(β)` averaged equally across recall and prose excluding the first step, plus `(γ − 0.998)^2`. The shifted-versus-primary contrast bundles the curriculum and regularization. The same-step-versus-shifted contrast bundles shifting and query tying.

## BPE and optimization

Refit 768 byte-BPE merges on the eight Wave 56 training documents at the certified base. Reserve raw bytes 0–255, boundary ID 256 and merge IDs 257–1024. Reserve recall key, value and colon bytes from merges and keep Wave 56's tokenizer reservation for `?`. Reset prose at each normalized paragraph and score each target through the trailing LF. Use `docs/w38b-i15-d52-kg-2hop-clean.md` for development. Held-out scoring uses `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md` with overlapping paragraphs and sentences removed. The registered held-out corpus has 11 scoring paragraphs, one exclusion, 3,374 bytes, 1,463 scored tokens and 1,474 tokens including context boundaries. Record train-only add-0.5 byte-unigram and boundary-aware bigram BPB.

Run 900 Adam updates per cell at learning rate 0.005, betas (0.9, 0.999), epsilon 1e−8 and bias correction disabled. Each update draws eight recall examples and twelve 24-input-token prose windows. Recall answer cross-entropy weight is 3. Prose cross-entropy weight is 2.5 with label smoothing 0.1. All non-oracle arms use only the final answer and prose next-token objectives, plus the primary arm's label-free penalties. Recall training, prose training and evaluation use independent seed-derived streams.

## Controls and decision

Development seeds are 9996101, 9996112 and 9996123. Run untrained controls on 9996201, 9996212 and 9996223 and require max recall across arms, seeds and bands below 45%. The benchmark additionally records initial untrained recall on the same evaluation examples as each trained cell, as a descriptive comparison. Key-blind fit and score sets use independent seeds 9996301 and 9996312, with 2,048 and 4,096 balanced episodes. Fit colon-residue, position-then-value and full-context reader families on the fit set. Each must be at most 30% overall and beyond-window. The separate cutoff-aware modal reader sees the latest values eligible at lag >24 with the terminal key withheld and must score at most 35% beyond-window. The unconditional key-blind Bayes rate is 25%. Every layout has at most three latest bindings in-window, so at least five latest bindings are eligible. The beyond-window conditional Bayes rate is `24641794055970/88788342977927`, obtained by dividing the expected modal eligible-class count by the expected number of eligible keys over layouts and key assignments. This ratio weights contexts by their probability of containing a beyond-window query.

The frozen held-out cohort is 9996001, 9996012, 9996023, 9996034, 9996045, 9996056, 9996067 and 9996078. Perform two-sided paired Student t tests with seven degrees of freedom. The 72-test recall family includes four lag bands, pooled recall and three revision rates across nine contrasts. The nine-test prose family uses the same contrasts. The contrasts are Soft-KV minus pure, same minus Soft-KV, shifted minus same, shifted minus Soft-KV, primary minus shifted, primary minus Soft-KV, primary minus pure, oracle minus primary, and oracle minus Soft-KV. Report means and raw and Holm-adjusted p-values.

The primary arm passes only with mean beyond-window recall ≥65%, at most two seeds below 40%, and positive Holm-significant gains (adjusted p <0.05) over both pure and Soft-KV. Against each of those baselines the one-sided paired 90% upper bound on the prose BPB delta must be ≤+0.05. Report the oracle gap and individual seed results. With eight seeds, the paired tests have limited power against multimodal seed behavior.

## Freeze and evidence

Use Host R WSL1, Python 3.14.4 with CPU MLX, single-thread BLAS variables, and two workers at nice 10. Wait for the other Wave 51 and 55 work and pytest to finish before timed runs. Freeze requires finite development losses and a projected held-out duration of at most 2,400 seconds, estimated by greedily scheduling the 48 cells using per-arm mean dev wall times. The actual run has the same wall cap. Verify a clean direct child of the certified base, create a private lock before held-out data generation, and persist each validated cell. The terminal trailer and public payload require the wall gate.

The freeze commit adds exactly five files. The sole post-freeze addition is the report. The frozen audit reads the two final evidence hashes from that committed report, checks its parent and changed path, and fails closed on missing or mismatched pins. This lets the final hashes be committed after they exist while preserving the runtime at its freeze bytes. The independent audit works in memory from the authenticated snapshot and recomputes the paired statistics and Holm adjustment.

The benchmark and test commands run inside the Host R Ubuntu WSL1 environment. The full-history verification checkout uses the same certified base.

~~~bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/root/tmt-venv-cpu/bin/python
runner=scripts/run_w58_causal_shifted_delta_fwm.py
archive=/var/tmp/tmt-w58-dev
install -d -m 700 "$archive"
nice -n 10 "$python" "$runner" --mode controls --workers 2 --out "$archive/controls.json"
nice -n 10 "$python" "$runner" --mode dev --workers 2 --controls "$archive/controls.json" --out "$archive/dev.json"
"$python" -m pytest -q -p no:cacheprovider test/runtime/test_w58_causal_shifted_delta_fwm.py
"$python" -m pytest -q -p no:cacheprovider
nice -n 10 "$python" "$runner" --mode held-out --freeze "$freeze" --workers 2
"$python" "$runner" --mode audit
~~~

The targeted tests run as root and as nobody under umasks 0077, 0022, 0177 and 0277. Nobody uses the same system interpreter and a readable copy of the CPU environment's installed packages.

## Development evidence

All 18 cells completed 900 updates. Development wall time was 515.27 s, and the frozen two-worker held-out projection was 1329.45 s.

Development prose used 1444 targets and 3,455 raw bytes. The unigram and bigram baselines were 4.825210 BPB and 4.048595 BPB.

| Arm | 9996101 | 9996112 | 9996123 | Mean 25–156 | Prose BPB |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 25.51% | 25.58% | 26.56% | 25.88% | 3.760989 |
| `reshead_soft_kv_s16` | 100.00% | 27.03% | 25.90% | 50.98% | 3.537142 |
| `reshead_delta_fwm_same` | 26.48% | 25.36% | 24.48% | 25.44% | 3.597182 |
| `reshead_delta_fwm_shifted` | 25.73% | 25.03% | 25.03% | 25.26% | 3.606837 |
| `reshead_delta_fwm_shifted_curr` | 24.87% | 25.81% | 25.90% | 25.52% | 3.596084 |
| `sup_inplace_s16_reshead` | 100.00% | 100.00% | 100.00% | 100.00% | 3.545492 |

### Key-blind control results

| Reader | Overall | Beyond window |
| --- | --- | --- |
| Colon positions alone | 1,052/4,096 (25.68%) | 931/3,704 (25.13%) |
| Position then value | 1,044/4,096 (25.49%) | 967/3,704 (26.11%) |
| Fitted full context | 1,052/4,096 (25.68%) | 931/3,704 (25.13%) |
| Cutoff-aware modal | 1,003/4,096 (24.49%) | 1,003/3,704 (27.08%) |

The untrained maximum across arms, control seeds and bands was 29.43%. The empirical conditional Bayes rate was 27.76%.

- Controls LF SHA-256 `c6bdc05279178321308347d232ffc2c645ae43611430c405f87ba6fd114a997d`
- Dev LF SHA-256 `9633c6f79bf6e4b5efa384bfc501acbbc145112c72fd591ea45ede7c9da1cfad`

### Verification before freeze

- Root Wave 58 tests, umask 0077 · 39 passed in 11.22s
- Nobody Wave 58 tests, umask 0077 · 39 passed in 10.66s
- Root Wave 58 tests, umask 0022 · 39 passed in 10.37s
- Nobody Wave 58 tests, umask 0022 · 39 passed in 10.45s
- Root Wave 58 tests, umask 0177 · 39 passed in 10.49s
- Nobody Wave 58 tests, umask 0177 · 39 passed in 11.00s
- Root Wave 58 tests, umask 0277 · 39 passed in 10.54s
- Nobody Wave 58 tests, umask 0277 · 39 passed in 10.85s
- Full Host R WSL1 suite · 1 failed, 4797 passed, 1 skipped, 1 warning in 1141.29s (0:19:01)

Full-suite failures reproduced on the untouched certified base.

- `test/model/test_model.py::test_optimizer_traces_once` · assert 20 <= 2

Future-token influence was exactly 0.0 on memory, beta, reads and logits in every arm. The maximum stream-to-sequence absolute differences across these tensors were float32 1.36345625e-06 at initialization and 0.000120162964 with parameter noise, and float64 9.99200722e-16 and 1.42108547e-14, respectively.

### Verbatim controls and development output

~~~text
Published /var/tmp/tmt-w58-dev/controls.json with maximum untrained recall 29.43%
~~~

~~~text
dev 9996101/pure_gdn_untied 50.10s
dev 9996101/reshead_soft_kv_s16 68.17s
dev 9996101/reshead_delta_fwm_same 55.59s
dev 9996101/reshead_delta_fwm_shifted 54.13s
dev 9996101/reshead_delta_fwm_shifted_curr 52.21s
dev 9996101/sup_inplace_s16_reshead 60.40s
dev 9996112/pure_gdn_untied 46.41s
dev 9996112/reshead_soft_kv_s16 69.56s
dev 9996112/reshead_delta_fwm_same 58.83s
dev 9996112/reshead_delta_fwm_shifted 53.93s
dev 9996112/reshead_delta_fwm_shifted_curr 52.65s
dev 9996112/sup_inplace_s16_reshead 52.71s
dev 9996123/pure_gdn_untied 48.23s
dev 9996123/reshead_delta_fwm_same 50.50s
dev 9996123/reshead_soft_kv_s16 60.16s
dev 9996123/reshead_delta_fwm_shifted 47.01s
dev 9996123/reshead_delta_fwm_shifted_curr 47.13s
dev 9996123/sup_inplace_s16_reshead 52.33s
Published /var/tmp/tmt-w58-dev/dev.json after 515.27s
~~~
