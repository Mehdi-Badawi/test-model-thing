# Wave 59 preregistration · D#41 × D#49 × I#48 × D#52

Test whether two label-free training objectives rescue associative recall in the capped Soft-KV hybrid when terminal-query training has failed. The certified Showcase base is `e58ef9e9729b2bb5854ba57b4555a02e0a243709`. Waves 53–58 ran controlled eight-seed experiments with exchangeable all-colon `K:V.` bindings and the real 1,025-token BPE vocabulary. Every label-free variant that scored only the terminal query collapsed to about 25–35% beyond-window recall, while the supervised in-place oracle scored 100%. Wave 59 changes only the loss. The Soft-KV architecture, initialization, data and evaluation are identical across its four label-free arms.

## Hypotheses

1. **Gradient-density starvation (Factor A, dense causal LM).** On a 159-token episode the terminal query supplies one recall gradient, about 0.6% of positions. Add a task-agnostic causal next-token cross-entropy over every position `0..T−2` of each recall episode, with uniform weight. It uses no write label, role label, key or value identity, and no mask.
2. **Shortcut bypass (Factor B, memory-only bottleneck).** Local recurrence `h_t` and its residual path into the shared head can solve local prediction and starve the associative read `r_t`. Add a second loss that decodes the strictly causal associative output alone: `logits_mem = decode(LayerNorm(W_out r_t))`, with no `h_t` residual. It reuses the tied head and the final LayerNorm, so it adds zero parameters and zero state bytes. Inference is untouched because the bottleneck exists only in training.

Both factors use zero extra labels. The recall answer and prose targets are the same two targets every arm already uses.

## Recall distribution and benchmark

The distribution is Wave 58's. Draw twelve nonoverlapping `K:V.` quartets in 159-token episodes. Draw 12 uniformly sampled compressed value coordinates, sort, and add three times each sorted rank to produce uniformly distributed valid layouts. Shuffle eight key identities A–H and four uniformly selected repeated identities across those positions. Give each of W–Z exactly two latest bindings and draw each stale value uniformly from the three alternatives. Place twelve uniformly distributed unbound value bytes outside the quartet and query windows. Fill unused positions from the Wave 56 filler alphabet. The scored read is at the colon of the final `K:` prefix, and the queried key is uniformly drawn independently of the layout. Recall episodes are generated directly in token space using the byte IDs of the fitted byte-BPE vocabulary. Lag is the distance in tokens between the latest value and the terminal colon, spanning 16–156. There is no role-specific delimiter or label-conditioned position grid, and no lag curriculum.

Evaluation balances the 64 query-answer-revision cells with 16 draws each, giving 1,024 episodes per seed. Matched arms see the same episodes. Report inclusive bands of 16–24, 25–64, 65–104 and 105–156, with 25–156 pooled by counts. For revised examples, Latest-4 and Stale-4 count four-choice predictions and Latest-2 compares latest and stale logits. Ties favor the lower value index.

## Arms

| Arm | Objective | Total parameters | Backbone parameters | Associative state bytes |
| --- | --- | ---: | ---: | ---: |
| `pure_gdn_untied` | Terminal recall plus prose, two rank-seven recurrent blocks and untied vocabulary head | 31,087 | 1,334 | 0 |
| `reshead_soft_kv_s16_sparse` | Terminal recall plus prose | 16,988 | 1,459 | 1,528 |
| `reshead_soft_kv_s16_dense_lm` | Sparse plus `λ_d × dense causal CE` | 16,988 | 1,459 | 1,528 |
| `reshead_soft_kv_s16_mem_bottleneck` | Sparse plus `λ_m × (3.0 × CE(memory terminal) + 2.5 × CE_ls0.1(memory prose))` | 16,988 | 1,459 | 1,528 |
| `reshead_soft_kv_s16_dense_mem_bottleneck` (primary) | Sparse plus both terms | 16,988 | 1,459 | 1,528 |
| `sup_inplace_s16_reshead` | Supervised lexical in-place writer oracle | 16,988 | 1,459 | 1,536 |

All models use width 14 and feed-forward spread 128. The four label-free Soft-KV arms construct byte-identical modules from the same random stream, so seed-for-seed initializations match. They differ only in the loss selected at training time. The oracle has the same parameter count with a learned read scale in place of the fixed temperature. The capped slot baseline is Wave 58's: sixteen Hadamard key dimensions, mass-biased read with a null slot, soft interpolation, six value dimensions, and a query from the current token embedding plus half the previous embedding. The bank snapshot is 16 × (16 keys + 6 values + 1 occupancy) floats plus 14 floats of prior lexical context, 1,528 bytes. The oracle stores two additional integer IDs.

### Objectives

For one update, `recall` has shape `(8, 159)` and `prose` has shape `(12, 25)`. The base loss is `3.0 × CE(logits[:, -1][choices], answer) + 2.5 × CE_ls0.1(prose logits, prose next token)`.

```text
dense  = mean over b, t in 0..T-2 of CE(logits_full[b, t], x[b, t+1])      # uniform, no smoothing
memory = 3.0 * CE(decode(mem_t)[terminal][choices], answer) + 2.5 * CE_ls0.1(decode(mem_t)[prose], next)
mem_t  = LayerNorm(W_out r_t)                                                # no h_t term
loss   = base + [λ_d * dense] + [λ_m * memory]
```

Neither the dense term nor the memory term inspects a token's identity or role. The dense term is a plain mean cross-entropy, with an identical weight at every position. Tests prove this by gradient mass under uniform logits, invariance under vocabulary relabeling and by source inspection. They also prove that the memory path's gradient vanishes on every GDN block tensor and that its value is unchanged when the blocks are perturbed.

### Calibration of `(λ_d, λ_m)`

Calibration used only development seeds. One scalar pair is shared by every arm that uses a term. The registered rule was to run the primary arm on each pair of `{0.25, 0.5, 1.0}²` over the three development seeds and select the pair with the highest mean beyond-window recall, breaking ties by lower prose BPB. All 27 calibration cells are reported below. No other tuning occurred. The selection is a noise-level choice because every pair collapsed. It fixes `λ_d = 0.25` and `λ_m = 1.0`.

| `(λ_d, λ_m)` | 9997101 | 9997112 | 9997123 | Mean 25–156 | Prose BPB |
| --- | --- | --- | --- | --- | --- |
| (0.25, 0.25) | 25.70% | 25.22% | 24.33% | 25.08% | 3.552889 |
| (0.25, 0.5) | 24.08% | 25.22% | 24.76% | 24.68% | 3.513941 |
| **(0.25, 1.0)** | 24.62% | 25.22% | 25.83% | 25.22% | 3.526778 |
| (0.5, 0.25) | 25.16% | 25.22% | 25.19% | 25.19% | 3.518240 |
| (0.5, 0.5) | 25.05% | 25.22% | 24.54% | 24.94% | 3.498393 |
| (0.5, 1.0) | 25.38% | 25.22% | 24.22% | 24.94% | 3.542230 |
| (1.0, 0.25) | 24.73% | 25.22% | 24.65% | 24.87% | 3.511815 |
| (1.0, 0.5) | 25.05% | 25.22% | 24.54% | 24.94% | 3.599684 |
| (1.0, 1.0) | 25.05% | 25.22% | 24.65% | 24.97% | 3.564675 |

Calibration wall time was 2172.49 s at about 155 s per cell. Calibration LF SHA-256 is `195503b0b202a4b1b6b967ff0c06cc91deec862982071e448e3865726b76cb83`. Held-out execution never reads this artifact.

## BPE and optimization

Refit 768 byte-BPE merges on the eight Wave 56 training documents at the certified base. Reserve raw bytes 0–255, boundary ID 256 and merge IDs 257–1024. Reserve recall key, value and colon bytes from merges and keep Wave 56's tokenizer reservation for `?`. Reset prose at each normalized paragraph and score each target through the trailing LF. Use `docs/w38b-i15-d52-kg-2hop-clean.md` for development. Held-out scoring uses `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md` with overlapping paragraphs and sentences removed. The registered held-out corpus has 11 scoring paragraphs, one exclusion, 3,374 bytes, 1,463 scored tokens and 1,474 tokens including context boundaries. Record train-only add-0.5 byte-unigram and boundary-aware bigram BPB.

Run 900 Adam updates per cell at learning rate 0.005, betas (0.9, 0.999), epsilon 1e−8 and bias correction disabled. The update count is not reduced. Each update draws eight recall examples and twelve 24-input-token prose windows. Recall training, prose training and evaluation use independent seed-derived streams.

## Controls and decision

Development seeds are 9997101, 9997112 and 9997123. Run untrained controls on 9997201, 9997212 and 9997223 and require max recall across arms, seeds and bands below 45%. The benchmark additionally records initial untrained recall on the held-out evaluation examples as each trained cell, as a descriptive comparison. Key-blind fit and score sets use independent seeds 9997301 and 9997312, with 2,048 and 4,096 balanced episodes. Fit colon-residue, position-then-value and full-context reader families on the fit set. Each must be at most 30% overall and beyond-window. The separate cutoff-aware modal reader sees the latest values eligible at lag >24 with the terminal key withheld and must score at most 35% beyond-window. The unconditional key-blind Bayes rate is 25%. The beyond-window conditional Bayes rate is `24641794055970/88788342977927`.

The frozen held-out cohort is 9997001, 9997012, 9997023, 9997034, 9997045, 9997056, 9997067 and 9997078. Perform two-sided paired Student t tests with seven degrees of freedom. The 72-test recall family includes four lag bands, pooled recall and three revision rates across nine contrasts. The nine-test prose family uses the same contrasts. The contrasts are dense minus sparse, memory minus sparse, primary minus dense, primary minus memory, primary minus sparse, primary minus pure, sparse minus pure, oracle minus primary, and oracle minus sparse. Report means and raw and Holm-adjusted p-values. The isolated factor contrasts are dense minus sparse and memory minus sparse. The interaction evidence is primary minus dense and primary minus memory.

The primary arm passes only with mean beyond-window recall ≥65%, at most two seeds below 40%, and positive Holm-significant gains (adjusted p <0.05) over both pure and sparse. Against each of those baselines the one-sided paired 90% upper bound on the prose BPB delta must be ≤+0.05. Report the oracle gap and individual seed results. With eight seeds, the paired tests have limited power against multimodal seed behavior.

## Freeze and evidence

Use Host R WSL1, Python 3.14.4 with CPU MLX, single-thread BLAS variables, and two workers at nice 10. The development run found no competing heavy WSL1 job. Freeze requires finite development losses and a projected held-out duration of at most 2,400 seconds, estimated by greedily scheduling the 48 cells using per-arm mean dev wall times. The actual run has the same wall cap. The terminal trailer and public payload require the wall gate, which is checked before either is written. Verify a clean direct child of the certified base, create a private lock before held-out data generation, and persist each validated cell.

The freeze commit adds exactly five files. The sole post-freeze addition is the report. The frozen audit reads the two final evidence hashes from that committed report, checks its parent and changed path, and fails closed on missing or mismatched pins. The audit requires an explicit boolean for its published-evidence switch. It works in memory from one authenticated snapshot and recomputes the paired statistics and Holm adjustment with an independent regularized-incomplete-beta Student-t and a separate quadrature, each within 1e−12.

The benchmark and test commands run inside the Host R Ubuntu WSL1 environment from a native clone of the certified base. Artifacts live in `/var/tmp/tmt-w59-dense-lm-mem-bottleneck` for pre-freeze evidence and `/var/tmp/tmt-w59-dense-lm-mem-bottleneck-held-out` for the held-out run, both mode 0700 with 0600 files.

~~~bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/root/tmt-venv-cpu/bin/python
runner=scripts/run_w59_dense_lm_mem_bottleneck.py
archive=/var/tmp/tmt-w59-dense-lm-mem-bottleneck
install -d -m 700 "$archive"
nice -n 10 "$python" "$runner" --mode calibrate --workers 2 --out "$archive/calibration.json"
nice -n 10 "$python" "$runner" --mode controls --workers 2 --out "$archive/controls.json"
nice -n 10 "$python" "$runner" --mode dev --workers 2 --controls "$archive/controls.json" --out "$archive/dev.json"
"$python" -m pytest -q -p no:cacheprovider test/runtime/test_w59_dense_lm_mem_bottleneck.py
"$python" -m pytest -q -p no:cacheprovider
nice -n 10 "$python" "$runner" --mode held-out --freeze "$freeze" --workers 2
"$python" "$runner" --mode audit
~~~

The targeted tests run as root and as nobody under umasks 0077, 0022, 0177 and 0277. Nobody tests collect and import as root and then drop to uid 65534 before any test body runs, using a world-readable copy of the checkout.

## Development evidence

All 18 cells completed 900 updates at the frozen weights. Development wall time was 857.51 s. The frozen two-worker held-out projection was 2208.71 s, inside the 2,400 s cap but above the 2,000 s target, because the dense and bottleneck terms cost about 2.5× and 1.8× the sparse cell. Development prose used 1444 targets and 3,455 raw bytes. The unigram and bigram baselines were 4.825210 BPB and 4.048595 BPB.

| Arm | 9997101 | 9997112 | 9997123 | Mean 25–156 | Prose BPB |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 27.87% | 25.66% | 26.05% | 26.53% | 3.753679 |
| `reshead_soft_kv_s16_sparse` | 24.73% | 25.22% | 24.54% | 24.83% | 3.505114 |
| `reshead_soft_kv_s16_dense_lm` | 25.27% | 25.22% | 24.00% | 24.83% | 3.580458 |
| `reshead_soft_kv_s16_mem_bottleneck` | 25.27% | 25.22% | 24.00% | 24.83% | 3.529174 |
| `reshead_soft_kv_s16_dense_mem_bottleneck` | 24.62% | 25.22% | 25.83% | 25.22% | 3.526778 |
| `sup_inplace_s16_reshead` | 100.00% | 100.00% | 100.00% | 100.00% | 3.557030 |

Development gave no sign that either factor breaks the collapse. The held-out run is preregistered regardless, and the recall prediction is a failure of the primary criterion.

### Key-blind control results

| Reader | Overall | Beyond window |
| --- | --- | --- |
| Colon positions alone | 1,070/4,096 (26.12%) | 947/3,664 (25.85%) |
| Position then value | 979/4,096 (23.90%) | 907/3,664 (24.75%) |
| Fitted full context | 1,070/4,096 (26.12%) | 947/3,664 (25.85%) |
| Cutoff-aware modal | 994/4,096 (24.27%) | 994/3,664 (27.13%) |

The untrained maximum across arms, control seeds and bands was 29.62%. The empirical conditional Bayes rate was 27.74%.

- Controls LF SHA-256 `a28cc3afdf48dd130617933373897a3280190d1b9fb842aed18bed5d35c901c9`
- Dev LF SHA-256 `952d8d3d6c147d5b030ae4a8c9c12a58d038ad1f50e9c0f52dd66ce002d961ee`

### Verification before freeze

- Root Wave 59 tests, umask 0077 · 48 passed in 13.51s
- Nobody Wave 59 tests, umask 0077 · 48 passed in 13.44s
- Root Wave 59 tests, umask 0022 · 48 passed in 13.47s
- Nobody Wave 59 tests, umask 0022 · 48 passed in 13.40s
- Root Wave 59 tests, umask 0177 · 48 passed in 13.56s
- Nobody Wave 59 tests, umask 0177 · 48 passed in 13.39s
- Root Wave 59 tests, umask 0277 · 48 passed in 13.27s
- Nobody Wave 59 tests, umask 0277 · 48 passed in 13.30s
- Full Host R WSL1 suite · 1 failed, 4806 passed, 1 skipped, 1 warning in 1055.63s (0:17:35)

The one failure, `test/model/test_model.py::test_optimizer_traces_once` (`assert 20 <= 2`), is the same failure Wave 58 recorded and reproduced on the untouched certified base. Wave 59 touches no model, optimizer or checkpoint file shared with that test.

Future-token influence was exactly 0.0 on memory, beta, reads, memory-only hidden state, full logits and memory-only logits in every arm and in float32 and float64. The maximum stream-to-sequence absolute differences across these tensors were float32 5.96046448e-07 at initialization and 9.53674316e-06 with parameter noise, and float64 1.11022302e-15 and 2.22044605e-15, respectively.

### Verbatim controls and development output

~~~text
Published /var/tmp/tmt-w59-dense-lm-mem-bottleneck/controls.json with maximum untrained recall 29.62%
~~~

~~~text
dev 9997101/pure_gdn_untied 44.16s
dev 9997101/reshead_soft_kv_s16_sparse 57.68s
dev 9997101/reshead_soft_kv_s16_mem_bottleneck 103.47s
dev 9997101/reshead_soft_kv_s16_dense_lm 144.40s
dev 9997101/sup_inplace_s16_reshead 47.33s
dev 9997112/pure_gdn_untied 43.64s
dev 9997101/reshead_soft_kv_s16_dense_mem_bottleneck 154.87s
dev 9997112/reshead_soft_kv_s16_sparse 56.53s
dev 9997112/reshead_soft_kv_s16_mem_bottleneck 104.86s
dev 9997112/reshead_soft_kv_s16_dense_lm 139.67s
dev 9997112/sup_inplace_s16_reshead 47.45s
dev 9997123/pure_gdn_untied 43.51s
dev 9997112/reshead_soft_kv_s16_dense_mem_bottleneck 149.27s
dev 9997123/reshead_soft_kv_s16_sparse 55.25s
dev 9997123/reshead_soft_kv_s16_mem_bottleneck 103.69s
dev 9997123/reshead_soft_kv_s16_dense_lm 129.56s
dev 9997123/sup_inplace_s16_reshead 47.39s
dev 9997123/reshead_soft_kv_s16_dense_mem_bottleneck 150.97s
Published /var/tmp/tmt-w59-dense-lm-mem-bottleneck/dev.json after 857.51s
~~~
