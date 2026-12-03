# Wave 30 — Compiled salience KV backend preregistration

Run ID `R-W30-CODEX-D51-D52-COMPILED-SALIENCE-KV-BACKEND`. Base `origin/mehdi/research-showcase` at `35c8e37e`, with Wave 28 dispatch `241724ad` and Wave 29 salience KV `3f988770`.

## Implementation and acceptance

Wave 29's streaming transition has a fixed-size bank and recomputes window projections at each step. The new eager and compiled transitions support explicit fixed-size lane state, read the bank before offering the oldest local token, and keep the original tie rule. During a frozen stream they carry projected local K/V and salience logits, with packed current-token projections. The stable checkpoint layout retains the raw window. The batched training path retains Wave 29's causal selection and dispatches the fixed-budget attention reduction.

The default model uses the Wave 29 step. Set `kv_fixed_buffer=True` for fixed-buffer generic dispatch. Selecting `compiled_chunked` as the model's `ops_backend` enables compiled KV dispatch alongside the existing operators. Legacy backend plugins can fall back to generic KV dispatch. The fixed step and attention specializations share a 64-entry LRU by default.

A development profile on seed 11 and 192 scalar model steps attributed 149 ms of cumulative Python time to Wave 29's salience block, including 38 ms in the bank update. Shared model validation accounted for 455 ms of cumulative time in `Block.validate`. MLX evaluation also ran below the Python profile's call frames. Wave 29 streaming selects a replacement with reductions and masks. The quadratic rank selection belongs to the batched path. The frozen implementation targets both eager streaming graph construction and repeated local projections.

- Future-token leakage must be exactly `0.0` in the tested step and batched paths.
- Maximum absolute forward and gradient differences must be at most `1e-5` in the backend parity tests. Gradient tests include inputs and trainable parameters for salience and stride modes.
- The compiled arm should reach or exceed the dense SWA control's mean streaming throughput in Suite B and retain at least 99% mean beyond-window choice recall. Also report the compiled arm's difference from Wave 29 eager and the paired uncertainty. These are point-estimate targets.

## Cohorts and execution

Development uses seeds `(11, 22, 33)`. Suite A runs the same shape matrix on both cohorts. Suite B development uses 16 training updates, 16 probe episodes per span and two prose documents to verify the execution and timing paths. The held-out suite uses the full 800-update Wave 29 protocol.

After the full WSL1 suite passes, freeze the code, tests, scripts and this document. Run both suites together once on `(28201, 28212, 28223, 28234, 28245)`, with exactly two seed workers. The held-out CLI uses fixed destinations at `runs/held_out_w30_d51_d52.json` and `runs/held_out_w30_d51_d52.lock`. The `O_EXCL` lock is created before any seed work and retained on success or failure. The single-attempt guarantee applies to the canonical checkout and lock path. Per-seed progress artifacts under `runs/` are diagnostic. The final report consumes the complete cohort artifact.

Run the following from the checkout root inside the Host R WSL1 distro `Ubuntu`.

```sh
export PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:$PATH" MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache TMPDIR=/var/tmp PYTHONPATH=src
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/w30_salience_backend_run.py dev --workers 2
/root/tmt-venv-cpu/bin/pytest -q
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/w30_salience_backend_run.py held_out --workers 2 --freeze <full-freeze-sha>
```

## Suite A — Controlled microbenchmark

Use one attention block per model and matched residual width, heads, tap count and input data. Cross `T ∈ {64, 128, 192}` with `B ∈ {1, 8, 32}`. Compare dense SWA generic and compiled dispatch, Wave 29 eager, fixed-buffer generic and fixed-buffer compiled. Warm each route and report the median of three repetitions per seed, with arms rotated by seed and shape. Measure batched model forward on token IDs and streaming block throughput on pre-materialized residual inputs, synchronizing each token. Vectorize the eager scalar transitions across lanes for `B > 1`. Both dense arms use the Wave 29 dense streaming transition. The dense compiled forward uses Wave 28 SWA chunking.

Report step tok/s with ratios to Wave 29 eager and dense generic at each shape, batched tok/s, analytic persistent streaming bytes, score and rank tensor sizes, and incremental MLX peak allocator bytes. All arms run on the same shared CPU host. CPU scheduling and compiler cache effects can influence timing.

## Suite B — End-to-end

Compare independently trained Wave 29 eager and fixed-buffer compiled `tmt0_multiscalex3+swa+salience_kv` models with the parameter-matched `tmt0_multiscalex3+swa` dense reference. Use the frozen Wave 29 data generator, 800 updates, parameter matching and optimizer. Both salience arms share the same initialization and data within each seed. The compiled arm changes the KV operator. The other layers and decoder use Wave 29's path. Rotate arm order by seed. Count the first update in the training budget and time the remaining 799. New sequence shapes may still incur compilation during the timing window.

Report choice recall at `@16, @48, @80, @128, @51, @75, @99`, the mean over `@48, @80, @128`, prose BPB, training tok/s and streaming prose tok/s. Warm streaming with one matched probe episode at each span and report max absolute step-vs-training-forward logit differences and agreement of choice/exact decisions on that subset. Report every held-out seed. Apply a two-sided paired Student-t test with `df=4` to each of the three arm contrasts. For each metric, adjust the three p-values with Holm's monotone step-down procedure and show the standard **95% Paired CI** for each effect.

The report will contain LF-normalized SHA-256 digests of the changed frozen artifacts and the SHA-256 of the results JSON. Verify the scoped binary diff against the freeze is exactly zero bytes.
