# Eight-night Metal revision and key-router experiments

## Frozen protocol

Run on MLX Metal `Device(gpu, 0)` with dimension 256, four layers, spread 16 and the matched feed-forward widths in `metal_matrix`. All seeds start from independent initialization and 32 warmup updates over 64 documents. Night 1 presents 16 new keys and revises 16 prior keys; subsequent nights present those same new keys and revise the same 16 keys. The previous and new values differ on every night, cycling over four values, so nights 5–8 repeat values from nights 1–4. Sixteen unchanged keys serve as the retention cohort. Each night has 64 shift documents and 16 updates of 16 sequences of 16 byte targets, for 4,096 optimized CE targets per arm per night. Metrics use the held-out `Rave` query template and four-way accuracy. The conditional revision rate counts the fraction of updated keys whose new value overtook the immediately previous value among those previously preferring that old value.

Methods are Online, Plain LwF, Selective Conflict-Masked LwF, 10%-Buffer Hybrid and 1:1 CE Replay, implemented by the existing Metal matrix routines. Each method carries its own model and optimizer state across nights, and its LwF teacher is frozen at the start of each night. Replay substitutes prior examples for shift examples within the same optimizer/target budget: 1:1 replay uses 2,048 prior targets per night; the hybrid uses 384. The hybrid samples six of 64 prior documents (9.375%) anew each night, so it assumes access to the simulated current prior corpus at each boundary rather than maintaining a strict online reservoir. That prior corpus contains unchanged keys and the immediately preceding revision, not the new-key cohort. The synthetic data generator knows these values; this is not evidence of a deployable data-retention protocol. LwF also adds a KL loss, so matching CE targets and updates does not match all computation.

The requested seeds are 44, 55, 66, 77 and 88. Seeds 44 and 55 were already evaluated in the earlier published one-revision matrix and therefore are **not previously unseen**. The five seeds are frozen for this eight-night protocol, but the full set must not be described as an independent held-out sample. There is no tuning on these eight-night results.

The router experiment uses the same warmup and nightly shift stream on tmt0. The public routing policy enrolls even-valued key bytes observed in shift documents and assigns each enrolled key to `(key // 2) % K`. Odd-valued written keys must remain off; even-valued keys absent from the observed stream must also remain off. Each slot has independent rank-8 decoder residual weights. The single-slot baseline uses the same enrollment policy with K=1; multi-slot uses K=2 or K=4. Multiple keys share each slot, which creates parameter contention, but exact dictionary lookup makes off/unseen false positives structurally zero. This evaluates a deterministic exact-key router, not a learned or approximate router. Routing uses only the observed input key and the fixed public policy. The oracle receives the true enrollment and slot assignment explicitly; because the public policy is perfectly recoverable from the same observed keys, the oracle and routed gates are identical by design. Their equality is a correctness control, not a meaningful oracle performance gap. Base + Selective LwF updates the base instead of slots. Each arm processes the same number of CE targets and optimizer updates, but off-key targets do not contribute adapter gradients; the runner records the number of active adapter targets separately. Router evaluation includes on/off subgroup accuracy, slot occupancy, off/unseen false-positive counts and all-night metrics. Removing each adapter is checked against the initial base on all 48 held-out query prompts, with exact parameter equality and maximum logit difference `0.0` required.

Memory fields are separate: `logical_retained_payload_bytes` counts the teacher parameter and retained document payload for the matrix, or slot parameter payload and a two-byte-per-entry logical key/slot encoding for the router. It excludes Python object overhead, optimizer state, shared model/data, temporary tensors, and evaluation allocations. The replay arm assumes all 64 current prior documents are retained. `peak_mlx_active_bytes` measures MLX active allocations during each training arm and can include the model, optimizer, teacher, temporary tensors and other live arrays. It is not the buffer size; do not add it to logical payload. Wall times are host-load-sensitive and should not be interpreted as isolated GPU throughput without independent GPU-utilization measurements.

The default architecture list in `metal_eight_night.py` excludes `titans` because eight-night wall-clock and memory scaling for Titans is covered separately on `feat/mlx-metal-titans-multisession`. The runner still accepts `titans` for an optional diagnostic.

Oracle vs Routed is an exact-key correctness control. Fuzzy learned routing is deferred to `feat/mlx-metal-dim512-router-bpe`. For adapter arms, `optimized_tokens` is fixed by the configured budget, `n_docs * active_tokens_per_doc` (`updates * BATCH * WIDTH`, counting all processed documents and all CE target positions per document). `adapter_active_targets` counts only the CE targets on rows routed to a slot. Mean CE includes the zero-gated off-key rows. Those rows contribute zero adapter gradient but still enter the mean's denominator. Averaging across all rows scales the effective adapter gradient by the active-slot fraction relative to a mean over active rows. See [target accounting](../src/tmt/runtime/metal_router.py#L142-L145) and [adapter loss](../src/tmt/runtime/metal_router.py#L68).

Use fresh paths outside the repository. JSONL is append-only. Pilot seed 11 is separate from the requested evaluation seeds.

```sh
output_dir=$(mktemp -d)
PYTHONPATH=./src python3 -m tmt.runtime.metal_eight_night --output "$output_dir/tmt-8night.jsonl"
PYTHONPATH=./src python3 -m tmt.runtime.metal_router --output "$output_dir/tmt-router.jsonl"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python3 -m pytest -q -p no:cacheprovider
```

## Results

Freeze SHA mapping (original → rebased) is `7519f311596b26886b115bdb295c2b79cf201f08` → `a72c2df9c4701acd03511166da3a0e13d6319691`. The ancestor `dim=256` commits (`84cfb17..e50a855`) on `feat/mlx-metal-dim256-cl-matrix` must be squashed or rewritten before any public upstream PR.

The code and protocol were frozen at `7519f311596b26886b115bdb295c2b79cf201f08`, before the requested seed runs. MLX 0.32.5 reported `Device(gpu, 0)`. Every matrix arm and night completed 16 observed optimizer updates and 4,096 CE targets; all 20 architecture/seed runs and 10 router runs completed. Results are mean ± sample standard deviation over five seeds. All-night updated accuracy is calculated as the mean of each seed’s eight nightly values, then summarized across seeds. The parenthesized count in the night-8 conditional revision column is the number of seeds with an eligible denominator. Logical payload and peak MLX active bytes are means across all 40 seed/night observations for that arm; they measure different things as described above.

### Eight-night revision matrix

| Architecture | Method | Night 8 unchanged % | Night 8 new % | Night 8 updated % | All-night updated % | Night 8 revision % | `logical_retained_payload_bytes` | `peak_mlx_active_bytes` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tmt0 | Online | 38.8 ± 13.5 | 100.0 ± 0.0 | 67.5 ± 10.3 | 68.9 ± 11.6 | 82.0 ± 7.8 (5) | 0 | 116,442,246 |
| tmt0 | Plain LwF | 43.8 ± 8.8 | 100.0 ± 0.0 | 58.8 ± 16.3 | 50.6 ± 9.2 | 63.1 ± 6.0 (5) | 3,685,380 | 116,830,638 |
| tmt0 | Selective Conflict-Masked LwF | 35.0 ± 15.7 | 100.0 ± 0.0 | 63.8 ± 11.2 | 62.7 ± 12.5 | 77.7 ± 10.5 (5) | 3,685,380 | 124,255,051 |
| tmt0 | 10%-Buffer Hybrid | 67.5 ± 10.3 | 100.0 ± 0.0 | 56.2 ± 9.9 | 55.6 ± 10.6 | 57.3 ± 17.9 (5) | 3,685,476 | 124,766,278 |
| tmt0 | 1:1 CE Replay | 100.0 ± 0.0 | 100.0 ± 0.0 | 25.0 ± 7.7 | 21.2 ± 2.2 | 18.4 ± 17.3 (5) | 1,024 | 123,356,824 |
| tmt1 | Online | 30.0 ± 14.3 | 100.0 ± 0.0 | 78.8 ± 21.5 | 70.0 ± 16.0 | 81.4 ± 19.5 (5) | 0 | 127,229,337 |
| tmt1 | Plain LwF | 41.2 ± 13.0 | 100.0 ± 0.0 | 53.8 ± 20.1 | 43.9 ± 15.4 | 51.9 ± 24.8 (5) | 3,681,284 | 132,979,168 |
| tmt1 | Selective Conflict-Masked LwF | 36.2 ± 6.8 | 100.0 ± 0.0 | 61.2 ± 22.7 | 54.8 ± 15.4 | 62.1 ± 26.8 (5) | 3,681,284 | 129,275,701 |
| tmt1 | 10%-Buffer Hybrid | 72.5 ± 11.4 | 100.0 ± 0.0 | 52.5 ± 21.0 | 50.5 ± 13.6 | 56.5 ± 20.3 (5) | 3,681,380 | 130,035,319 |
| tmt1 | 1:1 CE Replay | 100.0 ± 0.0 | 100.0 ± 0.0 | 26.2 ± 8.1 | 25.5 ± 4.6 | 22.3 ± 18.6 (5) | 1,024 | 130,182,245 |
| gdn | Online | 36.2 ± 12.0 | 97.5 ± 3.4 | 73.8 ± 16.2 | 67.2 ± 9.8 | 85.5 ± 10.5 (5) | 0 | 102,232,133 |
| gdn | Plain LwF | 35.0 ± 11.4 | 97.5 ± 3.4 | 48.8 ± 12.0 | 43.8 ± 4.8 | 58.9 ± 23.2 (5) | 3,685,412 | 106,716,993 |
| gdn | Selective Conflict-Masked LwF | 37.5 ± 11.7 | 97.5 ± 5.6 | 57.5 ± 15.6 | 60.0 ± 9.2 | 70.3 ± 18.0 (5) | 3,685,412 | 114,286,449 |
| gdn | 10%-Buffer Hybrid | 50.0 ± 14.0 | 98.8 ± 2.8 | 58.8 ± 18.0 | 56.2 ± 7.2 | 69.0 ± 19.2 (5) | 3,685,508 | 115,269,553 |
| gdn | 1:1 CE Replay | 93.8 ± 14.0 | 93.8 ± 14.0 | 41.2 ± 9.5 | 38.4 ± 4.5 | 45.5 ± 11.5 (5) | 1,024 | 113,745,747 |
| cms | Online | 33.8 ± 12.2 | 98.8 ± 2.8 | 68.8 ± 19.3 | 64.8 ± 11.9 | 81.8 ± 20.3 (5) | 0 | 135,666,316 |
| cms | Plain LwF | 36.2 ± 8.1 | 95.0 ± 6.8 | 56.2 ± 20.3 | 45.2 ± 5.9 | 68.1 ± 20.2 (5) | 3,685,476 | 134,424,463 |
| cms | Selective Conflict-Masked LwF | 43.8 ± 12.5 | 100.0 ± 0.0 | 65.0 ± 9.5 | 58.0 ± 7.7 | 72.9 ± 11.1 (5) | 3,685,476 | 136,297,684 |
| cms | 10%-Buffer Hybrid | 66.2 ± 15.7 | 100.0 ± 0.0 | 67.5 ± 12.0 | 53.0 ± 11.1 | 69.7 ± 12.8 (5) | 3,685,572 | 143,965,698 |
| cms | 1:1 CE Replay | 98.8 ± 2.8 | 97.5 ± 3.4 | 32.5 ± 12.0 | 30.0 ± 5.4 | 44.2 ± 18.0 (5) | 1,024 | 148,679,821 |


In these runs, Online had the highest mean night-8 updated recall in each architecture; 1:1 replay retained more unchanged facts while revising fewer updated facts. These are synthetic repeated-revision results, and two of the five seeds overlap the prior published experiment.

### Key-routed adapters

The rows marked **shared reference** identify the Single-Slot Adapter and Base + Selective LwF controls for both K values. Each K run measured its own peak MLX active bytes, so both measurements are shown. The reported SDs use `n=5`, with seeds `44` and `55` overlapping the one-revision matrix.

| K | Arm | Night 8 unchanged % | Night 8 new % | Night 8 updated % | Night 8 on updated % | Night 8 off updated % | `logical_retained_payload_bytes` | `peak_mlx_active_bytes` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Single-Slot Adapter (**shared reference**) | 40.0 ± 5.6 | 31.2 ± 9.9 | 60.0 ± 12.2 | 63.6 ± 13.6 | 57.7 ± 21.8 | 16,448 | 39,213,271 |
| 2 | Multi-Slot Key-Routed Adapter | 40.0 ± 5.6 | 38.8 ± 8.1 | 62.5 ± 14.7 | 70.8 ± 18.4 | 57.7 ± 21.8 | 32,864 | 40,673,230 |
| 2 | Oracle Multi-Slot | 40.0 ± 5.6 | 38.8 ± 8.1 | 62.5 ± 14.7 | 70.8 ± 18.4 | 57.7 ± 21.8 | 32,864 | 40,683,879 |
| 2 | Base + Selective LwF (**shared reference**) | 35.0 ± 15.7 | 100.0 ± 0.0 | 63.8 ± 11.2 | 68.7 ± 25.1 | 60.1 ± 14.6 | 3,685,380 | 102,547,531 |
| 4 | Single-Slot Adapter (**shared reference**) | 40.0 ± 5.6 | 31.2 ± 9.9 | 60.0 ± 12.2 | 63.6 ± 13.6 | 57.7 ± 21.8 | 16,448 | 46,640,711 |
| 4 | Multi-Slot Key-Routed Adapter | 40.0 ± 5.6 | 53.8 ± 3.4 | 65.0 ± 19.6 | 72.8 ± 22.6 | 57.7 ± 21.8 | 65,696 | 48,210,474 |
| 4 | Oracle Multi-Slot | 40.0 ± 5.6 | 53.8 ± 3.4 | 65.0 ± 19.6 | 72.8 ± 22.6 | 57.7 ± 21.8 | 65,696 | 48,208,888 |
| 4 | Base + Selective LwF (**shared reference**) | 35.0 ± 15.7 | 100.0 ± 0.0 | 63.8 ± 11.2 | 68.7 ± 25.1 | 60.1 ± 14.6 | 3,685,380 | 109,214,766 |


For each K, the five multi-slot runs contained 80 written-off keys and 65 keys unseen by the router; zero activated a slot. The latter set includes keys seen in warmup, as well as two even-valued keys per seed never used as keys in either warmup or shifts. These checks compared actual adapter and base logits and had maximum absolute difference `0.0`. Slot occupancy across seeds was K=2: `[6, 7]`, `[6, 10]`, `[9, 7]`, `[7, 10]`, `[9, 9]`; K=4: `[3, 4, 3, 3]`, `[2, 7, 4, 3]`, `[4, 3, 5, 4]`, `[4, 6, 3, 4]`, `[3, 5, 6, 4]`. Every slot had multiple keys. Across all 30 adapter/seed/K combinations, detached held-out logits differed from the warmup base by exactly `0.0`, and base parameters were exactly equal. The oracle and routed accuracy matched on every night, as expected from the identical gate policy. On/off subgroup values have varying denominators by seed. The multi-slot adapter had 1,664–2,304 active targets per night out of the 4,096 CE targets processed, depending on the seed.

### Timing and concurrent load

A known separate Titans Metal benchmark process was present in 824 of 831 process samples during the matrix and 87 of 87 samples during the router run. Sampling identifies that process, not actual GPU utilization or all possible GPU clients. Runs were sequential within this experiment, but the competing job makes timings unsuitable as isolated latency comparisons. The matrix took 875.29 s and the router took 91.72 s in total, including startup and synchronization. Mean ± sample SD per complete architecture/seed matrix run: tmt0 25.9 ± 14.3 s, tmt1 32.5 ± 14.6 s, gdn 57.5 ± 20.0 s, cms 58.9 ± 11.6 s. Router K=2 and K=4 runs took 9.7 ± 2.3 s and 8.4 ± 1.7 s, respectively. The optional Titans diagnostic was not run as part of this experiment.

The JSONLs for the `875.29 s` matrix and `91.72 s` router runs are untracked Apple Silicon runner artifacts. Host R CPU tests validate the experiment code and test logic only.

For the original evaluation, pytest reported `254 passed in 89.94s (0:01:29)` and `git diff --check` passed.

The audit remediation's Host R WSL1 CPU suite completed with `263 passed in 530.34s (0:08:50)`, with zero failures and zero skips.
