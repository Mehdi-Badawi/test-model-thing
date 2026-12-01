# Wave 18: eight-night contrastive adapter scaling

The code and tests were frozen at `3b57c5c2d81b276718b0fb66fb5895b0ad1449f7` before held-out evaluation. The runner checked `HEAD == --freeze` and a clean non-ignored working tree before and after the held-out command. Development seeds were 11, 22 and 33. Held-out seeds `(231, 242, 253)` were fresh relative to both tracked repository seeds (11–154) and external swarm-wave seeds (up to 220). The held-out run was executed once from the freeze. MLX 0.32.5 reported `Device(gpu, 0)` for every configuration.

## Protocol and interpretation

This is a synthetic four-choice, single-byte-key task on tmt0, dimensions 256 and 512, with K=4. The base receives 32 warmup updates. Each of eight nights presents the same 16 new keys and revises the same 16 updated keys; the new and immediately previous values differ, but the four-value cycle repeats after four nights. Sixteen unchanged keys are the retention cohort. The adapter uses the Wave 17 frozen-trunk contrastive readout, rank 32, zero-up initialization, learning rate 0.003, fact-position weight 32 and router threshold 0.96. Router prototypes and unchanged-key background negatives are enrolled once from the frozen base. Adapter weights and optimizer persist across nights; each Online and Selective Conflict-Masked LwF arm likewise maintains its own model and optimizer, with a fresh start-of-night LwF teacher.

The 1x and 4x conditions use respectively 16 and 64 updates per night, with 4,096 and 16,384 CE targets presented per night per arm. The runner checks both counts for every night. The adapter sums normalized per-active-slot losses, weights the fact token and excludes off-gated rows; Online and LwF use their existing objectives, and LwF adds a teacher loss. The adapter also performs router and neutral-context forwards. Equal updates and presented targets do not mean equal active targets, objectives, FLOPs, parameter counts or wall time. Unchanged recall measures the whole routed system; detach parity measures the base alone. Exact parity does not imply high original base accuracy.

The 128 byte values 128–255 are shuffled reproducibly once, then 16 are assigned without replacement to each of the six seeds. Pools are pairwise disjoint across development and held-out seeds, and disjoint from the ASCII enrolled and background keys. A pool is shared by the two dimensions for the same seed, so those are paired tests, not independent symbols. These are untrained byte symbols, not natural-language names. The trained-but-unenrolled test queries each of the 16 unchanged keys used as background negatives. Neither zero false activations nor three seeds guarantees population-level rejection. Stress tests use the frozen router; the learned adapter does not change that router or base. Exact-query routing may still have false negatives.

The OOD byte values 128–255 never appear in warmup training documents, so their `nn.Embedding` vectors remain at their random initialization. The 0/48 false activations per dimension therefore partly measure rejection of random-init vectors and have limited bearing on naturally occurring OOD inputs with trained embeddings.

## Held-out matched-budget comparison

Each cell is mean ± sample standard deviation across three seeds. Recall is four-way accuracy (%) with a 25% chance baseline under uniform guessing. All-night updated is the mean of each seed’s eight nightly updated recalls. N8 values are the final-night metrics. These are descriptive, paired synthetic experiments rather than confidence guarantees.

| Dim | Arm (updates/night) | N8 unchanged | N8 new | N8 updated | All-night updated |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Adapter 16 | 62.50 ± 6.25 | 85.42 ± 7.22 | 77.08 ± 14.43 | 78.12 ± 4.13 |
| 256 | Adapter 64 | 62.50 ± 6.25 | 100.00 ± 0.00 | 97.92 ± 3.61 | 95.83 ± 3.69 |
| 256 | Online 16 | 27.08 ± 19.09 | 100.00 ± 0.00 | 64.58 ± 13.01 | 71.35 ± 12.36 |
| 256 | Online 64 | 18.75 ± 6.25 | 100.00 ± 0.00 | 100.00 ± 0.00 | 99.74 ± 0.45 |
| 256 | Selective LwF 16 | 27.08 ± 15.73 | 100.00 ± 0.00 | 54.17 ± 9.55 | 57.81 ± 13.33 |
| 256 | Selective LwF 64 | 33.33 ± 25.26 | 100.00 ± 0.00 | 100.00 ± 0.00 | 98.70 ± 1.19 |
| 512 | Adapter 16 | 31.25 ± 10.83 | 70.83 ± 20.09 | 64.58 ± 13.01 | 69.27 ± 12.11 |
| 512 | Adapter 64 | 31.25 ± 10.83 | 93.75 ± 6.25 | 87.50 ± 16.54 | 94.01 ± 7.26 |
| 512 | Online 16 | 37.50 ± 0.00 | 100.00 ± 0.00 | 35.42 ± 18.04 | 40.10 ± 10.97 |
| 512 | Online 64 | 33.33 ± 25.26 | 100.00 ± 0.00 | 91.67 ± 9.55 | 94.79 ± 4.30 |
| 512 | Selective LwF 16 | 39.58 ± 7.22 | 97.92 ± 3.61 | 35.42 ± 9.55 | 35.68 ± 5.76 |
| 512 | Selective LwF 64 | 20.83 ± 7.22 | 100.00 ± 0.00 | 95.83 ± 3.61 | 93.75 ± 4.06 |

The 4x adapter did not maintain the Wave 17 93.75–100% range on every night: updated recall ranged from 68.75% to 100% across the 48 dimension/seed/night observations, with the lowest value at dimension 512, seed 253. At 1x, its mean N8 updated recall was 77.08% at dimension 256 and 64.58% at dimension 512; 4x raised those means to 97.92% and 87.50%, respectively. Matched-budget Online and Selective LwF also improved substantially at 4x, so this experiment does not isolate compute as the only cause or show an unconditional adapter advantage. The adapter’s unchanged recall reflects the warmup base’s limited initial accuracy, even though its detached logits remained exactly unchanged.

At 4x, Online and Selective LwF match or exceed the adapter on N8 updated recall at both dimensions, and at `dim=512` the adapter’s 31.25% unchanged retention is below Online 64 (33.33%) and Online 16 (37.50%).

## Per-seed, per-night held-out results

Entries N1–N8 are updated-key recall (%). The final two columns are N8 unchanged and new recall. Each cohort has 16 facts.

| Dim | Seed | Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 unchanged | N8 new |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 231 | Adapter 16 | 75.00 | 75.00 | 93.75 | 87.50 | 81.25 | 93.75 | 87.50 | 68.75 | 56.25 | 81.25 |
| 256 | 231 | Adapter 64 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 56.25 | 100.00 |
| 256 | 231 | Online 16 | 68.75 | 50.00 | 87.50 | 75.00 | 87.50 | 75.00 | 81.25 | 68.75 | 31.25 | 100.00 |
| 256 | 231 | Online 64 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 93.75 | 100.00 | 25.00 | 100.00 |
| 256 | 231 | Selective LwF 16 | 56.25 | 43.75 | 50.00 | 43.75 | 25.00 | 56.25 | 56.25 | 43.75 | 43.75 | 100.00 |
| 256 | 231 | Selective LwF 64 | 100.00 | 93.75 | 100.00 | 100.00 | 100.00 | 93.75 | 93.75 | 100.00 | 62.50 | 100.00 |
| 256 | 242 | Adapter 16 | 75.00 | 75.00 | 81.25 | 87.50 | 68.75 | 62.50 | 81.25 | 68.75 | 62.50 | 93.75 |
| 256 | 242 | Adapter 64 | 93.75 | 100.00 | 93.75 | 93.75 | 81.25 | 100.00 | 87.50 | 93.75 | 62.50 | 100.00 |
| 256 | 242 | Online 16 | 68.75 | 81.25 | 93.75 | 68.75 | 93.75 | 93.75 | 81.25 | 75.00 | 6.25 | 100.00 |
| 256 | 242 | Online 64 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 18.75 | 100.00 |
| 256 | 242 | Selective LwF 16 | 68.75 | 62.50 | 93.75 | 75.00 | 87.50 | 56.25 | 75.00 | 62.50 | 12.50 | 100.00 |
| 256 | 242 | Selective LwF 64 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 18.75 | 100.00 |
| 256 | 253 | Adapter 16 | 87.50 | 62.50 | 87.50 | 81.25 | 68.75 | 62.50 | 68.75 | 93.75 | 68.75 | 81.25 |
| 256 | 253 | Adapter 64 | 93.75 | 93.75 | 93.75 | 100.00 | 87.50 | 93.75 | 93.75 | 100.00 | 68.75 | 100.00 |
| 256 | 253 | Online 16 | 56.25 | 56.25 | 62.50 | 68.75 | 62.50 | 62.50 | 43.75 | 50.00 | 43.75 | 100.00 |
| 256 | 253 | Online 64 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 12.50 | 100.00 |
| 256 | 253 | Selective LwF 16 | 37.50 | 37.50 | 50.00 | 75.00 | 56.25 | 50.00 | 68.75 | 56.25 | 25.00 | 100.00 |
| 256 | 253 | Selective LwF 64 | 87.50 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 18.75 | 100.00 |
| 512 | 231 | Adapter 16 | 75.00 | 75.00 | 81.25 | 81.25 | 75.00 | 87.50 | 81.25 | 68.75 | 43.75 | 56.25 |
| 512 | 231 | Adapter 64 | 93.75 | 100.00 | 100.00 | 100.00 | 93.75 | 93.75 | 93.75 | 93.75 | 43.75 | 93.75 |
| 512 | 231 | Online 16 | 62.50 | 43.75 | 37.50 | 37.50 | 31.25 | 37.50 | 37.50 | 25.00 | 37.50 | 100.00 |
| 512 | 231 | Online 64 | 87.50 | 87.50 | 100.00 | 93.75 | 93.75 | 93.75 | 87.50 | 81.25 | 6.25 | 100.00 |
| 512 | 231 | Selective LwF 16 | 18.75 | 31.25 | 43.75 | 12.50 | 43.75 | 43.75 | 37.50 | 37.50 | 43.75 | 100.00 |
| 512 | 231 | Selective LwF 64 | 75.00 | 87.50 | 93.75 | 87.50 | 93.75 | 100.00 | 100.00 | 93.75 | 25.00 | 100.00 |
| 512 | 242 | Adapter 16 | 62.50 | 62.50 | 81.25 | 81.25 | 75.00 | 75.00 | 81.25 | 75.00 | 25.00 | 93.75 |
| 512 | 242 | Adapter 64 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 25.00 | 100.00 |
| 512 | 242 | Online 16 | 50.00 | 56.25 | 43.75 | 56.25 | 43.75 | 56.25 | 50.00 | 56.25 | 37.50 | 100.00 |
| 512 | 242 | Online 64 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 37.50 | 100.00 |
| 512 | 242 | Selective LwF 16 | 43.75 | 43.75 | 18.75 | 43.75 | 43.75 | 50.00 | 50.00 | 43.75 | 31.25 | 100.00 |
| 512 | 242 | Selective LwF 64 | 87.50 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 25.00 | 100.00 |
| 512 | 253 | Adapter 16 | 43.75 | 68.75 | 43.75 | 62.50 | 50.00 | 68.75 | 56.25 | 50.00 | 25.00 | 62.50 |
| 512 | 253 | Adapter 64 | 100.00 | 87.50 | 87.50 | 68.75 | 93.75 | 93.75 | 87.50 | 68.75 | 25.00 | 87.50 |
| 512 | 253 | Online 16 | 25.00 | 37.50 | 37.50 | 18.75 | 18.75 | 37.50 | 37.50 | 25.00 | 37.50 | 100.00 |
| 512 | 253 | Online 64 | 87.50 | 100.00 | 100.00 | 93.75 | 93.75 | 93.75 | 93.75 | 93.75 | 56.25 | 100.00 |
| 512 | 253 | Selective LwF 16 | 37.50 | 25.00 | 25.00 | 37.50 | 31.25 | 37.50 | 31.25 | 25.00 | 43.75 | 93.75 |
| 512 | 253 | Selective LwF 64 | 75.00 | 93.75 | 93.75 | 93.75 | 93.75 | 93.75 | 93.75 | 93.75 | 12.50 | 100.00 |

## Router and detach checks

| Dim | Seed | Exact correct/total | Fresh untrained active/total | Trained background active/total |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 231 | 32/32 | 0/16 | 0/16 |
| 256 | 242 | 32/32 | 0/16 | 0/16 |
| 256 | 253 | 31/32 | 0/16 | 0/16 |
| 512 | 231 | 32/32 | 0/16 | 0/16 |
| 512 | 242 | 32/32 | 0/16 | 0/16 |
| 512 | 253 | 29/32 | 0/16 | 0/16 |

All 96 held-out adapter/night checks verified identical base parameters and maximum absolute detached logit difference exactly 0.0 on all 48 current query prompts. Enrollment indexes only the `Save` halves of `first.shift`, while `Adapter.train_window` trains over both `Save` and `Read` documents and counts only gated-on rows. The 3,136–16,384 active-target range spans the two budgets and reflects `Read`-template training rows gated off by the router. The same frozen router also missed some exact queries for seed 253, routing 31/32 correctly at dimension 256 and 29/32 at dimension 512. The focused tests also exercise a non-orthogonal high-similarity background-margin rejection and detect negative logit drift.

## Development and reproducibility

Development used the same fixed protocol. Earlier waves tuned the adapter rank, learning rate, fact-position weight and router threshold of 0.96 on development seeds. Online and Selective LwF used their existing default settings without a comparable development hyperparameter search. Final-night results below are in seed order 11, 22, 33, reported as updated recall (%).

| Dim | Arm | Seed 11 | Seed 22 | Seed 33 |
| ---: | --- | ---: | ---: | ---: |
| 256 | Adapter 16 | 75.00 | 87.50 | 75.00 |
| 256 | Adapter 64 | 100.00 | 100.00 | 100.00 |
| 256 | Online 16 | 62.50 | 87.50 | 68.75 |
| 256 | Online 64 | 100.00 | 100.00 | 100.00 |
| 256 | Selective LwF 16 | 62.50 | 81.25 | 68.75 |
| 256 | Selective LwF 64 | 93.75 | 100.00 | 93.75 |
| 512 | Adapter 16 | 62.50 | 81.25 | 68.75 |
| 512 | Adapter 64 | 100.00 | 100.00 | 100.00 |
| 512 | Online 16 | 18.75 | 37.50 | 31.25 |
| 512 | Online 64 | 87.50 | 100.00 | 100.00 |
| 512 | Selective LwF 16 | 31.25 | 31.25 | 6.25 |
| 512 | Selective LwF 64 | 81.25 | 93.75 | 93.75 |

Ignored raw evidence, SHA-256:

- `runs/wave18-dev.jsonl`: `b7f0c15cfc5ce00fb4c1036d9645928d32e1426404f359ada095b217fbac1951`
- `runs/wave18-heldout.jsonl`: `88c1cc184e2ecedad561aa74ef46b72b25e86df89f9ed740b8cb8c746660e7ee`
- `runs/wave18-heldout-sampling.json`: `02724b8ade57640027ef15f23881a063cf713b5dc059aeff66a01e95a993d672`

The completed Claude audit `R-AUDIT-CLAUDE-MLX-ADAPTER-8NIGHT` recorded `277 passed, 14 skipped [Metal] in 257.39s` and approved the report with reservations. The runner’s `finally: check_freeze` can mask an exception from the held-out command if the final freeze check also raises. Changing that behavior is deferred beyond the `3b57c5c` freeze.

Five `.local` commits require squash or rebase before an upstream PR. Commits `84cfb17`, `f9e217d`, and `e50a855` predate `3080d8b`. Commits `7519f31` and `30b1762` are on a sibling line.

```sh
python -m tmt.runtime.metal_adapter_8night --output runs/wave18-dev.jsonl --seeds 11 22 33
python -m tmt.runtime.metal_adapter_8night --output runs/wave18-heldout.jsonl --seeds 231 242 253 --freeze 3b57c5c2d81b276718b0fb66fb5895b0ad1449f7
python -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.gpu); print("Device:", mx.default_device(), flush=True); raise SystemExit(pytest.main(["-q"]))'
```

Outputs are created exclusively, so reproduction requires new output paths. The runner enforces a clean freeze for held-out seeds; the documentation commit itself is later than the freeze. The held-out run was sampled externally at approximately one-second intervals using process command lines. A TemporalWiki process was visible in 227 of 244 samples; a command matching the Metal experiment/pytest pattern, including that TemporalWiki process, was visible in 227 samples. Command-line presence does not prove GPU utilization or detect all GPU clients. No throughput or speedup claim is made.
