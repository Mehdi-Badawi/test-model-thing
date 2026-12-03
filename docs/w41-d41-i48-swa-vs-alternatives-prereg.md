# Wave 41 preregistration · D#41 × I#48 × D#52

The base is `a1f64693db246e938c40bcdb194236f4fc7c889d` on `origin/mehdi/research-showcase`. In D#41, `jrz97619761` asks why specifically sliding-window attention (SWA) over other ideas. This experiment measures when local attention helps a small recurrent byte model, whether its advantage extends beyond its direct window, and what the alternatives cost in retained state and streaming throughput.

## Arms and parameter budget

All arms have 24-wide residual streams, the same raw-byte encoder and 257-way decoder, and separate random models per seed. The recurrence for every block receives the current embedding plus half the preceding embedding, with a zero predecessor at stream start. TMT0 and GDN use the repository blocks' parameters and recurrences, with batched prefix scans for this offline training comparison. TMT0 starts with log-spaced half-lives from 1 to 128, and GDN uses one head of rank 6 with a single initial half-life of `sqrt(128)`. Decays are trainable. The attention add-ons use one 10-wide head with a shared projection layout. Queries and values are projected from the current normalized hidden state. Keys also receive a separate projection of the preceding normalized hidden state.

| Arm | Recurrent blocks | Addition |
| --- | --- | --- |
| `pure_tmt0` | 4 TMT0 | None |
| `pure_gdn` | 2 GDN | None |
| `tmt0_global_attn` | 2 TMT0 | Full causal softmax. Quadratic sequence attention work and linear streaming KV state |
| `tmt0_swa` | 2 TMT0 | Causal softmax over the current byte and the 31 preceding bytes. Sequence attention work `O(T·w)` and bounded streaming KV state |
| `tmt0_swa_salience_kv` | 2 TMT0 | SWA plus a 16-slot salient KV bank beyond the direct window |
| `tmt0_linear_attn_salience_kv` | 2 TMT0 | Causal linear attention with `phi(x) = elu(x) + 1`, plus the same 16-slot salient KV bank |

The shared SalienceKV variant scores current and preceding hidden states with learned scalar projections. At lag 32 a KV pair becomes eligible for the bank. The bank keeps the top 16 offers by score with the ranking rounded at 1/1024 resolution after clipping to ±32. Ties favor the older item. The sigmoid of the original score weights the bank contribution. SWA uses a joint softmax across local and bank positions with a log-sigmoid offset for each bank key. The linear arm keeps causal prefix sums of `phi(k) ⊗ v` and `phi(k)` and adds the gated bank contributions to the numerator and denominator. A bank item thus receives an extra explicit contribution alongside its contribution to the global kernel sum. In this arm the 32-item FIFO delays SalienceKV offers. The kernel attention read has no sliding window and costs `O(T)` for fixed head size, window, and bank size.

The runner enforces `(max − min) / min ≤ 0.0200` using integer counts before the lock and again when summarizing the journal. This applies independently to backbone-only parameters and total trainable parameters. The comparison changes recurrence depth to meet this budget, so contrasts are between complete architectures at matched counts.

## Data and training

Development seeds are `(11, 22, 33)`. Held-out seeds are `(6418001, 6418012, 6418023, 6418034, 6418045, 6418056, 6418067, 6418078)`. They had zero hits in the base and locally reachable history before the Wave 41 additions. Training and probe random streams are independently seeded by namespace and seed. Within a seed, every arm sees the same ordered data. The held-out run trains fresh models from the held-out seeds. The split applies to seed and probe draws as well as to the held-out prose sentences.

An associative-recall episode is 136 bytes long. It has four adjacent key-value bindings with keys `JKLM`, a random permutation of values `WXYZ`, and a query key at zero-based position 135. The correct value lies at lag 16, 48, 80, or 128 from the query. The three other values occupy draws without replacement from offsets −6, −3, +3, +6 around the target value, with independent filler bytes around the bindings. Every training update uses eight episodes, two at each lag. At every lag the answers balance over pairs of updates. Probe batches contain 128 independently generated episodes per lag per seed, with 32 labels of each value. Four-choice top-1 accuracy uses only `WXYZ` logits at the query and breaks ties by byte order. The development control requires strictly less than 45% untrained recall in every arm and lag. Chance is 25%.

The training loss is the sum of mean four-choice cross-entropy at the recall query and mean full-vocabulary (257-way) next-byte cross-entropy over training prose. Both terms have weight 1. No loss is applied to synthetic support or filler positions.

Adam runs for 1,400 updates at a constant learning rate of 0.003. Each update draws eight independent training prose examples by sampling sentences uniformly with replacement and then sampling a 33-byte span uniformly within each chosen sentence plus newline. The model scores 32 next-byte targets per span. Each arm and seed consumes 1,523,200 synthetic input bytes and 369,600 bytes in sampled prose spans before evaluation, counting repeat draws. The training corpus has 24 authored sentences, development has eight different sentences, and held-out has eight other sentences. During calibration and development, training reads only training prose and metrics read only development prose. During the locked run, training still reads only training prose and prose metrics read the held-out sentences after fitting. Prose BPB is full-vocabulary negative log likelihood in nats divided by scored bytes times `ln 2`. The model resets at each sentence. It scores the bytes after the first byte, including the terminal newline.

## Measurement and inference

Token-at-a-time inference starts from an empty state and consumes 256 bytes of the applicable evaluation split, with a separate warmup step and materialization of all logits and stream state per timed step. Streaming throughput is total emitted tokens divided by summed per-cell seconds. Four concurrent workers share Host R CPU resources. State bytes are the peak logical payload of the retained float32 tensors during this stream. Attention memory includes the prior hidden vector, projected K/V, pending scores, bank scores and bank K/V where applicable, and the linear accumulator and normalizer where applicable. Report the recurrent state plus prior embedding separately. Memory values exclude weights, allocator overhead, and training tensors. Throughput and state memory are descriptive.

The reference for every paired contrast is `tmt0_swa`. Each contrast is comparator minus SWA. The experimental unit is the seed. Report paired mean differences, two-sided paired t statistics with `df = 7`, and Holm–Bonferroni adjusted p-values. The recall family has 20 tests (five comparators × four lags). The prose family has five tests (one BPB contrast per comparator). There are no other confirmatory tests. A directional conclusion requires adjusted `p < 0.05` and the corresponding sign. Higher recall and lower BPB are favorable. Zero-variance differences give `t = 0, p = 1` for all ties and signed `"inf"` or `"-inf"` with `p = 0` for a nonzero constant difference.

## Execution and audit

Run on Host R WSL1 Ubuntu with gated CPU MLX, one BLAS thread per worker, and `nice -n 10`. The completed 1,400-update development trial used seed 11 and four workers across all six arms. It took 208.45 seconds. The sum of the six cell times multiplied by eight seeds and divided by four workers gives an estimated 1,196.61 seconds, within the 15–30 minute target. The largest untrained cell was 38/128 (29.69%). The preregistration and four implementation/test files form a direct child of the pinned base. The result report is the only addition after freeze.

```sh
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-gated-mlx-cache-74c392b3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ROOT=/var/tmp/tmt-w41-d41-i48-swa-vs-alternatives
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w41_swa_alternatives.py \
  --mode held_out --workers 4 --out "$ROOT/held_out.json" \
  --lock "$ROOT/held_out_w41.lock" --freeze "$FREEZE"
/root/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider test/runtime/test_w41_swa_alternatives.py
```

The held-out runner checks raw output, sibling, journal, and lock paths and a clean freeze checkout before taking the single-use lock with `O_EXCL`. It fsyncs each completed cell to the JSONL journal and reloads the rows to derive metrics from counts. It serializes finite JSON, writes and fsyncs an exclusive sibling temporary, publishes by hard link, and syncs the parent directory. The lock and artifacts stay outside the Git worktree. Host R runs only the Wave 41 targeted test file before freeze and after the report commit. Full-suite verification is deferred to a native Linux VPS cross-family audit.
