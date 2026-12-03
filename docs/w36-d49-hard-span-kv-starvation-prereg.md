# Wave 36 preregistration · D#49 × D#52 hard-span recall

Wave 36 increases Wave 25's paired sample from five to eight seeds and adds a matched-budget SalienceKVSWABlock arm. The benchmark uses the unchanged Wave 25 episode generator, task defaults, and learning schedule. The base is `a1f64693db246e938c40bcdb194236f4fc7c889d` on `origin/mehdi/research-showcase`.

## Design

| Arm | Block stack | GDN mix |
|---|---|---:|
| `tmt0` | TMT0 | — |
| `gdn@0.5` | Gated DeltaNet | 0.5 |
| `gdn@1.0` | Gated DeltaNet | 1.0 |
| `gdn@0.5+cms` | Gated DeltaNet with CMS-FFN | 0.5 |
| `gdn@0.5+smt` | Gated DeltaNet with Self-Modifying Titans | 0.5 |
| `gdn@0.5+salience_kv` | Gated DeltaNet followed by SalienceKVSWABlock | 0.5 |

Each arm uses the width nearest to the parameter count of GDN at width 40. The maximum spread is `(max − min) / min ≤ 2.0%`. GDN uses two heads at rank 8, SMT rank 8, CMS rank 4, and recurrent spread 256. The Wave 29 learned salience bank uses a 24-token window, 16 retained slots, and two attention heads of width 8.

There are eight keys and eight values, giving 12.5% uniform-guess chance. Each 106-token sequence includes an older same-key binding, the current binding, and a query separated from the current binding by 32, 64, or 96 tokens. The binding distractor density is 0.125. Training samples spans uniformly and uses 1,000 answer-only full BPTT AdamW updates at batch 32, for 3,392,000 input tokens per cell. The schedule uses learning rate 0.003, 40 warmup updates, cosine decay to 10%, gradient clipping at 1.0, and weight decay 0.01. Evaluation draws 192 fresh episodes per seed and span on a stream shared across arms. Argmax is over all 257 output IDs, so predictions outside the eight answer tokens count as misses.

Dev uses seeds `(11, 22, 33)` only. The frozen held-out schedule is seed-major in the table's arm order and uses `(735001, 735012, 735023, 735034, 735045, 735056, 735067, 735078)`. A cohort mean between 50% and 82% on the GDN 1.0 anchor is the planned calibration target. Report individual seed results, near-floor optimization, and any ceiling effects regardless of whether that target holds in held-out.

## Readouts and tests

- **Live recall** is reported per span and as the unweighted mean of the three spans.
- **Selective Titans reset** zeros the SMT matrix and surprise momentum immediately before the query, preserving GDN state. Recompute the query's normal write and read from those zeroed Titans states. The other five arms have no Titans fields, so the selective reset is the identity and their gap and Titans read norms are zero by construction.
- **All-state reset** gives the model only the query token from zero state. It is the Wave 25 comparison and clears GDN, CMS, Titans, TMT0, and the salience cache where present. The reliance gaps are live minus the respective reset recall.
- **Norms** are mean query-time L2 norms of the GDN residual before the FFN (TMT0's block contribution for TMT0) and the projected SMT read. CMS and salience contributions are excluded from the Titans norm.
- **BPB** is raw next-byte cross-entropy in bits per scored byte, with fresh state per document and no stop target. Per seed, score eight six-sentence documents each from the existing synthetic `eval` prose and shifted `shift` prose generators using independent streams shared across arms. Both are out of distribution for the answer-only hard-span training.

The seven two-sided paired contrasts below are tested separately for mean live recall and mean all-state reliance gap. Direction is first arm minus second.

1. `gdn@1.0` vs `tmt0`
2. `gdn@1.0` vs `gdn@0.5`
3. `gdn@0.5+cms` vs `gdn@0.5`
4. `gdn@0.5+smt` vs `gdn@0.5`
5. `gdn@0.5+smt` vs `gdn@0.5+cms`
6. `gdn@0.5+salience_kv` vs `gdn@0.5`
7. `gdn@0.5+salience_kv` vs `gdn@0.5+smt`

The selective Titans gap is the within-SMT paired live-minus-reset test in a separate one-comparison family. Compute Student-*t* tests on the eight seed-level differences with `df = 7`, report ordinary two-sided 95% paired intervals and Holm–Bonferroni adjusted *p* values within each family, and judge rejection at adjusted `p ≤ 0.05`. Span breakdowns, BPB, and norms are descriptive. A smaller recall with stronger local recurrence supports the starvation prediction for that contrast. An inconclusive interval permits effects of either sign. The six arms compare SalienceKV and SMT as alternatives at GDN mix 0.5. A factorial interaction estimate would require a joint arm. Width matching and fixed mix are part of the intervention, and individual episode counts do not increase inferential sample size.

## Dev calibration receipt

The three-seed mean for the GDN 1.0 anchor was 71.76%. Measured parameter spread was 1.905%. The Wave 25 training budget and task settings were retained.

| Arm | Width | Parameters | Live seed 11 | Live seed 22 | Live seed 33 |
|---|---:|---:|---:|---:|---:|
| `tmt0` | 44 | 24941 | 18.23% | 20.83% | 17.01% |
| `gdn@0.5` | 40 | 25221 | 63.89% | 59.38% | 74.83% |
| `gdn@1.0` | 40 | 25221 | 74.83% | 59.38% | 81.08% |
| `gdn@0.5+cms` | 38 | 24929 | 69.62% | 61.28% | 41.32% |
| `gdn@0.5+smt` | 38 | 25231 | 54.51% | 34.20% | 50.35% |
| `gdn@0.5+salience_kv` | 34 | 25404 | 14.76% | 55.56% | 50.87% |

## Freeze and execution

The freeze commit contains this preregistration, the Wave 36 runtime, launcher, and tests. Run the targeted tests before opening the lock. On Host R WSL1, use the gated compiler and CPU MLX venv. Execute from a clean Git archive of the freeze commit and record its SHA in the output and lock.

```sh
env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" \
  /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider test/runtime/test_w36_d49_hard_span_kv_starvation.py
env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" \
  nice -n 10 /root/tmt-venv-cpu/bin/python -u scripts/run_w36_d49_hard_span_kv_starvation.py \
  held_out /var/tmp/tmt-w36-d49-kv-starvation/held_out.json --workers 4 --freeze-sha "$freeze_sha"
```

The canonical lock is `/var/tmp/tmt-w36-d49-kv-starvation/held_out_w36_d49_kv_starvation.lock`. The attempt is consumed as soon as the launcher creates the lock with `O_EXCL`, including after worker failure. The runner publishes strict finite JSON through a same-directory temporary file and atomic rename. Record SHA-256 sums of the frozen files with LF line endings and the raw artifact bytes. Keep artifacts under `/var/tmp` on Host R.
