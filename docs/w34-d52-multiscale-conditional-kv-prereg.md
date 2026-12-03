# Wave 34 D#52 preregistration

The base is `71e932be2ccb17add58fd5bf98f84c01c4d2fcef` on `origin/feat/w33-d52-nonadjacent-layout-generalization`. Wave 33's context arm read a retained value at 98.2–99.4% once the slot was filled, and it retained none of the 1,536 adjacent K16 probes at load 0.40. Its writer kept the top 12% of Witten-Bell surprise, above about 2.97 nats. That band admits rare code bytes and rejects the recurring lower-cardinality value bytes whose one-byte surprise is near `ln 4`. This follow-up asks whether a label-free branch-cluster writer and a two-scale reader can keep both the adjacent solution and the non-adjacent one. [Wave 33 report](w33-d52-nonadjacent-layout-generalization.md)

## Regimes

The episode generator, loads, cells, and lags are the Wave 33 generator, unchanged. All three regimes use code loads 0.00, 0.15, and 0.40, cells K8, K16, revised, and unrevised, and lags 48, 80, and 128. Each seed contributes 64 probes per regime, load, cell, and lag, balanced over the four answers. The queried value is exactly one span before the query byte, outside the 24-byte local window.

- **adjacent.** The frozen Wave 31 generator. The value byte is the immediate successor of the key byte, and the query byte is that same key.
- **nonadjacent_multibyte.** Definitions use one of three raw layouts, chosen per binding. The key is two, three, or four bytes before the value. Distractors are the Wave 30 filler and code snippets.
- **nonadjacent_lexical_overlap.** The same bindings and query as the previous regime. Code distractors additionally reuse the layout bytes and uppercase identifier bytes.

Episodes are identical across arms. Training streams remain the Wave 31 adjacent generator. No fit reads definition, provenance, or layout fields, and the cutoff is not chosen by probe recall.

## Arms

All three arms share one base model, the frozen Wave 32 training objective, 800 updates, six streams per update, and the 16-slot bank with cosine threshold 0.925 and margin 0.035. Real successors have weight 1. Padding has weight 0. No loss reads a future token.

- **w32b_carried.** The Wave 32b count writer and the Wave 32b learned reader. An offer is addressed by the embedding of the single preceding byte. The admission cutoff stays 0.25.
- **w33_context_kv.** The Wave 33 Witten-Bell writer and rarity-weighted four-byte reader. The cutoff remains the within-seed training quantile at the frozen 0.12 offer rate.
- **w34_multiscale_kv.** The writer has no learned parameters. For every supported left context of length 1, 2, 3, or 4 (count at least 20, the carried writer's support floor), each observed successor adds `p * -log p` with weight equal to its count. A byte's profile is that weighted mean. Deterministic continuations and rare spikes contribute nothing, so they sink toward the bottom of the profile list. The cutoff is the midpoint of the largest gap in the distinct training profiles of bytes with at least 20 contributing events. Bytes on the high side of the gap receive one tied score of 1. Bytes below it score 0. The bank cutoff on this arm is 0.5, so tied offers do not evict each other by rank. A full bank changes only by address overwrite. The address is the concatenation of the normalized preceding-byte embedding and the normalized rarity-weighted bag of the four bytes strictly before the offer, then normalized again. Rarity is the training unigram surprise, with the padding id held at zero. The reader uses the same query, key, value, decoder, scale, and null score as the other two readers, so its parameter count matches both (`base`, `+additional`, with the carried and context counts recorded beside them). Attention uses the one-byte cosine when the slot's preceding byte equals the query byte, and the four-byte bag cosine otherwise. Representation learning copies the carried identity loss and the context bag loss. Calibration distills both teachers on every offer. The bag teacher is the newest slot with positive rarity-weighted overlap. The identity teacher prefers the newest slot whose preceding byte equals the query byte and otherwise uses that bag teacher. Each teacher is paired with the attention branch that implements it. The same 32-wide width, every-fourth-batch representation updates, last-48-batch distillation, and Adam rates 0.03 and 0.01 are used for every reader.

Only development seeds `(11, 22, 33)` may be used to inspect this protocol. Held-out seeds are `(41501, 41512, 41523, 41534, 41545, 41556, 41567, 41578)`. The architectures and the gap rule are fixed before the held-out lock is taken.

## Decisions and disclosure

Contrasts are paired seed differences of `w34_multiscale_kv` minus each baseline, with eight seeds and seven degrees of freedom. Separate Holm families cover four-choice recall, unrestricted recall, recall given a latest-value hit, and latest-value retention. Each of those families crosses 3 regimes, 3 loads, 4 cells, and 2 baselines (72 tests). A fifth family covers the code-write rate at loads 0.15 and 0.40 for each regime and baseline (12 tests). An undefined conditional rate in any seed stays in the family with a placeholder raw p-value of 1, which ranks last, and the published row is reported as unavailable.

Holm uses the within-seed mean of equal-sized span cells, and for code writes the within-seed pooled rate. The published disclosure also gives the ratio of summed counts across seeds. Those pooled ratios are not the test statistic.

Practical targets at load 0.40, pooled across seeds, are K16 retention at least 80% and code writes at most 1%. The carried arm is described against those targets on the adjacent regime. The multi-scale arm is described against the same targets on every regime. Generalization at load 0.40 is a positive Holm-adjusted difference on K16 and revised, for retention, four-choice recall, and recall given a hit, against each baseline, in every regime. Failing a target or a test is a reported result. Nothing is revised after the held-out lock is taken.

## Single held-out execution

Run on Host R WSL1 Ubuntu at niceness 10 with four spawned workers. The only accepted `--lock` string is `/var/tmp/tmt-w34-d52-multiscale-kv/held_out.lock`. Any other `--lock`, and a canonical path that cannot be resolved because it is a cyclic symlink (`RuntimeError` or `OSError`), exits 2 before a model is built. `run_benchmark(mode='held_out')` repeats that lock check and refuses any hyperparameter or grid other than the frozen 800 updates, six streams, and 64 probes per span. The runner then checks the freeze commit, acquires the lock with `O_EXCL`, appends each seed to `held_out.rows.jsonl` with an fsync, reloads the journal, sorts it by seed, and publishes `held_out.json` only when the recomputed contrasts match. Publication is a temp file, an fsync, and `os.link`, with `allow_nan=False`.

```sh
env -i PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:/mnt/c/Program Files/Git/cmd" \
  HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache \
  PYTHONPATH="$PWD/src" WSL_DISTRO_NAME=Ubuntu PYTHONDONTWRITEBYTECODE=1 \
  nice -n 10 /root/tmt-venv-cpu/bin/python scripts/w34_multiscale_layout_run.py \
  --mode held_out --workers 4 --freeze "<freeze-commit>" \
  --lock /var/tmp/tmt-w34-d52-multiscale-kv/held_out.lock
```

The pre-freeze and post-report gated suite is:

```sh
wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'
```

Require more than 403 passes and zero failures or skips. The freeze is the direct child of the base above and contains only the five registered additions. The report is the only later addition. Artifacts stay under `/var/tmp/tmt-w34-d52-multiscale-kv/`.
