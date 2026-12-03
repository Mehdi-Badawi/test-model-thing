# Wave 35 D#52 preregistration

The base is `87e984bcb43b5740117ff0507807babd89656ea6` on `origin/feat/w34-d52-multiscale-conditional-kv`. Wave 34 kept adjacent K16 retention and rejected code on the adjacent and multi-byte layouts, but both frozen teachers could select an older slot than the newest match on preregistration line 21, and lexical-overlap code writes were 2.09% at load 0.40. This follow-up freezes a newest-match teacher and a witness-gated offer rule before any held-out seed is run. [Wave 34 report](w34-d52-multiscale-conditional-kv.md)

## Regimes

The episode generator, loads, cells, and lags are the Wave 34 generator, unchanged. All three regimes use code loads 0.00, 0.15, and 0.40, cells K8, K16, revised, and unrevised, and lags 48, 80, and 128. Each seed contributes 64 probes per regime, load, cell, and lag, balanced over the four answers. The queried value is exactly one span before the query byte, outside the 24-byte local window.

- **adjacent.** The frozen Wave 31 generator. The value byte is the immediate successor of the key byte, and the query byte is that same key.
- **nonadjacent_multibyte.** Definitions use one of three raw layouts, chosen per binding. The key is two, three, or four bytes before the value. Distractors are the Wave 30 filler and code snippets.
- **nonadjacent_lexical_overlap.** The same bindings and query as the previous regime. Code distractors additionally reuse the layout bytes and uppercase identifier bytes.

Episodes are identical across arms. Training streams remain the Wave 31 adjacent generator. No fit reads definition, provenance, or layout fields, and the cutoff is not chosen by probe recall.

## Arms

All three arms share one base model, the frozen Wave 32 training objective, 800 updates, six streams per update, and the 16-slot bank with cosine threshold 0.925 and margin 0.035. Real successors have weight 1. Padding has weight 0. No loss reads a future token.

- **w32b_carried.** The Wave 32b count writer and the Wave 32b learned reader. An offer is addressed by the embedding of the single preceding byte. The admission cutoff stays 0.25.
- **w33_context_kv.** The Wave 33 Witten-Bell writer and rarity-weighted four-byte reader. The cutoff remains the within-seed training quantile at the frozen 0.12 offer rate.
- **w35_multiscale_kv.** The writer has no learned parameters. For every supported left context of length 1, 2, 3, or 4 (count at least 20), each observed successor adds `p * -log p` with weight equal to its count. A byte's profile is that weighted mean. The cutoff is the midpoint of the largest gap in the distinct training profiles of bytes with at least 20 contributing events. An occurrence scores 1 only when its type is on the high side of that gap and at least one of the four bytes strictly before it is a witness. A witness is a byte that immediately precedes a high-side type at least 20 times in the training streams. Every other occurrence scores 0. The bank cutoff on this arm is 0.5, so tied offers do not evict each other by rank. A full bank changes only by address overwrite. The address is the concatenation of the normalized preceding-byte embedding and the normalized rarity-weighted bag of the four bytes strictly before the offer, then normalized again. Rarity is the training unigram surprise, with the padding id held at zero. Overlap used to choose a slot is the same bag with rarity zeroed outside the witness set, so shared glue bytes do not count as a match. The bag teacher is the newest live slot with positive witness-gated overlap. The identity teacher is the newest live slot whose preceding byte equals the query byte, and otherwise that bag teacher. Slot indexes are signed before any subtraction. Among slots the teacher would select, attention ranks by position with a margin larger than the clipped cosine scale, so an older slot cannot win on overlap. The reader uses the same query, key, value, decoder, scale, and null score as the other two readers, so its parameter count matches both. Calibration distills both teachers on every offer. The same 32-wide width, every-fourth-batch representation updates, last-48-batch distillation, and Adam rates 0.03 and 0.01 are used for every reader.

Development seeds `(11, 22, 33)` were the only seeds used to inspect this rule. On those seeds the witness set is the 26 training key bytes and four value types are admitted. The lexical-overlap code positions that receive score 1, over code positions outside the causal window, are 93/13290, 99/13572, and 117/13639 at load 0.15, and 231/29864, 236/29518, and 225/30011 at load 0.40. Every one of those six rates is below 1%. Adjacent and multi-byte code positions score 0. Held-out seeds are `(521001, 521012, 521023, 521034, 521045, 521056, 521067, 521078)`. The architectures and the witness rule are fixed before the held-out lock is taken.

## Decisions and disclosure

Contrasts are paired seed differences of `w35_multiscale_kv` minus each baseline, with eight seeds and seven degrees of freedom. Separate Holm families cover four-choice recall, unrestricted recall, recall given a latest-value hit, and latest-value retention. Each of those families crosses 3 regimes, 3 loads, 4 cells, and 2 baselines (72 tests). A fifth family covers the code-write rate at loads 0.15 and 0.40 for each regime and baseline (12 tests). An undefined conditional rate in any seed stays in the family with a placeholder raw p-value of 1, which ranks last, and the published row is reported as unavailable.

Holm uses the within-seed mean of equal-sized span cells, and for code writes the within-seed pooled rate. The published disclosure also gives the ratio of summed counts across seeds. Those pooled ratios are not the test statistic.

Practical targets at load 0.40, pooled across seeds, are K16 retention at least 80% and code writes at most 1%. The carried arm is described against those targets on the adjacent regime. The multi-scale arm is described against the same targets on every regime. Generalization at load 0.40 is a positive Holm-adjusted difference on K16 and revised, for retention, four-choice recall, and recall given a hit, against each baseline, in every regime. Failing a target or a test is a reported result. Nothing is revised after the held-out lock is taken.

## Single held-out execution

Run on Host R WSL1 Ubuntu at niceness 10 with four spawned workers. The only accepted `--lock` string is `/var/tmp/tmt-w35-d52-multiscale-fix/held_out_w35_d52_multiscale_fix.lock`. `resolve_pinned_lock` returns that path and the runner uses the returned path. Any other `--lock`, a `..` segment, a symlink, or a canonical path that cannot be resolved because it is a cyclic symlink (`RuntimeError` or `OSError` with `ELOOP`), exits 2 before a model is built. An `--out` path equal to, inside, or containing the lock, including through a dangling symlink, exits 2 before the lock is acquired. `seeds` and `cell_pairs` must be an exact `list` or `tuple`, not a subclass, and are snapshotted once before the lock. `run_benchmark(mode='held_out')` repeats the lock check and refuses any hyperparameter or grid other than the frozen 800 updates, six streams, and 64 probes per span. Publication and the journal reject non-finite floats (`allow_nan=False`). The runner checks the freeze commit, acquires the lock with `O_EXCL`, appends each seed to `held_out.rows.jsonl` with an fsync, reloads the journal, sorts it by seed, and publishes `held_out.json` only when the recomputed contrasts match. Publication writes a temp file, fsyncs, and renames it into place. `--publish-from-journal` requires every bank and reader metric key and exits 2 when one is missing.

```sh
env -i PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:/mnt/c/Program Files/Git/cmd" \
  HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache \
  PYTHONPATH="$PWD/src" WSL_DISTRO_NAME=Ubuntu PYTHONDONTWRITEBYTECODE=1 \
  nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w35_d52_multiscale_fix.py \
  --mode held_out --workers 4 --freeze "<freeze-commit>" \
  --lock /var/tmp/tmt-w35-d52-multiscale-fix/held_out_w35_d52_multiscale_fix.lock
```

The pre-freeze and post-report gated suite is:

```sh
wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'
```

Require zero failures and zero skips. The freeze is the direct child of the base above and contains only the five registered additions. The report is the only later addition. Artifacts stay under `/var/tmp/tmt-w35-d52-multiscale-fix/`.
