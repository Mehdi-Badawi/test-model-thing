# Wave 33 D#52 preregistration

The base is `b8aa62913d9533878f69c3dc4103d7a06b22dd34` on `origin/feat/w32b-d52-unsupervised-retention-neural`. Wave 32b retained every K16 target at 0.40 code load and wrote 0 of 73,237 eligible code offers, with 100% recall given a hit. That result used a generator in which every value sits immediately after its key and code distractors omit the definition markers and uppercase key bytes. This follow-up asks whether a unit-weight, label-free writer and reader still retrieve the value when both of those regularities are removed. [Wave 32b report](w32b-d52-unsupervised-retention-neural.md)

## Regimes

All three regimes use code loads 0.00, 0.15, and 0.40, cells K8, K16, revised, and unrevised, and lags 48, 80, and 128. Each seed contributes 64 probes per regime, load, cell, and lag, balanced over the four answers. The queried value is exactly one span before the query byte, outside the 24-byte local window.

- **adjacent.** The frozen Wave 31 generator. The value byte is the immediate successor of the key byte, and the query byte is that same key.
- **nonadjacent_multibyte.** Definitions use one of three raw layouts, chosen per binding: `def {k}={v};`, `set {k}->{v};`, and `def {k} = {v};`. The key is two, three, or four bytes before the value. The query is `get {k}:`. Distractors are the Wave 30 filler and code snippets, which do not contain the uppercase key bytes.
- **nonadjacent_lexical_overlap.** The same bindings and query as the previous regime. Code distractors additionally reuse `=`, `;`, `def`, `set`, `get`, and uppercase identifier bytes.

The queried binding is the last definition before the span distractor. Revised probes first store the old value, then write the latest value at that final position. Unrevised probes query a key that is not one of the four revised keys. Regime A keeps the frozen generator's own placement. Episodes are identical across arms.

## Arms

Both arms share one base model, the frozen Wave 32 training objective, 800 updates, six streams per update, and the 16-slot bank with cosine threshold 0.925 and margin 0.035. Real successors have weight 1. Padding has weight 0. No loss reads a future token. No fit reads definition, provenance, or layout fields.

- **w32b_carried.** The Wave 32b count writer and the Wave 32b learned reader. An offer is addressed by the embedding of the single preceding byte. The calibration teacher selects the newest slot whose preceding byte equals the query byte. The admission cutoff stays 0.25.
- **w33_context_kv.** A Witten-Bell left-context model of orders 1 through 4, with every training count equal to 1, scores each offer by its surprise. Its cutoff is the within-seed training quantile that admits the same 0.12 offer rate used by the base budget. The address and the query are rarity-weighted bags of the four preceding bytes, not a fixed offset. Rarity is the training unigram surprise, with the padding id held at zero. The reader has its own query, key, and value embeddings, a bias-free decoder, a scale, and a null score. Representation learning aligns the query and key bags, copies the stored byte, and predicts the successor from the value bag. Calibration distills the pointer to the newest slot with positive rarity-weighted bag overlap, or to the null slot when no stored context overlaps. The same 32-wide width, every-fourth-batch representation updates, last-48-batch distillation, and Adam rates 0.03 and 0.01 are used for both readers. Parameter counts are the base model's trainable count and the context reader's full parameter count (`base`, `+additional`). The carried reader's count is recorded beside them. The count writer adds no parameters.

Only development seeds `(11, 22, 33)` may be used to inspect this protocol. The cutoff rule above is fixed before held-out execution and is not chosen by probe recall. Held-out seeds are `(33601, 33612, 33623, 33634, 33645, 33656, 33667, 33678)`. A scan of `origin` tips found no integer use of these eight values outside `swarm/`.

## Decisions and disclosure

Contrasts are paired seed differences of `w33_context_kv` minus `w32b_carried`, with eight seeds and seven degrees of freedom. Separate Holm families cover four-choice recall, unrestricted recall, recall given a latest-value hit, and latest-value retention. Each of those families crosses 3 regimes, 3 loads, and 4 cells (36 tests). A fifth family covers the code-write rate at loads 0.15 and 0.40 for each regime (6 tests). An undefined conditional rate in any seed stays in the family with a placeholder raw p-value of 1 and is reported as unavailable.

Holm uses the within-seed mean of equal-sized span cells, and for code writes the within-seed pooled rate. The published disclosure also gives the ratio of summed counts across seeds. Those pooled ratios are not the test statistic.

The adjacent carried arm is described against the Wave 32b practical targets: pooled K16 retention at load 0.40 at least 80%, and pooled code writes at most 1%. Generalization is a positive Holm-adjusted difference at load 0.40 on K16 and revised, for retention, four-choice recall, and recall given a hit, in both broken regimes. Failing those tests is a reported result. The cutoff and the architectures are not revised after the held-out lock is taken.

## Single held-out execution

Run on Host R WSL1 Ubuntu at niceness 10 with four spawned workers. The only accepted `--lock` string is `/var/tmp/tmt-w33-d52-layout-gen/held_out.lock`. Any other `--lock` exits 2 before a model is built. The runner then checks the freeze commit, acquires that lock with `O_EXCL`, appends each seed to `held_out.rows.jsonl` with an fsync, reloads the journal, and publishes `held_out.json` only when the recomputed contrasts match. Publication is a temp file, an fsync, and `os.link`.

```sh
env -i PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:/mnt/c/Program Files/Git/cmd" \
  HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache \
  PYTHONPATH="$PWD/src" WSL_DISTRO_NAME=Ubuntu PYTHONDONTWRITEBYTECODE=1 \
  nice -n 10 /root/tmt-venv-cpu/bin/python scripts/w33_layout_generalization_run.py \
  --mode held_out --workers 4 --freeze "<freeze-commit>" \
  --lock /var/tmp/tmt-w33-d52-layout-gen/held_out.lock
```

The pre-freeze and post-report gated suite is:

```sh
wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'
```

Require more than 391 passes and zero failures or skips. The freeze is the direct child of the base above and contains only the five registered additions. The report is the only later addition. Artifacts stay under `/var/tmp/tmt-w33-d52-layout-gen/`.
