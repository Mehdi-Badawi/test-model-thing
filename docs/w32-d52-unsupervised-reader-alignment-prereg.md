# Wave 32 D#52 label-free reader alignment preregistration

Base `e5a3a6371fa072ce1749911d4a48530430d44adb` on `origin/feat/w31-d52-unsupervised-code-distractors`. Wave 31 established sparse admission under code load but its pooled recall conditional on target retention at code ratio 0.40 was 28.76% for K16 and 25.87% for revised keys. The reported VPS audit M1 flagged the end-weighted loss. This experiment uses a uniformly trained bank and pairs both readers on every prediction from that bank.

## Inputs and readers

Both readers share one Wave 31 sparse-overwrite fit per seed. The frozen settings are 800 updates, six raw streams per batch, learning rate 0.008, hard write-budget target 0.12 and weight 4.0, cache-loss weight 0.5, cutoff 0, cosine overwrite threshold 0.925, and uniqueness margin 0.035. We use the Wave 31 curriculum and unaligned initialization, with relaxed admission for the first fifth of updates and every fourth update thereafter. Each fit has the same 24-byte window, 16 old-token slots, three trunk blocks, and four attention heads of width eight.

- **Neural** uses the inherited sparse-bank attention and next-byte decoder.
- **Aligned** uses that same neural distribution and the same live slots. It matches the current observed byte to the observed byte immediately preceding each retained value. When multiple candidates share that byte, it selects the most recently written position. It assigns 0.90 mixture mass to a point distribution on the selected successor byte and 0.10 to the neural distribution. If no live slot matches, it returns the neural distribution. All raw bytes are eligible as queries, keys, and values. This parameter-free reader is applied at inference.

The writer sees only the inherited causal states and their derived signals. The reader sees the raw prefix and the causal bank trace. The next-byte loss and raw lagged-cache loss give each real successor weight 1.0, with zero weight for right padding. Cache recency depends on the distance between a past offer and a prediction. The cache adds a constant likelihood contribution when no earlier predecessor matches. The inherited write-budget regularizer averages valid offers. No definition, address, code/prose, or token-role annotation enters these paths. No stream length, distance to the stream end, byte-frequency weight, answer set, or punctuation-specific condition enters the reader. The inherited generator places probe continuations at the end of each episode. This determines the evaluation prefix boundary and the training data distribution. Scoring starts once both logits and the shared bank trace are available.

## Development and freeze

Only seeds `(11, 22, 33)` are used for development, including the 120-update smoke grid with 16 probes per span and the 800-update grid with 64 probes per span. The final held-out seeds are `(33301, 33312, 33323, 33334, 33345, 33356, 33367, 33378)`. Before freezing, we fetched `origin` and searched all 105 remote branch tips with `git grep -I -n -E` using digit boundaries around the eight seed literals. The initial scan returned no matches. The final scan found four references to the planned `33301..33378` allocation for this run in `origin/swarm/ops` at `30e07f299b5fbebadf7ee8ae69f6a9fa48225ad0`. Those were in the discussion, handoff, scoreboard, and board. The final scan and a supplemental `git log --remotes=origin -G` both found zero matches outside `swarm/`. The fetched repository showed no evidence of prior training or evaluation with these seeds.

At 0.40 load, the full-budget development grid yielded neural versus aligned recall of 25.69% versus 61.63% for K16 and 23.26% versus 81.25% for revised keys. Aligned conditional recall was 100% in both cells. Retention was 48.78% and 76.04%, respectively, with 4.14% code writes across all cells. The shorter smoke grid reached 72.92% and 83.33% aligned recall, with 1.82% code writes. We retain the parent training budget and all writer settings to measure a reader-only contrast under the full training protocol.

Run the full pre-freeze and post-report suites on Host R WSL1 Ubuntu with the same compiler wrapper and MLX cache:

```sh
wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'
```

Require more than 368 passes with zero failures and skips, exactly 0.0 prefix-logit changes when future tokens change, and at most 2% parameter spread. Both readers use the same weights. The runner verifies that the direct child of the stated base contains exactly the registered additions, the checkout is clean, and the caller supplies that freeze commit. It records the freeze hash and SHA-256 of each file with LF line endings. The only post-freeze tracked addition is the results document. Compare the frozen source, tests, scripts, and preregistration to the final revision byte for byte.

## Held-out grid and inference

The grid uses code-fragment probabilities 0, 0.15, and 0.40, four cells (K8, K16, revised, and unrevised), and target lags 48, 80, and 128. Each seed contributes 64 probes per cell, lag, and load, balanced over the four answers. Probe layouts and filler random draws follow Wave 31. Score four-choice recall, unrestricted recall, recall conditional on a bank hit or miss, and obsolete predictions in the revised cell. Record shared latest-value retention, old-value retention, eligible code/definition offers, writes, and definitions displaced by code.

The unit of inference is the seed. For each outcome, take the aligned-minus-neural paired difference per seed. The three outcome families are four-choice recall, unrestricted recall, and recall conditional on latest-value retention. Each has 12 comparisons across loads and cells. Average ordinary recall across the three equally sized span cells. For conditional recall, divide each seed's correct hits by all its latest-value hits across spans for the cell. Report two-sided paired t tests with eight seeds and seven degrees of freedom, unadjusted 95% paired intervals, and monotone step-down Holm-adjusted p-values within each outcome. If any seed has zero hits, the conditional comparison is unestimable and takes a p-value of 1 for the purpose of correcting the remaining tests. Report those comparisons as unavailable. Also report pooled counts and bank rates descriptively. Historical Wave 31 rates are context from a different held-out set and training objective.

The primary contrasts are K16 and revised recall at 0.40. Record whether both conditional gains and both overall gains have Holm-adjusted p below 0.05. At each nonzero load, record whether the aligned reader reaches 90% pooled conditional and 90% overall four-choice recall on both K16 and revised, with at most 1% pooled code writes. Report the individual criteria as well as their conjunction.

## Single held-out execution

Use the clean library environment above, add the Windows Git path for the Windows-created worktree, and expose the WSL distro name. Run at niceness 10 with four spawned workers:

```sh
env -i PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:/mnt/c/Program Files/Git/cmd" \
  HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache \
  PYTHONPATH="$PWD/src" WSL_DISTRO_NAME=Ubuntu \
  nice -n 10 /root/tmt-venv-cpu/bin/python scripts/w32_reader_alignment_run.py \
  --mode held_out --workers 4 --freeze "<freeze-commit>"
```

The runner acquires the permanent `O_EXCL` lock at `/var/tmp/tmt-w32-d52-reader-align/held_out.lock` before dispatching any held-out seed. It fsyncs each completed paired seed row to `held_out.rows.jsonl` and atomically publishes `held_out.json` after all eight complete. The lock persists after success or failure. Check the journal, JSON, locked seeds, and recorded freeze before publishing the report. Keep the artifacts outside the repository.
