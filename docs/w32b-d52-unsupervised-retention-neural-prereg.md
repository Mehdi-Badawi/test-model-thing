# Wave 32b D#52 preregistration

The base is `ff30e96f589de2c71cc7cba4c8ebdd53b84ebe55` on `origin/feat/w32-d52-unsupervised-reader-alignment`. Wave 32 retained the target in 47.72% of K16 probes at 0.40 code load and wrote 4.24% of eligible code offers. The aligned reader recovered every retained target. The W32 Neural reader averaged 24.35% four-choice recall in K16 and 24.93% in revised. This follow-up tests whether a raw-transition admission rule improves retention and whether a learned readout recovers retained values across query contexts. [Wave 32 report](w32-d52-unsupervised-reader-alignment.md)

## Writers and readers

- **W32 Neural** and **W32 Aligned** repeat the frozen Wave 32 fit for each seed. The 800 updates use six raw streams per batch, learning rate 0.008, hard write-budget target 0.12 and weight 4.0, cache-loss weight 0.5, cutoff 0, cosine overwrite threshold 0.925, and uniqueness margin 0.035. Admission is relaxed for the first fifth of updates and every fourth update thereafter. The Wave 32 aligned arm supplies a same-reader comparison across the two banks.
- **Learned** and **Aligned** share the Wave 32b bank. Each fit counts raw successors given their preceding one, two, or three bytes from the same 800 curriculum batches. Each count has unit weight. For an offered byte, take the longest context with at least 20 observations and estimate its probability `p` under that context and `q` under the immediate predecessor. Score the offer as `min(p,q) * -log(p) * overlap * support/(support+20)`, where the overlap sums per-byte minima of the two context distributions. An unseen successor or missing context yields a zero score. This rewards observations that are uncertain locally and plausibly useful when retrieved by their predecessor. Use cutoff 0.25, cosine overwrite threshold 0.925, and uniqueness margin 0.035. As in Wave 32, positions leave a 24-byte window before being offered to the 16-slot bank. The writer addresses each slot with the learned normalized key embedding of the offer's predecessor. Repeated addresses pass through the inherited unique-match overwrite rule.
- **Learned** uses independently initialized 32-wide query, key, and value embeddings and a learned linear value decoder. Every fourth curriculum batch trains normalized query-to-key alignment on its observed predecessor IDs and reconstructs its observed successors through the value head. Both terms have weight 1 per real successor and use Adam at 0.03. Calibration uses the final 48 curriculum batches and Adam at 0.01, with the key embedding fixed. Each real successor has weight 1 in the pointer cross-entropy. Its raw-prefix teacher selects the newest slot with an identical predecessor byte, or a null slot if none matches. At inference, query-key cosine scores and a fixed relative lag tie-break, `-log1p(lag)/2`, determine the softmax over valid slots and the learned null score. The reader mixes each slot's learned vocabulary distribution and the W32 Neural distribution for the null slot. The learned copy distribution uses dot products and a learned value decoder. Raw-byte equality is used by the calibration teacher and aligned controls.
- **Aligned** runs the frozen Wave 32 alignment rule on the Wave 32b trace. It uses the same W32 Neural fallback as Learned and copies the newest raw-byte match with mixture mass 0.90.

The new writer is a fitted count model. Its context lookup uses the prefix ending at the offer. Its fitted table and the reader's parameters are seed-specific and frozen before probing that seed. Wave 32 and Wave 32b next-byte objectives give each real successor unit weight and right padding zero weight. Wave 32 bank-budget masking excludes padding and offers that never leave the local window. Wave 32b's support factor estimates reliability from training counts. Reader lag is relative to the current prediction and is never a weight on the successor loss. Neural modules use no grammar-specific byte values, and model paths receive only raw bytes and causal features. The evaluator accesses answer sets, definitions, and code provenance after predictions and traces are available.

## Development and freeze

Only `(11, 22, 33)` are used to fit and evaluate development variants. The cutoff was placed above the observed upper tail for code offers and below the main cluster of definition-value offers in a development-only three-byte context score audit. The scoring instrumentation used provenance only for summaries after computing the scores. The 80-update, 16-probe-per-span smoke at 0.40 reached 98.61% K16 retention, 0.44% code writes, and 99.31% K16 learned recall. The full 800-update, 64-probe-per-span development grid reached 100.00% K16 retention and 96.18% revised retention at 0.40, with 0 of 73,237 eligible code offers written. Learned and Aligned both returned 100.00% K16 and 96.18% revised four-choice recall, with 100.00% given-hit recall in both cells.

The held-out allocation is `(33501, 33512, 33523, 33534, 33545, 33556, 33567, 33578)`. Before the freeze, the initial `git grep -I -n -E` scan of 107 fetched `origin` branch tips found no matches using digit boundaries around the eight decimal literals. A repeat after fetching found five references to this planned allocation across the discussion, handoff, scoreboard, and swarm board on `origin/swarm/ops` at `b6c317220b8ed0cfe01825d52a897e48897695dc`. A `git log --remotes=origin -G` scan with the same pattern found that one operational commit. Both scans returned no matches outside `swarm/`. The repository showed no evidence of earlier training or evaluation with these seeds.

Run the pre-freeze and post-report gated suite on Host R WSL1 Ubuntu:

```sh
wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'
```

Require more than 378 passes, zero failures or skips, and a measured future-token delta of exactly 0.0 for all readers with unchanged bank traces. Require the annotation force-failure and scoring-invariance tests. The freeze is the direct child of the specified base, with only the five registered additions. The runner verifies the clean checkout against the committed LF bytes and records their SHA-256 hashes. Push the freeze to the designated `origin` branch before executing the held-out grid. The report is the only addition after the freeze.

## Held-out measures and decisions

Use the frozen Wave 32 grid of code ratios 0.00, 0.15, and 0.40, cells K8, K16, revised, and unrevised, and lags 48, 80, and 128. Each seed contributes 64 probes per cell, lag, and load, balanced over the four answers. Hold episodes identical across arms. Record four-choice and unrestricted recall, correct counts among hits and misses, obsolete predictions, latest and old-value retention, code and definition offers and writes, and definitions displaced by code offers.

Use paired seed differences with eight seeds and seven degrees of freedom. Average equally sized span cells for recall and retention. For conditional recall, divide a seed's correct retained predictions by its total retained probes across spans within each bank and cell. Report pooled counts alongside seed analyses. Learned and Aligned condition on the same bank hits. Learned versus W32 Neural may condition on different hits when banks differ.

- Correct two-sided differences with Holm step-down in separate 24-test families for four-choice recall, unrestricted recall, and recall given a latest-value hit. Each family crosses the 12 load-cell combinations with Learned minus W32 Neural and Learned minus Aligned. Report unadjusted 95% paired t intervals.
- The 14-test bank family comprises Wave 32b minus Wave 32 retention in each load-cell combination plus the improvement in code-write rate, Wave 32 minus Wave 32b, pooled within each seed at 0.15 and 0.40.
- Test one-sided noninferiority at a margin of 2 percentage points in a separate four-test Holm family for Learned minus Aligned four-choice recall and conditional recall in K16 and revised at 0.40. Declare noninferiority if the Holm-adjusted one-sided p-value is below 0.05. When paired variation is exactly zero, use the limiting p-value of 0 if the difference exceeds the margin boundary and 1 otherwise. For an undefined conditional metric in any seed, report the comparison as unavailable and use p = 1 for the remaining tests' multiplicity.

The primary bank targets are greater than 80% pooled K16 retention and less than 1% pooled code writes at 0.40. Report whether each target is met and whether the corresponding paired improvement has positive sign and adjusted p below 0.05. The primary reader decision requires a positive adjusted-significant gain over W32 Neural and noninferiority to Aligned for both primary cells and both four-choice and conditional recall. Also report unrestricted recall and the full three-load grid.

## Single held-out execution

Run on Host R WSL1 Ubuntu at niceness 10 with four spawned workers:

```sh
env -i PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:/mnt/c/Program Files/Git/cmd" \
  HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache \
  PYTHONPATH="$PWD/src" WSL_DISTRO_NAME=Ubuntu PYTHONDONTWRITEBYTECODE=1 \
  nice -n 10 /root/tmt-venv-cpu/bin/python scripts/w32b_retention_neural_run.py \
  --mode held_out --workers 4 --freeze "<freeze-commit>"
```

The runner acquires permanent `O_EXCL` lock `/var/tmp/tmt-w32b-d52-retention-neural/held_out.lock` before dispatch and fsyncs every completed seed row to `held_out.rows.jsonl`. Each held-out worker checks the owning runner PID, seeds, and freeze against the canonical lock before its fit. The runner publishes `held_out.json` via `os.link` only after all eight rows and their inference are complete. The lock persists after success or failure. Check the lock, raw journal, final JSON, seed allocation, and frozen LF SHA-256 hashes before reporting. Keep execution artifacts outside the repository.
