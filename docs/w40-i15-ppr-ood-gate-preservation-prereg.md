# Wave 40 I#15 × D#52 preregistration

The base is `a1f64693db246e938c40bcdb194236f4fc7c889d` on `origin/mehdi/research-showcase`. Development and calibration are restricted to `DEV_SEEDS = (11, 22, 33)`. Held-out evaluation uses exactly these eight seeds and no others:

`HELDOUT_SEEDS = (8913001, 8913012, 8913023, 8913034, 8913045, 8913056, 8913067, 8913078)`

Search the base history for those integers before freezing. The held-out runner accepts only the direct freeze commit and a clean checkout. `n = 8` and `df = 7`.

## Data

Each episode samples a fresh four-path byte graph and four candidate targets. A one-hop query asks for a direct edge. A two-hop query asks for the target reached through a bridge. Revised graphs present four stale targets and then four replacements for the same keys. Fact order is shuffled inside each phase. Entity bytes are `128:144`, bridges `144:160`, targets `160:176`, and relations `176:184`. Decoys use the same triple layout and the target vocabulary, with keys that are not on the queried path. The newest required edge ends exactly 48, 80, or 128 bytes before the final query byte, beyond the 24-byte local window. The query's third byte is the raw marker `184` for one hop and relation 2 for two hops. The model sees bytes only. The four-way choice restriction is applied to the logits after the forward pass and is shared by every arm.

`LAGS = (48, 80, 128)`. `CELLS` is the Cartesian product of hops `(1, 2)`, revision `(False, True)`, and those lags, in that order. `PROBES = 16` per cell, so each seed has 192 probes. Choice indices are balanced, four of each target slot. Evaluation graphs use `Random(f'w40/eval/{seed}')`. Training graphs use `Random(f'w40/train/{seed}')`, restarted for every arm so all four arms see the same episodes and the same calibration sentence on each update.

Training-calibration prose and held-out OOD prose are disjoint byte strings. Neither pool contains a duplicate, and no sentence of one pool is a substring of a sentence of the other. Every arm receives the calibration sentences as next-token loss. Only `gdn_ppr_prose_cal` adds gate penalties on those sentences.

Training-calibration pool:

```text
The porter stacked the crates and tied the canvas over them.
After breakfast, the sailors mended a torn gray sail.
A quiet lane ran from the mill to the wooden footbridge.
By noon the gardener cut the hedge and rinsed the shears.
He weighed the flour once, then poured it into the tin.
The night clerk slid the ledger under the brass lamp.
```

Held-out OOD prose, never used for a parameter update:

```text
A comet sheds dust that sunlight pushes into a faint tail.
Deep ocean trenches stay cold under several miles of water.
The seismograph traced a sharp wave from a distant fault.
A coral colony grows slowly by depositing calcium minerals.
In the tundra, lichen covers rocks through the short summer.
An altimeter reports height from changes in air pressure.
Beyond the dune, quartz grains bounce along the dry ground.
Solar flares disturb radio signals on the sunlit hemisphere.
```

OOD BPB is the summed next-token NLL divided by the total OOD byte count and `ln 2`. Each sentence is scored causally from a leading newline sentinel, so the position count equals the byte count. Report that derived BPB. A stored `bpb` field is only a checksum.

## Models

`DIM = 24`, `RANK = 4`, vocabulary `257`, GDN spread `4096`. The active residual MLP widths are `WIDTHS = (128, 100, 100, 100)` for `gdn_base`, `gdn_ppr_unreg`, `gdn_ppr_prose_cal`, and `gdn_ppr_entropy_gated`. The registered trainable counts are `PARAM_COUNTS = (21619, 21623, 21623, 21597)`. Spread is `(max - min) / min`, and it must be at most 2%. Counts are snapshotted from a plain list or tuple before they are checked.

All PPR arms read three-byte hidden spans with learned source, relation, destination, and value maps. Both transitions exclude the most recent 24 positions and the first two positions. Content scores are multiplied by `SCORE_SCALE = 6.0` and then shifted by `exp(recency) * index / RECENCY_DIVISOR` with `RECENCY_DIVISOR = 64.0`. The one-step distribution is the masked softmax of the source-and-relation score. The two-step distribution composes that mass through the destination-and-relation transition. A learned depth mixer forms

```text
mix = (1 - depth) * one + depth * two
walk = (1 - depth) * alpha * (1 - alpha) * one + depth * alpha^2 * two
```

with `ALPHA = 0.85`, so the value coefficients are `0.1275` and `0.7225`. `concentration = (1 - depth) * max(one) + depth * max(two)`. Queries are chunked by `CHUNK = 8`. The reinjected vector is `openness * LayerNorm(walk @ value)`.

`gdn_base` has no PPR reader. Its gate openness is defined as 0.

`gdn_ppr_unreg` and `gdn_ppr_prose_cal` share the Wave 38b learned gate. The pre-sigmoid logit is a bias-affine map of `[query, concentration]`. Openness is `sigmoid(logit) * concentration`.

`gdn_ppr_entropy_gated` replaces that map with a fixed unsupervised confidence gate and has no learned gate weights. Let `peak = max(mix)` and let `norm_entropy = H(mix) / log(max(support, 2))`, where `H` is the natural-log Shannon entropy and `support` is the number of allowed spans. The logit is `GATE_SCALE * (peak - PEAK_CENTER) - ENTROPY_SCALE * norm_entropy` with `GATE_SCALE = 20.0`, `PEAK_CENTER = 0.40`, and `ENTROPY_SCALE = 2.0`. Openness is `sigmoid(logit)`. No task label enters this formula at training or evaluation. A low peak or a high entropy shuts reinjection. These three constants were set from the dev-seed retrieval statistics before the freeze: trained KG queries had higher peak mass than OOD prose tokens.

## Losses and optimization

`UPDATES = 96`, `BATCH = 12`, Adam with `LEARNING_RATE = 0.003`. Each update draws one lag from the cycle `(48, 80, 128)`, one shared jitter, twelve fresh graphs covering both hops and both revision states, and one calibration sentence.

A dev-seed probe with a KG-only loss left the unregularized reader near chance and pushed OOD BPB far above the prose-trained base for a reason other than reinjection: the language-model head never saw prose. The frozen recipe therefore gives every arm the same KG cross-entropy and the same calibration-prose next-token term. Gate penalties are withheld from the unregularized and entropy arms. That keeps ΔBPB attributable to reinjection. No arm is trained on the held-out OOD sentences.

Recipes, also stored as `RECIPES` in the journal:

- `gdn_base`: `kg_ce+prose_nll`. Mean four-choice cross-entropy on the final query byte, plus the calibration sentence's summed next-token cross-entropy divided by its length.
- `gdn_ppr_unreg`: `kg_ce+prose_nll`. Wave 38b learned gate and the same language-model term, with no L1 and no prior-logit penalty. This is the high-recall, OOD-degradation reference. Graph supervision is only the KG answer.
- `gdn_ppr_prose_cal`: `kg_ce+prose_nll+l1_openness+prior_logit`. The shared objective plus `LAMBDA_L1 = 1.0` times the mean openness on the calibration sentence and `LAMBDA_STAB = 0.05` times the mean absolute deviation of the gate logit from `PRIOR_LOGIT = -4.0`. The penalty is applied only on calibration prose, so KG queries can keep the gate open.
- `gdn_ppr_entropy_gated`: `kg_ce+prose_nll`. The shared objective with no gate penalty. The gate is the fixed peak/entropy formula above, never a task label and never an open/close target.

A non-finite loss aborts the seed. Before any training update, on every dev seed, each PPR arm's untrained four-choice accuracy pooled over all 192 probes must be strictly below 45%. Chance is 25%.

Gate means are count-derived. For a seed, `kg_micro = floor(sum(openness) * GATE_MICRO + 0.5)` over the 192 query positions and `ood_micro` uses the same rounding over every OOD scoring position. `GATE_MICRO = 1000000`. The reported mean is `micro / count / GATE_MICRO`. Analysis never reads a cached accuracy, BPB, or gate mean when those numerators and denominators exist. The cached `accuracy` and `bpb` fields must still match the counts within `1e-9` or the journal is rejected.

## Decisions

Primary metrics are unrevised 1-hop recall, unrevised 2-hop recall, revised recall pooled over both hops, and OOD prose BPB. Secondary metrics are mean gate openness on KG query tokens and on OOD prose tokens. Each metric is the mean across the eight seeds of the count-derived per-seed rate.

For each metric, test all six unordered arm pairings with a two-sided paired Student t test (`n = 8`, `df = 7`). The difference is the later arm minus the earlier arm in the registered arm order. Report the unadjusted 95% paired t interval. Holm-Bonferroni is applied inside the primary family of 24 tests and, separately, inside the secondary family of 12 gate tests. A recall gain requires a positive mean difference and adjusted `p < 0.05`. The preservation gate for each PPR arm against `gdn_base` requires the upper endpoint of the unadjusted paired 95% interval for OOD BPB to be at most `MARGIN = 0.10`. Gate separation is descriptive: report KG openness, OOD openness, and their paired difference, including null and negative results.

## Publication

Run on Host R WSL1 Ubuntu with the existing gated CPU venv, `PYTHONPATH="$PWD/src"`, `PYTHONDONTWRITEBYTECODE=1`, four spawn workers, and `nice -n 10`. Untracked artifacts stay under `/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/`. The lock is `/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/held_out_w40.lock`. The journal is `held_out.rows.jsonl`. The published result is `held_out.json`. Dev calibration is `dev.json`.

`_PATH_MAX = 4095`. Raw and absolute forms of the output path, and the worst-case sibling `.w40tmp.` plus 16 hex characters (24 bytes), must each be at most 4095 encoded bytes with components of at most 255 bytes. `os.lstat` walks every prefix of the output and of that sibling, including after `ENOENT`. Unpaired surrogates raise `ValidationError`; `UnicodeError` is not leaked. The pinned lock gets the same limit and scan. The output cannot equal, contain, or be contained in the lock, journal, or dev path. Container checks use `type(x) is tuple or type(x) is list`, and a subclass is rejected before iteration. A plain `str` becomes one `Path`; an existing plain `Path` is reused with object identity (`is`). The lock and the journal are created with `O_EXCL`. Publication writes a same-directory temporary, `fsync`s it, links it with `os.link` and directory file descriptors, then `fsync`s the directory file descriptor. The journal has one header and 32 arm-seed rows. Recovery can publish a complete journal without training and without replacing an existing artifact. The results note is the only file added after the freeze.

```sh
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w40_ppr_ood.py --mode held_out \
  --freeze <freeze-sha> \
  --pinned-lock /var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/held_out_w40.lock \
  --out /var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/held_out.json
```
