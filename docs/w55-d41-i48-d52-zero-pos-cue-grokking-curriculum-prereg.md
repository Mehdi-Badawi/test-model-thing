# Wave 55 preregistration · D#41 × I#48 × D#52

Wave 55 starts from the 57-topic Showcase at `a727d0f7bd3fee62075cf13c8da885d647fe8e66`. Wave 53 removed both the `:` versus `;` delimiter cue and the fixed-grid positional cue from the all-colon recall task. Its label-free 16-slot soft-KV arm (`gdn_soft_kv_e2e_s16`) reached 37.01% beyond-window recall, with 6 of 8 seeds collapsed below 40%. Two seeds broke through (71.9% and 62.1%). The label-supervised in-place 16-slot reference reached 71.94% with 0 of 8 collapses. Wave 55 asks which 100% label-free change reliably breaks that symmetry-breaking barrier on the identical benchmark: a longer, scheduled training horizon alone, an exchangeable lag curriculum, a normalized key-query read, or the curriculum with the normalized read. No arm except the supervised reference receives any address, salience or teacher label.

## Task and data

The benchmark is the Wave 53 benchmark, unchanged. A 159-byte episode has the query `?K` at indices 157 and 158 (`QUERY = 158`). All twelve bindings are three-byte `K:V` triples with the same colon: eight distinct keys A–H, four of them revised once with a different value, so twelve bindings carry eight latest and four stale values. Twelve unbound W/X/Y/Z noise bytes and lowercase filler fill the rest. No semicolon occurs. Binding positions have no stride, grid or anchor: the twelve value-byte indices are drawn uniformly among all sets that fit in `[2, QUERY - 2]` with centre-to-centre spacing of at least three, and a uniform shuffle assigns keys and duplicates to them. The eight latest values hold each of W, X, Y and Z exactly twice. Four-choice chance is 25% and latest-of-two chance is 50%.

Evaluation uses 1,024 episodes per seed (16 per queried key × answer × revised-status cell), identical for every arm. Lag is the distance from the query index to the queried key's latest value byte (2 to 156). Report recall by `lag ≤ 24` (In-Window), `25..64` (Mid), `65..104` (Far) and `105..156` (Deep), with beyond-window recall pooling the last three. On revised episodes report latest-of-four, stale-of-four and latest-of-two. Ties favor the lower value index.

The scored prose is unchanged from Wave 53: the eight Wave 48 train documents, the dev document `docs/w38b-i15-d52-kg-2hop-clean.md`, and held-out `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md`, all read from blobs pinned at the Wave 55 base (unchanged since the Wave 53 base). The registered holdout is 3,363 transitions with training-only add-0.5 unigram and contextual bigram references of 4.849528671 and 4.084264981 BPB.

## Key-blind cue controls

The controls run before the freeze on 4,096 generated episodes (64 per cell). Each reader family chooses its reader on a disjoint 2,048-episode fit set and is scored on the test set. The position-only family reads the value of one binding chosen from colon positions alone (the j-th binding from the end, or the binding nearest each lag from 2 through 156). The full-context family adds 27 score readers over latest, stale and unbound value bytes and sees everything except the queried key byte. Three scopes are reported for each family:

- `overall`: reader fit on all fit episodes, scored on all test episodes. Ceiling 30%.
- `beyond_window`: the same key-blind reader, scored on beyond-window test episodes only. Ceiling 30%.
- `cutoff_aware`: a reader fit on beyond-window fit episodes, so it knows that `lag > 24` excludes the last bytes. Conditioning on a beyond-window query mechanically lifts a mid-episode reader above 25%, so its ceiling is 35%.

The registered result is 25.17% overall (1,031/4,096, reader `lag:46`), 27.81% beyond-window (889/3,197, `lag:46`) and 27.81% cutoff-aware (889/3,197, `lag:46`) for both families. The unit test repeats the control, and a planted fixed-lag anchor is detected by the same readers.

## Arms and training

| Arm | Backbone parameters | Total parameters | Attention/KV bytes | Auxiliary supervision |
| --- | ---: | ---: | ---: | --- |
| `pure_gdn` | 2,572 | 15,213 | 0 | None |
| `gdn_soft_kv_s16_horizon` | 2,595 | 15,236 | 1,536 | None |
| `gdn_soft_kv_s16_curriculum` | 2,595 | 15,236 | 1,536 | None |
| `gdn_soft_kv_s16_normkey` | 2,596 | 15,237 | 1,536 | None |
| `gdn_soft_kv_s16_normkey_curriculum` | 2,596 | 15,237 | 1,536 | None |
| `gdn_salience_kv_sup_inplace_s16` | 2,594 | 15,235 | 1,592 | Address cross-entropy and balanced salience BCE |

The spread (max − min) / min is 24/2,572 = 0.93% for backbone and 24/15,213 = 0.16% for total parameters, below the 2.00% ceiling. The normalized arms add one trainable scalar (`read_logit`). Five arms are strictly label-free and `training_loss` rejects any teacher argument on each of them. Evaluation receives byte tokens only on every arm.

- `gdn_soft_kv_s16_horizon` is the Wave 53 16-slot Hadamard soft KV (continuous erase/write, occupancy normalization, log-occupancy read bias, zero null slot, 0.25 current-token key weight, learned softplus routing temperature initialised to 4, write-gate offset −1.2). It trains on the fixed full-lag distribution. It isolates the training horizon and schedule from every other change.
- `gdn_soft_kv_s16_curriculum` is the same model plus an exchangeable lag curriculum. For the first 30% of updates every episode keeps the exact `K:V` format and all generator invariants but places all bindings within lag 2..48 (query at index 50). A smoothstep then raises the maximum lag from 48 to 156 between 30% and 80% of the updates, and the final 20% use the full 2..156 distribution of the held-out evaluation. The curriculum is a function of the update index only and uses no labels.
- `gdn_soft_kv_s16_normkey` replaces the unnormalized read dot product with a cosine of L2-normalized query and slot key, scaled by a learned positive inverse temperature `1 + 31 · sigmoid(read_logit)` (bounded to [1, 32], initialised to 8). Empty slots keep a zero key and the log-occupancy bias. The write gate offset is +0.4, chosen on the dev seeds (below). It trains on the fixed full-lag distribution.
- `gdn_soft_kv_s16_normkey_curriculum` combines the normalized read with the same curriculum and the same +0.4 gate.
- `gdn_salience_kv_sup_inplace_s16` is the Wave 53 supervised in-place 16-slot reference with address cross-entropy and salience BCE at weight 1. It trains on the full-lag distribution.

All six arms use Adam (betas 0.9/0.999, epsilon 1e-8, bias correction disabled) with peak learning rate 0.0035, linear warmup over the first 5% of updates, then cosine decay to 10% of the peak. Each update uses eight recall episodes with independent random answer, revised status and queried key, and twelve 48-input-byte prose excerpts. Recall cross-entropy has weight 3 and prose next-byte cross-entropy weight 2.5. Separate seed-derived recall-train, recall-eval and prose-train RNG streams are used.

The update budget is **1,100**. The target range was 1,500 to 1,800, but the budget is set by the wall-time gate below, and 1,100 is the largest round budget that projects within it on this host.

## Freeze gates and locked execution

Dev seeds are `11, 22, 33`. The held-out seeds are `9993001, 9993012, 9993023, 9993034, 9993045, 9993056, 9993067, 9993078`. They are not opened before the freeze: the unit tests replace them with synthetic seeds, so no held-out episode layout is generated and no model is scored on one before the freeze commit.

Run on Host R WSL1 with `/root/tmt-venv-cpu/bin/python`, an explicit `PYTHONPATH` pointing at the clone's `src`, `nice -n 10` and `--workers 2`, with OpenBLAS, OMP and MKL thread counts fixed to one. The only blocking pre-freeze gates are a non-finite training loss and a projected 48-cell wall time above 2,150 s (greedy least-loaded assignment over two workers from the mean dev wall time per arm), against a hard 2,400 s cap on the terminal `wall_seconds`. Dev recall and prose are descriptive and gate nothing. The 18 untrained controls must stay strictly below 45% on every band and beyond-window, and each held-out untrained control is checked in its locked cell before training.

Every targeted test must pass under umasks 0077 and 0022, both as root and as an unprivileged user. The causality test changes future bytes and requires a maximum prefix-logit difference of exactly 0.0 on all six arms across the three dev seeds, at initialization and after σ = 0.5 perturbations. Sequence-to-stream error must be below 1e-5 at initialization and at most 1e-5 + 2e-6 × the maximum absolute logit after perturbation. A float64 test requires sequence and stream logits to agree below 1e-9 and to track float32. BPB conversion, Student-t and Holm calculations use binary64 on journal scalars, and the independent quadrature audit checks raw and adjusted p-values to absolute error below 1e-12. Frozen carry and trace buffers must stay exactly zero through three optimizer updates.

The hardened validators from the Wave 49 and Wave 51 audits apply from day one. The `umask` fixture depends on `tmp_path`. `audit_journal(evidence=True)` recomputes corpus digests, manifests, record and exclusion counts and training-only baselines. It verifies that the freeze is a real direct child of the base adding the five registered files, that the preregistration at the freeze pins the locked digests, and that `0 < wall_seconds ≤ 2,400`. It checks integer bounds (`0 < bytes ≤ 10^6`, nats below 10^6) before arithmetic (`10**400` is rejected without `OverflowError`), finite throughput per row and pooled, and the exact count polytope for every band (`max(0, h − (n − r)) ≤ latest ≤ min(h, r)`, `latest ≤ pair ≤ r − stale`, `stale ≤ r − latest`, pooled counts equal to their bands). It recomputes every registered decision gate, and it converts every malformed, evidence or stray fault into `JournalError`. Journal readers reject malformed, duplicate-key, `NaN`, `1e999` and 100,000-deep JSON.

Freeze the five protocol, code and test files as a direct child of the Showcase only after every gate passes, and pin the controls and dev LF SHA-256 digests below. Acquire the exclusive, no-follow, mode-0600 lock under the mode-0700 root `/var/tmp/tmt-w55-d41-i48-d52-zero-pos-cue-grokking-curriculum`, and sync the lock file and directory before opening held-out prose. Run 48 cells once, append and sync each row and the terminal metadata, then publish the canonical JSON. Rebuild the payload independently from the journal and verify Student-t tails and Holm adjustments. Commit the report as the sixth file only after verification.

## Contrasts and decisions

Use paired, two-sided Student t over the eight held-out seeds (df = 7, α = 0.05). Adjust a recall family of 96 tests (12 contrasts × eight metrics: the four bands, beyond-window recall and the three overwrite rates) and a separate prose BPB family of 12 tests. Each contrast is left minus right. Report raw and Holm p-values for every test.

| Left | Right |
| --- | --- |
| Horizon | Pure GDN |
| Curriculum | Horizon |
| Normkey | Horizon |
| Normkey + curriculum | Horizon |
| Normkey + curriculum | Curriculum |
| Normkey + curriculum | Normkey |
| Curriculum | Pure GDN |
| Normkey | Pure GDN |
| Normkey + curriculum | Pure GDN |
| Curriculum | Supervised in-place |
| Normkey | Supervised in-place |
| Normkey + curriculum | Supervised in-place |

A seed **collapses** when its beyond-window recall is below 40%. For each arm report whether the mean beyond-window recall exceeds the 30% key-blind ceiling and reaches 60% and 75%, and the number of collapsed seeds.

**Q1 (reliable label-free symmetry breaking).** A treatment arm X (curriculum, normkey or normkey + curriculum) passes Q1 only if all six gates hold:

1. mean beyond-window recall of X is at least 60%;
2. X − Pure GDN is positive on beyond-window recall with Holm p < 0.05;
3. X − Horizon is positive on beyond-window recall with Holm p < 0.05;
4. at most 40% of seeds collapse (at most 3 of 8);
5. collapses of X are at most 60% of the collapses of Horizon (a reduction of at least 40%);
6. the unadjusted 95% upper confidence bound of the prose BPB difference X − Pure GDN is below +0.05 BPB.

Gates 4 and 5 together are the registered reading of the collapse requirement.

**Q2 (parity with the supervised reference).** X passes Q2 if it passes Q1 and the unadjusted 95% lower confidence bound of X − supervised in-place beyond-window recall exceeds −10 points.

Report a joint recall/prose pass for any arm that reaches 60% recall, beats the held-out unigram by at least 0.50 BPB and strictly beats the bigram. Treat the supervised in-place arm as a label-supervised upper-bound reference. The Wave 48, 50 and 53 numbers are descriptive comparisons across different generators and seed cohorts. Report seed variation, parameters and state bytes alongside means.

## Pre-freeze calibration outcome

Three pre-freeze explorations used dev seeds only. (1) An exploratory 1,500-update dev run was rejected: its 18 cells took 1,351.7 s on a host shared with other jobs and projected 3,518 s for the held-out run. (2) A 1,000-update dev run projected 1,859 s, which fixed the order of magnitude of a feasible budget. (3) The write gate of the two normalized-key arms was chosen among −1.2, −0.4 and +0.4 at 1,100 updates on dev seeds 11, 22 and 33. Correct beyond-window counts of about 800 for the normalized arm were 796/318/224 at −1.2, 796/198/202 at −0.4 and 796/788/302 at +0.4, so +0.4 was registered. The curriculum + normalized arm did not separate across gates. Dev results under earlier gates are exploratory and are not reported as the dev table below.

The single registered dev calibration used 1,100 updates for all six arms on dev seeds 11, 22 and 33 (18 cells) with the final code and gate, on Host R WSL1 at nice 10 with two workers, Python 3.14.4 and MLX 0.32.5 on CPU, in 786.79 s. All 18 untrained controls passed (maximum band recall 29.11%) and every training loss was finite. The mean cell wall times were 69.4 s (pure GDN), 85.4 s (horizon), 71.7 s (curriculum), 100.4 s (normkey), 76.0 s (normkey + curriculum) and 94.2 s (supervised). The greedy 48-cell projection over two workers is 2,026.96 s, within the 2,150 s gate and the 2,400 s cap. Dev recall is descriptive and gated nothing.

| Arm | Dev beyond-window recall (3 seeds) | Per-seed correct of ~800 | Dev prose BPB |
| --- | ---: | --- | ---: |
| `pure_gdn` | 25.38% | 198, 201, 205 | 3.5154 |
| `gdn_soft_kv_s16_horizon` | 24.71% | 199, 200, 189 | 3.5673 |
| `gdn_soft_kv_s16_curriculum` | 32.19% | 198, 260, 308 | 3.5731 |
| `gdn_soft_kv_s16_normkey` | 79.31% | 796, 788, 302 | 3.6375 |
| `gdn_soft_kv_s16_normkey_curriculum` | 38.41% | 284, 324, 306 | 3.5820 |
| `gdn_salience_kv_sup_inplace_s16` | 68.60% | 596, 517, 520 | 3.7072 |

The dev unigram and bigram references are 4.812775 and 4.047318 BPB over 3,444 bytes. Dev recall is seed-unstable and small-sample, so these numbers are descriptive. No gate, recipe or hyperparameter changed after the registered dev run.

## Evidence pins

- Controls LF SHA-256 `6e733a7daa1089a40fd7b132d5087171b7ee17cba436e6292bb945f96afeab69`
- Dev LF SHA-256 `5cbd712542831d08b1dc6713b4a2b83a469b2e1b53006255fca37c3bb5347e8a`
