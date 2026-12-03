# Wave 30 preregistration for trust-gated salience KV supersession

Investigation `R-W30-CODEX-R12-SALIENCE-KV-ACTIVE-UNLEARNING` starts from showcase commit `35c8e37e84f9339961542de6dbbe96ca80f8270f`. Wave 29 found that adding local SWA to TMT0 left the R12b 5x repeated-stale revision lag unresolved. Wave 30 tests a bounded salience KV bank and an intervention that removes an obsolete fact from the bank after the existing R12b gate commits its revision.

## Matrix and data

The five arms are `tmt0+R12`, `tmt0+R12b`, `salience_kv+R12`, `salience_kv+R12b`, and `salience_kv_evict+R12b`. Each arm sees `contested-repeated-stale`, `contested-fresh`, and `false-high-spoof-1pct`. There are 75 seed/regime/arm trajectories across held-out seeds `(28501, 28512, 28523, 28534, 28545)`. Trajectories share a trained focus checkpoint for each seed and backbone. Each trajectory is scored at cumulative 5x and 10x, for 150 cadence observations. The dev cohort is `(11, 22, 33)`.

The compact corpus keeps four ordinary source cycles from the Wave 22 generator, each covering a distinct pair of revised and novel facts. The fact identities match across regimes and cadences. Each 5x segment has five 24-record cycles. The first selected pair gets a precursor before its ordinary cycle in both segments. The fresh regime uses an ordinary cycle in that position, the repeated-stale regime uses the stale-bearing precursor, and the spoof regime uses the persistent-single precursor. A precursor from the first segment is reused when a matching second-segment precursor is unavailable. The spoof generator marks one wrong observation at revision 1,000,000 for each of two seeded, distinct revised identities among 240 arrivals. This is 0.83% after rounding to the nearest row. Each compact focus set has 16 unchanged facts and eight subsequently revised facts. The other four main panels have eight probes each. Warmup retains the first eight examples per source epoch. Focus and warmup keep their 12 epochs and each record still costs five paid updates.

## Model and intervention

The TMT0 control and both KV policies use one width-48 block. The salience block uses two heads of dimension four, the original 24-token local window and up to 16 KV slots. All arms keep the audited R12 or Wave 27 R12b scheduler settings. The R12b sleep and wake replay floors are 2/3 and 1/1, with KL weight 2.0 and balanced draws. Full-text teacher targets and the trust gate use the same observable records and verified metadata as prior waves.

The original short-record resets would otherwise keep the bank empty. In both KV policies, the optimizer consumes the record's answer input before the bank receives its key and value through the audited salience competition. Treating closure as a logical 24-token gap lets the answer enter the persistent bank before the next record. The local window resets at each record. The bank starts at focus training, carries forward across paid records and is available to frozen probes. Each tagged slot carries the entity and actual answer token from the record. This experiment tests persistence across record boundaries under that ingestion rule. Wave 29 used a different backbone and a larger corpus.

After the R12b gate commits a verified supersession and before wake updates, the intervention clears every occupied slot tagged with the superseded focus entity and answer, so its attention weight is exactly zero. The gate's existing supersession map blocks subsequent offers of that old pair. An unrelated entity with the same answer is preserved. No label is passed to the gate or the block. State checkpoints preserve the bounded bank and its tags. The scheduler's existing trust state is still owned by the live scheduler.

## Validity gates and timing

- All parameter counts must be within 2%. The preservation sidecar includes peak serialized R12b replay queues plus the KV slot tags, where present, and must be at most 1,024 bytes. The base KV bank and the already present trust-gate state have their own budgets.
- Exact future-token logit delta must be 0.0 on each trained focus checkpoint after replacing the suffix of a 72-token rollout. Relabeling partitions must preserve the plans, parameters, optimizer and runtime state exactly over the first two arrival cycles of each trajectory.
- The 5x and 10x cadences have 600 and 1,200 cumulative paid tokens, respectively. Both wake and sleep must use half the budget. The audit counts unique incoming slots selected for wake or recent replay. Every cadence requires zero wrong and stale pooled writes and 100% genuine edit and novel writes.
- Calibrate on the three dev seeds with all five arms, three regimes and both cadence observations. Use four processes at `nice -n 10` on WSL1 `Ubuntu`. The pre-freeze wall-clock projection is full dev elapsed time multiplied by 5/3. Require the projection to be at most 1,500 seconds. Measure actual held-out wall clock separately.
- Run the full suite before freezing. The held-out runner verifies the clean freeze commit and acquires `runs/held_out_w30_r12_salience_kv.lock` using `O_CREAT | O_EXCL` before creating the held-out output directory. The lock survives completion and failure. Run a second full suite after writing the results.

## Statistical analysis

Pair by seed at each cadence. Recall contrasts are percentage points. Report arithmetic mean IFR and a paired IFR difference in IFR units. Obsolete accuracy is the revised panel's old-answer hit rate. The confirmatory family uses exact paired Student-`t` tests with `df = 4` and Holm–Bonferroni `p_holm` across these four tests.

| ID | Frozen contrast | Test |
| --- | --- | --- |
| P1 | 5x repeated stale, eviction minus KV R12b obsolete accuracy | Two-sided, expected decrease |
| P2 | 5x repeated stale, eviction minus KV R12b revised accuracy | Two-sided, expected increase |
| P3 | 5x repeated stale, eviction minus KV R12b unchanged accuracy | One-sided non-inferiority at −2 pp |
| P4 | 5x contested fresh, KV R12 minus TMT0 R12 obsolete accuracy | Two-sided, expected decrease |

Each estimate has the standard two-sided 95% Paired CI. A separate exploratory Holm family covers the other eviction-minus-KV-R12b comparisons across the four metrics, three regimes and two cadences, including the two-sided zero-effect test for unchanged recall from P3. Report pooled write checks, peak preservation bytes, cumulative slot evictions and wall time alongside the metrics. The report lists LF-normalized SHA-256 digests for all files added by the freeze.

## Pre-freeze development record

The width-96 TMT0 baseline and width-93 KV pilots exceeded the runtime projection under shared-host load. The final design keeps the compact 24-fact corpus, uses width 48 in every arm and begins offering persistent KV slots at focus training. All calibration used seeds `11`, `22`, and `33`.

The final four-worker dev run completed 45 trajectories and 90 cadence observations in 739.1 s, projecting 1,231.8 s (20m 32s) for held-out. TMT0 has 112,931 parameters and both KV policies have 115,046, a 1.873% gap. The peak sidecar was 223 B. Causality and label-permutation deltas were both exactly 0.0. Pooled writes included 6,390 of 6,390 genuine arrivals and zero wrong or stale arrivals. The intervention evicted 42 slots across five of its nine dev trajectories. Full `pytest -q` passed 723 tests in 1,814.40 s before the freeze.

From the WSL1 `Ubuntu` worktree with the requested CPU environment exported, launch the single held-out execution with `nice -n 10 /root/tmt-venv-cpu/bin/python -u scripts/run_w30_unlearning.py held-out --workers 4 --freeze <full-freeze-sha>`.
