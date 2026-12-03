# Wave 38b I#15 × D#52 held-out results

The single held-out run used freeze `c24a1c29cccfafa50e1879f05327c49b8b884c8a` on Host R WSL1 Ubuntu. It completed 32 arm-seed rows on `(5839001, 5839012, 5839023, 5839034, 5839045, 5839056, 5839067, 5839078)`. Each row has 192 four-choice probes and 486 OOD prose bytes. [Preregistration](w38b-i15-d52-kg-2hop-clean-prereg.md)

## Outcomes

| Arm | Parameters | 1-hop | 2-hop | Revised | OOD BPB | BPB preservation vs base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gdn_base` | 21,619 | 0.216146 | 0.255208 | 0.244792 | 5.803040 | reference |
| `gdn_ppr_gated` | 21,623 | 1.000000 | 0.955729 | 0.779948 | 6.662568 | fail |
| `gdn_salience_kv` | 21,621 | 0.221354 | 0.231771 | 0.253906 | 6.001522 | fail |
| `gdn_ppr_salience_kv` | 21,625 | 0.997396 | 0.921875 | 0.703125 | 6.590085 | fail |

Trainable parameter spread was 0.0278%. The recall chance reference is 25%.

Both PPR arms improved all three recall metrics against GDN base and salience KV alone after Holm adjustment. Against GDN base, PPR-only raised OOD loss by 0.860 BPB and combined raised it by 0.787 BPB. Both increases passed the Holm threshold, and neither arm passed the +0.10 BPB preservation gate. Salience KV alone also failed preservation because the upper endpoint of its BPB interval was +0.496. No arm met the joint criterion. Adding KV to PPR did not yield a Holm-significant difference on any registered metric. The paired intervals describe variability across synthetic episode seeds. The prose gate covers the eight registered sentences.

## Frozen implementation details

The preregistration omitted three fixed implementation details. The query's third byte is the raw marker 184 for one hop and relation 2 for two hops. Both PPR transitions multiply their learned content scores by 6 and add the learned positional term `exp(recency) * index / 64`. That term favors recent edges with identical content keys. The coefficients before the learned depth mixer are `alpha * (1 - alpha) = 0.1275` and `alpha**2 = 0.7225`. Layer normalization largely removes their common scale, so alpha affects the reinjected read primarily through their ratio. The arm contrasts measure the full PPR reader, including the recency prior. They do not isolate its contribution to override recall. The reported lag measures the age of the newest required edge. In a two-hop probe the other required edge can be older.

## Pre-freeze dev controls

| Seed | Untrained PPR | Untrained combined | Minimum PPR gradient norm | Minimum KV gradient norm |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 0.203125 | 0.229167 | 0.00546882 | 0.00153222 |
| 22 | 0.213542 | 0.208333 | 0.0145816 | 0.00138765 |
| 33 | 0.312500 | 0.307292 | 0.00574556 | 0.00404374 |

All six untrained scores were below 45% before training. The KV-only loss reached every registered PPR and KV gradient group. A post-freeze check regenerated the six untrained scores exactly and matched the gradient norms to relative tolerance `1e-6`. A separate 112-byte perturbation check found that changing the last eight bytes left earlier logits unchanged in all four arms. The trained dev means come from the pre-freeze calibration, before the final guard and report edits.

The fixed recipe produced these trained means on development seeds.

| Arm | 1-hop | 2-hop | Revised | OOD BPB |
| --- | ---: | ---: | ---: | ---: |
| `gdn_base` | 0.201389 | 0.250000 | 0.256944 | 5.928320 |
| `gdn_ppr_gated` | 1.000000 | 0.958333 | 0.743056 | 6.611099 |
| `gdn_salience_kv` | 0.194444 | 0.263889 | 0.256944 | 6.484544 |
| `gdn_ppr_salience_kv` | 1.000000 | 0.965278 | 0.763889 | 6.867267 |

## Recall by lag and revision state

| Hops | Edge state | Lag | `gdn_base` | `gdn_ppr_gated` | `gdn_salience_kv` | `gdn_ppr_salience_kv` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | unrevised | 48 | 0.195312 | 1.000000 | 0.218750 | 1.000000 |
| 1 | unrevised | 80 | 0.195312 | 1.000000 | 0.195312 | 1.000000 |
| 1 | unrevised | 128 | 0.257812 | 1.000000 | 0.250000 | 0.992188 |
| 1 | revised | 48 | 0.234375 | 0.765625 | 0.210938 | 0.765625 |
| 1 | revised | 80 | 0.203125 | 0.718750 | 0.226562 | 0.656250 |
| 1 | revised | 128 | 0.281250 | 0.750000 | 0.281250 | 0.656250 |
| 2 | unrevised | 48 | 0.203125 | 0.968750 | 0.179688 | 0.953125 |
| 2 | unrevised | 80 | 0.265625 | 0.976562 | 0.257812 | 0.945312 |
| 2 | unrevised | 128 | 0.296875 | 0.921875 | 0.257812 | 0.867188 |
| 2 | revised | 48 | 0.250000 | 0.867188 | 0.226562 | 0.726562 |
| 2 | revised | 80 | 0.289062 | 0.820312 | 0.328125 | 0.796875 |
| 2 | revised | 128 | 0.210938 | 0.757812 | 0.250000 | 0.617188 |

## Paired tests

Each difference is arm minus comparator. All tests use eight seed pairs and seven degrees of freedom. The intervals are paired 95% Student t intervals. Holm adjusts over all 24 two-sided tests. Lower BPB is favorable.

| Metric | Arm | Comparator | Difference | t | 95% CI | Raw p | Holm p |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 1-hop | `gdn_ppr_gated` | `gdn_base` | +0.783854 | 42.5071 | [+0.740249, +0.827459] | 1.04068e-09 | 2.49763e-08 |
| 1-hop | `gdn_salience_kv` | `gdn_base` | +0.005208 | 0.344447 | [-0.030547, +0.040963] | 0.740626 | 1 |
| 1-hop | `gdn_ppr_salience_kv` | `gdn_base` | +0.781250 | 41.3758 | [+0.736602, +0.825898] | 1.25614e-09 | 2.88912e-08 |
| 1-hop | `gdn_salience_kv` | `gdn_ppr_gated` | -0.778646 | -28.2709 | [-0.843773, -0.713519] | 1.78081e-08 | 3.73969e-07 |
| 1-hop | `gdn_ppr_salience_kv` | `gdn_ppr_gated` | -0.002604 | -1 | [-0.008762, +0.003554] | 0.350617 | 1 |
| 1-hop | `gdn_ppr_salience_kv` | `gdn_salience_kv` | +0.776042 | 27.9453 | [+0.710376, +0.841707] | 1.92999e-08 | 3.85999e-07 |
| 2-hop | `gdn_ppr_gated` | `gdn_base` | +0.700521 | 26.5422 | [+0.638112, +0.762930] | 2.75967e-08 | 4.9674e-07 |
| 2-hop | `gdn_salience_kv` | `gdn_base` | -0.023437 | -1.76022 | [-0.054923, +0.008048] | 0.121764 | 0.852347 |
| 2-hop | `gdn_ppr_salience_kv` | `gdn_base` | +0.666667 | 15.5223 | [+0.565108, +0.768225] | 1.11271e-06 | 1.66906e-05 |
| 2-hop | `gdn_salience_kv` | `gdn_ppr_gated` | -0.723958 | -32.1313 | [-0.777236, -0.670680] | 7.31387e-09 | 1.60905e-07 |
| 2-hop | `gdn_ppr_salience_kv` | `gdn_ppr_gated` | -0.033854 | -1.01381 | [-0.112816, +0.045108] | 0.344428 | 1 |
| 2-hop | `gdn_ppr_salience_kv` | `gdn_salience_kv` | +0.690104 | 16.9105 | [+0.593606, +0.786603] | 6.19431e-07 | 9.9109e-06 |
| revised | `gdn_ppr_gated` | `gdn_base` | +0.535156 | 22.7383 | [+0.479504, +0.590809] | 8.05932e-08 | 1.37008e-06 |
| revised | `gdn_salience_kv` | `gdn_base` | +0.009115 | 0.73728 | [-0.020118, +0.038347] | 0.484926 | 1 |
| revised | `gdn_ppr_salience_kv` | `gdn_base` | +0.458333 | 11.6123 | [+0.365003, +0.551664] | 7.92374e-06 | 0.000103009 |
| revised | `gdn_salience_kv` | `gdn_ppr_gated` | -0.526042 | -27.7095 | [-0.570932, -0.481151] | 2.04696e-08 | 3.88922e-07 |
| revised | `gdn_ppr_salience_kv` | `gdn_ppr_gated` | -0.076823 | -2.7194 | [-0.143623, -0.010022] | 0.0297914 | 0.238331 |
| revised | `gdn_ppr_salience_kv` | `gdn_salience_kv` | +0.449219 | 12.3136 | [+0.362954, +0.535484] | 5.34659e-06 | 7.48522e-05 |
| ood_bpb | `gdn_ppr_gated` | `gdn_base` | +0.859528 | 8.94039 | [+0.632194, +1.086863] | 4.45404e-05 | 0.000534485 |
| ood_bpb | `gdn_salience_kv` | `gdn_base` | +0.198482 | 1.57576 | [-0.099365, +0.496329] | 0.159084 | 0.954507 |
| ood_bpb | `gdn_ppr_salience_kv` | `gdn_base` | +0.787045 | 6.19804 | [+0.486778, +1.087312] | 0.000446105 | 0.00490716 |
| ood_bpb | `gdn_salience_kv` | `gdn_ppr_gated` | -0.661046 | -5.0616 | [-0.969867, -0.352226] | 0.00146073 | 0.0146073 |
| ood_bpb | `gdn_ppr_salience_kv` | `gdn_ppr_gated` | -0.072483 | -0.792189 | [-0.288839, +0.143873] | 0.454255 | 1 |
| ood_bpb | `gdn_ppr_salience_kv` | `gdn_salience_kv` | +0.588563 | 3.55518 | [+0.197097, +0.980029] | 0.00927918 | 0.0835126 |

## Verification

The eight seed IDs had zero prior hits in the prescribed base history. `test_optimizer_traces_once` passed in an isolated WSL1 run. The full suite had the existing WSL1 platform skip from #131. The targeted suite also passed on the final frozen sources before the held-out launch.

The lock remains in place after an interruption. The publication command can recover a complete, validated journal. An incomplete journal cannot be published, and the held-out run is single-attempt.

`targeted-pytest.txt`

```text
..........................                                               [100%]
26 passed in 38.34s
```

`full-pytest.txt`

```text
........................................................................ [  4%]
........................................................................ [  9%]
........................................................................ [ 14%]
........................................................................ [ 19%]
........................................................................ [ 24%]
........................................................................ [ 29%]
........................................................................ [ 33%]
........................................................................ [ 38%]
........................................................................ [ 43%]
........................................................................ [ 48%]
........................................................................ [ 53%]
........................................................................ [ 58%]
........................................................................ [ 62%]
........................................................................ [ 67%]
........................................................................ [ 72%]
...................s.................................................... [ 77%]
........................................................................ [ 82%]
........................................................................ [ 87%]
........................................................................ [ 91%]
........................................................................ [ 96%]
................................................                         [100%]
=========================== short test summary info ============================
SKIPPED [1] test/runtime/test_w29_hybrid_r12_unlearning.py:591: kernel/libc does not support renameat2(RENAME_NOREPLACE) (ENOSYS)
1487 passed, 1 skipped in 724.02s (0:12:04)
```

Frozen blobs and the untracked run artifacts have these LF SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| `docs/w38b-i15-d52-kg-2hop-clean-prereg.md` | `e255574d660b7c2e1655265292b3b3bc8403afa2c5e6e8524e7f16979b17420f` |
| `scripts/run_w38b_kg.py` | `30156895b0847fdfe10ec458428b314646fda82aaaf5dae1d14de1960c9e52f6` |
| `scripts/run_w38b_report.py` | `8b965a7b8bb0747925cc1731783696282ba6c7d30649e757154960fac3249f2d` |
| `src/tmt/model/w38b_kg_ppr.py` | `b0627cff85e5c7e6feb32165726da74f4f2185b02558b0a75e9bd04a8bb6d710` |
| `src/tmt/runtime/w38b_kg_benchmark.py` | `3d0d8f53b687d988634e96f99f87a093a4a6c2a50b533b044ddde6ae4ddb18eb` |
| `src/tmt/runtime/w38b_kg_publication.py` | `d97704bf19d98561a496d913a3d92fcf46f5a4c0edc902c1ee6f6e4c94e0e499` |
| `src/tmt/runtime/w38b_kg_task.py` | `96652511495d62176de1996155fd20d9af6d48e2522319f1e469e98bda5e728c` |
| `test/runtime/test_w38b_kg.py` | `f11f42ec4025fc67f4c0a34364fa7b5d4b70a44fc34f5c01d490bd9cf15f248b` |
| `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/dev.json` | `bc9608bc1eb76cbab7e1cbdc87d22daa713f38d751ee4418e5c1ba05795c9aa8` |
| `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/held_out_w38b.lock` | `566bfce516a727c743be0624c53349a54dd192bed5c9c28f8f1e55ab83ba98d8` |
| `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/held_out.rows.jsonl` | `804a2f5b7b78f571bd94ac103dd22560eea7bd1eb10c0c202cb8d7391953ace2` |
| `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/held_out.json` | `7e4dba80dc9a00db5c8b16c1b6381ae68e430459bae2e8f228f8753e15624c54` |
| `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/targeted-pytest.txt` | `404aa58407d63df27ffb4b5a2d67c6d6fc2f35a4efa5679c787117bd6a3519db` |
| `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/full-pytest.txt` | `740f98f566455e811ac18e9b1cd1d1bc443d34d5f4629ea827ffbf5960e0290f` |

## Post-Audit Remediation Note 1

**M1, M2, and L5.** Output preflight now enforces the 4,095-byte limit on the raw and normalized absolute output paths and the worst-case staging sibling. It scans the staging path’s prefixes with `lstat` and reports invalid filesystem encodings, including unpaired surrogates in output and pinned-lock paths, as validation errors. The API and CLI regressions cover staging overflow from a 4,095-byte output path, staging `ENAMETOOLONG`, and surrogate rejection before any lock, directory, or temporary file is created. The CLI exits with status 2. A committed causality test perturbs bytes `[104:112]` in a 112-byte sequence and checks for an exact `0.0` change in `logits[:, :104, :]` for all four arms. After linking the JSON output and removing the staging name, `publish_json` calls `fsync` on the already-open parent directory descriptor and tolerates errors that indicate directory sync is unsupported. Other sync errors are reported after the output has been linked, as verified by an injected I/O error. The targeted tests also exercise journal identity checks and held-out preflight.

Host R WSL1 Ubuntu ran only `test/runtime/test_w38b_kg.py` using the gated venv Python with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONPATH="$PWD/src"`. The result was **36 passed in 8.95s**. The held-out benchmark was not rerun. Full-suite verification (1,488+ tests) is deferred to the cross-family re-audit and will run natively on Linux VPS.

**L3 (recipe scope).** The near-chance `gdn_salience_kv` scores (`0.22/0.23/0.25` for 1-hop, 2-hop, and revised recall) and the null PPR+KV versus PPR contrast apply to the undertrained 96-update recipe.

**L4 (historical verification).** The `VPS-AUDIT-CLAUDE-W38B` cross-family audit ran natively on Linux VPS with 1,488 passed, 0 failed, and 0 skipped, including `test_optimizer_traces_once` and the #131 `renameat2` test. The historical Host R WSL1 run had 1,487 passed and 1 skipped. `test_optimizer_traces_once` passed on Host R, where the sole skip was #131 because `renameat2(RENAME_NOREPLACE)` returned `ENOSYS`.

**L5 (journal recovery).** `publish_from_journal` validates the frozen commit’s tree and blobs. Its provenance check does not attest to the runtime bytecode of analysis functions outside that freeze. The `os.path.lexists(JOURNAL)` pre-check in `run_held_out` is advisory. Exclusive creation with `O_EXCL` provides the actual mutual-exclusion guard.

**L6 (report provenance).** The Markdown prose in lines 1–148 was hand-edited over the numeric output of `scripts/run_w38b_report.py`. The report script prints the trained dev means directly from `dev.json` without publication-style schema validation. Those lines reference untracked Host R JSON and text artifacts under `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/`.

The LF SHA-256 of lines 1–148 is `6fd25e8067c7e41c525a30213268303ba3b646cd3ba1741c1797d72a454cd96f`. The table below records the LF SHA-256 digests of the current copies of the eight registered freeze files. The original freeze digests remain in the table above.

| File | LF SHA-256 |
| --- | --- |
| `docs/w38b-i15-d52-kg-2hop-clean-prereg.md` | `e255574d660b7c2e1655265292b3b3bc8403afa2c5e6e8524e7f16979b17420f` |
| `scripts/run_w38b_kg.py` | `30156895b0847fdfe10ec458428b314646fda82aaaf5dae1d14de1960c9e52f6` |
| `scripts/run_w38b_report.py` | `8b965a7b8bb0747925cc1731783696282ba6c7d30649e757154960fac3249f2d` |
| `src/tmt/model/w38b_kg_ppr.py` | `b0627cff85e5c7e6feb32165726da74f4f2185b02558b0a75e9bd04a8bb6d710` |
| `src/tmt/runtime/w38b_kg_benchmark.py` | `3d0d8f53b687d988634e96f99f87a093a4a6c2a50b533b044ddde6ae4ddb18eb` |
| `src/tmt/runtime/w38b_kg_publication.py` | `03593de3c49fe93315c083800527e9b8a14d938a34ca673f63556914a31b1993` |
| `src/tmt/runtime/w38b_kg_task.py` | `96652511495d62176de1996155fd20d9af6d48e2522319f1e469e98bda5e728c` |
| `test/runtime/test_w38b_kg.py` | `397463a500195275fc8425830763b8446c5d9cea0dae7e9cd392d3687777a4cd` |
