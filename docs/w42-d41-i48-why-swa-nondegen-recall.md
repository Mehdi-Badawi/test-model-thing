# Wave 42 results · D#41 × I#48 × D#52

**Use sliding-window attention when local recall and bounded attention state are the priority.** At @16, plain SWA recovered all 1,024 bindings, compared with 28.32% for pure GDN (Holm p = 1.54e-7). It used 2,656 bytes of logical attention state at 256 streamed bytes, 87.1% less than full attention. Its beyond-window recall was 24.12–24.80% against 25% chance. On this Host R implementation, SWA streamed 707.8 tok/s and global attention streamed 751.4 tok/s.

**GDN + SalienceKV reached 100% at all four lags without SWA.** It used 1,524 bytes of attention/KV state, 63.1% less than SWA + SalienceKV and 92.6% less than global attention. It also had the lowest mean BPB on the fixed unseen prose (7.4936, −0.4712 versus plain SWA, Holm p = 0.007318). Its stream ran at 355.1 tok/s versus 465.0 for SWA + SalienceKV. This supports using a bounded, supervised bank with GDN for this associative-recall task when attention-state budget outweighs measured streaming speed.

[Preregistration](w42-d41-i48-why-swa-nondegen-recall-prereg.md)

## Held-out results

Each recall cell uses 1,024 probes (128 per lag × eight paired seeds). The common unseen technical-prose corpus from the pinned vision document contributed 4,212 scored bytes per model. All models trained with 2,027,200 forward input bytes per seed and arm, covering 1,400 updates of eight 149-byte recall episodes and eight 32-input-byte prose excerpts. State bytes are logical persistent state at 256 streamed tokens. Throughput pools token counts and elapsed step time across seeds under four-worker scheduling.

| Arm | Backbone params | Total params | @16 | @48 | @80 | @128 | Prose BPB | Peak attention/KV B | Peak recurrent B | Stream tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn` | 2572 | 15213 | 28.32% | 25.59% | 24.90% | 26.46% | 8.3237 | 0 | 384 | 474.2 |
| `gdn_salience_kv` | 2594 | 15235 | 100.00% | 100.00% | 100.00% | 100.00% | 7.4936 | 1524 | 240 | 355.1 |
| `tmt0_swa` | 2544 | 15185 | 100.00% | 24.80% | 24.71% | 24.12% | 7.9648 | 2656 | 288 | 707.8 |
| `tmt0_swa_salience_kv` | 2592 | 15233 | 100.00% | 100.00% | 100.00% | 100.00% | 9.2086 | 4128 | 288 | 465.0 |
| `tmt0_global_attn` | 2544 | 15185 | 100.00% | 100.00% | 100.00% | 100.00% | 9.5066 | 20576 | 288 | 751.4 |
| `tmt0_linear_attn_salience_kv` | 2592 | 15233 | 99.90% | 100.00% | 100.00% | 100.00% | 9.0585 | 4568 | 288 | 412.0 |

The backbone spread was 1.9654% and the total trainable spread was 0.3293%. Both were within the 2.00% cap. All three bank arms and global attention exceeded the 75% benchmark at both beyond-window gate lags. Plain SWA's advantage over pure GDN was concentrated at @16. All four trained alternatives with access to long-range records gained 75.20–75.88 percentage points over plain SWA at @48, @80, and @128.

Wave 41 showed the same attention-state saving for SWA versus global attention and a prose BPB advantage for pure GDN versus plain SWA. Wave 42 reversed that particular BPB ordering on the new objective and technical-prose corpus. Wave 42 used training-only address and salience labels to establish a learnable regime. The GDN bank arm replaces one recurrent block to match the parameter budget. Its results apply to that complete stack. Recall at ceiling leaves little room to rank the successful readers on this task. The prose tests characterize seed variation on one fixed corpus, and the throughput measurements characterize these implementations on Host R.

## Registered Holm contrasts

Each contrast is first arm minus second. Two-sided paired Student-t tests used df = 7. Holm adjustments were applied separately to the 32 recall tests and eight prose tests.

### Recall

Each cell is the difference in percentage points followed by the Holm-adjusted p-value.

| Contrast | @16 Δ / p | @48 Δ / p | @80 Δ / p | @128 Δ / p |
| --- | ---: | ---: | ---: | ---: |
| `pure_gdn` − `tmt0_swa` | -71.68 / 1.539e-7 | +0.78 / 1.000 | +0.20 / 1.000 | +2.34 / 1.000 |
| `gdn_salience_kv` − `tmt0_swa` | 0.00 / 1.000 | +75.20 / 9.948e-10 | +75.29 / 9.969e-9 | +75.88 / 3.946e-10 |
| `tmt0_swa_salience_kv` − `tmt0_swa` | 0.00 / 1.000 | +75.20 / 9.948e-10 | +75.29 / 9.969e-9 | +75.88 / 3.946e-10 |
| `tmt0_global_attn` − `tmt0_swa` | 0.00 / 1.000 | +75.20 / 9.948e-10 | +75.29 / 9.969e-9 | +75.88 / 3.946e-10 |
| `tmt0_linear_attn_salience_kv` − `tmt0_swa` | -0.10 / 1.000 | +75.20 / 9.948e-10 | +75.29 / 9.969e-9 | +75.88 / 3.946e-10 |
| `gdn_salience_kv` − `pure_gdn` | +71.68 / 1.539e-7 | +74.41 / 5.733e-11 | +75.10 / 5.974e-9 | +73.54 / 3.946e-10 |
| `gdn_salience_kv` − `tmt0_swa_salience_kv` | 0.00 / 1.000 | 0.00 / 1.000 | 0.00 / 1.000 | 0.00 / 1.000 |
| `tmt0_swa_salience_kv` − `tmt0_global_attn` | 0.00 / 1.000 | 0.00 / 1.000 | 0.00 / 1.000 | 0.00 / 1.000 |

### Unseen prose BPB

| Contrast | Δ BPB | Raw p | Holm p |
| --- | ---: | ---: | ---: |
| `pure_gdn` − `tmt0_swa` | +0.3589 | 0.005333 | 0.010667 |
| `gdn_salience_kv` − `tmt0_swa` | -0.4712 | 0.002439 | 0.007318 |
| `tmt0_swa_salience_kv` − `tmt0_swa` | +1.2438 | 3.853e-5 | 2.312e-4 |
| `tmt0_global_attn` − `tmt0_swa` | +1.5418 | 7.012e-6 | 5.609e-5 |
| `tmt0_linear_attn_salience_kv` − `tmt0_swa` | +1.0937 | 2.504e-4 | 0.001002 |
| `gdn_salience_kv` − `pure_gdn` | -0.8301 | 6.693e-5 | 3.346e-4 |
| `gdn_salience_kv` − `tmt0_swa_salience_kv` | -1.7150 | 1.322e-5 | 9.253e-5 |
| `tmt0_swa_salience_kv` − `tmt0_global_attn` | -0.2980 | 0.066028 | 0.066028 |

## Execution and verification

- Pinned base `a1f64693db246e938c40bcdb194236f4fc7c889d`. Freeze `441cde48bb3bb0d42dedd7dde4e83da3551fd875` added exactly the five registered files. The next commit adds this report.
- Seed 11 calibration used only development data. The highest untrained arm/lag was 30.47%. Global attention and all three banks reached 100% at both @48 and @80. The projected held-out wall time was 19m 35.54s. The checked prior history and experiment artifacts had zero prior seed uses.
- Host R WSL1 Ubuntu used `/root/tmt-venv-cpu/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, and `PYTHONPATH="$PWD/src"`. The sole held-out execution used `nice -n 10` and `--workers 4`, acquired `held_out_w42.lock` once, and completed all 48 cells in 19m 10.68s shell wall time (1149.92 s internal). Artifacts live under `/var/tmp/tmt-w42-d41-i48-why-swa-nondegen-recall/`.
- Independent reconstruction of all metrics and all 40 contrasts from `held_out.rows.jsonl` matched `held_out.json` exactly, with zero differing fields in the summary. Student-t probabilities and critical values were additionally checked via the df = 7 cosine integral.
- `python -m pytest -q test/runtime/test_w42_swa_nondegen.py` passed 43 tests on Host R before freeze and after the held-out run. Full-suite verification is deferred to a native Linux VPS cross-family audit.

## LF SHA-256

| Item | Digest |
| --- | --- |
| `src/tmt/model/w42_swa_nondegen.py` | `5d9471f5ceae29e5c0238f50795201ea99e610c33bf63a59a88f50cda7b9a15a` |
| `src/tmt/runtime/w42_swa_nondegen.py` | `0c6a43b8903ba75c772cc01d0104387e17ac610f20b11c459840e87ef3d58a74` |
| `scripts/run_w42_swa_nondegen.py` | `b7d31f7440d136dd30103d21c033314b3e7c72d8527d488b0e3d4e69dd45be5d` |
| `test/runtime/test_w42_swa_nondegen.py` | `b1a3dea96600c588dec2eb6977cf030e8a92c39ddd77c8b0f77e1695bfb660a3` |
| `docs/w42-d41-i48-why-swa-nondegen-recall-prereg.md` | `f08b8c4e010c37ce4924628b55a5374c85350443901c759e666504235a68c4da` |
| Dev `calibration.json` | `10bed556305ffa4a1aeab9722b0fbd6d5b7bba22f48eb92b4bdf238b2221e9d8` |
| Canonical scoring prose | `2fb1c8a341147a951f8ed02074519e9cd1a3c3991fc52d6796af3ab066825476` |
| `held_out_w42.lock` | `6ec2afa811bb1a3b87e98a229af3792e02a1072c5e906347d6060a6d8a52bfb8` |
| `held_out.rows.jsonl` | `e03c865c94e69e20f9b8953d1d5aceee580a1de0be011b8724b31ab4dc456a1e` |
| `held_out.json` | `c4f167ace373aea6e5a3f2e24e5f4e16e230bd01b3f9eb477a989b921750c04f` |

## Post-Audit Remediation Note 1

**M1. Prose BPB is a degenerate transfer probe.** The headline low of 7.4936 BPB and the 7.49–9.51 BPB range above are scores on this fixed probe. Four of six arms exceed the 257-symbol uniform baseline of 8.0056 BPB (8.0 over 256 symbols), and `tmt0_swa` sits just 0.04 BPB below the 257-symbol baseline. All six arms are about 2.9–4.9 bits per byte worse than the add-1 smoothed train+dev byte unigram (4.61 BPB). The add-0.1 train+dev byte unigram reaches 4.54 BPB, a gap of 2.95–4.97 bits per byte. On the same 4,212 scored bytes, the held-out unigram references are 4.39 BPB with add-1 smoothing and 4.32 BPB for the oracle. Likely overfitting to 33-byte training excerpts limited transfer to scored paragraphs of 69–970 bytes. We retract the interpretation of Wave 42's Holm prose p-values as evidence of prose modeling. Wave 43 tests the joint sub-unigram prose regime.

**M2. Recall ceiling and supervision.** `W/X/Y/Z` occur only as target values, with zero value distractors. There is zero bank capacity pressure, with four bindings in 16 slots. The 100% ceiling verifies beyond-window retrieval plumbing under those conditions. The setup leaves selective memory under overload untested. Supervision is unequal across arms. `pure_gdn` receives neither the auxiliary address labels nor the auxiliary salience labels that bank-equipped arms receive.

**L3. Artifact custody and verification.** The raw `/var/tmp/tmt-w42*` artifacts live off-repo on Host R. Their digests were verified and are recorded in lines 66–79 above. The pre-remediation Linux VPS full suite was verified in `VPS-AUDIT-CLAUDE-W42-D41-I48-WHY-SWA-NONDEGEN` (1,505 passed, 0 failed, 0 skipped in 652.25s). After remediation, Host R Ubuntu WSL1 ran only `test/runtime/test_w42_swa_nondegen.py` (55 passed, 0 failed, 0 skipped). Post-remediation full-suite verification is deferred to the Linux VPS re-audit. The held-out benchmark was not rerun.

**L6. Throughput and state accounting.** Four-worker WSL1 pooled tok/s is descriptive only. The previous-embedding state (96 B) is counted in both recurrent and attention state per the preregistration. The linear-attention 32-key window cache exists only to feed bank offers and is included in the arm's 4,568 B attention/KV accounting.

### Remediation LF SHA-256

| Item | Digest |
| --- | --- |
| `src/tmt/runtime/w42_swa_nondegen.py` | `8ebadb60f8866d63c30d808f5885d6658e3ba2016e731882e820ba8e655534f3` |
| `test/runtime/test_w42_swa_nondegen.py` | `dd057454b657b4742a93148f3640eed461eb4395d1e2b3655957fdf220a67c31` |
| `docs/w42-d41-i48-why-swa-nondegen-recall.md` (see digest convention below) | `beeae5c20f57b4d0656bb06ae8e33488198bc72ec78f27a1e85702fe30002340` |

For the report entry, normalize line endings to LF and replace the report digest value in this table with 64 ASCII zeros before hashing the whole report. This makes the report entry reproducible without hashing its own digest. The original report in lines 1–79 retains LF SHA-256 `332162f9e58aa269333f66b9052bfc71dd07fad3e596def1f9a377f7ada560e3`.
