# Wave 43 results · D#41 × I#48 × D#52

**Four of six arms met both held-out thresholds.** They were `gdn_salience_kv`, `tmt0_swa_salience_kv`, `tmt0_global_attn`, and `tmt0_linear_attn_salience_kv`. Each reached 100% recall at all four lags. All six arms beat both byte baselines on the held-out prose.

`gdn_salience_kv` scored 3.437877 BPB, a 1.301627 BPB gain over the unigram, and used 1,524 B of attention/KV state, 63.1% less than `tmt0_swa_salience_kv`. It streamed 395.0 tok/s versus 488.6 tok/s for SWA with the bank.

[Preregistration](w43-d41-i48-gdn-kv-vs-swa-prose-prereg.md)

## Held-out results

Each recall percentage uses 1,024 probes across eight paired seeds. All models and both baselines scored the same 2,301 transitions across 8 unseen prose paragraphs. The overlap filter removed 0 paragraphs. The training-only add-0.5 byte unigram scored **4.739504173 BPB**. The training-only add-0.5 byte bigram scored **3.969212253 BPB**. The joint prose cutoff was 4.239504173 BPB.

| Arm | @16 | @48 | @80 | @128 | Prose BPB | Gain vs unigram | Joint pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn` | 24.71% | 21.00% | 23.54% | 23.63% | 3.348021 | +1.391483 | No |
| `gdn_salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 3.437877 | +1.301627 | Yes |
| `tmt0_swa` | 100.00% | 25.10% | 24.71% | 27.73% | 3.523271 | +1.216233 | No |
| `tmt0_swa_salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 3.501113 | +1.238392 | Yes |
| `tmt0_global_attn` | 100.00% | 100.00% | 100.00% | 100.00% | 3.488725 | +1.250779 | Yes |
| `tmt0_linear_attn_salience_kv` | 100.00% | 100.00% | 100.00% | 100.00% | 3.509165 | +1.230339 | Yes |

| Arm | Backbone params | Total params | Peak attention/KV B | Peak recurrent B | Stream tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn` | 2572 | 15213 | 0 | 384 | 560.0 |
| `gdn_salience_kv` | 2594 | 15235 | 1524 | 240 | 395.0 |
| `tmt0_swa` | 2544 | 15185 | 2656 | 288 | 761.6 |
| `tmt0_swa_salience_kv` | 2592 | 15233 | 4128 | 288 | 488.6 |
| `tmt0_global_attn` | 2544 | 15185 | 20576 | 288 | 769.1 |
| `tmt0_linear_attn_salience_kv` | 2592 | 15233 | 4568 | 288 | 441.1 |

The backbone spread was 1.9654%. The total spread was 0.3293%. Both met the 2.00% cap. Throughput pools tokens and per-cell stream seconds under four-worker scheduling. State counts cover persistent arrays across a 256-byte stream. Recurrent state is reported separately.

## Pre-freeze gates and untrained controls

The seed 11 calibration took 223.88 s. The four-worker held-out projection was 1444.19 s. Dev unigram and bigram scored 4.812775249 and 4.047317753 BPB respectively. All arms beat the dev unigram by at least 0.50 BPB. The maxima below range over every untrained lag and seed in the indicated cohort.

| Arm | Dev @48 | Dev @80 | Dev @128 | Dev BPB | Dev unigram gain | Untrained dev max | Untrained held-out max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn` | 23.44% | 26.56% | 32.03% | 3.506799 | +1.305976 | 33.59% | 35.94% |
| `gdn_salience_kv` | 100.00% | 100.00% | 100.00% | 3.714749 | +1.098026 | 29.69% | 32.03% |
| `tmt0_swa` | 24.22% | 26.56% | 28.12% | 3.795279 | +1.017497 | 32.03% | 32.03% |
| `tmt0_swa_salience_kv` | 100.00% | 100.00% | 100.00% | 3.743547 | +1.069229 | 28.91% | 28.12% |
| `tmt0_global_attn` | 100.00% | 100.00% | 100.00% | 3.768303 | +1.044472 | 30.47% | 31.25% |
| `tmt0_linear_attn_salience_kv` | 100.00% | 100.00% | 100.00% | 3.733243 | +1.079533 | 28.91% | 28.12% |

The controls-only check covered 264 arm–seed–lag combinations. The locked run reproduced all 192 held-out untrained counts exactly. The largest untrained value in either cohort was 35.94%.

## Registered paired contrasts

Each estimate is first arm minus second across eight seeds. The two-sided paired Student-t tests use 7 degrees of freedom. Holm adjustments use separate families of 40 recall tests and 10 prose tests. Recall cells show percentage-point differences and adjusted p-values.

| Contrast | @16 Δ / Holm p | @48 Δ / Holm p | @80 Δ / Holm p | @128 Δ / Holm p |
| --- | ---: | ---: | ---: | ---: |
| `pure_gdn` − `tmt0_swa` | -75.29 / 1.89738e-09 | -4.10 / 0.918727 | -1.17 / 1 | -4.10 / 1 |
| `gdn_salience_kv` − `tmt0_swa` | +0.00 / 1 | +74.90 / 2.74888e-09 | +75.29 / 1.81101e-09 | +72.27 / 1.25472e-09 |
| `tmt0_swa_salience_kv` − `tmt0_swa` | +0.00 / 1 | +74.90 / 2.74888e-09 | +75.29 / 1.81101e-09 | +72.27 / 1.25472e-09 |
| `tmt0_global_attn` − `tmt0_swa` | +0.00 / 1 | +74.90 / 2.74888e-09 | +75.29 / 1.81101e-09 | +72.27 / 1.25472e-09 |
| `tmt0_linear_attn_salience_kv` − `tmt0_swa` | +0.00 / 1 | +74.90 / 2.74888e-09 | +75.29 / 1.81101e-09 | +72.27 / 1.25472e-09 |
| `gdn_salience_kv` − `pure_gdn` | +75.29 / 1.89738e-09 | +79.00 / 1.02909e-10 | +76.46 / 2.23486e-09 | +76.37 / 1.19084e-08 |
| `gdn_salience_kv` − `tmt0_swa_salience_kv` | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 |
| `tmt0_swa_salience_kv` − `tmt0_global_attn` | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 |
| `gdn_salience_kv` − `tmt0_global_attn` | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 |
| `gdn_salience_kv` − `tmt0_linear_attn_salience_kv` | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 | +0.00 / 1 |

| Prose contrast | BPB Δ | Raw p | Holm p |
| --- | ---: | ---: | ---: |
| `pure_gdn` − `tmt0_swa` | -0.175250 | 0.00048721 | 0.0048721 |
| `gdn_salience_kv` − `tmt0_swa` | -0.085394 | 0.00530026 | 0.0424021 |
| `tmt0_swa_salience_kv` − `tmt0_swa` | -0.022159 | 0.197553 | 0.605453 |
| `tmt0_global_attn` − `tmt0_swa` | -0.034546 | 0.151363 | 0.605453 |
| `tmt0_linear_attn_salience_kv` − `tmt0_swa` | -0.014106 | 0.483489 | 0.966979 |
| `gdn_salience_kv` − `pure_gdn` | +0.089856 | 0.00245226 | 0.0220704 |
| `gdn_salience_kv` − `tmt0_swa_salience_kv` | -0.063235 | 0.0672725 | 0.336363 |
| `tmt0_swa_salience_kv` − `tmt0_global_attn` | +0.012388 | 0.549717 | 0.966979 |
| `gdn_salience_kv` − `tmt0_global_attn` | -0.050848 | 0.0452623 | 0.271574 |
| `gdn_salience_kv` − `tmt0_linear_attn_salience_kv` | -0.071288 | 0.00660161 | 0.0462113 |

## Scope and verification

Wave 43 retains Wave 42’s supervised synthetic recall setup. The query contains a key and marker, the four answer values are randomized, and address and salience labels enter training only. The bank replaces one GDN block under the matched parameter budget. The prose comparison uses one technical document and tests seed variation on that fixed text. Inference uses 257 logits including stop, whereas both empirical baselines use 256 raw byte outcomes. Recall at ceiling limits resolution among the strongest readers.

Each trained cell saw 2,475,200 forward input bytes over 1,400 updates, covering eight 149-byte recall episodes and twelve 48-input-byte prose excerpts per update. The byte count includes repeated samples and excludes scored validation and streaming bytes.

The single locked execution took **1286.00 s** under `nice -n 10` with four workers on Host R WSL1 Ubuntu, using Python 3.14.4 and MLX CPU 0.32.5. All 78 tests in `test/runtime/test_w43_gdn_kv_prose.py` passed before freeze and after the report. Full-suite verification is deferred to a native Linux VPS cross-family audit.

The independent journal audit rederived all reported metrics and both Holm families from the 48 rows. It found zero differences at numerical comparison tolerance using a direct Student-t integral. The runtime audit reconstructed the full published summary exactly.

## Provenance

Base commit `431ee975883915220a5d00706916644236229444`. Freeze commit `c919d45c026288c6042e7ad1a55c082872aed676`. The seed scan found zero matches in prior local-ref history for the eight held-out literals across `docs`, `scripts`, `src` and `test`.

The following SHA-256 digests use LF bytes.

| Artifact | SHA-256 |
| --- | ---: |
| `dev11.json` | `a0dcad14329bb02abef4c5b302fff7466680dcf1584b16703db1c0586165ed30` |
| `controls.json` | `75d78c12f9a47e7b3ff68e936c5e429a25666374c5d61b801a416afca118dbbb` |
| `held_out_w43.lock` | `c152b2d17b4dcfdd4f190b810332371aabe380076d7f9a30b3abdebd0424269b` |
| `held_out.rows.jsonl` | `d8d6ffbe50dc82d9fbe5d8e0428b47753e7245ebaaa52508327935d6d7bec761` |
| `held_out.json` | `58123f4b16b0d94a9264da031e02c5796595efff7cf503ea6a0ceea29f221408` |
| `tmt-w43-independent-04b744a.py` | `69f82c4face65f4b87e7a0a528c952d696548b648e5f72dcf3d1cf829f4c283c` |
| `independent_audit.json` | `63821cddfd4ba48d2e6b0c23614967891b3ccb82356d880cfd49d5991bfb849d` |
| `rebuilt_summary.json` | `06c2a516be3b8b15c420a1c5ce28e48e3b33ed57ca4bd732899017046f8b9214` |
| `training prose bytes` | `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6` |
| `dev scoring prose bytes` | `ac62b272da11857d4c7fa851dcebb66aea0d5b77f5a3da6fccf6b324b675c066` |
| `held-out scoring prose bytes` | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |
| `docs/w43-d41-i48-gdn-kv-vs-swa-prose-prereg.md` | `b0b8f9d467ba07986e8f7ce9e36cdab04deb2b77db05aa6ae703a0ed7123662f` |
| `scripts/run_w43_gdn_kv_prose.py` | `1c831d6e7461f03c62845246598d76c11ea3564ec61c544baa008dd889ece69d` |
| `src/tmt/model/w43_gdn_kv_prose.py` | `9175b48472df7181f683b2952f816a92912697542837302761d59074e99efb36` |
| `src/tmt/runtime/w43_gdn_kv_prose.py` | `6676d27a3d7d126a6d245f79511d33fee96e365d16a996424566ca5e6aaf9aa8` |
| `test/runtime/test_w43_gdn_kv_prose.py` | `3d3c479184bcc9e629d8565a9d36bebb989569a6c42b70576ab54909409f0d3d` |

## Note 1 — Post-audit remediation

Wave 43 used unequal auxiliary supervision across arms. `pure_gdn` received neither address nor salience auxiliary loss. `tmt0_swa` and `tmt0_global_attn` received address auxiliary loss only. `gdn_salience_kv`, `tmt0_swa_salience_kv`, and `tmt0_linear_attn_salience_kv` received both address and salience auxiliary losses. Wave 44 provides the direct matched-supervision versus end-to-end ablation.

The `test_artifact_root_security[safe]` fixture now calls `root.chmod(0o755)` immediately after creating the existing directory. Under `umask 0077`, creation starts at `0o700`, and the explicit mode change sets the fixture to `0o755`.

The updated LF-normalized SHA-256 of `test/runtime/test_w43_gdn_kv_prose.py` is `0d0d59153f592ceaab093a208eaeb94de669641dc39d46b14fa69ef7ac6b94d5`. The preregistration, model, runtime, and script files each have a 0-byte diff against freeze `c919d45c`. Post-fix verification of the full suite, with 1,926 passing tests expected, is deferred to the Linux VPS re-audit.
