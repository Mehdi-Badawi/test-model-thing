# Wave 45 results · D#41 × I#48 × D#52

The supervised in-place bank selected the stale value on **3 of 2,048** revised-key probes (**0.15%**). Matched append selected stale on **28.27%** (difference -28.12 percentage points, Holm p = 1.15534e-05). Literal elimination failed. The directional improvement criterion passed. Latest-of-four accuracy reached 99.22% and beyond-window recall reached 99.06%.

The soft end-to-end bank reached **67.06%** beyond-window recall with **768 B** of logical KV state and zero auxiliary labels. The paired hard end-to-end arm reached **27.31%** (difference +39.75 percentage points, Holm p = 0.0505166). The registered barrier-break criterion failed. The @80, latest-of-four and latest-of-two contrasts with the hard bank passed Holm correction. Wave 44 reported 24.87% beyond-window recall for its hard end-to-end bank and 28.47% stale selection for its supervised bank. The Wave 45 comparisons use a fresh paired cohort.

[Preregistration](w45-d41-i48-d52-inplace-overwrite-soft-e2e-prereg.md)

## Held-out recall and prose

Each lag contains 1,024 four-choice queries over eight seeds. Each overwrite column contains 2,048 revised-key queries. Four-choice chance is 25% and latest-of-two chance is 50%. Lower stale selection and lower prose BPB are favorable. The joint threshold requires at least 60% beyond-window recall, at least 0.50 BPB improvement over unigram, and strict improvement over bigram.

| Arm | @16 | @48 | @80 | @128 | Beyond window |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 23.83% | 25.20% | 27.25% | 28.42% | 26.95% |
| `tmt0_global_attn` | 66.89% | 66.50% | 64.16% | 65.72% | 65.46% |
| `gdn_salience_kv_e2e` | 26.56% | 27.15% | 27.73% | 27.05% | 27.31% |
| `gdn_soft_kv_e2e` | 65.92% | 66.99% | 68.55% | 65.62% | 67.06% |
| `gdn_salience_kv_sup_append` | 87.01% | 86.04% | 84.77% | 85.64% | 85.48% |
| `gdn_salience_kv_sup_inplace` | 99.71% | 99.51% | 99.32% | 98.34% | 99.06% |

| Arm | Latest of 4 | Stale of 4 | Latest of 2 | Prose BPB | Unigram gain | Bigram gain | Joint pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 25.68% | 25.49% | 49.71% | 3.416577 | +1.432952 | +0.667688 | No |
| `tmt0_global_attn` | 54.54% | 31.79% | 62.01% | 3.613458 | +1.236071 | +0.470807 | Yes |
| `gdn_salience_kv_e2e` | 27.05% | 26.66% | 50.59% | 3.549094 | +1.300435 | +0.535171 | No |
| `gdn_soft_kv_e2e` | 66.75% | 11.52% | 78.61% | 3.442128 | +1.407400 | +0.642137 | Yes |
| `gdn_salience_kv_sup_append` | 71.73% | 28.27% | 71.73% | 3.528642 | +1.320887 | +0.555623 | Yes |
| `gdn_salience_kv_sup_inplace` | 99.22% | 0.15% | 99.51% | 3.565819 | +1.283710 | +0.518446 | Yes |

The held-out unigram scored **4.849528671 BPB** and the bigram scored **4.084264981 BPB** over 3,363 byte transitions in 11 paragraphs. The split-overlap filter excluded 1 paragraph. Both baselines use add-0.5 smoothing fitted on training text. The source documents are the same as Wave 44 and remain disjoint from all Wave 45 training and development documents. Model logits include the stop token in their normalization. The empirical baselines use 256 raw-byte outcomes.

| Held-out source | Paragraphs | Scored bytes | Normalized corpus LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1,062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2,301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

The ranges show seed variation near both ceiling and chance. The restricted comparison can favor the latest value even when another candidate wins the four-choice ranking. The gap between 100% and latest plus stale is the rate of choosing one of the other two values. The test set is balanced and the paired estimates hold text fixed.

| Arm | Beyond range | @128 range | Latest of 4 range | Stale of 4 range | Latest of 2 range |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 24.48%–28.65% | 25.00%–32.81% | 22.27%–29.69% | 18.36%–29.69% | 43.75%–53.91% |
| `tmt0_global_attn` | 29.69%–85.16% | 28.12%–86.72% | 28.52%–72.27% | 27.73%–35.16% | 49.61%–72.27% |
| `gdn_salience_kv_e2e` | 22.66%–40.36% | 23.44%–33.59% | 22.66%–39.84% | 21.48%–35.16% | 46.48%–53.91% |
| `gdn_soft_kv_e2e` | 28.12%–81.51% | 29.69%–79.69% | 25.39%–82.81% | 5.47%–26.17% | 53.91%–89.45% |
| `gdn_salience_kv_sup_append` | 82.29%–89.06% | 82.03%–89.06% | 66.80%–77.34% | 22.66%–33.20% | 66.80%–77.34% |
| `gdn_salience_kv_sup_inplace` | 96.88%–100.00% | 92.97%–100.00% | 97.27%–100.00% | 0.00%–0.78% | 98.05%–100.00% |

## Parameters, state and throughput

| Arm | Backbone params | Total params | Peak attention/KV B | Peak recurrent B | Pooled tok/s |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 2,572 | 15,213 | 0 | 384 | 563.4 |
| `tmt0_global_attn` | 2,544 | 15,185 | 20,580 | 288 | 731.2 |
| `gdn_salience_kv_e2e` | 2,594 | 15,235 | 888 | 240 | 336.8 |
| `gdn_soft_kv_e2e` | 2,594 | 15,235 | 768 | 240 | 472.5 |
| `gdn_salience_kv_sup_append` | 2,594 | 15,235 | 888 | 240 | 389.0 |
| `gdn_salience_kv_sup_inplace` | 2,594 | 15,235 | 888 | 240 | 400.4 |

The backbone and total spreads were **1.9654%** and **0.3293%**. Both passed the 2% cap. These are logical persistent state bytes over a 256-byte stream. Every reader stores its previous embedding. The hard banks also store eight keys and values with salience scores and positions, one pending key and value with a score, and a scalar position. The soft bank stores eight pairs of key and value accumulators with one mass per slot. Global attention retains all stream keys and values plus a scalar position. Recurrent bytes include the encoder’s previous embedding and recurrent block states. The subsystem totals each include the shared 96-byte embedding where a reader uses it. Transient batch buffers, allocator use, and training graphs are outside the state metric. Pooled throughput divides total streamed bytes by summed per-cell streaming seconds under four-worker contention.

## Development and untrained gates

All 66 seed–arm cells passed before updates. Across the 264 lag counts, the maximum was **35.16%**. The locked run reproduced all 48 held-out untrained cells, including their revision counts. Seed 11 used 1,375 Adam updates. The dev unigram and bigram scored **4.812775249** and **4.047317753 BPB** over 3,444 transitions. The four-worker schedule estimate was 1288.82 s.

The exploratory seed-11 run used 1,375 updates and equal weighting of current and previous soft key terms. The soft arm reached 22.66% beyond-window recall and the in-place arm reached 100.00%. The final calibration used a 0.25 current-token key weight for soft and retained stable physical slot indices for in-place writes. The final control grid was regenerated before this calibration.

| Arm | Dev @16 | Dev @48 | Dev @80 | Dev @128 | Dev beyond | Dev BPB | Unigram gain | Bigram gain | Untrained dev max | Untrained held-out max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 23.44% | 23.44% | 25.00% | 21.09% | 23.18% | 3.521886 | +1.290889 | +0.525432 | 28.91% | 30.47% |
| `tmt0_global_attn` | 81.25% | 82.03% | 81.25% | 84.38% | 82.55% | 3.779144 | +1.033632 | +0.268174 | 32.81% | 35.16% |
| `gdn_salience_kv_e2e` | 32.03% | 21.88% | 32.81% | 29.69% | 28.12% | 3.563471 | +1.249304 | +0.483847 | 32.03% | 31.25% |
| `gdn_soft_kv_e2e` | 60.16% | 65.62% | 64.06% | 60.94% | 63.54% | 3.619646 | +1.193130 | +0.427672 | 32.03% | 33.59% |
| `gdn_salience_kv_sup_append` | 85.94% | 79.69% | 85.94% | 86.72% | 84.11% | 3.615020 | +1.197755 | +0.432298 | 32.03% | 31.25% |
| `gdn_salience_kv_sup_inplace` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 3.646586 | +1.166189 | +0.400731 | 29.69% | 31.25% |

## Registered paired Holm contrasts

Each contrast is first arm minus second. Two-sided paired Student t uses seven degrees of freedom. Holm adjusts 72 recall tests in one family and nine prose tests in a second family. Recall entries give percentage-point differences and adjusted p-values.

| Contrast | @16 Δ / Holm p | @48 Δ / Holm p | @80 Δ / Holm p | @128 Δ / Holm p |
| --- | --- | --- | --- | --- |
| `gdn_salience_kv_sup_inplace` − `gdn_salience_kv_sup_append` | +12.70 / 3.30637e-05 | +13.48 / 0.0019872 | +14.55 / 0.000752254 | +12.70 / 0.000515595 |
| `gdn_soft_kv_e2e` − `gdn_salience_kv_e2e` | +39.36 / 0.0543958 | +39.84 / 0.0617126 | +40.82 / 0.0323173 | +38.57 / 0.0583912 |
| `gdn_salience_kv_e2e` − `pure_gdn` | +2.73 / 1 | +1.95 / 1 | +0.49 / 1 | -1.37 / 1 |
| `gdn_soft_kv_e2e` − `pure_gdn` | +42.09 / 0.0583912 | +41.80 / 0.0532651 | +41.31 / 0.0421636 | +37.21 / 0.068513 |
| `gdn_salience_kv_sup_append` − `gdn_salience_kv_e2e` | +60.45 / 1.10091e-06 | +58.89 / 4.98844e-07 | +57.03 / 1.8878e-06 | +58.59 / 4.89658e-07 |
| `gdn_salience_kv_sup_inplace` − `gdn_soft_kv_e2e` | +33.79 / 0.084405 | +32.52 / 0.084405 | +30.76 / 0.0857197 | +32.71 / 0.0715177 |
| `tmt0_global_attn` − `pure_gdn` | +43.07 / 0.0435903 | +41.31 / 0.0421636 | +36.91 / 0.084405 | +37.30 / 0.0675086 |
| `gdn_soft_kv_e2e` − `tmt0_global_attn` | -0.98 / 1 | +0.49 / 1 | +4.39 / 1 | -0.10 / 1 |
| `gdn_salience_kv_sup_inplace` − `tmt0_global_attn` | +32.81 / 0.0890792 | +33.01 / 0.0801055 | +35.16 / 0.0836012 | +32.62 / 0.084405 |

| Contrast | Beyond Δ / Holm p | Latest of 4 Δ / Holm p | Stale of 4 Δ / Holm p | Latest of 2 Δ / Holm p |
| --- | --- | --- | --- | --- |
| `gdn_salience_kv_sup_inplace` − `gdn_salience_kv_sup_append` | +13.57 / 0.000239669 | +27.49 / 2.34148e-05 | -28.12 / 1.15534e-05 | +27.78 / 2.37245e-05 |
| `gdn_soft_kv_e2e` − `gdn_salience_kv_e2e` | +39.75 / 0.0505166 | +39.70 / 0.0435903 | -15.14 / 0.059083 | +28.03 / 0.0114872 |
| `gdn_salience_kv_e2e` − `pure_gdn` | +0.36 / 1 | +1.37 / 1 | +1.17 / 1 | +0.88 / 1 |
| `gdn_soft_kv_e2e` − `pure_gdn` | +40.10 / 0.0505166 | +41.06 / 0.0505166 | -13.96 / 0.084405 | +28.91 / 0.0435148 |
| `gdn_salience_kv_sup_append` − `gdn_salience_kv_e2e` | +58.17 / 3.5059e-07 | +44.68 / 1.06736e-06 | +1.61 / 1 | +21.14 / 0.000108242 |
| `gdn_salience_kv_sup_inplace` − `gdn_soft_kv_e2e` | +32.00 / 0.084405 | +32.47 / 0.084405 | -11.38 / 0.084405 | +20.90 / 0.0836012 |
| `tmt0_global_attn` − `pure_gdn` | +38.51 / 0.059083 | +28.86 / 0.0542957 | +6.30 / 0.0836012 | +12.30 / 0.0977288 |
| `gdn_soft_kv_e2e` − `tmt0_global_attn` | +1.60 / 1 | +12.21 / 1 | -20.26 / 0.00179667 | +16.60 / 0.126446 |
| `gdn_salience_kv_sup_inplace` − `tmt0_global_attn` | +33.59 / 0.0836012 | +44.68 / 0.00410816 | -31.64 / 5.45868e-07 | +37.50 / 0.000187776 |

| Prose contrast | BPB Δ | Raw p | Holm p |
| --- | --- | --- | --- |
| `gdn_salience_kv_sup_inplace` − `gdn_salience_kv_sup_append` | +0.037177 | 0.196356 | 0.392712 |
| `gdn_soft_kv_e2e` − `gdn_salience_kv_e2e` | -0.106966 | 0.00022106 | 0.00132636 |
| `gdn_salience_kv_e2e` − `pure_gdn` | +0.132517 | 4.23472e-06 | 3.55794e-05 |
| `gdn_soft_kv_e2e` − `pure_gdn` | +0.025552 | 0.125971 | 0.391149 |
| `gdn_salience_kv_sup_append` − `gdn_salience_kv_e2e` | -0.020452 | 0.395196 | 0.395196 |
| `gdn_salience_kv_sup_inplace` − `gdn_soft_kv_e2e` | +0.123690 | 0.00243595 | 0.0121797 |
| `tmt0_global_attn` − `pure_gdn` | +0.196881 | 3.95327e-06 | 3.55794e-05 |
| `gdn_soft_kv_e2e` − `tmt0_global_attn` | -0.171329 | 1.61108e-05 | 0.000112775 |
| `gdn_salience_kv_sup_inplace` − `tmt0_global_attn` | -0.047639 | 0.0977872 | 0.391149 |

## Supervision and verification

The two supervised arms have identical initialization, parameter budget, task data, and auxiliary weights. Their contrast changes the admission destination when a projected key matches an existing slot. Shared supervision labels the latest four target writes positive and includes stale writes among negatives. The journal records the selected values at the outcome level. The soft-to-hard contrast changes the addressing, update rule, and read bias together under identical label availability. Pure GDN uses an extra recurrent block in place of the reader. Distinct target and decoy alphabets and the local clustering of current target writes limit the task’s interpretation.

Each trained cell used 2,739,000 forward input bytes, including repeated samples and excluding evaluation and streaming. The locked execution completed 48 seed–arm cells in **1291.99 s (21.53 min)** with four workers at nice 10 on Host R Ubuntu WSL1, Python 3.14.4 and MLX CPU 0.32.5.

The separate row aggregation and Holm implementation reproduced the canonical summary byte for byte. Independent integration of the Student t tail agreed with raw p-values to a maximum absolute difference of 5.27e-14. A corpus audit independently reproduced both smoothed baselines, every document digest and overlap exclusion, and the published row audit reproduced all control counts used in training.

The targeted Wave 45 suite passed 93 tests under umask 0077 and 93 under umask 0022. The tests establish exact 0.0 future-token influence and streaming logit parity below 1e-5 for all six arms. Full-suite verification is deferred to the Linux VPS cross-family audit.

Replay the row audit and the two targeted checks from a checkout on Host R.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w45_inplace_soft_e2e.py --mode audit
for mask in 0077 0022; do
  (umask "$mask"; nice -n 10 /root/tmt-venv-cpu/bin/python -m pytest -q test/runtime/test_w45_*.py)
done
```

| Arm | Max future influence | Max absolute streaming logit error |
| --- | --- | --- |
| `gdn_salience_kv_e2e` | 0.0 | 1.13e-06 |
| `gdn_salience_kv_sup_append` | 0.0 | 1.13e-06 |
| `gdn_salience_kv_sup_inplace` | 0.0 | 1.25e-06 |
| `gdn_soft_kv_e2e` | 0.0 | 1.43e-06 |
| `pure_gdn` | 0.0 | 1.31e-06 |
| `tmt0_global_attn` | 0.0 | 2.21e-06 |

## Provenance

Base `431ee975883915220a5d00706916644236229444`. Freeze `ed56871fc1df5996372cbab9a768dbbc49f03de9`. The local ref history scan before adding Wave 45 found zero matches for the eight held-out seed literals. The execution lock was acquired once before reading held-out prose.

| File or corpus | LF SHA-256 |
| --- | --- |
| `controls.json` | `0bf7d60c8606d15f7fcd1d44c6b6519f754b9712d7d1fe1fef4a03d95205341a` |
| `dev.json` | `174031796d4ff55f143379ccf89daa6e864c1654d07cd9c31582a2bc5677291c` |
| `held_out_w45.lock` | `279b7c5dc10933fd1b7d4f408a300c215d7601043a6882d00343440bd66ec5d9` |
| `held_out.rows.jsonl` | `8874f3aa144013c581db85e148824bd5ca7d2814e4885df75374daac15939c10` |
| `held_out.json` | `dd0b8b75d0881358b63b2bef671222dc99e4c877ce057d90a150ffb23cb98b68` |
| `controls-initial.json` | `11cc70d5cd39ac232f82930f3bcbd39a2ae154f6d7d30f4583048f7e530a7fbf` |
| `dev-initial.json` | `c946358beb4b468d93c473ff056d9e19fb2bb69b6099b88d61e790cc0965b46f` |
| `held-run.log` | `2219cd919aeee0565072331e804356528f2ce599751ed15ea6e3f9030dde9c08` |
| `report_w45.py` | `93c1318e5723969810e4db61a41cf051ab65f19bfcb5881690feab052dcb344d` |
| `independent-summary.json` | `ed5ab8b6eb82e5aa8e9b7a0c4bb8c6c71ed2c038939351e1d62bf8de98dbe58c` |
| `published-summary.json` | `ed5ab8b6eb82e5aa8e9b7a0c4bb8c6c71ed2c038939351e1d62bf8de98dbe58c` |
| `parity.json` | `47003993e5ad58b97178db74421336a42be17dd834bcb436513131d7957f188c` |
| `parity_w45.py` | `f48efc7120f1bcdd13f1421786176fc7eb14b6db208f2079ff54e4332ecb4852` |
| `normalized train corpus` | `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6` |
| `normalized dev corpus` | `ac62b272da11857d4c7fa851dcebb66aea0d5b77f5a3da6fccf6b324b675c066` |
| `normalized held-out corpus` | `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba` |
| `src/tmt/model/w45_inplace_soft_e2e.py` | `13cc6b324bdf4d901b5400302ebea32551df9d2bbc4a9d832ba3ef249b1436d6` |
| `src/tmt/runtime/w45_inplace_soft_e2e.py` | `5e13cdac1e09a6160d371723bfefd738993a0525e87e8f6275ec2eb568edfb67` |
| `scripts/run_w45_inplace_soft_e2e.py` | `c4888f6651b7fc47a0d75d20a47954d9e4b2b94c1a2a8100b39026e61a83b6b8` |
| `test/runtime/test_w45_inplace_soft_e2e.py` | `a0bcfb8bb60b89b6944c1633b353ee43f3786acb10d931d9fdbc628f5eb1f47a` |
| `docs/w45-d41-i48-d52-inplace-overwrite-soft-e2e-prereg.md` | `51b538c98f3b33b7f119ec93c5dadecdcbdbbc66075a0fc8a15cd14956795b6f` |

| Training or dev document | Paragraphs | Byte transitions | Normalized corpus LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w26-d51-diffusion-blocks-recurrent.md` | 2 | 173 | `36e4b325576323cf34c5bab5abcb64bca398fb6a77483d5cb95f7c96fb471e46` |
| `docs/w27-d51-unequal-blocks-hnet.md` | 3 | 1584 | `923a49fd5b30985b002a467da9aeaf2bedc3b567bfcdde8623f3862bf9b1314b` |
| `docs/w28-d41-decoupled-tied-head.md` | 4 | 2139 | `531c15a02ccc426a10b619003acae05e6d4ec2487387403729097a9c8e9ead39` |
| `docs/w29-i48-d52-content-addressed-kv-swa.md` | 6 | 2107 | `0e1a1ad3184f06fb89c6d1e1cfa5a69cddc8467c884bebd7852ff5e9f7489ea4` |
| `docs/w30-d52-salience-kv-overload-multibind.md` | 6 | 2094 | `e52df0745c3926f8d3a6b89e478a645ee428c67bc73115d5941f18c73129efe3` |
| `docs/w31-d41-partial-vocab-high-power.md` | 14 | 4941 | `8df11b2671779b4e89aca27b14c10dec77499be9f61e478818a483cff72be3c9` |
| `docs/w33-d52-nonadjacent-layout-generalization.md` | 17 | 6734 | `049a16f79920e20b5f3a710b263af319bdd05168d136bbf0b7bb7d5e41e408ee` |
| `docs/w36-d49-hard-span-kv-starvation.md` | 12 | 4156 | `c9cdda0d6e5dc22975ec97160c73d9a37ca6d611b6e78ec5c53ea89ba897bedb` |
| `docs/w38b-i15-d52-kg-2hop-clean.md` | 11 | 3444 | `ac62b272da11857d4c7fa851dcebb66aea0d5b77f5a3da6fccf6b324b675c066` |
