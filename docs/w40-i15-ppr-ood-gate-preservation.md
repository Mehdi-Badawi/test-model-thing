# Wave 40 I#15 × D#52 held-out results

The single held-out run used freeze `e8e64728e70e31b49ea27727e5f5fcdf2a7265df` on Host R WSL1 Ubuntu. It completed 32 arm-seed rows on `(8913001, 8913012, 8913023, 8913034, 8913045, 8913056, 8913067, 8913078)`. Each row has 192 four-choice probes. [Preregistration](w40-i15-ppr-ood-gate-preservation-prereg.md)

Trainable counts are 21,619, 21,623, 21,623, and 21,597. The spread against the smallest arm is 0.1204%, inside the 2% limit. Chance recall is 25%.

## Outcomes

| Arm | Parameters | 1-hop | 2-hop | Revised | OOD BPB | ΔBPB vs base | 95% CI upper | Preservation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gdn_base` | 21,619 | 0.242188 | 0.255208 | 0.265625 | 5.568722 | reference | reference | reference |
| `gdn_ppr_unreg` | 21,623 | 0.984375 | 0.877604 | 0.718750 | 6.578328 | +1.009606 | +1.250162 | fail |
| `gdn_ppr_prose_cal` | 21,623 | 0.976562 | 0.934896 | 0.726562 | 5.707213 | +0.138492 | +0.300561 | fail |
| `gdn_ppr_entropy_gated` | 21,597 | 0.979167 | 0.906250 | 0.691406 | 6.524158 | +0.955437 | +1.253549 | fail |

All three PPR arms raised 1-hop, 2-hop, and revised recall against `gdn_base` after Holm adjustment. None passed the pre-registered preservation gate. That gate requires the upper end of the unadjusted paired 95% interval for OOD BPB, arm minus base, to be at most +0.10. The prose-calibrated arm has the smallest mean increase, +0.138 BPB, and its interval is [-0.023578, +0.300561]. The mean sits near the margin, and the interval still crosses it. The unregularized reader repeats the Wave 38b failure mode at +1.010 BPB. The fixed entropy gate does not remove that failure: its mean increase is +0.955 BPB.

No arm meets the joint claim of a Holm-significant recall gain and a passed preservation gate.

## Gate openness

Openness is the count-derived mean of the reinjection multiplier. `gdn_base` has no reader, so both of its means are 0.

| Arm | KG query openness | OOD prose openness | OOD minus KG |
| --- | ---: | ---: | ---: |
| `gdn_base` | 0.000000 | 0.000000 | 0.000000 |
| `gdn_ppr_unreg` | 0.720659 | 0.258835 | -0.461824 |
| `gdn_ppr_prose_cal` | 0.710193 | 0.009620 | -0.700573 |
| `gdn_ppr_entropy_gated` | 0.914431 | 0.281863 | -0.632568 |

The calibrated gate is the one that separates. It stays open on KG queries (0.710) and nearly shut on held-out prose (0.00962). That separation is Holm-significant in the secondary family. It is not sufficient for the +0.10 BPB gate: the remaining prose damage, and the seed-to-seed spread of that damage, still push the interval above the margin.

The entropy gate stays open on prose (0.282), close to the unregularized reader's 0.259. Peak and entropy were not a sharp enough unsupervised switch on this byte task. The held-out result does not support that fixed formula as a preservation method.

## Pre-freeze dev controls

Untrained four-choice accuracy on `DEV_SEEDS`, pooled over 192 probes, before any update:

| Seed | `gdn_ppr_unreg` | `gdn_ppr_prose_cal` | `gdn_ppr_entropy_gated` |
| ---: | ---: | ---: | ---: |
| 11 | 0.255208 | 0.255208 | 0.255208 |
| 22 | 0.260417 | 0.260417 | 0.234375 |
| 33 | 0.281250 | 0.281250 | 0.276042 |

All nine scores are below 45%. The trained dev means, from the same frozen recipe, are not a second held-out claim.

| Arm | 1-hop | 2-hop | Revised | OOD BPB | KG gate | OOD gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn_base` | 0.284722 | 0.256944 | 0.284722 | 5.559734 | 0.000000 | 0.000000 |
| `gdn_ppr_unreg` | 0.993056 | 0.958333 | 0.791667 | 6.558044 | 0.732792 | 0.247804 |
| `gdn_ppr_prose_cal` | 0.993056 | 0.909722 | 0.732639 | 5.589664 | 0.696763 | 0.014532 |
| `gdn_ppr_entropy_gated` | 0.972222 | 0.798611 | 0.718750 | 6.415281 | 0.886278 | 0.276948 |

On the three dev seeds the calibrated arm's mean OOD gap was +0.030 BPB, with interval [-0.142775, +0.202633]. Dev already showed an upper bound above +0.10. The held-out interval is wider and still above the margin.

## Recall by lag and revision state

| Hops | Edge state | Lag | `gdn_base` | `gdn_ppr_unreg` | `gdn_ppr_prose_cal` | `gdn_ppr_entropy_gated` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | unrevised | 48 | 0.218750 | 0.992188 | 1.000000 | 0.984375 |
| 1 | unrevised | 80 | 0.289062 | 0.984375 | 0.976562 | 0.976562 |
| 1 | unrevised | 128 | 0.218750 | 0.976562 | 0.953125 | 0.976562 |
| 1 | revised | 48 | 0.242188 | 0.695312 | 0.695312 | 0.679688 |
| 1 | revised | 80 | 0.273438 | 0.687500 | 0.710938 | 0.687500 |
| 1 | revised | 128 | 0.226562 | 0.656250 | 0.679688 | 0.671875 |
| 2 | unrevised | 48 | 0.179688 | 0.921875 | 0.976562 | 0.898438 |
| 2 | unrevised | 80 | 0.289062 | 0.906250 | 0.945312 | 0.929688 |
| 2 | unrevised | 128 | 0.296875 | 0.804688 | 0.882812 | 0.890625 |
| 2 | revised | 48 | 0.281250 | 0.851562 | 0.851562 | 0.773438 |
| 2 | revised | 80 | 0.304688 | 0.742188 | 0.734375 | 0.687500 |
| 2 | revised | 128 | 0.265625 | 0.679688 | 0.687500 | 0.648438 |

## Paired tests

Each difference is arm minus comparator. Held-out tests use eight seed pairs and seven degrees of freedom. Intervals are paired 95% Student t intervals. Holm adjusts within the 24-test primary family and, separately, within the 12-test gate family. Lower BPB is favorable.

| Metric | Arm | Comparator | Difference | t | 95% CI | Raw p | Holm p |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 1-hop | `gdn_ppr_unreg` | `gdn_base` | +0.742188 | 34.452927 | [+0.691249, +0.793126] | 4.50036e-09 | 1.03508e-07 |
| 1-hop | `gdn_ppr_prose_cal` | `gdn_base` | +0.734375 | 34.197523 | [+0.683596, +0.785154] | 4.73968e-09 | 1.04273e-07 |
| 1-hop | `gdn_ppr_entropy_gated` | `gdn_base` | +0.736979 | 36.065904 | [+0.688660, +0.785298] | 3.27224e-09 | 7.85338e-08 |
| 1-hop | `gdn_ppr_prose_cal` | `gdn_ppr_unreg` | -0.007812 | -1.157767 | [-0.023769, +0.008144] | 0.284931 | 1 |
| 1-hop | `gdn_ppr_entropy_gated` | `gdn_ppr_unreg` | -0.005208 | -0.297670 | [-0.046582, +0.036165] | 0.774595 | 1 |
| 1-hop | `gdn_ppr_entropy_gated` | `gdn_ppr_prose_cal` | +0.002604 | 0.136626 | [-0.042467, +0.047675] | 0.895173 | 1 |
| 2-hop | `gdn_ppr_unreg` | `gdn_base` | +0.622396 | 7.979978 | [+0.437968, +0.806824] | 9.26191e-05 | 0.00129667 |
| 2-hop | `gdn_ppr_prose_cal` | `gdn_base` | +0.679688 | 17.355977 | [+0.587085, +0.772290] | 5.18306e-07 | 1.03661e-05 |
| 2-hop | `gdn_ppr_entropy_gated` | `gdn_base` | +0.651042 | 10.181993 | [+0.499846, +0.802237] | 1.89935e-05 | 0.000303897 |
| 2-hop | `gdn_ppr_prose_cal` | `gdn_ppr_unreg` | +0.057292 | 1.282443 | [-0.048345, +0.162929] | 0.24052 | 1 |
| 2-hop | `gdn_ppr_entropy_gated` | `gdn_ppr_unreg` | +0.028646 | 0.313119 | [-0.187683, +0.244974] | 0.763313 | 1 |
| 2-hop | `gdn_ppr_entropy_gated` | `gdn_ppr_prose_cal` | -0.028646 | -0.418028 | [-0.190684, +0.133393] | 0.688452 | 1 |
| revised | `gdn_ppr_unreg` | `gdn_base` | +0.453125 | 13.610850 | [+0.374403, +0.531847] | 2.71924e-06 | 4.89462e-05 |
| revised | `gdn_ppr_prose_cal` | `gdn_base` | +0.460938 | 17.763555 | [+0.399579, +0.522296] | 4.41991e-07 | 9.28181e-06 |
| revised | `gdn_ppr_entropy_gated` | `gdn_base` | +0.425781 | 15.673304 | [+0.361544, +0.490019] | 1.04154e-06 | 1.97893e-05 |
| revised | `gdn_ppr_prose_cal` | `gdn_ppr_unreg` | +0.007812 | 0.365729 | [-0.042699, +0.058324] | 0.725369 | 1 |
| revised | `gdn_ppr_entropy_gated` | `gdn_ppr_unreg` | -0.027344 | -0.563351 | [-0.142117, +0.087430] | 0.590777 | 1 |
| revised | `gdn_ppr_entropy_gated` | `gdn_ppr_prose_cal` | -0.035156 | -0.838214 | [-0.134333, +0.064021] | 0.4296 | 1 |
| ood_bpb | `gdn_ppr_unreg` | `gdn_base` | +1.009606 | 9.924290 | [+0.769051, +1.250162] | 2.24929e-05 | 0.000337393 |
| ood_bpb | `gdn_ppr_prose_cal` | `gdn_base` | +0.138492 | 2.020612 | [-0.023578, +0.300561] | 0.0830554 | 0.913609 |
| ood_bpb | `gdn_ppr_entropy_gated` | `gdn_base` | +0.955437 | 7.578520 | [+0.657325, +1.253549] | 0.000128562 | 0.00167131 |
| ood_bpb | `gdn_ppr_prose_cal` | `gdn_ppr_unreg` | -0.871115 | -11.004427 | [-1.058300, -0.683930] | 1.13457e-05 | 0.000192877 |
| ood_bpb | `gdn_ppr_entropy_gated` | `gdn_ppr_unreg` | -0.054170 | -0.374819 | [-0.395911, +0.287572] | 0.718893 | 1 |
| ood_bpb | `gdn_ppr_entropy_gated` | `gdn_ppr_prose_cal` | +0.816945 | 7.012893 | [+0.541486, +1.092405] | 0.000209147 | 0.00250976 |

Secondary gate family, same seeds and the same difference direction:

| Metric | Arm | Comparator | Difference | t | 95% CI | Raw p | Holm p |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| gate_kg | `gdn_ppr_unreg` | `gdn_base` | +0.720659 | 147.537900 | [+0.709109, +0.732210] | 1.73387e-13 | 1.90725e-12 |
| gate_kg | `gdn_ppr_prose_cal` | `gdn_base` | +0.710193 | 128.900145 | [+0.697164, +0.723221] | 4.461e-13 | 4.461e-12 |
| gate_kg | `gdn_ppr_entropy_gated` | `gdn_base` | +0.914431 | 150.598467 | [+0.900073, +0.928789] | 1.50181e-13 | 1.80217e-12 |
| gate_kg | `gdn_ppr_prose_cal` | `gdn_ppr_unreg` | -0.010467 | -1.713670 | [-0.024909, +0.003976] | 0.130312 | 0.177517 |
| gate_kg | `gdn_ppr_entropy_gated` | `gdn_ppr_unreg` | +0.193772 | 22.367640 | [+0.173287, +0.214257] | 9.02939e-08 | 3.61176e-07 |
| gate_kg | `gdn_ppr_entropy_gated` | `gdn_ppr_prose_cal` | +0.204239 | 23.455848 | [+0.183649, +0.224828] | 6.50029e-08 | 3.25014e-07 |
| gate_ood | `gdn_ppr_unreg` | `gdn_base` | +0.258835 | 28.591825 | [+0.237429, +0.280242] | 1.6465e-08 | 1.15255e-07 |
| gate_ood | `gdn_ppr_prose_cal` | `gdn_base` | +0.009620 | 16.485118 | [+0.008240, +0.010999] | 7.37496e-07 | 2.21249e-06 |
| gate_ood | `gdn_ppr_entropy_gated` | `gdn_base` | +0.281863 | 46.764552 | [+0.267610, +0.296115] | 5.34613e-10 | 4.81152e-09 |
| gate_ood | `gdn_ppr_prose_cal` | `gdn_ppr_unreg` | -0.249216 | -27.585564 | [-0.270578, -0.227853] | 2.11168e-08 | 1.26701e-07 |
| gate_ood | `gdn_ppr_entropy_gated` | `gdn_ppr_unreg` | +0.023027 | 1.975579 | [-0.004535, +0.050589] | 0.0887583 | 0.177517 |
| gate_ood | `gdn_ppr_entropy_gated` | `gdn_ppr_prose_cal` | +0.272243 | 43.017025 | [+0.257278, +0.287208] | 9.57615e-10 | 7.66092e-09 |

## Verification

The eight held-out seed integers had no hits in the prescribed base history. The freeze commit is the direct child of `a1f64693db246e938c40bcdb194236f4fc7c889d` and adds only the eight registered files. The results note is the only later addition.

The full WSL1 suite has the existing platform skip from #131, `renameat2(RENAME_NOREPLACE)` returning `ENOSYS`. In this environment `test_optimizer_traces_once` also fails on its own, including when Wave 40 is not imported: 20 optimizer updates each call `apply_gradients`, and the test expects at most 2. That file was not modified.

Targeted Wave 40 tests after this note was drafted:

```text
........................                                                 [100%]
24 passed in 4.80s
```

The full suite after the same draft:

```text
FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2
1 failed, 1484 passed, 1 skipped in 585.16s (0:09:45)
```

The pre-freeze full run, on the freeze commit before this note existed, was `1 failed, 1484 passed, 1 skipped in 611.49s`. The skipped test is `test/runtime/test_w29_hybrid_r12_unlearning.py`, which skips at line 591 when `renameat2(RENAME_NOREPLACE)` returns `ENOSYS`. Quiet pytest did not reprint that reason. The progress line contains the single `s`.

Frozen blobs and the untracked run artifacts have these LF SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| `docs/w40-i15-ppr-ood-gate-preservation-prereg.md` | `e8d33ce90ecabbed40c8610b7b3b742233c9964c72f02e73001bd8d799b1adae` |
| `scripts/run_w40_ppr_ood.py` | `029aa16f0832500eda84870513149ab85e3476d5e49b0722388bb6add50b5921` |
| `scripts/run_w40_report.py` | `317e6c35b2fb5d065589eecfcab20741043b925110295997f3d255321699afd1` |
| `src/tmt/model/w40_ppr_gate.py` | `0e17edd1c01a69ee0b97109ca6ac95869f8af3e5cb1070ffc412f88f0cf3adec` |
| `src/tmt/runtime/w40_ppr_benchmark.py` | `ced69d02d1aee750d2f1cb75ed963fc88b1dced0bf8085a2b9998eb4ba5e9961` |
| `src/tmt/runtime/w40_ppr_publication.py` | `17c05bbac5c17625a0fbc3207ed2768aae68889108a7e1976322803e0cfa2a4b` |
| `src/tmt/runtime/w40_ppr_task.py` | `0a0390039aba27abed935389a1cb611d910ec68088025efa90bea2d3b7778d44` |
| `test/runtime/test_w40_ppr_ood.py` | `96a155aa4f8e31e2d5c44764bec4e2b7d075421124b37f53ba1952d7958c2a96` |
| `/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/dev.json` | `240e639a3286ceb2d040321d88bc60186d200ef5fda8c8c1414f7ba4087dbbcc` |
| `/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/held_out_w40.lock` | `fad468b452f46e586cd6be36719c21521e4d45a844d1ce78dc7ec0d7b7684528` |
| `/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/held_out.rows.jsonl` | `dd080b192e7177e465c62aea15620a3bb92c75625bcd26f998acb14246b7f858` |
| `/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation/held_out.json` | `8b126a9039a470a0a4d421619dabe289b43de2a2de1c01f5539a76a0c4e27de7` |

## Post-Audit Remediation Note 1

This note answers `VPS-AUDIT-CODEX-W40-I15-PPR-OOD-GATE` (0 Critical / 1 High / 4 Medium / 3 Low). Lines 1 to 158 above are unchanged. The held-out benchmark was not rerun, and the frozen model and training objective in `src/tmt/runtime/w40_ppr_task.py` are untouched, so the held-out artifact for seeds 8913001 to 8913078 still matches the code. Where this note conflicts with the text above, this note governs.

### H1. Protocol deviation: the training objective was not the preregistered four-choice cross-entropy

`docs/w40-i15-ppr-ood-gate-preservation-prereg.md` (line 70 in this checkout, cited by the audit as line 68) specifies the KG term as a four-choice cross-entropy on the final query byte. The frozen code does not do that. At `src/tmt/runtime/w40_ppr_task.py:242`, `train` computes `nn.losses.cross_entropy` over the full 257-token vocabulary against the KG answer byte and discards the candidate labels that `probe_arrays` returns. Evaluation does restrict the logits to the four candidates. Training and evaluation therefore use different output spaces.

All four arms trained with the same 257-way KG cross-entropy plus calibration prose cross-entropy, so the deviation is symmetric across arms. The held-out recall, BPB, and openness numbers report that symmetric objective. They are not results of the preregistered four-choice objective, and the preregistration was not met on this point. The deviation was found by the audit after the held-out run, not before it.

### M2. The OOD prose pool was seen during development

The eight OOD prose sentences were excluded from gradient updates. They were not unseen, though. Dev evaluation scored the same eight sentences, and `prereg:60` set the entropy-gate constants from dev-seed statistics of KG queries against OOD prose tokens. The held-out result therefore generalizes across fresh model seeds (8913001 to 8913078). It does not show generalization to an unseen prose corpus. The OOD BPB and OOD openness figures are in-pool measurements.

### M3. Retraction of the Holm claim on line 31

The sentence "That separation is Holm-significant in the secondary family" on line 31 is retracted. The 12 secondary Holm tests compare arms within KG openness and within OOD openness, separately. The separation inside one arm between KG openness (0.710) and OOD openness (0.00962) was registered as descriptive only and was never Holm-tested. The separation is large, but no test supports a significance claim for it.

### L8. Attribution caveat for comparisons with `gdn_base`

`gdn_base` and the PPR arms also differ in residual MLP width (`WIDTHS = (128, 100, 100, 100)` at `src/tmt/model/w40_ppr_gate.py`, set to match parameter counts), and all arms are trained end to end. A ΔBPB against `gdn_base` therefore measures the overall arm difference. It does not isolate the effect of reinjection alone.

### Code and test changes in this remediation

- **M4.** `w40_ppr_publication.py` now enforces the 4,095-byte limit on the raw input string before `Path()` collapses repeated separators, so a 4,159-byte repeated-slash path is rejected. All UTF-16 surrogates (`U+D800` to `U+DFFF`) are rejected through strict UTF-8 encoding before `os.fsencode`, in output preflight and in `resolve_pinned_lock`. The CLI exits 2 with no traceback.
- **M5.** Output preflight now always checks the requested destination, even when its basename starts with `.w40tmp.`. Only the synthetic sibling temp probe is exempt from the existence check. An existing `.w40tmp.existing` file is rejected before the lock is acquired.
- **L6.** Journal validation rejects any `gdn_base` row with nonzero KG or OOD gate openness.
- **L7.** `scripts/run_w40_report.py` formats `"inf"` and `"-inf"` t-statistics without raising.
- Regression tests for each item are in `test/runtime/test_w40_ppr_ood.py`. The synthetic journal fixture now gives `gdn_base` zero openness.

### Verification scope

Only the targeted file `test/runtime/test_w40_ppr_ood.py` was run, in Host R WSL1 (`Ubuntu`, `/root/tmt-venv-cpu`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=$PWD/src`), to keep Host R CPU light: 34 passed. Full-suite verification (1,486+ tests) is deferred to the Linux VPS in the cross-family re-audit.
