# Wave 33 D#52 non-adjacent layout results

The carried 1-byte arm still solves the adjacent control and drops to zero retention as soon as the key is no longer the byte before the value. A rarity-weighted four-byte context arm recovers about a third of those non-adjacent targets and reads a retained value correctly, but it does not keep the adjacent solution and it admits code once identifier bytes overlap. The preregistered paired tests of recall given a hit are unavailable in every cell. The carried arm retained no targets on either broken layout.

## Design

Eight held-out seeds, three regimes, and three code loads produced 55,296 probes per arm. The original report records 528.9 seconds on four workers on Host R WSL1 Ubuntu. The recovered JSON has no measured runner wall time. Both banks hold 16 slots outside a 24-byte window. The base model has 42,646 parameters. The context reader adds 32,898 parameters and no learned writer parameters. The carried reader has the same 32,898 count; the bag uses those embeddings instead of adding a second tensor. Training surprise cutoffs were 2.962 to 2.984. [Preregistration](w33-d52-nonadjacent-layout-generalization-prereg.md)

Holm uses paired within-seed rates with seven degrees of freedom for complete pairs. Four-choice recall, unrestricted recall, recall given a hit, and retention each have a separate 36-test family. The code-write family has six tests. Pooled count ratios match the seed means for four-choice recall and retention because every seed has 192 probes per regime, load, and cell. Conditional recall pools correct hits over hits. Code-write rates are shown as count ratios and as seed means.

The eight unavailable given-hit contrasts at load 0.40 across the two broken layouts enter the 36-test Holm family with placeholder `p_raw = 1.0`. Those placeholders rank last by p-value, with ties at 1.0. All 36 given-hit contrasts in the full grid are unavailable and therefore share that tie. The tables show the number of usable seed pairs and mark the inferential fields unavailable. This treatment conservatively retains the full family size.

## Reproducibility

The frozen runner fsynced all eight rows before its completion-order check failed. The audit fix sorts the reloaded rows by seed before comparison and publication. The `O_EXCL` lock permanently records the single held-out attempt, including a failed attempt. Journal publication requires only the complete journal and a fresh output path.

The post-audit `scripts/w33_layout_generalization_run.py --publish-from-journal <journal_path> --out <json_path>` command rebuilds the statistical report with the frozen paired, Holm, disclosure, and decision functions. For verification, the publisher's output was captured in memory and compared with the existing `held_out.json`. All 150 contrast records, the ordered seed rows, the pooled disclosures, and the decisions matched exactly. The three existing files were read only, and their SHA-256 digests matched before and after verification. No held-out seed was rerun or refit. Journal publication reconstructs the fields supported by the rows, including completion order. Launch metadata such as worker count, niceness, freeze identity, and wall time is recorded separately where available.

### Held-out artifacts

Host R WSL1 Ubuntu, under `/var/tmp/tmt-w33-d52-layout-gen/`.

| Artifact | SHA-256 |
| --- | --- |
| `held_out.lock` | `2b34025fa06c2f56e2e098f86eafa3effb40cde8264cd4fc7339d48682d8435b` |
| `held_out.rows.jsonl` | `41ba603eb6fe4f1a5e20afe904fe14e056731133c05debe76f92334952c7528c` |
| `held_out.json` | `c27cbf9646624bfbf25b395786c9711545afeb6c3f462ecd7f48259a69fe5ece` |

### Frozen LF SHA-256 manifest

Commit `cb5d07433f4f6193fa996bd4d714a61f750f7e71`. The digests match the original lock and were independently checked against the Git blobs.

| File | LF SHA-256 |
| --- | --- |
| `src/tmt/model/w33_generalized_kv.py` | `df724ddacbdc148b06735f5a8d08ee89446a5816f15905a35e006153152d8e9b` |
| `src/tmt/runtime/w33_layout_generalization.py` | `d36e86229c2a13a607253d8641b806f06c6086b381c5f649c2058690b4d199fa` |
| `scripts/w33_layout_generalization_run.py` | `d804ad9d66ae6602473d9411f8f9d2b9ab310e5886fc532b22e477f15a8834bb` |
| `test/runtime/test_w33_layout_generalization.py` | `378ad5b47fbff96f6d6cc5f202a67114e610f2b9f5cc7ccc91ceb8ea3128cb76` |
| `docs/w33-d52-nonadjacent-layout-generalization-prereg.md` | `3820b6628295761e080298a8767e78475402c74376293b2e0b7d3c3394e4032c` |

### Post-audit code and pre-note report LF SHA-256

| File | LF SHA-256 |
| --- | --- |
| `src/tmt/runtime/w33_layout_generalization.py` | `adb9cd268ca864525d0a73a784618e0490410c2470282a48ad893698675f5f99` |
| `scripts/w33_layout_generalization_run.py` | `7f2d00cccb195154069814edf9f738df8f14899fe28daf2f09f91253457dbf9d` |
| `test/runtime/test_w33_layout_generalization.py` | `aa89bdb005abc1749b602d56733f3b230cdf9506bf5c1cb92dee0175ef4f1e74` |
| `docs/w33-d52-nonadjacent-layout-generalization.md` at `71e932be` | `bfec1470913f04368f89c6b38253cc19e10993a08b8f4712ccddeb1e4d1ecbaf` |

## Adjacent control

At load 0.40 the carried arm meets both practical targets: K16 retention 100% (1,536/1,536) and code writes 0/193,334. Revised retention is 97.07% (1,491/1,536). Recall given a hit is 100% in both cells. The same arm is at 100% on K8, K16, and unrevised at every load.

The context arm retains 0/1,536 K16 probes at every load. Its four-choice recall stays at 24.1–26.2%. On revised probes it retains 21/1,536 at load 0.40 and reads all 21. It writes 4.14% of eligible code bytes at that load (8,009/193,334), against the carried arm's zero. The paired K16 differences at 0.40 are −100 percentage points for retention and −75.7 for four-choice recall, both Holm-adjusted below 0.001.

## Broken adjacency

The carried arm retains 0/1,536 probes in every non-adjacent cell, including load 0.00. Four-choice recall stays between 24.2% and 25.9%. At load 0.40 its code-write rate is 0.400% on multi-byte separators (1,082/270,703) and 3.71% once distractors reuse uppercase identifiers (8,935/240,912).

Context code writes at load 0.40 are 1.72% (4,645/270,703) for multi-byte separators and 39.80% (95,892/240,912) under lexical overlap. Multi-byte retention barely moves from load 0.00 to 0.40 (K16 stays 32.88%). Overlap retention falls with the code load: K16 is 31.51%, 29.88%, then 28.45%.

At load 0.40 the context-minus-carried differences on K16 and revised are positive in both broken regimes for retention (+28.5 to +35.1 percentage points) and four-choice recall (+21.1 to +23.8). All eight Holm-adjusted p-values are below 0.001. The paired recall-given-hit tests are unavailable because the carried arm has no hits. On the probes the context arm did retain, pooled conditional recall is 98.2–99.4%.

## Decision

The adjacent carried targets are met. The context arm does not replace that arm on the layout the 1-byte address was built for. On both broken layouts it does improve retention and four-choice recall over the carried arm after Holm correction, and a retained slot is almost always read as the latest value. The paired conditional test cannot be declared, and the overlap regime misses the 1% code-write bar by a wide margin. Breaking both Wave 32b assumptions leaves a partial, layout-specific recovery rather than a uniform one.

## Post-Audit Dev Diagnostic

Only dev seeds 11, 22, and 33 were used. For each seed, the original 800-update, six-stream curriculum supplied the raw streams for the unit-count `ContextSurprise` writer and the top-12% cutoff. The diagnostic scored each byte with its frozen four-byte causal context, without fitting a neural model or running a benchmark job. It used the adjacent probe generator at all three loads, all four cells, and spans 48, 80, and 128, with 64 probes per span. The prefix ends at the query key, and offers are eligible when their positions are at least 24 bytes behind that key. Definition separators are the `~` marker and newline. Position zero has score 0, as in `ContextSurprise.offers`. The code category uses the generator's provenance.

| Dev seed | Top-12% cutoff (nats) |
| --- | --- |
| 11 | 2.9682896018051443 |
| 22 | 2.9718094666737658 |
| 33 | 2.9738504655261995 |

| Dev seed | Eligible byte class | Count | Min (nats) | Mean (nats) | Max (nats) | At or above cutoff |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | Definition digit | 26,709 | 0.1308203661197122 | 1.4008363326092554 | 3.7069646761450956 | 72 |
| 11 | Definition key | 26,736 | 0.5816546194532789 | 3.276450237987179 | 6.763950388247114 | 24,349 |
| 11 | Definition separator | 53,289 | 0.0 | 0.16344690278479146 | 20.110588600919503 | 1,038 |
| 11 | Code | 36,743 | 1.0114704170038514e-05 | 0.43172945186434436 | 13.62579989976023 | 1,464 |
| 22 | Definition digit | 26,769 | 0.06408522409414916 | 1.400255786867991 | 4.04148356065064 | 74 |
| 22 | Definition key | 26,796 | 0.26617371652001637 | 3.2759438876879217 | 7.512715366243278 | 24,259 |
| 22 | Definition separator | 53,430 | 0.0 | 0.1658074707383642 | 16.415641137922282 | 1,050 |
| 22 | Code | 37,257 | 7.301789366244099e-06 | 0.43471495173105745 | 14.024338951465426 | 1,563 |
| 33 | Definition digit | 26,580 | 0.051123971909669774 | 1.3995953861019916 | 3.77266520780501 | 66 |
| 33 | Definition key | 26,616 | 0.270113488339492 | 3.278647008086241 | 6.542888380465111 | 24,012 |
| 33 | Definition separator | 53,028 | 0.0 | 0.16715438920299985 | 22.513023700158303 | 1,045 |
| 33 | Code | 36,606 | 5.754820462693345e-06 | 0.43687486249348423 | 14.1273950529089 | 1,449 |

The K16 target digits had identical scores across the three loads within each seed. Counts below are per load.

| Dev seed | Min (nats) | Mean (nats) | Max (nats) | At or above cutoff |
| --- | --- | --- | --- | --- |
| 11 | 1.200981144368532 | 1.3980384600324423 | 1.6396742014503254 | 0/192 |
| 22 | 1.2353436597845833 | 1.3905732694531572 | 1.6166334300671168 | 0/192 |
| 33 | 1.2036953392748626 | 1.3801241729898883 | 1.632567476990972 | 0/192 |

K16 target scores cluster around ln(4), about 1.386 nats. The writer rejected all 1,728 eligible dev K16 target offers at the cutoff, before address or reader selection could determine their fate. This provides a mechanism for the held-out adjacent K16 result of 0/1,536 per load. The per-byte scores above come exclusively from dev probes.

## Full held-out metrics

Retention, four-choice recall, and recall given a hit are pooled ratios. Unrestricted recall is the mean of the equal-sized span rates across seeds. Cell-level code writes give the count over eligible code offers and the pooled rate. `N/A` denotes a zero denominator.

### Adjacent

| Load | Cell | Arm | Hits / probes | Retention | Four-choice recall | Unrestricted recall | Recall given a hit | Code writes / offers | Code-write rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/0 | N/A |
| 0.00 | K8 | Context | 0/1,536 | 0.0000% | 25.0651% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | K16 | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/0 | N/A |
| 0.00 | K16 | Context | 0/1,536 | 0.0000% | 24.8047% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | revised | Carried | 1,502/1,536 | 97.7865% | 97.7865% | 97.7865% | 100.0000% | 0/0 | N/A |
| 0.00 | revised | Context | 26/1,536 | 1.6927% | 25.5859% | 1.6927% | 100.0000% | 0/0 | N/A |
| 0.00 | unrevised | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/0 | N/A |
| 0.00 | unrevised | Context | 0/1,536 | 0.0000% | 24.8698% | 0.1953% | N/A | 0/0 | N/A |
| 0.15 | K8 | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/24,780 | 0.0000% |
| 0.15 | K8 | Context | 0/1,536 | 0.0000% | 24.8698% | 0.0000% | N/A | 795/24,780 | 3.2082% |
| 0.15 | K16 | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/19,272 | 0.0000% |
| 0.15 | K16 | Context | 0/1,536 | 0.0000% | 25.4557% | 0.0000% | N/A | 680/19,272 | 3.5284% |
| 0.15 | revised | Carried | 1,506/1,536 | 98.0469% | 98.0469% | 98.0469% | 100.0000% | 0/36,737 | 0.0000% |
| 0.15 | revised | Context | 28/1,536 | 1.8229% | 25.8464% | 1.9531% | 100.0000% | 1,387/36,737 | 3.7755% |
| 0.15 | unrevised | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/18,690 | 0.0000% |
| 0.15 | unrevised | Context | 0/1,536 | 0.0000% | 24.9349% | 0.4557% | N/A | 850/18,690 | 4.5479% |
| 0.40 | K8 | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/48,013 | 0.0000% |
| 0.40 | K8 | Context | 0/1,536 | 0.0000% | 24.0885% | 0.0000% | N/A | 1,744/48,013 | 3.6323% |
| 0.40 | K16 | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/36,435 | 0.0000% |
| 0.40 | K16 | Context | 0/1,536 | 0.0000% | 24.2839% | 0.0000% | N/A | 1,331/36,435 | 3.6531% |
| 0.40 | revised | Carried | 1,491/1,536 | 97.0703% | 97.0703% | 97.0703% | 100.0000% | 0/70,866 | 0.0000% |
| 0.40 | revised | Context | 21/1,536 | 1.3672% | 25.9766% | 1.4974% | 100.0000% | 2,971/70,866 | 4.1924% |
| 0.40 | unrevised | Carried | 1,536/1,536 | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 0/38,020 | 0.0000% |
| 0.40 | unrevised | Context | 0/1,536 | 0.0000% | 26.2370% | 0.1302% | N/A | 1,963/38,020 | 5.1631% |

### Multi-byte

| Load | Cell | Arm | Hits / probes | Retention | Four-choice recall | Unrestricted recall | Recall given a hit | Code writes / offers | Code-write rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | Carried | 0/1,536 | 0.0000% | 25.1302% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | K8 | Context | 730/1,536 | 47.5260% | 58.1380% | 28.1250% | 98.7671% | 0/0 | N/A |
| 0.00 | K16 | Carried | 0/1,536 | 0.0000% | 24.8698% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | K16 | Context | 505/1,536 | 32.8776% | 47.9818% | 26.3672% | 98.8119% | 0/0 | N/A |
| 0.00 | revised | Carried | 0/1,536 | 0.0000% | 24.8698% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | revised | Context | 538/1,536 | 35.0260% | 48.5677% | 18.3594% | 99.4424% | 0/0 | N/A |
| 0.00 | unrevised | Carried | 0/1,536 | 0.0000% | 24.4792% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | unrevised | Context | 526/1,536 | 34.2448% | 50.0651% | 22.8516% | 99.2395% | 0/0 | N/A |
| 0.15 | K8 | Carried | 0/1,536 | 0.0000% | 25.0651% | 0.0000% | N/A | 74/33,244 | 0.2226% |
| 0.15 | K8 | Context | 730/1,536 | 47.5260% | 58.1380% | 28.0599% | 98.7671% | 489/33,244 | 1.4709% |
| 0.15 | K16 | Carried | 0/1,536 | 0.0000% | 24.5443% | 0.0000% | N/A | 76/32,777 | 0.2319% |
| 0.15 | K16 | Context | 504/1,536 | 32.8125% | 47.9818% | 26.3021% | 98.8095% | 478/32,777 | 1.4583% |
| 0.15 | revised | Carried | 0/1,536 | 0.0000% | 24.4141% | 0.0000% | N/A | 148/37,189 | 0.3980% |
| 0.15 | revised | Context | 536/1,536 | 34.8958% | 48.5677% | 18.3594% | 99.4403% | 750/37,189 | 2.0167% |
| 0.15 | unrevised | Carried | 0/1,536 | 0.0000% | 25.5208% | 0.0000% | N/A | 129/37,633 | 0.3428% |
| 0.15 | unrevised | Context | 519/1,536 | 33.7891% | 50.0000% | 22.5911% | 99.2293% | 734/37,633 | 1.9504% |
| 0.40 | K8 | Carried | 0/1,536 | 0.0000% | 24.4141% | 0.0000% | N/A | 200/62,549 | 0.3197% |
| 0.40 | K8 | Context | 730/1,536 | 47.5260% | 58.0729% | 28.1250% | 98.7671% | 929/62,549 | 1.4852% |
| 0.40 | K16 | Carried | 0/1,536 | 0.0000% | 24.3490% | 0.0000% | N/A | 170/62,336 | 0.2727% |
| 0.40 | K16 | Context | 505/1,536 | 32.8776% | 47.9818% | 26.3672% | 98.8119% | 873/62,336 | 1.4005% |
| 0.40 | revised | Carried | 0/1,536 | 0.0000% | 24.6745% | 0.0000% | N/A | 361/72,258 | 0.4996% |
| 0.40 | revised | Context | 539/1,536 | 35.0911% | 48.5026% | 18.4245% | 99.4434% | 1,392/72,258 | 1.9264% |
| 0.40 | unrevised | Carried | 0/1,536 | 0.0000% | 24.2188% | 0.0000% | N/A | 351/73,560 | 0.4772% |
| 0.40 | unrevised | Context | 525/1,536 | 34.1797% | 50.0000% | 23.0469% | 99.2381% | 1,451/73,560 | 1.9725% |

### Lexical overlap

| Load | Cell | Arm | Hits / probes | Retention | Four-choice recall | Unrestricted recall | Recall given a hit | Code writes / offers | Code-write rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | Carried | 0/1,536 | 0.0000% | 25.0651% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | K8 | Context | 740/1,536 | 48.1771% | 60.8724% | 27.9948% | 98.2432% | 0/0 | N/A |
| 0.00 | K16 | Carried | 0/1,536 | 0.0000% | 24.6094% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | K16 | Context | 484/1,536 | 31.5104% | 47.5260% | 26.8229% | 99.5868% | 0/0 | N/A |
| 0.00 | revised | Carried | 0/1,536 | 0.0000% | 24.5443% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | revised | Context | 540/1,536 | 35.1562% | 50.1302% | 18.8151% | 99.2593% | 0/0 | N/A |
| 0.00 | unrevised | Carried | 0/1,536 | 0.0000% | 25.1953% | 0.0000% | N/A | 0/0 | N/A |
| 0.00 | unrevised | Context | 490/1,536 | 31.9010% | 48.6979% | 21.6146% | 99.1837% | 0/0 | N/A |
| 0.15 | K8 | Carried | 0/1,536 | 0.0000% | 25.9115% | 0.0000% | N/A | 940/25,604 | 3.6713% |
| 0.15 | K8 | Context | 571/1,536 | 37.1745% | 52.7344% | 24.6094% | 98.5989% | 11,544/25,604 | 45.0867% |
| 0.15 | K16 | Carried | 0/1,536 | 0.0000% | 24.7396% | 0.0000% | N/A | 986/25,823 | 3.8183% |
| 0.15 | K16 | Context | 459/1,536 | 29.8828% | 46.8099% | 28.7760% | 98.9107% | 9,980/25,823 | 38.6477% |
| 0.15 | revised | Carried | 0/1,536 | 0.0000% | 25.8464% | 0.0000% | N/A | 1,095/30,481 | 3.5924% |
| 0.15 | revised | Context | 471/1,536 | 30.6641% | 45.9635% | 21.0938% | 99.5754% | 12,983/30,481 | 42.5937% |
| 0.15 | unrevised | Carried | 0/1,536 | 0.0000% | 24.7396% | 0.0000% | N/A | 1,089/30,858 | 3.5291% |
| 0.15 | unrevised | Context | 436/1,536 | 28.3854% | 45.4427% | 22.1354% | 98.8532% | 13,218/30,858 | 42.8349% |
| 0.40 | K8 | Carried | 0/1,536 | 0.0000% | 25.3255% | 0.0000% | N/A | 2,031/55,381 | 3.6673% |
| 0.40 | K8 | Context | 503/1,536 | 32.7474% | 51.2370% | 24.4792% | 98.2107% | 23,382/55,381 | 42.2203% |
| 0.40 | K16 | Carried | 0/1,536 | 0.0000% | 24.6094% | 0.0000% | N/A | 2,044/55,254 | 3.6993% |
| 0.40 | K16 | Context | 437/1,536 | 28.4505% | 46.9401% | 30.9896% | 99.3135% | 19,579/55,254 | 35.4345% |
| 0.40 | revised | Carried | 0/1,536 | 0.0000% | 24.4792% | 0.0000% | N/A | 2,430/65,324 | 3.7199% |
| 0.40 | revised | Context | 451/1,536 | 29.3620% | 45.5729% | 23.2422% | 99.3348% | 26,444/65,324 | 40.4813% |
| 0.40 | unrevised | Carried | 0/1,536 | 0.0000% | 24.6745% | 0.0000% | N/A | 2,430/64,953 | 3.7412% |
| 0.40 | unrevised | Context | 414/1,536 | 26.9531% | 44.6615% | 24.2188% | 98.7923% | 26,487/64,953 | 40.7787% |

### Code writes pooled across cells

| Regime | Load | Arm | Writes / offers | Pooled rate | Seed-mean rate |
| --- | --- | --- | --- | --- | --- |
| Adjacent | 0.00 | Carried | 0/0 | N/A | N/A |
| Adjacent | 0.00 | Context | 0/0 | N/A | N/A |
| Adjacent | 0.15 | Carried | 0/99,479 | 0.0000% | 0.0000% |
| Adjacent | 0.15 | Context | 3,712/99,479 | 3.7314% | 3.7323% |
| Adjacent | 0.40 | Carried | 0/193,334 | 0.0000% | 0.0000% |
| Adjacent | 0.40 | Context | 8,009/193,334 | 4.1426% | 4.1423% |
| Multi-byte | 0.00 | Carried | 0/0 | N/A | N/A |
| Multi-byte | 0.00 | Context | 0/0 | N/A | N/A |
| Multi-byte | 0.15 | Carried | 427/140,843 | 0.3032% | 0.3026% |
| Multi-byte | 0.15 | Context | 2,451/140,843 | 1.7402% | 1.7400% |
| Multi-byte | 0.40 | Carried | 1,082/270,703 | 0.3997% | 0.3997% |
| Multi-byte | 0.40 | Context | 4,645/270,703 | 1.7159% | 1.7151% |
| Lexical overlap | 0.00 | Carried | 0/0 | N/A | N/A |
| Lexical overlap | 0.00 | Context | 0/0 | N/A | N/A |
| Lexical overlap | 0.15 | Carried | 4,110/112,766 | 3.6447% | 3.6437% |
| Lexical overlap | 0.15 | Context | 47,725/112,766 | 42.3222% | 42.3345% |
| Lexical overlap | 0.40 | Carried | 8,935/240,912 | 3.7088% | 3.7090% |
| Lexical overlap | 0.40 | Context | 95,892/240,912 | 39.8037% | 39.8021% |

## Full held-out paired contrasts

All estimates and two-sided 95% paired t confidence intervals are differences in proportions, context minus carried. CI bounds and p-values use the precision stored in the verified JSON. The CIs are individual 95% intervals. Holm correction applies to the p-values in the last column. `N/A` denotes an unavailable estimate under the preregistered complete-pair rule.

### Four-choice recall

| Regime | Load | Cell | Pairs | Mean difference | 95% CI lower | 95% CI upper | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adjacent | 0.00 | K8 | 8 | -0.7493489583333334 | -0.7768324361779262 | -0.7218654804887406 | 5.673875658101176e-11 | 1.7589014540113647e-09 |
| Adjacent | 0.00 | K16 | 8 | -0.751953125 | -0.7623455582855273 | -0.7415606917144727 | 6.14897189414818e-14 | 2.213629881893345e-12 |
| Adjacent | 0.00 | revised | 8 | -0.7220052083333334 | -0.74973396973605 | -0.6942764469306167 | 7.82850003677776e-11 | 2.1604340105973762e-09 |
| Adjacent | 0.00 | unrevised | 8 | -0.7513020833333334 | -0.7706003474677178 | -0.732003819198949 | 4.701649023129854e-12 | 1.551544177632852e-10 |
| Adjacent | 0.15 | K8 | 8 | -0.7513020833333334 | -0.7840316413890097 | -0.718572525277657 | 1.8884811171192437e-10 | 4.910050904510034e-09 |
| Adjacent | 0.15 | K16 | 8 | -0.7454427083333334 | -0.7681801408033798 | -0.7227052758632869 | 1.5637144879273458e-11 | 5.003886361367507e-10 |
| Adjacent | 0.15 | revised | 8 | -0.7220052083333334 | -0.7495379177047907 | -0.694472498961876 | 7.44977245033578e-11 | 2.1604340105973762e-09 |
| Adjacent | 0.15 | unrevised | 8 | -0.7506510416666666 | -0.7675050375733782 | -0.7337970457599551 | 1.834177337174318e-12 | 6.236202946392681e-11 |
| Adjacent | 0.40 | K8 | 8 | -0.7591145833333334 | -0.7876911833064253 | -0.7305379833602414 | 6.807188628261101e-11 | 2.0421565884783303e-09 |
| Adjacent | 0.40 | K16 | 8 | -0.7571614583333334 | -0.7716847790194854 | -0.7426381376471813 | 6.094807886192102e-13 | 2.1331827601672356e-11 |
| Adjacent | 0.40 | revised | 8 | -0.7109375 | -0.7440986752650366 | -0.6777763247349634 | 3.04336732664419e-10 | 7.608418316610475e-09 |
| Adjacent | 0.40 | unrevised | 8 | -0.7376302083333334 | -0.7658431400831164 | -0.7094172765835504 | 7.607370745716478e-11 | 2.1604340105973762e-09 |
| Multi-byte | 0.00 | K8 | 8 | 0.330078125 | 0.2657485311323567 | 0.3944077188676433 | 5.904750727978926e-06 | 2.2689922566732643e-05 |
| Multi-byte | 0.00 | K16 | 8 | 0.23111979166666669 | 0.1910133235151121 | 0.27122625981822124 | 2.6981289556796285e-06 | 1.8761157539862634e-05 |
| Multi-byte | 0.00 | revised | 8 | 0.23697916666666669 | 0.19748089078310943 | 0.27647744255022394 | 2.0526184854338097e-06 | 1.8761157539862634e-05 |
| Multi-byte | 0.00 | unrevised | 8 | 0.255859375 | 0.22769448574016093 | 0.28402426425983907 | 1.1941013507514987e-07 | 2.2399955172295577e-06 |
| Multi-byte | 0.15 | K8 | 8 | 0.3307291666666667 | 0.2651873479119569 | 0.39627098542137645 | 6.605136658957309e-06 | 2.2689922566732643e-05 |
| Multi-byte | 0.15 | K16 | 8 | 0.234375 | 0.19392808833862404 | 0.27482191166137593 | 2.598849079042668e-06 | 1.8761157539862634e-05 |
| Multi-byte | 0.15 | revised | 8 | 0.24153645833333334 | 0.21219409545145537 | 0.27087882121521134 | 2.3566065632088433e-07 | 4.006231157455034e-06 |
| Multi-byte | 0.15 | unrevised | 8 | 0.24479166666666669 | 0.21929563921651282 | 0.2702876941168206 | 8.145971691381222e-08 | 1.7106540551900567e-06 |
| Multi-byte | 0.40 | K8 | 8 | 0.3365885416666667 | 0.271380758811165 | 0.40179632452216835 | 5.672480641683161e-06 | 2.2689922566732643e-05 |
| Multi-byte | 0.40 | K16 | 8 | 0.236328125 | 0.19745626274423958 | 0.27519998725576045 | 1.8761157539862633e-06 | 1.8761157539862634e-05 |
| Multi-byte | 0.40 | revised | 8 | 0.23828125 | 0.20465370696908605 | 0.2719087930309139 | 6.597710345407576e-07 | 9.896565518111364e-06 |
| Multi-byte | 0.40 | unrevised | 8 | 0.2578125 | 0.23622854033980442 | 0.27939645966019555 | 1.7923599426968272e-08 | 4.301663862472385e-07 |
| Lexical overlap | 0.00 | K8 | 8 | 0.35807291666666663 | 0.3187292334541293 | 0.39741659987920397 | 1.1789450090681882e-07 | 2.2399955172295577e-06 |
| Lexical overlap | 0.00 | K16 | 8 | 0.22916666666666666 | 0.18838630408941293 | 0.2699470292439204 | 3.1988027556177277e-06 | 1.8761157539862634e-05 |
| Lexical overlap | 0.00 | revised | 8 | 0.255859375 | 0.22299046473051093 | 0.28872828526948907 | 3.4617166256621456e-07 | 5.538746601059433e-06 |
| Lexical overlap | 0.00 | unrevised | 8 | 0.23502604166666669 | 0.19775490290247344 | 0.27229718043085993 | 1.4633248494305814e-06 | 1.8451591262519193e-05 |
| Lexical overlap | 0.15 | K8 | 8 | 0.2682291666666667 | 0.24370787266413543 | 0.29275046066919796 | 3.300936475018314e-08 | 7.26206024504029e-07 |
| Lexical overlap | 0.15 | K16 | 8 | 0.220703125 | 0.1967475414294191 | 0.2446587085705809 | 1.0835337478819587e-07 | 2.1670674957639173e-06 |
| Lexical overlap | 0.15 | revised | 8 | 0.201171875 | 0.17119031913515895 | 0.23115343086484105 | 9.580332482463636e-07 | 1.3412465475449092e-05 |
| Lexical overlap | 0.15 | unrevised | 8 | 0.20703125 | 0.1719838711728064 | 0.2420786288271936 | 2.281053812230827e-06 | 1.8761157539862634e-05 |
| Lexical overlap | 0.40 | K8 | 8 | 0.25911458333333337 | 0.23575288441970832 | 0.2824762822469584 | 2.998102005399582e-08 | 6.895634612419038e-07 |
| Lexical overlap | 0.40 | K16 | 8 | 0.22330729166666669 | 0.18805282930743514 | 0.25856175402589826 | 1.419353174039938e-06 | 1.8451591262519193e-05 |
| Lexical overlap | 0.40 | revised | 8 | 0.2109375 | 0.17688972144200082 | 0.24498527855799918 | 1.6504578555439966e-06 | 1.8451591262519193e-05 |
| Lexical overlap | 0.40 | unrevised | 8 | 0.19986979166666669 | 0.15177876525519454 | 0.24796081807813883 | 2.3991047080186227e-05 | 2.3991047080186227e-05 |

### Unrestricted recall

| Regime | Load | Cell | Pairs | Mean difference | 95% CI lower | 95% CI upper | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adjacent | 0.00 | K8 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.00 | K16 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.00 | revised | 8 | -0.9609375 | -0.9777210399569608 | -0.9441539600430392 | 3.164049698998089e-13 | 8.54293418729484e-12 |
| Adjacent | 0.00 | unrevised | 8 | -0.998046875 | -1.0003004267379152 | -0.9957933232620847 | 1.911823343437425e-19 | 5.35310536162479e-18 |
| Adjacent | 0.15 | K8 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.15 | K16 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.15 | revised | 8 | -0.9609375 | -0.9795571658149602 | -0.9423178341850398 | 6.542481078465197e-13 | 1.635620269616299e-11 |
| Adjacent | 0.15 | unrevised | 8 | -0.9954427083333333 | -0.9969821772471307 | -0.9939032394195358 | 1.351819658727092e-20 | 4.055458976181276e-19 |
| Adjacent | 0.40 | K8 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.40 | K16 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.40 | revised | 8 | -0.9557291666666666 | -0.9737575805699887 | -0.9377007527633445 | 5.42247085768144e-13 | 1.4098424229971744e-11 |
| Adjacent | 0.40 | unrevised | 8 | -0.9986979166666666 | -1.000713554617383 | -0.99668227871595 | 8.71529345606278e-20 | 2.527435102258206e-18 |
| Multi-byte | 0.00 | K8 | 8 | 0.28125 | 0.1672282989305106 | 0.3952717010694894 | 0.0006418085521103209 | 0.0068281553378517395 |
| Multi-byte | 0.00 | K16 | 8 | 0.263671875 | 0.1807628112308465 | 0.3465809387691535 | 0.00013500336976802297 | 0.0030118118690833197 |
| Multi-byte | 0.00 | revised | 8 | 0.18359375 | 0.11320016165872833 | 0.2539873383412717 | 0.0004597418546486445 | 0.0068281553378517395 |
| Multi-byte | 0.00 | unrevised | 8 | 0.228515625 | 0.1313337919336006 | 0.3256974580663994 | 0.0008507065258080959 | 0.0068281553378517395 |
| Multi-byte | 0.15 | K8 | 8 | 0.2805989583333333 | 0.1657857129361024 | 0.39541220373056424 | 0.0006779126440984096 | 0.0068281553378517395 |
| Multi-byte | 0.15 | K16 | 8 | 0.2630208333333333 | 0.18040426196136522 | 0.3456374047053014 | 0.0001341012556612251 | 0.0030118118690833197 |
| Multi-byte | 0.15 | revised | 8 | 0.18359375 | 0.11331568731919653 | 0.2538718126808035 | 0.0004552103558567826 | 0.0068281553378517395 |
| Multi-byte | 0.15 | unrevised | 8 | 0.22591145833333334 | 0.1269209222912295 | 0.3249019943754372 | 0.0010123498849303723 | 0.0068281553378517395 |
| Multi-byte | 0.40 | K8 | 8 | 0.28125 | 0.1672282989305106 | 0.3952717010694894 | 0.0006418085521103209 | 0.0068281553378517395 |
| Multi-byte | 0.40 | K16 | 8 | 0.263671875 | 0.18171567899908353 | 0.34562807100091647 | 0.000125492161211805 | 0.0030118118690833197 |
| Multi-byte | 0.40 | revised | 8 | 0.18424479166666666 | 0.11194592536477531 | 0.256543657968558 | 0.0005284243507426118 | 0.0068281553378517395 |
| Multi-byte | 0.40 | unrevised | 8 | 0.23046875 | 0.13129198881371834 | 0.32964551118628166 | 0.0009113948168761767 | 0.0068281553378517395 |
| Lexical overlap | 0.00 | K8 | 8 | 0.2799479166666667 | 0.15255810984981716 | 0.4073377234835162 | 0.0012579425963931262 | 0.0068281553378517395 |
| Lexical overlap | 0.00 | K16 | 8 | 0.2682291666666667 | 0.1750145373228169 | 0.36144379601051646 | 0.00025221710298416135 | 0.0045399078537149045 |
| Lexical overlap | 0.00 | revised | 8 | 0.18815104166666666 | 0.10996654401858333 | 0.26633553931474996 | 0.0007426351103850237 | 0.0068281553378517395 |
| Lexical overlap | 0.00 | unrevised | 8 | 0.21614583333333334 | 0.12803993366547214 | 0.30425173300119457 | 0.0006628527547161005 | 0.0068281553378517395 |
| Lexical overlap | 0.15 | K8 | 8 | 0.24609375 | 0.14454213062537188 | 0.3476453693746281 | 0.0007127285940632023 | 0.0068281553378517395 |
| Lexical overlap | 0.15 | K16 | 8 | 0.2877604166666667 | 0.1977160540119476 | 0.3778047793213858 | 0.00013091839187247628 | 0.0030118118690833197 |
| Lexical overlap | 0.15 | revised | 8 | 0.2109375 | 0.13166712920815243 | 0.29020787079184757 | 0.0004071982617090245 | 0.006515172187344392 |
| Lexical overlap | 0.15 | unrevised | 8 | 0.22135416666666666 | 0.13644180447537513 | 0.3062665288579582 | 0.00046107136091174474 | 0.0068281553378517395 |
| Lexical overlap | 0.40 | K8 | 8 | 0.24479166666666666 | 0.14829332869931525 | 0.34129000463401804 | 0.0005430980428301874 | 0.0068281553378517395 |
| Lexical overlap | 0.40 | K16 | 8 | 0.3098958333333333 | 0.212420059966896 | 0.4073716066997706 | 0.00013528378801161886 | 0.0030118118690833197 |
| Lexical overlap | 0.40 | revised | 8 | 0.232421875 | 0.1510294428433332 | 0.3138143071566668 | 0.000264442085892429 | 0.0045399078537149045 |
| Lexical overlap | 0.40 | unrevised | 8 | 0.2421875 | 0.16509977858981675 | 0.3192752214101833 | 0.0001457920731672297 | 0.0030118118690833197 |

### Recall given a hit

| Regime | Load | Cell | Pairs | Mean difference | 95% CI lower | 95% CI upper | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adjacent | 0.00 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.00 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.00 | revised | 7 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.00 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.15 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.15 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.15 | revised | 7 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.15 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.40 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.40 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.40 | revised | 7 | N/A | N/A | N/A | N/A | N/A |
| Adjacent | 0.40 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.00 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.00 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.00 | revised | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.00 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.15 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.15 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.15 | revised | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.15 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.40 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.40 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.40 | revised | 0 | N/A | N/A | N/A | N/A | N/A |
| Multi-byte | 0.40 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.00 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.00 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.00 | revised | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.00 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.15 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.15 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.15 | revised | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.15 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.40 | K8 | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.40 | K16 | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.40 | revised | 0 | N/A | N/A | N/A | N/A | N/A |
| Lexical overlap | 0.40 | unrevised | 0 | N/A | N/A | N/A | N/A | N/A |

### Retention

| Regime | Load | Cell | Pairs | Mean difference | 95% CI lower | 95% CI upper | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adjacent | 0.00 | K8 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.00 | K16 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.00 | revised | 8 | -0.9609375 | -0.9768937497002828 | -0.9449812502997172 | 2.221384280965466e-13 | 5.997737558606758e-12 |
| Adjacent | 0.00 | unrevised | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.15 | K8 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.15 | K16 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.15 | revised | 8 | -0.9622395833333334 | -0.9806765198416993 | -0.9438026468249674 | 6.048645991942643e-13 | 1.5726479579050873e-11 |
| Adjacent | 0.15 | unrevised | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.40 | K8 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.40 | K16 | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Adjacent | 0.40 | revised | 8 | -0.95703125 | -0.9761886490093291 | -0.9378738509906709 | 8.215529952793563e-13 | 2.0538824881983907e-11 |
| Adjacent | 0.40 | unrevised | 8 | -1.0 | -1.0 | -1.0 | 0.0 | 0.0 |
| Multi-byte | 0.00 | K8 | 8 | 0.4752604166666667 | 0.396616088786859 | 0.5539047445464743 | 1.954491085647365e-06 | 5.863473256942095e-06 |
| Multi-byte | 0.00 | K16 | 8 | 0.3287760416666667 | 0.29557915160908715 | 0.3619729317242462 | 6.571774073262862e-08 | 1.0514838517220579e-06 |
| Multi-byte | 0.00 | revised | 8 | 0.3502604166666667 | 0.31091673345412935 | 0.389604099879204 | 1.3729320439775453e-07 | 1.1764323208143993e-06 |
| Multi-byte | 0.00 | unrevised | 8 | 0.3424479166666667 | 0.31013478216178203 | 0.37476105117155134 | 4.111053889628991e-08 | 7.399897001332184e-07 |
| Multi-byte | 0.15 | K8 | 8 | 0.4752604166666667 | 0.396616088786859 | 0.5539047445464743 | 1.954491085647365e-06 | 5.863473256942095e-06 |
| Multi-byte | 0.15 | K16 | 8 | 0.328125 | 0.2948822473047688 | 0.3613677526952312 | 6.726523057958007e-08 | 1.0514838517220579e-06 |
| Multi-byte | 0.15 | revised | 8 | 0.3489583333333333 | 0.3095974431734557 | 0.3883192234932109 | 1.4129443979639832e-07 | 1.1764323208143993e-06 |
| Multi-byte | 0.15 | unrevised | 8 | 0.337890625 | 0.3088731381481132 | 0.3669081118518868 | 2.1389807668023383e-08 | 4.2779615336046766e-07 |
| Multi-byte | 0.40 | K8 | 8 | 0.4752604166666667 | 0.396616088786859 | 0.5539047445464743 | 1.954491085647365e-06 | 5.863473256942095e-06 |
| Multi-byte | 0.40 | K16 | 8 | 0.3287760416666667 | 0.29557915160908715 | 0.3619729317242462 | 6.571774073262862e-08 | 1.0514838517220579e-06 |
| Multi-byte | 0.40 | revised | 8 | 0.3509114583333333 | 0.3115548692050109 | 0.3902680474616557 | 1.3585163146419987e-07 | 1.1764323208143993e-06 |
| Multi-byte | 0.40 | unrevised | 8 | 0.341796875 | 0.31118947189778695 | 0.37240427810221305 | 2.859902205192635e-08 | 5.433814189866007e-07 |
| Lexical overlap | 0.00 | K8 | 8 | 0.4817708333333333 | 0.42915792067219494 | 0.5343837459944717 | 1.1302536366065837e-07 | 1.1302536366065838e-06 |
| Lexical overlap | 0.00 | K16 | 8 | 0.3151041666666667 | 0.27996031813091155 | 0.3502480152024218 | 1.3071470231271103e-07 | 1.1764323208143993e-06 |
| Lexical overlap | 0.00 | revised | 8 | 0.3515625 | 0.31680613682841696 | 0.38631886317158304 | 5.6784337218311306e-08 | 9.653337327112922e-07 |
| Lexical overlap | 0.00 | unrevised | 8 | 0.3190104166666667 | 0.2974578518735036 | 0.34056298145982977 | 4.03273451676008e-09 | 9.678562840224192e-08 |
| Lexical overlap | 0.15 | K8 | 8 | 0.3717447916666667 | 0.33308252983633224 | 0.41040705349700113 | 8.064194355435663e-08 | 1.0514838517220579e-06 |
| Lexical overlap | 0.15 | K16 | 8 | 0.298828125 | 0.2681323567825537 | 0.3295238932174463 | 7.401266842886426e-08 | 1.0514838517220579e-06 |
| Lexical overlap | 0.15 | revised | 8 | 0.306640625 | 0.2841426981680834 | 0.3291385518319166 | 7.16068236396932e-09 | 1.5037432964335572e-07 |
| Lexical overlap | 0.15 | unrevised | 8 | 0.2838541666666667 | 0.26316726544806524 | 0.30454106788526814 | 6.834180515060651e-09 | 1.5035197133133432e-07 |
| Lexical overlap | 0.40 | K8 | 8 | 0.3274739583333333 | 0.29419557839540894 | 0.3607523382712577 | 6.870363559125998e-08 | 1.0514838517220579e-06 |
| Lexical overlap | 0.40 | K16 | 8 | 0.2845052083333333 | 0.251925988790635 | 0.31708442787603164 | 1.5681558328581164e-07 | 1.1764323208143993e-06 |
| Lexical overlap | 0.40 | revised | 8 | 0.2936197916666667 | 0.2729410751768598 | 0.3142985081564736 | 5.385718392390853e-09 | 1.2387152302498962e-07 |
| Lexical overlap | 0.40 | unrevised | 8 | 0.26953125 | 0.23824013432866498 | 0.300822365671335 | 1.7238998083485696e-07 | 1.1764323208143993e-06 |

### Code-write rate

| Regime | Load | Cell | Pairs | Mean difference | 95% CI lower | 95% CI upper | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adjacent | 0.15 | pooled | 8 | 0.037323480771032064 | 0.03633964084813997 | 0.03830732069392416 | 5.634579601092327e-12 | 2.8172898005461638e-11 |
| Adjacent | 0.40 | pooled | 8 | 0.04142326722212236 | 0.04060637927947342 | 0.0422401551647713 | 7.399621505100833e-13 | 4.4397729030605e-12 |
| Multi-byte | 0.15 | pooled | 8 | 0.014374023687266247 | 0.012814785152907827 | 0.015933262221624667 | 1.0789910226872605e-07 | 1.0789910226872605e-07 |
| Multi-byte | 0.40 | pooled | 8 | 0.013154403270523512 | 0.011923087014471713 | 0.014385719526575311 | 3.8885506775883175e-08 | 7.777101355176635e-08 |
| Lexical overlap | 0.15 | pooled | 8 | 0.3869079042462851 | 0.3741580253162207 | 0.3996577831763494 | 2.684688003203916e-11 | 1.0738752012815664e-10 |
| Lexical overlap | 0.40 | pooled | 8 | 0.36093027124760924 | 0.3460546058265275 | 0.375805936668691 | 1.2821580983694109e-10 | 3.8464742951082326e-10 |
