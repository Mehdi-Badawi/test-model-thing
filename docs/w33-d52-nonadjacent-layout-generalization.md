# Wave 33 D#52 non-adjacent layout results

The carried 1-byte arm still solves the adjacent control and drops to zero retention as soon as the key is no longer the byte before the value. A rarity-weighted four-byte context arm recovers about a third of those non-adjacent targets and reads a retained value correctly, but it does not keep the adjacent solution and it admits code once identifier bytes overlap. The preregistered paired test of recall given a hit is unavailable on the broken layouts because the carried arm retained no probes there.

## Design

Eight held-out seeds, three regimes, and three code loads produced 55,296 probes per arm. The fits took 528.9 seconds on four workers on Host R WSL1 Ubuntu. Both banks hold 16 slots outside a 24-byte window. The base model has 42,646 parameters. The context reader adds 32,898 parameters and no learned writer parameters. The carried reader has the same 32,898 count; the bag uses those embeddings instead of adding a second tensor. Training surprise cutoffs were 2.962 to 2.984. [Preregistration](w33-d52-nonadjacent-layout-generalization-prereg.md)

Holm uses paired within-seed rates with seven degrees of freedom. Recall, unrestricted recall, recall given a hit, and retention are families of 36. The code-write family has 6 tests. Pooled count ratios match the seed means for recall and retention because every seed has 192 probes in a cell. Code-write seed means and pooled ratios differ by less than 0.02 percentage points. The tables below use the pooled ratios. Conditional recall pools correct hits over hits.

The runner fsynced all eight rows to `/var/tmp/tmt-w33-d52-layout-gen/held_out.rows.jsonl`, then raised because it compared completion order with the sorted seed list. `/var/tmp/tmt-w33-d52-layout-gen/held_out.json` was published from that journal with the frozen contrast functions. No seed was refit.

## Adjacent control

At load 0.40 the carried arm meets both practical targets: K16 retention 100% (1,536/1,536) and code writes 0/193,334. Revised retention is 97.07% (1,491/1,536). Recall given a hit is 100% in both cells. The same arm is at 100% on K8, K16, and unrevised at every load.

The context arm retains 0/1,536 K16 probes at every load. Its four-choice recall stays at 24.1–26.2%. On revised probes it retains 21/1,536 at load 0.40 and reads all 21. It writes 4.14% of eligible code bytes at that load (8,009/193,334), against the carried arm's zero. The paired K16 differences at 0.40 are −100 percentage points for retention and −75.7 for four-choice recall, both Holm-adjusted below 0.001.

## Broken adjacency

The carried arm retains 0/1,536 probes in every non-adjacent cell, including load 0.00. Four-choice recall stays between 24.2% and 25.9%. At load 0.40 its code-write rate is 0.400% on multi-byte separators (1,082/270,703) and 3.71% once distractors reuse uppercase identifiers (8,935/240,912).

| Load | Regime | Cell | Context retained | Context recall | Context given hit | Carried recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0.40 | multi-byte | K8 | 47.53% (730) | 58.07% | 98.77% | 24.41% |
| 0.40 | multi-byte | K16 | 32.88% (505) | 47.98% | 98.81% | 24.35% |
| 0.40 | multi-byte | revised | 35.09% (539) | 48.50% | 99.44% | 24.67% |
| 0.40 | multi-byte | unrevised | 34.18% (525) | 50.00% | 99.24% | 24.22% |
| 0.40 | overlap | K8 | 32.75% (503) | 51.24% | 98.21% | 25.33% |
| 0.40 | overlap | K16 | 28.45% (437) | 46.94% | 99.31% | 24.61% |
| 0.40 | overlap | revised | 29.36% (451) | 45.57% | 99.33% | 24.48% |
| 0.40 | overlap | unrevised | 26.95% (414) | 44.66% | 98.79% | 24.67% |

Context code writes at load 0.40 are 1.72% (4,645/270,703) for multi-byte separators and 39.80% (95,892/240,912) under lexical overlap. Multi-byte retention barely moves from load 0.00 to 0.40 (K16 stays 32.88%). Overlap retention falls with the code load: K16 is 31.51%, 29.88%, then 28.45%.

At load 0.40 the context-minus-carried differences on K16 and revised are positive in both broken regimes for retention (+28.5 to +35.1 percentage points) and four-choice recall (+21.1 to +23.8). All eight Holm-adjusted p-values are below 0.001. The paired recall-given-hit tests are unavailable: the carried arm has no hits, so those eight contrasts stay in the family without a seed difference. On the probes the context arm did retain, pooled conditional recall is 98.2–99.4%.

## Decision

The adjacent carried targets are met. The context arm does not replace that arm on the layout the 1-byte address was built for. On both broken layouts it does improve retention and four-choice recall over the carried arm after Holm correction, and a retained slot is almost always read as the latest value. The paired conditional test cannot be declared, and the overlap regime misses the 1% code-write bar by a wide margin. Breaking both Wave 32b assumptions leaves a partial, layout-specific recovery rather than a uniform one.
