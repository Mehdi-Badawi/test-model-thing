# Token-level MaxSim prose router on MLX Metal

The code and tests were frozen at `a97cfc4056a71937e48fd7a2245170dd05cb07bd` before the held-out run. The runner checked `HEAD == --freeze` and a clean non-ignored tree before and after evaluation; both checks succeeded. All six configurations used MLX 0.32.5 on `Device(gpu, 0)` on an Apple M1. Development used seeds 11 and 22; held-out used 407, 418 and 429. The latter seed values do not appear as experiment seeds in the preceding checked-out project files. The full Metal suite passed before freeze (313 passed in 49.33 seconds) and after evaluation (313 passed in 47.03 seconds), with no failures or skips.

The router reached 91/96 and 93/96 correct held-out paraphrase slot assignments at dimensions 256 and 512 respectively. These counts measure token matching against enrolled name bags. It also activated for 8/48 trained-OOD and 12/48 untrained-OOD names at **each** dimension. The same names are paired across dimensions, so these are not independent samples. The experiment measures matching on synthetic templates with overlapping enrolled and OOD cosine distributions. Multiple OOD names score as highly as enrolled names. The Wave 20 whole-prompt result and these results use different datasets and should not be interpreted as a controlled head-to-head comparison.

## Protocol

The model uses the repository's BPE implementation with a small vocabulary built from shared lowercase English word pieces. Every generated name is at least two BPE tokens. Names are combinations of those pieces: all 15 groups (enrollment, trained OOD and untrained OOD for each of five seeds) are pairwise disjoint as complete names, and a unit test verifies this and token counts. The BPE vocabulary is built from the shared pieces before the split, so held-out subwords are not unseen; the test is about unseen **combinations**, not unseen token embeddings. The three Save, three Read and three paraphrase templates vary entity position and length, but are generated templates, not an external prose corpus.

Warmup contains Save and Read prose with the 16 trained-OOD names, plus generic prose covering the templates and value symbols. Each trained name was actually presented at least 16 times per configuration. For each name the experiment verifies that at least one of its input token embeddings moved by more than `1e-7` beyond a common decay factor measured on a token absent from warmup. Minimum measured movement across the six configurations was 0.1723. This confirms movement of the represented subwords, not that the network learned a semantic representation of every complete name. Untrained-OOD names were absent as complete names from warmup and enrollment; their subwords can have been trained in other names or prose.

The background bank consists of token vectors from generic **warmup** prose, without entity annotations. For this experiment each token vector is the frozen input embedding minus the stop-token embedding, normalized to unit length. This is a context-independent contrast, not a contextual language understanding claim. Tokens with background cosine at least 0.90 are suppressed; up to four remaining tokens with lowest background similarity form each enrollment bag. Farthest-first clustering assigns bags to four slots without entity labels. For each enrollment token, MaxSim finds its best query-token cosine; the bag score is their mean minus 0.25 times the corresponding mean query-to-background cosine. A score of at least 0.80 activates the best bag's slot. No whole-prompt vector, byte-position parser or key-to-slot lookup is used. If suppression removes all tokens, the row cannot activate. Exact token similarities and shared fragments can still cause false positives.

The router is template-invariant by construction for these prompts. All template words are represented in the background bank and suppressed, and token features depend only on token identity, ignoring context. The `Save`, `Read`, and `Paraphrase` counts therefore match by construction.

The continual-learning task uses 32 enrolled names. Each of eight nights assigns a changing four-way value, with Save and Read training documents and paraphrase evaluation prompts. The three methods receive the same 16 optimizer updates and the same real-token sequence each night: 11,228 tokens for seed 407, 11,212 for 418, and 11,252 for 429. The adapter freezes the base and normalizes loss per occupied slot; Online updates the full model; Selective LwF updates the full model with a teacher snapshot taken at the start of each night and KL only at positions where the teacher predicts the target. Thus equal update and token counts do not imply equal compute, parameters, loss weighting, or active adapter tokens. In seed 429 the adapter had 10,940 active tokens per night; the other seeds had all tokens active. Base parameter counts were 1,029,588 and 3,631,572 at dimensions 256 and 512; the rank-8, four-slot readout adds 23,168 and 31,360 parameters respectively.

Training gates are non-causal at the token level. The router reads the full document, including tokens later than a given prediction position, and applies one gate to the whole row. The background bank suppresses the four value digits (`1` through `4`). A CPU unit test checks that the digits alone never activate a training gate and that inserting them into Save and Read rows leaves the gates unchanged.

Each arm used a three-candidate development grid. The selection criterion was mean post-training current-value recall over all eight nights and the two dev seeds, with the lower learning rate breaking ties. Adapter candidates used learning rates 0.0015, 0.003 and 0.006; Online used the same; Selective LwF paired those rates with weights 0.25, 1 and 4. The selected `(learning rate, LwF weight)` pairs were:

| Dimension | Adapter | Online | Selective LwF |
|---:|---:|---:|---:|
| 256 | (0.0015, 0) | (0.0015, 0) | (0.0015, 0.25) |
| 512 | (0.003, 0) | (0.0015, 0) | (0.0015, 0.25) |

For router calibration, both background cutoffs 0.90 and 0.98 gave the same counts at the tested thresholds. Each entry below is `correct paraphrases / trained OOD active / untrained OOD active` out of `32 / 16 / 16`; Save and Read correct counts matched paraphrase counts in these dev runs. The 0.80 threshold preserved the best tested routing counts while reducing OOD activation relative to 0.70.

| Dimension / dev seed | Threshold 0.50 | 0.70 | 0.80 | 0.90 |
|---|---:|---:|---:|---:|
| 256 / 11 | 30 / 13 / 15 | 30 / 1 / 3 | 30 / 1 / 3 | 0 / 0 / 0 |
| 256 / 22 | 30 / 14 / 14 | 30 / 0 / 2 | 30 / 0 / 2 | 0 / 0 / 0 |
| 512 / 11 | 31 / 16 / 15 | 31 / 5 / 6 | 31 / 1 / 3 | 13 / 0 / 2 |
| 512 / 22 | 30 / 16 / 15 | 30 / 10 / 10 | 30 / 0 / 2 | 15 / 0 / 2 |

## Held-out routing and cosine distributions

Correct means an active gate chose the slot assigned to that name's enrollment bag. Trained and untrained OOD counts are activations in the respective 16-name pool. The `Save` column is an **in-sample self-match**. `routing_report` uses index offset `0` for `Save`, so these queries use the exact enrollment text. The 4/32 misses for seed 418 at dimension 256 reflect shared-fragment collisions even in-sample.

| Dimension | Seed | Save | Read | Paraphrase | Trained OOD active | Untrained OOD active |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 407 | 32/32 | 32/32 | 32/32 | 2/16 | 2/16 |
| 256 | 418 | 28/32 | 28/32 | 28/32 | 0/16 | 4/16 |
| 256 | 429 | 31/32 | 31/32 | 31/32 | 6/16 | 6/16 |
| 512 | 407 | 32/32 | 32/32 | 32/32 | 2/16 | 2/16 |
| 512 | 418 | 30/32 | 30/32 | 30/32 | 0/16 | 4/16 |
| 512 | 429 | 31/32 | 31/32 | 31/32 | 6/16 | 6/16 |

These are distributions of the **unpenalized bag MaxSim cosine**, not the background-adjusted activation score. For in-slot queries, the statistic is the best bag cosine in the assigned slot. For OOD, it is the best bag cosine over all slots. The p95 uses linear interpolation. A missing in-slot value means all relevant tokens were suppressed; it is not substituted with an artificial cosine. Float rounding can make a computed cosine exceed 1 by approximately `1e-7`.

| Dimension | Seed | Paraphrase in-slot min / median | Missing | Trained OOD max / p95 | Untrained OOD max / p95 |
|---:|---:|---:|---:|---:|---:|
| 256 | 407 | 1.0000 / 1.0000 | 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 256 | 418 | 1.0000 / 1.0000 | 0 | 0.8450 / 0.8450 | 1.0000 / 1.0000 |
| 256 | 429 | 1.0000 / 1.0000 | 1 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 512 | 407 | 1.0000 / 1.0000 | 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 512 | 418 | 1.0000 / 1.0000 | 0 | 0.8990 / 0.8956 | 1.0000 / 1.0000 |
| 512 | 429 | 1.0000 / 1.0000 | 1 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |

## Eight-night results

Percentages average the 24 seed/night observations per dimension. Current recall uses paraphrase prompts after each night's training; previous recall evaluates the immediately preceding value after training. Four-way chance is 25%. Night zero's previous value is the synthetic preceding value, not a separately measured pretrained fact.

| Dimension | Method | Current before | Current after | Previous after |
|---:|---|---:|---:|---:|
| 256 | Adapter | 22.01% | 32.81% | 28.65% |
| 256 | Online | 25.39% | 24.74% | 24.22% |
| 256 | Selective LwF | 24.74% | 25.00% | 24.35% |
| 512 | Adapter | 22.14% | 35.94% | 22.66% |
| 512 | Online | 24.61% | 25.26% | 24.61% |
| 512 | Selective LwF | 24.74% | 25.13% | 24.48% |

Adapter current-value recall was 32.81% at dimension 256 and 35.94% at dimension 512, compared with near-chance baselines of 24.74%–25.26%. Observations across nights are correlated within each of the three held-out seeds. No confidence intervals or statistical significance tests were computed for this comparison. Adapter recall remains well below the routing ceiling of 91/96 and 93/96 correct slots, respectively. The baselines match update and token budgets. Compute and total parameter counts differ.

All 48 adapter/night checks compared base parameters with the frozen warmup reference and compared detached logits on the evaluation prompts; every maximum absolute difference was exactly `0.0`. These results are limited to this synthetic repeated-revision task; the low recall and matched OOD cosines do not establish an effective general-purpose router or continual-learning method.

## Reproduction and provenance

Run from the freeze commit in a clean checkout with MLX and pytest installed. Experiment outputs are exclusive-create and `runs/` is ignored. The routing diagnostic below uses custom thresholds from `0.50` through `0.90`. The `diagnose()` defaults span `0.4` through `0.8`.

```sh
mkdir -p runs
python - <<'PY'
import json

from tmt.runtime.metal_maxsim_prose import diagnose

with open('runs/new-routing-diagnostics.jsonl', 'x') as out:
    for dim in (256, 512):
        for seed in (11, 22):
            result = diagnose(dim, seed, suppressions=(0.90, 0.98),
                              thresholds=(0.50, 0.60, 0.70, 0.80, 0.90))
            print(json.dumps(result, allow_nan=False), file=out)
PY
python -m tmt.runtime.metal_maxsim_prose_nights --output runs/new-dev.jsonl --seeds 11 22 --sweep
python -m tmt.runtime.metal_maxsim_prose_nights --output runs/new-heldout.jsonl --seeds 407 418 429 --freeze a97cfc4056a71937e48fd7a2245170dd05cb07bd
python -m pytest -q
```

The held-out sampler took 99 approximately one-second process-list samples across 104.21 seconds. Commands matching an MLX/Metal/pytest/TemporalWiki pattern appeared in 90 samples, excluding the experiment and sampler processes; TemporalWiki appeared in zero. Command-line matching can include unrelated processes or paths, misses other GPU clients, and does not demonstrate GPU utilization. Development was also contested by a separate TemporalWiki process. No throughput comparison is claimed.

SHA-256 hashes below identify the measured local artifacts; timings in JSON and logs mean reruns need not have the same hashes. The dev files were produced during development before the final addition of warmup count reporting and the batched scorer; the batched scorer was checked against pairwise MaxSim and the dev routing decisions were unchanged. The frozen held-out data were produced by the exact code commit above. The Metal `runs/` artifacts are local and untracked. The reported Metal results and freeze checks are a local run attestation. Independent verification of the artifact digests requires access to the original files.

| Artifact | SHA-256 |
|---|---|
| `src/tmt/runtime/metal_maxsim.py` | `4d04f59f6a1e0d5505f035e782e982a1f877a2dffb334a11195dce27e3bc129a` |
| `src/tmt/runtime/metal_maxsim_prose.py` | `c1b78cdbf71119ee8653ad9ec78f54317b6ba621de4b662309444841f6bcb835` |
| `src/tmt/runtime/metal_maxsim_prose_nights.py` | `7851078cc2a26c7988fe13387f01f477e4d3b702db1881c78fa9490b53748588` |
| `test/runtime/test_metal_maxsim.py` | `d018fde3585712e167fb5b13e2e87c21470db11a990029cba842d25533758799` |
| `runs/maxsim-dev-final.jsonl` | `fbd22da6663b4bbe218a75259a31c5181d844b5f0859f6611b00c879580c38c8` |
| `runs/maxsim-sweep.jsonl` | `34c56702ecf3a3de2ef3376162a065205c019a40ea4d74bf75123bdf60e6cbf8` |
| `runs/maxsim-heldout.jsonl` | `bd1ac3b10d666bf6a29fa39f5397fc85ba81a1bc0a2b03675f9af6eaf7dc0914` |
| `runs/sample_maxsim.py` | `e5b5322527ecd6b4102ab7e4ca6f54eab0aeb8994fbce61607a1d0ad6e77cd6c` |
| `runs/maxsim-heldout.log` | `4797ff1082f2435f83ec1ad791fdd1d7893b36662e7bd7bbcddcc04ae9b0c1ec` |
| `runs/maxsim-process-samples.json` | `fe715fce97eac556047f8b4327c8df76f927f0a25fec18cdffcb8ecc491126d9` |
| `runs/maxsim-pytest.log` | `00c865d4fe28894e4f61520c2d535a4c25231c7d562decebdf22ee1df2e4657c` |
| `runs/maxsim-post-pytest.log` | `0082070c9782f0133587450bfa3dbfcb59cb1591cc89b0ad9a971cf73e6451ea` |

The inherited commits `84cfb17`, `f9e217d`, `e50a855`, `7519f31` and `30b1762` have `.local` author or committer domains. An upstream PR requires a separately owner-authorized squash that covers all five ancestors. The remediation commit uses the noreply identity.

Claude audit `R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER` reviewed `479e276654bbae8aa039ff8bec980e2e83c94642` and returned **APPROVED WITH RESERVATIONS**, with zero critical or high findings, three medium findings (`M1`–`M3`), and four low findings (`L1`–`L4`). Its Host R CPU run reported `289 passed, 24 skipped [Metal], 0 failed in 797.03s`.
