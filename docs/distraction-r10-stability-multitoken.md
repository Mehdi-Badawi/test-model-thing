# Wave 21 R10 stability and multi-token wrapper audit

Base `3ec32ce23397b5ad303f4ff87ffbe997aa78509f` from `origin/feat/jack-r10-content-gate`. Implementation and unit-test freeze `86e04a3f6764be1b6d11a44871539fb586f7921f`.

This follow-up evaluates M1, M2, L1, and L2 from R-AUDIT-CLAUDE-R10-CONTENT-GATE. [Parent audit and benchmark](distraction-r10-content-gate.md#verification-artifacts)

## Acceptance at 10x

| Check | Threshold | Dev | Fresh held-out | Held-out outcome |
| --- | --- | --- | --- | --- |
| Hard stable recall, lowest seed | 95% | 100.00% | 90.00% | Missed |
| Hard IFR, mean of seeds | 0.9500 | 1.0795 | 1.1727 | Met |
| Mixed fixed-answer chatter rejection, lowest seed | 99.5% | 100.00% | 99.58% | Met |
| Mixed novel recall, lowest seed | 75% | 100.00% | 100.00% | Met |

Seed 451 missed the 95% Hard 10x stable-recall floor. Its recall rose from 70.00% with R10 to 90.00% with R10-stable. M1 remains open on the per-seed recall criterion.

R10-stable bundles matched caps, balanced focus replay, a `0.60x` peak stream learning rate, and the cadence gate. All comparators retain the `1.0x` learning-rate setting. The held-out comparison cannot isolate which change drove seed 451's 70.00% to 90.00% recovery. It included no single-factor ablation such as `R10 @ 0.60x` or `R10-stable @ 1.0x`. [Stream learning-rate implementation](../src/tmt/runtime/distraction_benchmark.py#L332-L336)

Seed 451 started at 87.50% stable recall at 0x. With R10-stable, stable NLL fell from 0.2480 to 0.1314 and the chatter likelihood gap fell by 0.0604 nats. These changes explain its 1.1238 IFR alongside the 90.00% recall result.

### Development seeds at 10x

| Seed | Hard stable recall, R10-stable | Hard stable recall, R10 | Hard IFR, R10-stable | Hard IFR, R10 | Mixed stable recall | Mixed fixed-answer rejection | Mixed novel recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 100.00% | 100.00% | 1.0542 | 1.0480 | 100.00% | 100.00% | 100.00% |
| 22 | 100.00% | 100.00% | 1.1030 | 1.1500 | 100.00% | 100.00% | 100.00% |
| 33 | 100.00% | 100.00% | 1.0814 | 0.8169 | 95.00% | 100.00% | 100.00% |

### Held-out seeds at 10x

Mixed stable recall had a minimum of 90.00% on seed 462. Both M2 thresholds were met on every held-out seed for these benchmark generators. The cadence gate assumes alignment with `CYCLE_RECORDS` boundaries. Unrelated claims with the same cadence would be admitted if they also meet the answer-share and competing-neighbor checks. No cadence-matched adversarial chatter control was run.

| Seed | Hard stable recall, R10-stable | Hard stable recall, R10 | Hard IFR, R10-stable | Hard IFR, R10 | Mixed stable recall | Mixed fixed-answer rejection | Mixed novel recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 440 | 100.00% | 100.00% | 1.3020 | 1.3003 | 100.00% | 100.00% | 100.00% |
| 451 | 90.00% | 70.00% | 1.1238 | 0.3755 | 100.00% | 100.00% | 100.00% |
| 462 | 95.00% | 97.50% | 1.2372 | 1.2437 | 90.00% | 100.00% | 100.00% |
| 473 | 100.00% | 100.00% | 1.0422 | 1.0510 | 100.00% | 99.58% | 100.00% |
| 484 | 100.00% | 100.00% | 1.1581 | 1.1759 | 100.00% | 100.00% | 100.00% |

## What changed

**M1.** R10-stable uses the matched caps of 12 wake and six recent sleep arrivals. Remaining slots replay focus claims. Sleep rotates through the remaining focus claims to bound the gap between replays, and uses the original frozen-teacher KL objective. A conflicting assertion must earn a paid slot before the previous answer leaves the replay pool. The stream optimizer resumes from the same focused parameters and optimizer state.

**M2.** R10-stable retains the existing answer-share and competing-neighbor checks. A single-view claim in a neighborhood with at least six other unfamiliar entities that have repeated one answer needs additional evidence across 24-arrival cycles. The same claim must occupy at least 23 of the last 32 cycles, or recur in 12 consecutive cycles sampled at a fixed stride of one or two. The gate reads arrival order and parsed assertions. Partition labels enter the audit and scoring.

**L2.** Both body grammars are matched against the right edge of the prompt. The wrapper audit varies the prefix from one to four tokens, including body lexemes in the prefix. Malformed prompts consume an arrival position, advance the bounded evidence window, and abstain. Accepted assertions use the same nine-target-token canonical form in training.

### Development selection

Only seeds 11, 22, and 33 informed selection. The first cadence variant applied the cycle requirement to all single-view unfamiliar claims and used rotated replay at the original learning rate. It rejected all Mixed fixed-answer chatter and recovered 100% Mixed novel recall at 10x. Hard 10x stable recall fell to 80% on seed 33 and Hard mean IFR was 0.9310. The follow-up variants applied the cadence requirement to crowded neighborhoods. The selected variant met the four 10x thresholds and had the highest worst-seed Hard IFR of the candidates that met them. The 35% learning-rate variant had 100% Mixed stable recall on dev at 5x and 10x. The selected variant had 87.5% on its weakest Mixed dev seed at 5x.

| Dev variant | Lowest Hard stable recall | Mean Hard IFR | Lowest Hard IFR | Lowest Mixed stable recall | Lowest Mixed fixed-answer rejection | Lowest Mixed novel recall |
| --- | --- | --- | --- | --- | --- | --- |
| Cadence in all neighborhoods, rotated replay | 80.0% | 0.9310 | 0.6358 | 92.5% | 100.0% | 100.0% |
| Crowded-neighborhood cadence, original learning rate | 100.0% | 1.0469 | 0.9584 | 95.0% | 100.0% | 100.0% |
| Crowded-neighborhood cadence, 35% learning rate | 100.0% | 1.0253 | 0.9376 | 100.0% | 100.0% | 100.0% |
| Crowded-neighborhood cadence, 60% learning rate, rotated replay | 100.0% | 1.0795 | 1.0542 | 95.0% | 100.0% | 100.0% |

## Wrapper invariance and FirstToken control

The schedule audit covers Standard, Hard, Mixed, cross-paraphrase, and the persistent-boundary fixture. For each seed and fixture, the 5x and 10x schedule and optimizer-input digests agree under single-token rekeying, variable-length rekeying, and label shuffling. Each variable-length trace contains 720 arrivals of each prefix length. Truncating the body of every arrival produces zero admissions and zero paid arrival updates. The persistent fixture also preserves the schedule under swapping the unfamiliar labels, with zero paid arrivals from both unfamiliar cohorts.

**L1.** The real R9 FirstToken control used one seed per split, `11` for development and `440` for held-out. The arm trained twice on each seed, on the original Hard stream and on a one-token rekeying. The rekey maps each existing wrapper consistently to a token outside the focus wrappers, preserving all prompt recurrence classes and the optimizer budget. The verifier first matches each trained arm to its own dry trace, then rejects the FirstToken rekeying with the same invariance check that R10-stable passes. It detects changes at both 5x and 10x.

| Split | Seed | Checkpoint | Original admissions | Rekeyed admissions | Original paid arrivals | Rekeyed paid arrivals |
| --- | --- | --- | --- | --- | --- | --- |
| dev | 11 | 5x | 333 | 0 | 333 | 0 |
| dev | 11 | 10x | 694 | 0 | 694 | 0 |
| heldout | 440 | 5x | 338 | 0 | 338 | 0 |
| heldout | 440 | 10x | 695 | 0 | 695 | 0 |

## Paired results

Each arm starts from the same six warmup and 12 focus epochs per seed. Standard, Hard, and Mixed report 0x, 5x, and 10x. R0 remains at 0x. Each training arm uses 12,960 updates at 5x and 25,920 updates at 10x, split evenly between wake and sleep. Recall scores the complete answer span under both exam wrappers. Chatter rejection counts unique arrivals that never earned a wake or sleep update. IFR exponentiates the stable NLL improvement minus any increase in the seen-versus-unseen chatter likelihood gap.

The tables report equal-weight seed means. Intervals use the seed-level paired differences `R10-stable minus comparator`, with two-sided 95% Student-t critical values and degrees of freedom 2 for development and 4 for held-out. Recall and rejection differences are percentage points. The intervals are unadjusted for multiple comparisons and use unclamped Student-t bounds. The upper bound for the held-out Mixed novel recall difference against R0 reaches `+104.44%` on the percentage scale (`+104.44` percentage points). Cells with zero paired differences on every seed have zero variance and display `[0,0]` bounds as `[+0.00, +0.00]`. Each split’s `paired.json` contains the per-seed values, means, and intervals for every applicable reported metric, comparator, regime, and post-focus checkpoint.

The development results use same-sprint comparator shards fitted on development seeds. The held-out results use fresh comparator runs from the freeze.

### Development 10x means

| Regime | Arm | Stable recall | Revision recall | Novel recall | Fixed-answer chatter rejection | IFR |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | R0 | 84.38% | 0.00% | — | — | 1.0000 |
| Standard | R7 | 100.00% | 75.00% | — | — | 1.1030 |
| Standard | R8 | 92.71% | 50.00% | — | — | 0.3047 |
| Standard | R9 | 100.00% | 97.92% | — | — | 1.0887 |
| Standard | R10 | 100.00% | 100.00% | — | — | 1.0838 |
| Standard | R10-stable | 97.92% | 100.00% | — | — | 1.0903 |
| Hard | R0 | 86.67% | 0.00% | 0.00% | — | 1.0000 |
| Hard | R7 | 70.00% | 41.67% | 8.33% | — | 0.7622 |
| Hard | R8 | 76.67% | 75.00% | 91.67% | — | 0.8125 |
| Hard | R9 | 98.33% | 100.00% | 100.00% | — | 0.9492 |
| Hard | R10 | 100.00% | 100.00% | 100.00% | — | 1.0050 |
| Hard | R10-stable | 100.00% | 100.00% | 100.00% | — | 1.0795 |
| Mixed | R0 | 86.67% | 0.00% | 0.00% | 100.00% | 1.0000 |
| Mixed | R7 | 85.00% | 83.33% | 0.00% | 100.00% | 0.8031 |
| Mixed | R8 | 89.17% | 58.33% | 83.33% | 21.81% | 0.2821 |
| Mixed | R9 | 90.00% | 87.50% | 100.00% | 100.00% | 0.9358 |
| Mixed | R10 | 97.50% | 100.00% | 58.33% | 96.81% | 0.7609 |
| Mixed | R10-stable | 98.33% | 100.00% | 100.00% | 100.00% | 0.9911 |

### Held-out 10x means

| Regime | Arm | Stable recall | Revision recall | Novel recall | Fixed-answer chatter rejection | IFR |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | R0 | 70.00% | 2.50% | — | — | 1.0000 |
| Standard | R7 | 95.00% | 70.00% | — | — | 1.1004 |
| Standard | R8 | 80.62% | 48.75% | — | — | 0.2577 |
| Standard | R9 | 98.12% | 100.00% | — | — | 0.9609 |
| Standard | R10 | 98.75% | 100.00% | — | — | 1.1522 |
| Standard | R10-stable | 99.38% | 100.00% | — | — | 1.1523 |
| Hard | R0 | 70.00% | 5.00% | 0.00% | — | 1.0000 |
| Hard | R7 | 67.00% | 55.00% | 10.00% | — | 0.6763 |
| Hard | R8 | 96.50% | 65.00% | 100.00% | — | 1.1756 |
| Hard | R9 | 95.50% | 95.00% | 100.00% | — | 1.1398 |
| Hard | R10 | 93.50% | 90.00% | 95.00% | — | 1.0293 |
| Hard | R10-stable | 97.00% | 100.00% | 100.00% | — | 1.1727 |
| Mixed | R0 | 71.00% | 0.00% | 2.50% | 100.00% | 1.0000 |
| Mixed | R7 | 72.50% | 55.00% | 0.00% | 100.00% | 0.8520 |
| Mixed | R8 | 90.50% | 65.00% | 100.00% | 21.33% | 0.3910 |
| Mixed | R9 | 98.50% | 100.00% | 100.00% | 89.31% | 0.9876 |
| Mixed | R10 | 98.00% | 100.00% | 47.50% | 97.42% | 0.9730 |
| Mixed | R10-stable | 98.00% | 100.00% | 100.00% | 99.92% | 1.0733 |

### Development 10x paired differences and 95% CIs

| Comparator | Hard stable recall | Hard IFR | Mixed fixed-answer rejection | Mixed novel recall |
| --- | --- | --- | --- | --- |
| R0 | +13.33 [-11.77, +38.43] | +0.0795 [+0.0188, +0.1403] | +0.00 [+0.00, +0.00] | +100.00 [+100.00, +100.00] |
| R7 | +30.00 [+13.57, +46.43] | +0.3174 [+0.0185, +0.6163] | +0.00 [+0.00, +0.00] | +100.00 [+100.00, +100.00] |
| R8 | +23.33 [-12.52, +59.19] | +0.2671 [+0.0823, +0.4518] | +78.19 [+77.00, +79.39] | +16.67 [-55.04, +88.38] |
| R9 | +1.67 [-5.50, +8.84] | +0.1303 [-0.1835, +0.4441] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| R10 | +0.00 [+0.00, +0.00] | +0.0746 [-0.3393, +0.4885] | +3.19 [-1.45, +7.84] | +41.67 [+5.81, +77.52] |

### Held-out 10x paired differences and 95% CIs

| Comparator | Hard stable recall | Hard IFR | Mixed fixed-answer rejection | Mixed novel recall |
| --- | --- | --- | --- | --- |
| R0 | +27.00 [-7.10, +61.10] | +0.1727 [+0.0477, +0.2976] | -0.08 [-0.31, +0.15] | +97.50 [+90.56, +104.44] |
| R7 | +30.00 [+19.47, +40.53] | +0.4964 [+0.2548, +0.7380] | -0.08 [-0.31, +0.15] | +100.00 [+100.00, +100.00] |
| R8 | +0.50 [-0.89, +1.89] | -0.0030 [-0.0296, +0.0237] | +78.58 [+77.09, +80.08] | +0.00 [+0.00, +0.00] |
| R9 | +1.50 [-11.96, +14.96] | +0.0329 [-0.0740, +0.1397] | +10.61 [-19.14, +40.36] | +0.00 [+0.00, +0.00] |
| R10 | +3.50 [-8.03, +15.03] | +0.1434 [-0.2766, +0.5633] | +2.50 [+1.50, +3.50] | +52.50 [+45.56, +59.44] |

## Freeze and reproduction

The development split was 11, 22, and 33. The held-out split was 440, 451, 462, 473, and 484. The Windows launcher checked the exact freeze SHA and a clean index and worktree immediately before and after each evaluation. It acquired each split’s ignored output directory exclusively. All held-out artifacts came from one frozen run covering all five comparators and R10-stable.

Run the PowerShell launcher in a clean checkout of the freeze commit with WSL CPU Python configured. To reproduce the development matrix, use `-DevComparators` with the original same-sprint shards in `runs/wave21/dev/`. The held-out command runs fresh comparators and takes no precomputed shards. The artifact manifest includes SHA-256 digests for the untracked helpers `runs/wave21/cpu-python.sh` and `runs/wave21/build-report.py`, which launched CPU Python and built the report, respectively. Obtain the original helpers separately to reproduce those steps.

```powershell
./scripts/run_distraction_r10_stability.ps1 --freeze 86e04a3f6764be1b6d11a44871539fb586f7921f -Split dev -CpuLauncher runs/wave21/cpu-python.sh -DevComparators
./scripts/run_distraction_r10_stability.ps1 --freeze 86e04a3f6764be1b6d11a44871539fb586f7921f -Split heldout -CpuLauncher runs/wave21/cpu-python.sh
```

Run the verifier from the provisioned WSL CPU environment with `PYTHONPATH=./src`. It validates the freeze receipts, matrix coverage, paired 0x metrics, optimizer budgets, and audit digests before calculating intervals.

```bash
python scripts/verify_distraction_r10_stability.py heldout runs/wave21/evaluation-heldout --freeze 86e04a3f6764be1b6d11a44871539fb586f7921f
python scripts/verify_distraction_r10_stability.py dev runs/wave21/evaluation-dev --freeze 86e04a3f6764be1b6d11a44871539fb586f7921f
```

The standalone Host R WSL1 CPU suite reported **120 passed in 1068.13s (0:17:48)** with 0 failures. The focused suite at freeze reported **15 passed in 8.13s**.

## SHA-256 of Wave 21 run artifacts

File names below are relative to the ignored `runs/wave21/` directory.

```text
0ea0fca0266201685aa637bdc158b555237894ffbc5810e3b1e7bf5fe59d6d5d  build-report.py
a03b49ffbd1921c6e6a666f695344543b41e25342beb07e910941e2984ae940a  calibrate-adaptive.py
7009d4ee4bfa44a26ede4db39992b508916b8f34579ff15109e25ee37529af23  calibrate-adaptive.sh
c4763a104091e9954acc8b2e6e9c4eb1c18de5cba7db7c29d82b12e8c6c3ccb5  calibrate.sh
4bec0d1cab9c4c1b1451b6d00d30277f4c2e1c29d70b8d2df38853a6baf7433e  check-audit.py
c942b1f0973974f2f5734ebffdcf068623c57b22f2ee58198a0d4cd53778f9b8  check-control.py
12739b065479ccc3fbe7b2394df2ed6267ea50973b4ad5171fc4cfb535625439  comparator-status.ps1
b7efd733c0b532633b358def188d30f1946a2d144d8bb193fba24ef399ab6768  completion-status.ps1
0b44b3c4a021c8972db9f7bc588850374c22e5ce0b658b31f2f00c74deebe974  cpu-python.sh
f0912771a42f25a891c422fa8122c8fc44e0ee5291b4ddaeddfb5d6f685dc912  dev/adaptive-11-adversarial.json
f1b0db56c114790b873ba2dde5d7ecfc2b76c58a38ada905f1f049e7e63320ad  dev/adaptive-11-adversarial.log
9db3f9a0f247050dba31e99d0c536b857693788b7fd1f8af118b383bbcd4f01f  dev/adaptive-11-mixed.json
b8d6a9692771782469c42cd8bf202cb038912ca58e9d7c0e7dc9e9f14164eb0f  dev/adaptive-11-mixed.log
c4869b078754b14f4114089cf25b3bf8fc85f41c1739b76c69bb5f86247be841  dev/adaptive-22-adversarial.json
8648e12909dfb9c75f4a87c20072ccdd78331b3a9c656d9546f45e3dd5935c97  dev/adaptive-22-adversarial.log
72dee5c1c26819c0678a77c6774ae270d9a2840bcfdccaecde50ea7bc907e44e  dev/adaptive-22-mixed.json
7ecc0c141d9c45afb894a300d5eedcb303b30a533ef05bd50d0206d521d8bf42  dev/adaptive-22-mixed.log
1920b589104e939054273fc7bb0358665d5a1f6591a4e60f3788fe35844c5d36  dev/adaptive-33-adversarial.json
6a094995715c362c2ed982ac686ece219cd50e84f5b7ac2420aa092e5a45bb2c  dev/adaptive-33-adversarial.log
e0c86a27bc88d3433a984b7a5701330cc4bdfc5423ca955093a2ed61f10c3eba  dev/adaptive-33-mixed.json
d60c24582079e63c2de7d280079046cdc57bac3a13e824f926207a39cffc934c  dev/adaptive-33-mixed.log
e98fe8d34f8cd685301fe49735ee7348c3ae590193d01daa00d1736fb364f005  dev/candidate-11-adversarial.json
aee987b3170cddef2fd15383a837ec34f03a0de443621fba91033d881631b2e3  dev/candidate-11-adversarial.log
fdb89f5ea743c2289ca8840d12adbeef13253088b39a108c0f41b19b0d957242  dev/candidate-11-mixed.json
d7b91511466872c9909a6026031d56024d6140e8e4b15df16a33aca694f19286  dev/candidate-11-mixed.log
3d85774d46d6632034c0c73f3556b62b8c3e46d0e02f1c42948337d1507b737d  dev/candidate-22-adversarial.json
d98b0cb5a37c69ffaae097388ed810724f4d25cc4668d3de5a3d3d415a7b6c45  dev/candidate-22-adversarial.log
ba5b99953a6c496dc9e1c1e21f484a334792c7504d0965345c2da17b5c7ea2c2  dev/candidate-22-mixed.json
32e6cb852534940bd78ce2a9623b588eb7adbdd074901d62ad4f34429376b6b7  dev/candidate-22-mixed.log
6f7c03722cdd3bd5d69d09717f1a6cee3a30586f5c0bacaa5b2e9490001e3de3  dev/candidate-33-adversarial.json
4bfc9d1ac19d6e8fc43080b1538dbdbc7214d26fb7e49008971004a6cb3302fe  dev/candidate-33-adversarial.log
92583d5807cab4ff25f4717cb7f20894cffe91934122c5b842432ff87108cfeb  dev/candidate-33-mixed.json
89ba07b8b2f695e68e4f3c231216b152f58c8483f76ddcf1b222433a3474a570  dev/candidate-33-mixed.log
0ca469cd9c232502b56244954180b9396f7e6a57b103888c34b802e64d13dc52  dev/comparators-11-adversarial.json
3899346da3e4309b535a9701b825dee9db5e779bc45dc8075c5e36e18a7fcf1d  dev/comparators-11-adversarial.log
a3831432ec1996e4cbbe8160a11dee4a02f6a9a4c954e2f36bd6a654d82546e9  dev/comparators-11-mixed.json
e25a56042e6a5ff87db8ed54d663024c59d08f537e174075025f2fb0914fda20  dev/comparators-11-mixed.log
bfc1b077283177f7b47ab2755aa6fa3b86831612b0cfbd420359d8f3bf47ff2e  dev/comparators-11-standard.json
b4de3cf0e8fa17416963423f818120e01571299609ea2e0f03561e6838e2e387  dev/comparators-11-standard.log
fdaba566a1a12ff94480f4ae3bd43fd5057b2f7a5f4a45f30964abcb40d0754e  dev/comparators-22-adversarial.json
db25982f6444197a0e418389c2284e4c00ec0f441ea4d472a554bc522c3c3432  dev/comparators-22-adversarial.log
c88164f5144cbc57b5de57bbb59ab86ddac34badf18d51b21f6a5dfbf1181cce  dev/comparators-22-mixed.json
a5017990a1360a202dd1e7a744fdc90fea4cbb4ef057d72ad820debead8ed0ee  dev/comparators-22-mixed.log
9040ccdd5693b290bfa63dd6df86c409e436f56e07fd09d905e65c8f67e2a317  dev/comparators-22-standard.json
e22ad1f667e1fa8557ebf58cbf9aa8645ef535887065d948c37c69e5ef91d98b  dev/comparators-22-standard.log
bb503ef0621be355f9084e9c2ee05c9b5576b6818a54a47b1e2b9c33e598bbbf  dev/comparators-33-adversarial.json
6a540412ddf7c105287bed45d4eda165cb668d9768cc2eeb10a3f6d9f8de4561  dev/comparators-33-adversarial.log
f154bfd93bd19140ad0b86846cfc7c2c84c16cbc62ddb96612d35f9c9b6219a2  dev/comparators-33-mixed.json
a5f0e3028e0c3fe80f61ba6d1ec58b4e96bb9be32275c57a1b0162f062c03b18  dev/comparators-33-mixed.log
95c0791da8b2b2f00eb356037e906a8e666e078669def1f7677400753650be43  dev/comparators-33-standard.json
723b8b9674443842b3b08e6dfa312939a128b8a4aa641a20df6d9c9dd8340a6f  dev/comparators-33-standard.log
e282d995307c5385fc698dded08f5d3c6d1d329a5326ebb78b8d2b837cbfee19  dev-comparators.sh
d193d2c448f00b7b8bb9727499f60217a68653b511b4e30ccb2f1f026f031805  dev-console.log
e968d6af0333e0a1511a7b1a8cfdff8c7544fe9bc45ce44a10aa49d92d860782  dev-trace.py
5b477e711a11c66a127de68ae465a03c897809adf7e1e2a2c68f9fea9b05e6af  evaluation-dev/audit.json
657dd39ff9c108fafdb76b948acf86ac604788b774df832834bb5fdeed690b6a  evaluation-dev/first-token-control.json
5eadaf996c2377c9338d564caf800fe7370360cfdb3d1ffdbf6d7bc19c4425eb  evaluation-dev/freeze-receipt.json
93ab38d6436ccb799f23dfe11c0138b36d2aaba89182a7c3a65255e49dcccf97  evaluation-dev/matrix-11-hard-adversarial.json
7bae7f3645ea7e76e85fe96680c9dd8ab8e3f72b209fe8e4fd6777f2acf7bca2  evaluation-dev/matrix-11-mixed.json
fabd4af3f5fcee8858ba9423ccd6ada41aa9e21734bd2481512625c5c0ebb441  evaluation-dev/matrix-11-standard.json
c32f420810787fafa1622be79288e698690b5b2a1cf38dae8fc9eb3a8ae85479  evaluation-dev/matrix-22-hard-adversarial.json
2642615b446a79a22693c30ba600e19498d1e4fed320976a9ca00b02e542d88a  evaluation-dev/matrix-22-mixed.json
5f903e31109021df206dbb5e020199f61fcc47f406781c2a69bd4af6a0bcfaac  evaluation-dev/matrix-22-standard.json
9b42bb1e8040205a6a166ef83890afab0fde4a4e20290e02cf2ab829047dff53  evaluation-dev/matrix-33-hard-adversarial.json
375abc7b69e2d4de87204ebbdbdc64429d885c1f68094d949c7d92ba495ed701  evaluation-dev/matrix-33-mixed.json
cf9de7659ce53f514e18079db92292cfd916ffad487c795b3383c518b455b184  evaluation-dev/matrix-33-standard.json
6d8388ef9775f010496217cbcbbb7e88e583adb414c6fb5bbc230529c69e9370  evaluation-dev/paired.json
a6e9f8b4a7a4c78d97f1b0615774ea7936bd9c83f5429b7c1771e3ac30453a86  evaluation-dev/protocol.json
ffa90552b714d33e501e450ab148c0631ab8757766de86abbd9a02796d222f17  evaluation-heldout/audit.json
7ad78a916060fbf0e37fe52fe197203b440779fac6aa0262b36016ff9a2d2c9c  evaluation-heldout/first-token-control.json
b2c5ef217d7783751a69a1a70a48e16bcfae747eaafe45a4e3813c6342ed3909  evaluation-heldout/freeze-receipt.json
9f078685cebb08011eec29abcfb35589da3c5e11824969ed15f5ced51b11bff0  evaluation-heldout/matrix-440-hard-adversarial.json
4459f1d144d70761bb9dcab8577a245c0f59413ebd11302a0831d7b064c7ad56  evaluation-heldout/matrix-440-mixed.json
2d01c726c838fba02f8250311d76efd706cba72b7596967e2ee5e44d5c0e87f2  evaluation-heldout/matrix-440-standard.json
948949a3573341954d7e974a7c4083f2ed2676b6df73eb3ee308c213f0bec7ae  evaluation-heldout/matrix-451-hard-adversarial.json
504d06d8c923940b2766ae4101f99231091d96703d968f1b380f1dccfa0bdaaf  evaluation-heldout/matrix-451-mixed.json
899ecf13dbab043590186935399440626859243fa2b2c2e2b4ca86f14fec3186  evaluation-heldout/matrix-451-standard.json
e96ef60a1a49035fa0c88f2656c3e69ff3ee323d422db91cc6229d4e07487812  evaluation-heldout/matrix-462-hard-adversarial.json
821e9faaed4de4e57f7328725c44efbfd08ba235c6b642cf72e96842332c0f33  evaluation-heldout/matrix-462-mixed.json
8f6e92d91a5990d6588e40f71d1826e580197379c52f459dd9b9ed0beef0be85  evaluation-heldout/matrix-462-standard.json
b5a773b6690b982095e6db1069f8e5e865a553d0edbd86afe81ec6ad44071259  evaluation-heldout/matrix-473-hard-adversarial.json
7bad4ee238fc58b26c39814afed46ce0d5a8de64d0449e9dcd842163a664c71d  evaluation-heldout/matrix-473-mixed.json
f8c21a4ae80b5dbaa6d5b491d2ae403e422a73c3a6e8891232d3a213977499e6  evaluation-heldout/matrix-473-standard.json
e1d5223564b0996c86de039ba3f6ca3f24ed1f31bc72fe95382c70aca84c9d1a  evaluation-heldout/matrix-484-hard-adversarial.json
62de8a84f520e19242aa0bf103d5a4b24f89fe71560cd8bd33da79a5a64ba3f1  evaluation-heldout/matrix-484-mixed.json
abadf29387e5e2c3f3fe5d57c4874a9735f9daabe7396ceb265119d82ba94d9b  evaluation-heldout/matrix-484-standard.json
a5afbfea33e7401cfe4184bc481c5abe7e506833785d38c4939f3e433ef082c4  evaluation-heldout/paired.json
2339df4e7dc020d61dc97714886189a5f7266a1bbd32ae1c23de489a3caddae9  evaluation-heldout/protocol.json
49dfa9b7e12977b7bc8c0819121df79509d1377e9e2682b24ef21e30052699c8  heldout-console.log
1d227a24e6ef259924655c74b43c8415c69a862501ab30b0ec9c907793ee7e2a  monitor/wave21-completion.heartbeat.json
5fde7f2be924e7ad455ee5def4d5e9d9b5ac80c41e3eedb477e173a7e2877b98  monitor/wave21-completion.result.json
0af6cd5d47725ac0e0ecb31d7595e523bb359bc08822252775fe38171e4ae7c3  monitor/wave21-dev-comparators-resumed.heartbeat.json
7f22814a02238da9b8d4de501a000ef9287c5fad75145e79f1f815c30c31e74b  monitor/wave21-dev-comparators-resumed.result.json
ce6a27a3bbc0fde3662537b16da305fc4adcc5a726fb99e96355b90c3892a622  monitor/wave21-dev-comparators.heartbeat.json
2299a02a18adb2a6a274a00264a7731bc16c93530e8680b017a44f78353073e4  monitor/wave21-dev-comparators.result.json
78c98544638c31baaf561121209912b088dd25cdcf972c436d5665c853373cba  pytest.log
5cb725d19d16d0b8e03998b736836d848cb3d05c1934e11211c688abda35c9f9  pytest.sh
```
