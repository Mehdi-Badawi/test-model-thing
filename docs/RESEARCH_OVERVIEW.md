# Research Overview: Continual Learning & Recurrent-Block Experiments on TMT

This is the contributor guide to the `mehdi/research-showcase` branch. It is written for Jack (`jrz97619761`) and everyone in the TMT community who wants to check these results, reproduce them, reuse a piece of the code, or tell me where I got something wrong.

The branch is one runnable tree that combines 69 audited topics across #1–#164. The latest additions are W59 and W60 as #163–#164. Each topic is available on a `feat/*` branch on the fork. [Standalone branch directory](#standalone-branch-directory)

**Scale and scope.** Most experiments use small models, byte-level or small BPE vocabularies, synthetic recall tasks and small prose samples, and run on CPU. The depth experiments extend to eight layers. The results describe behavior on these tasks and at these scales.

## Results from #163–#164

### #163 · W59 dense LM and memory-bottleneck objectives

Audited commit `7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd` · APPROVED `9/10`, `0/0/0/0` · `58` targeted tests, `4,818 passed` VPS. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck)

The primary arm failed the registered joint gate at `30.34%` beyond-window recall with `7/8` seeds below `40%`. On prose BPB, the paired 90% upper bound was `-0.114052` (Pass vs Pure) and `+0.067809` (Fail vs Sparse). Individually, seed `9997034` broke through at `71.71%` on `mem_bottleneck` and `69.72%` on `dense_mem_bottleneck`, while the supervised oracle reached `100.00%`. [Report](w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md) · [Preregistration](w59-d41-d49-i48-d52-dense-lm-mem-bottleneck-prereg.md)

### #164 · W60 decoupled recall-only memory bottleneck and lag curriculum

Audited commit `787f209a7361f0780419ad336ddae84db233d0d6` · APPROVED `9.5/10`, `0/0/0/2` · `53` targeted tests, `4,813 passed` VPS. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum)

At `1,200` updates with `lambda_m = 1.0` and caps `(64, 88, 156)` in `1,791.04 s`, seed `9998056` achieved the first-ever unsupervised **`100.00%`** (`918/918`, `0%` Stale-4, `100%` Latest-2, `3.35989` prose BPB). Both prose 90% upper bounds passed (`-0.15317` vs Pure, `+0.04778` vs Baseline). Across all eight seeds, the primary arm failed the joint gate at `37.93%` mean due to `6/8` collapses below `40%`. Baseline seed `9998023` reached `77.49%` and the supervised oracle reached `100.00%`. [Report](w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum.md) · [Preregistration](w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum-prereg.md)

## Results from #159–#162

### #159 · W51 BPE ResHead on the all-colon S16 task

Audited commit `090de64b46d61e6d8b0541271420d1c32067a692` · `375` tests in `test/runtime/test_w51_bpe_reshead_allcolon_s16.py`. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w51-d41-i48-d52-bpe-reshead-allcolon-s16)

Showcase integration adds an ancestor-check compatibility skip guard at `test/runtime/test_w51_bpe_reshead_allcolon_s16.py:1453`: W51's standalone freeze-commit check (`df4d45b1cd9f2f9af64191e60e3fed079302fa99`) runs on the standalone `feat/w51-d41-i48-d52-bpe-reshead-allcolon-s16` branch (`090de64b`) and skips on the integrated showcase tree where `df4d45b1` is outside showcase ancestry.

On the all-colon revision-recall task, tied ResHead S16 (`gdn_soft_kv_s16_tied_reshead`) reached `89.55%` beyond-window recall with `0/8` collapses and `17,268` parameters, `45.17%` fewer than the `31,492` of untied S16. Q2 passed the registered criteria, including prose non-inferiority to plain tying, with no Holm-significant recall gain over untied S16 (`+15.53 pp`, `p_holm = 1`) or plain tying (`+7.42 pp`, `p_holm = 1`). Its prose BPB was `3.3964`. Q1 failed: untied S16 reached `74.02%`, above the `60%` bar, and did not beat hard KV S8 after correction (`+45.44 pp`, raw p = 0.0022, `p_holm = 0.0935`). The task still uses Wave 48's lag-dependent colon phase. A probe that reads only that phase recovers `4,000/4,000` answers, so the absolute recall does not isolate content-addressed retrieval. [Report](w51-d41-i48-d52-bpe-reshead-allcolon-s16.md) · [Preregistration](w51-d41-i48-d52-bpe-reshead-allcolon-s16-prereg.md)

### #160 · W55 exchangeable grokking curriculum

Audited commit `f2a70356007ad21c63f961159ee195128b53c149` · `360` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum)

No label-free arm passed Q1 or Q2 on the exchangeable all-colon benchmark. The lag curriculum reached `45.51%` beyond-window recall and the curriculum plus a normalized key-query read reached `48.27%`, against `33.38%` for the horizon arm and `25.38%` for pure GDN. None of the 96 recall tests was Holm-significant. Every label-free soft arm still collapsed below `40%` on 5 to 7 of 8 seeds. The normalized read alone reached `34.32%` with `7/8` collapses. The held-out run used `1,100` updates because the `1,500–1,800` target did not fit the wall-time gate. The supervised in-place reference reached `62.75%` with `1/8` collapses, below its `71.94%` in Wave 53. [Report](w55-d41-i48-d52-zero-pos-cue-grokking-curriculum.md) · [Preregistration](w55-d41-i48-d52-zero-pos-cue-grokking-curriculum-prereg.md)

### #161 · W58 causal shifted-key delta fast weights

Audited commit `2aa72f806f871585956be27ea6eff7e02c20e72b` · `39` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w58-d41-d49-i48-d52-causal-shifted-delta-fwm)

At a full `900` updates per cell, the shifted-key, tied-query delta fast-weight arm with curriculum and regularization failed the preregistered joint criterion. `reshead_delta_fwm_shifted_curr` reached `25.37%` beyond-window recall with `8/8` seeds below `40%`. The paired recall gain was `-0.4345 pp` versus pure GDN (`p_holm = 1`) and `+0.4171 pp` versus ResHead soft KV (`p_holm = 1`). The supervised in-place oracle reached `100.00%` and led the primary arm by `+74.6311 pp`. The eight-seed run completed 48 cells in `1,216.63 s`. [Report](w58-d41-d49-i48-d52-causal-shifted-delta-fwm.md) · [Preregistration](w58-d41-d49-i48-d52-causal-shifted-delta-fwm-prereg.md)

### #162 · W57 BPE surprisal and content-write symmetry

Audited commit `673b4c94d237395912a3d5fe76d390109107b2ff` · `270` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry)

At the dev-selected `325`-update cap, none of the label-free arms learned beyond-window recall above chance. Surprisal, content-addressed overwrite and the combination reached `24.69%`, `24.88%` and `25.12%`, each with `8/8` collapses, and none met the joint criterion. `pure_gdn_untied` and `reshead_s16_baseline` were at `24.73%` and `24.87%`, also with `8/8` collapses. This under-budgeted negative cannot determine whether surprisal write-gating or content-addressed soft overwrite helps or fails at Wave 56's `900`-update horizon, and it does not falsify Wave 56's `900`-update results. The supervised reference recovered `7,429/7,429` beyond-window queries and led the combined arm by `+74.88 pp`. [Report](w57-d41-i48-d52-bpe-surprisal-content-write-symmetry.md) · [Preregistration](w57-d41-i48-d52-bpe-surprisal-content-write-symmetry-prereg.md)

## Results from #153–#158

The six standalone waves cleared their cross-family VPS audits with zero blockers. Audit counts are ordered Critical / High / Medium / Low.

### #153 · W52 BPE reinvestment in width and depth

Audited commit `52fb93b028858bed0892d4071d9520fa1681179d` · APPROVED `9.4/10`, `0/0/0/3` · `116` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest)

Across eight seeds, Wide FFN lowered prose BPB by `0.2610` versus Wide GDN (`p_holm = 9.32e-5`), with `4/8` versus `8/8` recall collapses. The `+26.07 pp` recall contrast had `p_holm = 1`. Deep had the lowest prose BPB (`3.3586`), and both wide arms missed the registered joint criterion. Targets and decoys used different delimiters, and the comparisons cover complete architectures at a 500-update budget. [Report](w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest.md) · [Preregistration](w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest-prereg.md)

### #154 · W50 All-colon convergence and soft-KV capacity

Audited commit `f1c5a0e0aa4d9e48af635df16a93680313e90bd2` · APPROVED `9.5/10`, `0/0/0/3` · `188` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w50-d41-i48-d52-allcolon-convergence-slots)

On the fixed-grid all-colon task, label-free Ortho S16 reached `79.85%` beyond-window recall versus `27.21%` for Hard S8 (`+52.64 pp`, `p_holm = 0.0194`) with `0/8` collapses. Both orthogonal arms passed the joint recall/prose criterion. The same `:` delimiter marked all bindings, and all 12 bindings still landed on a single lag-dependent residue modulo three. W53 removed that positional cue. [Report](w50-d41-i48-d52-allcolon-convergence-slots.md) · [Preregistration](w50-d41-i48-d52-allcolon-convergence-slots-prereg.md)

### #155 · W49 BPE residual-adapter tying and reinvestment

Audited commit `5febb251b47b14d0c113e2f5e1486cc60b436781` · APPROVED `10/10`, `0/0/0/0` · `398` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w49-d41-i48-d52-bpe-tying-reshead-reinvest)

ResHead reached `85.76%` beyond-window recall with `0/10` collapses, `16,848` parameters versus the untied soft bank’s `31,072` (roughly `45%` fewer), and `3.4373` prose BPB. It beat the decoupled head by `0.2068` BPB (`p_holm = 0.00132`). The recall difference versus that head was unresolved (`−1.90 pp`, `p_holm = 1`), and the registered Pareto test failed. Stabilized reinvestment improved prose versus untied and still collapsed on `2/10` seeds. Distinct `:` and `;` delimiters could cue relevance. [Report](w49-d41-i48-d52-bpe-tying-reshead-reinvest.md) · [Preregistration](w49-d41-i48-d52-bpe-tying-reshead-reinvest-prereg.md)

### #156 · W53 Exchangeable all-colon recall without positional cues

Audited commit `23a19cdb2a905b02643824f853b4eb530a7f9733` · PASS WITH FINDINGS `9/10`, `0/0/0/1` · `358` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon)

With exchangeable all-colon binding positions, `0/5` label-free arms passed the joint recall/prose criterion. Soft S16 reached `37.01%` beyond-window recall with `6/8` collapses. Supervised in-place S16 reached `71.94%` with `0/8` collapses. No label-free contrast against pure GDN or global attention survived Holm correction. A cutoff-aware key-blind reader reached `32.08%` on the registered beyond-window control subset. [Report](w53-d41-i48-d52-zero-pos-cue-jittered-allcolon.md) · [Preregistration](w53-d41-i48-d52-zero-pos-cue-jittered-allcolon-prereg.md)

### #157 · W54 BPE ResHead under zero positional cues

Audited commit `aca2b855a2d7241a4488589ff36a1b7899fdb49a` · APPROVED `9.5/10`, `0/0/0/0` · `210` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon)

In the BPE version of exchangeable all-colon recall, `0/6` arms met the `60%` joint recall/prose criterion. ResHead S16 reached `40.87%` beyond-window recall, carried by `2/8` seeds, and collapsed on the other six. It scored `3.4049` prose BPB with `45.17%` fewer trainable parameters than untied S16. The registered recall-preservation check passed in a regime where all arms collapsed on most seeds. [Report](w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon.md) · [Preregistration](w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon-prereg.md)

### #158 · W56 BPE ResHead symmetry interventions

Audited commit `04ba40bcf7e4bfbad7328969bef851fc793cf486` · PASS WITH FINDINGS `9/10`, `0/0/0/4` · `238` targeted tests. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry)

Normalized keys, orthogonal initialization and a lag curriculum did not reliably break the symmetry barrier. `0/5` label-free arms passed the joint criterion. Combined reached `34.62%` beyond-window recall with `7/8` collapses, and its recall contrasts against the ResHead baseline and pure GDN both had `p_holm = 1`. The supervised in-place oracle reached `100.00%` (`7,417/7,417` beyond-window queries). [Report](w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry.md) · [Preregistration](w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry-prereg.md)

## Results from #145–#152

Audit counts are ordered Critical / High / Medium / Low. Where shown, VPS totals apply to the individual audited branches. The test counts for #148–#152 are for the standalone wave test files. Integrated verification is recorded under [Full test suite](#full-test-suite).

### #145 · W43 GDN vs SWA with supervised SalienceKV

Audited commit `0e36ecd3363e3ab2d815152a376880dfedb6deb9` · APPROVED `10/10`, `0/0/0/0` · `1,926 passed` on VPS. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w43-d41-i48-gdn-kv-vs-swa-prose)

W43 kept the W42 supervised recall setup and replaced its prose probe. The `gdn_salience_kv` and `tmt0_swa_salience_kv` arms each reached `100%` recall at lags 16, 48, 80 and 128. GDN scored `3.437877` prose BPB versus SWA's `3.501113` on 2,301 held-out byte transitions. GDN used `1,524 B` of peak logical attention/KV state versus `4,128 B` for SWA, a `63.1%` reduction. [Report](w43-d41-i48-gdn-kv-vs-swa-prose.md) · [Preregistration](w43-d41-i48-gdn-kv-vs-swa-prose-prereg.md)

### #146 · W45 in-place overwrite and soft end-to-end KV

Audited commit `91313a928b219e40d2377be59309984a4bffec40` · PASS WITH FINDINGS `8.5/10`, `0/0/0/2` · `1,941 passed` on VPS. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w45-d41-i48-d52-inplace-overwrite-soft-e2e)

The supervised in-place bank cut stale selections from `28.27%` with matched append to `0.15%` (`3/2,048`, `p_holm = 1.15534e-5`). The directional improvement criterion passed and the literal-zero criterion failed. The label-free soft end-to-end bank reached `67.06%` beyond-window recall, with `768 B` of logical KV state and `3.442128` prose BPB. The matched hard end-to-end bank reached `27.31%` recall. The paired contrast narrowly missed the registered `0.05` threshold (`p_holm = 0.0505166`). [Report](w45-d41-i48-d52-inplace-overwrite-soft-e2e.md) · [Preregistration](w45-d41-i48-d52-inplace-overwrite-soft-e2e-prereg.md)

### #147 · W35 multi-scale teacher overlap fix

Audited commit `9f5f361f2c6dd6933fd98462b624dc7623ec60ec` · PASS WITH FINDINGS `9/10`, `0/0/0/3` · `533 passed` on VPS. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w35-d52-multiscale-teacher-overlap-fix)

At load `0.40`, the multi-scale arm's K16 retention was `100.00%` on adjacent, `100.00%` on nonadjacent multi-byte and `99.74%` on nonadjacent lexical-overlap layouts. The respective code-write rates were `0.00%`, `0.00%` and `0.70%`. The carried arm retained zero probes on both broken layouts, leaving its paired `acc_given_hit` rows unavailable. [Report](w35-d52-multiscale-teacher-overlap-fix.md) · [Preregistration](w35-d52-multiscale-teacher-overlap-fix-prereg.md)

### #148 · W46 soft end-to-end KV without lexical cues

Audited commit `df79120c04e7804b36723717587c819f4d5a7ba4` · 132 standalone tests collected. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w46-d41-i48-d52-soft-e2e-stabilized-nolex)

W46 used a unified `A–P` generator in which each letter joined the target group with probability `0.25`. Current target and decoy positions followed the same sampling rule apart from the binding at the queried lag, and `:` and `;` markers distinguished current target and decoy writes. The stabilized zero-teacher soft bank reached `68.44%` beyond-window recall versus `24.71%` for hard end-to-end KV (`+43.72 pp`, raw `p = 7.5704366e-05`, `p_holm = 0.00454`) at `768 B` of logical KV state. The registered barrier-break criterion passed. The W46 soft baseline reached `56.88%`. The direct stabilized-versus-baseline contrast was `+11.56 pp` (`p_holm = 1`). The stabilized-to-baseline sample-variance ratio was `0.5595`, a descriptive pass, and stabilized recall still included one seed near chance (`23.44%`). The two early target revisions retain the structural cue of a repeated key. The streaming parity test uses a scaled `float32` tolerance. Four expanded perturbed cases pass that test with maximum absolute errors above the preregistered `1e-5` absolute threshold, reaching `1.86e-5`. [Report](w46-d41-i48-d52-soft-e2e-nolex.md) · [Preregistration](w46-d41-i48-d52-soft-e2e-nolex-prereg.md)

### #149 · W37b made-up function-definition recall, AST validity and semantic equivalence

Audited commit `b577dec2e9cf904714b7a13c05399b6389df47e5` · 355 standalone tests collected. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w37b-d52-d41-function-def-ast-recall)

W37b replaced retired Wave 37a. Four parameter-matched arms continued a made-up Python function by three greedy bytes across eight held-out seeds. `internal_robin_kv` reached `0.927–0.970` semantic equivalence and exactly `1.000` AST validity in all four load and cell combinations. The report retracts the stop-byte attribution because no stop-byte ablation was run. `summary_tree_kv` reached `0.832–0.874` semantic equivalence and `0.962–0.965` AST validity. The dense arms scored `0.073–0.103` on semantic equivalence, near the `0.083` chance level, and reached `1.000` AST validity. Every bank-versus-dense contrast in recall, semantic equivalence and BPB survived Holm correction. At load `0.00` in the unrevised cell, the summary arm had `741/768` AST-valid and `672/768` terminated probes, versus Robin at `1.000` on both metrics. In audited `b577dec2`, Verification Note 4 labels `672/768` as AST-valid and the synthetic fixture assigns `672` to `ast` and `671` to `terminated`. The held-out table gives AST validity `0.965` and termination `0.875` for that row. Robin's bits per byte were `0.316–0.438` lower than the summary arm's (`8/8` seeds, Holm `p` from `0.0002` to `0.0084`). Robin's higher recall and semantic equivalence over the summary arm was not resolved (smallest Holm `p = 0.40`). At load `0.40`, `15.2%` of Robin's valid slots at the first query pointed at code bytes versus `5.5%` for the summary arm. [Report](w37b-d52-d41-function-def-ast-recall.md) · [Preregistration](w37b-d52-d41-function-def-ast-recall-prereg.md)

### #150 · W48 all-colon zero-delimiter-cue (fixed positional grid)

Audited commit `0740f69695da58677623e56e47ec6d09eb07a5f2` · 142 standalone tests collected. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w48-d41-i48-d52-zero-role-cue-allcolon)

Every `K:V` binding uses `:` (zero `;` delimiter cues). The generator aligns bindings to a fixed lag/stride grid via `(anchor - 2) % SUPPORT_STRIDE`. A key-blind colon-position predictor scores `5,856/6,144` (`95.31%`) beyond window on synthetic probes. Keys came from `A–H`. Twelve bindings and twelve unbound value bytes competed for eight memory slots. The stabilized (ortho) soft bank reached `44.71%` beyond-window recall versus `25.34%` for hard label-free KV (`+19.38 pp`, raw `p = 0.00843`, `p_holm = 0.489`). The registered barrier-break criterion failed. Baseline soft KV had the highest mean at `46.12%`, and the stabilized arm's direct contrast with it was `-1.41 pp` (`p_holm = 1`). Supervised in-place KV reached `44.38%`, still `19.04 pp` above hard KV (`p_holm = 0.0165`) but far below its `100%` ideal-capacity ceiling. Every arm fell below the `60%` joint-pass recall threshold. [Report](w48-d41-i48-d52-zero-role-cue-allcolon.md) · [Preregistration](w48-d41-i48-d52-zero-role-cue-allcolon-prereg.md)

### #151 · W47 key-matched soft end-to-end KV

Audited commit `f1efae4ee3c1b000ad7854ef66d6693f6d155521` · 132 standalone tests collected. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w47-d41-i48-d52-keymatch-soft-e2e)

Across ten seeds, keymatch reached `50.03%` beyond-window recall, `51.64%` Latest-of-4 and `15.39%` Stale-4 at `768 B` of persistent attention state. Ortho reached `83.72%`, `84.57%` and `6.84%`, respectively. Keymatch minus Ortho was `−33.70 pp`, `−32.93 pp` and `+8.55 pp` (`p_holm = 0.2782685`, `0.3045871` and `0.7508558`). Against Ortho erase, the three differences were `−25.60 pp`, `−23.71 pp` and `+4.77 pp` (all `p_holm = 1`). Six keymatch seeds scored `21.88%–27.34%` beyond window, and the other four scored `77.86%–98.44%`. The report found no Holm-corrected recall or overwrite gain against either static soft arm. Keymatch scored `3.511698` prose BPB, `0.115070` below global attention (`p_holm = 0.00004562`) and `0.040988` below supervised in-place KV (`p_holm = 0.0004525`). Target and stale bindings used `:` and distractor bindings used `;` in every arm. [Report](w47-d41-i48-d52-keymatch-soft-e2e.md) · [Preregistration](w47-d41-i48-d52-keymatch-soft-e2e-prereg.md)

### #152 · W47B BPE weight tying and soft KV

Audited commit `f7f03ffa8fbecf4026ade6cb21d44a89d2632d8a` · 144 standalone tests collected. [Standalone branch](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w47b-d41-d52-bpe-tying-soft-kv)

Across eight seeds with a 1,025-token BPE vocabulary, untied, fully tied and decoupled soft KV reached `85.94%`, `72.98%` and `80.86%` beyond-window recall. Full and decoupled tying changed recall by `−12.96 pp` and `−5.08 pp` versus untied (both `p_holm = 1`). Neither interval fit inside the registered `±10 pp` band, leaving Question A inconclusive. Full tying improved prose by `0.130768` BPB versus untied (`p_holm = 0.0183002`), and decoupled tying cost `0.170320` BPB versus full tying (`p_holm = 0.0105342`). The reinvested arm matched untied total parameters within `0.0322%` and reached `53.68%` recall (`−32.26 pp`, `p_holm = 0.902073`) with `+0.076369` BPB (`p_holm = 0.156167`). It met neither registered win condition for Question B. The untied and decoupled soft-KV arms beat their matched pure-GDN baselines by `+62.08 pp` (`p_holm = 1.27903e-08`) and `+55.24 pp` (`p_holm = 0.00125806`), respectively, with `8/8` seed wins each. [Report](w47b-d41-d52-bpe-tying-soft-kv.md) · [Preregistration](w47b-d41-d52-bpe-tying-soft-kv-prereg.md)

## Results from #141–#144

### #141 · W40 PPR OOD gate preservation

Audited commit `04e6744afc66e619cd5e4d08814ad4715c5a3509` · PASS WITH FINDINGS `9/10`, `0/0/0/2` · `1,496 passed` on VPS. [`feat/w40-i15-ppr-ood-gate-preservation`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w40-i15-ppr-ood-gate-preservation)

All three PPR arms improved 1-hop, 2-hop and revised recall over base GDN after Holm correction. The prose-calibrated arm reached `93.49%` 2-hop and `72.66%` revised recall, with the smallest OOD prose loss increase (`+0.138` BPB, paired 95% CI `[−0.024, +0.301]`). All three arms failed the preservation gate, which required the upper bound to be at most `+0.10` BPB. [Report](w40-i15-ppr-ood-gate-preservation.md)

### #142 · W41 why SWA vs alternatives

Audited commit `7b1ddce688a90e808c72ed79fd20868f2141458c` · APPROVED `9/10`, `0/0/0/2` · `1,521 passed` on VPS. [`feat/w41-d41-i48-swa-vs-alternatives`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w41-d41-i48-swa-vs-alternatives)

SWA reduced peak logical attention state by `87.1%` (`2,656 B` versus `20,576 B` for global attention at 256 streamed bytes). Recall stayed near four-choice chance at every lag, including lag 16 within the window (`23.73–26.27%` versus `25%` chance). All 20 registered recall contrasts had `p_holm = 1.00`. One seed drove the apparent mean recall advantage for global attention. At lags `≥48`, `tmt0_swa` and `pure_gdn` both performed near chance, and `tmt0_swa` scored `0.3659` BPB worse on the prose probe (`p_holm = 0.04027`). [Report](w41-d41-i48-swa-vs-alternatives.md)

### #143 · W42 why SWA in a non-degenerate recall task

Audited commit `b92d052d9153effc050840fd2f00c77fb62de15c` · APPROVED `9/10`, `0/0/0/2` · `1,517 passed` on VPS. [`feat/w42-d41-i48-why-swa-nondegen-recall`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w42-d41-i48-why-swa-nondegen-recall)

At lag 16, plain SWA reached `100%` recall versus `28.32%` for `pure_gdn` (`p_holm = 1.54e-7`). Plain SWA stayed near chance beyond its window. The supervised `gdn_salience_kv` and `tmt0_swa_salience_kv` arms both reached `100%` at all four lags, using `1,524 B` and `4,128 B` of logical attention/KV state, respectively. The prose probe yielded `7.49–9.51` BPB, and all six arms trailed the train+dev byte unigram. The report retracts its interpretation of the probe as evidence of prose modeling. [Report](w42-d41-i48-why-swa-nondegen-recall.md)

### #144 · W44 eight-slot overload selectivity and multi-document prose

Audited commit `6eeeed58b9da12d8ffe43495469606c87a450c6c` · PASS WITH FINDINGS `9.0/10`, `0/0/0/3` · `1,928 passed` on VPS. [`feat/w44-d41-i48-d52-overload-selectivity-prose`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w44-d41-i48-d52-overload-selectivity-prose)

With eight slots under overload, `gdn_salience_kv_sup` reached `85.71%` beyond-window recall and `71.53%` latest-of-four accuracy at `888 B` of logical attention/KV state. The matched `gdn_salience_kv_e2e` arm reached `24.87%` beyond-window recall (`+60.84 pp` for auxiliary supervision, `p_holm = 9.19e-8`). The supervised `tmt0_swa_salience_kv_sup` arm reached `85.42%` beyond-window recall at `3,492 B`. All six arms scored `3.43–3.64` BPB on the two-document held-out prose sample, below its `4.084265` BPB byte bigram. For the L1 key-class finding, both supervised banks always picked a value belonging to the queried key on revision probes, with the stale value chosen on about `28%` of probes. Target keys A–D and decoy keys E–P came from disjoint letter ranges, giving the model a lexical cue for assignment class. [Report](w44-d41-i48-d52-overload-selectivity-prose.md)

## Results from #135–#140

### #135 · W31 early-stage SalienceKV async pipeline

[`feat/w31-d51-d52-early-stage-kv-pipeline`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w31-d51-d52-early-stage-kv-pipeline) · Audited commit `a77db6fe37b772c799b4dbe99f5066d4b1c6085a` · Codex `10/10`, `0/0/0/0` · `737 passed` on VPS.

At `n = 5`, placing SalienceKV in Stage 0 of the decoupled pipeline reached `82.50 ± 23.86%` beyond-window recall at `0.0` cross-stage gradient. Rear KV reached `28.33%`, a `+54.17 pp` gain for Stage 0 (95% paired CI `[+24.36, +83.97] pp`, `p_holm = 0.03571` per metric). Zero contrasts survived pooled Holm correction. Prose BPB rose by `0.478` versus end-to-end early KV (`1.177` vs `0.700`). Superiority over end-to-end recall and the proposed gradient-path mechanism remain unestablished. [Report](w31-d51-d52-early-stage-kv-pipeline.md)

### #136 · W36 high-power D#49 starvation and KV

[`feat/w36-d49-hard-span-kv-starvation`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w36-d49-hard-span-kv-starvation) · Audited commit `6145a66e34eca7d2e7edf9c9a7bf4b1731b0956f` · Audit `0/0/0/4` · `1,527 passed` on VPS.

Across eight paired seeds, mean live recall was `65.54%` for `gdn@1.0` vs `19.68%` for `tmt0` (`+45.86 pp`, `p_holm = 4.42e-5`). At mix `0.5`, the CMS arm reached `59.40%` vs `29.45%` for SMT (`+29.95 pp`, `p_holm = 0.0114`). These two contrasts also survived in the all-state reliance family. The selective Titans reset effect (`−0.69 pp` live minus reset, `p_holm = 0.07434`), the GDN mix contrast (`+13.06 pp`, `p_holm = 0.23652`) and the SalienceKV contrasts were inconclusive. Only the SMT arm carried Titans state, and the design had no joint SalienceKV + SMT arm. [Report](w36-d49-hard-span-kv-starvation.md)

### #137 · W33 early-stage KV bimodal stability

[`feat/w33-d51-d52-early-kv-bimodal-stability`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w33-d51-d52-early-kv-bimodal-stability) · Audited commit `b5543422ee648ee2183251e02cebb6d48eeedd4d` · Audit `0/0/0/2` · `886 passed` on VPS.

At `n = 8`, the W32 reference reached `39.84%` beyond-window recall. The three Stage-0 interventions reached `46.55%` (`warm25`), `39.65%` (`warm50`) and `43.88%` (`warm_explore`). All Family A `p_holm = 1.00` and every paired interval spanned zero. The observed collapse rate was `2/8` for `warm25` vs `4/8` for the reference (paired exact McNemar `p = 0.625`). Stabilization remains unconfirmed, and the frozen leak verifier could miss NaNs or gradients whose squares underflowed. [Report](w33-d51-d52-early-kv-bimodal-stability.md)

### #138 · W38b two-hop KG, PPR and OOD preservation

[`feat/w38b-i15-d52-kg-2hop-clean`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w38b-i15-d52-kg-2hop-clean) · Audited commit `91c5c5a2319861b71f35ae1cff9fab1b3d4a1e75` · APPROVED `0/0/0/0` · `1,498 passed` on VPS.

At `n = 8`, `gdn_ppr_gated` reached `100%` 1-hop, `95.57%` 2-hop and `77.99%` revised recall. The three contrasts against `gdn_base` had `p_holm = 2.49763e-8`, `4.9674e-7` and `1.37008e-6`, respectively, across the 24-test family. OOD prose BPB rose from `5.803040` to `6.662568` (`+0.860`, 95% paired CI `[+0.632194, +1.086863]`), failing the `+0.10` preservation gate. No arm met the joint criterion, and adding SalienceKV to PPR yielded no Holm-significant difference. The recall tasks use synthetic episodes, and the OOD gate covers eight registered sentences. [Report](w38b-i15-d52-kg-2hop-clean.md)

### #139 · W32 prose BPB scaling in decoupled Stage-0 KV

[`feat/w32-d51-d52-early-kv-bpb-scaling`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w32-d51-d52-early-kv-bpb-scaling) · Audited commit `35c5a9c7fb87f16456f484aeb12a441d8977ee0c` · Audit `0/0/0/1` · `817 passed` on VPS.

Pairing Stage-0 KV with `tmt0` and forwarding an RMSNorm-scaled detached residual (`pair_lnh0`) reduced prose BPB to `0.836–0.838` from the W31 reference's `1.150` (`p_holm = 0.04834` per metric only). This reduced the reference's BPB penalty by about `68%`, with the best arm still `+0.148` BPB above end-to-end training. Pairing-arm recall gains were inconclusive (`p_holm ≥ 0.52`). The W31 reference reached `43.62%` on the fresh `33401..33478` cohort versus `82.50%` in W31, with strong seed-level variability. [Report](w32-d51-d52-early-kv-bpb-scaling.md)

### #140 · W39 long-horizon BPE weight tying

[`feat/w39-d41-bpe-long-horizon-tying`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w39-d41-bpe-long-horizon-tying) · Audited commit `251aaeefb2b96c1fb9555c37ed0171a4be489c5c` · APPROVED `0/0/0/0` · `1,508 passed` on VPS.

At `n = 8`, the embedding-side parameter share was `42.78%` for `tied_full` and `43.91%` for `tied_decoupled_lowrank_scale` versus `60.17%` for `untied`. Mean evaluation BPB rose between updates `80` and `4000` in every arm, from `1.250` to `2.060` for full tying, `1.243` to `1.827` for decoupled tying and `1.270` to `2.659` for untied. The relative changes from updates `20` to `4000` were `−0.607` and `−0.988` BPB for the tied arms versus untied (`p_holm = 0.0379` and `0.0308` in the `m = 3` slope family only). The partial-tying slope (`p_holm = 0.144`), individual checkpoint contrasts and coherence contrasts were non-significant. [Report](w39-d41-bpe-long-horizon-tying.md)

## Results from #131–#134

- **#131 · Hybrid SWA active unlearning (R12).** All four confirmatory contrasts had Holm-adjusted `p = 1`. The hybrid left the `5x` repeated-stale lag unresolved, and unchanged-recall non-inferiority was inconclusive (`−2.97 pp`, 95% CI `[−17.17, +11.23]` against a `−2 pp` margin). Both backbones recorded zero wrong or stale pooled writes under R12 and R12b, with a peak preservation sidecar of `885 B`. [Wave 29 report](w29-r12-hybrid-swa-active-unlearning.md)
- **#132 · Non-adjacent layout generalization (D#52).** At code load `0.40` on the two non-adjacent layouts, the context arm improved K16 and revised retention by `28.5–35.1 pp` and four-choice recall by `21.1–23.8 pp` over the carried arm (all Holm-adjusted `p < 0.001`). Conditional recall was `98.2–99.4%` on retained probes. With lexical overlap, the context writer admitted `39.80%` of eligible code bytes, exceeding the `1%` target. [Wave 33 layout report](w33-d52-nonadjacent-layout-generalization.md)
- **#133 · Byzantine pipeline activation verification (D#51 × D#47).** Full stage re-execution detected every malicious transfer and recovered clean BPB and recall in the four tested cells. Commitments detected post-commit equivocation and accepted attacks that committed to the corrupt payload. Spot checks at probabilities `0.10 / 0.25 / 0.50` detected `9.2% / 25.5% / 50.9%` of binding-consistent attacks. Clean recall was near four-choice chance, and zero recall contrasts survived Holm correction. [Wave 33 activation report](w33-d51-d47-pipeline-activation-byzantine.md)
- **#134 · Multi-scale conditional KV (D#52).** The multi-scale arm reached K16 retention of `100.00% / 100.00% / 99.61%` on the adjacent, multi-byte and lexical-overlap layouts at code load `0.40`. Code-write rates were `0.00% / 0.00% / 2.09%`, so lexical overlap missed the `1%` cap. On both broken layouts, retention and four-choice recall improved over the context arm while conditional accuracy on retained K16 and revised probes fell. [Wave 34 report](w34-d52-multiscale-conditional-kv.md)

The Wave 27 deterministic-integer Byzantine study at `df71df51` is standalone.

## Wave 30–32b results

- **#122 · Rear SalienceKV in a decoupled pipeline (D#51 × D#52).** End-to-end training (`e2e_k1`) gained `14.27 pp` of beyond-window recall over dense SWA (`p_holm = 0.00676` per metric, about `0.0338` with pooled metrics). The prose BPB difference was `−0.0003` (95% paired CI `[−0.2119, +0.2114]`), leaving equivalence uncertain. The matched `K = 2` and `K = 4` stop-gradient comparisons showed no significant recall advantage. The rear SalienceKV arm fell to near chance, and boundary alignment did not restore its end-to-end recall. Pipeline bubble estimates come from a simulator. [Wave 30 report](w30-d51-d52-salience-kv-pipeline-recall.md)
- **#123 · High-power partial-vocabulary tying (D#41).** At `n = 8`, prefix-only and gradient-decoupled tying improved BPE hybrid live recall by `42.77 pp` and `30.37 pp` over plain tying (`p_holm = 0.00189` for each). Three of four gates passed. The joint gate failed because the gradient arm's mean `byte:tmt0` prose BPB rose by `0.049` (95% paired CI `[-0.099, +0.196]`). [Wave 31 report](w31-d41-partial-vocab-high-power.md)
- **#124 · Supervised sparse overwrite under code distractors (D#52).** At 40% code, the sparse arm reached 100% `K = 16` and latest-value recall, writing zero of 194,163 eligible code-origin tokens. The sparse arm used oracle training-layout labels for definition positions and key identity. The study did not isolate the effect of architecture from supervision. Baseline recall showed no significant degradation across 0%, 15% and 40% code (Holm-adjusted `p >= 0.44`), so the advantage was present across ratios. [Wave 31 report](w31-d52-salience-kv-code-distractors.md)
- **#125 · SalienceKV overload and in-place revision (D#52).** With 16 slots, beyond-window overwrite recall fell from `90.8%` at `K = 16` to `76.1%` at `K = 24`. The revision verdict was `overwrite_wins=NO` at `n = 5`. Against ordinary SalienceKV, the latest-value recall gain (`+19.8 pp`) and obsolete-value intrusion reduction (`−14.3 pp`) both missed Holm significance. [Wave 30 report](w30-d52-salience-kv-overload-multibind.md)
- **#126 · ZK-bound gradient verification and spot checks (D#47).** At width 256, analytic accounting estimated `78.9 M` constraints for `tmt0` and `86.9 M` for `gdn` on a padded 129-token batch. No real ZK prover or succinct verifier was built. CPU spot checks at `p_audit = 0.10 / 0.25 / 0.50` detected `9.7% / 24.0% / 48.1%` of consistent poison rounds in the modeled setting. [Wave 31 report](w31-d47-zk-bound-vs-spotcheck.md)
- **#127 · Label-free sparse writes under code distractors (D#52).** Zero explicit labels reached the model or loss. At code ratio `0.40`, the sparse writer admitted `0.32%` of eligible code offers from the closed pool. The unsupervised neural reader reached `27.67%` K16 and `25.78%` revised recall, missing the `90%` goal in both cells. The cache objective assumes adjacent keys and values. [Wave 31 report](w31-d52-unsupervised-code-distractors.md)
- **#128 · Deterministic adjacent-byte reader (D#52).** Matching `tokens[slot-1] == query` recovered `100.00%` of retained targets in the tested synthetic layout. At code ratio `0.40`, overall recall reached `82.75%` for revised keys and `59.70%` for K16, both below `90%`, while the writer admitted `4.24%` of eligible code offers. [Wave 32 report](w32-d52-unsupervised-reader-alignment.md)
- **#129 · SalienceKV consolidation under a 25 KB cap (I#48 × D#52).** Uniform replay restored `93.0%` D1–D3 beyond-window recall versus `55.7%` with zero replay (`p_holm = 0.0075`). Both the gate-based KL anchor and frozen gate missed the preregistered criterion for beating uniform replay (protector verdict `NO` for both). [Wave 30 report](w30-i48-d52-salience-kv-cl-consolidation.md)
- **#130 · Count writer with learned cosine-attention readout (D#52).** At code ratio `0.40`, K16 retention and overall K16 recall both reached `100.00%`. Recall given a bank hit also reached `100.00%`. The writer admitted `0.00%` of eligible code offers from the closed pool and `0.88%` in an audit with unseen snippets, where retention fell to `94%` in one cell. The result requires a one-byte adjacent key and value. Both readers tested on a non-adjacent layout fell to `25%` four-choice chance. [Wave 32b report](w32b-d52-unsupervised-retention-neural.md)

## Wave 29 and 30 results from #117–#121

- **#117 · Partial hybrid tying.** Both higher-rank and gradient-decoupled heads missed the joint BPE live-recall and byte prose BPB target. Gradient decoupling gained `11.25 pp` on BPE hybrid live recall versus plain tying (`p_holm = 1.000`) and `10.16 pp` on the secondary byte `tmt0` live-recall contrast (`p_holm = 0.00897`). [Wave 29 report](w29-d41-partial-hybrid-tying.md)
- **#118 · Compiled fixed-buffer SalienceKV.** Streaming averaged `206.7` versus `110.4 tok/s` for Wave 29 eager salience (`+87.2%`, `p_holm = 0.084`). The `B = 32` step microbenchmark reached `3.65–3.76×` dense SWA throughput. Compiled and eager matched on all 35 seed-by-span recall measurements, with `84.74%` mean beyond-window recall and `0.43659` prose BPB. [Wave 30 report](w30-d51-d52-compiled-salience-kv-backend.md)
- **#119 · Asynchronous `local_ce`.** Prose BPB was lower than diffusion in `8/9` cells (`0/9` Holm-significant), with a `37.5%` smaller analytic peak stage hidden-memory estimate on `[2,2,2,2]` and `[1,2,2,3]`. At `K = 4` and `tau = 1`, `tmt0x7+swa` lost `7.7–10.6 pp` live recall versus end-to-end training across nine decoupled regimes (`3/9` Holm-significant). Boundary distillation had zero Holm-significant gains over `local_ce` on prose BPB or recall. [Wave 29 report](w29-d51-local-ce-async-pipeline-scaling.md)
- **#120 · R12 trust-gated KV eviction.** The width-48 experiment evicted `39` obsolete slots by the cumulative `10x` cadence and recorded `0` wrong or stale pooled writes. The primary repeated-stale `5x` comparison was null on revised recall (`25.0%` in both KV arms). Obsolete recall moved up `2.50 pp` (`p_holm = 0.8713`). [Wave 30 report](w30-r12-salience-kv-active-unlearning.md)
- **#121 · Partial-vocabulary split tying.** The prefix-only arm gained `39.53 pp` of BPE hybrid live recall over plain tying (`p_holm = 0.01714`), with byte prose BPB increases of `0.162` and `0.105`. Scaling the tied-tail gradient to `0.25` met the byte BPB gate but missed the Holm recall gate (`+33.12 pp`, `p_holm = 0.49643`). Both arms missed the joint criterion. [Wave 30 report](w30-d41-partial-vocab-split-tying.md)

## Contents

- [Results from #163–#164](#results-from-163164)
  - [W59 · #163](#163--w59-dense-lm-and-memory-bottleneck-objectives)
  - [W60 · #164](#164--w60-decoupled-recall-only-memory-bottleneck-and-lag-curriculum)
- [Results from #159–#162](#results-from-159162)
  - [W51 · #159](#159--w51-bpe-reshead-on-the-all-colon-s16-task)
  - [W55 · #160](#160--w55-exchangeable-grokking-curriculum)
  - [W58 · #161](#161--w58-causal-shifted-key-delta-fast-weights)
  - [W57 · #162](#162--w57-bpe-surprisal-and-content-write-symmetry)
- [Results from #153–#158](#results-from-153158)
  - [W52 · #153](#153--w52-bpe-reinvestment-in-width-and-depth)
  - [W50 · #154](#154--w50-all-colon-convergence-and-soft-kv-capacity)
  - [W49 · #155](#155--w49-bpe-residual-adapter-tying-and-reinvestment)
  - [W53 · #156](#156--w53-exchangeable-all-colon-recall-without-positional-cues)
  - [W54 · #157](#157--w54-bpe-reshead-under-zero-positional-cues)
  - [W56 · #158](#158--w56-bpe-reshead-symmetry-interventions)
- [Results from #145–#152](#results-from-145152)
- [Results from #141–#144](#results-from-141144)
- [Results from #135–#140](#results-from-135140)
- [Experimental standards](#experimental-standards)
- [1. Core throughput, blocks & tooling](#1-core-throughput-blocks--tooling)
- [2. Hybrid recurrent-attention (I#48 / I#7) & continual learning](#2-hybrid-recurrent-attention-i48--i7--continual-learning)
- [3. Strictly-online complex recurrence (I#10) & beyond-window recall](#3-strictly-online-complex-recurrence-i10--beyond-window-recall-i10-x-i48)
- [4. DiffusionBlocks, K-scaling & H-Net workarounds (D#51)](#4-diffusionblocks-k-scaling--h-net-symmetrical-io-workarounds-d51)
- [5. Continual-learning unlearning & trust gate (R8-R12)](#5-continual-learning-unlearning--trust-gate-r8-r12)
- [6. Honest negatives & additional partner diagnostics](#6-honest-negatives--additional-partner-diagnostics)
- [Wave 28 and 29](#wave-28-and-29)
- [7. Reproducing benchmarks & standalone branch directory](#7-reproducing-benchmarks--standalone-branch-directory)

## Experimental standards

Every benchmark in this branch follows the same protocol. If you add one, please hold it to the same bar.

- **Parameter-matched comparisons.** Architectures are compared at matched trainable-parameter counts (the spread is reported in every doc, typically `<= 3%`, and at most `5%`), with the hidden width adjusted per architecture. Matched update budgets and matched token counts are used throughout.
- **Disjoint development and held-out seeds.** Hyperparameters are chosen on development seeds `(11, 22, 33)`. The code and tests are frozen before the held-out run, which generally uses five fresh seeds. The Wave 28 unequal-depth study uses ten. Canonical benchmark commands use an exclusive lock file to prevent accidental reruns at the same output path.
- **Paired statistics with multiplicity control.** Comparisons use paired Student-t tests across seeds with Holm-Bonferroni correction within each pre-declared family. Reports give raw and adjusted `p` values and confidence intervals. See each report for its sample size and interval construction.
- **`FormatControl` baselines.** A control arm trains on a fresh stream from the original task distribution instead of the new domain. It separates "the model forgot" from "the model lost the answer format".
- **Exact causality checks.** Every sequence model is checked for future-token leakage: changing tokens after position `t` must change the output at `t` by exactly `0.0`, for both the step-by-step path and the vectorized training path. These are unit tests, not approximations.
- **Honest reporting of null and negative results.** Where a hypothesis failed or a test lacked power, the doc says so in the first paragraph. Sections 3 to 6 contain several such results on purpose.

Chance floors, parameter counts, seeds, freeze commits and file digests are in the individual reports.

## 1. Core throughput, blocks & tooling

**Batched `(B, T)` training** (`feat/batched-training`). `tmt train --batch-size B --seq-len T` trains on `B` parallel lanes of up to `T` tokens per optimizer update, instead of one token per update. The `tmt0` block carries its online eligibility traces across windows exactly (autodiff inside a window, a probe at the initial state for the history before it), and the `(1, 1)` configuration reproduces the original scalar update. The reported speedups over the single-lane path are `131.6x` on GPU and `37.5x` on CPU. Two caveats: those figures come from my own benchmark runs and the test suite checks numerical equivalence with the scalar path rather than speed, so please re-measure on your hardware; and only `tmt0` supports windows so far (other blocks reject `batch_size > 1`).

**Parallel sweep runtime** (`feat/parallel-sweep-runtime`, Issue #9). `tmt sweep grid.json sweep.json --seed S --workers N` runs each candidate in a fresh spawn process with its own checkpoint directory. The coordinator writes `results.jsonl` and `sweep.json` atomically in grid order, records per-candidate status, error and elapsed time, and finishes as `complete_with_errors` if some candidates fail. The default of one worker keeps the old sequential, stop-on-first-failure behaviour. In the parallel path the coordinator process does not import MLX (a test blocks the import to check this), so it does not hold device memory itself.

**`tmt1`: input-gated online trace block** (`feat/gated-trace-block`). A diagonal recurrent block whose retention and write gates depend on the encoder input, with exact online eligibility traces for every gate parameter, so the recurrence stays diagonal and `O(dim)` per step even in a stack. It shares a diagonal-trace base class with `tmt0`. It is covered by unit tests (including rejection of non-finite runtime fields on restore) but has no held-out benchmark yet.

**`gdn` and `cms` blocks** (`feat/gdn-cms-block`, included in the continual-learning merge below). `gdn` is a gated delta-rule matrix-memory block with an online decay-eligibility trace. `cms` is a continuum-memory block with fast, medium and slow FFN memories on log-spaced half-lives. Both were fixed to have correct runtime gradients and state validation before anything else was built on them.

**Other blocks registered by this branch:** `swa` (`CausalSWABlock`, section 2), `complex_rot` (section 3), `gdn_smt` and `gdn_cms` (hybrid blocks from the D#49 study, section 6) and `complex_rtrl_2x2` (a `ComplexRTRLBlock`, registered when `tmt.runtime.complex_rtrl_i10` is imported, section 3). The KG-PPR reinjection gate (`tmt.model.kg_ppr`, section 6) is an optional residual path on `tmt0` and `gdn`, not a separate block.

**Linux / WSL install and sweep helpers** (`feat/linux-cuda-install`). `scripts/install_linux.sh --auto|--cuda|--cpu` creates the virtualenv, installs `mlx[cuda12]` or `mlx[cpu]`, works around WSL2's small `tmpfs`, stages CUDA headers for NVRTC when no toolkit is installed, and runs a smoke check. `scripts/run_sweep_linux.sh` is a portable multi-seed sweep runner. Both are covered by script-validation tests.

**Opt-in weight tying, D#41** (`feat/w27-d41-weight-tying-batch`, report [`w27-d41-weight-tying-batch.md`](w27-d41-weight-tying-batch.md)). `Model(config, merges, tie_weights=True)` (or `'tie_weights': True` in the config) shares the input embedding with the output head through `nn.Embedding.as_linear`. It is off by default, so existing checkpoints, configs and tests behave exactly as before. The shared matrix is counted once: the decoder keeps a reference in a tuple so MLX's parameter traversal neither double-counts it nor applies the optimizer update twice, and tied checkpoints contain no decoder tensors. I tested `tmt0` and `tmt0x3+swa` at byte (`V = 257`) and BPE (`V = 1,025`) vocabularies with five fresh held-out seeds and Holm correction.
- Tying at the same width cuts trainable parameters by `30.7%` to `46.0%`.
- On `bpe1025:tmt0` it raises training throughput by `+56%` at `B = 8` (`p_holm = 0.046`) and `+78%` at `B = 32` (`p_holm = 0.087`, not significant). Peak activation memory barely moves (`0.0-2.4%`) because the `(B, T, V)` logits dominate it.
- The costs are real. At `V = 257`, tying hurts `tmt0` prose by `+0.894` BPB (`p_holm = 0.027`). On `bpe1025:tmt0x3+swa` live recall drops `21.72 pp` (`77.5%` to `55.8%`, `5 of 5` seeds, but `p_holm = 0.44`, so not established).
- Spending the saved parameters on a wider trunk (`iso-total`) did not beat the untied model on prose or recall, and it was slower and used more peak memory (`+16.0%` to `+30.6%` at `B = 32`).

This is a parameter-saving option for large vocabularies, not a quality win, and I would leave it off for byte-level models.

**Backward compatibility.** Checkpoints stay at version 2 and batched runs save lane zero's runtime fields in the original single-lane layout, so existing checkpoints load and old tests are unchanged. Heterogeneous stacks use an optional `block_stack` config key that is ignored when absent.

## 2. Hybrid recurrent-attention (I#48 / I#7) & continual learning

Reports: [`i48-hybrid-recall-headroom.md`](i48-hybrid-recall-headroom.md), [`w26-hybrid-swa-cl-consolidation.md`](w26-hybrid-swa-cl-consolidation.md), [`w26-swa-cl-tight-budget-4domain.md`](w26-swa-cl-tight-budget-4domain.md).

**`CausalSWABlock` hybrid.** Replacing the last layer of a four-layer stack with a strictly causal sliding-window multi-head attention block (`swa`, window `W = 48`, 2-tap causal key projection, learned relative position bias) lifts associative recall from near chance to near ceiling. Six four-layer stacks were parameter-matched to within `1.74%` and trained on identical token counts (five held-out seeds, chance floor `25%`):

| Comparison | Hybrid | Pure | Difference | Holm result |
| --- | ---: | ---: | ---: | --- |
| `tmt0x3+swa` vs `tmt0` | `98.6%` | `47.5%` | `+51.1 pp` | `p_holm = 0.00007` |
| `cmsx3+swa` vs `cms` | `98.8%` | `44.5%` | `+54.2 pp` | `p_holm = 0.00017` |
| `gdnx3+swa` vs `gdn` | `88.8%` | `33.6%` | `+55.2 pp` | `p_holm = 0.0094` (4 of 5 seeds reach 94-100%, one stalls at `54.7%`) |

`tmt0x3+swa` also reaches `97.5%` on live autoregressive 2-hop recall with no teacher forcing on the bridge, and its training throughput matches pure `tmt0` (`3,718` vs `3,724 tok/s`). Honest trade-offs: pure `gdn` still has the best prose BPB (`1.34`), and with no replay every stack forgets the old facts back to chance after a distribution shift. What survives is the in-context retrieval circuit, not the stored facts.

**Memory-capped continual learning (`<= 25 KB`).** W26 tests six strategies under a hard cap of `25,000 B` of retained state, on both `tmt0` and `tmt0x3+swa`. On `tmt0x3+swa`, a packed replay ledger lifts Domain-A retention from `25.0%` (no replay) to `98.8%` (`+73.75 pp`, `p_holm = 0.00028`, 5 of 5 seeds), and a top-8 logit prose anchor from the pre-shift model gives the best post-shift prose BPB (`1.76`, versus `3.64` with no replay) at `77.5%` retention. The hybrid retains more than `tmt0` under every `<= 25 KB` strategy. A buffer-free int4 LwF teacher cuts prose drift but cannot prevent forgetting the facts (`27.5%` vs `25.0%`).

**Four-domain eviction pressure (`4 / 10 / 25 KB`).** W26B repeats this over four sequential domains. After the fourth domain, uniform replay packing retains `74.6% / 81.3% / 95.4%` of the earlier domains at `4 / 10 / 25 KB`. At `25 KB`, surprise-weighted (salience) replay retains `83.3%` and the KL anchor `80.8%`, so uniform packing honestly wins on retention (`+12.1 pp` over salience, `p_holm = 0.0067`). The KL anchor's advantage is in prose: `2.34` BPB versus `5.84` with no replay. `tmt0x3+swa` does not beat `tmt0` on fact retention at a matched `10 KB` anchor (`+1.25 pp`, `p_holm = 0.53`) but does on live recall (`95.9%` vs `38.9%`).

**Caveats.** One task family, one hybrid design, five seeds, models of about 42K parameters. Salience weights here are not tuned beyond a small development grid.

## 3. Strictly-online complex recurrence (I#10) & beyond-window recall (I#10 x I#48)

Reports: [`i10-complex-rtrl-traces.md`](i10-complex-rtrl-traces.md), [`w26-i10-i48-complex-swa-hybrid.md`](w26-i10-i48-complex-swa-hybrid.md).

**`complex_rtrl_2x2`.** A complex-pair recurrent block (log-spaced half-lives, input-dependent rotation) whose full `2x2` pair Jacobian is propagated by exact online RTRL eligibility traces: no BPTT, `O(1)` state per sequence. Measured against unrolled BPTT, the gradient cosine similarity is `1.00000003` with max absolute difference `6e-8`; the diagonal-only trace variant is only `0.916` (`40%` relative error), which is the evidence that the cross-coupling matters. On held-out multi-timescale recall (spans `4 / 16 / 64`, five matched arms, `<= 1.81%` parameter spread) it reaches `88.0%` mean recall versus `31.7%` for `tmt0` and `29.0%` for `gdn`. The costs: about `7.9x` slower per CPU training step than `tmt0` (`158` vs `1,243 tok/s`) and no better next-byte BPB. A multi-timescale diagonal `tmt0` with the same initial spread already reaches `79.0%`, so most of the gain over plain `tmt0` comes from initial timescale spread rather than rotation.

**Beyond the attention window (`W = 24`).** The follow-up asks whether complex rotation can carry recall past the sliding window, using `ComplexRotBlock` (`complex_rot`, trained with vectorized BPTT rather than online traces) in six parameter-matched four-layer stacks, with the binding at distance `16` (inside the window) or `48 / 80` (beyond). The window wall is breached but not solved: every arm with a multi-timescale or learned-to-stretch recurrent state recalls `43-51%` beyond the window, about twice the `25%` chance floor (Holm `p <= 0.012`), and no arm exceeds `51.1%`. Rotation is not significantly better than diagonal multi-timescale decay at matched parameters (`-2.5 pp` and `-3.1 pp`, `p_holm = 1.00` and `0.38`). Initialization is not destiny: the narrow-init `tmt0x3+swa` stretched its learned half-lives to `86.6` tokens, held `94.4%` in-window recall, and matched the complex hybrids beyond the window. One caveat I want to be upfront about: the rotation speed `theta_max` was tuned on the complex arm only, which favours it, and it still did not win.

## 4. DiffusionBlocks, K-scaling & H-Net symmetrical-I/O workarounds (D#51)

Reports: [`w26-d51-diffusion-blocks-recurrent.md`](w26-d51-diffusion-blocks-recurrent.md), [`w26-d51-k-scaling-hnet.md`](w26-d51-k-scaling-hnet.md), [`w27-d51-unequal-blocks-hnet.md`](w27-d51-unequal-blocks-hnet.md). The question from Discussion #51 is whether DiffusionBlocks (arXiv:2506.14202), which was built on transformers, works for non-transformer architectures.

**Important scope note.** My `diffusion_blocks_k2` regime is a lightweight per-stage auxiliary denoising-bridge approximation, not the full published noise-level partitioning across blocks. All conclusions below are about this variant.

**Non-transformers vs a transformer control.** Four parameter-matched four-layer stacks (`tmt0`, `gdn`, `tmt0x3+swa`, and a causal-attention-only control `swax4`) were trained end to end, with the `K = 2` bridge, with a greedy local-loss control, and with int8 DiLoCo.
- Under the `K = 2` bridge, `tmt0`, `gdn` and `tmt0x3+swa` all beat `swax4` on prose BPB by `-1.29` to `-1.62` BPB (`p_holm ~ 0.001`).
- End-to-end training still has the best prose BPB overall, and `gdn` and `swax4` degrade significantly under the bridge (`+0.56` and `+0.64` BPB).
- The bridge variant tied greedy local cross-entropy on every quality metric (`p_holm >= 0.44`) while training more slowly.
- `diloco_int8` (2 peers, 10 local steps, int8 outer-delta sync) matched end-to-end quality on all four architectures (`p_holm >= 0.44`) at `33.7-34.0 B/tok`. This is a data-parallel parameter-delta cost compared against a pipeline-parallel activation-boundary proxy, so the byte counts describe different topologies and should not be read as a like-for-like bandwidth comparison.

**`K = 1, 2, 3, 4, 6` scaling.** On iso-parameter six-layer stacks:
- `K = 3` (`[2, 2, 2]`) is the practical knee. It cuts the analytic per-stage activation memory to `33.3%` of end to end and more than doubles the training throughput of the sequential-scan `gdn` (`440` vs `212 tok/s`).
- `K = 4` (`[2, 1, 1, 2]`) gives `0%` additional analytic memory savings over `K = 3` (the largest stage is still two layers) and lowers throughput on `4/4` architectures.
- `K = 6` (one layer per stage) cuts the proxy to `16.7%` but reduces fast-stack throughput by `63-72%` and drops `tmt0x5+swa` live recall by `10.3 pp` (the only Holm-significant recall collapse).
- End-to-end training beats every decoupled `K >= 2` on held-out prose BPB on all architectures, because stop-gradient boundaries inflate gradient-norm variance by `6x-45x`.

**H-Net symmetrical-I/O workarounds.** DiffusionBlocks needs every stage to have identical input and output shapes, which a downsampling H-Net (`T -> T/2 -> T`, verified `0.0` future-token leakage) violates. Two workarounds were compared against end-to-end training within `1.9%` parameter spread:
- `hnet_env_adapter_k3` wraps each compressed stage in a full-resolution `(B, T, D)` envelope. It reduced the analytic activation-memory proxy by `52.7%` at a cost of `+0.52` prose BPB versus end to end, with live recall roughly flat (`31.6%` vs `28.3%`, not significant).
- `hnet_latent_bridge_k3` denoises inside the downsampled latent trunk. Its bridge MSE is `7.4x` lower than the envelope adapter's, yet its byte BPB is worse (`+0.55` vs the envelope adapter, `+1.07` vs end to end) and recall falls to chance. Low latent MSE did not translate into good byte-level quality.

**Unequal `K = 3` block sizes** (`feat/w27-d51-unequal-blocks-hnet`). A follow-up asks whether giving more layers to a bigger-memory device (`[1, 2, 3]` or `[1, 3, 2]`) keeps quality compared with the symmetric `[2, 2, 2]` split. Parameters differ by `0.0%` across partitions (unit-tested). I used six-layer `tmt0` and `tmt0x5+swa` with five fresh seeds.
- `[1, 2, 3]` and `[1, 3, 2]` are not worse than `[2, 2, 2]`. `[1, 2, 3]` had lower prose BPB on `5 of 5` `tmt0` seeds (`3.69` vs `4.84`), but after Holm correction that is not significant (`p_holm = 0.070`), so I read it as "preserves quality", not "improves it".
- Heavy-front `[3, 2, 1]` is the placement to avoid: `+1.645` BPB on `tmt0` (`p_holm = 0.0049`).
- Unequal sizing does not save memory on equal devices: the analytic peak stage is `1.5x` the symmetric one. End-to-end training is still the quality ceiling.
- On the H-Net side, my new `hnet_dual_res_bridge_k3` (an extra alignment loss) did not close the latent-bridge gap: `-0.145` BPB versus the latent bridge, not significant, and the sign flipped between development and held-out seeds. Counting the byte-resolution tensors it needs, its analytic stage memory is the highest of all modes (`367.2 KB`). That figure is an analytic inventory, not measured memory.

**Disclosure about the memory numbers.** The `33.3% / 16.7% / -52.7% / -50%` activation-memory figures in `d51_k_scaling_hnet` are **analytic proxy formulas** (`act_mem_proxy_bytes`, roughly `max(stage depth) x batch x sequence x width x 4 bytes`), not measured memory. Measured process RSS was flat at about `85.7 MB` across all settings at this small scale. In addition, the `-52.7%` for `hnet_env_adapter_k3` mixes two effects: its hidden width is `38` versus `48` for end to end (parameter matching, about `0.79x` on its own), plus about `40%` from the structural partitioning. Do not read `-52.7%` as a pure partitioning gain, and please measure real peak memory on a GPU before relying on any of these numbers.

## 5. Continual-learning unlearning & trust gate (R8-R12)

Reports: [`bpe-unlearning-trust-gate.md`](bpe-unlearning-trust-gate.md), [`w27-r12-5x-unchanged-preservation.md`](w27-r12-5x-unchanged-preservation.md) and the preregistrations and earlier reports listed in section 7 (`distraction-*.md`).

This line of work builds a BPE prose distraction suite (matched focus vs distraction streams, an adversarial variant, a general-conflict suite, and a revision-aware control) and then a rollback-safe gate for deciding which facts may be revised.

**R12 (metadata quorum gate plus replay replacement).** Held out on five seeds, seven regimes, six arms, at `5x` and `10x` exposure:
- Against the previous gate (R11), replacement unlearning cut obsolete answers by `33-52 pp` at `5x` and `38-71 pp` at `10x`, down to `0.0-2.2%` obsolete answers at `10x` in the clean regimes, with `0` wrong or stale writes in every arm, regime and budget row.
- Revised-fact recall at `10x` on clean regimes rose to `88-96%` (from `33-43%`).
- The gate fixes the metadata failures of the previous round: when revision numbers jump, when verification marks are falsely high (spoofed), or when verification is stripped, R12 wrote `100%` of the genuine edits in each of those regimes, where R11-Bounded (jumps) or R11 (false-high marks, stripped verification) wrote none. On clean regimes it matches R11 to the last digit.

**R12b: preserving unchanged facts at `5x`** (`feat/w27-r12-5x-unchanged-preservation`). This targets the `5x` dip listed below. `PreservationSleep` reserves a floor of replay slots, in both the sleep phase and the online-training phase, for facts that have not been superseded, fills them from causal balanced-coverage queues, and keeps the teacher-KL anchor on both (`kl_weight = 2.0`, chosen on development seeds only). Held out on five fresh seeds, six regimes, four arms:
- At `5x`, unchanged-fact recall is above R11 in `6 of 6` regimes (`+0.47` to `+5.00 pp`), so the dip is gone on point estimates. None of those contrasts survives Holm correction with five seeds (smallest family `p_holm = 0.42`), so this is a consistent direction, not a proven effect.
- It misses the `<= 2.0%` obsolete-answer target at `10x`: the mean over the clean and spoofed regimes is `2.56%` (`2.81-3.75%` in three of the five), about the same as R12.
- It writes nothing wrong: `0` wrong or stale writes in every row, and `100%` of genuine edits handled.
- The trade-off: early (`5x`) unlearning is slower than R12 (for example `37.5%` vs `21.3%` obsolete in `contested-repeated-stale`), and `10x` revised recall in the stripped-key cohort is `10 pp` lower than R12.

**What did not work or is not established.**
- Recall of unchanged facts at `5x` exposure dipped by `5.9` to `14.4 pp` versus R11 in three regimes (none survive Holm with five seeds, but the direction is consistent). This missed a preregistered expectation; R12b above addresses it on point estimates only.
- Counter-conditioning (`R12-Suppress`) never produced a Holm-significant gain.
- With stripped keys, only the text-fallback writes are recovered; the unsigned cohort reached just `21-26%` revised recall.
- The frozen report script had a bug that I could not fix in place; a wrapper added after the freeze is documented in the report. The freeze and all numbers come from the single frozen run.

## 6. Honest negatives & additional partner diagnostics

**D#49: hard-span recurrence starvation** ([`d49-hard-span-starvation.md`](d49-hard-span-starvation.md)). I tested whether giving more weight to local recurrence starves a memory path (CMS-FFN and a self-modifying Titans memory, `gdn_cms` and `gdn_smt`) in a non-saturating regime (`gdn` at `62.4%` recall, between the `12.5%` chance floor and the ceiling). This was a low-power null: `0 of 14` Holm-corrected contrasts (7 recall, 7 live-minus-reset gap) survive, with Holm intervals extending 27 to 60 pp either side of the estimate, and every point estimate points opposite to starvation (more local recurrence did not hurt). A secondary finding from W24, a span degradation of `gdn/0.5+SMT`, did not replicate. The dominant source of variance is whether a seed's optimization takes off at all.

**I#15: KG-PPR memory routing** ([`kg-ppr-gdn-2hop-i15.md`](kg-ppr-gdn-2hop-i15.md)). A zero-initialized, affine-free LayerNorm residual gate for personalized-PageRank reinjection on `tmt0` and `gdn`, designed so that a closed gate is an exact no-op. The held-out family of 24 paired tests yields `0` Holm wins. 2-hop recall on never-trained chains stays near zero, and TMT0 prose BPB moves about `4.8` the wrong way (interval includes zero). The only nominally significant effect (revised facts on `gdn`) is simply the revised graph being visible to retrieval.

**D#41 (earlier, separate topic): vectorized MoE for traces on Apple GPU** (standalone branch [`feat/mlx-moe-traces-coherence-v2`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/mlx-moe-traces-coherence-v2), not merged here). A sparse eight-expert, top-2 recurrent MoE with compiled gather-based expert matmuls reaches `105k tok/s` at batch 64 on Metal, versus `175-247k tok/s` for matched dense models, so the sparse path is slower at this size. At 128 updates, no variant produced a single AST-valid code completion (`0` exact, `0` AST), and BPB was worse than the dense matches. Three seeds, a small synthetic corpus, throughput measured while another job shared the machine, and the expert block uses truncated gradients rather than the exact eligibility-trace contract. I did not merge this branch because its history is not cleanly separable from unrelated work; the report is on that branch at `docs/mlx-moe-traces-coherence-v2.md`.

**Other continual-learning branches** (standalone, not merged here): [`feat/sleep-consolidation-v2`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/sleep-consolidation-v2), [`feat/titans-episodic-meta`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/titans-episodic-meta), [`feat/titans-wake-to-sleep-transfer`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/titans-wake-to-sleep-transfer) and [`feat/integrated-cl-suite-v4-selective-lwf`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/integrated-cl-suite-v4-selective-lwf). They are earlier or parallel explorations and have not been brought up to the standards in this document, so treat their numbers as preliminary.

## Wave 28 and 29

### Content-addressed KV memory

Wave 29 (I#48 × I#10 × D#52, `3f988770`) adds a bounded, write-gated KV bank to dense local attention with `W = 24`. The multiscale trunk with `SalienceKVSWABlock` reaches `99.7%` mean recall across lags `48/80/128`, up `47.9 pp` over dense SWA (`p_holm < 0.00001`). Recall at lag `16` is `100%`, and templated prose BPB is `0.454` versus `0.485` for dense SWA. The narrow-trunk variant reaches `97.1%` mean beyond-window recall. Streaming evaluation throughput drops by `40%` and `45%` for the multiscale and narrow variants, respectively. [Wave 29 KV memory report](w29-i48-d52-content-addressed-kv-swa.md)

- **Task capacity.** This is a near-ceiling synthetic four-choice task with four bindings and 16 bank slots. Generalization to natural long-range dependencies remains untested.
- **Stride control.** Both variants score reads by query–key dot product. The `stride_kv` control writes every eighth position, and all 4,480 queried value positions fall at indices `{1,4,7,10}`. Its zero direct value hits follow from that alignment. Other stride phases and denser write schedules remain open comparisons.
- **Bank-hit diagnostic.** A hit records whether the queried value position is in the bank at answer time. The salience variants record `85–94%` hits. Higher recall shows that direct hits are unnecessary for some correct answers. Which alternate path supplied those answers, and whether a direct hit suffices, remain open.
- **Statistical interpretation.** `p_holm` is the Holm-adjusted paired-test p-value and determines significance within the declared comparison family. The displayed `< 0.00001` is a reporting bound. The report's “Holm-Adjusted CI” columns are rank-specific Bonferroni-step intervals. Their coverage is per comparison and they can disagree with the Holm significance decisions.
- **Selection and training.** The salience variant was selected on development seeds. Its discrete selection sends gradients to the salience scorer only through the gates of selected tokens. One narrow-trunk seed reached just `80.5%` recall at lag `128`. Absolute throughput reflects shared-host load.

### Other Wave 28 and 29 results

**Dilated causal SWA (I#48 × I#10, `f8d34e12`).** Fixed geometric taps reach `52.97%` beyond-window recall on the multiscale trunk versus `52.92%` for dense SWA. The narrow `tmt0x3+dilated_swa` variant loses `41.72 pp` at lag `16` relative to narrow dense SWA. The lack of improvement for the multiscale trunk and the narrow model's in-window loss motivated the Wave 29 bank. [Wave 28 dilated SWA report](w28-i48-beyond-window-landmark-swa.md)

**Hardware-agnostic operator dispatch (D#51, `241724ad`).** The opt-in `BackendOps` interface covers recurrence scans, causal SWA and output projection. Against `generic_mlx`, `compiled_chunked` gives `1.14×–1.46×` forward-only speedups in the 8 of 12 cells with Holm-significant gains. MLX peak memory falls by `25.7%` for `tmt0` forward and backward at `B = 8, T = 32` and by `43.7%` in the `tmt0` training run. Maximum FP32 differences are `1.19e-6` forward and `5.96e-8` for gradients. `generic_mlx` and the direct baseline tie exactly on BPB and recall. There are zero Holm-significant BPB or recall differences between the compiled and generic paths. Small-batch forward and backward throughput falls below the generic path for `tmt0` and `tmt0x3+swa` at `B = 1, T = 16`. [Wave 28 dispatch report](w28-d51-ops-backend-dispatch.md)

**Heavy-rear depth at `K = 4` (D#51, `1ed10eb2`).** All `9/9` preregistered `tmt0` BPB contrasts are Holm-significant. The steep heavy-rear partition `[1,1,2,4]` improves BPB by `2.678` versus `[2,2,2,2]` and still trails end-to-end training by `1.079` BPB. There is no Holm-significant quality loss in the 12 staleness contrasts across the tested `tau` values. Greedy `local_ce` has lower BPB point estimates than `diffusion` in `6/6` cells (`0/6` Holm-significant) and `43%` lower analytic peak stage memory at `tau = 0`. [Wave 29 depth scaling report](w29-d51-heavy-rear-k4-batch-scaling.md)

**Ten-seed unequal-depth study and H-Net (D#51, `2e096553`).** On `tmt0` and `gdn`, `[1,2,3]` beats `[2,2,2]` on `10/10` seeds, with mean BPB changes of `−1.392` and `−0.936` respectively. Wave 27 tested the heavy-front `[3,2,1]` partition. The Wave 28 H-Net envelope adapter reduces byte BPB from `3.970` to `3.268` versus the latent bridge (`−0.702` BPB, `p_holm = 0.00002`), closing about `58%` of the gap from the latent bridge to end-to-end training. The compressed `hnet_bottleneck_env_k3` path leaves that gap open, at `+0.033` BPB versus the latent bridge (`p_holm = 0.80248`). [Wave 28 unequal partitions and H-Net report](w28-d51-high-power-unequal-123.md)

**Decoupled tied heads (D#41, `50d76c0e`).** `rmsnorm_scale` and rank-4 `lowrank_proj` add at most `1.85%` of the untied parameter count. Savings are roughly `34–35%` on byte `tmt0`, `42–45%` on BPE models and `29–30%` on byte `tmt0x3+swa`. Both adapters miss the joint byte BPB and BPE SWA recall target. [Wave 28 tied-head report](w28-d41-decoupled-tied-head.md)

## 7. Reproducing benchmarks & standalone branch directory

### Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[test]'          # macOS; on Linux/WSL use: bash scripts/install_linux.sh --auto
```

### Full test suite

```bash
pytest -q -p no:cacheprovider
```

`VPS-AUDIT-CLAUDE-SHOWCASE-W44-49TOPICS` rated the 49-topic showcase at `5b68ae13602e2ac337f71461ed7f3b8e40486727` **APPROVED 9.5/10**. Its Linux VPS CPU run recorded **2,076 passed, 0 failed, 0 skipped in 689.13s (0:11:29)**. The 45-topic predecessor at `431ee975883915220a5d00706916644236229444` recorded **1,848 passed** on Linux VPS.

The 52-topic refresh added **271 targeted tests** (78 W43, 93 W45 and 100 W35). The 55-topic refresh added **629 targeted tests** (132 W46, 355 W37b and 142 W48). `VPS-AUDIT-CODEX-SHOWCASE-55TOPICS` rated the 55-topic showcase at `b4f00c424ac89cb452139257cd37b080bc239edd` **PASS WITH FINDINGS 8/10** (`0/0/2/5`). Its native Linux VPS CPU run recorded **2,976 passed in 880.60s (0:14:40)**.

The 57-topic baseline added **276 targeted tests** (132 W47 and 144 W47B). The VPS Linux CPU certification of `a727d0f7bd3fee62075cf13c8da885d647fe8e66` recorded **3,252 passed**, closing the previous cosmetic test-count update note.

For the 63-topic refresh, the six newly integrated test files recorded **1,508 passed, 0 failed, 0 skipped** on Host R Ubuntu WSL1 with the MLX CPU venv (Python 3.14.4) under each of `umask 0077` and `umask 0022`. The total is W52 (116) + W50 (188) + W49 (398) + W53 (358) + W54 (210) + W56 (238). The VPS Linux CPU certification of `e58ef9e9729b2bb5854ba57b4555a02e0a243709` recorded **4,760 passed**.

For the 67-topic base at `3f6a1e772280d7d6f041d1ae430a49768311707f`, the native Linux VPS CPU certification recorded **5,802 passed, 2 skipped, 0 failed in 1412.65s** (`1,042 passed, 2 skipped` on the 4-wave subset; both skips are branch/environment-specific: W51's standalone freeze-ancestor check and W51's Host R `/var/tmp` payload check). On Host R Ubuntu WSL1 (where `/var/tmp` holds the locked W51 payload), the four wave test files—W51 (375), W55 (360), W58 (39) and W57 (270)—recorded **1,043 passed, 1 skipped, 0 failed** under each of `umask 0077` (`251.79s`) and `umask 0022` (`226.64s`). An ancestor-check compatibility skip guard at `test/runtime/test_w51_bpe_reshead_allcolon_s16.py:1453` runs W51's freeze check (`df4d45b1cd9f2f9af64191e60e3fed079302fa99`) on the standalone `feat/w51-d41-i48-d52-bpe-reshead-allcolon-s16` branch (`090de64b`) and skips it on the integrated showcase tree where `df4d45b1` is outside showcase ancestry.

This 69-topic integration adds **111 targeted tests** (`58` W59 + `53` W60, bringing the total to **5,915** tests) and awaits independent cross-family VPS full Linux CPU certification.

```bash
for mask in 0077 0022; do
  (
    umask "$mask"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" \
      /root/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider \
      test/runtime/test_w51_bpe_reshead_allcolon_s16.py \
      test/runtime/test_w55_zero_pos_cue_grokking_curriculum.py \
      test/runtime/test_w58_causal_shifted_delta_fwm.py \
      test/runtime/test_w57_bpe_surprisal_content_write_symmetry.py
  )
done
```

```bash
for mask in 0077 0022; do
  (
    umask "$mask"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" \
      /root/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider \
      test/runtime/test_w49_*.py test/runtime/test_w50_*.py test/runtime/test_w52_*.py \
      test/runtime/test_w53_*.py test/runtime/test_w54_*.py test/runtime/test_w56_*.py
  )
done
```

For the 52-topic refresh, the three wave test files on Host R Ubuntu WSL1 recorded **271 passed, 0 failed, 0 skipped** under both `umask 0077` and `umask 0022`.

For the 55-topic refresh, Host R Ubuntu WSL1 ran only the three new wave test files (`test_w46_soft_e2e_nolex.py`, `test_w37b_function_def_recall.py` and `test_w48_zero_role_cue.py`) in a git clone on the WSL filesystem. Each of `umask 0077` and `umask 0022` recorded **629 passed, 0 failed, 0 skipped**. The trailing blank line in `test/runtime/test_w37b_function_def_recall.py` is preserved from `b577dec2` for byte-for-byte fidelity.

```bash
for mask in 0077 0022; do
  (
    umask "$mask"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" nice -n 10 \
      /root/tmt-venv-cpu/bin/python -m pytest -q \
      test/runtime/test_w43_*.py test/runtime/test_w45_*.py test/runtime/test_w35_*.py
  )
done
```

Host R Ubuntu WSL1 ran only the four integration test files for #141–#144 in a fresh checkout on the WSL filesystem, using the gated MLX CPU venv (Python 3.14.4). Each of `umask 0077` and `umask 0022` yielded **228 passed, 0 failed, 0 skipped**.

```bash
for mask in 0077 0022; do
  (
    umask "$mask"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 \
      /root/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider \
      test/runtime/test_w40_ppr_ood.py \
      test/runtime/test_w41_swa_alternatives.py \
      test/runtime/test_w42_swa_nondegen.py \
      test/runtime/test_w44_overload_selectivity.py
  )
done
```

`VPS-AUDIT-CLAUDE-SHOWCASE-W32` verified **1,462 passed, 0 failed, 0 skipped** on native Linux VPS for the 39-topic baseline.

During the previous refresh (#135–#140), Host R Ubuntu WSL1 ran the seven wave test files with the gated CPU venv (Python 3.14.4). The run finished with **386 passed, 0 failed, 0 skipped in 65.44 s**. All six waves matched their audited commits byte for byte, and the existing PR #44 compatibility changes were sufficient.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 \
  /root/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider \
  test/runtime/test_w31_early_kv_pipeline.py \
  test/runtime/test_w32_early_kv_bpb_scaling.py \
  test/runtime/test_w33_early_kv_bimodal_stability.py \
  test/runtime/test_w33_early_kv_stability.py \
  test/runtime/test_w36_d49_hard_span_kv_starvation.py \
  test/runtime/test_w38b_kg.py \
  test/runtime/test_w39_bpe_long_horizon.py
```

The previous 31-topic showcase snapshot completed the full compiled MLX CPU suite on Host R WSL1 `Ubuntu` with `965 passed in 486.42 s`, zero failures and zero skips. That run included the earlier showcase integration tests and the tests shipped with #122–#126. Separate CPU smoke checks covered `tmt --help`, `tmt train --help`, a two-update batched `tmt train` run and checkpoint inspection, and reduced Wave 31 development runs.

### Key benchmarks

Run commands from the repository root and use `dev` mode to experiment. The canonical `held_out` commands lock their configured output paths. An alternate output path can acquire a fresh lock. Outputs go to the git-ignored `runs/` directory.

```bash
# Batched training and parallel sweep
tmt train --seed 325 --run run --batch-size 8 --seq-len 64
tmt sweep grid.json sweep.json --seed 325 --workers 2

# I#10: exact online 2x2 RTRL gradients vs unrolled BPTT (seconds)
python scripts/run_complex_rtrl_i10.py --mode grad
python scripts/run_complex_rtrl_i10.py --mode dev --arm complex_rtrl_2x2 --out runs/i10_dev.json

# I#48 / I#7: hybrid recurrent + sliding-window attention
python -m tmt.runtime.i48_benchmark --mode dev --seeds 11 --output runs/i48_dev.json

# W26: memory-capped CL and four-domain eviction pressure
python scripts/run_hybrid_swa_cl.py --mode dev --seeds 11 --workers 1 --output runs/w26_cl_dev.json
python scripts/run_w26b_tight_budget_cl.py --mode dev --seeds 11 --workers 1 --output runs/w26b_dev.json

# I#10 x I#48: beyond-window recall
bash scripts/w26_run.sh dev runs/w26_beyond_window_dev.json   # edit the interpreter path in the script if yours differs

# D#51: DiffusionBlocks, DiLoCo, K-scaling and H-Net workarounds
python scripts/run_d51_benchmark.py --mode dev --seeds 11 --updates 8 --workers 1 --output runs/d51_dev.json
python scripts/run_d51_k_scaling_hnet.py --mode dev --seeds 11 --out runs/d51_k_dev.json

# D#41 weight tying, D#51 unequal blocks, R12b preservation
python -m tmt.runtime.w27_weight_tying_benchmark --mode dev --seeds 11 --output runs/d41_tying_dev.json
python scripts/run_d51_unequal_blocks_hnet.py --mode dev --seeds 11 --out runs/d51_unequal_dev.json
python scripts/run_w27_r12_preservation.py dev-sweep --output-dir runs/r12b_dev --workers 3

# D#49 and I#15
python -m tmt.runtime.span_starvation run --mode dev --out runs/d49_dev --seeds 11 22 33 --workers 3
python -m tmt.runtime.kg_ppr_protocol --split dev --out runs/kg_ppr_dev

# R8-R12: distraction suite and trust gate (see the script's subcommands)
python scripts/run_distraction_trust_gate.py --help
```

Each report documents its own frozen commit, held-out seeds and the exact held-out command. `scripts/w26_run.sh` and the reports contain a fixed interpreter path and a compiler `PATH` entry from the environment where the frozen runs were made; adjust those for your machine. Some frozen reports also describe that environment by hostname.

### Standalone branch directory

Every link below was checked against the fork's branch list. The W26B consolidation entry includes three nested topic branches in the same row.

| Topic | Branch | Included in showcase |
| --- | --- | --- |
| Batched `(B, T)` training | [`feat/batched-training`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/batched-training) | yes |
| Parallel sweep runtime (I#9) | [`feat/parallel-sweep-runtime`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/parallel-sweep-runtime) | yes |
| `tmt1` gated trace block | [`feat/gated-trace-block`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/gated-trace-block) | yes |
| Linux/WSL CUDA install and sweep scripts | [`feat/linux-cuda-install`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/linux-cuda-install) | yes |
| W26B four-domain eviction CL | [`feat/w26-swa-cl-tight-budget-4domain`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w26-swa-cl-tight-budget-4domain), including [W26 SWA continual learning](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w26-hybrid-swa-cl-consolidation), [I#48 / I#7 hybrid SWA](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/i48-hybrid-recall-headroom) and [`gdn` / `cms` blocks](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/gdn-cms-block) | yes |
| I#10 strictly-online 2x2 RTRL | [`feat/i10-complex-rtrl-traces`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/i10-complex-rtrl-traces) | yes |
| I#10 x I#48 beyond-window synthesis | [`feat/w26-i10-i48-complex-swa-hybrid`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w26-i10-i48-complex-swa-hybrid) | yes |
| D#51 DiffusionBlocks and int8 DiLoCo | [`feat/w26-d51-diffusion-blocks-recurrent`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w26-d51-diffusion-blocks-recurrent) | yes |
| D#51 `K` scaling and H-Net workarounds | [`feat/w26-d51-k-scaling-hnet`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w26-d51-k-scaling-hnet) | yes |
| D#49 hard-span starvation | [`feat/d49-hard-span-starvation`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/d49-hard-span-starvation) | yes |
| I#15 KG-PPR memory routing | [`feat/kg-ppr-gdn-2hop-i15`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/kg-ppr-gdn-2hop-i15) | yes |
| R8-R12 BPE suite, trust gate, unlearning | [`feat/bpe-unlearning-trust-gate`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/bpe-unlearning-trust-gate) | yes |
| D#41 opt-in input/output weight tying and batched throughput | [`feat/w27-d41-weight-tying-batch`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w27-d41-weight-tying-batch) | Yes |
| D#51 unequal `K = 3` block sizes and dual-resolution H-Net bridge | [`feat/w27-d51-unequal-blocks-hnet`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w27-d51-unequal-blocks-hnet) | Yes |
| R12b `5x` unchanged-fact preservation | [`feat/w27-r12-5x-unchanged-preservation`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w27-r12-5x-unchanged-preservation) | Yes |
| W28 D#51 unequal `K = 3` and H-Net | [`feat/w28-d51-high-power-unequal-123`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w28-d51-high-power-unequal-123) | yes |
| W28 I#48 × I#10 dilated causal SWA | [`feat/w28-i48-beyond-window-landmark-swa`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w28-i48-beyond-window-landmark-swa) | yes |
| W28 D#51 operator dispatch | [`feat/w28-d51-ops-backend-dispatch`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w28-d51-ops-backend-dispatch) | yes |
| W28 D#41 decoupled tied heads | [`feat/w28-d41-decoupled-tied-head`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w28-d41-decoupled-tied-head) | yes |
| W29 D#51 heavy-rear `K = 4` depth scaling | [`feat/w29-d51-heavy-rear-k4-batch-scaling`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w29-d51-heavy-rear-k4-batch-scaling) | yes |
| W29 I#48 × I#10 × D#52 content-addressed KV memory | [`feat/w29-i48-d52-content-addressed-kv-swa`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w29-i48-d52-content-addressed-kv-swa) | yes |
| #117 · W29 D#41 partial hybrid tying | [`feat/w29-d41-partial-hybrid-tying`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w29-d41-partial-hybrid-tying) | yes, via #121 |
| #118 · W30 D#51 / D#52 compiled SalienceKV | [`feat/w30-d51-d52-compiled-salience-kv-backend`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w30-d51-d52-compiled-salience-kv-backend) | yes |
| #119 · W29 D#51 asynchronous `local_ce` | [`feat/w29-d51-local-ce-async-pipeline-scaling`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w29-d51-local-ce-async-pipeline-scaling) | yes |
| #120 · W30 R12 trust-gated KV eviction | [`feat/w30-r12-salience-kv-active-unlearning`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w30-r12-salience-kv-active-unlearning) | yes |
| #121 · W30 D#41 partial-vocabulary split tying | [`feat/w30-d41-partial-vocab-split-tying-v2`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w30-d41-partial-vocab-split-tying-v2) | yes |
| #122 · W30 D#51 × D#52 rear SalienceKV pipeline recall | [`feat/w30-d51-d52-salience-kv-pipeline-recall`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w30-d51-d52-salience-kv-pipeline-recall) | yes |
| #123 · W31 D#41 high-power partial-vocabulary tying | [`feat/w31-d41-partial-vocab-high-power`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w31-d41-partial-vocab-high-power) | yes |
| #124 · W31 D#52 supervised sparse overwrite with code distractors | [`feat/w31-d52-salience-kv-code-distractors`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w31-d52-salience-kv-code-distractors) | yes |
| #125 · W30 D#52 overload and in-place revision | [`feat/w30-d52-salience-kv-overload-multibind`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w30-d52-salience-kv-overload-multibind) | yes |
| #126 · W31 D#47 analytic ZK-bound verification and spot checks | [`feat/w31-d47-zk-bound-vs-spotcheck`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w31-d47-zk-bound-vs-spotcheck) | yes |
| #127 · W31 D#52 label-free code distractors | [`feat/w31-d52-unsupervised-code-distractors`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w31-d52-unsupervised-code-distractors) | yes |
| #128 · W32 D#52 deterministic reader alignment | [`feat/w32-d52-unsupervised-reader-alignment`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w32-d52-unsupervised-reader-alignment) | yes |
| #129 · W30 I#48 × D#52 SalienceKV continual learning | [`feat/w30-i48-d52-salience-kv-cl-consolidation`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w30-i48-d52-salience-kv-cl-consolidation) | yes |
| #130 · W32b D#52 retention and learned reader | [`feat/w32b-d52-unsupervised-retention-neural`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w32b-d52-unsupervised-retention-neural) | yes |
| #131 · W29 R12 hybrid SWA active unlearning | [`feat/w29-r12-hybrid-swa-unlearning-v2`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w29-r12-hybrid-swa-unlearning-v2) · `6ce74c0` | yes |
| #132 · W33 D#52 non-adjacent layout generalization | [`feat/w33-d52-nonadjacent-layout-generalization`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w33-d52-nonadjacent-layout-generalization) · `e1465d2` | yes |
| #133 · W33 D#51 × D#47 pipeline activation verification | [`feat/w33-d51-d47-pipeline-activation-byzantine`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w33-d51-d47-pipeline-activation-byzantine) · `e445bf6` | yes |
| #134 · W34 D#52 multi-scale conditional KV | [`feat/w34-d52-multiscale-conditional-kv`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w34-d52-multiscale-conditional-kv) · `87e984b` | yes |
| #135 · W31 early-stage SalienceKV async pipeline | [`feat/w31-d51-d52-early-stage-kv-pipeline`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w31-d51-d52-early-stage-kv-pipeline) · `a77db6f` | yes |
| #136 · W36 high-power D#49 starvation and KV | [`feat/w36-d49-hard-span-kv-starvation`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w36-d49-hard-span-kv-starvation) · `6145a66` | yes |
| #137 · W33 early-stage KV bimodal stability | [`feat/w33-d51-d52-early-kv-bimodal-stability`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w33-d51-d52-early-kv-bimodal-stability) · `b554342` | yes |
| #138 · W38b two-hop KG, PPR and OOD preservation | [`feat/w38b-i15-d52-kg-2hop-clean`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w38b-i15-d52-kg-2hop-clean) · `91c5c5a` | yes |
| #139 · W32 prose BPB scaling in decoupled Stage-0 KV | [`feat/w32-d51-d52-early-kv-bpb-scaling`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w32-d51-d52-early-kv-bpb-scaling) · `35c5a9c` | yes |
| #140 · W39 long-horizon BPE weight tying | [`feat/w39-d41-bpe-long-horizon-tying`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w39-d41-bpe-long-horizon-tying) · `251aaee` | yes |
| #141 · W40 PPR OOD gate preservation | [`feat/w40-i15-ppr-ood-gate-preservation`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w40-i15-ppr-ood-gate-preservation) · `04e6744` | yes |
| #142 · W41 why SWA vs alternatives | [`feat/w41-d41-i48-swa-vs-alternatives`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w41-d41-i48-swa-vs-alternatives) · `7b1ddce` | yes |
| #143 · W42 why SWA in a non-degenerate recall task | [`feat/w42-d41-i48-why-swa-nondegen-recall`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w42-d41-i48-why-swa-nondegen-recall) · `b92d052` | yes |
| #144 · W44 eight-slot overload selectivity and multi-document prose | [`feat/w44-d41-i48-d52-overload-selectivity-prose`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w44-d41-i48-d52-overload-selectivity-prose) · `6eeeed5` | yes |
| #145 · W43 GDN vs SWA with supervised SalienceKV | [`feat/w43-d41-i48-gdn-kv-vs-swa-prose`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w43-d41-i48-gdn-kv-vs-swa-prose) · `0e36ecd` | yes |
| #146 · W45 in-place overwrite and soft end-to-end KV | [`feat/w45-d41-i48-d52-inplace-overwrite-soft-e2e`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w45-d41-i48-d52-inplace-overwrite-soft-e2e) · `91313a9` | yes |
| #147 · W35 multi-scale teacher overlap fix | [`feat/w35-d52-multiscale-teacher-overlap-fix`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w35-d52-multiscale-teacher-overlap-fix) · `9f5f361` | yes |
| #148 · W46 soft end-to-end KV without lexical cues | [`feat/w46-d41-i48-d52-soft-e2e-stabilized-nolex`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w46-d41-i48-d52-soft-e2e-stabilized-nolex) · `df79120` | yes |
| #149 · W37b function-definition recall and AST validity | [`feat/w37b-d52-d41-function-def-ast-recall`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w37b-d52-d41-function-def-ast-recall) · `b577dec` | yes |
| #150 · W48 all-colon zero-delimiter-cue (fixed positional grid) | [`feat/w48-d41-i48-d52-zero-role-cue-allcolon`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w48-d41-i48-d52-zero-role-cue-allcolon) · `0740f69` | yes |
| #151 · W47 key-matched soft end-to-end KV | [`feat/w47-d41-i48-d52-keymatch-soft-e2e`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w47-d41-i48-d52-keymatch-soft-e2e) · `f1efae4e` | yes |
| #152 · W47B BPE weight tying and soft KV | [`feat/w47b-d41-d52-bpe-tying-soft-kv`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w47b-d41-d52-bpe-tying-soft-kv) · `f7f03ffa` | yes |
| #153 · W52 BPE reinvestment in width and depth | [`feat/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest) · `52fb93b0` | yes |
| #154 · W50 All-colon convergence and soft-KV capacity | [`feat/w50-d41-i48-d52-allcolon-convergence-slots`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w50-d41-i48-d52-allcolon-convergence-slots) · `f1c5a0e0` | yes |
| #155 · W49 BPE residual-adapter tying and reinvestment | [`feat/w49-d41-i48-d52-bpe-tying-reshead-reinvest`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w49-d41-i48-d52-bpe-tying-reshead-reinvest) · `5febb251` | yes |
| #156 · W53 Exchangeable all-colon recall without positional cues | [`feat/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon) · `23a19cdb` | yes |
| #157 · W54 BPE ResHead under zero positional cues | [`feat/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon) · `aca2b855` | yes |
| #158 · W56 BPE ResHead symmetry interventions | [`feat/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry) · `04ba40bc` | yes |
| #159 · W51 BPE ResHead on the all-colon S16 task | [`feat/w51-d41-i48-d52-bpe-reshead-allcolon-s16`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w51-d41-i48-d52-bpe-reshead-allcolon-s16) · `090de64b` | yes |
| #160 · W55 exchangeable grokking curriculum | [`feat/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum) · `f2a70356` | yes |
| #161 · W58 causal shifted-key delta fast weights | [`feat/w58-d41-d49-i48-d52-causal-shifted-delta-fwm`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w58-d41-d49-i48-d52-causal-shifted-delta-fwm) · `2aa72f80` | yes |
| #162 · W57 BPE surprisal and content-write symmetry | [`feat/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry) · `673b4c94` | yes |
| #163 · W59 dense LM and memory-bottleneck objectives | [`feat/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck) · `7c192e82` | yes |
| #164 · W60 decoupled recall-only memory bottleneck and lag curriculum | [`feat/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum) · `787f209a` | yes |
| D#41 vectorized MoE for traces | [`feat/mlx-moe-traces-coherence-v2`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/mlx-moe-traces-coherence-v2) | no (standalone) |
| Sleep consolidation v2 | [`feat/sleep-consolidation-v2`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/sleep-consolidation-v2) | no (standalone) |
| Titans episodic meta-learning | [`feat/titans-episodic-meta`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/titans-episodic-meta) | no (standalone) |
| Titans wake-to-sleep transfer | [`feat/titans-wake-to-sleep-transfer`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/titans-wake-to-sleep-transfer) | no (standalone) |
| Integrated CL suite v4 with selective LwF | [`feat/integrated-cl-suite-v4-selective-lwf`](https://github.com/Mehdi-Badawi/test-model-thing/tree/feat/integrated-cl-suite-v4-selective-lwf) | no (standalone) |

### Contributing a piece

The cleanest path for a PR upstream is to branch from the base branch, bring over one row of the table above (`git cherry-pick` of the standalone branch, or `git diff` against it), and keep the report next to the code. If you find a flaw in a protocol or a number, please open an issue or a discussion thread. Corrections are very welcome.
