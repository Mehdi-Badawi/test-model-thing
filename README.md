# Test-Model-Thing (TMT)

[Architectural Video (Nov '26)](https://youtu.be/nh9-oOiwhsM)

[Decentralization Video (Nov '26)](https://youtu.be/QdUGeTN_ouM)

[Original Video (Sep '26)](https://youtu.be/9UERVVwpNew)

## Overview

TMT is a work-in-progress MLX-based framework and command-line tool for experimenting with alternative language model architectures and distributed/decentralized training. It is in very, very early stages, so expect lots of missing, but roadmapped features and unimplemented ideas. I have a lot of plans for this, so stay tuned!

**TMT will forever be permissively open source (including all training code and data), because I firmly believe in the importance of open source in a world where frontier AIs are either closed or only open weight (with no code attached). Open source for the win!**

TMT runs on macOS (any Apple Silicon) and Linux and WSL (any CUDA-supported GPU, or CPU). AMD support is not available currently, as MLX doesn't natively support it, but feel free to port it yourself. Installation instructions in a below section.

As per the MIT License, please feel free to fork the project, try new ideas, and submit PRs. If you're building your own projects with TMT as a base, just make sure to credit appropriately. Contributions, feedback, and constructive criticism are very much welcome!

**Currently included:**

* A small proof-of-concept RNN block, inspired by recurrent trace units (RTUs) in place of backpropagation through time (BPTT)

* A base framework for implementing various layers/blocks and loss functions in code, that can directly plug into the default encoder and decoder. (Documentation WIP.)

* Byte pair encoding support, although you will need to import a BPE file from either HF or tiktoken yourself.

* CoLA (Corpus of Linguistic Acceptability) and bit-per-byte benchmarks. CoLA is a manual download now but will hopefully be automatic fetch soon.

* A command-line tool for training and benchmarking language models using these alternative designs, alongside sweeping through various combinations of sizes and blocks for comparison and experimentation.

**Planned:**
* A catalog of various recurrent blocks, such as Mamba, GDN, xLSTM, Titans/TTT, etc, in addition to lots of experimentation with custom designs.

* A catalog of various benchmarks.

* On-device parallel/batched training.

* RL and decentralized training. To really scale up the TMT effort internet-based decentralized training is the only way other than data centers, and the latter costs $$$. My vision is for ~10^5 to 10^7 consumer GPUs connected through the internet, training large scale models built off recurrent architectures.

* More things are planned, both short and long term, so stay tuned :)

_While I personally don't use LLM agents (due to $$$ requirements), LLM contributions are 100% welcome. I appreciate any suggestions for improvement! Note that, I also write documentation, like this README, by hand. The AGENTS.md in the repo is solely for other contributors._

## Community Research & Continual Learning Showcase (`mehdi/research-showcase`)

This branch is a single, runnable integration of a body of experiments I have been running on top of Jack's TMT codebase, written up so that anyone in the community can check, reproduce, cherry-pick or argue with it. It combines 69 audited topics across #1–#164, with W59 and W60 added as #163–#164. [Branch directory](docs/RESEARCH_OVERVIEW.md#standalone-branch-directory)

The `69`-topic branch integrates `#163 W59` (`58` tests) + `#164 W60` (`53` tests) = `111` newly added tests onto the `67`-topic tree (`5,915` total collected tests) and awaits independent cross-family VPS full Linux CPU certification. Two branch/environment-specific skip guards apply in `test/runtime/test_w51_bpe_reshead_allcolon_s16.py`: the W51 ancestor-check compatibility skip guard (`:1453` / `:1457`) runs W51's freeze check on the standalone `feat/w51-d41-i48-d52-bpe-reshead-allcolon-s16` branch (`090de64b`) and skips on the integrated showcase tree where `df4d45b1` is outside showcase ancestry, and the W51 `/var/tmp` payload environment skip (`:1641`) skips when run outside Host R. [Test suite details](docs/RESEARCH_OVERVIEW.md#full-test-suite)

What is in it: batched `(B, T)` training, a parallel sweep runtime, new recurrent blocks (`tmt1`, `gdn`, `cms`, `swa`, `complex_rot`, a 2x2 structured-RTRL block), a causal sliding-window-attention hybrid, memory-capped continual-learning benchmarks, DiffusionBlocks/DiLoCo comparisons, and a BPE-prose unlearning suite with a preservation-aware sleep variant, opt-in input/output weight tying (off by default), and unequal-block-size experiments for decoupled H-Net training.

How the experiments are run, in short: parameter-matched stacks, development seeds kept separate from a single frozen held-out run, paired Student-t tests with Holm-Bonferroni correction, matched `FormatControl` baselines, and an exact `0.0` future-token causality check. Negative and null results are reported next to the positive ones. The full standards, per-topic numbers and caveats are in **[`docs/RESEARCH_OVERVIEW.md`](docs/RESEARCH_OVERVIEW.md)**.

### Results from #163–#164

| Topic | Held-out result |
| --- | --- |
| #163 · W59 dense LM and memory-bottleneck objectives | Primary failed the joint gate at `30.34%` beyond-window recall (`7/8` seeds `<40%`). Prose 90% upper bound was `-0.114052` (Pass vs Pure) and `+0.067809` (Fail vs Sparse). Seed `9997034` broke through at `71.71%` on `mem_bottleneck` and `69.72%` on `dense_mem_bottleneck`; the supervised oracle reached `100.00%`. Commit `7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd` · `58` tests in `test/runtime/test_w59_dense_lm_mem_bottleneck.py`. [Report](docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md) |
| #164 · W60 decoupled recall-only memory bottleneck and lag curriculum | Across all 8 seeds at `1,200` updates (`lambda_m = 1.0`, caps `(64, 88, 156)`, `1,791.04 s`), the primary arm failed the joint gate at `37.93%` mean beyond-window recall (`6/8` collapses `<40%`), while both 8-seed paired 90% prose BPB upper bounds passed (`-0.15317` vs Pure, `+0.04778` vs Baseline). Separately, single seed `9998056` reached **`100.00%`** (`918/918`, `0%` Stale-4, `100%` Latest-2, `3.35989` prose BPB), Baseline seed `9998023` reached `77.49%`, and the supervised oracle reached `100.00%`. Commit `787f209a7361f0780419ad336ddae84db233d0d6` · `53` tests in `test/runtime/test_w60_decoupled_mem_bottleneck_curriculum.py`. [Report](docs/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum.md) |

[Results and audit details for #163–#164](docs/RESEARCH_OVERVIEW.md#results-from-163164)

### Results from #159–#162

| Topic | Held-out result |
| --- | --- |
| #159 · W51 BPE ResHead on the all-colon S16 task | Tied ResHead S16 reached `89.55%` beyond-window recall with `0/8` collapses and `17,268` parameters, `45.17%` fewer than untied S16. Q2 passed its registered checks with no Holm-significant recall gain. Q1 failed: untied S16 reached `74.02%` and missed hard KV after correction (`p_holm = 0.0935`). A colon-phase probe recovers `4,000/4,000` answers. [Report](docs/w51-d41-i48-d52-bpe-reshead-allcolon-s16.md) |
| #160 · W55 exchangeable grokking curriculum | No label-free arm passed Q1 or Q2. The curriculum reached `45.51%` beyond-window recall and normkey + curriculum `48.27%`, with no Holm-significant result in the 96-test recall family. The run used `1,100` updates, short of the `1,500–1,800` target. Supervised in-place reached `62.75%`. [Report](docs/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum.md) |
| #161 · W58 causal shifted-key delta fast weights | At `900` updates per cell, the shifted-key tied-query delta arm with curriculum reached `25.37%` beyond-window recall with `8/8` seeds below `40%` and failed the joint criterion. The supervised oracle reached `100.00%` (`+74.6311 pp`). [Report](docs/w58-d41-d49-i48-d52-causal-shifted-delta-fwm.md) |
| #162 · W57 BPE surprisal and content-write symmetry | At the dev-selected `325`-update cap, surprisal, content overwrite and the combination stayed at `24.69%`, `24.88%` and `25.12%` with `8/8` collapses. This under-budgeted negative does not decide those writes at Wave 56's `900`-update horizon. The supervised reference recovered `7,429/7,429` beyond-window queries. [Report](docs/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry.md) |

[Results and audit details for #159–#162](docs/RESEARCH_OVERVIEW.md#results-from-159162)

### Results from #153–#158

| Topic | Held-out result |
| --- | --- |
| #153 · W52 BPE reinvestment in width and depth | Wide FFN scored `0.2610` BPB lower than Wide GDN (`p_holm = 9.32e-5`). Deep had the best prose result at `3.3586` BPB. Both wide arms missed the joint width-versus-depth criteria. [Report](docs/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest.md) |
| #154 · W50 All-colon convergence and soft-KV capacity | Label-free Ortho S16 reached `79.85%` beyond-window recall, `+52.64 pp` over Hard S8 (`p_holm = 0.0194`), with `0/8` collapses. The all-colon layout retained a fixed positional grid. [Report](docs/w50-d41-i48-d52-allcolon-convergence-slots.md) |
| #155 · W49 BPE residual-adapter tying and reinvestment | ResHead reached `85.76%` beyond-window recall with `0/10` collapses, roughly `45%` fewer parameters than untied soft KV, and `3.4373` prose BPB. It beat the decoupled head on prose and missed the joint Pareto criterion. [Report](docs/w49-d41-i48-d52-bpe-tying-reshead-reinvest.md) |
| #156 · W53 Exchangeable all-colon recall without positional cues | With exchangeable binding positions, `0/5` label-free arms passed the joint recall/prose criterion. Supervised in-place KV reached `71.94%` beyond-window recall. [Report](docs/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon.md) |
| #157 · W54 BPE ResHead under zero positional cues | Under zero positional cues, `0/6` BPE arms passed the joint criterion. ResHead S16 averaged `40.87%` beyond-window recall, carried by `2/8` seeds. [Report](docs/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon.md) |
| #158 · W56 BPE ResHead symmetry interventions | `0/5` label-free arms met the joint criterion. Combined normalized keys and lag curriculum reached `34.62%` beyond-window recall with `7/8` collapses. The supervised in-place oracle reached `100.00%`. [Report](docs/w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry.md) |

[Results and audit details for #153–#158](docs/RESEARCH_OVERVIEW.md#results-from-153158)

### Results from #145–#152

| Topic | Held-out result and branch audit |
| --- | --- |
| #145 · GDN vs SWA with supervised SalienceKV | In the W42 supervised setup, both banks reached `100%` recall across all four lags. GDN scored `3.437877` prose BPB versus SWA's `3.501113` and used `1,524 B` versus `4,128 B` of logical attention/KV state, a `63.1%` reduction. VPS audit APPROVED `10/10`. [Report](docs/w43-d41-i48-gdn-kv-vs-swa-prose.md) |
| #146 · In-place overwrite and soft end-to-end KV | Supervised in-place writes cut stale picks from `28.27%` to `0.15%` (`3/2,048`, `p_holm = 1.15534e-5`), missing the literal-zero criterion. Label-free soft KV reached `67.06%` beyond-window recall with `768 B` and `3.442128` prose BPB. Its recall contrast against hard end-to-end KV narrowly missed `0.05` (`p_holm = 0.0505166`). VPS audit PASS WITH FINDINGS `8.5/10`. [Report](docs/w45-d41-i48-d52-inplace-overwrite-soft-e2e.md) |
| #147 · Multi-scale teacher overlap fix | At load `0.40`, K16 retention was `100.00%`, `100.00%` and `99.74%` on adjacent, nonadjacent multi-byte and nonadjacent lexical-overlap layouts, respectively. Code-write rates were `0.00%`, `0.00%` and `0.70%`. Carried-arm `acc_given_hit` rows were unavailable on the broken layouts because the arm retained zero probes. VPS audit PASS WITH FINDINGS `9/10`. [Report](docs/w35-d52-multiscale-teacher-overlap-fix.md) |
| #148 · Soft end-to-end KV without lexical cues | With a unified `A–P` generator and `:`/`;` write markers, the stabilized zero-teacher soft bank reached `68.44%` beyond-window recall versus `24.71%` for hard end-to-end KV (`+43.72 pp`, `p_holm = 0.00454`) at `768 B` of logical KV state. The soft baseline reached `56.88%`. The stabilized-versus-baseline contrast was `+11.56 pp` (`p_holm = 1`). [Report](docs/w46-d41-i48-d52-soft-e2e-nolex.md) |
| #149 · Made-up function-definition recall and AST validity | `internal_robin_kv` reached `0.927–0.970` semantic equivalence and `1.000` AST validity in all four load and cell combinations. The dense arms stayed near the `0.083` chance level. Its bits per byte were `0.316–0.438` lower than the summary arm's (`8/8` seeds). Its recall and semantic advantage over the summary arm was not resolved after Holm correction. [Report](docs/w37b-d52-d41-function-def-ast-recall.md) |
| #150 · All-colon zero-delimiter-cue (fixed positional grid) | Every `K:V` binding uses `:` (zero `;` delimiter cues). The generator aligns bindings to a fixed lag/stride grid via `(anchor - 2) % SUPPORT_STRIDE`. A key-blind colon-position predictor scores `5,856/6,144` (`95.31%`) beyond window on synthetic probes. With `A–H` keys and 12 bindings competing for eight slots, stabilized soft KV reached `44.71%` beyond-window recall, baseline soft KV `46.12%` and supervised in-place KV `44.38%`. Stabilized versus hard KV (`25.34%`) missed Holm significance (`p_holm = 0.488953`). The barrier-break criterion failed. [Report](docs/w48-d41-i48-d52-zero-role-cue-allcolon.md) |
| #151 · W47 key-matched soft end-to-end KV | Across ten seeds, keymatch reached `50.03%` beyond-window recall and `15.39%` Stale-4 at `768 B`. Ortho reached `83.72%` and `6.84%`. The beyond-window contrast was `−33.70 pp` (`p_holm = 0.2782685`). The experiment found no Holm-corrected recall or overwrite gain against either static soft arm. [Report](docs/w47-d41-i48-d52-keymatch-soft-e2e.md) |
| #152 · W47B BPE weight tying and soft KV | With a 1,025-token BPE vocabulary, untied, fully tied and decoupled soft KV reached `85.94%`, `72.98%` and `80.86%` beyond-window recall. Recall interference was inconclusive under the registered rule. Full tying reduced prose BPB by `0.130768` versus untied (`p_holm = 0.0183002`). Reinvesting the decoupled savings reached `53.68%` recall and met neither registered win condition. [Report](docs/w47b-d41-d52-bpe-tying-soft-kv.md) |

[Results and audit details for #145–#152](docs/RESEARCH_OVERVIEW.md#results-from-145152)

### Results from #141–#144

| Topic | Held-out result and branch audit |
| --- | --- |
| #141 · PPR OOD gate preservation | All three PPR arms improved recall over base GDN after Holm correction. The best prose result was still `+0.138` BPB with a paired 95% CI upper bound of `+0.301`, above the `+0.10` preservation gate. VPS audit PASS WITH FINDINGS `9/10`. [Report](docs/w40-i15-ppr-ood-gate-preservation.md) |
| #142 · Why SWA vs alternatives | SWA reduced peak logical attention state by `87.1%` versus global attention at 256 streamed bytes. SWA recall stayed at chance and all 20 registered recall contrasts had `p_holm = 1.00`. VPS audit APPROVED `9/10`. [Report](docs/w41-d41-i48-swa-vs-alternatives.md) |
| #143 · SWA in a non-degenerate recall task | At lag 16, SWA reached `100%` versus `28.32%` for pure GDN. GDN with supervised SalienceKV reached `100%` across all tested lags. The prose modeling interpretation was retracted. VPS audit APPROVED `9/10`. [Report](docs/w42-d41-i48-why-swa-nondegen-recall.md) |
| #144 · Eight-slot overload and two-document prose | The supervised GDN bank reached `85.71%` beyond-window recall at `888 B` of logical attention/KV state. It picked the latest value on `71.53%` of four-choice revision probes. Target keys `A–D` and decoy keys `E–P` gave the model a lexical cue for assignment class. All six arms beat the held-out byte bigram on the two-document prose sample. VPS audit PASS WITH FINDINGS `9.0/10`. [Report](docs/w44-d41-i48-d52-overload-selectivity-prose.md) |

[Results and audit details for #141–#144](docs/RESEARCH_OVERVIEW.md#results-from-141144)

### Results from #135–#140

| Topic | Held-out result and branch audit |
| --- | --- |
| #135 · Early-stage SalienceKV async pipeline | Stage-0 KV reached `82.50%` beyond-window recall at `0.0` cross-stage gradient (`+54.17 pp` vs rear KV, `p_holm = 0.03571` per metric), with `+0.478` prose BPB versus end-to-end training. Codex audit `10/10`, `0/0/0/0`, `737 passed` on VPS. [Report](docs/w31-d51-d52-early-stage-kv-pipeline.md) |
| #136 · High-power n=8 D#49 starvation + KV | Live recall was `65.54%` for `gdn@1.0` vs `19.68%` for `tmt0` (`+45.86 pp`, `p_holm = 4.42e-5`), and `59.40%` for CMS vs `29.45%` for SMT (`+29.95 pp`, `p_holm = 0.0114`). Starvation and SalienceKV effects were inconclusive. Audit `0/0/0/4`, `1,527 passed` on VPS. [Report](docs/w36-d49-hard-span-kv-starvation.md) |
| #137 · Early-stage KV bimodal stability | Stage-0 warm-ups did not significantly stabilize recall. The reference and the best observed warm-up reached `39.84%` and `46.55%` beyond-window recall, respectively, with all Family A `p_holm = 1.00`. Audit `0/0/0/2`, `886 passed` on VPS. [Report](docs/w33-d51-d52-early-kv-bimodal-stability.md) |
| #138 · Clean n=8 two-hop KG + PPR + OOD gate | `gdn_ppr_gated` reached `100%` 1-hop, `95.57%` 2-hop and `77.99%` revised recall (vs GDN base, `p_holm ≤ 1.37e-6`, rounded). Its `+0.860` OOD prose BPB increase failed the `+0.10` preservation gate. Audit APPROVED `0/0/0/0`, `1,498 passed` on VPS. [Report](docs/w38b-i15-d52-kg-2hop-clean.md) |
| #139 · Reducing prose BPB in decoupled Stage-0 KV | `pair_lnh0` cut the W31 BPB penalty by about `68%` (`0.836–0.838` vs `1.150`, `p_holm = 0.04834` per metric only), with a remaining gap of `+0.148` BPB to end-to-end training for the best arm. W31's `82.50%` recall did not replicate on `33401..33478` (`43.62%`). Audit `0/0/0/1`, `817 passed` on VPS. [Report](docs/w32-d51-d52-early-kv-bpb-scaling.md) |
| #140 · Long-horizon BPE weight-tying crossover | `tied_full` and `tied_decoupled_lowrank_scale` had `42.78%` and `43.91%` embedding-side parameter shares vs `60.17%` for `untied`, and smaller post-80 BPB increases. The update 20-to-4000 slope contrasts reached `p_holm = 0.0379` and `0.0308` in the `m = 3` slope family only. Checkpoint contrasts were non-significant. Audit APPROVED `0/0/0/0`, `1,508 passed` on VPS. [Report](docs/w39-d41-bpe-long-horizon-tying.md) |

### Wave 30–32b results

| Topic | Held-out result and branch audit |
| --- | --- |
| #122 · Rear SalienceKV pipeline recall | End-to-end training gained `14.27 pp` of beyond-window recall over dense SWA (`p_holm = 0.00676`). Prose BPB equivalence was inconclusive (95% paired CI `[-0.21, +0.21]`). The recall gain disappeared in the matched decoupled comparisons, including with boundary alignment. [Report](docs/w30-d51-d52-salience-kv-pipeline-recall.md) |
| #123 · High-power partial-vocabulary tying | Both partial-vocabulary arms cleared the BPE live-recall gate at `n = 8`. Three of four confirmatory gates passed. The joint gate failed because the gradient arm raised mean prose BPB on `byte:tmt0` by `0.049`. [Report](docs/w31-d41-partial-vocab-high-power.md) |
| #124 · Supervised sparse KV with code distractors | At 40% code, the sparse arm achieved 100% `K = 16` and latest-value recall with zero code-origin writes. It received oracle training-layout supervision. Baseline recall showed no significant change across ratios (Holm-adjusted `p >= 0.44`). [Report](docs/w31-d52-salience-kv-code-distractors.md) |
| #125 · KV overload and in-place revision | With 16 slots and `K = 24`, overwrite recall reached 76.1%. The preregistered revision verdict was `overwrite_wins=NO` at `n = 5`. [Report](docs/w30-d52-salience-kv-overload-multibind.md) |
| #126 · ZK-bound gradient verification | The study compared exact re-execution, random projections and `p_audit` spot checks on CPU. ZK constraint counts are analytic. No real ZK prover or succinct verifier was built. [Report](docs/w31-d47-zk-bound-vs-spotcheck.md) |
| #127 · Label-free sparse writes | With zero explicit labels and 40% code from a closed pool, the sparse writer admitted `0.32%` of eligible code offers. The unsupervised neural reader stayed at roughly `25–28%` recall and missed the `90%` goal. [Report](docs/w31-d52-unsupervised-code-distractors.md) |
| #128 · Deterministic adjacent-byte reader | The rule `tokens[slot-1] == query` recovered `100.00%` of retained targets in the tested layout. At 40% code, overall recall was `82.75%` revised and `59.70%` K16, both below `90%`. The writer admitted `4.24%` of eligible code offers. [Report](docs/w32-d52-unsupervised-reader-alignment.md) |
| #129 · Replay under a 25 KB cap | Uniform replay restored `93.0%` D1–D3 beyond-window recall versus `55.7%` with zero replay. Neither gate-based protector met the preregistered criterion for beating uniform replay (verdict `NO` for both). [Report](docs/w30-i48-d52-salience-kv-cl-consolidation.md) |
| #130 · Count writer and learned cosine-attention reader | At 40% code, K16 retention and overall K16 recall reached `100.00%`, as did recall given a bank hit. Code writes were `0.00%` in the closed pool and `0.88%` in an audit with unseen snippets. The result requires a one-byte adjacent key and value. Non-adjacent recall fell to `25%` four-choice chance. [Report](docs/w32b-d52-unsupervised-retention-neural.md) |

### Wave 29 and 30 results from #117–#121

| Topic | Held-out result and branch audit |
| --- | --- |
| #117 · Partial hybrid tying | Higher-rank and gradient-decoupled heads both missed the joint BPE recall and byte BPB target. The gradient-decoupled arm gained `11.25 pp` of BPE hybrid live recall versus plain tying (`p_holm = 1.000`). [Report](docs/w29-d41-partial-hybrid-tying.md) |
| #118 · Compiled SalienceKV | Fixed buffers streamed `87.2%` faster than Wave 29 eager salience on average (`p_holm = 0.084`). At `B = 32`, fixed-buffer steps ran `3.65–3.76×` as fast as dense SWA. Beyond-window recall matched eager at `84.74%`. [Report](docs/w30-d51-d52-compiled-salience-kv-backend.md) |
| #119 · Asynchronous `local_ce` | Prose BPB was lower than diffusion in `8/9` cells (`0/9` Holm-significant). The analytic peak stage hidden-memory estimate fell `37.5%` for two partitions. Decoupled `tmt0x7+swa` lost `7.7–10.6 pp` live recall versus end-to-end training. [Report](docs/w29-d51-local-ce-async-pipeline-scaling.md) |
| #120 · R12 KV eviction | Trust-gated eviction removed `39` obsolete slots with `0` wrong or stale pooled writes. At width 48, the primary revised-recall contrast was flat at `25.0%` for both KV arms. [Report](docs/w30-r12-salience-kv-active-unlearning.md) |
| #121 · Partial-vocabulary tying | An independent output prefix gained `39.53 pp` of BPE hybrid live recall versus plain tying (`p_holm = 0.01714`), while byte prose BPB rose on both panels. Scaling the tied-tail gradient to `0.25` met the byte BPB gate, with `p_holm = 0.49643` for the recall gain. [Report](docs/w30-d41-partial-vocab-split-tying.md) |

### Results at a Glance

All numbers are held-out means over five fresh seeds unless noted, on small models (about 40K parameters) and synthetic tasks. Treat them as evidence about mechanisms at small scale, not as language-model benchmarks.

| Topic | Issue / Discussion | Headline result | Honest caveat / status | Details |
| --- | --- | --- | --- | --- |
| Batched `(B, T)` training | Roadmap item "on-device parallel/batched training" | `131.6x` (GPU) / `37.5x` (CPU) training throughput over the single-lane path | Speedups are from my own benchmark runs and are not re-measured by the test suite, which checks numerical equivalence with the scalar path; `tmt0` only | [overview §1](docs/RESEARCH_OVERVIEW.md#1-core-throughput-blocks--tooling) |
| Parallel sweep runtime | I#9 | `tmt sweep --workers N` runs each candidate in an isolated spawn process, with atomic result files | Throughput gain depends on device memory and core count; failed candidates are recorded, not hidden | [overview §1](docs/RESEARCH_OVERVIEW.md#1-core-throughput-blocks--tooling) |
| Hybrid recurrent + sliding-window attention | I#48 / I#7 | `tmt0x3+swa` recalls `98.6%` vs `47.5%` for `tmt0` (`+51.1 pp`, `p_holm = 0.00007`), `97.5%` on 2-hop, at matched throughput | Pure `gdn` still has the best prose BPB (`1.34`); zero-replay forgetting is not fixed by the architecture alone | [i48](docs/i48-hybrid-recall-headroom.md) |
| Memory-capped continual learning | I#48 / I#7, Continual Learning | With a `<=25 KB` replay ledger Domain-A retention goes `25.0% -> 98.8%`; a `T0` KL anchor reaches `1.76` prose BPB | Replay beats the buffer-free LwF variant on retention; one architecture family and one task suite | [w26 CL](docs/w26-hybrid-swa-cl-consolidation.md) |
| Four-domain eviction pressure | Continual Learning | At `4/10/25 KB`, uniform packing retains `74.6% / 81.3% / 95.4%` of earlier domains | Salience replay (`83.3%` at `25 KB`) loses to uniform packing on retention; the KL anchor only wins on prose BPB (`2.34`) | [w26b](docs/w26-swa-cl-tight-budget-4domain.md) |
| Strictly online complex recurrence | I#10 | `complex_rtrl_2x2`: `0` BPTT, `O(1)` state, gradient cosine `1.00000003` vs exact BPTT, `88.0%` mean recall over spans `4/16/64` (vs `31.7%` `tmt0`, `29.0%` `gdn`) | About `7.9x` slower per CPU step; next-byte BPB is not better | [i10](docs/i10-complex-rtrl-traces.md) |
| Complex recurrence beyond the window | I#10 x I#48 | At window `W = 24`, beyond-window recall reaches `43-51%`, about `2x` chance (`p_holm <= 0.012`) | Not solved (`<= 51.1%`); rotation is not significantly better than diagonal multi-timescale decay | [w26 I#10 x I#48](docs/w26-i10-i48-complex-swa-hybrid.md) |
| DiffusionBlocks on non-transformers | D#51 | `tmt0`, `gdn`, `tmt0x3+swa` beat a causal-attention stack on prose BPB by `1.29-1.62` under our `K = 2` variant; int8 DiLoCo matched end-to-end training at `33.7-34.0 B/tok` | Our `K = 2` variant is a lightweight auxiliary denoising bridge, not the full published method; end-to-end still leads on prose BPB | [D#51](docs/w26-d51-diffusion-blocks-recurrent.md) |
| `K` scaling and H-Net workarounds | D#51 | `K = 3` is the throughput / analytic-memory knee; a full-resolution envelope adapter cuts the analytic activation-memory proxy by `52.7%` | Memory figures are **analytic proxies, not measured RSS**; the adapter costs `+0.52` BPB vs end-to-end | [D#51 K / H-Net](docs/w26-d51-k-scaling-hnet.md) |
| Hard-span recurrence starvation | D#49 | No evidence either way: `0/14` contrasts survive Holm correction | Low-power null; every point estimate points opposite to starvation | [D#49](docs/d49-hard-span-starvation.md) |
| KG-PPR memory routing | I#15 | Zero-initialised LayerNorm residual gate: a closed gate is an exact no-op and an open gate stays finite on `tmt0` and `gdn` (unit-tested) | `0/24` Holm wins; 2-hop recall on unseen chains stays near zero | [I#15](docs/kg-ppr-gdn-2hop-i15.md) |
| Vectorised MoE traces (Apple GPU) | D#41 | `105k tok/s` at B=64 with compiled gather-based sparse expert matmuls | Slower than matched dense models (`175-247k tok/s`); `0` valid ASTs at 128 updates; 3 seeds, measured under CPU contention; standalone branch only | [overview §6](docs/RESEARCH_OVERVIEW.md#6-honest-negatives--additional-partner-diagnostics) |
| Unlearning and trust gate (R8-R12) | Continual Learning / R12 Unlearning | Replacement unlearning cuts obsolete answers at `10x` exposure by `38-71 pp` to `0.0-2.2%`, with `0` wrong or stale writes | Unchanged-fact recall at `5x` exposure dips `5.9-14.4 pp`, which is the next target | [R12](docs/bpe-unlearning-trust-gate.md) |

### Wave 28 and 29

| Topic | Result | Scope | Details |
| --- | --- | --- | --- |
| Content-addressed KV memory with local SWA (I#48 × I#10 × D#52) | `SalienceKVSWABlock` reaches `99.7%` mean recall at lags `48/80/128` (`+47.9 pp` vs dense SWA, `p_holm < 0.00001`), `100%` at lag `16`, and `0.454` prose BPB | Four synthetic bindings fit in a 16-slot bank. The stride-8 write control misses all queried value positions. Streaming evaluation throughput falls by `40–45%` versus dense SWA. | [Wave 29 KV memory](docs/RESEARCH_OVERVIEW.md#content-addressed-kv-memory) |
| Operator dispatch (D#51) | `BackendOps` with `compiled_chunked` gives `1.14×–1.46×` forward speedups in 8 of 12 cells and `25.7%–43.7%` lower MLX peak memory in the cited `tmt0` runs | Maximum differences are `1.19e-6` forward and `5.96e-8` for gradients. There are zero Holm-significant BPB or recall differences versus `generic_mlx`. | [Wave 28 dispatch](docs/w28-d51-ops-backend-dispatch.md) |
| Heavy-rear depth scaling (D#51) | At `K = 4`, `[1,1,2,4]` lowers `tmt0` BPB by `2.678` versus `[2,2,2,2]`. All 9 `tmt0` partition and end-to-end contrasts are Holm-significant. | `0/12` staleness contrasts show significant degradation. `local_ce` has lower BPB point estimates in `6/6` cells and uses `43%` less analytic peak stage memory at `tau = 0`. | [Wave 29 depth scaling](docs/w29-d51-heavy-rear-k4-batch-scaling.md) |
| Unequal `K = 3` partitions and H-Net (D#51) | At `n = 10`, `[1,2,3]` beats `[2,2,2]` on all seeds for `tmt0` and `gdn`. The H-Net envelope adapter lowers byte BPB by `0.702` versus the latent bridge (`p_holm = 0.00002`). | The `tmt0x5+swa` partition result is inconclusive after Holm correction. `hnet_bottleneck_env_k3` leaves the latent-bridge gap open. | [Wave 28 partitions and H-Net](docs/w28-d51-high-power-unequal-123.md) |
| Decoupled tied heads (D#41) | `rmsnorm_scale` and rank-4 `lowrank_proj` add less than `2%` of untied parameters and preserve roughly `42%–45%` parameter savings on BPE. | Both heads miss the joint byte BPB and BPE SWA recall target. | [Wave 28 tied heads](docs/w28-d41-decoupled-tied-head.md) |
| Dilated causal SWA (I#48 × I#10) | Fixed geometric taps give `52.97%` beyond-window recall versus `52.92%` for dense SWA on the multiscale trunk. | The narrow `tmt0x3+dilated_swa` arm loses `41.72 pp` at lag `16` versus narrow dense SWA, motivating Wave 29's KV bank. | [Wave 28 dilated SWA](docs/w28-i48-beyond-window-landmark-swa.md) |

### Quick start

```bash
pip install -e '.[test]'
pytest -q                       # full suite for the Linux VPS showcase audit

# exact online gradients of the 2x2 complex block vs unrolled BPTT (seconds)
python scripts/run_complex_rtrl_i10.py --mode grad

# small dev-seed runs of the continual-learning and DiffusionBlocks benchmarks (minutes, CPU)
python scripts/run_hybrid_swa_cl.py --mode dev --seeds 11 --workers 1 --output runs/hybrid_swa_cl_dev.json
python scripts/run_d51_benchmark.py --mode dev --seeds 11 --updates 8 --workers 1 --output runs/d51_dev.json

# batched training and a parallel sweep from the CLI
tmt train --seed 325 --run run --batch-size 8 --seq-len 64
tmt sweep grid.json sweep.json --seed 325 --workers 2
```

Use `dev` mode to experiment. Canonical `held_out` commands use exclusive locks scoped to the output path. For reproduction commands and standalone branches, see [the research overview](docs/RESEARCH_OVERVIEW.md#7-reproducing-benchmarks--standalone-branch-directory).

## Installation

### TMT module (macOS)

First clone the repo via git. Python 3.12 to 3.14 are supported.

Then, run the following commands (you should see the version of TMT installed):

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install .
tmt --version
```

To install the dependencies for running unit tests:
```bash
pip install -e '.[test]'
```

You can also run the CLI with
```bash
python3 -m tmt
```

### TMT module (Linux/WSL)

First clone the repo via git. Python 3.12 to 3.14 are supported.

#### Quick install (recommended)

Run the Linux/WSL installer script, which auto-detects `nvidia-smi` (or accepts `--cuda` / `--cpu`), handles WSL2 `TMPDIR` limits, stages CUDA headers if needed, installs `.[test]`, and runs a smoke check:

```bash
bash scripts/install_linux.sh --auto
source .venv/bin/activate
tmt --version
```

You can also force a specific backend:
```bash
bash scripts/install_linux.sh --cuda   # NVIDIA CUDA 12
bash scripts/install_linux.sh --cpu    # CPU-only
```

#### Manual install & Linux/WSL notes

1. **WSL2 `TMPDIR` space limit:** On WSL2, `/tmp` is often a small `tmpfs` (~1.5 GB), which can fail `pip install mlx[cuda12]` with `No space left on device`. Point `TMPDIR` to a disk-backed directory first:
   ```bash
   export TMPDIR=/var/tmp/tmt-pip-tmp
   mkdir -p "$TMPDIR"
   ```
2. **Do not install bare `mlx` on Linux:** Bare `pip install mlx` omits `libmlx.so` on Linux (`ImportError: libmlx.so: cannot open shared object file`). Always install `mlx[cuda12]` (or `mlx[cpu]`):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip setuptools wheel

   # For CUDA 12:
   pip install "mlx[cuda12]"
   # Or for CPU-only:
   # pip install "mlx[cpu]"

   pip install -e ".[test]"
   ```
3. **`CUDA_HOME` headers for NVRTC:** `mlx[cuda12]` does not bundle CUDA headers (`cuda_runtime.h`, `cuda_fp16.h`), so NVRTC kernel compilation requires `CUDA_HOME` (or `CUDA_PATH`) pointing to a directory containing `include/cuda_runtime.h` and `include/cuda_fp16.h`. If you do not have a system CUDA toolkit installed (e.g. `/usr/local/cuda`), `scripts/install_linux.sh --cuda` installs `nvidia-cuda-runtime-cu12` and `nvidia-cuda-cccl-cu12`, stages their `include/` headers into `.venv/cuda_home/include`, and exports `CUDA_HOME` in `.venv/bin/activate`.

For multi-seed sweeps on Linux/WSL, you can use the portable helper script:
```bash
bash scripts/run_sweep_linux.sh --grid grid.json --config model.json --seeds 325,326 --output runs/sweep
```

### Workspace initialization

Once TMT is installed, you can initialize a TMT workspace by running:
```bash
mkdir workspace
cd workspace

tmt init
```

Add your training and evaluation files to `data/train/` and `data/eval/`. Sweeps also use `data/dev/`, and the benchmark expects a CoLA TSV at `data/cola/dev.tsv`.

Some example TMT commands below:
```bash
tmt train --seed 325 --run run
tmt train runs/run/model.safetensors --seed 325 --resume

tmt generate runs/run/model.safetensors sample.bin "The " --seed 325 --temperature 0.75

tmt evaluate runs/run/model.safetensors eval.json

tmt benchmark runs/run/model.safetensors benchmark.json --seed 325

tmt sweep grid.json sweeps/demo --seed 325
```

## Contributing

There aren't really that many rules to contributing here! Just be nice, abide by the GitHub community guidelines, and don't go _too_ off topic. I try to be as welcoming as possible, in the spirit of open source.

I have opened GitHub discussions for this repo so go discuss ideas, share cool results, ask questions, etc there. You can also open an issue or PR if you want to contribute directly! As mentioned previously, AI contributions are welcome. Thank you :)

## Side note about me and my vision

The original project, a miniature proof-of-concept RNN implementation, was something I (a high school dev) worked on throughout July and August of 2026. Given I had barely dabbled in ML prior to that I spent what was effectively 1.5 months trying ideas, making prototypes, and failing. _(I have been very interested in programming for the past decade or so though, so I do kind of have a head start.)_ Throughout that time, and since, I learned a lot about machine learning, however, and I still have a lot to learn (everyone does lol). I'm excited to keep going though! TMT will continue to grow just as I continue to learn.

When I first started to work on TMT I had a core vision (and still do): I want to create a completely open source continual learning language model framework with training 100% through decentralized means, as a replacement for closed source or open weight (but not open source code) LLM training and inference stacks.

Frontier companies are scaling their LLMs rapidly without giving us a single bit of their code, while ignoring alternative architectures and spending all their financial capital on data centers (with not enough work on algorithmic improvements)! All while they fearmonger about the technology to induce more regulation and direct time towards "safety" instead of continual learning. At the same time, experimental ideas (like recurrent models) aren't being scaled up enough to prove that they work, because people just don't have access to the compute that the labs have.

I wanted to change that (and, by extension, the general trajectory of the AI industry), which is why TMT exists, to hopefully allow rapid experimentation and decentralized scaling as soon as the required features are implemented. This would be worked on not just by humans, but also by LLMs that can test new, open source ideas through TMT 24/7. I think the vision is within reach, but getting there will take time and contributions from all of you. Thanks for helping :)
