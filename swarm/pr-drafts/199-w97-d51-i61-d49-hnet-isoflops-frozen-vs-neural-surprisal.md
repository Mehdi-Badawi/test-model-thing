> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w97-d51-i61-d49-hnet-isoflops-frozen-vs-neural-surprisal` *(local on VPS `srv1910071` `/home/clresearch/.t3/worktrees/test-model-thing/feat-w97-d51-i61-d49-hn-5ffafcb424cd0969` pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `8daef3852f8005cb9f33bd9ac5fa1b1c90a7278b` *(report-only commit adding results to `docs/w97-d51-i61-d49-hnet-isoflops-frozen-vs-neural-surprisal.md` over immutable freeze `1ff199ebf36ea75b251f38b6ec625c2f1903d9da` & certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte binary diff under `src/`, `test/`, `scripts/` since freeze; entire `13,315`-byte frozen report is a byte-identical prefix; author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` `.local` emails; ZERO co-author trailers; BOM-free LF across all four Wave 97 files; clean `git status --short` (`STATUS_LEN=0`) before and after testing; `0` tracked seed collisions on `e58ef9e9` across full inclusive ranges `10039001..10039078` & `8925001..8925023`, `0` train document overlap, `overlap = [0, 192]`)*
> - **Experiment Worker (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-13T13:55:55.029Z`, settled Wake #336 `seq 495711`):**
>   [VPS-W97-CLAUDE-D51-I61-D49-HNET-ISOFLOPS-FROZEN-VS-NEURAL-SURPRISAL: Wave 97 D#51 x I#61 x D#49 5-Arm Iso-MACs Study Testing Trunk Reinvestment, Frozen-vs-Learned Cosine Router & Whitespace-Aware Neural Surprisal Chunking on Real Repo Prose & Python Bytes (n=8, 10039001..10039078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:462143968fdaf083a1f0ab3cb68bb1b81a0ac26ea82417fe6c8c99135d53009a)
> - **Independent Cross-Family Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-13T14:32:12.226Z`, settled Wake #337 `seq 496009`):**
>   [VPS-AUDIT-CODEX-W97: Independent Cross-Family Code, Method, Statistical, MACs & Full CPU Pytest Audit of Wave 97 H-Net Iso-MACs Frozen-vs-Learned & Neural Surprisal (8daef385, freeze 1ff199eb, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:df9419c2b0f30a6fc465e9e2fb1262a4fc4010b588da23291ceea246a68d0ecd)
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`8.5/10` — `0 Blocker / 0 Major / 4 Minor / 1 Info`; `4,781 passed in 1038.29s (0:17:18)`, `50/50 SHA256SUMS OK`, `STATUS_LEN=0` — PR Draft `#199` UNBLOCKED)**

# PR Title: `D#51 × I#61 × D#49`: Wave 97 `5`-Arm Iso-MACs H-Net Trunk Reinvestment, Frozen-vs-Learned Cosine Router & Whitespace-Aware Neural Surprisal (`n = 8`)

## 1. Summary & Registered `5`-Arm Iso-MACs Study (`10039001..10039078`, `n = 8`, `40` Held-Out Cells)

Directly follows up on Wave 96 (`PR Draft #198`) to test three open questions under **iso-MACs compute parity (`<= 3%` pooled and per-seed clean routed forward MACs vs `flat_ar`)**: (1) whether reinvesting saved chunking MACs into wider inner trunks closes the clean BPB gap vs `flat_ar`, (2) whether learning `W_q, W_k` projections in the cosine router improves over frozen random projections, and (3) whether removing Wave 96's hardcoded `WHITESPACE` skip (`neural_surprisal` scoring all bytes including whitespace causally) yields empirical boundary stability and better chunking on real tracked `.md` prose and `.py` code (`499,200` training bytes per cell, `9,120` clean targets and `7,575` prose / `6,888` Python aligned non-whitespace targets per seed). Pre-freeze development calibration (`8925001, 8925012, 8925023`, `15` dev cells in `296 s`, max `24.2 s`, `789.6 s` projected for `40` cells) selected fixed stride `S = 6` (`inner = 432`), calibrated inner widths `224` for both cosine arms (`54,457` total / `52,921` trainable frozen, `54,457` / `54,457` learned) and `200` for neural surprisal (`55,146` / `55,146`), and beat unigram and bigram baselines across all arms and domains. All `40` held-out cells completed in `785.37 s` (`785.3678312059492 s`, max `27.44 s`/cell vs `27.5 s` gate).

**Headline empirical findings (`9/20` registered contrasts survive step-down Holm correction, `df = 7`):**
- **Iso-MACs Reinvestment Did Not Close the Quality Gap Against `Flat`:** Even after reinvesting saved MACs into wider inner trunks (within `+0.769%` pooled / `+2.680%` worst seed), `flat` significantly outperformed both `cosine learned` (`+0.060777` prose `p_holm = 0.01505`, `+0.094508` Python `p_holm = 1.7463e-4`) and `neural surprisal` (`+0.053382` prose `p_holm = 0.01430`, `+0.103466` Python `p_holm = 1.1018e-3`). Fixed stride `S = 6` matched `cosine learned` within noise (`+0.012813` prose `p_holm = 1`, `+0.000403` Python `p_holm = 1`).
- **Frozen vs Learned Projections & Router Comparison Inconclusive:** Learning `W_q, W_k` projections yielded `-0.003428` prose (`p_holm = 1`) and `-0.017438` Python (`raw p = 0.05137`, `p_holm = 0.46236`) vs frozen projections; neural surprisal vs learned cosine was `-0.007395` prose (`p_holm = 1`) and `+0.008957` Python (`p_holm = 1`).
- **Aligned Whitespace Degradation Suggestive Only; Empirical Router Behavior Split:** All five arms degraded on aligned non-whitespace targets under whitespace removal, with adaptive/fixed arms ~`0.06–0.07` BPB better than `flat`, though neither `cosine learned − flat` (`-0.070010`, `raw p = 0.00792`, `p_holm = 0.08715`) nor `neural − flat` (`-0.060660`, `raw p = 0.04144`, `p_holm = 0.41441`) survived Holm. With whitespace visible to the router, neural surprisal achieved higher non-whitespace boundary Jaccard (`0.82077` vs `0.71653`, `+0.104247`, `p_holm = 2.4638e-5`) alongside higher non-whitespace-normalized rate drift (`0.05124` vs `0.01215`, `+0.039092`, `p_holm = 8.8379e-4`).
- **Random-Boundary Offline Control:** Matched-length boundary permutation significantly degraded all three adaptive arms (`+0.032663` frozen `p_holm = 3.6823e-5`, `+0.038836` learned `p_holm = 1.4184e-4`, `+0.057707` neural `p_holm = 1.8958e-8`), confirming trained adaptive weights depend on their chunk placement.

### A. Held-Out `5`-Arm Domain, Routing & Iso-MACs Tables (`n = 8`, `10039001..10039078`)

Values are means across eight seeds. Aligned clean and perturbed columns score identical non-whitespace targets (`7,575` prose, `6,888` Python per seed). Train-fitted unigram and bigram BPB were `5.33126` and `3.87398` for prose and `4.90294` and `3.77161` for Python (every arm beat both on every domain mean; `9,120` clean targets per seed per domain).

| Domain | Arm | Clean BPB / acc | Aligned clean BPB / acc | Aligned perturbed BPB / acc | Aligned Δ BPB | Aligned targets per seed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prose | Flat | 3.14726 / 41.73% | 3.49786 / 34.41% | 5.11301 / 22.43% | +1.61515 | 7,575 |
| Prose | Fixed (S=6) | 3.19523 / 40.34% | 3.57079 / 32.34% | 5.06951 / 21.78% | +1.49872 | 7,575 |
| Prose | Cosine frozen | 3.21147 / 40.27% | 3.57546 / 32.59% | 5.06109 / 21.60% | +1.48564 | 7,575 |
| Prose | Cosine learned | 3.20804 / 40.35% | 3.57586 / 32.60% | 5.06921 / 21.83% | +1.49335 | 7,575 |
| Prose | Neural surprisal | 3.20065 / 40.36% | 3.57160 / 32.61% | 5.06497 / 21.41% | +1.49337 | 7,575 |
| Python | Flat | 3.05177 / 44.19% | 3.72912 / 30.96% | 3.87895 / 30.12% | +0.14983 | 6,888 |
| Python | Fixed (S=6) | 3.14587 / 42.12% | 3.83515 / 28.58% | 3.98955 / 27.67% | +0.15441 | 6,888 |
| Python | Cosine frozen | 3.16371 / 42.14% | 3.85415 / 28.53% | 3.99812 / 27.65% | +0.14396 | 6,888 |
| Python | Cosine learned | 3.14627 / 42.30% | 3.84056 / 28.66% | 3.97733 / 27.90% | +0.13677 | 6,888 |
| Python | Neural surprisal | 3.15523 / 42.27% | 3.84739 / 28.73% | 4.00378 / 27.74% | +0.15639 | 6,888 |

| Arm | Pooled aligned Δ BPB | Raw clean rate | Raw perturbed rate | Raw drift | Non-ws clean rate | Non-ws perturbed rate | Non-ws drift | Non-ws Jaccard | Random − actual BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | +0.91729 | — | — | — | — | — | — | — | — |
| Fixed (S=6) | +0.85849 | 0.16842 | 0.17221 | 0.00379 | — | — | — | — | — |
| Cosine frozen | +0.84667 | 0.25250 | 0.27057 | 0.01942 | 0.26865 | 0.27081 | 0.00904 | 0.68349 | +0.03266 |
| Cosine learned | +0.84728 | 0.26124 | 0.27706 | 0.01725 | 0.28617 | 0.28232 | 0.01215 | 0.71653 | +0.03884 |
| Neural surprisal | +0.85663 | 0.25550 | 0.34550 | 0.09000 | 0.31136 | 0.36260 | 0.05124 | 0.82077 | +0.05771 |

| Domain | Frozen actual / random BPB | Learned actual / random BPB | Neural actual / random BPB |
| --- | ---: | ---: | ---: |
| Prose | 3.21147 / 3.24818 | 3.20804 / 3.25441 | 3.20065 / 3.26691 |
| Python | 3.16371 / 3.19233 | 3.14627 / 3.17757 | 3.15523 / 3.20438 |

| Arm | Total / Trainable Params | Clean routed MACs | Δ vs flat (pooled) | Worst seed Δ | Within 3% | Clean ms | Perturbed ms | Cell s |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Flat | 38,176 / 38,176 | 3,575,040.0 | +0.000% | +0.000% | Yes | 0.958 | 0.853 | 13.52 |
| Fixed (S=6) | 73,096 / 73,096 | 3,581,952.0 | +0.193% | +0.193% | Yes | 1.399 | 1.293 | 21.66 |
| Cosine frozen | 54,457 / 52,921 | 3,584,694.0 | +0.270% | +0.704% | Yes | 1.612 | 1.538 | 18.90 |
| Cosine learned | 54,457 / 54,457 | 3,602,544.0 | +0.769% | +2.680% | Yes | 1.491 | 1.440 | 19.35 |
| Neural surprisal | 55,146 / 55,146 | 3,597,225.0 | +0.621% | +1.213% | Yes | 1.994 | 1.883 | 24.51 |

### B. Registered `20`-Test Holm Step-Down Family (`9/20` Rejections; `w97_recompute.py <= 7.22e-16` / Audit `t(7)` Integration `<= 3.33e-16`)

| # | Endpoint | Contrast | Paired mean | 95% CI | Raw p | Holm p | Reject |
| ---: | --- | --- | ---: | --- | ---: | ---: | --- |
| 1 | Clean prose BPB | Cosine learned − Flat | +0.060777 | [+0.033135, +0.088419] | 0.0012542538 | 0.015051046 | Yes |
| 2 | Clean prose BPB | Neural surprisal − Flat | +0.053382 | [+0.029652, +0.077111] | 0.001099986 | 0.014299819 | Yes |
| 3 | Clean prose BPB | Cosine learned − Fixed (S=6) | +0.012813 | [-0.056320, +0.081946] | 0.67440497 | 1 | — |
| 4 | Clean prose BPB | Cosine learned − Cosine frozen | -0.003428 | [-0.027727, +0.020872] | 0.74848951 | 1 | — |
| 5 | Clean prose BPB | Neural surprisal − Cosine learned | -0.007395 | [-0.025688, +0.010897] | 0.37093391 | 1 | — |
| 6 | Clean Python BPB | Cosine learned − Flat | +0.094508 | [+0.074318, +0.114698] | 1.0914463e-05 | 0.00017463141 | Yes |
| 7 | Clean Python BPB | Neural surprisal − Flat | +0.103466 | [+0.073577, +0.133354] | 7.8700942e-05 | 0.0011018132 | Yes |
| 8 | Clean Python BPB | Cosine learned − Fixed (S=6) | +0.000403 | [-0.058115, +0.058921] | 0.98747244 | 1 | — |
| 9 | Clean Python BPB | Cosine learned − Cosine frozen | -0.017438 | [-0.035013, +0.000137] | 0.051372889 | 0.462356 | — |
| 10 | Clean Python BPB | Neural surprisal − Cosine learned | +0.008957 | [-0.007218, +0.025133] | 0.23173234 | 1 | — |
| 11 | Aligned Δ BPB | Cosine learned − Flat | -0.070010 | [-0.115070, -0.024951] | 0.0079223971 | 0.087146368 | — |
| 12 | Aligned Δ BPB | Neural surprisal − Flat | -0.060660 | [-0.118207, -0.003114] | 0.041440767 | 0.41440767 | — |
| 13 | Aligned Δ BPB | Neural surprisal − Cosine learned | +0.009350 | [-0.020409, +0.039110] | 0.48169389 | 1 | — |
| 14 | Aligned Δ BPB | Cosine learned − Cosine frozen | +0.000616 | [-0.030898, +0.032129] | 0.96443564 | 1 | — |
| 15 | Non-ws boundary Jaccard | Neural surprisal − Cosine learned | +0.104247 | [+0.088005, +0.120488] | 1.2967615e-06 | 2.4638468e-05 | Yes |
| 16 | Non-ws normalized rate drift | Neural surprisal − Cosine learned | +0.039092 | [+0.028296, +0.049888] | 5.8919225e-05 | 0.00088378837 | Yes |
| 17 | Random − actual BPB | Cosine frozen | +0.032663 | [+0.027222, +0.038104] | 2.0457168e-06 | 3.6822902e-05 | Yes |
| 18 | Random − actual BPB | Cosine learned | +0.038836 | [+0.030866, +0.046805] | 8.3432912e-06 | 0.00014183595 | Yes |
| 19 | Random − actual BPB | Neural surprisal | +0.057707 | [+0.054539, +0.060874] | 9.4789963e-10 | 1.8957993e-08 | Yes |
| 20 | Measured clean routed MACs | Neural surprisal − Cosine learned | -5,319.0 | [-42,429.8, +31,791.8] | 0.74461266 | 1 | — |

### C. Audit Findings (`B0 / M0 / m4 / I1`, `8.5/10`) & Scope Limitations

- **Minor (`m1` — `docs/...:56`, `src/...:699`):** The registered `3%` iso-MACs gate pools prose and Python within each seed (which all 5 arms passed). However, `cosine learned` exceeded `3%` on prose alone for seed `10039023` (`+4.619584675975652%`) and seed `10039067` (`+3.873970640887925%`), so per-domain BPB comparisons use compute matched across the two domains pooled together rather than within each domain separately.
- **Minor (`m2` — `src/...:188`, `docs/...:111`):** One held-out Python window (`scripts/w28_report.py` byte `2496`) also appears in unselected dev document `scripts/w29_report.py` byte `3741`. Train-overlap checks passed (`[0, 192]`, zero matches in train documents, zero intersection between selected dev and held-out windows), and an audit sensitivity check across all `40` saved models confirmed omitting that duplicate shifts any of the five clean Python BPB contrast means by at most `0.0005352456` BPB.
- **Minor (`m3` — `src/...:262`, `:598`):** The random-boundary control permutes each full window's boundary list while preserving exact chunk lengths and position `0`, making it an offline ablation; all five ordinary forward paths (`flat`, `fixed`, `cosine frozen`, `cosine learned`, `neural surprisal`) passed strict suffix-mutation causality tests (`0.0` prefix-logit difference).
- **Minor (`m4` — `docs/...:196`):** One prose interpretation sentence refers to aligned Δ BPB `-0.070010` as "the largest raw difference in the family," whereas the clean Python BPB contrast `neural − flat` reaches `+0.103466`. All printed tables, CIs, and Holm rejections are exact.
- **Informational (`I1` — `src/...:310,332,565,635`):** Across all 8 seeds, frozen projection matrices stayed bitwise identical to initialization, learned matrices and frozen threshold shifts updated cleanly, prefix-logit diffs were `0.0`, neural surprisal scored observed bytes causally with zero hardcoded whitespace skips, and non-whitespace drift measured `|b_pert - b_clean| / n_common_nonws`.

---

## 2. Independent Cross-Family Audit & Full Linux CPU Verification (`8.5/10`, `4,781 passed` in `1038.29s`)

- **Auditor:** `[VPS-AUDIT-CODEX-W97](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:df9419c2b0f30a6fc465e9e2fb1262a4fc4010b588da23291ceea246a68d0ecd)` (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, `0` nested sub-delegates, completed `2026-12-13T14:32:12.226Z`, settled Wake #337 `seq 496009`).
- **Git, Freeze & Chronology:** `HEAD = 8daef3852f8005cb9f33bd9ac5fa1b1c90a7278b`, freeze `1ff199ebf36ea75b251f38b6ec625c2f1903d9da`, base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`. Binary diff under `src test scripts` since freeze is **`0` bytes**; the entire `13,315`-byte frozen report is a byte-identical prefix. UTC mtimes preserve strict sequence (`13:14:05`–`13:17:45` pre-freeze -> `13:23:37` freeze -> `13:23:44`–`13:36:47` evidence -> `13:37:39` report). Author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, `0` co-author trailers, `0` `.local` emails, BOM-free LF, `0` seed collisions on `e58ef9e9`, `499,200` training bytes per cell with identical stream digest across all five arms, and clean `STATUS_LEN=0`.
- **Independent Replay, MACs & Pytest:**
  - Both `--mode audit --verify-report true` profiles exited `0`, replaying **36 BPB values** on seed `10039001` (`overlap = [0, 192]`, `document_overlap = 0`): bundled BLAS `max_error = 0.0`, `max_bpb_diff = 9.266063383250867e-08` (`14.73s`); single-thread OpenBLAS preload `libopenblasp-r0-37b5f859.3.3.so` (SHA-256 matched) `max_error = 0.0`, `max_bpb_diff = 0.0` (`8.21s`).
  - `python3 -I -S -B scripts/w97_recompute.py`: `{"holm_rejections": 9, "matched": 20, "max_diff": 7.216449660063518e-16, "max_raw_diff": 2.220446049250313e-16}`. Independent stdlib `t(7)` numerical integration agreed within `2.7755575615628914e-17` (means), `3.3306690738754696e-16` (raw p), and `5.551115123125783e-17` (Holm p), rejecting exact rows **1, 2, 6, 7, 15, 16, 17, 18, 19**. Missing and empty evidence directories each exited `2` with a one-line error and no traceback.
  - Closed-form per-block compact and dense MAC counts verified independently across all 40 cells.
  - Focused Wave 97 pytest: **`21 passed in 0.57s`** (`umask 0077`) and **`21 passed in 0.61s`** (`umask 0022`).
  - Full Linux CPU pytest (`nice -n 15 /home/clresearch/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider`): **`4781 passed in 1038.29s (0:17:18)`**.
- **Evidence Manifest:** `/var/tmp/tmt-w97-hnet-isoflops-frozen-vs-neural-surprisal/SHA256SUMS` (manifest SHA-256 **`c2056c6fca12782b7e714e9e611951ddf1492bcc3cdef94ac00c2654d3a715e2`**, directory mode `0700`, `51` files mode `0600`) verified **`50/50 OK`** before and after all tests (`STATUS_LEN=0`).
