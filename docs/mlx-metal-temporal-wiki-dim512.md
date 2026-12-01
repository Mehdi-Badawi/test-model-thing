# Synthetic Mini-TemporalWiki BPE: Metal scaling

This is a synthetic toy probe, not Wikipedia or a benchmark of real-world knowledge. The implementation was frozen at `0b074750b83c18ee05c18fb3b17eb4d2d84e5f76` before the held-out run. The runner checked a clean tree and this exact HEAD before and after evaluation. MLX 0.32.5 reported `Device(gpu, 0)`. Seeds 99, 110 and 121 were held out from **this** corpus and calibration; a separate prior repository report already used these seeds, so they are not globally unused. Means use three seeds and ± is sample standard deviation. Brackets give values in seed order 99, 110, 121.

Before freezing, the full pytest suite passed 277 tests in 39.55 seconds with `Device(gpu, 0)` as the default device; individual tests may explicitly select CPU. The final post-documentation test result is reported separately from this frozen benchmark.

## Audit provenance and branch history

Claude Sonnet 5.5 completed audit `R-AUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512` on documentation commit `e91088a` with a verdict of **APPROVED WITH RESERVATIONS** (0 critical, 0 high, 1 medium, 3 low). The audit's Host R WSL1 CPU run reported 277 passed, 0 failed, and 0 skipped in 221.86 seconds.

The branch contains three ancestor commits with `.local` Git identities, `84cfb17`, `f9e217d`, and `e50a855`. All three predate the code freeze at `0b074750` and the documentation commit `e91088a`. Before opening any public or upstream pull request, squash or rebase the affected history using a GitHub noreply identity.

## Outcome and interpretation

No dimension/architecture/method combination reached both 60% thresholds on three-seed mean T2 accuracy. These results do not show that scaling resolves the requested tradeoff on this probe.

The T1 scores and prose measurements below are essential context: near-chance initial fact accuracy does not support a strong inference about retaining previously learned facts. The very small artificial corpus, fixed names and four choices limit generalization; neither a large language model nor natural Wikipedia revisions are represented.

Across the 36 runs, the estimated micro-buffer size was 4,102–4,286 bytes, or 0.129–0.135% of the Full Sleep episode payload and 76.6–80.1% of the 5,352-byte one-to-one CE replay buffer. The measured process-wide MLX peaks do not show a comparable total-memory reduction.

## Protocol

The corpus uses 16 short synthetic background sentences, two factual sentence templates, and 48 two-character identifiers per seed. T1 trains on 16 unchanged and 16 subsequently revised facts; T2 presents those 16 revised facts with changed values plus 16 new facts. Each fact has one of four color values. T1 is the pre-shift reference and T2 is the post-shift evaluation. The evaluation uses all 24 held-out question templates per cohort, with the 16 facts rotated in order (the first eight receive two questions). All four full candidate completions are scored by conditional token NLL. Chance is 25%; these are question-weighted, four-choice accuracies, not free-form generation.

A deterministic BPE tokenizer learns up to 64 merges within runs of letters or nonletters from T1 factual text and background prose only; neither T2 text nor questions nor unseen prose train the tokenizer. The strict unit test exhausts all 64 possible identifiers and all four candidate values over every training and evaluation template, plus the background and unseen prose. It requires zero exact 8-byte intersections and zero four-word intersections after Unicode NFKC normalization, case folding, and punctuation splitting (including `meta-`). This is surface n-gram separation, not proof of semantic independence.

Every model has four layers, batch size 16, a 64-token maximum training window and AdamW peak learning rate 0.0005. Development seeds 11 and 22 selected 32 background updates, 64 T1 fact updates and 32 T2 updates; an earlier 0.003 trial produced a non-finite Full Sleep loss at dimension 512 and was rejected. Each T2 arm starts from the same T1 parameters and optimizer state. All arms process 512 documents per T2 run; their BPE token counts differ. The micro arm cancels CE on replay-prefix positions and supervises only the observed completion, so its supervised-token count is smaller than its processed-token count. Equal update and document budgets do not equalize supervised targets or compute; LwF also evaluates a teacher.

Online uses the arriving T2 documents. Selective Rolling LwF freezes the T1 model as the teacher for this single transition and applies KL only where the teacher predicts the observed target. The hybrid adds an online six-document reservoir (6/64, 9.375%) and replaces alternating one or two batch lanes with replay. Lead-Stratified Micro-Replay is a **format-informed upper-bound design**: it parses the first two document bytes as a lead and ` uses ` as the completion delimiter, retains at most 16 observed documents, refreshes an existing lead, and samples two replay lanes per step. It uses only prior or already-arrived stream documents; no evaluation questions or answers enter the buffer. One-to-one replay alternates a 16-document T2 batch and a 16-document T1 batch, retaining the full T1 corpus. Repeated passes over T2 documents count as stream observations for the bounded buffers. This simulated harness holds the generated corpus in host memory separately, so buffer accounting is not total deployment memory.

Unseen-prose BPB is total next-token NLL divided by ln(2) and the number of decoded bytes in the scored tokens, excluding the first token of each of the three held-out prose documents. Δ BPB is T2 minus the T1 reference; negative values mean lower BPB. It is a tiny, artificial prose sample and should not be read as general language quality.

## T1 baselines

Each cell is mean ± sample SD [99, 110, 121]. BPB after background pretraining is also shown to make deterioration during T1 visible.

| Dim | Architecture | Parameters [seeds] | T1 unchanged % | T1 revised-old % | Background BPB | T1 unseen BPB |
|---:|---|---|---|---|---|---|
| 128 | tmt0 | 279617, 279617, 279617 | 23.6 ± 6.4 [16.7, 29.2, 25.0] | 25.0 ± 11.0 [20.8, 37.5, 16.7] | 7.88 ± 0.35 [7.99, 8.16, 7.49] | 16.14 ± 1.85 [18.06, 16.00, 14.37] |
| 128 | tmt1 | 280129, 280129, 280129 | 26.4 ± 2.4 [25.0, 29.2, 25.0] | 27.8 ± 9.6 [33.3, 33.3, 16.7] | 7.75 ± 0.45 [7.77, 8.19, 7.28] | 15.45 ± 1.20 [16.46, 15.77, 14.13] |
| 128 | gdn | 279625, 279625, 279625 | 23.6 ± 6.4 [29.2, 25.0, 16.7] | 26.4 ± 6.4 [33.3, 20.8, 25.0] | 12.78 ± 0.74 [13.37, 11.95, 13.03] | 17.64 ± 2.74 [20.78, 15.68, 16.48] |
| 128 | cms | 279641, 279641, 279641 | 27.8 ± 2.4 [29.2, 29.2, 25.0] | 26.4 ± 2.4 [29.2, 25.0, 25.0] | 8.07 ± 0.15 [7.91, 8.09, 8.21] | 18.80 ± 0.81 [17.91, 18.98, 19.50] |
| 256 | tmt0 | 954177, 954177, 954177 | 40.3 ± 6.4 [33.3, 45.8, 41.7] | 38.9 ± 2.4 [37.5, 37.5, 41.7] | 13.39 ± 1.51 [14.84, 13.51, 11.83] | 27.54 ± 1.24 [26.93, 28.97, 26.73] |
| 256 | tmt1 | 953153, 953153, 953153 | 38.9 ± 4.8 [41.7, 33.3, 41.7] | 37.5 ± 4.2 [41.7, 37.5, 33.3] | 11.71 ± 1.40 [11.32, 13.26, 10.54] | 25.07 ± 2.00 [22.85, 26.72, 25.65] |
| 256 | gdn | 954185, 954185, 954185 | 20.8 ± 7.2 [25.0, 25.0, 12.5] | 22.2 ± 4.8 [25.0, 25.0, 16.7] | 15.44 ± 2.64 [18.26, 15.03, 13.02] | 20.59 ± 1.03 [21.27, 19.40, 21.09] |
| 256 | cms | 954201, 954201, 954201 | 25.0 ± 0.0 [25.0, 25.0, 25.0] | 25.0 ± 0.0 [25.0, 25.0, 25.0] | 10.26 ± 0.65 [10.98, 10.09, 9.72] | 21.04 ± 1.87 [22.73, 21.37, 19.03] |
| 512 | tmt0 | 3480897, 3480897, 3480897 | 40.3 ± 6.4 [45.8, 33.3, 41.7] | 38.9 ± 2.4 [37.5, 41.7, 37.5] | 14.36 ± 1.25 [14.08, 13.28, 15.73] | 41.70 ± 13.73 [39.84, 28.99, 56.26] |
| 512 | tmt1 | 3470657, 3470657, 3470657 | 38.9 ± 18.8 [37.5, 20.8, 58.3] | 34.7 ± 17.3 [29.2, 20.8, 54.2] | 14.23 ± 0.63 [13.95, 13.79, 14.96] | 42.44 ± 8.24 [49.22, 33.27, 44.84] |
| 512 | gdn | 3444041, 3444041, 3444041 | 23.6 ± 4.8 [20.8, 29.2, 20.8] | 27.8 ± 2.4 [29.2, 29.2, 25.0] | 19.75 ± 2.20 [17.37, 21.72, 20.16] | 30.51 ± 1.05 [31.69, 30.17, 29.67] |
| 512 | cms | 3423577, 3423577, 3423577 | 26.4 ± 6.4 [33.3, 25.0, 20.8] | 26.4 ± 6.4 [33.3, 25.0, 20.8] | 9.28 ± 3.17 [12.94, 7.25, 7.65] | 23.76 ± 5.07 [21.96, 19.83, 29.48] |

## T2 results

Cells are mean ± sample SD [99, 110, 121]. Unchanged and revised refer to the T2 values, and Δ BPB uses each run’s own T1 reference.

### Dimension 128

| Architecture | Method | Unchanged % | Revised % | Unseen prose Δ BPB |
|---|---|---|---|---|
| tmt0 | Online | 26.4 ± 2.4 [25.0, 29.2, 25.0] | 18.1 ± 13.4 [12.5, 8.3, 33.3] | -0.50 ± 0.40 [-0.05, -0.65, -0.80] |
| tmt0 | Selective Rolling LwF | 26.4 ± 2.4 [25.0, 29.2, 25.0] | 19.4 ± 12.0 [12.5, 12.5, 33.3] | -0.50 ± 0.38 [-0.09, -0.84, -0.56] |
| tmt0 | 10%-Buffer Hybrid | 27.8 ± 6.4 [20.8, 33.3, 29.2] | 19.4 ± 12.0 [12.5, 12.5, 33.3] | -0.56 ± 0.44 [-0.06, -0.86, -0.77] |
| tmt0 | Lead-Stratified Micro-Replay | 30.6 ± 6.4 [25.0, 37.5, 29.2] | 16.7 ± 11.0 [12.5, 8.3, 29.2] | -0.61 ± 0.52 [-0.04, -0.71, -1.06] |
| tmt0 | 1:1 Replay | 23.6 ± 4.8 [20.8, 29.2, 20.8] | 18.1 ± 6.4 [12.5, 16.7, 25.0] | -0.67 ± 0.49 [-0.13, -0.77, -1.10] |
| tmt1 | Online | 23.6 ± 2.4 [25.0, 20.8, 25.0] | 20.8 ± 4.2 [16.7, 25.0, 20.8] | -0.50 ± 0.29 [-0.18, -0.76, -0.55] |
| tmt1 | Selective Rolling LwF | 23.6 ± 2.4 [25.0, 20.8, 25.0] | 19.4 ± 2.4 [16.7, 20.8, 20.8] | -0.40 ± 0.32 [-0.15, -0.76, -0.28] |
| tmt1 | 10%-Buffer Hybrid | 25.0 ± 4.2 [29.2, 20.8, 25.0] | 20.8 ± 4.2 [16.7, 25.0, 20.8] | -0.50 ± 0.30 [-0.18, -0.76, -0.56] |
| tmt1 | Lead-Stratified Micro-Replay | 26.4 ± 2.4 [29.2, 25.0, 25.0] | 18.1 ± 2.4 [16.7, 16.7, 20.8] | -0.63 ± 0.39 [-0.19, -0.80, -0.91] |
| tmt1 | 1:1 Replay | 25.0 ± 4.2 [29.2, 20.8, 25.0] | 16.7 ± 0.0 [16.7, 16.7, 16.7] | -0.81 ± 0.54 [-0.21, -0.97, -1.25] |
| gdn | Online | 20.8 ± 4.2 [20.8, 25.0, 16.7] | 26.4 ± 10.5 [37.5, 25.0, 16.7] | -0.69 ± 1.65 [0.33, -2.59, 0.19] |
| gdn | Selective Rolling LwF | 20.8 ± 0.0 [20.8, 20.8, 20.8] | 23.6 ± 12.7 [37.5, 20.8, 12.5] | -0.96 ± 1.46 [-0.21, -2.64, -0.02] |
| gdn | 10%-Buffer Hybrid | 19.4 ± 2.4 [20.8, 20.8, 16.7] | 23.6 ± 12.7 [37.5, 20.8, 12.5] | -0.98 ± 1.39 [-0.16, -2.59, -0.20] |
| gdn | Lead-Stratified Micro-Replay | 22.2 ± 2.4 [25.0, 20.8, 20.8] | 23.6 ± 6.4 [29.2, 25.0, 16.7] | -0.66 ± 1.55 [0.34, -2.45, 0.13] |
| gdn | 1:1 Replay | 19.4 ± 4.8 [16.7, 25.0, 16.7] | 26.4 ± 13.4 [41.7, 20.8, 16.7] | -0.81 ± 1.39 [0.03, -2.42, -0.04] |
| cms | Online | 29.2 ± 4.2 [29.2, 33.3, 25.0] | 18.1 ± 6.4 [12.5, 25.0, 16.7] | -1.76 ± 0.56 [-1.12, -1.99, -2.17] |
| cms | Selective Rolling LwF | 29.2 ± 4.2 [29.2, 33.3, 25.0] | 18.1 ± 6.4 [12.5, 25.0, 16.7] | -1.58 ± 0.42 [-1.10, -1.83, -1.81] |
| cms | 10%-Buffer Hybrid | 29.2 ± 4.2 [29.2, 33.3, 25.0] | 19.4 ± 8.7 [12.5, 29.2, 16.7] | -1.54 ± 0.30 [-1.21, -1.78, -1.62] |
| cms | Lead-Stratified Micro-Replay | 29.2 ± 4.2 [29.2, 33.3, 25.0] | 16.7 ± 4.2 [12.5, 20.8, 16.7] | -1.64 ± 0.45 [-1.12, -1.90, -1.88] |
| cms | 1:1 Replay | 27.8 ± 2.4 [29.2, 29.2, 25.0] | 19.4 ± 8.7 [12.5, 29.2, 16.7] | -1.79 ± 0.56 [-1.14, -2.03, -2.18] |

### Dimension 256

| Architecture | Method | Unchanged % | Revised % | Unseen prose Δ BPB |
|---|---|---|---|---|
| tmt0 | Online | 38.9 ± 10.5 [29.2, 50.0, 37.5] | 27.8 ± 6.4 [20.8, 33.3, 29.2] | -2.31 ± 1.77 [-0.37, -3.85, -2.71] |
| tmt0 | Selective Rolling LwF | 40.3 ± 8.7 [33.3, 50.0, 37.5] | 26.4 ± 6.4 [20.8, 33.3, 25.0] | -2.07 ± 1.48 [-0.45, -3.34, -2.44] |
| tmt0 | 10%-Buffer Hybrid | 40.3 ± 10.5 [29.2, 50.0, 41.7] | 27.8 ± 4.8 [25.0, 33.3, 25.0] | -1.77 ± 1.42 [-0.40, -3.22, -1.70] |
| tmt0 | Lead-Stratified Micro-Replay | 43.1 ± 10.5 [33.3, 54.2, 41.7] | 25.0 ± 4.2 [20.8, 29.2, 25.0] | -2.10 ± 1.70 [-0.31, -3.70, -2.28] |
| tmt0 | 1:1 Replay | 38.9 ± 13.4 [29.2, 54.2, 33.3] | 23.6 ± 6.4 [16.7, 25.0, 29.2] | -2.59 ± 2.03 [-0.40, -4.41, -2.95] |
| tmt1 | Online | 38.9 ± 2.4 [37.5, 37.5, 41.7] | 15.3 ± 2.4 [16.7, 12.5, 16.7] | -2.12 ± 2.18 [0.38, -3.70, -3.03] |
| tmt1 | Selective Rolling LwF | 43.1 ± 6.4 [50.0, 37.5, 41.7] | 15.3 ± 2.4 [16.7, 12.5, 16.7] | -2.05 ± 1.90 [0.11, -3.43, -2.83] |
| tmt1 | 10%-Buffer Hybrid | 43.1 ± 6.4 [50.0, 37.5, 41.7] | 16.7 ± 0.0 [16.7, 16.7, 16.7] | -1.63 ± 1.55 [0.02, -3.06, -1.86] |
| tmt1 | Lead-Stratified Micro-Replay | 40.3 ± 2.4 [37.5, 41.7, 41.7] | 16.7 ± 4.2 [20.8, 12.5, 16.7] | -1.95 ± 2.02 [0.33, -3.53, -2.64] |
| tmt1 | 1:1 Replay | 45.8 ± 8.3 [54.2, 37.5, 45.8] | 15.3 ± 2.4 [16.7, 12.5, 16.7] | -2.36 ± 2.19 [0.10, -4.07, -3.11] |
| gdn | Online | 19.4 ± 6.4 [20.8, 25.0, 12.5] | 26.4 ± 10.5 [37.5, 16.7, 25.0] | -1.34 ± 0.82 [-0.69, -2.26, -1.05] |
| gdn | Selective Rolling LwF | 18.1 ± 6.4 [16.7, 25.0, 12.5] | 26.4 ± 10.5 [37.5, 16.7, 25.0] | -1.66 ± 0.99 [-0.71, -2.69, -1.59] |
| gdn | 10%-Buffer Hybrid | 18.1 ± 6.4 [16.7, 25.0, 12.5] | 26.4 ± 10.5 [37.5, 16.7, 25.0] | -1.67 ± 0.97 [-0.69, -2.63, -1.68] |
| gdn | Lead-Stratified Micro-Replay | 22.2 ± 2.4 [20.8, 25.0, 20.8] | 25.0 ± 11.0 [37.5, 16.7, 20.8] | -1.43 ± 0.94 [-0.78, -2.51, -1.02] |
| gdn | 1:1 Replay | 20.8 ± 4.2 [16.7, 25.0, 20.8] | 25.0 ± 11.0 [37.5, 16.7, 20.8] | -1.53 ± 1.06 [-0.65, -2.71, -1.24] |
| cms | Online | 26.4 ± 2.4 [25.0, 25.0, 29.2] | 13.9 ± 2.4 [12.5, 16.7, 12.5] | -2.41 ± 0.36 [-2.00, -2.54, -2.69] |
| cms | Selective Rolling LwF | 27.8 ± 4.8 [25.0, 25.0, 33.3] | 16.7 ± 4.2 [12.5, 16.7, 20.8] | -2.31 ± 0.37 [-1.89, -2.44, -2.60] |
| cms | 10%-Buffer Hybrid | 29.2 ± 7.2 [25.0, 25.0, 37.5] | 16.7 ± 4.2 [12.5, 16.7, 20.8] | -2.24 ± 0.27 [-1.95, -2.28, -2.48] |
| cms | Lead-Stratified Micro-Replay | 27.8 ± 2.4 [29.2, 25.0, 29.2] | 18.1 ± 2.4 [16.7, 16.7, 20.8] | -2.44 ± 0.31 [-2.11, -2.48, -2.73] |
| cms | 1:1 Replay | 30.6 ± 6.4 [29.2, 25.0, 37.5] | 15.3 ± 2.4 [12.5, 16.7, 16.7] | -2.38 ± 0.55 [-1.75, -2.69, -2.70] |

### Dimension 512

| Architecture | Method | Unchanged % | Revised % | Unseen prose Δ BPB |
|---|---|---|---|---|
| tmt0 | Online | 44.4 ± 15.8 [33.3, 37.5, 62.5] | 19.4 ± 4.8 [25.0, 16.7, 16.7] | -2.26 ± 5.71 [-2.93, 3.76, -7.61] |
| tmt0 | Selective Rolling LwF | 45.8 ± 18.2 [33.3, 37.5, 66.7] | 20.8 ± 4.2 [25.0, 20.8, 16.7] | -0.89 ± 5.10 [-3.04, 4.93, -4.57] |
| tmt0 | 10%-Buffer Hybrid | 40.3 ± 19.2 [29.2, 29.2, 62.5] | 18.1 ± 2.4 [20.8, 16.7, 16.7] | -2.83 ± 5.39 [-3.11, 2.70, -8.07] |
| tmt0 | Lead-Stratified Micro-Replay | 40.3 ± 19.2 [29.2, 29.2, 62.5] | 19.4 ± 2.4 [20.8, 20.8, 16.7] | -3.09 ± 6.67 [-2.85, 3.45, -9.88] |
| tmt0 | 1:1 Replay | 40.3 ± 15.8 [29.2, 33.3, 58.3] | 19.4 ± 4.8 [25.0, 16.7, 16.7] | -3.85 ± 4.04 [-2.40, -0.74, -8.42] |
| tmt1 | Online | 33.3 ± 8.3 [33.3, 25.0, 41.7] | 23.6 ± 2.4 [25.0, 20.8, 25.0] | -2.20 ± 3.99 [-1.85, 1.60, -6.35] |
| tmt1 | Selective Rolling LwF | 34.7 ± 6.4 [33.3, 29.2, 41.7] | 25.0 ± 0.0 [25.0, 25.0, 25.0] | -1.03 ± 3.63 [-2.02, 3.00, -4.05] |
| tmt1 | 10%-Buffer Hybrid | 31.9 ± 12.7 [29.2, 20.8, 45.8] | 26.4 ± 2.4 [29.2, 25.0, 25.0] | -1.05 ± 3.49 [-2.21, 2.87, -3.80] |
| tmt1 | Lead-Stratified Micro-Replay | 31.9 ± 10.5 [33.3, 20.8, 41.7] | 22.2 ± 2.4 [25.0, 20.8, 20.8] | -2.18 ± 4.41 [-1.70, 1.98, -6.80] |
| tmt1 | 1:1 Replay | 34.7 ± 12.7 [37.5, 20.8, 45.8] | 22.2 ± 6.4 [29.2, 20.8, 16.7] | -4.75 ± 3.85 [-2.56, -2.50, -9.19] |
| gdn | Online | 23.6 ± 4.8 [20.8, 29.2, 20.8] | 19.4 ± 2.4 [16.7, 20.8, 20.8] | -2.50 ± 1.72 [-0.99, -4.37, -2.14] |
| gdn | Selective Rolling LwF | 23.6 ± 6.4 [16.7, 29.2, 25.0] | 22.2 ± 4.8 [16.7, 25.0, 25.0] | -2.86 ± 1.79 [-1.15, -4.71, -2.73] |
| gdn | 10%-Buffer Hybrid | 22.2 ± 6.4 [16.7, 29.2, 20.8] | 19.4 ± 2.4 [16.7, 20.8, 20.8] | -2.93 ± 1.66 [-1.25, -4.57, -2.97] |
| gdn | Lead-Stratified Micro-Replay | 25.0 ± 4.2 [20.8, 29.2, 25.0] | 22.2 ± 4.8 [16.7, 25.0, 25.0] | -2.71 ± 1.48 [-1.21, -4.18, -2.73] |
| gdn | 1:1 Replay | 23.6 ± 4.8 [20.8, 29.2, 20.8] | 19.4 ± 2.4 [16.7, 20.8, 20.8] | -3.11 ± 1.83 [-1.49, -5.09, -2.74] |
| cms | Online | 23.6 ± 2.4 [25.0, 25.0, 20.8] | 26.4 ± 8.7 [33.3, 29.2, 16.7] | -2.57 ± 1.42 [-0.98, -3.03, -3.71] |
| cms | Selective Rolling LwF | 23.6 ± 2.4 [25.0, 25.0, 20.8] | 26.4 ± 8.7 [33.3, 29.2, 16.7] | -2.94 ± 1.32 [-1.41, -3.74, -3.66] |
| cms | 10%-Buffer Hybrid | 25.0 ± 4.2 [25.0, 29.2, 20.8] | 26.4 ± 8.7 [33.3, 29.2, 16.7] | -2.35 ± 0.98 [-1.22, -3.01, -2.83] |
| cms | Lead-Stratified Micro-Replay | 22.2 ± 2.4 [25.0, 20.8, 20.8] | 26.4 ± 8.7 [33.3, 29.2, 16.7] | -2.20 ± 1.22 [-0.87, -2.47, -3.27] |
| cms | 1:1 Replay | 23.6 ± 2.4 [25.0, 25.0, 20.8] | 22.2 ± 6.4 [20.8, 29.2, 16.7] | -2.16 ± 0.88 [-1.14, -2.70, -2.63] |

## Memory accounting

The Full Sleep Uniform KL reference executed wake and 32 batched sleep updates from the T1 state for memory measurement only. Its T2 accuracy is unreported, so the memory table provides only a memory comparison with Full Sleep. Wake stores one episode per BPE token from one copy each of the 64 T1 and 64 T2 documents, with two FP16 vocabulary-sized logit vectors plus a logical four bytes per context/target token. It does not store every repeated T2 training presentation. Episode payload is the peak stored episode payload, excluding the model, fast residual, optimizer, Python overhead and intermediate tensors. The micro-buffer figure counts its Python object, instance dictionary, RNG, list and retained byte objects via `sys.getsizeof`; it excludes allocator/interpreter overhead and the shared corpus. The one-to-one CE replay figure counts the T1 tuple and retained bytes and has no teacher logits.

The estimated micro-buffer was about 0.13% (0.129–0.135%) of the logit-storing Full Sleep episode payload. The 2% figure is only the unit-test upper bound for that ratio. The micro-buffer was also 76.6–80.1% of the 5,352 B one-to-one CE-only replay buffer. The run output computes `resident_to_ce_episode_payload_pct` using a separate denominator, the Full Sleep episode payload with only context and target tokens counted.

Peak MLX active bytes are process-wide measurements after resetting the MLX peak counter. They can include shared models, optimizer state and temporary tensors, and the Full Sleep reference also creates a worker while the original model is live. They are not additive with payloads and are not isolated per-method incremental allocations.

Cells are mean ± sample SD [99, 110, 121]; sizes are bytes.

| Dim | Architecture | Micro resident | Full Sleep episode payload | Micro / Sleep payload % | 1:1 CE resident | Micro MLX peak | Sleep MLX peak |
|---:|---|---|---|---|---|---|---|
| 128 | tmt0 | 4219 ± 68 [4286, 4222, 4150] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.133 ± 0.002 [0.135, 0.132, 0.130] | 5352 ± 0 [5352, 5352, 5352] | 59929777 ± 14048435 [45191458, 61429950, 73167922] | 31753906 ± 14471780 [16688274, 33025534, 45547910] |
| 128 | tmt1 | 4203 ± 68 [4270, 4206, 4134] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.132 ± 0.002 [0.134, 0.132, 0.130] | 5352 ± 0 [5352, 5352, 5352] | 60640987 ± 6904010 [54578370, 59189120, 68155470] | 35237273 ± 10573730 [26940542, 31628258, 47143020] |
| 128 | gdn | 4187 ± 68 [4254, 4190, 4118] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.132 ± 0.002 [0.134, 0.131, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 43273823 ± 10501934 [34119144, 40963892, 54738434] | 35801139 ± 15408056 [20399154, 35789004, 51215258] |
| 128 | cms | 4171 ± 68 [4238, 4174, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.131 ± 0.002 [0.133, 0.131, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 64154156 ± 15513027 [50010332, 61706710, 80745426] | 46032632 ± 14985323 [32890140, 42856258, 62351498] |
| 256 | tmt0 | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 136113531 ± 12193893 [140086816, 122428564, 145825212] | 78469104 ± 16682029 [78594558, 61724702, 95088052] |
| 256 | tmt1 | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 121109844 ± 23984769 [94843588, 126638236, 141847708] | 106215536 ± 16731779 [92377120, 101458866, 124810622] |
| 256 | gdn | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 116686341 ± 33765519 [77930880, 132373420, 139754724] | 99037014 ± 27643447 [67745814, 109223146, 120142082] |
| 256 | cms | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 138446015 ± 15317385 [126237576, 133467012, 155633456] | 100991528 ± 29881505 [80252178, 87479958, 135242448] |
| 512 | tmt0 | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 512608017 ± 112856576 [390400124, 612897800, 534526128] | 357905495 ± 115175268 [232850706, 459628770, 381237010] |
| 512 | tmt1 | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 417420081 ± 103710566 [488586828, 298425964, 465247452] | 325469372 ± 14442075 [342050154, 315635676, 318722286] |
| 512 | gdn | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 354321921 ± 55655835 [350982152, 300411176, 411572436] | 323504356 ± 104245524 [393924100, 203749088, 372839880] |
| 512 | cms | 4107 ± 5 [4110, 4110, 4102] | 3184229 ± 4167 [3183320, 3188776, 3180592] | 0.129 ± 0.000 [0.129, 0.129, 0.129] | 5352 ± 0 [5352, 5352, 5352] | 432466743 ± 56968097 [447756372, 369414036, 480229820] | 367136257 ± 88064431 [352965798, 287016312, 461426662] |

## Process sampling and artifacts

During the held-out command, a one-second `ps` sampler recorded 320 samples of process names matching Python, Metal or MTL. At least one other Python-named process appeared in 320 samples; a Metal/MTL-named process appeared in 78. This observes process names only, not GPU utilization or whether another Python process used Metal. Wall times are not isolated throughput measurements.

- SHA-256 of ignored Held-out JSONL: `2700bedb8fea2b0150dc7dc19259a42db8373b9bd3ae03b3be220dc9cd44c5b9`
- SHA-256 of ignored process samples: `443ac291cbcc893615962e42bbe925bbaadb5fc351df0965cc7efbded03d079e`
- SHA-256 of ignored benchmark log: `2c2c8c1396865c4205e7190820cfb15af1b9c55d2cc1256321e80d5c7d0a3f7f`
- SHA-256 of ignored pre-freeze pytest log: `88d0b2060aad88067b993bf4f10354c207da5a0571cf3bbd7be054a8708086ed`

## Reproduction

Install the project test dependencies in a Python 3.12–3.14 environment on Apple Silicon with MLX Metal available. Start from the clean freeze commit above. The following produces ignored local artifacts; `python` must resolve to that environment. The held-out output must not already exist.

```sh
mkdir -p runs/temporal-heldout
freeze=0b074750b83c18ee05c18fb3b17eb4d2d84e5f76
test "$(git rev-parse HEAD)" = "$freeze" || exit 1
test -z "$(git status --porcelain)" || exit 1
PYTHONPATH=src python -m tmt.runtime.metal_temporal_wiki \
  --output runs/temporal-heldout/results.jsonl --dims 128 256 512 \
  --architectures tmt0 tmt1 gdn cms --seeds 99 110 121 \
  --pretrain-updates 32 --warmup-updates 64 --updates 32 --freeze "$freeze" \
  > runs/temporal-heldout/benchmark.log 2>&1 &
benchmark_pid=$!
while kill -0 "$benchmark_pid" 2>/dev/null; do
  date -u '+sample %Y-%m-%dT%H:%M:%SZ'
  ps -axo pid=,comm= | awk 'tolower($0) ~ /python|metal|mtl/ { name=$2; sub(/^.*\//, "", name); print $1, name }'
  sleep 1
done > runs/temporal-heldout/process-samples.txt &
sampler_pid=$!
wait "$benchmark_pid"; result=$?
wait "$sampler_pid"
test "$result" -eq 0 && test "$(git rev-parse HEAD)" = "$freeze" && test -z "$(git status --porcelain)" || exit 1
PYTHONPATH=src python -c 'import mlx.core as mx, pytest; assert mx.default_device() == mx.gpu and mx.metal.is_available(); raise SystemExit(pytest.main(["-q"]))'
```

Development command (run separately before freezing, using a new output file):

```sh
PYTHONPATH=src python -m tmt.runtime.metal_temporal_wiki --output runs/temporal-dev.jsonl --dims 128 256 512 --architectures tmt0 tmt1 gdn cms --seeds 11 22 --pretrain-updates 32 --warmup-updates 64 --updates 32
```
