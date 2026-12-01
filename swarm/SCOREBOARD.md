# TMT Continual Learning Swarm Scoreboard

Single source of truth for throughput, continual learning, and architecture experiments on `Mehdi-Badawi/test-model-thing`.
All runs record matched wall-clock/update budgets, multi-seed variance (`mean +/- SD`), and `FormatControl` separation.
Negative and null results are preserved honestly.

## Throughput & Platform Baselines

### Batched `(B, T)` Training (`feat/batched-training`, commit `da6a211`)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5`, 97 CPU in 2.08s / 63 GPU tests passing; PR Draft #1 staged at `swarm/pr-drafts/01-batched-training.md`).
- **Microbenchmark config:** 2,048 synthetic byte tokens, seed `11`, width `dim=64`, `layers=2`, equal token budget (2,048, 8, and 4 optimizer updates respectively).

| Row | Branch / Config | Block | Batch `(B, T)` | Device / Backend | Tokens/s | Speedup vs `(1, 1)` | Eval BPB | Wall Clock (s) | Audit Status | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| T0-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(1, 1)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 76.95 | 1.0x | 1.719 | 26.62 | APPROVED | 2,048 optimizer updates |
| T1-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(16, 16)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 2,462.98 | 32.0x | 5.383 | 0.83 | APPROVED | 8 optimizer updates |
| T2-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(32, 16)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 10,125.33 | 131.6x | 6.957 | 0.20 | APPROVED | 4 updates; peak RSS 920 MiB |
| T0-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(1, 1)` | WSL2 `mlx[cpu]` | 235.48 | 1.0x | 1.719 | 8.70 | APPROVED | Matches GPU BPB parity |
| T1-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(16, 16)` | WSL2 `mlx[cpu]` | 8,017.94 | 34.0x | 5.383 | 0.26 | APPROVED | 8 optimizer updates |
| T2-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(32, 16)` | WSL2 `mlx[cpu]` | 8,824.05 | 37.5x | 6.957 | 0.23 | APPROVED | 4 updates |

### BPE Merge Lag Optimization (`feat/bpe-merge-perf`, commit `795b2d2`)
- **Audit Status:** `in-audit` (`claude-sonnet-5-5` on VPS; **86 tests pass** + **1,279,375** exhaustive bit-exact parity combos).
- **Synthetic prose benchmark** (median of 5 VPS runs):
  - `BPE.encode` `10 KB`: `24.82 -> 2.59 ms` (`0.40 -> 3.86 MB/s`)
  - `BPE.encode` `100 KB`: `172.64 -> 16.08 ms` (`0.58 -> 6.22 MB/s`)
  - `BPE.encode` `1 MB`: **`2,970.28 -> 160.38 ms`** (**`18.5x` speedup**, `0.34 -> 6.24 MB/s`)
  - Static `BPE.merge` `1 MB`: `2,907.50 -> 2,321.43 ms` (`0.34 -> 0.43 MB/s`)
  - 16,425-merge fixture init/converters: construction **`137.63 -> 13.26 ms`** (**`10.4x`**), tiktoken **`60.98 -> 39.24 ms`**, Hugging Face **`85.44 -> 12.37 ms`** (**`6.9x`**).

### Parallel Sweep Runtime (`feat/parallel-sweep-runtime`, commit `add8f3b`, Issue `#9`)
- **Audit Status:** `in-audit` (`gemini-4-hydrogen` on Host R; **80 passed in 4.92s** via `spawn`, exact metric/checkpoint parity between `--workers 1` and `--workers 2`, atomic `results.jsonl`).

## Continual Learning & Forgetting Scoreboard

Verified on branch `feat/cl-forgetting-benchmark` (`a16a47406bfe815c15771cbcaa1c6451b69b7635`, **94 CPU / 6 GPU tests passing**, **`in-audit`** via `claudeAgent/claude-sonnet-5-5` on VPS).
3-seed (`11, 22, 33`) smoke suite on RTX 2060 SUPER (`Device(gpu, 0)`): `tmt0` (41,729 total params, `dim=64`, `layers=2`, `spread=16`, `lr=0.002`), 1,824 warmup updates followed by 912 matched-budget updates per active arm (total run `104.95s`, peak RSS `866,244 KiB`). Mean +/- sample SD (`n=3`, `ddof=1`).

| Row | Method / Arm | Branch | Trainable Params | CL New Recall (BPB) | CL Unchanged Recall (BPB) | Forgetting Delta (BPB) | Obsolete Reversal Rate | Updated Margin (nats) | Compute | Seeds | Audit Status | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| R0 | Untouched / Frozen | `feat/cl-forgetting-benchmark` | 0 | `0.583 +/- 0.382` (`6.285 +/- 2.071`) | `0.917 +/- 0.144` (`4.445 +/- 2.198`) | `0.000 +/- 0.000` | `0.000 +/- 0.000` | `-3.923 +/- 0.575` | 0 updates | 3 | in-audit | Reference floor |
| FC | FormatControl (old-stream only) | `feat/cl-forgetting-benchmark` | 41,729 | `0.750 +/- 0.250` (`5.698 +/- 1.052`) | `1.000 +/- 0.000` (`3.557 +/- 0.867`) | `-0.888 +/- 1.364` | `0.000 +/- 0.000` | `-3.888 +/- 0.750` | 912 updates (old only) | 3 | in-audit | Separates calibration shift; 0 obsolete reversals |
| R1 | Continued Online Training | `feat/cl-forgetting-benchmark` | 41,729 | `0.917 +/- 0.144` (`6.674 +/- 2.303`) | `0.333 +/- 0.144` (`6.504 +/- 2.278`) | `+2.059 +/- 2.526` | `1.000 +/- 0.000` | `+2.616 +/- 0.650` | 912 updates | 3 | in-audit | Reversed all obsolete facts, strong forgetting |
| R2 | Mixed Replay (1:1) | `feat/cl-forgetting-benchmark` | 41,729 | `0.667 +/- 0.144` (`6.152 +/- 2.775`) | `0.750 +/- 0.000` (`5.708 +/- 2.790`) | `+1.263 +/- 0.600` | `0.500 +/- 0.000` | `-0.323 +/- 0.133` | 912 updates (456 replay) | 3 | in-audit | Halves reversal & cuts forgetting vs R1 |
| R3 | Low-Rank Adapter (rank 4) | `feat/cl-forgetting-benchmark` | 1,284 | `0.667 +/- 0.144` (`6.675 +/- 3.152`) | `0.750 +/- 0.250` (`5.746 +/- 2.812`) | `+1.301 +/- 0.682` | `0.333 +/- 0.289` | `-0.214 +/- 0.459` | 912 updates | 3 | in-audit | Base trunk frozen; 3.1% trainable params |

### Titans / Test-Time Training Neural Memory (`feat/titans-ttt-block`, commit `6584463`)
- **Audit Status:** `in-audit` (`claude-sonnet-5-5` on VPS; **83 tests pass in 8.89s**, including 8,192-token stability).
- **3-seed (`11, 22, 33`) continual shift vs `tmt0`** (1,536 warmup + 768 matched token/update budget + `FormatControl`, `titans_surprise_threshold=0.05`; mean +/- sample SD):

| Metric | `tmt0` | `titans` | Shift-FC `tmt0` | Shift-FC `titans` |
|---|---:|---:|---:|---:|
| Trainable parameters | 17,825 | 17,828 | — | — |
| Shift throughput (tok/s) | `653.4 +/- 18.7` | `404.8 +/- 7.6` | — | — |
| Shift wall-clock (s) | `1.18 +/- 0.03` | `1.90 +/- 0.04` | — | — |
| New-fact acquisition (pp) | `+41.7 +/- 38.2` | **`+75.0 +/- 0.0`** | `+50.0 +/- 25.0` | **`+75.0 +/- 25.0`** |
| Changed-fact acquisition (pp) | `+83.3 +/- 14.4` | `+41.7 +/- 14.4` | `+83.3 +/- 14.4` | `+41.7 +/- 14.4` |
| Unchanged-fact forgetting (pp) | `16.7 +/- 28.9` | **`0.0 +/- 0.0`** | `+16.7 +/- 28.9` | **`0.0 +/- 0.0`** |
| Obsolete-fact reversal (%) | `83.3 +/- 14.4` | `41.7 +/- 14.4` | `+83.3 +/- 14.4 pp` | `+41.7 +/- 14.4 pp` |

*(Iteration #2 `feat/titans-conflict-erase` running to test Delta-rule selective key erase + threshold sweep on obsolete-fact reversal.)*

## Wave 2 & Remediation Results

- **Wake-to-Sleep Consolidation & `FormatControl` (`feat/sleep-consolidation`, commit `53e7c53`, Host R):**
  - **Audit Status:** **`APPROVED`** (`gemini-4-hydrogen`, **82/82 passed in 8.87s** with isolated `g++`, 0 Critical/High/Medium, 2 Low; PR Draft #2 staged at `swarm/pr-drafts/02-sleep-consolidation.md`).
  - 3-seed comparison (64 slow updates, 100% starting prior accuracy; held-out wrappers; Format = mean punctuation prob):
    - Seed `11`: Online `100% / 100% / 99.7%`, CE replay `62.5% / 81.2% / 100%`, Wake-to-sleep `87.5% / 62.5% / 99.9%`, `FormatControl` `100% / 43.8% / 100%`
    - Seed `22`: Online `87.5% / 100% / 100%`, CE replay `100% / 100% / 99.7%`, Wake-to-sleep `100% / 93.8% / 99.8%`, `FormatControl` `100% / 43.8% / 100%`
    - Seed `33`: Online `100% / 100% / 100%`, CE replay `93.8% / 87.5% / 98.5%`, Wake-to-sleep `100% / 62.5% / 99.9%`, `FormatControl` `100% / 43.8% / 100%`
    - Summary: Wake-to-sleep matched Online on mean prior retention (**`95.8%`**) and beat `FormatControl` (`43.8%`) on new facts in all 3 seeds, while trailing Online (`100%`) and CE replay (`89.6%`) on mean new-fact accuracy (`72.9%`) due to uniform `anchor_kl` (Iteration #2 `feat/sleep-consolidation-v2` running with surprise-gated anchor weighting).
- **Revocable Modular Adapter & Reference-Routing (`feat/modular-adapter-cl`, remediated commit `ee9a6f5`, VPS local, 84 CPU tests, `in-reaudit` via `claude-sonnet-5-5`):**
  - Fair multi-token TMT0-loss comparison (matched `0.05x` trunk LR, `6,689` vs `6,605` params = 1.27% diff, with oracle, cosine, `tmt0` default, and `tmt0` matched controls):
    - B kept top-1 in all runs; B NLL before->after (nats) across seeds `11 / 22 / 33`: Modular oracle `0.0589->0.0501 / 0.0213->0.0296 / 0.0319->0.1614`, Modular cosine `0.0589->0.0501 / 0.0142->0.0574 / 0.0273->0.0610`, `tmt0` matched `0.0354->0.1926 / 0.0116->0.0438 / 0.0189->0.0616`.
    - D revised top-1 (`Yes/No` across seeds `11 / 22 / 33`): Modular oracle `No / Yes / Yes` (`P=0.0610 / 0.9759 / 1.0000`), Modular cosine `No / No / Yes` (`0.0610 / 0.0961 / 0.7371`), `tmt0` matched `Yes / Yes / Yes` (`0.5756 / 0.8106 / 0.9339`). Mixed result preserved honestly.
- **DiLoCo Multi-Peer & Quantized Pseudo-Gradients (`feat/diloco-p2p-proto`, remediated commit `ead8e60`, VPS local, **106 CPU tests**, `in-reaudit` via `claude-sonnet-5-5`):**
  - 3-seed (`11, 22, 33`) smoke: `3.98x` int8 upload compression; clean 4-peer BPB `0.6571, 0.7330, 0.6777` (mean) vs `0.6668, 0.7404, 0.6805` (median); under 1 corrupt peer naive mean exploded (`2.2M–15.4M` BPB) while trimmed mean/median held `0.614–0.727` BPB. Remediation added NaN/Inf drop + quorum rollback, `coordinate_median` `N >= 3` guard, `outer_lr=0.7` default, and float16 clamping.
- **Input-Gated Online Trace Block `tmt1` (`feat/gated-trace-block`, commit `abe1bda`, Host R, 78/78 tests with isolated `g++`, `CHANGES_REQUESTED -> remediating`):**
  - Exact online grad error (`1.49e-8` vs BPTT, `1.23e-4` vs FD); Claude flagged High `validate_runtime` missing NaN/Inf check. 3-seed recall (`dim=32`): mixed vs `tmt0` (`tmt1` beat `tmt0` on 2-distractor recall on seed 33 `62.5%` vs `37.5%`, trailed on seeds 11 & 22; tied/lower on 12-distractor recall).
- **Gated DeltaNet & CMS Blocks (`feat/gdn-cms-block`, commit `7613659`, Cursor/Grok 4.7 on Host R, `in-audit` via `codex/gpt-6.2-sol` on VPS):**
  - 16/16 new tests (`87 passed, 1 failed` baseline `test_optimizer_traces_once` without `g++`); 7-step matched smoke (`dim=32`): `tmt0` (`18,945` params) `6.5905 -> 6.7557`, `gdn` (`20,101` params) `5.9956 -> 6.2770`, `cms` (`20,749` params) `5.9275 -> 6.5243`.
- **Windowed TBPTT & Recall/Tracking Probes (`feat/tbptt-and-recall-probes`, commit `3f8ada6`, VPS local, 85 CPU tests, `in-audit` via `claude-sonnet-5-5`):**
  - Matched 2,048-target smoke (`seeds 11, 22, 33`, Issue `#23` 48-byte induction needle & tracking probe): induction gain (6b / 16b cue, negative favors cold) Online `-0.00181 / -0.00251`, `K=4` `-0.00338 / -0.00389`, `K=8` `-0.00143 / -0.00205`, `K=16` `-0.00500 / -0.00867`; tracking top-1 (`2 / 4 / 8` items): Online `61.1% / 30.6% / 18.1%`, `K=8` `61.1% / 27.8% / 12.5%`. *(Different optimizer step counts at fixed 2,048 targets.)*
