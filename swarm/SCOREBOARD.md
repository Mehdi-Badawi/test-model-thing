# TMT Continual Learning Swarm Scoreboard

Single source of truth for throughput, continual learning, and architecture experiments on `Mehdi-Badawi/test-model-thing`.
All runs record matched wall-clock/update budgets, multi-seed variance (`mean +/- SD`), and `FormatControl` separation.
Negative and null results are preserved honestly.

## Throughput, Data & Tooling Baselines

### Batched `(B, T)` Training (`feat/batched-training`, commit `da6a211`) & Vectorized Loop (`feat/batched-vectorized-trace`, commit `5ab99a2`)
- **Batched Training Audit Status:** **`APPROVED`** (`claude-sonnet-5-5`, 97 CPU in 2.08s / 63 GPU tests passing; [PR Draft #1](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md)).
- **Vectorized Trace Loop (`feat/batched-vectorized-trace`, `5ab99a2`, VPS local, `in-audit` via `claude-sonnet-5-5`):** Compiled 16-token chunks + single gradient concatenation + shared sparse layout indices; **119 passed**, **`33–39%` fewer Python calls**, exact **`0` max abs diff** across `(1,1), (8,16), (16,16), (32,16)` (`tmt0` & `ceonly`) with bitwise `(1,1)` parity and `B*T <= 65536` guard. Single-core VPS CPU 5-run medians (`da6a211 -> 5ab99a2`):
  - `tmt0 (8, 16)`: `4,342.57 -> 5,289.31 tok/s` (**`1.218x`**); `tmt0 (16, 16)`: `6,258.49 -> 7,753.10 tok/s` (**`1.239x`**); `tmt0 (32, 16)`: `8,988.16 -> 9,606.37 tok/s` (`1.069x`); `ceonly (32, 16)`: `9,975.60 -> 10,767.60 tok/s` (`1.079x`).
- **Microbenchmark config:** 2,048 synthetic byte tokens, seed `11`, width `dim=64`, `layers=2`, equal token budget (2,048, 8, and 4 optimizer updates respectively).

| Row | Branch / Config | Block | Batch `(B, T)` | Device / Backend | Tokens/s | Speedup vs `(1, 1)` | Eval BPB | Wall Clock (s) | Audit Status | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| T0-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(1, 1)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 76.95 | 1.0x | 1.719 | 26.62 | APPROVED | 2,048 optimizer updates |
| T1-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(16, 16)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 2,462.98 | 32.0x | 5.383 | 0.83 | APPROVED | 8 optimizer updates |
| T2-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(32, 16)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 10,125.33 | 131.6x | 6.957 | 0.20 | APPROVED | 4 updates; peak RSS 920 MiB |
| T0-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(1, 1)` | WSL2 `mlx[cpu]` | 235.48 | 1.0x | 1.719 | 8.70 | APPROVED | Matches GPU BPB parity |
| T1-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(16, 16)` | WSL2 `mlx[cpu]` | 8,017.94 | 34.0x | 5.383 | 0.26 | APPROVED | 8 optimizer updates |
| T2-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(32, 16)` | WSL2 `mlx[cpu]` | 8,824.05 | 37.5x | 6.957 | 0.23 | APPROVED | 4 updates |

### Parallel Sweep Runtime (`feat/parallel-sweep-runtime`, commit `add8f3b`, Issue `#9`)
- **Audit Status:** **`APPROVED`** (`gemini-4-hydrogen` on Host R; **0 Critical / 0 High / 0 Medium / 0 Low**; **80 passed in 7.24s** via `spawn`, exact `mx.array_equal` tensor & metric parity between `--workers 1` and `--workers 2`, atomic `results.jsonl`, fault isolation; [PR Draft #3](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/03-parallel-sweep-runtime.md)).

### BPE Merge Lag Optimization (`feat/bpe-merge-perf`, commit `795b2d2`, VPS local)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **86 passed in 2.81s**, 0 mismatches across 3 independent fuzz seeds covering 30k static + 6k random merge graphs + dense/UTF-8; 2 transparent non-blocking Medium notes; [PR Draft #8](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/08-bpe-merge-perf.md)).
- **Verified benchmark rerun (`scripts/benchmark_bpe.py`, 5 repeats):**
  - Sparse-interaction prose `encode` `1 MB`: **`3,004 -> 169 ms`** (**`17.8x`**, claimed `~18.5x`); static `merge` `1 MB`: `2,881 -> 2,293 ms` (`1.26x`); binary `encode` `1 MB`: `1,486 -> 444 ms` (`3.4x`); dense `encode` `1 MB`: `6,265 -> 3,350 ms` (`1.9x`); `BPE.__init__`: `143.9 -> 12.7 ms` (`11x`); `tiktoken`: `57.9 -> 33.3 ms` (`1.7x`); `huggingface`: `90.8 -> 12.5 ms` (`7.3x`).
  - **Audit real-vocab caveat:** Real `.py` code BPE (500 / 5,000 merges) measured **`8.7x–9.9x`** at `1 MB` and `~1.1x` at `1 KB`; adversarial dense random 50k-merge vocab was slower than baseline (`1 KB: 0.20 -> 2.3 ms`, `100 KB: 22 -> 93 ms`).

### Streaming ByteFiles & Resumable Corpus Iteration (`feat/streaming-bytefiles`, commit `eba00bf`, VPS local)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **97 passed in 1.64s**, 0 Crit/High, 1 non-blocking Medium portable-signature note, 3 Low; verified `0` mismatches across 10 adversarial step-resume matrices + real `SIGINT` `43/43` tensor match + `85,254` BPE suffix boundaries + 300 random corpora legacy parity; [PR Draft #13](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/13-streaming-bytefiles.md)). *(Follow-up `feat/streaming-portable-sig` running on VPS.)*
- **Bounded memory (`tracemalloc` peak RSS with 64 KiB chunks):**

| Corpus size | Streaming peak | Legacy `get()` peak |
|---|---:|---:|
| 2 MiB | `137,130 B` (`iter_chunks 137,042 B`) | `2,102,378 B` |
| 16 MiB | `137,130 B` (`iter_chunks 137,042 B`) | `16,782,442 B` |

### Linux/WSL Install & Sweep Scripts (`feat/linux-cuda-install`, remediated commit `b6daf29`)
- **Audit Status:** **`APPROVED`** (`cursor/grok-4.7` re-audit on Host R; **0 Critical / 0 High / 0 Medium / 0 Low**, **95 passed in 2.75s**, `bash -n` exit 0, `0 CR` bytes; [PR Draft #11](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/11-linux-cuda-install.md)).

## Continual Learning & Forgetting Scoreboard

### Baseline CL Benchmark Ladder (`feat/cl-forgetting-benchmark`, commit `a16a474`)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **94 passed in 18.62s** CPU + 6 GPU, 0 Critical/High, 6 non-blocking Medium methodological notes; [PR Draft #4](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/04-cl-forgetting-benchmark.md)).
- 3-seed (`11, 22, 33`) smoke suite on RTX 2060 SUPER (`Device(gpu, 0)`): `tmt0` (41,729 total params, `dim=64`, `layers=2`, `spread=16`, `lr=0.002`), 1,824 warmup updates followed by 912 matched-budget updates per active arm (`104.95s` total, peak RSS `866,244 KiB`). Mean +/- sample SD (`ddof=1`).

| Row | Method / Arm | Branch | Trainable Params | CL New Recall (BPB) | CL Unchanged Recall (BPB) | Forgetting Delta (BPB) | Obsolete Reversal Rate | Updated Margin (nats) | Compute | Seeds | Audit Status | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| R0 | Untouched / Frozen | `feat/cl-forgetting-benchmark` | 0 | `0.583 +/- 0.382` (`6.285 +/- 2.071`) | `0.917 +/- 0.144` (`4.445 +/- 2.198`) | `0.000 +/- 0.000` | `0.000 +/- 0.000` | `-3.923 +/- 0.575` | 0 updates | 3 | APPROVED | Reference floor |
| FC | FormatControl (old-stream only) | `feat/cl-forgetting-benchmark` | 41,729 | `0.750 +/- 0.250` (`5.698 +/- 1.052`) | `1.000 +/- 0.000` (`3.557 +/- 0.867`) | `-0.888 +/- 1.364` | `0.000 +/- 0.000` | `-3.888 +/- 0.750` | 912 updates (old only) | 3 | APPROVED | Separates calibration shift; 0 obsolete reversals |
| R1 | Continued Online Training | `feat/cl-forgetting-benchmark` | 41,729 | `0.917 +/- 0.144` (`6.674 +/- 2.303`) | `0.333 +/- 0.144` (`6.504 +/- 2.278`) | `+2.059 +/- 2.526` | `1.000 +/- 0.000` | `+2.616 +/- 0.650` | 912 updates | 3 | APPROVED | Reversed all obsolete facts, strong forgetting |
| R2 | Mixed Replay (1:1) | `feat/cl-forgetting-benchmark` | 41,729 | `0.667 +/- 0.144` (`6.152 +/- 2.775`) | `0.750 +/- 0.000` (`5.708 +/- 2.790`) | `+1.263 +/- 0.600` | `0.500 +/- 0.000` | `-0.323 +/- 0.133` | 912 updates (456 replay) | 3 | APPROVED | Halves reversal & cuts forgetting vs R1 |
| R3 | Low-Rank Adapter (rank 4) | `feat/cl-forgetting-benchmark` | 1,284 | `0.667 +/- 0.144` (`6.675 +/- 3.152`) | `0.750 +/- 0.250` (`5.746 +/- 2.812`) | `+1.301 +/- 0.682` | `0.333 +/- 0.289` | `-0.214 +/- 0.459` | 912 updates | 3 | APPROVED | Base trunk frozen; 3.1% trainable params |

### Wave 3 Integrated 9-Arm Comparison Matrix (`feat/cl-integrated-matrix`, commit `fb04d6b`)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **146 passed in 79.80s**, 0 Crit/High, 3 Medium fairness/power caveats, 6 Low; `(1,1)` bit-equal, `(1,3) <= 3e-8`, `0.0` lane isolation verified; [PR Draft #14](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/14-cl-integrated-matrix.md)).
- Mean +/- sample SD across seeds `11, 22, 33` (`dim=64`, `layers=2`, `spread=16`, `(B, T)=(1, 1)`, 1,824 warmup + 912 updates per active arm; Sleep wall-clock includes wake phase):

| Arm | New recall | Unchanged recall | Forgetting Δ BPB | Obsolete reversal rate | Updated margin (nats) | FormatControl Δ BPB | Trainable params | Wall-clock (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | `0.583 +/- 0.382` | `0.917 +/- 0.144` | `0.000 +/- 0.000` | `0.000 +/- 0.000` | `-3.923 +/- 0.575` | `0.888 +/- 1.364` | 0 | `0.000 +/- 0.000` |
| FormatControl | `0.750 +/- 0.250` | `1.000 +/- 0.000` | `-0.888 +/- 1.364` | `0.000 +/- 0.000` | `-3.888 +/- 0.750` | `0.000 +/- 0.000` | 41,729 | `2.732 +/- 0.016` |
| R1-tmt0 | `0.917 +/- 0.144` | `0.333 +/- 0.144` | `2.059 +/- 2.526` | `1.000 +/- 0.000` | `2.616 +/- 0.650` | `2.947 +/- 2.308` | 41,729 | `2.724 +/- 0.008` |
| R2-replay-tmt0 | `0.667 +/- 0.144` | `0.750 +/- 0.000` | `1.263 +/- 0.599` | `0.500 +/- 0.000` | `-0.323 +/- 0.133` | `2.151 +/- 1.963` | 41,729 | `2.702 +/- 0.003` |
| R3-lora-tmt0 | `0.667 +/- 0.144` | `0.750 +/- 0.250` | `1.301 +/- 0.682` | `0.333 +/- 0.289` | `-0.214 +/- 0.459` | `2.189 +/- 1.951` | 1,284 | `1.392 +/- 0.014` |
| R1-tmt1 | `0.917 +/- 0.144` | `0.417 +/- 0.144` | `2.439 +/- 2.841` | `1.000 +/- 0.000` | `2.458 +/- 0.822` | `2.893 +/- 2.302` | 42,113 | `3.679 +/- 0.012` |
| R2-replay-tmt1 | `0.667 +/- 0.144` | **`0.833 +/- 0.144`** | `1.594 +/- 0.747` | `0.444 +/- 0.096` | `-0.269 +/- 0.187` | `2.049 +/- 1.813` | 42,113 | `3.671 +/- 0.045` |
| Sleep-tmt0 | `0.583 +/- 0.144` | `0.667 +/- 0.289` | **`-0.782 +/- 1.253`** | `0.417 +/- 0.144` | `-0.702 +/- 0.933` | `-1.107 +/- 1.421` | 41,729 | `9.109 +/- 0.195` |
| Sleep-tmt1 | `0.500 +/- 0.000` | `0.667 +/- 0.382` | `-0.457 +/- 0.937` | `0.361 +/- 0.127` | `-0.680 +/- 0.915` | `-0.927 +/- 0.844` | 42,113 | `12.347 +/- 0.049` |

### Wake-to-Sleep Consolidation v1 & v2
- **v1 (`feat/sleep-consolidation`, commit `53e7c53`):** **`APPROVED`** (`gemini-4-hydrogen`, **82/82 passed in 8.87s**, 0 Crit/High/Med; [PR Draft #2](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/02-sleep-consolidation.md)). Mean prior/new on original stream: Online `95.8% / 100.0%`, CE replay `85.4% / 89.6%`, `consolidation_uniform` `95.8% / 72.9%`, `FormatControl` `100.0% / 43.8%`.
- **v2 Surprise-Gated Anchor (`feat/sleep-consolidation-v2`, commit `02bc35c`):** **`APPROVED`** (`gemini-4-hydrogen` on Host R; **0 Critical / 0 High / 0 Medium / 0 Low**, **93 passed in 22.51s**, both v1 Low items fixed, leakage isolation & independent 3-seed benchmark verified; [PR Draft #10](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/10-sleep-consolidation-v2.md)). On **harder scoped-overlap stream** (where prior starts at `100%` and Online collapses):

| Arm (`seeds=[11, 22, 33]`, 64 slow updates) | Seed 11 (Prior/New/Fmt %) | Seed 22 (Prior/New/Fmt %) | Seed 33 (Prior/New/Fmt %) | Mean Prior / New (%) |
|---|---:|---:|---:|---:|
| `online` | `25.0 / 100.0 / 100.0` | `37.5 / 100.0 / 99.7` | `12.5 / 100.0 / 99.9` | `25.0 / 100.0` |
| `replay` (CE) | `50.0 / 62.5 / 100.0` | `62.5 / 75.0 / 97.0` | `75.0 / 50.0 / 99.8` | `62.5 / 62.5` |
| `consolidation_uniform` | `75.0 / 75.0 / 100.0` | `75.0 / 62.5 / 99.4` | `87.5 / 50.0 / 99.8` | **`79.2 / 62.5`** *(Pareto-dominates replay!)* |
| `consolidation_surprise_gated` | `87.5 / 62.5 / 100.0` | `75.0 / 62.5 / 98.8` | `87.5 / 50.0 / 99.5` | **`83.3 / 58.3`** *(highest prior retention)* |
| `FormatControl` | `100.0 / 18.8 / 100.0` | `100.0 / 12.5 / 99.5` | `100.0 / 37.5 / 100.0` | `100.0 / 22.9` |

*(Original stream means: `online 95.8 / 100.0`, `replay 85.4 / 89.6`, `uniform 95.8 / 72.9`, `surprise_gated 79.2 / 68.8`, `FormatControl 100.0 / 43.8`.)*

### Titans / TTT Neural Memory v1 & v2 (`feat/titans-ttt-block`, `feat/titans-conflict-erase`)
- **v1 (`feat/titans-ttt-block`, remediated commit `290d3fb`):** **`APPROVED`** (`claude-sonnet-5-5` re-audit on VPS; **0 Critical / 0 High / 0 Medium**, 3 Low notes; **87 passed in 12.32s**; `checkpoint.save` rejects NaN/Inf `M` atomically before overwrite; [PR Draft #12](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/12-titans-ttt-block.md)). *(Wave 4 meta-unrolled episodic solver `feat/titans-episodic-meta` running on Host R.)*
  - **Mandatory Reset-`M` & Frozen-Slow-Weight Ablations (`ceonly`, `seeds=[11, 22, 33]`, 1,536 warmup + 768 Shift/`FormatControl` updates, 4-choice chance = 25%):** Slow weights alone were sufficient for `+75.0 pp` new-fact acquisition (`reset M` and `slow-only` both reached `100.0%` post-shift), while stored `M` added `+16.7 +/- 14.4 pp` changed-fact accuracy (`41.7%` vs `25.0%`); live Titans reversed fewer obsolete facts than `tmt0` (`41.7%` vs `83.3%`, with `0.0 +/- 0.0 pp` vs `16.7 +/- 28.9 pp` raw forgetting at `100%` starting unchanged ceiling). Shift wall-clock/throughput cost: `1.91s` (`402.4 tok/s`) vs `tmt0` `1.20s` (`640.0 tok/s`).
  - **Frozen-slow-weight episodic wake probe (`live M` vs `reset M` vs `slow-only`):** `TMT0 live` `23.4 -> 21.9%` (`-1.6 +/- 12.5 pp`), `Titans live M` `21.4 -> 24.0%` (`+2.6 +/- 4.8 pp`), `Titans reset M` `21.4 -> 24.0%` (`+2.6 +/- 1.8 pp`), `Titans slow-only` `21.4 -> 21.4%` (`0.0 +/- 0.0 pp`); paired stored-`M` contribution **`0.0 +/- 3.1 pp`** (motivating Wave 4 `feat/titans-episodic-meta`!).

| Metric (3 seeds `mean +/- SD`) | `TMT0 live` | `Titans live M` | `Titans reset M` | `Titans slow-only` |
|---|---:|---:|---:|---:|
| New accuracy after Shift (%) | `83.3 +/- 28.9` | `100.0 +/- 0.0` | `100.0 +/- 0.0` | `100.0 +/- 0.0` |
| Changed accuracy after Shift (%) | `83.3 +/- 14.4` | `41.7 +/- 14.4` | `25.0 +/- 25.0` | `25.0 +/- 25.0` |
| Unchanged accuracy before -> after (%) | `100.0 -> 83.3` | `100.0 -> 100.0` | `100.0 -> 100.0` | `100.0 -> 100.0` |
| Obsolete reversal after Shift (%) | `83.3 +/- 14.4` | `41.7 +/- 14.4` | `25.0 +/- 25.0` | `25.0 +/- 25.0` |

- **v2 (`feat/titans-conflict-erase`, commit `bcd09a8`):** **Honest Negative Result** (**91 passed** on Host R WSL1; Delta-rule erase at `titans_erase_beta=1.0` reduced obsolete-fact reversal from `41.7%` -> **`25.0%`** across thresholds `0.00 / 0.02 / 0.05` while holding `0/0/0 pp` forgetting and `+75.0 pp` Shift−FC new-fact gain; inherits Iteration #1's slow-weight vs `M` confound).

### Additional Approved & Active Architecture / Distributed Branches
- **Input-Gated Online Trace Block `tmt1` (`feat/gated-trace-block`, remediated commit `b2ec8ad`):** **`APPROVED`** (`claude-sonnet-5-5` re-audit resolved all Crit/High/Med findings; **84 passed in 25.52s** on VPS and `18.60s` on Host R WSL1; tightened online grad max abs diff `2.09e-5` vs central FD and `1.49e-8` vs BPTT; NaN/±Inf rejected on both `tmt0` and `tmt1` in `restore` & `checkpoint.load`; [PR Draft #9](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/09-gated-trace-block.md)). 3-seed recall (`dim=32`): mixed vs `tmt0` (`tmt1` beat `tmt0` on 2-distractor seed 33 `62.5%` vs `37.5%`, trailed on seeds 11 & 22).
- **Windowed TBPTT & Recall/Tracking Probes (`feat/tbptt-and-recall-probes`, commit `3f8ada6`, VPS local):** **`APPROVED`** (`claude-sonnet-5-5`, **85 passed in 3.88s**, 0 Crit/High, 2 non-blocking Med; [PR Draft #5](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/05-tbptt-and-recall-probes.md)). Honest negative smoke Issue #23 induction gains (`6b / 16b`, fixed 2,048 targets): Online `-0.00181 / -0.00251`, `K=4` `-0.00338 / -0.00389`, `K=8` `-0.00143 / -0.00205`, `K=16` `-0.00500 / -0.00867`; tracking top-1 (`2 / 4 / 8` items): Online `61.1% / 30.6% / 18.1%`, `K=8` `61.1% / 27.8% / 12.5%`.
- **DiLoCo Multi-Peer & Quantized Pseudo-Gradients (`feat/diloco-p2p-proto`, commit `ead8e60`, VPS local):** **`APPROVED`** (`claude-sonnet-5-5` re-audit, **0 open findings**, **106 passed in 4.96s**; [PR Draft #6](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/06-diloco-p2p-proto.md)). `3.98x` int8 compression; clean 4-peer BPB `0.6571, 0.7330, 0.6777` (mean) vs `0.6668, 0.7404, 0.6805` (median); under 1 corrupt peer naive `mean` exploded (`2.2M–15.4M` BPB) while `trimmed_mean` / `coordinate_median` stayed bounded at **`0.614–0.727` BPB**.
- **Revocable Modular Adapter `modular_cl` (`feat/modular-adapter-cl`, commit `ee9a6f5`, VPS local):** **`APPROVED`** (`claude-sonnet-5-5` re-audit, **0 open findings**, **84 passed in 12.73s**; [PR Draft #7](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/07-modular-adapter-cl.md)). Honest mixed 3-seed matched-LR (`0.05x` trunk LR, `6,689` vs `6,605` params) results: B kept top-1 in all runs; D revised top-1 (`Yes/No`, seeds `11/22/33`): `modular_oracle` `No / Yes / Yes` (`P=0.0610 / 0.9759 / 1.0000`), `modular_cosine` `No / No / Yes` (`0.0610 / 0.0961 / 0.7371`), `tmt0_matched` `Yes / Yes / Yes` (`0.5756 / 0.8106 / 0.9339`).
- **Gated DeltaNet & CMS Blocks (`feat/gdn-cms-block`, remediated commit `ccc6c33`):** `in-reaudit` (`codex/gpt-6.2-sol` on VPS; **101/101 passed in Host R WSL1** with isolated `g++`, fixing all 5 prior findings: `_unit` squared-norm clamp at `dim=1`, `validate_runtime` NaN/Inf/shape on `gdn` & `cms`, per-step sigmoid trace accumulation matching autodiff, `±12` clipped half-life logits for `spread=1e8`, and clean non-circular import).

## Wave 4 Breakthroughs & Honest Experimental Diagnostics (Running Into Wave 5)

### Jack's 3-Tier Memory Hierarchy Prototype (`feat/three-tier-memory-bridge`, commit `bf0060e`, `in-audit` via Claude)
- **Pytest:** **115 passed** on Host R WSL1. Tier 1 (`tmt0` working state) -> Tier 2 (surprise-gated fast-weight `M` with slow weights frozen) -> Tier 3 (surprise-gated wake-to-sleep consolidation + `M=0` reset).
- **3-Seed Results (`seeds=[11, 22, 33]`, 128 matched slow updates, mean +/- SD):**
  - **Paired `live - reset M` wake accuracy gap:** **`+64.58 +/- 21.95 pp`** (`77.08% -> 12.50%` with **0 slow updates**, proving `M` itself genuinely carries wake memory!).
  - **Tier 2 -> Tier 3 sleep transfer gain (`post-sleep M=0` minus `reset M`):** **`+66.67 +/- 15.73 pp`** (`12.50% -> 79.17 +/- 19.09%`, reaching `100%` wake on seed 22!).
  - **Honest Negative Diagnostics Driving Wave 5 (`feat/three-tier-learnability-gate`):** Raw surprise wrote `100.00%` of rare noise and `29.86%` of routine chatter ("surprise != relevance"), and wake-only Tier-3 sleep dropped prior retention (`54.17 +/- 36.08%`, seed 22 `12.50%`) below `CE Replay` (`87.50 +/- 12.50%`).

| Arm | Slow Updates | Prior (%) | Wake (%) | Chatter NLL | tok/s | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| Online | 128 | `25.00 +/- 12.50` | `100.00 +/- 0.00` | `0.89 +/- 0.01` | `473.26` | `0.27` |
| Wake-Tier2 (`live M`) | 0 | `22.92 +/- 7.22` | **`77.08 +/- 15.73`** | `2.15 +/- 0.48` | `985.62` | `0.13` |
| Wake-Tier2 (`reset M`) | 0 | `100.00 +/- 0.00` | `12.50 +/- 6.25` | `7.81 +/- 0.73` | `985.26` | `0.13` |
| Full 3-Tier (`M=0` post-sleep) | 128 | `54.17 +/- 36.08` | **`79.17 +/- 19.09`** | `1.32 +/- 0.14` | `553.97` | `0.47` |
| CE Replay | 128 | `87.50 +/- 12.50` | `58.33 +/- 7.22` | `1.26 +/- 0.25` | `470.41` | `0.27` |
| FormatControl | 128 | `100.00 +/- 0.00` | `12.50 +/- 6.25` | `7.27 +/- 0.69` | `442.12` | `0.29` |

### Multi-Session (4-Night) Continual Learning (`feat/multisession-sleep-cl`, commit `ab5e16b`, `in-audit` via Gemini)
- **Pytest & Resume:** **106 passed in 35.72s** on Host R WSL1; benchmark ran in `17.16s`; Night-2 stop/resume matched uninterrupted scores identically across all 5 arms and 3 seeds (exact 64 slow updates per session).
- **Night-4 Multi-Session Summary (`S1..S4` scoped-overlap sequence, seeds `11, 22, 33`, `mean +/- SD`):**

| Arm | S1–S3 Retention (%) | S4 Plasticity (%) | Backward Transfer (pp) | Forgetting (pp) | Total Time (s) |
|---|---:|---:|---:|---:|---:|
| Online | `48.61 +/- 2.41` (`S1: 14.58%`) | `95.83 +/- 7.22` | `-45.83 +/- 8.33` | `45.83 +/- 8.33` | `0.85 +/- 0.03` |
| CE Replay | **`62.50 +/- 3.61`** (`S1: 62.50%`) | `68.75 +/- 6.25` | `-15.28 +/- 4.81` | `18.75 +/- 5.51` | `0.84 +/- 0.01` |
| Sleep Uniform KL | `60.42 +/- 5.51` (`S1: 54.17%`) | `62.50 +/- 21.65` | `-14.58 +/- 5.51` | `15.97 +/- 7.89` | `1.27 +/- 0.02` |
| Sleep Surprise-Gated KL | `58.33 +/- 10.42` (`S1: 45.83%`) | `68.75 +/- 10.83` | **`-13.89 +/- 10.69`** | **`15.28 +/- 11.47`** | `1.27 +/- 0.01` |
| FormatControl (`S1` only) | `50.69 +/- 3.18` (`S1: 100.00%`) | `33.33 +/- 13.01` | `+2.78 +/- 2.41` | `2.78 +/- 2.41` | `1.04 +/- 0.03` |

*(S1 retention drifted over 4 nights under reservoir KL — Wave 5 `feat/multisession-origin-anchor` tests frozen origin-night anchors + session-stratified buffers.)*

### Generative Dreaming vs Replay-Buffer Sleep (`feat/sleep-dreaming-v3`, commit `197c40a`, VPS local)
- **Pytest:** **107 passed in 44.87s** on VPS CPU (benchmark `29.47s`). Evaluated Google Sleep's dreaming mechanism on the hard `scoped_overlap` benchmark (64 slow updates, starting prior 100%).
- **Honest Ablation Results (`seeds=[11, 22, 33]`):** Pure buffer-free dreaming collapsed to **`3–8` unique synthetic contexts/seed** (`4.67 +/- 2.89`) and retained only `12.50%` prior accuracy; `Hybrid Dreaming + 25% Buffer` retained **`66.67%` prior / `68.75%` new** (cutting raw carried storage by 75%: `16` episodes / `16,832 B` vs `64` / `67,328 B`, vs `CE Replay 62.50% / 62.50%` and `Sleep Uniform KL 79.17% / 62.50%`), motivating Wave 5 `feat/sleep-dreaming-diverse` with missing `25%-buffer-only` controls + deduplicated diverse dreaming!

| Arm | Prior (%) | New (%) | Raw Prior Carried (eps / B) | Time (s) |
|---|---:|---:|---:|---:|
| Online | `25.00 +/- 12.50` | `100.00 +/- 0.00` | `0 / 0` | `0.259` |
| CE Replay (full) | `62.50 +/- 12.50` | `62.50 +/- 12.50` | `64 / 67,328` | `0.204` |
| Sleep Uniform KL (full) | `79.17 +/- 7.22` | `62.50 +/- 12.50` | `64 / 67,328` | `0.250` |
| Sleep Surprise-Gated KL (full) | **`83.33 +/- 7.22`** | `58.33 +/- 7.22` | `64 / 67,328` | `0.261` |
| Sleep Dreaming KL (`0%` raw buffer) | `12.50 +/- 10.83` | `83.33 +/- 7.22` | **`0 / 0`** | `0.792` |
| Sleep Hybrid Dreaming + 25% Buffer | `66.67 +/- 7.22` | `68.75 +/- 10.83` | `16 / 16,832` | `0.750` |
| FormatControl | `100.00 +/- 0.00` | `22.92 +/- 13.01` | `64 / 67,328` | `0.467` |
