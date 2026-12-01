# TMT Continual Learning Swarm Scoreboard

Single source of truth for throughput, continual learning, and architecture experiments on `Mehdi-Badawi/test-model-thing`.
All runs record matched wall-clock/update budgets, multi-seed variance (`mean +/- SD`), and `FormatControl` separation.
Negative and null results are preserved honestly.

## Throughput, Data & Tooling Baselines

### Batched `(B, T)` Training (`feat/batched-training`, commit `da6a211`) & Vectorized Loop (`feat/batched-vectorized-trace`, commit `5ab99a2`)
- **Batched Training Audit Status:** **`APPROVED`** (`claude-sonnet-5-5`, 97 CPU in 2.08s / 63 GPU tests passing; [PR Draft #1](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md)).
- **Vectorized Trace Loop (`feat/batched-vectorized-trace`, `5ab99a2`, VPS local):** **`APPROVED`** (`claude-sonnet-5-5`, **0 Critical/High/Med**, 3 Low caveats; **119 passed in 7.70s**; [PR Draft #17](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/17-batched-vectorized-trace.md)). Compiled 16-token chunks + single gradient concatenation + shared sparse layout indices; **`33–39%` fewer Python calls**, **32/32 shape configs BITEXACT (`worst abs diff = 0`)** vs `da6a211` across `(1,1)..(32,16)` and `T=15..65` (`tmt0` & `ceonly`), cross-revision `--resume` shape changes bit-identical, and `B*T <= 65536` guard enforced. Speedup is up to ~`1.2x` on `tmt0 (8,16)` (`1.06–1.23x` loaded audit; `1.218x` / `1.239x` single-core 5-run medians at `(8,16)` / `(16,16)`).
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

### Streaming ByteFiles & Resumable Corpus Iteration (`feat/streaming-bytefiles`, `eba00bf` & `feat/streaming-portable-sig`, `bb2ebb5`, VPS local)
- **v1 Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **97 passed in 1.64s**, 0 Crit/High, 1 non-blocking Medium portable-signature note, 3 Low; verified `0` mismatches across 10 adversarial step-resume matrices + real `SIGINT` `43/43` tensor match + `85,254` BPE suffix boundaries + 300 random corpora legacy parity; [PR Draft #13](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/13-streaming-bytefiles.md)).
- **Portable Content Signatures (`feat/streaming-portable-sig`, `bb2ebb5`):** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High/Med**, 3 Low; **113 passed in 64.98s**; bounded SHA-256 content+relative-path signatures match bit-identically across `27/27` tensors through `touch`/copy/move in byte & BPE modes while rejecting mid-file same-size edits and forged header bounds; flat `O(1)` memory across `2 MiB / 16 MiB / 64 MiB`; [PR Draft #20](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/20-streaming-portable-sig.md)).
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
- **v1 (`feat/titans-ttt-block`, remediated commit `290d3fb`):** **`APPROVED`** (`claude-sonnet-5-5` re-audit on VPS; **0 Critical / 0 High / 0 Medium**, 3 Low notes; **87 passed in 12.32s**; `checkpoint.save` rejects NaN/Inf `M` atomically before overwrite; [PR Draft #12](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/12-titans-ttt-block.md)). *(Solved in Wave 4 via `feat/titans-episodic-meta` `9ca1ced` — see Wave 4–6 section below.)*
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
- **Gated DeltaNet & CMS Blocks (`feat/gdn-cms-block`, remediated commit `62e0a46`):** `in-reaudit2` (`VPS-REAUDIT2-CODEX-GDN-CMS`; **107 passed in 4.01s** on Host R WSL1 after Claude fixed the sole remaining High #2 finding — `Block.restore` validating finite runtime fields before mutation).

## Wave 4–6 Breakthroughs & Honest Experimental Diagnostics

### BREAKTHROUGH — Meta-Unrolled Titans Tier-2 Episodic Memory (`feat/titans-episodic-meta`, commit `9ca1ced`, `in-audit` via Claude)
- **Pytest:** **106 passed** on Host R WSL1. Unrolls differentiable fast-weight `M` updates across `support -> distractor -> held-out query` with **slow weights frozen during evaluation** (`dim=32`, 19,878 Titans params vs 17,825 `tmt0`, `seeds=[11, 22, 33]`, 1,024 episodes/seed/span, 4-choice chance = `25%`).
- **Held-Out Recall (`mean +/- SD`) & Paired `live - reset M` Gap:**

| Frozen Eval Arm | 0 tok | 8 tok (1x) | 32 tok (4x) |
|---|---:|---:|---:|
| `tmt0` recurrent | `25.91 +/- 0.72%` | `25.98 +/- 0.59%` | `25.78 +/- 1.57%` |
| Standard Titans `live M` | `24.71 +/- 1.63%` | `24.02 +/- 1.90%` | `24.41 +/- 1.53%` |
| Meta Titans `live M` | **`80.76 +/- 24.38%`** | **`78.39 +/- 25.74%`** | **`77.41 +/- 26.33%`** *(94.24%, 90.92%, 47.07%)* |
| Meta Titans `reset M` | `32.81 +/- 4.34%` | `23.63 +/- 2.56%` | `23.70 +/- 2.79%` |
| **Meta Titans `live - reset` gap** | **`+47.95 +/- 20.23 pp`** | **`+54.75 +/- 27.76 pp`** | **`+53.71 +/- 28.26 pp`** *(vs Standard `+0.52 pp`)* |

- **Honest Surprise-Gate Chatter Finding:** Learned gate admitted facts (`0.987`) more strongly than chatter (`0.490`), yet showed no retention benefit over `threshold=0.0` (`-1.660 pp` vs `-0.977 pp`). *(Wave 6 `feat/meta-titans-3tier-sleep` connects Meta-Titans Tier-2 `M` into Tier-3 Wake-to-Sleep slow-weight consolidation + inspects Seed 33 variance!)*

### Jack's Focus -> Distraction Forgetting Curve & Importance Filtering (`feat/jack-distraction-benchmark`, commit `5930b57`)
- **Audit Status & CLI:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **84 passed in 132.60s**, 0 Crit/High, 2 Med, 3 Low; `tmt distraction-benchmark`, `0x..10x` 3-seed curve in `632.64s`, `25,920` updates/active arm by `10x`, zero LLM API calls, zero held-out wrapper leakage across 5 seeds; [PR Draft #18](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/18-jack-distraction-benchmark.md)).
- **10x Distraction Curve Endpoints (`seeds=[11, 22, 33]`, mean +/- SD):**

| Arm | Unchanged Recall (%) | Revised Acquired (%) | Importance-Filtering Ratio | Updates/s |
|---|---:|---:|---:|---:|
| `R0` (Frozen) | `84.38 +/- 11.27%` | `0.00 +/- 0.00%` | `1.0000 +/- 0.0000` | — |
| `FormatControl` | `2.08 +/- 3.61%` | `0.00 +/- 0.00%` | `0.1885 +/- 0.0721` | `538.63 +/- 29.20` |
| `R1` (Online) | `28.13 +/- 16.24%` | `100.00 +/- 0.00%` | `0.0309 +/- 0.0082` | `536.59 +/- 25.02` |
| `R2` (1:1 Replay) | **`100.00 +/- 0.00%`** | `68.75 +/- 6.25%` | `0.2456 +/- 0.0776` | `546.44 +/- 15.76` |
| `R3` (Surprise-filtered online) | `20.83 +/- 17.77%` | `100.00 +/- 0.00%` | `0.0531 +/- 0.0359` | `498.86 +/- 13.67` |

*(Raw surprise filtering alone did NOT stop distraction forgetting — Wave 6 `feat/jack-distraction-sleep-eval` benchmarks Sleep KL & label-free salience-gated sleep on this exact `0x..10x` curve!)*

### Jack's 3-Tier Memory Hierarchy Prototype (`feat/three-tier-memory-bridge`, commit `bf0060e`)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **115 passed in 28.04s**, 0 Crit/High, 1 Med generalize host-specific doc section, 5 Low; [PR Draft #16](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/16-three-tier-memory-bridge.md)).
- **Verified 3-Seed Results (`seeds=[11, 22, 33]`, 128 matched slow updates):** Paired `live - reset M` wake accuracy **`+64.58 +/- 21.95 pp`** (`77.08% -> 12.50%`, 0 slow updates); Tier 2 -> Tier 3 sleep transfer **`+66.67 +/- 15.73 pp`** (`12.50% -> 79.17 +/- 19.09%`, 100% wake seed 22); honest chatter limits (`100%` rare, `29.86%` routine) & wake-only prior drop (`54.17%`) driving Wave 5 `feat/three-tier-learnability-gate`.

| Arm | Slow Updates | Prior (%) | Wake (%) | Chatter NLL | tok/s | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| Online | 128 | `25.00 +/- 12.50` | `100.00 +/- 0.00` | `0.89 +/- 0.01` | `473.26` | `0.27` |
| Wake-Tier2 (`live M`) | 0 | `22.92 +/- 7.22` | **`77.08 +/- 15.73`** | `2.15 +/- 0.48` | `985.62` | `0.13` |
| Wake-Tier2 (`reset M`) | 0 | `100.00 +/- 0.00` | `12.50 +/- 6.25` | `7.81 +/- 0.73` | `985.26` | `0.13` |
| Full 3-Tier (`M=0` post-sleep) | 128 | `54.17 +/- 36.08` | **`79.17 +/- 19.09`** | `1.32 +/- 0.14` | `553.97` | `0.47` |
| CE Replay | 128 | `87.50 +/- 12.50` | `58.33 +/- 7.22` | `1.26 +/- 0.25` | `470.41` | `0.27` |
| FormatControl | 128 | `100.00 +/- 0.00` | `12.50 +/- 6.25` | `7.27 +/- 0.69` | `442.12` | `0.29` |

### Multi-Session (4-Night) Continual Learning v1 & v2 (`feat/multisession-sleep-cl` @ `ab5e16b`, `feat/multisession-origin-anchor` @ `ecd470b`)
- **v1 Audit Status:** **`APPROVED`** (`gemini-4-hydrogen` on Host R; **0 Crit/High/Med**, 1 Low README host-snippet cleanup; **106 passed in 40.62s**; exact 64 updates/night; Night-2 stop/resume identical across all 60 evaluations; zero `FormatControl` leakage; [PR Draft #15](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/15-multisession-sleep-cl.md)).
- **v2 Origin-Anchored & Stratified (`feat/multisession-origin-anchor`, `ecd470b`, **113 passed**, Night-2 resume 96/96 exact):** Honest plasticity-stability trade-off across `seeds=[11, 22, 33]` (`64` slow updates/night):

| Arm (`N4`, 8-arm matrix) | S1 / S2 / S3 / S4 (%) | S1–S3 Retention (%) | S4 Plasticity (%) | BWT / Forgetting (pp) |
|---|---|---:|---:|---|
| Online | `14.58 / 47.92 / 83.33 / 95.83` | `48.61` | `95.83` | `-45.83 / 45.83` |
| CE Replay (flat) | `62.50 / 62.50 / 62.50 / 68.75` | **`62.50`** | `68.75` | `-15.28 / 18.75` |
| CE Replay (stratified 16/sess) | `54.17 / 58.33 / 68.75 / 35.42` | `60.42` | `35.42` | `-10.42 / 12.50` |
| Uniform KL (flat) | `54.17 / 64.58 / 62.50 / 62.50` | `60.42` | `62.50` | `-14.58 / 15.97` |
| Surprise-Gated KL (flat) | `45.83 / 62.50 / 66.67 / 68.75` | `58.33` | `68.75` | `-13.89 / 15.28` |
| Origin Uniform KL (stratified) | `66.67 / 60.42 / 54.17 / 50.00` | `60.42` | `50.00` | `-10.42 / 13.19` |
| Origin Gated KL (stratified) | **`68.75`** `/ 62.50 / 56.25 / 45.83` | **`62.50`** | `45.83` | `-13.89 / 16.67` |
| FormatControl (`S1` only) | `100.00 / 16.67 / 35.42 / 33.33` | `50.69` | `33.33` | `+2.78 / 2.78` |

*(Stratifying uniformly raised `S1` from `45.83% -> 68.75%` via origin-anchored KL, but starved `S4` (`68.75% -> 45.83%`) — Wave 6 `feat/multisession-recency-balanced` tests 50/50 current+prior stratification.)*

### 3-Tier Learnability & Recurrence Gating v2 (`feat/three-tier-learnability-gate`, commit `1f253ad`, `in-audit` via Claude)
- **Pytest:** **128 passed** on Host R WSL1. Addressed Noisy-TV rare-chatter false writes and prior retention drop using purely label-free online gates plus an `80`-prior / `48`-wake balanced `128`-step sleep split (`seeds=[11, 22, 33]`):

| Wake Gate | Routine Write | Rare Write (`0/48`) | Fact Write | Fact Promotion Precision |
|---|---:|---:|---:|---:|
| Raw Surprise (`bf0060e`) | `29.86%` | `100.00%` | `53.12%` | `35.64%` |
| Learnability Gain | `8.33%` | **`0.00%`** | `32.29%` | `74.44%` |
| Recurrence + Surprise | **`5.56%`** | **`0.00%`** | `35.42%` | **`80.95%`** |

- **80/48 Prior-Balanced Sleep (`128` steps):** Lifted raw-surprise prior retention **`54.17% -> 93.75%`** (seed 22 `12.50% -> 87.50%`) and matched `CE Replay` at **`87.50%`** for learnability (`58.33 pp` `live - reset M` drop, `41.67 pp` sleep transfer). Honest caveats: fact write rate fell (`53.12% -> 32.29–35.42%`), final wake recall fell to `54.17%` (vs Replay `58.33%`), and `80/48` was tuned on seeds `11, 22, 33` -> Wave 7 `R-W7-CODEX-3TIER-HELD-OUT-SEEDS` validates frozen settings on 5 held-out seeds (`44–88`) & tests soft gating recovery!

### Diverse Generative Dreaming + Matched 25%-Buffer Controls (`feat/sleep-dreaming-v3` @ `197c40a` -> `feat/sleep-dreaming-diverse` @ `fb91c27`)
- **Audit Status & Honest Negative Ablation:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High/Med**, 3 Low; **114 passed in 46.60s**, exact 64 updates/arm & `NDNP` 25% slot alignment; [PR Draft #19](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/19-sleep-dreaming-diverse.md)). Fixed Dreaming v1's context collapse (**3–8 -> 144 unique dream contexts/seed**), revealing matched 25%-buffer raw-only controls (`16` prior + `32` new + `16` remaining slots):
  - `Pure Diverse Dreaming (0% buffer)`: **`27.08 +/- 9.55%` prior / `89.58 +/- 9.55%` new** (`152,640 B` dream bytes vs `67,328 B` raw full buffer).
  - `Hybrid Diverse Dreaming + 25% buffer`: **`50.00 +/- 12.50%` prior / `70.83 +/- 7.22%` new** — tied gated 25% raw-only (`50.00% / 79.17%`) and trailed Uniform KL 25% raw-only (`54.17% / 77.08%`) & CE Replay 25% raw-only (`54.17% / 83.33%`), while legacy hybrid rerun hit `66.67% / 68.75%`. Full `Sleep Uniform KL 100%` still leads at `79.17% / 62.50%`.

| Arm | Prior (%) | New (%) | Format Conf (%) | Wall (s) |
|---|---:|---:|---:|---:|
| Online | `25.00 +/- 12.50` | `100.00 +/- 0.00` | `99.87` | `0.179` |
| CE Replay 100% | `62.50 +/- 12.50` | `62.50 +/- 12.50` | `98.91` | `0.265` |
| CE Replay 25% | `54.17 +/- 7.22` | `83.33 +/- 19.09` | `98.10` | `0.289` |
| Sleep Uniform KL 100% | **`79.17 +/- 7.22`** | `62.50 +/- 12.50` | `99.75` | `0.318` |
| Sleep Uniform KL 25% (raw only) | `54.17 +/- 7.22` | `77.08 +/- 18.04` | `96.40` | `0.350` |
| Sleep Surprise-Gated KL 25% (raw only) | `50.00 +/- 12.50` | `79.17 +/- 26.02` | `98.59` | `0.318` |
| Pure Diverse Dreaming (`0%` buffer) | `27.08 +/- 9.55` | `89.58 +/- 9.55` | `98.58` | `0.484` |
| Hybrid Diverse Dreaming + 25% Buffer | `50.00 +/- 12.50` | `70.83 +/- 7.22` | `98.35` | `0.514` |
| FormatControl | `100.00 +/- 0.00` | `22.92 +/- 13.01` | `99.84` | `0.316` |

### Scaled (`dim=128`, 2L) Matched-Param Architecture & CL Comparison (`feat/scaled-arch-cl-bench`, commit `308e5ba`, `in-audit` via Claude)
- **Pytest:** **208 passed** on Host R WSL1 (`169.28s` full 3-seed 5-block benchmark, `<= 1.554%` param spread, zero LLM API calls; `swarm/SCALED-ARCH-CL-BENCH.md` holds all 18 CL rows).

| Block | Trainable Params | LM tok/s | LM Wall (s) | Eval BPB | Notable CL / Speed Note |
|---|---:|---:|---:|---:|---|
| `tmt0` | `99,585` | **`6,182 +/- 174`** | `0.66 +/- 0.02` | `4.619 +/- 0.168` | Wake-to-Sleep reached `79.2%` unchanged / `33.3%` new |
| `tmt1` | `100,353` | `5,331 +/- 145` | `0.77 +/- 0.02` | `4.635 +/- 0.174` | Input-gated trace |
| `gdn` | `100,101` | `4,134 +/- 94` | `0.99 +/- 0.02` | `4.944 +/- 0.351` | Gated DeltaNet |
| `cms` | `101,133` | `4,397 +/- 199` | `0.93 +/- 0.04` | `4.636 +/- 0.116` | Continuum Memory System |
| `titans` | `99,591` | `827 +/- 22` | `4.96 +/- 0.13` | **`4.521 +/- 0.110`** | Best Eval BPB; `7.5x` slower -> Wave 7 `feat/titans-chunked-compiled`! |

### Buffer-Free Regularization Baselines: Online EWC vs LwF (`feat/cl-regularization-baselines`, commit `e6492d7`, `in-audit` via Claude)
- **Pytest & Finding:** **162 passed in 85.09s** on VPS CPU (`swarm/REGULARIZATION-BASELINES.md`, `seeds=[11, 22, 33]`).
  - **Online EWC Collapsed Under AdamW:** Across `λ ∈ {1, 10, 100}`, EWC stayed at `25.0%` prior (`100%` new) on `scoped_overlap` (`64` updates) and `33.3%–41.7%` unchanged on shift matrix (`912` updates) — motivating Wave 7 `Decoupled EWC`!
  - **Buffer-Free `LwF (α=1.0)` Beat `CE Replay` on `scoped_overlap` (`0` replay buffer):** Reached **`66.7 +/- 26.0%` prior / `62.5 +/- 12.5%` new** (`26,420 B` anchor, `0` stored episodes) vs `CE Replay` (`62.5% / 62.5%`) and `Sleep` (`79.2% / 62.5%`, `66,937 B`) -> Wave 7 `R-W7-CODEX-DECOUPLED-EWC-LWF-SLEEP` tests `Buffer-Free LwF-Anchored Sleep`!

## Active 12-Thread Cluster Roster (Wake #10: 6 Host R + 6 VPS, 0 Heavy Host L)
- **Host R (6):** `R-W6-CODEX-META-3TIER-SLEEP`, `R-W6-CODEX-JACK-SLEEP-BENCH`, `R-W6-CODEX-MULTISESSION-V3`, `R-W7-CODEX-3TIER-HELD-OUT-SEEDS`, `R-W7-CODEX-DECOUPLED-EWC-LWF-SLEEP`, `R-W7-CODEX-TITANS-CHUNK-OPT`
- **VPS (6):** `VPS-AUDIT-CLAUDE-TITANS-META`, `VPS-W6-CODEX-BPE-LARGEVOCAB`, `VPS-REAUDIT2-CODEX-GDN-CMS`, `VPS-AUDIT-CLAUDE-3TIER-V2`, `VPS-AUDIT-CLAUDE-SCALED-ARCH`, `VPS-AUDIT-CLAUDE-EWC-LWF`
