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

### BPE Merge Lag & Large-Vocab Optimization (`feat/bpe-merge-perf` @ `795b2d2` -> `feat/bpe-largevocab-opt` @ `16363cd`, VPS local)
- **v1 (`795b2d2`) & v2 (`16363cd`) Audit Status:** Both **`APPROVED`** (`claude-sonnet-5-5` on VPS; v2 **`16363cd`** **0 Crit/High**, 1 non-blocking Medium note `M1` on copy-on-expose `.ranks` getter permanently falling back to `BPE.merge`, 4 Low; **94 passed in 4.77s**; [PR Draft #8](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/08-bpe-merge-perf.md) -> superseded by [PR Draft #24](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/24-bpe-largevocab-opt.md)).
- **v2 Independent Parity, Mutation & Speedup Verification (`16363cd`):**
  - `TOTAL BAD 0` across 16 table configurations (5k/20k/50k dense bytes/ASCII/multi-tier, cascading chains; `_merge_dense` invoked 384 times), `400` fuzz tables / `1,200` encodes with `0` mismatches, and `23/23` mutation & 4-thread concurrency checks passing.
  - Interleaved best-of-5 CPU benchmarks faster than BOTH `7f6c319` (`1.74–4.46x`) and `795b2d2` (`1.23–4.25x`) across all 9 dense 5k/20k/50k cases (`dense-allbytes-5k rand-bytes`: `41.5 -> 14.9 ms` `2.78x` vs `7f6c319` / `4.25x` vs `795b2d2`; `dense-allbytes-20k python-src`: `217.2 -> 51.9 ms` `4.18x` / `2.52x`; `dense-allbytes-50k python-src`: `530.1 -> 118.8 ms` `4.46x` / `1.23x`; directional under shared host load), while `94` tests pass in `4.03s` on clean run with `10.45–13.32x` speedup on Python + indentation vocab.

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
- **Gated DeltaNet & CMS Blocks (`feat/gdn-cms-block`, remediated commit `62e0a46`):** **`APPROVED`** (`VPS-REAUDIT2-CODEX-GDN-CMS`; **0 Critical / 0 High / 0 Medium / 0 Low**; **107 passed in 2.44s** on VPS CPU & `4.01s` on Host R WSL1; `18/18` direct `Block.restore` / `Model.restore` / `checkpoint.load` non-finite rejections atomic; [PR Draft #21](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/21-gdn-cms-block.md)).
- **BPE Large-Vocab & Mutation-Safe Index (`feat/bpe-largevocab-opt`, commit `16363cd`, VPS local):** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High**, 1 non-blocking Med `M1`, 4 Low; **94 passed in 4.77s**; [PR Draft #24](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/24-bpe-largevocab-opt.md)). `TOTAL BAD 0` across 16 table configs + `400` fuzz tables / `1,200` encodes; `23/23` mutation & 4-thread checks passed; faster than `7f6c319` (`1.74–4.46x`) and `795b2d2` (`1.23–4.25x`) across all 9 dense 5k–50k cases.

## Wave 4–10 Breakthroughs & Honest Experimental Diagnostics

### BREAKTHROUGH — Meta-Unrolled Titans Tier-2 Episodic Memory (`feat/titans-episodic-meta` @ `9ca1ced` -> `feat/meta-titans-3tier-sleep` @ `a21212e`)
- **v1 Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High**, 2 Med caveats on seed variance & slow-param checkpoint finiteness, 6 Low; **106 passed in 29.92s**; `0` shared entities/wrapper pairs over `3,000` episodes/split, `slow params unchanged: True`; [PR Draft #22](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/22-titans-episodic-meta.md)). (`feat/checkpoint-finite-all` `c0e8404` **`APPROVED`** closes M2.)
- **3-Seed Frozen-Slow-Weight Recall (`seeds=[11, 22, 33]`, 1,024 episodes/seed/span, `dim=32`, 4-choice chance = `25%`):**

| Frozen Eval Arm | 0 tok | 8 tok (1x) | 32 tok (4x) |
|---|---:|---:|---:|
| `tmt0` recurrent | `25.91 +/- 0.72%` | `25.98 +/- 0.59%` | `25.78 +/- 1.57%` |
| Standard Titans `live M` | `24.71 +/- 1.63%` | `24.02 +/- 1.90%` | `24.41 +/- 1.53%` |
| Meta Titans `live M` (`9ca1ced`) | **`80.76 +/- 24.38%`** | **`78.39 +/- 25.74%`** | **`77.41 +/- 26.33%`** *(94.24%, 90.92%, 47.07%)* |
| Meta Titans `reset M` (`9ca1ced`) | `32.81 +/- 4.34%` | `23.63 +/- 2.56%` | `23.70 +/- 2.79%` |
| **Meta Titans `live - reset` gap** | **`+47.95 +/- 20.23 pp`** | **`+54.75 +/- 27.76 pp`** | **`+53.71 +/- 28.26 pp`** *(vs Standard `+0.52 pp`)* |
| **Wave 6 Global Grad Clip `1.0` (`a21212e`)** | — | — | **`85.16 +/- 15.34%`** *(94.92%, 93.07%, 67.48%; reset `23.86%`)* |

- **Wave 6 Tier-2 `M` -> Tier-3 Sleep Transfer (`feat/meta-titans-3tier-sleep`, `a21212e`):** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High**, 4 Med framing/squash-history notes, 5 Low; **115 passed in 41.23s**; [PR Draft #29](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/29-meta-titans-3tier-sleep.md)). Using `python -m tmt titans-consolidate` (`64` slow updates, `32` queries/update, morning probes reset `M=0` & disable Titans):
  - `Wake-only (reset M=0)`: `27.60 +/- 7.05%` new / `57.29 +/- 23.19%` prior (`Wake live M`: `68.23%` new, `+40.63 pp` over reset).
  - `Unrestricted Sleep KL (live M -> M=0)`: `61.46 +/- 16.85%` new / `41.67 +/- 9.16%` prior; `Sleep KL + Prior Replay Anchor`: `66.15 +/- 24.82%` new / `57.29 +/- 26.21%` prior (`CE Replay`: `97.92% / 100.00%`).
  - **Scoped Entity-Embedding Sleep KL + Clip `1.0`:** **`62.50 +/- 15.39%` new (`+38.54 +/- 17.77 pp` over reset)** with **exact `0.0` prior-logit drift** across all 3 seeds (assumes disjoint entity IDs & untied encoder/decoder).

### Jack's Distraction Curve & Dual-Gated Wake+Sleep (`5930b57` -> `0050d2c` -> `44f2c3e` -> `14bfdaa`)
- **v1 (`5930b57`) & v2 (`0050d2c`) Audit Status:** v1 **`APPROVED`** ([PR Draft #18](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/18-jack-distraction-benchmark.md)); v2 `feat/jack-distraction-sleep-eval` @ **`0050d2c`** **`APPROVED`** via `VPS-REAUDIT-CLAUDE-JACK-SLEEP` (`89 passed in 312.22s`, **`0` Crit / `0` High / `0` Med** / `5` Low, [PR Draft #36](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/36-jack-distraction-sleep-eval.md)): verified adversarial stress (`R5` `6,071/6,071` familiar chatter & `0/409` novel fact; seed 11 `2,029/2,029`, `0/131`), `R5-Matched` (`521/525/547` rev records vs `R4`: unchanged `87.50% -> 95.83%` [`+8.33 ± 13.01`], rev `52.08% -> 37.50%` [`-14.58 ± 13.01`]), and closed `H1`/`M2`/`M3`/`L5`.
- **Wave 6 `R5`, Wave 8 `R7`, & Wave 14 Remediation (`44f2c3e`, fast-forwarded on `origin/feat/jack-distraction-wake-gate`, **`APPROVED WITH RESERVATIONS`** via `VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE-FINAL` -> [PR Draft #46](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/46-jack-distraction-wake-gate.md)):** (`96 passed in 282.99s`, `0` Crit / `0` High, `L1–L4` closed incl. real-`Model` `test_paired_wake_gradients_match_independent_model_runs` `max_dev == 0.0`, `M1` partly closed via explicit cross-platform disclosures in `commands.md` + `docs/distraction-wake-gate-eval.md`, docs-only reservations `R-1..R-3`). Verifies frozen prompt-surprisal wake gate `R7` (`~1.067` nats/token seed 11; `720` rev / `0` chatter; `25,920` steps/seed) & matched control `R7_ungated_backfill` (`95.31% / 71.88% / 6.25% / 0.9200` vs `100.00% / 81.25% / 100.00% / 0.1801` Matched `44,55` WSL1; up to `15 pp` single-seed R5 & `7.29 pp` cohort / `0.044` IFR cross-platform variance).
- **Wave 10 `R8 Adversarial Importance Gate` (`14bfdaa`, freeze `466f89f`, **`APPROVED`** via Claude -> PR Draft #45; followed by `R-W12-CODEX-R9-UNIFIED-GATE` & `VPS-W14-CODEX-DISTRACTION-REAL-BPE`):** (`98 passed in 328s`, `0` Crit / `0` High / `3` Med `M1–M3` / `4` Low, [PR Draft #45](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/45-jack-adversarial-importance-gate.md)) Verified causal label-free `RecurrenceGate` (`2,072` imp / `79` chatter replay) & Hard `10x` `(44, 55, 66)` **`R8` `96.67%` unchanged / `66.67%` fam rev / `100.00%` novel fact / `98.98%` fam chatter rej / `98.58%` novel chatter rej / `0.9689` IFR** (`0.9118` CPU audit; `R7` `64.17% / 54.17% [58.33% CPU] / 0.00% / 0.00% / 100.00% / 0.7271`). **Upfront Regressions & Caveats (`M1–M3`):** Standard Held-Out `10x` chatter rej fell to **`41.60%`** (`41.62%` CPU, `0.3011` IFR [`0.233` CPU] vs `R7` `100%` / `1.0271`, `41.67%` fam rev), Hard Held-Out `5x` fam rev fell to **`29.17%`** (novel `95.83%` CPU), Hard Dev `10x` novel was **`91.67%`** / `0.8125` IFR, Standard seeds `44/55` reused, per-seed Hard `10x` IFR spans `0.56–1.27`.

| Arm / Condition (`10x` Distraction) | Unchanged (%) | Revised (%) | Distraction Seen (%) | Importance-Filtering Ratio | Notes |
|---|---:|---:|---:|---:|---|
| `R0` (Frozen, dev `11..33`) | `84.38 +/- 11.27` | `0.00` | `6.25` | `1.0000` | Zero adaptation |
| `FormatControl` (dev `11..33`) | `2.08 +/- 3.61` | `0.00` | `6.25` | `0.1885` | Control floor |
| `R1` (Online, dev `11..33`) | `28.13 +/- 16.24` | `100.00` | `100.00` | `0.0309` | Severe forgetting |
| `R2` (1:1 Replay, dev `11..33`) | **`100.00 +/- 0.00`** | `68.75 +/- 6.25` | `100.00` | `0.2456` | Strong unchanged recall |
| `R5` (`Gated Sleep KL`, dev sep) | `97.92` | **`83.33`** | `100.00` | `0.3213` | Ungated wake learned chatter |
| `R5` (`Gated Sleep KL`, dev matched) | `90.62` | `66.67` | `93.75` | `0.2950` | Matched-syntax `R5` |
| **`R7` (`Dual-Gated Wake+Sleep`, dev `11..33`)** | **`100.00`** | `75.00` | **`8.33`** | **`1.1030`** | **Cuts seen chatter `100% -> 8.33%` (identical sep & matched)** |
| `R5` -> **`R7` (`10x`, held-out `44..55`, sep / matched)** | `96.88 / 93.75 -> `**`95.31`** | `75.00 -> 71.88` | `100.00 -> `**`6.25`** | `0.1938 / 0.2053 -> `**`0.9200`** | **Seen chatter cut `100% -> 6.25%` (`+4.5x` IFR)** |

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

### Multi-Session (4-Night) Continual Learning v1–v3 (`ab5e16b` -> `ecd470b` -> `feat/multisession-recency-balanced` @ `98217f2`)
- **v1 Audit Status:** **`APPROVED`** (`gemini-4-hydrogen` on Host R; **0 Crit/High/Med**, 1 Low README host-snippet cleanup; **106 passed in 40.62s**; exact 64 updates/night; Night-2 stop/resume identical across all 60 evaluations; zero `FormatControl` leakage; [PR Draft #15](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/15-multisession-sleep-cl.md)).
- **v2 & v3 Recency-Balanced 50/50 Matrix (`98217f2`):** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High/Med**, 4 Low framing caveats; **127 passed in 93.90s**; [PR Draft #25](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/25-multisession-recency-balanced.md)). Under fixed `64` updates/night (`132` arm-nights across `seeds=[11, 22, 33]`, `0` held-out leaks; `--through-night 2` -> `--resume` bit-identical across `33` checkpoints / `1,044` tensors; `N4` split `11/11/10/32` across `S1..S4`):

| Arm (`N4`, `seeds=[11, 22, 33]`) | S1 / S2 / S3 / S4 (%) | S1–S3 Mean (%) | All-4 Mean (%) | Punctuation (%) |
|---|---|---:|---:|---:|
| Online | `14.58 / 47.92 / 83.33 / 95.83` | `48.61` | `60.42` | `99.92` |
| CE Replay (flat reservoir) | `62.50 / 62.50 / 62.50 / 68.75` | **`62.50`** | **`64.06`** | `99.99` |
| CE Replay (stratified 16/sess) | `54.17 / 58.33 / 68.75 / 35.42` | `60.42` | `54.17` | `99.97` |
| Origin Gated KL (stratified) | **`68.75`** `/ 62.50 / 56.25 / 45.83` | **`62.50`** | `58.33` | `99.60` |
| `ce_replay_recency_50_50` | `45.83 / 50.00 / 75.00 / 62.50` | `56.94` | `58.33` | `95.98` |
| **`sleep_origin_kl_recency_50_50`** | `45.83 / 52.08 / 72.92 / `**`70.83`** | `56.94` | `60.42` | `96.87` |
| `sleep_dual_anchor_kl_recency_50_50` | `56.25 / 45.83 / 72.92 / 64.58` | `58.33` | `59.90` | `96.27` |
| FormatControl (`S1` only) | `100.00 / 16.67 / 35.42 / 33.33` | `50.69` | `46.35` | `90.06` |

*(50/50 Origin-KL recovered `S4` plasticity `+25.00 pp` over stratified surprise-gated origin-KL while trading `-5.56 pp` on `S1–S3`.)*

### 3-Tier Learnability & Recurrence Gating v2 (`feat/three-tier-learnability-gate`, commit `1f253ad`)
- **Audit Status & Held-Out Verification:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **128 passed in 25.71s**, 0 Crit/High, 2 Med mechanism/seed-scope notes, 4 Low; **6 independent held-out seeds `44..99` verified** `0` rare chatter & `91.1% / 95.5%` fact promotion precision across `36/36` outcome checks; [PR Draft #23](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/23-three-tier-learnability-gate.md)).

| Wake Gate | Routine Write (Dev) | Rare Write (Dev / 6 Held-Out) | Fact Precision (Dev / 6 Held-Out) | Live − Reset M |
|---|---:|---:|---:|---:|
| Raw Surprise (`bf0060e`) | `29.86%` | `100.00%` | `35.64%` | `+64.58 pp` |
| Learnability Gain (`80/48`) | `8.33%` | **`0.00%` / `0.00%`** | `74.44%` / **`91.1%`** | `+58.33` / `+59.4 pp` |
| Recurrence + Surprise (`80/48`) | **`5.56%`** | **`0.00%` / `0.00%`** | **`80.95%` / `95.5%`** | — |

*(Note: `wake_min_gain` is non-binding here — rare-chatter filtering comes from `wake_max_post_loss=2.0`; Wave 7 `R-W7-CODEX-3TIER-HELD-OUT-SEEDS` tests soft promotion recovery.)*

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

### Scaled (`dim=128`, 2L) Matched-Param Architecture & CL Comparison (`feat/scaled-arch-cl-bench`, `308e5ba` -> `282222f` -> `0c21adc` -> `06b71d1`)
- **Audit & Remediation Status:** **`APPROVED`** at **`06b71d1`** via `R-REAUDIT3-CODEX-SCALED-ARCH` (**217 passed in 154.20s**, **`0` Crit / `0` High / `0` Med / `0` Low**, [PR Draft #37](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/37-scaled-arch-cl-bench.md)). Final re-audit verified `0c21adc..06b71d1` is AST- and byte-identical outside the `sleep_arm` docstring (`src/tmt/runtime/scaled_archs.py`), inline comment preserved, `0` control bytes, `0` PII hits across `52` tracked files. (Prior `282222f` closed M1/L1/L3: `Wake-to-Sleep (token-matched)` `256` updates / `4,096` opt tokens reaching `100%` unchanged & `87.5–89.6%` new vs `6.2–8.3%` updated, clamped Titans `reset-M=0` reference `0.602 +/- 0.149` BPB delta, `sleep_arm` non-finite loss guard.)

| Block | Trainable Params | LM tok/s | LM Wall (s) | Eval BPB | Notable CL / Speed Note |
|---|---:|---:|---:|---:|---|
| `tmt0` | `99,585` | **`6,182 +/- 174`** | `0.66 +/- 0.02` | `4.619 +/- 0.168` | Wake-to-Sleep `100% / 87.5–89.6%` new at `4,096` opt tok |
| `tmt1` | `100,353` | `5,331 +/- 145` | `0.77 +/- 0.02` | `4.635 +/- 0.174` | Input-gated trace |
| `gdn` | `100,101` | `4,134 +/- 94` | `0.99 +/- 0.02` | `4.944 +/- 0.351` | Gated DeltaNet |
| `cms` | `101,133` | `4,397 +/- 199` | `0.93 +/- 0.04` | `4.636 +/- 0.116` | Continuum Memory System |
| `titans` | `99,591` | `827 +/- 22` | `4.96 +/- 0.13` | **`4.521 +/- 0.110`** | Best Eval BPB; compiled chunk speedup in PR #26 |

### Buffer-Free Regularization, Decoupled EWC & LwF-Sleep Pareto (`1d9cf76` -> `ff012d9` -> `1371a3d`)
- **v1 Regularization Baselines (`feat/cl-regularization-baselines` @ `1d9cf76`, VPS local):** **`APPROVED`** (`claude-sonnet-5-5` re-audit on VPS; **0 Crit/High**, 1 minor Med stale λ grid in `src/tmt/commands.md:73`, 3 Low; **162 passed in 151.89s**, `0` hygiene hits across 27 files, seed-11 deterministic match; high-`λ` EWC sweep `λ=10k/30k/100k`, median Fisher diagonal `2.37e-12..2.20e-11` matrix / `5.93e-16..2.36e-14` scoped: `TMT0` Shift Matrix `0.583/1.000` (`10k`) -> `0.667/0.667` (`100k`); `TMT1` **`0.833/0.667`** (`100k`); `Scoped overlap` `0.458/1.000` (`100k`); [PR Draft #32](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/32-cl-regularization-baselines.md)).
- **v2 Decoupled EWC & Buffer-Free LwF-Sleep (`ff012d9`):** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High**, 2 Med trade-off/λ-grid framing notes, 4 Low; **115 passed in 32.28s**; 5 seeds `11..55` reproduced exactly: `Plain LwF 70%/65%`, `Buffer-Free LwF-Sleep 50%/80%`, `Sleep Uniform KL 72.5%/66.25%`, `Coupled EWC 52.5%/92.5%`, `Decoupled EWC 45%/100%`, `SGD-EWC 85%/53.75%`; [PR Draft #27](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/27-buffer-free-lwf-ewc-sleep.md)).
- **Wave 9 Held-Out Buffer-Free & 10%-Buffer Hybrid Pareto (`feat/lwf-sleep-pareto` @ `1371a3d`, freeze `e1a2925`):** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High**, 3 Med framing/repro notes, 3 Low; **126 passed in 66.35s**; dev-tuned `beta_anchor=4.0, T=0.5` on `11..33`, zero prior-buffer reads on buffer-free arms, exact `6,312 B` `10%` cap, `64` slow updates/night, zero wrapper leakage, independent primitive rebuild & all 5 held-out seeds `44..88` matched to the digit; [PR Draft #31](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/31-lwf-sleep-pareto.md)). Audit notes: at `n=5`, Hybrid vs Full Sleep KL prior diff is within noise (`mean = 0`, SD `14–20` pp) and untuned `Plain LwF` leads both (`77.50/68.75` vs `75.00/67.50`); at `N4`, `Online` (`70.83/100.00`) & `Rolling Plain LwF` (`68.23/100.00`) lead buffered arms; `Hybrid N3` drift shifts slightly across backends (`64.583->65.278` / `58.333->54.167`) while held-out & `N1/N2/N4` match exactly:

| Held-Out (`44..88`) Arm | Prior Buffer (B) | Anchor (B) | Prior Mean +/- SD (%) | New Mean +/- SD (%) | Format (%) | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `Online` | `0` | `0` | `21.250 +/- 17.455` | `100.000 +/- 0.000` | `99.950` | `0.130` |
| **`Plain LwF` (`0%` buffer)** | `0` | `26,420` | **`77.500 +/- 5.590`** | **`68.750 +/- 6.250`** | `99.856` | `0.382` |
| `Tuned Buffer-Free LwF-Sleep` | `0` | `26,420` | `75.000 +/- 8.839` | `52.500 +/- 10.458` | `99.606` | `0.517` |
| `10%-Buffer Raw-Only Sleep KL` | `6,312` | `0` | `42.500 +/- 12.022` | `85.000 +/- 5.590` | `99.454` | `0.546` |
| `10%-Buffer CE Replay` | `6,312` | `0` | `31.250 +/- 9.882` | `90.000 +/- 9.479` | `99.848` | `0.346` |
| **`10%-Buffer Hybrid LwF-Sleep`** | `6,312` | `26,420` | **`75.000 +/- 17.678`** | **`67.500 +/- 14.252`** | `99.772` | `0.624` |
| `Full Sleep Uniform KL (100%)` | `67,328` | `0` | `75.000 +/- 19.764` | `61.250 +/- 16.771` | `99.908` | `0.551` |
| `FormatControl` | `67,328` | `0` | `100.000 +/- 0.000` | `30.000 +/- 8.149` | `99.930` | `0.554` |

*(4-Night Dev Probe `N4`: `Rolling Plain LwF` **`68.23% prior / 100.00% new`**, `10% Hybrid` `64.58% / 91.67%` with `100.00%` S1-origin & `41.67%` first-new-scope, `Tuned Buffer-Free Sleep` `65.10% / 81.25%`, `Full Sleep KL` `63.54% / 72.92%` -> Wave 10 `R-W10-CODEX-ROLLING-LWF-LONGER` stress-tests 8 nights + revisions!)*

### Compiled Chunked Titans Throughput (`feat/titans-chunked-compiled`, commit `5453297`)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High/Med**, 3 Low notes; **163 passed in 79.60s**; `6,927` episodic & `2,619` online/frozen comparison keys `WORST 9.54e-7 <= 1e-6`, `9ca1ced` checkpoint forward/reverse compatibility, `12/12` guard probes byte-identical; `1.50–1.78x` online/step & `1.12–1.66x` forward/meta speedups; keeps exact `77.41%` / `+53.71 pp` 32-tok recall while cutting benchmark time `27.9s -> 18.3s`; [PR Draft #26](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/26-titans-chunked-compiled.md)).

### 4-Night Clipped Meta-Titans Tier-2 `M` -> Tier-3 Sleep (`feat/meta-titans-multisession`, commit `9ed8bc6`)
- **Audit Status & Verification:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High**, 1 Med M1 platform float note across 33 Anchor/Online N3–N4 cells while 275/308 & Scoped/CE match exact, 4 Low `L1` oracle scope / `n=3`; **119 passed in 111.72s**; [PR Draft #33](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/33-meta-titans-multisession.md); Wave 11 `VPS-W11-CODEX-SELF-LOCALIZED-SLEEP` closes `L1` with label-free localization). Fixed `64` slow updates/night across `seeds=[11, 22, 33]` (`0` wake-only), `112/112` morning probes start fresh with `fast=False`, `M=0`, zero wrapper leakage (`9,216` pretrain episodes/seed), Night-2 & Night-4 CLI `--resume` byte-identical (`sha256` match across all `714` tensors in `14` checkpoints). **Scoped Entity-Embedding Sleep KL** reached **`87.50%` (disjoint) / `82.74%` (shared)** at `N4`, lifted S3 revised values `12.50% -> `**`58.33 +/- 7.22%`** (`+45.83 pp`, beating CE Replay's `36.46%` on revisions), and kept **exact `0.0` untouched prior logit drift** across nights `2–4` (`CE Replay` led overall latest-value at `96.74% / 88.54%`).

| Arm (`M=0` morning probes) | N1 (Disjoint / Shared) | N2 | N3 | N4 (Disjoint / Shared) | Notes |
|---|---:|---:|---:|---:|---|
| `Wake-only (M=0)` | `18.75 / 18.75` | `19.79 / 19.79` | `20.14 / 22.50` | `22.40 / 24.40` | `0` slow updates |
| `Online slow update` | `100.00 / 100.00` | `91.93 / 91.93` | `84.20 / 57.92` | `76.69 / 58.78` | Shared forgetting |
| `CE Replay` | `100.00 / 100.00` | `96.88 / 96.88` | `93.40 / 85.42` | **`96.74 / 88.54`** | Latest-value leader; S3 revisions `36.46%` |
| `Unrestricted Sleep KL` | `59.38 / 59.38` | `57.81 / 57.81` | `58.68 / 53.75` | `53.78 / 50.45` | Global logit drift |
| `Sleep KL + Prior Replay Anchor` | `59.38 / 59.38` | `65.10 / 65.10` | `61.81 / 61.67` | `61.98 / 57.44` | Anchored global KL |
| **`Scoped Entity-Embedding Sleep KL`** | `85.42 / 85.42` | `83.33 / 83.33` | `84.72 / 77.50` | **`87.50 / 82.74`** | **`0.0` untouched prior drift; `58.33%` S3 rev** |
| `FormatControl` | `21.88 / 21.88` | `62.76 / 62.76` | `49.48 / 35.00` | `43.62 / 31.55` | Prior/format only |

### 3-Tier True 5-Seed Held-Out Validation (`feat/three-tier-heldout-validation`, commit `091ac29`)
- **Audit Status:** **`APPROVED`** (`gemini-4-hydrogen` on Host R; **0 Crit/High/Med**, 1 Low; **135 passed in 44.28s**; verified dev freeze `f5a3b1b`, strictly label-free gating, exact `128` slow updates, and all 5 held-out seeds `44..88`; [PR Draft #30](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/30-three-tier-heldout-validation.md)).

| Split | Arm | Prior/Wake Steps | Final Wake (`M=0`) | Final Prior | Fact Writes | Rare Writes | Fact Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| Dev (`11..33`) | `Learnability Gain` | `80 / 48` | `54.17%` | `87.50%` | `32.29% (31/96)` | `0/48` | `74.44%` |
| Dev (`11..33`) | `Recurrence+Surprise` | `80 / 48` | `43.75%` | `91.67%` | `35.42% (34/96)` | `0/48` | `80.95%` |
| Dev (`11..33`) | `Two-Stage Recovery` | `94 / 34` | `68.75%` | `85.42%` | `69.79% (67/96)` | `0/48` | `93.05%` |
| Test (`44..88`) | `Learnability Gain` | `80 / 48` | **`71.25%`** | `80.00%` | `44.38% (71/160)` | **`0/80`** | `92.22%` |
| Test (`44..88`) | `Recurrence+Surprise` | `80 / 48` | `68.75%` | `76.25%` | `31.25% (50/160)` | **`0/80`** | `94.55%` |
| Test (`44..88`) | `Two-Stage Recovery` | `94 / 34` | `61.25%` | **`85.00%`** | **`76.25% (122/160)`** | **`0/80`** | **`98.46%`** |

### All-Tensor Checkpoint Finiteness (`feat/checkpoint-finite-all`, commit `c0e8404`, VPS local)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High/Med**, 3 Low; **214 passed in 32.51s**; `774/774` poison checks across `29` `titans` + `11` `tmt0` tensors × `NaN`/`+Inf`/`-Inf` on `save`/`load`/multi-layer `Model.restore` rejected atomically + portable `README.md` cleanup; [PR Draft #28](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/28-checkpoint-finite-all.md)).

### 3-Tier Pareto Recovery: Balanced CE Splits & Prior-Anchor KL (`feat/three-tier-pareto-recovery`, commit `fdfdf6c`, freeze `26c5560`)
- **Audit Status & Verification:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit / 0 High**, 2 Med dedup/prior-source confound & `n=7` noise `0.89 pp` on `72/56`, 2 Low seed overlap `44..88` & 3-seed dev variance while fresh seeds `99, 111` confirm identical tradeoff; **148 passed in 55.08s**; rotated-label gating invariance, `128` updates × `60` runs, bit-equal teachers, `0` cell mismatches; [PR Draft #34](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/34-three-tier-pareto-recovery.md)). Shared label-free Two-Stage Recovery gating: Dev `69.79 ± 4.77%` (`67/96`) fact / `0/48` rare / `93.05%` prec; Held-out (`44..111`): **`75.00 ± 4.77%` (`168/224`)** / **`0/112` rare** / **`96.61%` prec**; Wave 11 `VPS-W11-CODEX-3TIER-JOINT-LWF` running:

| Arm (`prior/wake` slow updates) | Dev Prior (%) | Dev Wake (`M=0`, %) | Held-Out (`44..111`) Prior (%) | Held-Out Wake (`M=0`, %) |
|---|---:|---:|---:|---:|
| `Recovery 94/34` (baseline) | `85.42 +/- 9.55` | `68.75 +/- 16.54` | `83.93 +/- 13.91` | `61.61 +/- 16.31` |
| `CE 80/48` | `87.50 +/- 12.50` | `68.75 +/- 22.53` | `78.57 +/- 13.43` | `70.54 +/- 12.35` |
| `CE 76/52` | `75.00 +/- 12.50` | `70.83 +/- 7.22` | `68.75 +/- 9.55` | `81.25 +/- 9.55` |
| `CE 72/56` | `70.83 +/- 7.22` | **`79.17 +/- 7.22`** | `65.18 +/- 7.09` | **`85.71 +/- 8.63`** |
| **`Anchor KL 94/34`** | **`89.58 +/- 13.01`** | `54.17 +/- 28.87` | **`93.75 +/- 9.55`** | `51.79 +/- 13.36` |
| `Anchor KL 72/56` | `79.17 +/- 7.22` | `64.58 +/- 9.55` | `64.29 +/- 11.25` | `84.82 +/- 12.94` |

### 8-Night Sequential & Conflicting-Revision LwF Stress (`feat/rolling-lwf-8night-stress`, `9a2334a`, **`APPROVED`** via Claude)
- **Held-Out `(44..88)` Findings (`153 passed in 164.08s`, `64` slow updates/night, `0` Crit / `0` High / `1` Med / `0` Low, [PR Draft #42](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/42-rolling-lwf-8night-stress.md)):** **`Rolling Plain LwF` (`0 B` prior buffer + `26,420 B` anchor) broke at `N5–N6` when `S1/S2` facts were revised in `S5/S6`** (`55.25%` overall at `N6` vs `91.04%` disjoint), with `S3/S4` unchanged recall dropping to `32.50% / 37.50%` at `N8` (`65.71%` rev-track vs `91.56%` disjoint; `8/78` reverted; `90.00%` latest). **`Dual-Anchor Plain LwF`** led regularized arms on the `N8` revision track (**`73.75%`** overall, `78.75%` latest, `87.50%` disjoint), while `Online` scored `77.86% / 96.25%` and `Full CE / Sleep KL` reverted `61.25%` to obsolete answers. Audit `M1`: cross-backend CPU numerics differed `1–5 pp` on `61/208` N8 cells (`Rolling` disjoint `92.34%`, rev `65.89%`; `Full Sleep KL` obsolete `63.75%`) while `N5/N6` trough and every qualitative finding reproduced cleanly across all `1,144` checks/seed and bit-equal `N4->N8` resume.

| Held-Out (`44..88`) Arm | `N8` Disjoint (%) | `N8` Rev-Track (%) | Revised Latest (%) | Obsolete (%) |
|---|---:|---:|---:|---:|
| `Online` | **`97.66`** | **`77.86`** | **`96.25`** | **`3.75`** |
| **`Rolling Plain LwF` (`0%` buf)** | `91.56` | `65.71` | `90.00` | `10.00` |
| `Origin-Anchored Plain LwF` (`0%` buf) | `75.63` | `68.93` | `68.75` | `31.25` |
| **`Dual-Anchor Plain LwF` (`0%` buf)** | `87.50` | **`73.75`** | `78.75` | `21.25` |
| `10%-Buffer Hybrid LwF-Sleep` | `70.00` | `63.21` | `63.75` | `36.25` |
| `Full CE Replay` / `Full Sleep Uniform KL` | `77.97` / `74.53` | `67.50` / `68.93` | `38.75` / `38.75` | `61.25` / `61.25` |
| `FormatControl` | `49.69` | `48.04` | `50.00` | `50.00` |

### 8-Night Conflict-Masked Selective LwF (`feat/selective-lwf-8night-revisions`, `d71bcd5`, freeze `57c6534`, **`APPROVED`** via Claude)
- **Held-Out `(44..88)` Findings (`176 passed in 313.81s`, `64` slow updates/night, `0` Crit / `0` High / `2` Med `M1` comparator / `M2` Hybrid S3 `32.50%` tradeoff / `4` Low, [PR Draft #44](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/44-selective-lwf-8night-revisions.md)):** Dev diagnosis showed `Rolling Plain`'s KL opposed observed fact targets on `85.42%` of `N6` revision updates. Conflict masking reduced collapse (`Selective Rolling` lifted `N6` `55.25 -> 63.75%`, `N8` `65.71 -> 76.79%`, `S3/S4` `32.50/37.50 -> 61.25/63.75%`, `97.97%` disjoint, `97.50%` latest, `2.50%` obsolete; seed-44 digit-exact in audit), **finishing `1.07 pp` behind `Online` (`77.86%`, leading `S3` `61.25 vs 45.00%` while trailing `S4` `63.75 vs 70.00%` & `Full CE Replay` `77.50/71.25%`)**; `Selective Hybrid` cut obsolete answers **`29/80` (`36.25%`) -> `6/80` (`7.50%`)** at lower `N8 S3` (`32.50%`) & `N6` (`55.00%`) -> Wave 13 `R-W13-CODEX-SELECTIVE-LWF-ONLINE-BEAT` & Wave 14 `VPS-W14-CODEX-16NIGHT-LWF-DRIFT`.

| Held-Out (`44..88`) Arm | `N8` Disjoint (%) | `N8` Rev-Track (%) | Revised Latest (%) | Obsolete (%) | `S3` / `S4` (%) |
|---|---:|---:|---:|---:|---:|
| `Online` | `97.66` | **`77.86`** | `96.25` | `3.75` | `45.00` / `70.00` |
| `Selective Rolling` (`0%` buf) | `97.97` | `76.79` | **`97.50`** | **`2.50`** | `61.25` / `63.75` |
| `Selective Dual` (`0%` buf) | **`98.75`** | `75.71` | `96.25` | `3.75` | `63.75` / `48.75` |
| `Selective Hybrid` (`10%` buf) | **`98.75`** | `73.93` | `92.50` | `7.50` | `32.50` / `60.00` |

### Compiled Chunked Titans + 4-Night Multi-Session (`feat/titans-compiled-3tier-multisession`, `a8ed2f3`, **`APPROVED`** via Grok)
- **5-Seed `(11..55)` & Honest Negative Findings (`182 passed in 81.00s`, `0` Crit / `0` High / `0` Med / `1` Low, [PR Draft #39](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/39-titans-compiled-3tier-multisession.md)):** Compiled 8-tok Titans matched within `<= 4.47e-8` (`<= 1e-6`; `N2 --resume` byte-identical `117,558 B` & `816/816` finite tensors, `M=0`, `0.0` untouched prior drift across `60/60` checks, `0/128` morning probe violations), **but was slower on 4-night CPU (`0.6601x` `70.76 -> 107.19s` and `0.6894x` `225.61 -> 327.25s`)**, and **`Scoped + Rolling-LwF` dropped `S3` revised accuracy (`45.00 +/- 16.77%` vs `55.00 +/- 11.18%` `Scoped KL`; `N4` disjoint `89.38%`, shared `83.57%` vs `82.14%`)** -> Wave 13 `R-W13-CODEX-TITANS-COMPILATION-PERF` fixing CPU compilation slowdown.

### Scaled `dim=128` 5-Seed Multi-Item Tracking, TBPTT (`K=8`) & Modular Adapter (`feat/modular-tbptt-cl-matrix`, `70fe692`, **`APPROVED`** via Gemini)
- **5-Seed `(11..55)` Results (`233 passed in 125.64s`, **`0` Crit / `0` High / `0` Med / `0` Low**, [PR Draft #38](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/38-modular-tbptt-cl-matrix.md)); `120` updates / `15,360` opt tokens probes; `16` / `4,096` shift):** **`Titans` reached `23.5%` on 16-byte delayed recall vs `TMT0` `14.2%`** (`4/5` seeds), `TMT0` led 6-byte (`52.7%`), `TBPTT(K=8)` led 2-item tracking (`50.6%`, `+1.41 pp`; finite-diff `rel_err 0.000112–0.002614`), `CMS` led 8-item (`15.5%` near `12.5%` chance); **`Modular Adapter` detach restored warmup with exact `0.0` forgetting in all 5 seeds** (`56.25%` attached updated = CE Replay; `25%` attached unchanged vs `100%` CE Replay) -> Wave 13 `R-W13-CODEX-MODULAR-ADAPTER-ROUTER` & `R-W13-CODEX-INTEGRATED-CL-MATRIX`.

### Scaled `dim=128` 5-Arch × 5-Seed LwF & Hybrid Matrix (`feat/scaled-lwf-arch-matrix`, `f324053`, VPS local, **`APPROVED`** via Claude)
- **Generalization Scope (`223 passed in 263.89s`, `16` updates / `4,096` opt targets + `1,024` wake targets, `0` Crit / `0` High / `2` Med / `5` Low, [PR Draft #35](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/35-scaled-lwf-arch-matrix.md)):** Outside `titans`, `Plain LwF` unchanged recall fell **`17.50–30.00 pp`** below `CE Replay` (`tmt0` Plain vs CE unch `-17.50 ± 17.34`); on `titans` (`+61.25 ± 8.15` updated vs CE Replay), `Titans Online` itself already held **`100%` unchanged / `72.50%` updated** vs `Plain LwF` `66.25%` (`M1`: replay suppressing updated recall on Titans rather than LwF beating Online). `56,100 B` Hybrid buffer is `9.9609%` of the `563,200 B` Sleep KL payload (`M2`: ~`55x` raw `CE Replay` `1,024 B`, ~`450x` including `398,340–404,532 B` anchor weights).

### Label-Free Self-Localized Tier-2->3 Meta-Titans Sleep (`feat/self-localized-titans-sleep`, `47083fa`, freeze `a635646`, VPS local, **`APPROVED`** via Claude)
- **Label-Free Oracle Match (`126 passed in 134.14s`, `120/120` held-out records `44..88` `0` mismatches vs oracle, `0` Crit / `0` High / `3` Med `DF=0`/`top_k=16`/fixed-pool caveats / `4` Low, [PR Draft #40](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/40-self-localized-titans-sleep.md)):** Closed Wave 8 L1 oracle scope (`9ed8bc6`) — all `3` label-free self-localized sleep arms achieved **`100%` localization precision & recall** (`16` rows/record) and **`0.0` untouched prior drift** across `120` held-out records (`80.31% / 73.21%` N4, `S3` revised `5.00% -> 42.50%`, obsolete `92.50% -> 52.50%`) -> Wave 13 `VPS-W13-CODEX-HARD-SELF-LOCALIZED` attacking `M1–M3`.

### 3-Tier Joint-Step LwF & Hybrid Sleep (`feat/three-tier-joint-lwf-pareto`, `c4ace72`, freeze `6a16674`, VPS local, **`APPROVED`** via Claude)
- **Held-Out Result (`168 passed in 79s`, `3,156 B` = `9.375%` of `33,664 B`, `0` Crit / `0` High / `0` Med / `4` Low, [PR Draft #41](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/41-three-tier-joint-lwf-pareto.md)):** Honest **1-night Pareto wall negative** across 7 held-out seeds (`Joint zero` `57.14 ± 13.71 / 85.71 ± 7.83`, `Joint hybrid` `41.96 ± 16.42 / 92.86 ± 7.59`, `Joint staged` `41.07 ± 15.67 / 91.07 ± 13.91`), while on **2-night held-out `(44, 55, 66)`**, `Joint hybrid` held **`0/48` Night-2 rare writes & `4.17% -> 100.00%` revised** (`83.33%` Night-1 unchanged vs `CE 72/56` `41.67%`, though `CE 72/56` also holds `0/48`, `100%` rev, `100%` Morning-2 prior vs hybrid `70.83%`) -> Wave 13 `VPS-W13-CODEX-3TIER-LWF-SCALED`.

### Deterministic Natural-Language Mini-TemporalWiki (`T0 -> T1 -> T2`) BPE Benchmark (`feat/temporal-wiki-bpe-bench`, `3279c83`, freeze `2969700`, VPS local, **`APPROVED`** via Claude)
- **Held-Out `(44..88)` `T2` Results (`130 passed in 70.60s`, `0` Crit / `0` High / `2` Med / `5` Low, [PR Draft #43](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/43-temporal-wiki-bpe-bench.md); `tmt0`, real `BPE` `270` merges / `vocab=527`, `15,516` T0 steps + `680` per update, `148,240 B` `10%` reservoir / `1,630,640 B` peak vs `1,482,400 B` full):** Audit `M1`/`M2` note `10%` reservoir excludes `680`-row transient wake buffer (`1.63 MB` peak) and `32.50%` `Online` revised is near the `25%` chance floor with negative obsolete margins -> Wave 13 `VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED` + `R-W12-CODEX-TEMPORAL-WIKI-ARCH-128`.

| Held-Out (`44..88`) Arm (`T2`, `tmt0`) | Dev Unch / Rev (%) | Held-Out Unch (%) | Held-Out Rev (%) | Notes |
|---|---:|---:|---:|---|
| `Online` | `41.67 / 33.33` | `48.75 +/- 16.18` | **`32.50 +/- 5.23`** | `49.38%` current > obsolete (`-0.0487` nats) |
| `Plain LwF` (`0%` buf) | `64.58 / 29.17` | `52.50 +/- 9.48` | `23.75 +/- 6.85` | Balanced 0-buffer |
| `Rolling Plain LwF` (`0%` buf) | `54.17 / 33.33` | `48.75 +/- 10.27` | `25.00 +/- 4.42` | — |
| `10%-Buffer Hybrid LwF-Sleep` | `60.42 / 14.58` | `52.50 +/- 5.59` | `23.75 +/- 8.15` | `148,240 B` reservoir (`1,630,640 B` peak) |
| **`Full Sleep Uniform KL`** | `77.08 / 2.08` | **`65.00 +/- 11.35`** | `15.00 +/- 9.48` | Matches shared T0 mean |
| `Sleep CE Replay` | `75.00 / 8.33` | `62.50 +/- 15.93` | `12.50 +/- 7.65` | — |
| `Decoupled EWC` | `79.17 / 10.42` | `60.00 +/- 5.59` | `8.75 +/- 3.42` | — |
| `FormatControl` | `81.25 / 4.17` | `73.75 +/- 11.18` | `7.50 +/- 5.23` | Prior-only control |

### Dim-128 Natural-Language BPE Mini-TemporalWiki 5-Arch + Modular Adapter (`feat/temporal-wiki-arch-dim128`, `6de0756 -> dd56c45`, freeze `d339dd8`, pushed on `origin`, **`APPROVED WITH RESERVATIONS`** via Claude -> [PR Draft #54](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/54-temporal-wiki-arch-dim128.md))
- **Held-Out Results (`239 passed in 109.49s` final Claude re-audit [`0` blockers; author run `173.58s`], `126` held-out trials across `6` configs x `7` arms, zero `src/test` edits vs freeze `d339dd8`, all `4` dev selection scores recomputed identically from committed `36`-row `swarm/TEMPORAL-WIKI-DIM128-DEV-RESULTS.jsonl`):**
  - **Honest negative:** Titans-only `Plain LwF` did **not** carry over (`8.3%` revised recall under both `Online` and `Plain LwF`; `<20%` across every Titans arm).
  - `Full Sleep` led unchanged recall on `5/6` configs while T1-gap means sit near-parity (`~0`) on `tmt0/tmt1/gdn/cms`, clearly favor obsolete T1 on `adapter`, and sit negative on `titans` (uniform prose baseline `8.4` bits/tok = `6.4` bits/byte; `Hybrid w=1, T=1` dev winner `47.36%` balanced; inert EWC at `100/1000`).

### Label-Free R9 Gate Unifying Standard, Hard Adversarial & Mixed Regimes (`feat/jack-r9-unified-gate`, `c302f0e -> d947863`, freeze `2860880`, pushed on `origin`, **`APPROVED WITH RESERVATIONS`** via Claude -> [PR Draft #53](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/53-jack-r9-unified-gate.md))
- **Held-Out Results (`105 passed in 192.35s` final Claude re-audit [`0` blockers, live `git archive 14bfdaa` golden trace verified; author run `289.79s`], `31` verified raw JSON hashes, `docs/distraction-unified-eval.md`):**
  - **Key scientific remediation (`d947863`, closing `H1` / `M1–M3` / `L1–L4`):** Proved that **`FirstToken` rule + pair recurrence matched `R9` (`prefix_threshold_nats`) identically on every held-out run** (`100%` Standard, `100%` Mixed distinct-wrapper cohort vs `prefix-off` `38.77% / 44.12%`). On **`Consistent Same-Wrapper Stress (10x)`**, `R9`, `FirstToken`, and `prefix-off` ALL dropped to **`38.77%` chatter rejection** and reproduced every fixed same-wrapper chatter answer on probes.
  - **Hard Adversarial & Regressions:** Hard rev recall jumped to **`91.67%` (`5x`) & `100.00%` (`10x`)** (vs R8 `29.17% / 66.67%`), while Hard `10x` IFR dropped **`0.9689 -> 0.7610`** (stable-answer NLL improved on all 3 seeds at `10x` but chatter-NLL-gap penalty outweighed it; Hard `5x` seed 66 fell to `55%` vs R8 `95%`) -> Wave 16 wrapper-agnostic content gate sprint `R-W16-CODEX-R10-CONTENT-GATE`.

### Adaptive Scale-Invariant Conflict-Masked LwF vs Online Across 8 Nights (`feat/selective-lwf-beat-online`, `9d0bbac`, freeze `7242998`, pushed on `origin`, **`APPROVED`** via Grok -> [PR Draft #49](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/49-selective-lwf-beat-online.md))
- **Held-Out `(44..88 + 99, 111, 122)` Results (`190 passed in 242.35s` on Host R WSL1 Grok audit [`0` Crit / `0` High / `0` Med / `0` Low affecting results], `docs/selective-lwf-beat-online.md`, `384` test arm-nights, `64` slow updates, `0` prior-buffer reads):**
  - **`Gradient Budget`:** **`99.41 +/- 1.66%`** disjoint & **`100.00 +/- 0.00%`** revised latest (`0.00 +/- 0.00%` obsolete across `128/128` probes).
  - **Honest negative:** Scored **`71.32 +/- 8.23%`** N8 rev overall (`-6.25 +/- 10.21 pp` vs `Online` `77.57 +/- 9.62%`, `-2.90 +/- 9.81 pp` vs `Selective Rolling` `74.22 +/- 6.16%`) driven by `S3/S4` (`47.66 +/- 25.65% / 50.78 +/- 36.36%`, `-15.62 +/- 43.81 pp` S4 loss vs `Online` `66.41 +/- 31.33%`).

### Label-Free Self-Routed Modular Adapter (`feat/modular-adapter-routing-cl`, `b981292`, freeze `c20b1c2`, pushed on `origin`, **`APPROVED WITH RESERVATIONS`** via Grok)
- **Held-Out Results (`239` tests passed in `148.19s` on Host R WSL1, `docs/modular-adapter-routing.md`):**
  - **`Self-Routed Adapter`:** **`100%`** unchanged recall across all `25/25` held-out evaluations and exact **`0.000`** detach BPB delta (`0` Crit/High, `1` Med noting 25/25 Self–Oracle agreement is protocol identity at `full_support=1` without multi-slot contention or off-keys -> closed next in `MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT`).

### Hard Shared-Vocab Variable-Count Self-Localized Sleep — **`APPROVED`** (`feat/self-localized-shared-vocab`, `35194ac -> e24bd33`, freeze `76a6343`, VPS local pending push/sync -> [PR Draft #47](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/47-self-localized-shared-vocab.md))
- **Breakthrough Closing Prior `M1–M3` (`134 passed in 193.20s` final Claude re-audit `VPS-REAUDIT-CLAUDE-HARD-SELF-LOCALIZED`, **`APPROVED`** with ALL `M-1..M-3` & `L-1..L-8` closed in docs-only `+152` diff `e24bd33`, `docs/self-localized-shared-vocab.md`):**
  - Matched nonzero `1.786%` query DF (`~7.14%` deduplicated / `~8.9%` summed context+query exposure disclosed in `e24bd33`), shuffled `8/12/16/20`-fact nights, disjoint dev `(11..33)` vs held-out `(44..88)` entity IDs & wrappers -> Wave 16 frontier follow-up `VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS` closing any-position queries, context+query DF parity, `top-1/3` energy comparator & strong `N4` recall (`>60%`).

| Held-Out (`44..88`) Arm | Precision (%) | Recall (%) | F1 (%) | Peak Prior Drift | Disjoint N4 (%) | Shared N4 (%) | S3 Rev / Obs (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Adaptive (x 0.75 dev winner)`** | **`97.56`** | **`95.94`** | **`96.48`** | **`0.087`** | `33.84` | `34.07` | `31.25 / 30.00` |
| `Fixed top-16` | `80.78` | `94.53` | `84.85` | `0.384` | — | — | — |
| `DF threshold` | `33.33` | `100.00` | `50.00` | `0.308` | — | — | — |
| `Unlocalized` | — | — | — | `62.617` | — | — | — |
| `Oracle` (skyline) | — | — | `100.00` | `0.000` | `33.30` | `33.69` | `31.88 / 28.75` |

### 3-Tier Scaled Capacity Pareto & Conflict-Masked Sleep — **`APPROVED`** (`feat/three-tier-capacity-pareto`, `572869b -> 865b518`, freeze `9724a11`, VPS local pending push/sync -> [PR Draft #52](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/52-three-tier-capacity-pareto.md))
- **Held-Out Results (`173 passed in 80.8s` final Claude re-audit [`0` findings remain; author run `87.60s`], `320` cells `0` diffs, zero code edits vs freeze `9724a11`, `docs/three-tier-capacity-pareto.md`, payloads `0 / 3,156 / 33,664 B`):**
  - **Honest 1-night Pareto negative:** `Dim-64 CE 94/34` `83.93% / 66.96%`; `Dim-64 full masked` `83.93% / 66.07%`; widening to `dim=128` reduced Night-1 admissions (`158 -> 132/224`); decoder-only sleep gave no 1-night gains.
  - **2-night stress `(44, 55, 66)` (overlapping 1-night seeds):** `Dim-64 full masked` hit **`100%`** M2 prior & **`100%`** M2 revised, `0/48` Night-2 rare writes, `50.00%` unchanged vs `Dim-12 CE 72/56` (`65.18 / 85.71%` 1-night; `62.50 -> 100%` prior, `91.67 -> 41.67%` unch, `16.67 -> 100%` rev, `0/48` N2 rare). Docs-only `865b518` closed `M1` (scope-blind `100/100/100/50%` ceiling) & `L1–L4` cleanly (`150%` 1-night scope-blind cap, `beta=2`, frozen CE options, `teacher_kl` step averaging).

### First Apple Silicon Metal GPU `dim=256` & `dim=128` 4L Matrix — **`APPROVED WITH RESERVATIONS`** (`feat/mlx-metal-dim256-cl-matrix`, `3080d8b`, pushed on `origin` -> [PR Draft #55](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/55-mlx-metal-dim256-cl-matrix.md))
- **Native Apple Silicon Metal GPU (`Device(gpu, 0)`, MLX `0.32.5`, **`253 passed in 523.06s (0:08:43)`** final Claude re-audit `R-REAUDIT-CLAUDE-MLX-DIM256` [`0` Crit / `0` High / `0` Med / `1` documented Low: squash `84cfb17..e50a855` onto noreply identity before public/upstream PR]; `docs/mlx-metal-dim256-cl-matrix.md`):**
  - 5 seeds `(11..55)`, 4 layers, matched parameters (`1.17%` `dim=128` / `0.45%` `dim=256` spread), exact `0.0` detach helper (`metal_matrix.py:163-178`). `R-W16-FIX-MLX-DIM256` fast-forward pushed `3080d8b` (`+89/-21` across 4 files, noreply identity, 84 table lines intact) closing all `M1–M3` & `L1–L6` findings.

| Architecture | 128 params | 256 params | 128 LM tok/s | 256 LM tok/s | 128 total wall s | 256 total wall s |
|---|---:|---:|---:|---:|---:|---:|
| `tmt0` | `263,169` | `921,345` | `28,241 +/- 3,261` | `18,089 +/- 4,644` | `1.95 +/- 0.37` | `2.51 +/- 0.46` |
| `tmt1` | `263,681` | `920,321` | `20,446 +/- 1,733` | `16,179 +/- 1,202` | `2.52 +/- 0.45` | `2.99 +/- 0.41` |
| `gdn` | `263,177` | `921,353` | `9,519 +/- 2,673` | `9,705 +/- 445` | `5.62 +/- 2.82` | `4.63 +/- 0.21` |
| `cms` | `263,193` | `921,369` | `9,964 +/- 4,048` | `10,397 +/- 1,464` | `4.63 +/- 1.32` | `4.23 +/- 0.27` |
| `titans` | `263,181` | `921,357` | `2,117 +/- 93` | `337 +/- 253` | `19.15 +/- 0.44` | `103.59 +/- 31.37` |
| `tmt0 + Modular Adapter` | `266,249` | `925,449` | `37,555 +/- 301` | `7,075 +/- 8,912` | `1.51 +/- 0.02` | `3.79 +/- 1.69` |

- **`dim=256` Highlighted Recall (Unch / New / Upd / Cond-Rev %):**
  - `tmt0`: `Online` `43.8 / 95.0 / 50.0 / 51.5` | `Selective LwF` `51.2 / 95.0 / 50.0 / 51.7` | `10%-Buffer Hybrid` `56.2 / 95.0 / 47.5 / 50.7`
  - `gdn`: `Online` `46.2 / 63.8 / 50.0 / 60.1` | `Selective LwF` `35.0 / 66.2 / 52.5 / 75.7` | `10%-Buffer Hybrid` `48.8 / 66.2 / 47.5 / 73.8`
  - `cms`: `Online` `48.8 / 53.8 / 51.2 / 68.7` | `10%-Buffer Hybrid` `56.2 / 60.0 / 53.8 / 70.5`
  - `titans`: `Online` `45.0 / 76.2 / 81.2 / 88.0` (`2.40 GB` peak MLX active) | `1:1 CE Replay` **`87.5 / 66.2 / 46.2 / 50.6`** | `10%-Buffer Hybrid` `61.2 / 66.2 / 70.0 / 79.5`

### Conflict-Masked Scoped Sleep & Active Conflict-Erase Titans — **`APPROVED`** (`feat/titans-conflict-erase-multisession`, `ec07144 -> f6d952c`, freeze `0bfb06d`, VPS local pending push/sync -> [PR Draft #51](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/51-titans-conflict-erase-multisession.md))
- **Held-Out `(44..88)` 4N & 8N Results (`194 passed in 104.55s` final Claude re-audit [ALL `M1–M3` & `L1–L4` closed, `1` non-blocking nit; author run `140.02s`], zero code edits vs freeze `0bfb06d`, `docs/titans-conflict-multisession.md`):**
  - **`80.00%`** (`SD = 31.37`) `S3` revised recall held through `N8` across **4 of 5 held-out seeds** (**`+37.50 pp`** over `42.50%` matched baselines, **`+25.00 / +35.00 pp`** vs `a8ed2f3`): `81.67%` N8 pooled rev (vs `42.50%` `Scoped KL`, `40.83%` `Scoped + Rolling-LwF`), `78.57%` N4 shared latest (vs `73.21%`), `81.73%` N8 shared latest, `82.34%` N8 disjoint latest.
  - Exact **`0.0`** untouched-prior logit drift across `210` checks, `64` slow updates across `240` arm-nights, `M=0` morning state. Discloses `beta=0` dev tie (mask-only vs active erasure tested in Wave 16 `R-W16-CODEX-TITANS-ERASE-ABLATION`), `seen_ids` curriculum proxy, and Seed 88 `25.00%` raw Wake teacher (`40.6%` masked, `42/64` rows masked).

### Unified Integrated CL Suite v2 (`feat/integrated-cl-suite-v2`, `9cb6018`, pushed on `origin`, **`APPROVED WITH RESERVATIONS`** via Claude -> [PR Draft #50](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/50-integrated-cl-suite-v2.md))
- **Held-Out Results (`258 passed in 147.83s` on Host R WSL1 Claude audit [`0` Crit / `0` High / `1` non-blocking Med / `7` Low], full default CLI re-run matched ALL `26` non-wall columns of ALL `27` rows identically [`323.2 s` fresh vs `227.28 s` doc], `docs/integrated-cl-suite-v2.md`; `9cb6018` fixed MLX frozen-recurrent memory double-counting):**
  - *(Upfront `M1` disclosure: `Online`/`LwF` make `2` epochs over the `64` shift documents vs `1:1 CE Replay`/`Uniform KL` making `1` epoch shift + `1` epoch prior under `16` updates / `2,048` targets.)*

| Architecture | Online (%) | 1:1 CE Replay (%) | Uniform KL (%) | Plain LwF (%) | Selective LwF (%) |
|---|---:|---:|---:|---:|---:|
| `TMT0` | **`88.8 +/- 10.3`** | `35.0 +/- 17.5` | `22.5 +/- 13.0` | `71.2 +/- 11.4` | **`82.5 +/- 16.2`** |
| `TMT1` | `83.8 +/- 13.0` | `32.5 +/- 19.0` | `16.2 +/- 15.7` | `75.0 +/- 7.7` | `81.2 +/- 12.5` |
| `GDN` | `65.0 +/- 16.3` | `46.2 +/- 8.4` | `31.2 +/- 13.3` | `41.2 +/- 14.4` | `51.2 +/- 17.9` |
| `CMS` | `70.0 +/- 5.2` | `33.8 +/- 13.7` | `23.8 +/- 8.1` | `50.0 +/- 0.0` | `61.2 +/- 14.3` |
| `Titans` | `16.2 +/- 5.6` | `0.0 +/- 0.0` | `0.0 +/- 0.0` | `10.0 +/- 9.5` | `12.5 +/- 9.9` |

- **`TMT0` Ablations:** `K=8 TBPTT` **`90.0 +/- 9.5%`**; attached adapter `17.5 +/- 19.0%` (exact `array_equal` detach restoration across `5/5` seeds).

### Bucketed Compiled Titans Fast Kernel Bench (`feat/titans-fast-kernel-bench`, `f999b2c`, pushed on `origin`, **`APPROVED`** via Grok -> [PR Draft #48](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/48-titans-fast-kernel-bench.md))
- **Host R WSL1 CPU Profiler (`187 passed in 98.88s` Grok audit [`0` Crit / `0` High / `0` Med / `0` Low], `docs/titans-fast-kernel-bench.md`):**
  - Fixed `{8, 16, 32, 64}` bucketed chunk compilation + batched Wake scoring reduced 4-night inference chunk calls **`2,048 -> 64`** (`2,045/3 -> 62/2`; `320/8 = 40` unique context rollouts), Wake replay **`5.48 s -> 0.99 s`** (**`5.53x`**), paired eager vs bucketed `62.99 s -> 47.69 s` (**`1.32x`**, `1.20x` vs legacy), **`1.07e-8`** max abs parity diff (`<= 1e-6`), and diagnosed MLX compile-cache bypass inside autodiff (`mlx/compile.cpp`). Historical `0.66–0.69x` slowdown did not reproduce (`<= 3.125 pp` `100/32` independent-run variance noted).

### Apple Silicon Metal `dim=256` 4L 8-Night Revision Matrix & Multi-Slot Adapter Router — **`APPROVED`** (`feat/mlx-metal-dim256-8night-rebased`, `6ffee15`, rebased freeze `a72c2df` mapped from `7519f31`, pushed on `origin` -> [PR Draft #59](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/59-mlx-metal-dim256-8night-rebased.md))
- **Native Apple Silicon Metal GPU (`Device(gpu, 0)`, `254 passed in 89.94s` Metal / **`263 passed in 708.43s (0:11:48)`** final Claude re-audit `R-REAUDIT-CLAUDE-MLX-DIM256-8NIGHT` [`0` Crit / `0` High / `0` Med / `0` Low]; author remediation `263 passed in 530.34s` Host R WSL1 CPU; `docs/mlx-metal-dim256-8night.md`, `16` optimizer updates & `4,096` CE targets/night on matrix; `1,664–2,304` active targets/night on multi-slot router; `44, 55` reused in 5-seed matrix; competing Metal benchmark in `824/831` matrix & `87/87` router samples; `H1/H2`, `M1–M3`, `L1–L5` closed while keeping `3080d8b` intact):**

| Night-8 Updated-Key Recall (Mean %) | `Online` | `Plain LwF` | `Selective LwF` | `Hybrid` | `1:1 Replay` |
|---|---:|---:|---:|---:|---:|
| `tmt0` | **`67.5`** | `58.8` | `63.8` | `56.2` | `25.0` |
| `tmt1` | **`78.8`** | `53.8` | `61.2` | `52.5` | `26.2` |
| `gdn` | **`73.8`** | `48.8` | `57.5` | `58.8` | `41.2` |
| `cms` | **`68.8`** | `56.2` | `65.0` | `67.5` | `32.5` |

- *(1:1 Replay retained more unchanged keys across architectures while Online led Night-8 updated recall across all 4.)*
- **Exact-Key-Table Multi-Slot Router (`30/30` runs at exact `0.0` detached & off/unseen-query logit diff; oracle receives identical gates as correctness control -> Wave 16 fuzzy/prototype router + `dim=512` launched in `MAC-W16-CODEX-MLX-DIM512-SCALE`):**
  - `Single slot`: **`60.0%`** N8 updated / `31.2%` N8 new | `K=2 routed`: **`62.5%`** / `38.8%` | `K=4 routed`: **`65.0%`** / `53.8%` | `Base + Selective LwF`: `63.8%` / `100.0%`

### Strong-T0 Diverse-Template TemporalWiki + Low-Peak Streaming Hybrid — **`APPROVED`** (`feat/temporal-wiki-strong-t0`, `c4827ea -> 8955da1`, freeze `4af70c4`, VPS local pending push/sync -> [PR Draft #56](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/56-temporal-wiki-strong-t0.md))
- **Held-Out `(44..88)` Results (**`132 passed in 189.45s (0:03:09)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0` [`0` new findings / `6/6` prior findings closed]; zero code edits vs freeze `4af70c4`, `docs/temporal-wiki-strong-t0.md`):**
  - **T0 & Disjoint Paraphrases (`24` templates):** `82.92%` unchanged & `83.75%` later-revised held-out accuracy (`2.629` unseen prose BPB; final val checkpoint `0.067` BPB above min).
  - **T2 Update & True Peak Memory (`reservoir + live wake + anchor`):** Both new arms beat the `25%` floor on all `5/5` seeds at T1 & T2: `Selective Rolling LwF` hit **`66.25%`** T2 revised (`15.62%` unchanged, `0 B` replay reservoir, `211,768 B` peak during refresh); **`Streaming Hybrid`** hit `58.75%` T2 revised (`25.00%` unchanged) at **`328,244 B`** (**`8.36%`** of `Full Sleep Uniform KL`'s `3,926,180 B` peak). Learned-prose `Δ BPB` stayed positive on every arm. Docs-only `8955da1` closed `M-a` (second-look seeds `44..88`), `M-b` (`<= 25%` stable retention floor & SD overlap vs `Online`), and `L-a..L-d` -> fresh-seed frontier `VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS`.

### 16-Night Double-Revision Horizon Stress of Selective LwF — **`APPROVED`** (`feat/selective-lwf-16night-horizon`, `4bab69a -> 563047b`, freeze `2bfe831`, VPS local pending push/sync -> [PR Draft #60](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/60-selective-lwf-16night-horizon.md))
- **Held-Out `(44..88)` `N16` Double-Revision Results (**`197 passed in 648.48s (0:10:48)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-16NIGHT-LWF` [`0` important / `0` minor findings]; prior clean audit `786.07s`; loaded-host remediation `563047b` `1554.95s`, `960` rows, `64` slow updates, `N8->N16` resume parity on `12/12` runs, `0` leakage, `docs/selective-lwf-16night.md` only vs freeze `2bfe831`):**

| N16 Double-Revision Arm | Accuracy % `[95% CI]` | Δ vs Online (pp) `[95% CI]` | Δ vs Full Sleep KL (pp) `[95% CI]` |
|---|---:|---:|---:|
| **`Selective Rolling`** | **`89.91 [85.33, 94.49]`** | `+5.36 [-4.14, 14.85]` | **`+26.07 [20.95, 31.19]`** |
| `Selective Dual` | `89.82 [82.03, 97.62]` | `+5.27 [-5.67, 16.20]` | `+25.98 [18.14, 33.83]` |
| `Selective Hybrid` | `85.71 [76.22, 95.21]` | `+1.16 [-15.29, 17.61]` | `+21.88 [12.83, 30.92]` |
| `Online` | `84.55 [74.98, 94.13]` | `0.00 [0.00, 0.00]` | `+20.71 [7.29, 34.14]` |
| `Rolling Plain LwF` | `73.84 [65.48, 82.20]` | `-10.71 [-24.76, 3.34]` | `+10.00 [2.39, 17.61]` |
| `Full Sleep Uniform KL` | `63.84 [59.15, 68.53]` | `-20.71 [-34.14, -7.29]` | `0.00 [0.00, 0.00]` |

- *(Audit `0` Crit/High, `2` Med `M1` `41/800` unexplained Seed-88 nondeterminism vs published `d71bcd5` where 16-night N8 matches local rerun / `M2` no detectable difference vs `Online` at `n=5`, `6` Low `L1–L6` -> docs fix `VPS-W16-FIX-16NIGHT-LWF` & 10-seed high-power frontier `VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER`.)*

### Natural-Language BPE Prose Distraction Gating — **`APPROVED`** (`feat/jack-distraction-bpe-prose`, `7e2a7e7 -> f990f07`, freeze `2fbb764`, VPS local pending push/sync -> [PR Draft #57](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/57-jack-distraction-bpe-prose.md))
- **Held-Out Results (**`102 passed in 336.11s (0:05:36)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-DISTRACTION-BPE` [`0` blocking / `0` reservations / `0` nits]; remediation author run `102 passed in 356.06s`; initial audit `389s`; `docs/distraction-bpe-prose.md` + `scripts/audit_distraction_bpe_prose.py` only with `src/tmt/` byte-identical to `2fbb764`):**
  - **Honest negative (routing vs recall gap & `0x` floor):** `R8` `10x` adversarial routing carried over to BPE prose (`81.67%` novel writes, `99.81% / 99.69%` chatter rej), yet novel recall was `25.00% -> 8.33%` (`6/24 -> 2/24` probes, equal to no-exposure `R7` `8.33%` control with `24` probes/cell over a `10.42–14.58%` `0x` unchanged floor; Standard BPE `~50%` rejection; `R7` `0%` novel & `100%` familiar adversarial chatter writes). `VPS-W16-FIX-DISTRACTION-BPE` closed `M1–M3` & `L4–L8` (rebuilt `12` corpora / `0` leaks / `12` SHA-256 matches / `8` `3+2+3` chatter qualifications via `scripts/audit_distraction_bpe_prose.py`; `L6/L7` deferred to `feat/jack-bpe-prose-strong-base`) -> staged PR Draft `#57`.

### Wave 16 Titans Unchanged-Repeat Detector & Active Beta>0 vs Mask-Only Ablation — **`APPROVED`** (`feat/titans-conflict-erase-ablation`, `86b02c0 -> 124f657`, freeze `d027727`, pushed on `origin`, final Claude re-audit `R-REAUDIT-CLAUDE-TITANS-ERASE-ABLATION` -> [PR Draft #64](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/64-titans-conflict-erase-ablation.md))
- **Host R WSL1 CPU (**`191 passed, 0 failed, 0 skipped in 44.23s`** final Claude re-audit [`0` Crit/High/Med, `1` Low info on gitignored `runs/wave16/*` JSONs, `6/6` prior findings `M-1/M-2` & `L-1..L-4` closed]; remediation run `227.46s`; initial audit `121.96s`; pre-freeze `96.01s`; `docs/titans-conflict-erase-ablation.md` only vs `d027727`):**
  - **Label-free Tier-2 mismatch detector (`M1`):** Held-out F1 **`97.5%`** (4N) / **`97.9%`** (8N: `97.9%` P / `97.9%` R) vs naive `Seen ID` **`66.7%`** F1 (`50.0%` P / `100.0%` R) under unchanged-repeat stress (dev `100.0%` F1).
  - **Matched 4-Arm `M=0` Morning Ablation (`M2`, `beta=1.0`, `latest / revised / unchanged-repeat %`):** Dev 8N `91.67/83.33/100` (`Scoped KL`), `93.06/91.67/100` (`Mask only`), `93.52/91.67/100` (`Erase+mask`), `93.06/91.67/100` (`Erase only`); Held-out `(44..88)` `20` revised facts (`5 pp = 1 fact`, 8N `+5 pp` deltas are single-fact/single-seed shifts `Seed 77` / `Seed 44`, SD `11.18 pp`, not statistically distinguishable, `88.06%` 8N latest tie, `0 pp` 4N mask-with-erase, `-8.33 / +8.33 pp` dev): `Scoped KL` `88.00 / 65.00 / 90.00` (4N) & `86.39 / 80.00 / 90.00` (8N); `Mask only` `88.50 / 70.00 / 90.00` & `88.06 / 85.00 / 90.00`; **`Erase + mask`** **`89.00 / 75.00 / 95.00`** & **`88.06 / 90.00 / 90.00`**; `Erase only` `88.50 / 75.00 / 95.00` & `87.22 / 85.00 / 90.00`. Direct-key-read Wake teacher (`M3`) raised Seed 88 Wake `38.28% -> 70.31%` (morning latest remained `50.00%–54.17%`).

### Wave 16 Apple Silicon Metal `dim=512` (`~3.4M`) Scaling Curve & Contextual Prototype Router — **`APPROVED WITH RESERVATIONS`** (`feat/mlx-metal-dim512-router-bpe`, `1883b55`, freeze `14f32ca`, pushed on `origin`, Claude audit `R-AUDIT-CLAUDE-MLX-DIM512`)
- **Apple Silicon Metal GPU (`Device(gpu, 0)`, `261 passed in 137.68s (0:02:17)` Metal / **`261 passed in 353.55s (0:05:53)`** Host R WSL1 CPU Claude audit [`0` Crit, `0` High, `3` Med `M1` 5 stacked `.local` ancestors & pre-`3080d8b` base / `M2` missing negative detach drift & `run_router` CPU tests / `M3` CLI commands, `4` Low `L1–L4`], 3 fresh unseen seeds `(99, 110, 121)`, `3.36M–3.44M` params [`2.44%` spread], `16` updates / `4,096` CE targets, `0.0` detach parity, `docs/mlx-metal-dim512-router.md`; competing Metal process in `206/214` matrix & `34/34` router samples):**
  - **`dim=512` Highlighted Recall (`Unch / New / Upd / Cond-Rev %`, CE tok/s, Peak MB):** `tmt0 Online 29.2/81.2/22.9/43.0` (`9,146`, `396.2 MB`), `Selective LwF 27.1/75.0/33.3/53.3`; `tmt1 Online 37.5/79.2/39.6/44.2`; `gdn Online 39.6/52.1/52.1/73.1` & `Selective LwF 35.4/35.4/50.0/56.6`; `cms Selective LwF 20.8/64.6/47.9/63.3`; `tmt0 + multi-slot Online 27.1/27.1/39.6/34.4` (`8,350`, `298.9 MB`).
  - **Lookup-Free Contextual Prototype Router (`K=2 / K=4`):** Seen/template precision **`95.8–100.0%`** (`96.9% / 95.8%` `Rave code`, `96.9% / 87.5%` `Read code`, `100% / 100%` `Save c0de` [75% acc], `96.7% / 97.8%` `Give code`), yet **honest OOD negative:** **`58.3%` (`7/12`, 4 distinct keys `w,x,y,z`) never-seen off-key false activation** (`K=2` `37.5/41.7/54.2%`, `K=4` `29.2/43.8/47.9%` Unch/New/Upd).

### BREAKTHROUGH — Lead-Stratified Micro-Replay TemporalWiki Pareto — **`APPROVED`** (`feat/temporal-wiki-retention-pareto`, `a87485f -> d7b2c1c`, freeze `0e39ec8`, VPS local pending push/sync -> [PR Draft #61](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/61-temporal-wiki-retention-pareto.md))
- **Fresh Unseen Seeds `(99, 110, 121, 132, 143)` (**`133 passed in 190.95s (0:03:11)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-PARETO` [`0` Crit/Med/Low, `6/6` prior findings closed]; docs-only remediation `d7b2c1c` `133 passed in 189.41s`; initial audit `211.10s`; zero `8`-byte & `4`-word overlap in `0.27s`, `docs/temporal-wiki-retention-pareto.md` only vs freeze `0e39ec8`):**
  - **`Lead-Stratified Micro-Replay` (format-informed upper bound):** Cleared all 3 held-out panel gates simultaneously at **`67.50%`** T2 unchanged, **`63.33%`** T2 revised, and **`30,024 B`** true peak (**`0.76%`** of `Full Sleep Uniform KL` `3,926,180 B` / **`~4.32x`** smaller than CE-only replay `~130 kB`; dev `64.93% / 64.93%`; vs `Online 17.71 / 63.33%`, `Selective Rolling LwF 18.54 / 61.04%` at `211,768 B`, `Streaming Hybrid 22.08 / 61.88%` at `328,244 B`, `Full Sleep Uniform KL 41.25 / 29.38%`, `Decoupled EWC 56.88 / 23.96%`). `4/5` individual seeds cleared both accuracy gates (Seed 110 `54.17%` rev), and unseen-prose BPB traded off highest at `5.345` (`0.240` SD; `2.971` learned) -> Wave 18 format-agnostic replay sprint `VPS-W18-CODEX-TEMPORAL-WIKI-FORMAT-AGNOSTIC`.

### BREAKTHROUGH — 10-Seed High-Power 16-Night Selective LwF — **`APPROVED`** (`feat/selective-lwf-16night-power`, `fa63545 -> 467a7a3`, freeze `fa48a20`, VPS local pending push/sync -> [PR Draft #67](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/67-selective-lwf-16night-power.md))
- **`10` Held-Out Seeds `(44..88, 99, 111, 122, 133, 144)` (`199 passed, 0 failed, 0 skipped in 749.01s (0:12:29)` final Claude re-audit `VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER` [`0` Crit/High/Med, `1` Low non-blocking wording nit at line 88 on Wave 16 vs Wave 14 Hybrid, `5/5` prior findings `M1–M2/L1–L3` closed, all `10/10` SHA-256 digests matched]; remediation `467a7a3` `1237.04s`; initial audit `704.63s`; original `1,497.71s`, `<= 1,172 B` retained, `64` slow updates across `1,280` arm-nights, `EPISODE_BYTES` deduped, `docs/selective-lwf-16night-power.md` only vs `fa48a20`):**
  - Statistically beat `Online` on 10-seed N16 Revision overall (`94.87%` vs `84.51%`, **`+10.36 [2.09, 18.62]`**) and Combined overall (`96.77%` vs `91.69%`, **`+5.08 [1.30, 8.87]`**), plus `+31.25 / +31.83 pp` vs `Full KL`; twice-revised latest jumped `116/160 -> 154/160` (`96.25%` vs `Online 72.50%`, `+23.75 [-1.08, 48.58]` CI crosses `0`). On `5` fresh seeds `(99..144)` alone (`94.55%` rev, `96.88%` comb, `97.50%` twice-rev), all 5-seed Wave 16 − Online CIs cross `0`; exact dev rank tie at `-0.08343597799477115` (`replay12-strong` vs `replay16-plastic`). Pinned `M1` Seed 88 `30/32 -> 32/32` to execution stack (`mx.stream(mx.cpu)`).

### BREAKTHROUGH — Zero-Reuse 10-Fresh-Seed 16-Night Selective LwF Separation — **`APPROVED`** (`feat/selective-lwf-16night-fresh10`, `a621afc`, freeze `a590dd7`, VPS local pending push/sync -> [PR Draft #72](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/72-selective-lwf-16night-fresh10.md))
- **VPS CPU (`205 passed, 0 failed, 0 skipped in 791.33s (0:13:11)` loaded VPS CPU Claude audit `VPS-AUDIT-CLAUDE-16NIGHT-FRESH10` [`0` Crit/High/Med, `2` Low non-blocking wording/label suggestions: narrow margin on `0.0478` / `+0.58 pp` lower bound, raw JSON label `Sleep Uniform KL (100%)`]; author run `1003.97s`, held-out CPU run `505.517s`, `10` globally unused fresh seeds `(155..254)`, `64` slow updates/night across `1,280` arm-nights, `1,028 B` N1 / `1,172 B` N2–N16 selective vs `67,328 B` Full Sleep Uniform KL, `5/5` SHA-256 digests & all `20` paired Holm contrasts reproduced, `docs/selective-lwf-16night-fresh10.md` +105 lines only vs freeze `a590dd7`):**
  - `replay12-strong` beat `Online` on **ALL 4** preregistered night-16 endpoints with zero seed reuse (`p <= 0.0478` Holm-Bonferroni): **Revision overall `+5.98 [+0.97, +11.00]` (`p=0.0478`)**, **Combined overall `+4.65 [+1.50, +7.80]` (`p=0.0349`)**, **Disjoint `+3.48 [+0.58, +6.38]` (`p=0.0478`)**, and **Twice-revised latest `+21.88 [+5.93, +37.82]` (`p=0.0380`)**. On twice-revised probes (`80` identities × 2 formats = `160`): `replay12-strong` **`159/160`**, `replay16-plastic` **`160/160`**, `Online` `124/160`, `Full Sleep Uniform KL` `37/160` (direct `replay12-strong` vs `replay16-plastic` Combined `+2.50 pp [+0.65, +4.35]`, raw `p=0.0135`, Holm `p=0.0541` unresolved -> Wave 21 32-night triple-revision `VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF`).

### Arbitrary-Position Self-Localization & Combined DF Parity — **`APPROVED`** (`feat/self-localized-any-position`, `05fa87f -> c9a4d84`, freeze `be424cd`, VPS local pending push/sync -> [PR Draft #63](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/63-self-localized-any-position.md))
- **Held-Out `(44..88)` Results (**`145 passed in 160.95s (0:02:40)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS` [`0` open, `5/5` prior findings closed]; docs-only remediation `c9a4d84` `145 passed in 151.22s`; initial audit `161.11s`; `43,008` pretrain docs/seed at exact `3,072` context + `768` query = `8.9286%` additive / `7.1429%` dedup DF, `docs/self-localized-any-position.md` only vs freeze `be424cd`):**
  - Permutation-invariant `start`/`middle`/`end` parity by construction (`Adaptive` **`63.04 +/- 9.92%`** Disjoint N4, **`61.82 +/- 8.98%`** Shared N4, `S3` **`12.50 -> 58.12 -> 53.12%`**, **`48.87%` F1** at `27.70` peak prior drift; `Fixed top-16` & `Top-1/3 Energy` matched/beat `Adaptive` at `65.00%` Disjoint N4; `Oracle 100% / 0.0 drift`) -> Wave 18 order-sensitive localization `VPS-W18-CODEX-ORDER-SENSITIVE-SELF-LOCALIZE`.

### BREAKTHROUGH — Contrastive OOD Multi-Slot Router & Active-Slot Gradient Norm — **`APPROVED WITH RESERVATIONS`** (`feat/mlx-metal-ood-router-bpe`, `6cf58b0 -> 6846c3a`, freeze `8752320`, pushed on `origin` -> [PR Draft #65](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/65-mlx-metal-ood-router-bpe.md))
- **Native Apple Silicon Metal GPU (`Device(gpu, 0)`, `267 passed` Metal / **`266 passed, 3 skipped [Metal], 0 failed in 178.04s`** final Claude re-audit `R-REAUDIT-CLAUDE-MLX-OOD-ROUTER` [`0` Crit/High/Med, `1` Low wording nit on sibling commits `7519f31, 30b1762`; all `8/8` findings `H1/M2-M4/L5-L8` closed; remediation `300.24s`; initial audit `264 passed, 3 skipped in 748.35s`]; fresh seeds `(132, 143, 154)`, `0/24` competing Metal benchmark, `docs/mlx-metal-ood-router.md` + `test/runtime/test_metal_ood.py` only vs `src/` freeze `8752320`):**
  - Solved `{w,x,y,z}` OOD rejection across all `(dim=256/512 x K=2/4)` configs: **`0/12` off-key activations**, **`100%` in-slot precision**, **`>= 96.9%`** mean routing accuracy (min `30/32 = 93.75%`), and `24/24` exact **`0.0` detach parity**. **Honest deficit:** active-slot normalization reached `31.2%` K=2 / `35.4%` K=4 new recall vs `81.2%` `Online` at `dim=512` -> solved in Wave 17 `MAC-W17-CODEX-MLX-ADAPTER-RECALL-FIX`.

### BREAKTHROUGH — Frozen-Trunk Multi-Slot Contrastive Adapter Recall Fix — **`APPROVED WITH RESERVATIONS`** (`feat/mlx-metal-adapter-recall-fix`, `7e54e03 -> a9b7cd3`, freeze `f3a4048`, pushed on `origin` -> [PR Draft #66](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/66-mlx-metal-adapter-recall-fix.md))
- **Native Apple Silicon Metal GPU (`Device(gpu, 0)`, **`283 passed`** Metal GPU / **`281 passed, 12 skipped [Metal], 0 failed in 189.46s (0:03:09)`** final Claude re-audit `R-REAUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX` [`0` Crit/High/Med, `1` Low wording nit on sibling lineage `7519f31, 30b1762`; all `7/7` prior `M1–M3/L1–L4` findings closed; remediation `a9b7cd3` `202.33s`; initial audit `272 passed, 11 skipped in 378.74s`], fresh seeds `(132, 143, 154)`, `0/34` competing Metal samples, `docs/mlx-metal-adapter-recall-fix.md` + `test/runtime/test_metal_ood.py` only vs empty `src/` freeze `f3a4048`):**
  - Closed the frozen-trunk recall deficit via contrastive readout + 32:1 fact-position weighting + `4x` training budget (`64` updates / `16,384` targets per arm): **every `(dim=256/512 x K=2/4)` config achieved `93.75%–100%` per-seed new and updated recall**, rejected **`16/16` disjoint held-out byte-symbol names (`144–159`)** per run (`untrained-embedding` & `42–54%` unchanged caveats disclosed), and preserved **`0.0` exact detach parity** across `12/12` runs -> Wave 18 8-night & per-seed disjoint OOD scaling `MAC-W18-CODEX-MLX-ADAPTER-8NIGHT-SCALE`.

### Native Metal Compiled Titans & 8-Night `dim=128/256` Sleep — **`APPROVED WITH RESERVATIONS`** (`feat/mlx-metal-titans-multisession`, `690c878`, pushed on `origin` -> [PR Draft #58](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/58-mlx-metal-titans-multisession.md))
- **Apple Silicon Metal GPU (`225 passed in 50.17s` Metal / **`203 passed, 22 skipped [Metal], 0 failed in 369.90s`** Host R WSL1 CPU Claude audit `R-AUDIT-CLAUDE-MLX-TITANS-METAL` [`0` Crit/High/Med, `4` Low `L1` pytest pythonpath / `L2` `b44d974` & `8a79fa5` `.local` squash note / `L3` labels & `3.9e-6` NLL / `L4` compact JSON], `20` runs / `640` arm-nights, `560` exact `0.0` untouched-prior drift checks, `docs/mlx-metal-titans-multisession.md`):**
  - Native chunk checkpointing bounded meta-gradient memory with strict `<= 1e-6` eager/compiled parity across ops & `64`-update `b=2` batches; `1.06x` (`dim=128`) & `1.02x` (`dim=256`) N8 speedups; honest weak sequential accuracy (**`32.19%`** `dim=256` N8 sequential recall).

### Wave 17 Entity-Free Content-Addressed Titans Conflict Detector — **`APPROVED`** (`feat/titans-entity-free-erase`, `fc707c4 -> 5e42799`, freeze `fdcbb1a`, VPS local pending push/sync -> [PR Draft #62](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/62-titans-entity-free-erase.md))
- **`8` Fresh Unseen Seeds / `64` Revised Facts per Endpoint (**`196 passed in 66.05s`** final Claude re-audit `VPS-REAUDIT-CLAUDE-ENTITY-FREE-TITANS` [`0` open/new findings, `4/4` prior findings closed]; docs-only remediation `5e42799` `196 passed in 75.07s`; initial audit `70.03s`; zero entity-ID lookup, `docs/titans-entity-free-erase.md` only vs freeze `fdcbb1a`):**
  - Content-addressed Tier-2 detector (`conf > 0.25`, `entropy <= 1.38 nats` on dev `11..33`, `beta = 0.25` least-harmful active dev arm) achieved **`60.76%`** 4N / **`57.39%`** 8N revised detection F1 (`88.84%` recall / `42.39%` precision, `334` novel-arrival false flags major error source). Untouched-prior drift was exact **`0.0`** across all `224` scored arm-nights; added erasure tied mask-only at 4N and shifted 8N revised `+3.12 pp [-4.26, +10.51]` (paired CI spans `0`) -> Wave 18 familiarity+mismatch solver `VPS-W18-CODEX-ENTITY-FREE-PRECISION` & 3-tier unified CL `VPS-W18-CODEX-THREE-TIER-UNIFIED-SLEEP`.

### Wrapper-Agnostic `R10` Content/Consistency Gate — **`APPROVED`** (`feat/jack-r10-content-gate`, `0601fb5 -> 3ec32ce`, freeze `35533a8`, pushed on `origin` -> [PR Draft #73](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/73-jack-r10-content-gate.md))
- **Host R WSL1 CPU (**`110 passed, 0 failed in 326.86s (5:26)`** final Claude re-audit `R-REAUDIT-CLAUDE-R10-CONTENT-GATE` [`0` Crit/High/Med/Low, `7/7` prior findings `M1–M2` & `L1–L5` closed, docs-only `3ec32ce` over freeze `35533a8`, `0` changed table lines, all `8/8` SHA-256 identical]; remediation `289.96s`; initial audit `270.44s`; author post-docs `185.74s` / pre-freeze `1059.26s`, dev `(11, 22, 33)` & held-out `(44, 55, 66)`, `8` JSON SHA-256 hashes):**
  - Held-out Hard `10x` IFR recovered **`0.9371`** (`R10` default, slightly below `0.9500` target; vs `R9` `0.7610`) and **`1.0450`** (`R10-matched-schedule`), both with **`100%` Hard revision recall** and `100%` Hard chatter rejection; Standard rejection `100%` (`1.1144` `10x` IFR); Mixed `10x` `98.52%` fixed-answer / `100%` competing rejection (`50%` novel, `0.9183` IFR); same-wrapper cross-paraphrase `100%` revision & novel recall (`1.0309` `10x` IFR). Honest persistent same-wrapper boundary abstention (`0` unfamiliar arrivals admitted, role-swap symmetric) and **`60/60`** exact invariance under wrapper rekeying and partition-label shuffling -> stability & multi-token follow-up `R-W21-CODEX-R10-STABILITY-MULTITOKEN`.

### Multi-Night Epoch-Matched Unified CL Suite (`v3`) — **`APPROVED WITH RESERVATIONS`** (`feat/integrated-cl-suite-v3-8night`, `9a9ac9f -> 891610c`, freeze `00519e5`, pushed on `origin` -> [PR Draft #68](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/68-integrated-cl-suite-v3-8night.md))
- **Host R WSL1 CPU (**`260 passed, 0 failed in 180.03s (0:03:00)`** final Claude re-audit `R-REAUDIT-CLAUDE-UNIFIED-CL-V3` [`0` Crit/High/Med, `2` Low non-blocking notes on doc-only merge snippet & `max_min_parameter_gap_pct` shard 1, `5/5` closed]; remediation `891610c` `130.19s (0:02:10)` [`M1` & `L1–L4` closed, merge recipe reproduced combined JSON byte-for-byte, `314` table lines intact, `docs/integrated-cl-suite-v3.md` only vs freeze `00519e5`]; initial audit `260 passed in 151.87s (0:02:31)`; post-docs `119.34s` / pre-freeze `343.48s`, `455` trajectories / `3,640` adaptation nights across `7` configs x `6` methods on unseen `(99, 110, 121, 132, 143)`, `6` JSON SHA-256 hashes):**
  - Resolves `M1` with 3 views (`16 updates/night`, `1 shift epoch`, `2 shift epochs`) plus `L3/L6/L7` (`runs/` default output, atomic writes, config invariant test). At 8N (`2 shift epochs`), `CE Replay` led `49.64%` vs `Online 45.00%` (disclosing `CE Replay`'s extra prior-replay epoch & steps; at `16 updates/night`, `Online` led `45.00%` vs `33.21%`). **`520/520`** modular-adapter detach checks exact **`0.0`** -> Wave 21 `R-W21-CODEX-UNIFIED-CL-SUITE-V4`.

### High-Power Strong-Base BPE Prose Distraction Gating — **`APPROVED`** (`feat/jack-bpe-prose-strong-base`, `3291c3c -> eb25302`, freeze `d15fa59`, pushed on `origin` -> [PR Draft #74](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/74-jack-bpe-prose-strong-base.md))
- **Host R WSL1 CPU (**`110 passed, 0 failed in 339.22s (5:39)`** final Claude re-audit `R-REAUDIT-CLAUDE-BPE-PROSE-STRONG` [`0` Crit/High/Med/Low, `7/7` prior findings `M1–M2` & `L3–L7` closed, docs-only `eb25302` over freeze `d15fa59`, all `150` table lines & `15` SHA-256 identical]; remediation `280.18s`; initial audit `220.79s`; post-docs `753.92s` / pre-freeze `747.03s`, `(11,22,33)` dev / `(44,55,66)` held-out, `128` unchanged + `64` probes/cell, `15` JSON SHA-256 hashes):**
  - Cleared `0x` strong-base floor across every seed (`384/384 = 100%` dev, **`383/384 = 99.74%`** held-out). At persistent-answer `10x`, **`R8-Conflict`** cut wrong arrivals from `960/1,920` to **`0/1,920`**, lifted unrelated novel recall `165/192 -> 179/192`, and scored **`1.0078`** arithmetic / `0.9979` median / `1.0077` geometric-mean IFR (vs `R8` `0.0868`), while honestly abstaining `0/192` on the legitimate contested edit. Standard `10x` IFR `0.0612`; High-entropy `0.9585`; **`72/72`** two-cycle shuffled-partition-label checks passed; zero `_finite_report` private imports -> Wave 22 `R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT`.

### 8-Night Multi-Slot Contrastive Adapter & Per-Seed Disjoint OOD Scaling — **`APPROVED`** (`feat/mlx-metal-adapter-8night-scale`, `bfd5a5e -> df88eba`, freeze `3b57c5c`, pushed on `origin` -> [PR Draft #69](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/69-mlx-metal-adapter-8night-scale.md))
- **Apple Silicon Metal GPU (`Device(gpu, 0)`, `291 passed in 49.77s` Metal / **`278 passed, 14 skipped [Metal], 0 failed in 281.68s (4:41)`** final Claude re-audit `R-REAUDIT-CLAUDE-MLX-ADAPTER-8NIGHT` [`0` Crit/High/Med/Low + `1` info nit on `3080d8b`, `7/7` closed incl. `test_router_accepts_exact_threshold_and_rejects_just_below`, empty `src/` diff vs `3b57c5c`]; remediation `df88eba` `208.04s`; initial audit `277 passed, 14 skipped in 257.39s` Host R WSL1 CPU, fresh seeds `(231, 242, 253)`, `docs/mlx-metal-adapter-8night-scale.md` + `test/runtime/test_metal_adapter_8night.py`, `227/244` TemporalWiki process samples during held-out):**
  - Honest 8-night multi-night result: Wave 17 `93.75–100%` did **not** hold on every night — mean N8 updated recall was `77.08%` (`dim=256`) / `64.58%` (`dim=512`) at `1x` vs **`97.92%`** / **`87.50%`** (`min 68.75%`) at `4x`; matched `Online` & `Selective LwF` also improved at `4x`. **`96/96`** detach checks exact `0.0`; rejected **`48/48`** distinct held-out byte-symbol keys & all tested trained background keys, yet missed as low as **`29/32`** enrolled queries -> Wave 19 `feat/mlx-metal-trained-ood-8night`.

### Trained-Embedding OOD, Read-Query Coverage & Fairly Tuned 8-Night Metal Adapter — **`APPROVED`** (`feat/mlx-metal-trained-ood-8night`, `955c46e -> 1455bc1`, empty `src/` freeze `91759de`, pushed on `origin` -> [PR Draft #78](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/78-mlx-metal-trained-ood-8night.md))
- **Apple Silicon Metal GPU (`Device(gpu, 0)`, `302 passed in 44.45s` Metal / **`290 passed, 19 skipped [Metal], 0 failed in 714.06s (0:11:54)`** final Claude re-audit `R-REAUDIT-CLAUDE-MLX-TRAINED-OOD-8NIGHT` [`0` Crit/High/Med/Low, all `6/6` `M1–M2`/`L1–L4` closed; remediation author run `365.03s` over `docs/mlx-metal-trained-ood-8night.md` & `+7` CPU unit-test cases in `test/runtime/test_metal_trained_ood.py` preserving empty `src/` diff vs freeze `91759de`]; initial audit `283 passed, 19 skipped in 304s (0:05:03)`, globally fresh seeds `(275, 286, 297)`, `6` JSON/JSONL SHA-256 hashes, `0/170` competing process samples):**
  - `Save`, `Read`, and `Rave` eval queries routed **`192/192`** cleanly (documented as holding by construction after `Save` enrollment via `CanonicalRouter.embed` rewrite), with **`0/96` trained-name & `0/96` untrained-byte** OOD false activations at `cos 0.99` and **`48/48` exact `0.0` detach parity**. At `dim=512` N8 updated recall, Adapter averaged **`95.83%`** (Seed 275 `87.50%`), while tuned `Online` (`lr=0.003`) & `Selective LwF` (`lr=0.003, w=1`) hit **`100%`** on all `3/3` seeds. Upstream readiness notes `5` `.local` ancestors to squash & independent Metal reproduction. Follow-up `MAC-W20-CODEX-MLX-ADAPTER-MULTI-TOKEN-PROSE` (`0/32` whole-prompt pooling) -> Wave 21 `feat/mlx-metal-maxsim-prose-router` & Wave 22 near-collision OOD `R-W22-CODEX-ADAPTER-OOD-NEAR-COLLISION`.

### Familiarity-Gated Entity-Free Titans Precision — **`APPROVED`** (`feat/titans-entity-free-precision`, `148af10 -> 4f56e373`, freeze `64087cd`, VPS local pending push/sync -> [PR Draft #71](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/71-titans-entity-free-precision.md))
- **VPS CPU (**`209 passed, 0 failed, 0 skipped in 78.01s (0:01:18)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-ENTITY-FREE-PRECISION` [`0` Crit/High/Med/Low, `5/5` closed, verified exact 40-char HEAD `4f56e3738211aee3ea905c2649066af7745ed174`, `src/` empty diff vs `64087cd`]; remediation `94.96s` [adds temp-git `validate_freeze` `ValueError` & argparse status-2 CLI path guard tests, all tables/4 hashes verbatim]; initial audit `202 passed in 84.06s`; author run `164.98s`; `8` fresh seeds `(187..264)`, `64` revised facts/endpoint, `docs/titans-entity-free-precision.md` + `test/runtime/test_titans_entity-free_precision.py`):**
  - Strictly entity-free whitened lane-consistency familiarity gate cut N8 false revision flags (**`300 -> 240` novel**, **`183 -> 115` unchanged** vs Wave 17 on fresh streams), yet lowered recall (`N4 -16.15 [-29.37, -2.92]`, gate-off control `57.19%` vs gated `54.66%` N8 F1) and left paired F1 vs Wave 17 spanning zero (**`-2.54 [-10.89, +5.81]`** N4, **`+0.76 [-3.96, +5.49]`** N8). Dev tiebreak selected **`beta=0.0`**; **`84+224`** exact **`0.0`** untouched-prior drift checks -> Wave 22 dual-signal surprisal gate `VPS-W22-CODEX-ENTITY-FREE-SURPRISAL-GATE`.

### End-to-End 3-Tier Unified CL — **`APPROVED`** (`feat/three-tier-unified-cl`, `7337709 -> 8fe3d20c`, freeze `5bf48b2`, VPS local pending push/sync -> [PR Draft #70](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/70-three-tier-unified-cl.md))
- **VPS CPU (**`201 passed, 0 failed, 0 skipped in 71.52s`** final Claude re-audit `VPS-REAUDIT-CLAUDE-THREE-TIER-UNIFIED` [`0` Crit/High/Med/Low, `7/7` closed, `dev.json: 450c7507…61ae` & `held-out.json: 0bd82388…2923` matched]; remediation `8fe3d20c` over `4cef924a` `76.57s` [Sonnet follow-up `8/10` no-blocker wording polish, `docs/three-tier-unified-cl.md` only vs freeze `5bf48b2`]; initial audit `201 passed in 99.81s`; `5` fresh seeds `(211..255)`):**
  - Wake Gate rejected **`87.34%`** (4N) / **`87.41%`** (8N) synthetic `_chatter_wrapper` chatter while admitting every fact; Full 3-Tier Unified retained **`100%`** unchanged-prior accuracy with exact **`0.0`** drift and **`0 B`** retained replay/anchors (`65,536 B` live Titans state). Honest null component result: `5/6` arms saturate near `100%`, `beta=0.0` inactive erasure, Titans tied its matched ablation on every accuracy metric, and `Selective LwF` without Titans shifted 8N revised `+5.0 pp [-3.5, +13.5]` -> Wave 21 non-saturated follow-up `VPS-W21-CODEX-THREE-TIER-HARD-UNSATURATED`.

### Native Metal BPE TemporalWiki `dim=128/256/512` Scaling — **`APPROVED`** (`feat/mlx-metal-temporal-wiki-dim512`, `e91088a -> e9d595d`, freeze `0b074750`, pushed on `origin` -> [PR Draft #75](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/75-mlx-metal-temporal-wiki-dim512.md))
- **Apple Silicon Metal GPU (`Device(gpu, 0)`, `277 passed in 38.30s` Metal / **`277 passed, 0 failed, 0 skipped in 189.52s (0:03:09)`** concurrent Host R WSL1 CPU final Claude re-audit `R-REAUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512` [clean ref `221.86s`; `0` Crit/High/Med/Low, `4/4` findings `M1` & `L1–L3` closed, `94` table lines/`300` cells/`12` payload rows/`4` SHA-256 untouched vs `e91088a`, notes `3` `.local` ancestors `84cfb17, f9e217d, e50a855` squash before upstream PR]; remediation `159.70s`; seeds `(99, 110, 121)`):**
  - Honest negative/mixed scaling: no configuration cleared both `60%` T2 accuracy gates on the 3-seed mean (`tmt0` `dim=512` micro-replay **`40.3 +/- 19.2%`** unchanged / **`19.4 +/- 2.4%`** revised, synthetic T1 probe near chance, micro-buffer **`~0.13%` (`0.129–0.135%`)** of Full Sleep vs **`76.6–80.1%`** of `5,352 B` CE-only replay buffer `4,102–4,286 B`). Follow-up `MAC-W19-CODEX-MLX-TEMPORAL-WIKI-STRONG-BPE` (`max 58.3%`) -> active Wave 20 `MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI`.

### BREAKTHROUGH — Token-ID-Agnostic `Salience Micro-Replay` TemporalWiki — **`APPROVED`** (`feat/temporal-wiki-format-agnostic`, `fbaca61 -> 49d9cd3`, freeze `1fa8e1f9`, VPS local pending push/sync -> [PR Draft #76](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/76-temporal-wiki-format-agnostic.md))
- **VPS CPU (**`139 passed, 0 failed, 0 skipped in 220.43s (0:03:40)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC` [`0` Crit/High/Med/Low, `6/6` prior findings `M1–M2` & `L1–L4` closed, all `4` tables unchanged & all `6/6` SHA-256 verified on disk]; remediation `222.49s` [Sonnet review `7/10` no blockers]; initial audit `219.41s / 234.02s`; author `427.98s`, `5` fresh seeds `(154..198)`):**
  - **`Salience Micro-Replay`** cleared BOTH T2 accuracy gates on all **`5/5`** held-out seeds while training directly on 100% of arrivals: **`83.96%`** unchanged & **`70.62%`** revised (vs format-informed `Lead-Stratified` `62.29% / 52.71%`; explicit comparability & token-ID-agnostic vs `context[:-2]` disclosures) at **`17,955 B`** peak retained payload (**`13.846%`** of CE-only Replay, **`28.484%`** of compact-encoded CE-only Replay, **`0.457%`** of Full Sleep Uniform KL). Honest prose tradeoff: **`5.570`** unseen BPB (highest of 8 arms) and `2.725` learned BPB (up from `1.774` at T0) -> active Wave 20 `VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB` & Wave 22 `VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4`.

### Order-Sensitive Self-Localized Sleep — **`APPROVED`** (`feat/self-localized-order-sensitive`, `043c5e3 -> 704508b`, freeze `0de11857`, VPS local pending push/sync -> [PR Draft #77](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/77-self-localized-order-sensitive.md))
- **VPS CPU (**`154 passed, 0 failed, 0 skipped in 184.87s (0:03:04)`** final Claude re-audit `VPS-REAUDIT-CLAUDE-ORDER-SENSITIVE-SELF-LOCALIZE` [`0` Crit/High/Med/Low, `5/5` prior findings `M1` & `L2–L5` closed, `frozen-pytest.log` `329.81s` vs `pytest.log` `362.91s` & disk hashes verified]; remediation `165.34s` [Sonnet review `8/10` no blockers]; initial audit `172.40s / 149.81s`, seeds `(155..199)` shared with sibling selective-LwF):**
  - `M1` operator-reversal sensitivity test & exact combined DF parity verified while preserving token multiset (`start`/`middle`/`end`). Honest `M2` remains open: Wake salience reached **`100%`** held-out N4 recall & **`0.0`** peak prior drift, yet `Top-1/3 Energy`, `DF`, and `Oracle` all tied at `100% / 0.0` due to exact one-hot router patterns changing the same 16 key rows -> Wave 21 recurrent Titans follow-up `VPS-W21-CODEX-RECURRENT-TITANS-SELF-LOCALIZE`.

## Wave 20–21 Frontier & Breakthrough Harvest (Pending Cross-Family Audits)

### BREAKTHROUGH — Soft-Attention / Recurrent Titans Self-Localized Sleep Breaking One-Hot DF Tie (`feat/self-localized-recurrent-titans`, `b22e23c`, freeze `f15ce92`, VPS local -> audit active)
- **VPS CPU (`159 passed, 0 failed, 0 skipped in 371.52s`, `84.77s` single held-out run on fresh seeds `(638, 649, 660, 671, 682)`, held-out SHA-256 `3070811fd926aec829af6f1b6e6a8086c81374cb29385ec0aecbcacffe88520a`, self-audit `9/10`, `docs/self-localized-recurrent-titans.md`):**
  - Softsign router (cal NLL **`0.267792`**) preserved order-sensitive operator reversal while **breaking the one-hot DF tie on actual parameter writes and prior logit drift**: unlocalized `DF` gave all `48` permitted rows nonzero first-step gradients and changed all `48` (`32` wrappers; `33.33 / 100 / 50.00%` P/R/F1, **`0.864`** peak prior drift), whereas **`Wake Salience`** changed every current-key row and `0` wrappers (**`100% / 100%`** N4 Disjoint/Shared, **`100 / 100 / 100%`** P/R/F1, **`0.000`** peak prior drift). Primary paired difference Salience − DF = **`-0.864 logits [-1.227, -0.502]`**; gained **`+5.045 pp [4.377, 5.712]`** Disjoint & **`+5.625 pp [4.600, 6.650]`** Shared over `Fixed top-16` (`94.96% / 94.38%`, `85.32%` F1, `0.327` drift) -> under Claude audit (`VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE`).

### BREAKTHROUGH — Dual-Signal Entity-Free Titans Conflict Detector & Active `beta=1.0` Erasure (`feat/titans-entity-free-surprisal-gate`, `0551a08`, freeze `bc46a8d`, VPS local -> audit active)
- **VPS CPU (`218 passed, 0 failed, 0 skipped in 259.54s`, `8` fresh seeds, `dev.json` `3d22be79...fb74` & `held-out.json` `4e62fe11...2306`, `docs/titans-entity-free-surprisal-gate.md`):**
  - Combining a dense prior-write trace with pre-arrival Titans value readout under strict `no_exact_routing` achieved **`81.36%` F1 (`72.18%` P / `93.23%` R)** at 4N and **`74.78%` F1 (`66.73%` P / `85.04%` R)** at 8N, beating separately tuned gate-off by **`+19.83 pp [18.59, 21.06]`** (4N) & **`+18.03 pp [16.43, 19.64]`** (8N) and Wave 17 by **`+24.27 pp [21.83, 26.72]`** (4N) & **`+22.37 pp [19.65, 25.08]`** (8N), cutting novel false flags **`134 -> 0`** (4N) and **`309 -> 4`** (8N). Dev selected active **`beta=1.0`** (`56/56` changed initial `M`, morning recall `+3.12 pp [-1.71, +7.96]` at 4N / `-4.69 pp [-12.46, +3.09]` at 8N spanning `0`), with **exact `0.0`** prior drift across `224` arm-nights -> under Claude audit (`VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE`).

### Non-Saturated 8/16-Night 3-Tier Unified CL with Unseen OOD Chatter & Active Titans (`feat/three-tier-hard-unsaturated`, `3fbfb4f`, freeze `279903f`, VPS local -> queued for audit)
- **VPS CPU (`206 passed, 0 failed, 0 skipped in 356.56s`, `310.08s` 8-seed held-out, `docs/three-tier-hard-unsaturated.md`):**
  - Hit `40–75%` dev baselines at both `8` and `16` nights; Wake Gate rejected **`79.90%`** (8N) and **`79.99%`** (16N) unseen-wrapper chatter (`100%` fact admission); Mask-Only beat No-Titans Selective LwF on revised accuracy (**`+18.12 pp [8.93, 27.32]`** Holm `p=.0139` at 8N; **`+21.25 pp [9.27, 33.23]`** Holm `p=.0203` at 16N) with **`0.0`** prior drift across `600` arm-nights and `0 B` replay / `65,536 B` Titans state (vs `145,733 B / 292,271 B` Uniform KL). Active erasure (`beta=0.5`) fired nightly yet remained statistically unresolved vs Mask-Only (`+2.50 [-1.37, 6.37] p=.341` / `-0.63 [-3.30, 2.05] p=.598`).

### Token-Level MaxSim Contrastive Adapter Router for Multi-Token BPE Prose (`feat/mlx-metal-maxsim-prose-router`, `479e276`, freeze `a97cfc4`, pushed on `origin` -> audit active)
- **Apple Silicon Metal GPU (`Device(gpu, 0)`, **`313 passed, 0 failed, 0 skipped`** pre- and post-eval, `docs/mlx-metal-maxsim-prose-router.md`):**
  - Background-suppressed token-level MaxSim raised held-out paraphrase routing from Wave 20's `0/32` whole-prompt pooling to **`91/96` (`dim=256`)** and **`93/96` (`dim=512`)** with **`48/48` exact `0.0`** detach parity; mean N8 current-value recall **`32.81% / 24.74% / 25.00%`** (`dim=256`) and **`35.94% / 25.26% / 25.13%`** (`dim=512`) for Adapter / Online / Selective LwF. **Honest OOD limitation:** activated for `8/48` trained-OOD & `12/48` untrained-OOD names per dim with overlapping cosine distributions -> under Host R Claude audit (`R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER`).

### Permuted-Template TemporalWiki & Prose-BPB Micro-Replay (`feat/temporal-wiki-permuted-bpb`, `2008cfc`, freeze `5057e4b`, VPS local -> queued for audit)
- **VPS CPU (`146 passed, 0 failed, 0 skipped in 434.60s`, `458.20s` held-out on `(352..396)`, `docs/temporal-wiki-permuted-bpb.md`):**
  - Ranked answer row #1 in `98/128` docs vs `24/128` fixed offset and beat fixed offset (`52.50 +/- 9.13%` unch / `47.50 +/- 3.73%` rev / `5.106` unseen BPB / `1.733` learned BPB vs `45.00% / 44.17% / 5.029 / 1.734`) at `11,473 B` peak (`8.848%` raw / `18.201%` compact CE / `0.292%` Full KL, `84.3 MiB` RSS), while **honestly missing** the `75% / 65% / 3.5 BPB` targets across permuted layouts.

### Honest Negative — Strong-T0 Metal BPE TemporalWiki (`feat/mlx-metal-strong-t0-temporal-wiki`, `045fb02`, freeze `32467c1`, pushed on `origin` -> queued for audit)
- **Apple Silicon Metal GPU (`Device(gpu, 0)`, **`294 passed, 0 failed, 0 skipped in 66.44s`**, fresh seeds `(308, 319, 330)`, `docs/mlx-metal-strong-t0-temporal-wiki.md`):**
  - Only `cms/256` cleared `75%` T1 on dev, and on held-out `(308, 319, 330)` **all T1 cohorts fell to `25%–53.125%`** (`cms/256 33.3/34.4%` T1 -> `25.0/28.1%` T2; `tmt0/512 29.2/31.2%` -> `32.3/26.0%`; micro-replay retained `1,168–1,280 B` = `26.6–29.1%` CE / `~0.07%` Full Sleep), leaving replay comparisons exploratory; `3` `.local` ancestor commits noted.

## Active 14-Thread Cluster Roster (Wake #34b: 6 Host R + 6 VPS + 2 MacBook Air Metal MLX + 0 Host L [WSL2 Hung])
- **Host R (`6/6`, all `full-access`):** `R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER` (`claude-sonnet-5-5`), `R-W21-CODEX-R10-STABILITY-MULTITOKEN` (`gpt-6.2-sol`, `ultrafast`), `R-W21-CODEX-UNIFIED-CL-SUITE-V4` (`gpt-6.2-sol`, `ultrafast`), `R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT` (`gpt-6.2-sol`, `ultrafast`), `R-W22-CODEX-TITANS-WAKE-TO-SLEEP-TRANSFER` (`gpt-6.2-sol`, `ultrafast`), `R-W22-CODEX-ADAPTER-OOD-NEAR-COLLISION` (`gpt-6.2-sol`, `ultrafast`)
- **VPS (`6/6`, all `full-access`):** `VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE` (`claude-sonnet-5-5`), `VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE` (`claude-sonnet-5-5`), `VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF` (`gpt-6.2-sol`, `ultrafast`), `VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4` (`gpt-6.2-sol`, `ultrafast`), **`VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER`** (`D#51`, `gpt-6.2-sol`, `ultrafast`), **`VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS`** (`D#49`, `gpt-6.2-sol`, `ultrafast`)
- **MacBook Air (`2/2`, `darwin/arm64` Metal GPU, `gpt-6.1-terra`, `full-access`):** **`MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL`** (`D#52`), **`MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE`** (`D#41`)
- **Host L (`0/3` active, `3.76 / 15.92 GB` free RAM, `76.4%` used):** Ubuntu WSL2 hung on `/bin/true` (awaiting user restart authorization)
