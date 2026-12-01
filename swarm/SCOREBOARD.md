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

## Wave 4–9 Breakthroughs & Honest Experimental Diagnostics

### BREAKTHROUGH — Meta-Unrolled Titans Tier-2 Episodic Memory (`feat/titans-episodic-meta` @ `9ca1ced` -> `feat/meta-titans-3tier-sleep` @ `a21212e`)
- **v1 Audit Status:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **0 Crit/High**, 2 Med caveats on seed variance & slow-param checkpoint finiteness, 6 Low; **106 passed in 29.92s**; `0` shared entities/wrapper pairs over `3,000` episodes/split, `slow params unchanged: True`; [PR Draft #22](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/22-titans-episodic-meta.md)). (`VPS-W8-CODEX-CHECKPOINT-FINITE-ALL` hardens slow-weight/optimizer save/load finiteness.)
- **3-Seed Frozen-Slow-Weight Recall (`seeds=[11, 22, 33]`, 1,024 episodes/seed/span, `dim=32`, 4-choice chance = `25%`):**

| Frozen Eval Arm | 0 tok | 8 tok (1x) | 32 tok (4x) |
|---|---:|---:|---:|
| `tmt0` recurrent | `25.91 +/- 0.72%` | `25.98 +/- 0.59%` | `25.78 +/- 1.57%` |
| Standard Titans `live M` | `24.71 +/- 1.63%` | `24.02 +/- 1.90%` | `24.41 +/- 1.53%` |
| Meta Titans `live M` (`9ca1ced`) | **`80.76 +/- 24.38%`** | **`78.39 +/- 25.74%`** | **`77.41 +/- 26.33%`** *(94.24%, 90.92%, 47.07%)* |
| Meta Titans `reset M` (`9ca1ced`) | `32.81 +/- 4.34%` | `23.63 +/- 2.56%` | `23.70 +/- 2.79%` |
| **Meta Titans `live - reset` gap** | **`+47.95 +/- 20.23 pp`** | **`+54.75 +/- 27.76 pp`** | **`+53.71 +/- 28.26 pp`** *(vs Standard `+0.52 pp`)* |
| **Wave 6 Global Grad Clip `1.0` (`a21212e`)** | — | — | **`85.16 +/- 15.34%`** *(94.92%, 93.07%, 67.48%; reset `23.86%`)* |

- **Wave 6 Tier-2 `M` -> Tier-3 Sleep Transfer (`feat/meta-titans-3tier-sleep`, `a21212e`, 115 passed in 56.34s, `in-audit` via Claude):** Using `python -m tmt titans-consolidate` (`64` slow updates, `32` queries/update, morning probes reset `M=0` & disable Titans):
  - `Wake-only (reset M=0)`: `27.60 +/- 7.05%` new / `57.29 +/- 23.19%` prior (`Wake live M`: `68.23%` new, `+40.63 pp` over reset).
  - `Unrestricted Sleep KL (live M -> M=0)`: `61.46 +/- 16.85%` new / `41.67 +/- 9.16%` prior; `Sleep KL + Prior Replay Anchor`: `66.15 +/- 24.82%` new / `57.29 +/- 26.21%` prior (`CE Replay`: `97.92% / 100.00%`).
  - **Scoped Entity-Embedding Sleep KL + Clip `1.0`:** **`62.50 +/- 15.39%` new (`+38.54 +/- 17.77 pp` over reset)** with **exact `0.0` prior-logit drift** across all 3 seeds (assumes disjoint new entity IDs; Wave 8 `feat/meta-titans-multisession` stress-tests 4 nights & shared-entity revisions!).

### Jack's Distraction Curve & Salience-Gated Sleep (`feat/jack-distraction-benchmark` @ `5930b57` -> `feat/jack-distraction-sleep-eval` @ `187e001`)
- **v1 Audit Status & CLI:** **`APPROVED`** (`claude-sonnet-5-5` on VPS; **84 passed in 132.60s**, 0 Crit/High, 2 Med, 3 Low; `tmt distraction-benchmark`; [PR Draft #18](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/18-jack-distraction-benchmark.md)).
- **Wave 6 Salience-Gated Sleep KL (`187e001`, 87 passed in 295.29s, `in-audit` via Claude):** At **`10x` distraction (`25,920` updates, `seeds=[11, 22, 33]`):**

| Arm (`10x` Distraction) | Unchanged (%) | Revised (%) | Distraction Seen (%) | Importance-Filtering Ratio | Notes |
|---|---:|---:|---:|---:|---|
| `R0` (Frozen) | `84.38 +/- 11.27` | `0.00` | `6.25` | `1.0000` | Zero adaptation |
| `FormatControl` | `2.08 +/- 3.61` | `0.00` | `6.25` | `0.1885` | Control floor |
| `R1` (Online) | `28.13 +/- 16.24` | `100.00` | `100.00` | `0.0309` | Severe forgetting |
| `R2` (1:1 Replay) | **`100.00 +/- 0.00`** | `68.75 +/- 6.25` | `100.00` | `0.2456` | Best unchanged recall |
| `R3` (Surprise online) | `20.83 +/- 17.77` | `100.00` | `100.00` | `0.0531` | Collapses like R1 |
| `R4` (`Sleep KL`) | `87.50` | `52.08` | `100.00` | `0.2873` | Strong retention, slower revision |
| **`R5` (`Gated Sleep KL`)** | **`97.92`** | **`83.33`** | `100.00` | **`0.3213`** | **Label-free gate admitted `720/720` rev & `0/2,160` chatter (`+14.58 pp` revised & `+30.8%` IFR vs R2!)** |
| `R6` (`Elastic Anchor + Sleep KL`) | `85.42` | `41.67` | **`77.08`** | `0.2465` | Lower seen chatter, lower accuracy |

*(Wave 8 `feat/jack-distraction-wake-gate` gates wake updates too to cut seen distraction recall below `100%` + adds a harder matched-syntax noise ablation!)*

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

### Scaled (`dim=128`, 2L) Matched-Param Architecture & CL Comparison (`feat/scaled-arch-cl-bench`, commit `308e5ba`)
- **Audit & Remediation Status:** **`CHANGES_REQUESTED`** (`VPS-AUDIT-CLAUDE-SCALED-ARCH`, **208 passed in 88.03s**, 0 Crit/High; M1 Wake-to-Sleep `16x` token mismatch `256` vs `4,096`, M2 `WAVE3-MATRIX.md` `/var/tmp` paths, L1–L3; `R-W8-FIX-SCALED-ARCH` remediating now).

| Block | Trainable Params | LM tok/s | LM Wall (s) | Eval BPB | Notable CL / Speed Note |
|---|---:|---:|---:|---:|---|
| `tmt0` | `99,585` | **`6,182 +/- 174`** | `0.66 +/- 0.02` | `4.619 +/- 0.168` | Wake-to-Sleep `79.2% / 33.3%` at 256 opt tokens |
| `tmt1` | `100,353` | `5,331 +/- 145` | `0.77 +/- 0.02` | `4.635 +/- 0.174` | Input-gated trace |
| `gdn` | `100,101` | `4,134 +/- 94` | `0.99 +/- 0.02` | `4.944 +/- 0.351` | Gated DeltaNet |
| `cms` | `101,133` | `4,397 +/- 199` | `0.93 +/- 0.04` | `4.636 +/- 0.116` | Continuum Memory System |
| `titans` | `99,591` | `827 +/- 22` | `4.96 +/- 0.13` | **`4.521 +/- 0.110`** | Best Eval BPB; `7.5x` slower -> Wave 7 `feat/titans-chunked-compiled`! |

### Buffer-Free Regularization Baselines, Decoupled EWC & LwF-Sleep (`feat/cl-regularization-baselines` @ `e6492d7` -> `feat/buffer-free-lwf-ewc-sleep` @ `ff012d9`)
- **v1 Audit & Remediation Status:** **`CHANGES_REQUESTED`** (`VPS-AUDIT-CLAUDE-EWC-LWF`, **162 passed in 96.66s**, EWC math/sign exact; H1 path leak + M1 `λ >= 1e4` finding -> `VPS-W8-FIX-EWC-LWF` remediating now).
- **Decoupled EWC + Buffer-Free LwF-Sleep 5-Seed Head-to-Head (`ff012d9`, 115 passed in 26.89s, `seeds=[11, 22, 33, 44, 55]`, 64 slow updates/arm, `in-audit` via Claude):** Decoupled EWC bypasses AdamW's moment normalization (`45.00%` prior / `100.00%` new at `λ=50,000` vs `16.25% / 100.00%` at `λ=0`), and **0-prior-buffer Plain LwF reached `70.00% / 65.00%`** vs `67,328 B` full-buffer `Sleep Uniform KL (72.50% / 66.25%)`:

| Arm (`λ=50,000`, 5 seeds) | Prior Buffer (B) | Anchor (B) | Prior Mean (%) | New Mean (%) | Notes |
|---|---:|---:|---:|---:|---|
| `Online` | `0` | `0` | `16.25%` | `100.00%` | Baseline forgetting |
| `CE Replay (100%)` | `67,328` | `0` | `61.25%` | `63.75%` | Full raw replay |
| `Sleep Uniform KL (100%)` | `67,328` | `0` | **`72.50%`** | `66.25%` | Reproduces `79.2% / 62.5%` on 3-seed subset |
| `Coupled AdamW-EWC` | `0` | `52,840` | `52.50%` | `92.50%` | High-λ recovery (`λ=0`: `16.25%`) |
| `Decoupled EWC` | `0` | `52,840` | `45.00%` | `100.00%` | Leaves AdamW moments untouched |
| `SGD-EWC` | `0` | `52,840` | `85.00%` | `53.75%` | `λ=0` SGD already `66.25% / 57.50%` |
| `Plain LwF` | `0` | `26,420` | **`70.00%`** | `65.00%` | Closest buffer-free arm to full-buffer Sleep |
| `Buffer-Free LwF-Sleep` | `0` | `26,420` | `50.00%` | `80.00%` | Tuned in Wave 9 (`feat/lwf-sleep-pareto`) |
| `FormatControl` | `67,328` | `0` | `100.00%` | `28.75%` | Format/prior ceiling |

*(EWC `λ` sweep 0 / 1e3 / 1e4 / 5e4 prior/new%: Coupled `16.25/100` -> `25/100` -> `43.75/100` -> `52.50/92.50`; Decoupled `16.25/100` -> `21.25/100` -> `31.25/100` -> `45/100`; SGD-EWC `66.25/57.50` -> `67.50/57.50` -> `72.50/60` -> `85/53.75`.)*

### Compiled Chunked Titans Throughput (`feat/titans-chunked-compiled`, commit `5453297`, `in-audit` via Claude)
- **Verification (`163 passed in 21.62s`):** Batches `W_k, W_v, W_q` and compiles sequential 8-token chunks + exact-length tails across boundaries (`T ∈ {1, 7, 8, 9, 15, 16, 17, 32}`, `dim ∈ {32, 64, 128}`); `9ca1ced` checkpoints load bit-exactly; max abs diff `<= 9.54e-7` across logits/M/grads/loss (32-update optimizer/slow weights `<= 1.20e-6` at `dim=128`).
- **Interleaved CPU Speedup & Exact Accuracy Parity:** Speeds up frozen `step` (`1.29–1.38x`), online `train_step` (`1.52–1.67x`), and `B=8, T=32` meta training (`1.15–1.59x`, full recall bench `27.9s -> 18.3s`) while reproducing **exact** `77.41%` / `+53.71 pp` live−reset `M` 32-distractor recall across seeds `11, 22, 33`. *(Honest throughput gap: `dim=128` online reached `347–670 tok/s` and frozen `step 1,582 tok/s` vs control `tmt0` `514 / 2,467 tok/s`; `6,182 tok/s` remains unmet on this workload.)*

### 3-Tier True 5-Seed Held-Out Validation (`feat/three-tier-heldout-validation`, commit `091ac29`, `in-audit` via Gemini)
- **Verification (`135 passed in 34.52s`):** Configs frozen on dev seeds `(11, 22, 33)` at `f5a3b1b` before running once on untouched held-out seeds `(44, 55, 66, 77, 88)` (`128` slow updates/arm, `0` rare-chatter writes). **Two-Stage Recovery (`94/34`)** lifted held-out fact writes to **`76.25% (122/160)`**, `98.46%` precision, `0/80` rare chatter, and **`85.00%` prior**, but dropped post-sleep `M=0` wake to `61.25%` (`-8.75 pp` below 70% target), whereas frozen **Learnability Gain (`80/48`)** hit **`71.25%` wake / `80.00%` prior** at `44.38%` fact writes — motivating Wave 9 balanced `80/48` + Anchor-KL recovery (`feat/three-tier-pareto-recovery`).

| Split | Arm | Prior/Wake Steps | Final Wake (`M=0`) | Final Prior | Fact Writes | Rare Writes | Fact Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| Dev (`11..33`) | `Learnability Gain` | `80 / 48` | `54.17%` | `87.50%` | `32.29% (31/96)` | `0/48` | `74.44%` |
| Dev (`11..33`) | `Recurrence+Surprise` | `80 / 48` | `43.75%` | `91.67%` | `35.42% (34/96)` | `0/48` | `80.95%` |
| Dev (`11..33`) | `Two-Stage Recovery` | `94 / 34` | `68.75%` | `85.42%` | `69.79% (67/96)` | `0/48` | `93.05%` |
| Test (`44..88`) | `Learnability Gain` | `80 / 48` | **`71.25%`** | `80.00%` | `44.38% (71/160)` | **`0/80`** | `92.22%` |
| Test (`44..88`) | `Recurrence+Surprise` | `80 / 48` | `68.75%` | `76.25%` | `31.25% (50/160)` | **`0/80`** | `94.55%` |
| Test (`44..88`) | `Two-Stage Recovery` | `94 / 34` | `61.25%` | **`85.00%`** | **`76.25% (122/160)`** | **`0/80`** | **`98.46%`** |

### All-Tensor Checkpoint Finiteness (`feat/checkpoint-finite-all`, commit `c0e8404`, VPS local, `in-audit` via Claude)
- **Verification (`214 passed in 43.59s`):** Rejects `NaN`, `+Inf`, and `-Inf` across ALL floating-point model (`m.*`), optimizer (`o.*` + `o.step`), and runtime tensors atomically before file overwrite on `checkpoint.save` or state mutation on `checkpoint.load` / `Model.restore`, plus portable `README.md` command cleanup.

## Active 12-Thread Cluster Roster (Wake #12: 6 Host R + 6 VPS, 0 Heavy Host L)
- **Host R (6):** `R-W8-FIX-SCALED-ARCH`, `R-W8-CODEX-JACK-SLEEP-GATED-WAKE`, `R-W8-CODEX-META-TITANS-MULTISESSION`, `R-AUDIT-GEMINI-3TIER-HELDOUT`, `R-W9-CODEX-3TIER-PARETO-80-48`, `R-W9-CODEX-LWF-SLEEP-HYBRID`
- **VPS (6):** `VPS-AUDIT-CLAUDE-JACK-SLEEP`, `VPS-AUDIT-CLAUDE-META-3TIER`, `VPS-W8-FIX-EWC-LWF`, `VPS-AUDIT-CLAUDE-CHECKPOINT-FINITE`, `VPS-AUDIT-CLAUDE-TITANS-CHUNK`, `VPS-AUDIT-CLAUDE-LWF-EWC-SLEEP`
