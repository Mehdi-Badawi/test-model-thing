# TMT Continual Learning Swarm Scoreboard

Single source of truth for throughput, continual learning, and architecture experiments on `Mehdi-Badawi/test-model-thing`.
All runs record matched wall-clock/update budgets, multi-seed variance (`mean +/- SD`), and `FormatControl` separation.
Negative and null results are preserved honestly.

## Throughput, Data & Tooling Baselines

### Batched `(B, T)` Training (`feat/batched-training`, commit `da6a211`)
- **Audit Status:** **`APPROVED`** (`claude-sonnet-5-5`, 97 CPU in 2.08s / 63 GPU tests passing; [PR Draft #1](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md)). *(Follow-up vectorization worker `feat/batched-vectorized-trace` running on VPS.)*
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
- **Audit Status:** `in-audit` (`claude-sonnet-5-5` on VPS in `existing_worktree`; **97 passed**, step-for-step exact resume & identical model/optimizer tensors in both byte and BPE modes).
- **Bounded memory (`tracemalloc` peak RSS with 64 KiB chunks):**

| Corpus size | Streaming peak | Legacy `get()` peak |
|---|---:|---:|
| 2 MiB | `137,130 B` | `2,102,378 B` |
| 16 MiB | `137,130 B` | `16,782,442 B` |

### Linux/WSL Install & Sweep Scripts (`feat/linux-cuda-install`, remediated commit `b6daf29`)
- **Audit Status:** `in-reaudit` (`cursor/grok-4.7` on Host R; remediated High `--benchmark` `${seed_out}/*/*.safetensors` + `--name` discovery, `.gitattributes` `*.sh text eol=lf`, idempotent `printf '%q'` `# TMT_CUDA_HOME` preservation, and `require_arg` + `0 <= seed < 2^64` validation; **95 passed in 3.42s** + `bash -n OK` in WSL1).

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
- **Audit Status:** `in-audit` (`claude-sonnet-5-5` on VPS; **146 passed in 51.64s** on Host R WSL1; full 3-seed matrix `219.162s`).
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
- **v1 (`feat/titans-ttt-block`, remediated commit `290d3fb`):** `in-reaudit` (`claude-sonnet-5-5` on VPS; **87 passed in 12.64s** on Host R WSL1; `checkpoint.save` now rejects NaN/Inf `M` before writing and preserves prior valid checkpoints on rejected overwrite).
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
- **Gated DeltaNet & CMS Blocks (`feat/gdn-cms-block`, commit `7613659`):** **`CHANGES_REQUESTED -> remediating`** (`codex/gpt-6.2-sol` passed **88/88 natively on VPS**, flagging 2 High + 3 Medium bugs: `_unit` zero-key NaN grad at `dim=1`, missing `validate_runtime` NaN/Inf on `gdn`/`cms`, logit-space decay trace autodiff divergence, `spread=1e8` float32 `decay_logit=Inf`, and `blocks.py` <-> `modern_blocks.py` circular import). Remediation active on Host R.
