# TMT Continual Learning Swarm Scoreboard

Single source of truth for throughput, continual learning, and architecture experiments on `Mehdi-Badawi/test-model-thing`.
All runs record matched wall-clock/update budgets, multi-seed variance (`mean +/- SD`), and `FormatControl` separation.
Negative and null results are preserved honestly.

## Throughput & Platform Baselines

Verified on branch `feat/batched-training` (`da6a211cbc5a7a52b2cb21a5573f3be2b72eb4ee`, **97 CPU / 63 GPU tests passing**, **in-audit** via `claudeAgent/claude-sonnet-5-5`).
Microbenchmark config: 2,048 synthetic byte tokens, seed `11`, width `dim=64`, `layers=2`, equal token budget (2,048, 8, and 4 optimizer updates respectively).

| Row | Branch / Config | Block | Batch `(B, T)` | Device / Backend | Tokens/s | Speedup vs `(1, 1)` | Eval BPB | Wall Clock (s) | Audit Status | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| T0-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(1, 1)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 76.95 | 1.0x | 1.719 | 26.62 | in-audit | 2,048 optimizer updates |
| T1-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(16, 16)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 2,462.98 | 32.0x | 5.383 | 0.83 | in-audit | 8 optimizer updates |
| T2-GPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(32, 16)` | RTX 2060 SUPER (`Device(gpu, 0)`) | 10,125.33 | 131.6x | 6.957 | 0.20 | in-audit | 4 updates; peak RSS 920 MiB |
| T0-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(1, 1)` | WSL2 `mlx[cpu]` | 235.48 | 1.0x | 1.719 | 8.70 | in-audit | Matches GPU BPB parity |
| T1-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(16, 16)` | WSL2 `mlx[cpu]` | 8,017.94 | 34.0x | 5.383 | 0.26 | in-audit | 8 optimizer updates |
| T2-CPU | `feat/batched-training` (`da6a211`) | `tmt0` | `(32, 16)` | WSL2 `mlx[cpu]` | 8,824.05 | 37.5x | 6.957 | 0.23 | in-audit | 4 updates |

## Continual Learning & Forgetting Scoreboard

Verified on branch `feat/cl-forgetting-benchmark` (`a16a47406bfe815c15771cbcaa1c6451b69b7635`, **94 CPU / 6 GPU tests passing**, **in-audit** via `claudeAgent/claude-sonnet-5-5` after `opencode-go` hit monthly limit).
3-seed (`11, 22, 33`) smoke suite on RTX 2060 SUPER (`Device(gpu, 0)`): `tmt0` (41,729 total params, `dim=64`, `layers=2`, `spread=16`, `lr=0.002`), 1,824 warmup updates followed by 912 matched-budget updates per active arm (total run `104.95s`, peak RSS `866,244 KiB`). Mean +/- sample SD (`n=3`, `ddof=1`).

| Row | Method / Arm | Branch | Trainable Params | CL New Recall (BPB) | CL Unchanged Recall (BPB) | Forgetting Delta (BPB) | Obsolete Reversal Rate | Updated Margin (nats) | Compute | Seeds | Audit Status | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| R0 | Untouched / Frozen | `feat/cl-forgetting-benchmark` | 0 | `0.583 +/- 0.382` (`6.285 +/- 2.071`) | `0.917 +/- 0.144` (`4.445 +/- 2.198`) | `0.000 +/- 0.000` | `0.000 +/- 0.000` | `-3.923 +/- 0.575` | 0 updates | 3 | in-audit | Reference floor |
| FC | FormatControl (old-stream only) | `feat/cl-forgetting-benchmark` | 41,729 | `0.750 +/- 0.250` (`5.698 +/- 1.052`) | `1.000 +/- 0.000` (`3.557 +/- 0.867`) | `-0.888 +/- 1.364` | `0.000 +/- 0.000` | `-3.888 +/- 0.750` | 912 updates (old only) | 3 | in-audit | Separates calibration shift; 0 obsolete reversals |
| R1 | Continued Online Training | `feat/cl-forgetting-benchmark` | 41,729 | `0.917 +/- 0.144` (`6.674 +/- 2.303`) | `0.333 +/- 0.144` (`6.504 +/- 2.278`) | `+2.059 +/- 2.526` | `1.000 +/- 0.000` | `+2.616 +/- 0.650` | 912 updates | 3 | in-audit | Reversed all obsolete facts, strong forgetting |
| R2 | Mixed Replay (1:1) | `feat/cl-forgetting-benchmark` | 41,729 | `0.667 +/- 0.144` (`6.152 +/- 2.775`) | `0.750 +/- 0.000` (`5.708 +/- 2.790`) | `+1.263 +/- 0.600` | `0.500 +/- 0.000` | `-0.323 +/- 0.133` | 912 updates (456 replay) | 3 | in-audit | Halves reversal & cuts forgetting vs R1 |
| R3 | Low-Rank Adapter (rank 4) | `feat/cl-forgetting-benchmark` | 1,284 | `0.667 +/- 0.144` (`6.675 +/- 3.152`) | `0.750 +/- 0.250` (`5.746 +/- 2.812`) | `+1.301 +/- 0.682` | `0.333 +/- 0.289` | `-0.214 +/- 0.459` | 912 updates | 3 | in-audit | Base trunk frozen; 3.1% trainable params |

## Wave 2 Architecture & Distributed Results

- **Revocable Modular Adapter & Reference-Routing (`feat/modular-adapter-cl`, commit `852a83e`, VPS local worktree, 81 CPU tests passing, audit `CHANGES_REQUESTED -> remediating` via `gpt-6.2-sol`):**
  - 3-seed synthetic A-revision (24 A-only updates after initial training), `modular_cl` (`6,785` trainable params) vs `tmt0` (`6,605` trainable params), explicit dependency `D -> A`:
    - Mean increase in unrelated B's NLL: `0.000 nats` (`modular_cl`) vs `8.297 nats` (`tmt0`) — **Claude audit flagged (`CHANGES_REQUESTED`, High):** print-only test lacked assertions, seed 22 contradicted propagation claim (`modular_cl` `D_revised=0` / `P=5.5e-5` vs `tmt0` `D_revised=1` / `P=0.999998`), and comparison had unmatched `modular_base_rate=0.05` trunk rate, oracle mod-4 routing, 1-token reset, and missing `validate_runtime` finiteness checks. Remediation in progress.
- **DiLoCo Multi-Peer & Quantized Pseudo-Gradients (`feat/diloco-p2p-proto`, commit `bd8e7a4`, VPS local worktree, 81 CPU tests passing, audit `CHANGES_REQUESTED (soft) -> remediating` via `gpt-6.2-sol`):**
  - 3-seed (`11, 22, 33`) synthetic byte-stream run (256 token updates/run), int8 upload + error feedback: **`143,520 B`** uploaded vs **`570,496 B`** dense (**`3.98x` compression** on smoke config; ratio approaches `4x` on full size).
  - Clean 4-peer held-out BPB (`11, 22, 33`): Mean `0.6571, 0.7330, 0.6777`; Median `0.6668, 0.7404, 0.6805` (1-peer baseline: `0.3783, 0.3259, 0.1647`).
  - Under 1 corrupted Byzantine peer (`11, 22, 33`): Naive mean exploded to `15,374,402 / 2,203,390 / 14,766,003` BPB, while trimmed mean or coordinate median held at **`0.6136 / 0.7268 / 0.7061` BPB**.
  - **Claude audit flagged (`CHANGES_REQUESTED` soft, Medium):** single `NaN`/`Inf` peer raises `ValidationError` before robust aggregator (liveness DoS), `coordinate_median` allows `N=2` with zero Byzantine tolerance, and sparse `N=1,2,3`/even-vs-odd edge coverage. Remediation in progress.
- **Input-Gated Online Trace Block `tmt1` (`feat/gated-trace-block`, commit `abe1bda`, Host R, 78/78 tests passing with isolated `g++`, audit `in-audit` via `claude-sonnet-5-5`):**
  - Max abs online eligibility gradient error: **`1.49e-8` vs unrolled BPTT**, **`1.23e-4` vs central finite differences**.
  - 3-seed comparison (`dim=32`, 2 layers, 16 held-out recall episodes / 32 BPB):
    - Seed `11`: `tmt0` `50.00%` (2d) / `31.25%` (12d) / `3.221868` BPB vs `tmt1` `31.25%` / `25.00%` / `3.209518` BPB
    - Seed `22`: `tmt0` `37.50%` (2d) / `25.00%` (12d) / `3.198680` BPB vs `tmt1` `31.25%` / `25.00%` / `3.207098` BPB
    - Seed `33`: `tmt0` `37.50%` (2d) / `18.75%` (12d) / `3.219859` BPB vs `tmt1` `62.50%` / `18.75%` / `3.245508` BPB
- **Wake-to-Sleep Consolidation & `FormatControl` (`feat/sleep-consolidation`, commit `53e7c53`, Host R, 10/10 new tests + 81/82 WSL1 without `g++`, audit `in-audit` via `gemini-4-hydrogen`):**
  - 3-seed comparison (64 slow updates, 100% starting prior accuracy; held-out prompt wrappers; Format = mean punctuation prob):
    - Seed `11` (prior / new / fmt): Online `100% / 100% / 99.7%`, CE replay `62.50% / 81.25% / 100%`, Wake-to-sleep `87.50% / 62.50% / 99.9%`, `FormatControl` `100% / 43.75% / 100%`
    - Seed `22` (prior / new / fmt): Online `87.50% / 100% / 100%`, CE replay `100% / 100% / 99.7%`, Wake-to-sleep `100% / 93.75% / 99.8%`, `FormatControl` `100% / 43.75% / 100%`
    - Seed `33` (prior / new / fmt): Online `100% / 100% / 100%`, CE replay `93.75% / 87.50% / 98.5%`, Wake-to-sleep `100% / 62.50% / 99.9%`, `FormatControl` `100% / 43.75% / 100%`
    - Summary: Wake-to-sleep matched Online mean prior retention (**`95.8%`**) and beat `FormatControl` (`43.75%`) on new facts in all 3 seeds, while trailing Online and CE replay on mean new-fact accuracy.
