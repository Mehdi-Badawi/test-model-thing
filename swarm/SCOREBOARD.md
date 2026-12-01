# TMT Continual Learning Swarm Scoreboard

Single source of truth for throughput, continual learning, and architecture experiments on `Mehdi-Badawi/test-model-thing`.
All runs record matched wall-clock/update budgets, multi-seed variance (`mean +/- SD`), and `FormatControl` separation.
Negative and null results are preserved honestly.

## Throughput & Platform Baselines

| Row | Branch / Config | Block | Batch `(B, T)` | Params | Device / Backend | Tokens/s | Eval BPB | Wall Clock (s) | Audit Status | Notes |
|---|---|---|---|---:|---|---|---:|---:|---|---|
| T0 | `experiments` baseline | `tmt0` | `(1, 1)` | TBD | TBD | TBD | TBD | TBD | baseline | Pending Wave 1 measurement |

## Continual Learning & Forgetting Scoreboard

| Row | Method / Block | Branch | Params | CL New/Changed | CL Unchanged/Retained | Forgetting Delta | Obsolete Reversal | FormatControl Delta | CoLA MCC | Compute (updates / wall s) | Seeds | Audit Status | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| R0 | Untouched / Frozen | `feat/cl-forgetting-benchmark` | TBD | TBD | TBD | 0.0 | TBD | — | TBD | 0 / 0s | 3 | pending | Reference floor |
| R1 | Continued Online Training | `feat/cl-forgetting-benchmark` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 3 | pending | Plain online baseline |
| R2 | Mixed Replay (1:1) | `feat/cl-forgetting-benchmark` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 3 | pending | Matched-budget replay |
| R3 | Low-Rank Adapter (LoRA-style) | `feat/cl-forgetting-benchmark` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 3 | pending | Parameter-efficient baseline |
