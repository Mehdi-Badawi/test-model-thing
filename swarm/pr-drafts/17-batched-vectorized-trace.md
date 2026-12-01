> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/batched-vectorized-trace` (local commit stacked on `origin/feat/batched-training` @ `da6a211`; push/sync branch to `Mehdi-Badawi/test-model-thing` before opening) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `5ab99a2da8c9b622119fd0f44a93d210adf88a3b`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium, 3 Low / 1 Info caveats)

# PR Title: Vectorize batched `(B, T)` per-token trace loop via compiled 16-token chunks and validation bounds

## Summary
- Eliminates repeated Python dispatch and per-step sparse index reconstruction inside batched `(B, T)` windowed training (`da6a211` baseline) without altering floating-point reduction order:
  - Compiles recurrent `(B, T)` steps in `16`-token chunks (`_recurrent_chunk`), concatenates per-token gradients in a single op, and shares sparse eligibility trace indices across layers with matching layouts.
  - Reduces Python call count by **`33–39%`** across `(8, 16)`, `(16, 16)`, and `(32, 16)` shapes while remaining **bit-exact** against `da6a211`.
  - Adds clean positive-integer validation bounds enforcing `batch_size * seq_len <= 65536` on both configuration validation and CLI arguments.

## Verification
- **Full Pytest Suite:** `119 passed in 7.70s` (independent CPU audit; up from `97` on `da6a211`).
- **Bit-Exact Cross-Revision Parity vs `da6a211` (Audit Verified):**
  - **32 / 32 shape configs BITEXACT (`worst abs diff = 0`)** across both `tmt0` and `ceonly` over `(1,1), (1,5), (3,4), (4,1), (2,2), (8,16), (16,16), (32,16)` and chunk-boundary widths `T ∈ {15, 16, 17, 31, 32, 33, 48, 65}` with mixed lane lengths (including `0`), lane resets, and stop tokens (`256`).
  - **End-to-End `TrainingRun` & CLI `--resume` Cross-Compatibility:** All 4 cross-revision phase pairings (`base→base`, `base→head`, `head→base`, `head→head`) with shape change (`B=3 -> B=2`, `T ∈ {4, 17}`, BPE enabled) produced bit-identical checkpoints and identical `loss.jsonl` metrics (excluding timing fields).
  - **Boundary Guards:** Rejected invalid `batch_size * seq_len > 65536`, non-positive ints, bools, floats, and huge ints cleanly on both config and CLI while permitting `(1, 65536)`, `(65536, 1)`, and `(256, 256)`.
- **Throughput Caveat (Conservative Wording from Audit):**
  - On quiet single-core runs, `5`-run medians improved `tmt0 (8,16)` `1.218x` (`4,342 -> 5,289 tok/s`) and `tmt0 (16,16)` `1.239x` (`6,258 -> 7,753 tok/s`). On a noisier loaded shared CPU audit (`--runs 7` / `--runs 15`), gains measured **`1.06–1.23x`** (`~1.2x` on `--runs 7`) for `tmt0 (8,16)`, **`0.97–1.19x`** for `tmt0 (16,16)`, and neutral (`0.86–1.14x`) for `ceonly` (because MLX `mx.compile` savings vary with runtime contention and loss path). Describe CPU speedup conservatively as **"up to ~1.2x on `tmt0` (8,16)"**.

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Compatibility note)* Previously saved checkpoints with `batch_size * seq_len > 65536` now fail config validation on load under the stricter `<= 65536` safety bound (intended guard; document in PR description).
2. *(Informational)* `_recurrent_chunk` compiles once per `(chunk_len, B, dim)` shape, adding at most `16` remainder cache entries per batch size.
