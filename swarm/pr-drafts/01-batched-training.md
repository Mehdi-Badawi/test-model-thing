> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/batched-training` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `da6a211cbc5a7a52b2cb21a5573f3be2b72eb4ee`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium, 4 Low notes)

# PR Title: Add backward-compatible batched `(B, T)` windowed training and Block contract

## Summary
- Adds configurable batched windowed training (`--batch-size`, `--seq-len`, defaulting to `(1, 1)`) while preserving bit-exact scalar `(1, 1)` parity across parameters, gradients, sparse eligibility traces, optimizer state, and `loss.jsonl`.
- Carries per-lane sparse eligibility traces across `B > 1` with one optimizer update per `(B, T)` window and clean remainder/short-document handling.
- Preserves Checkpoint Version 2 compatibility in both directions (single-lane runtime state from lane 0, resuming batched or scalar checkpoints with or without overriding window shape).

## Verification
- **CPU Suite:** `97 passed` (including all 72 original baseline tests and independent cross-check probes vs `experiments`).
- **RTX 2060 SUPER (`Device(gpu, 0)`):** `63 passed`, including exact seeded determinism at `(32, 16)`.
- **Independent Audit Probes Verified:**
  - `(1, 1)` bitwise parity across 172 checkpoint tensors (`tmt0` and `ceonly` losses, initial + resume).
  - Gradient & trace parity for `(B=1, T=5)` vs scalar `train_step` (`~1.8e-7`), and per-lane isolation across `(B, T) in {(3,4), (1,4), (4,1), (2,2)}`.
  - Bidirectional checkpoint v2 compatibility and CLI invalid-value validation.

## Reproducible Throughput Microbenchmark (`dim=64`, `layers=2`, 2,048 synthetic byte tokens, seed `11`)
| Backend | `(B, T)` | Tokens/s | Speedup vs `(1, 1)` | Wall Clock (s) | Optimizer Updates | Eval BPB |
|---|---|---:|---:|---:|---:|---:|
| GPU (`Device(gpu, 0)`) | `(1, 1)` | 76.95 | 1.0x | 26.62 | 2,048 | 1.719 |
| GPU (`Device(gpu, 0)`) | `(16, 16)` | 2,462.98 | 32.0x | 0.83 | 8 | 5.383 |
| GPU (`Device(gpu, 0)`) | `(32, 16)` | 10,125.33 | 131.6x | 0.20 | 4 | 6.957 |
| CPU | `(1, 1)` | 235.48 | 1.0x | 8.70 | 2,048 | 1.719 |
| CPU | `(16, 16)` | 8,017.94 | 34.0x | 0.26 | 8 | 5.383 |
| CPU | `(32, 16)` | 8,824.05 | 37.5x | 0.23 | 4 | 6.957 |

*(Eval BPB differences reflect fixed token budget with fewer optimizer updates at larger window sizes rather than degradation at equal update budgets.)*

## Transparent Notes / Pre-Open Checklist for Maintainer Review
- `runtime.py:generate` also fixes default `temp == -1.0` temperature validation (unrelated minor bug fix discovered during testing; call out or split if preferred).
- `window_sizes` validates positivity (`>= 1`) without an arbitrary upper cap.
- Six source files include trailing newline normalization in the diff (consider cleaning cosmetic EOF whitespace if desired before opening).
