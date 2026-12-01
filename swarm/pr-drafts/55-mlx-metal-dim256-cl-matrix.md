> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/mlx-metal-dim256-cl-matrix` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/modular-tbptt-cl-matrix` `70fe692c24358f2cb209f21f21cefe1a72432798`)*
> - **Commit SHA:** `3080d8bd8aaaccb3bfbba7a6ec57e25916432cd6` *(pushed on `origin`; `+89/-21` remediation over `e50a85592367d155801d10590e933fcbc5cf7e6f` with all 84 benchmark table lines preserved verbatim)*
> - **Cross-Family Audit Verdict:** **APPROVED WITH RESERVATIONS** (`R-REAUDIT-CLAUDE-MLX-DIM256`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `1` documented Low**: squash or rebase ancestor commits `84cfb17..e50a855` onto the GitHub noreply identity before public/upstream PR; **`253 passed in 523.06s (0:08:43)`** Host R WSL1 CPU)

# PR Title: Benchmark Apple Silicon Metal dim=256 and dim=128 4-layer CL matrix across 5 architectures and Modular Adapter

## Summary
- Evaluates a native Apple Silicon Metal GPU (`Device(gpu, 0)`, MLX `0.32.5`) `4`-layer continual-learning matrix at `dim=128` (`263K–266K` params, `1.17%` spread; throughput & wall time) and `dim=256` (`920K–925K` params, `0.45%` spread; full `6`-method CL recall, conditional revision, buffer payload & peak memory across `5` seeds `11..55`) using `ceonly` loss and single-character held-out wrapper probe `Rave code ->`.
- **`dim=256` Highlighted Results (Unchanged / New / Updated / Conditional-Revision %):**
  - `tmt0`: `Online 43.8 / 95.0 / 50.0 / 51.5` | `Selective LwF 51.2 / 95.0 / 50.0 / 51.7` | `10%-Buffer Hybrid 56.2 / 95.0 / 47.5 / 50.7`
  - `gdn`: `Online 46.2 / 63.8 / 50.0 / 60.1` | `Selective LwF 35.0 / 66.2 / 52.5 / 75.7` | `10%-Buffer Hybrid 48.8 / 66.2 / 47.5 / 73.8`
  - `cms`: `Online 48.8 / 53.8 / 51.2 / 68.7` | `10%-Buffer Hybrid 56.2 / 60.0 / 53.8 / 70.5`
  - `titans`: `Online 45.0 / 76.2 / 81.2 / 88.0` (`2.40 GB` peak MLX active) | `1:1 CE Replay 87.5 / 66.2 / 46.2 / 50.6` | `10%-Buffer Hybrid 61.2 / 66.2 / 70.0 / 79.5`
- **Adapter Detach Parity:** All `30/30` `dim=256` adapter method/seed runs passed `check_detach_parity` with exact **`0.0`** held-out logit difference and exact warmup parameter preservation.

## Architecture Throughput Summary (`5` Seeds `11..55`, Metal GPU `Device(gpu, 0)`)
| Architecture | `dim=128` Params | `dim=256` Params | `dim=128` LM tok/s | `dim=256` LM tok/s | `dim=128` Total Wall (s) | `dim=256` Total Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `tmt0` | `263,169` | `921,345` | `28,241 +/- 3,261` | `18,089 +/- 4,644` | `1.95 +/- 0.37` | `2.51 +/- 0.46` |
| `tmt1` | `263,681` | `920,321` | `20,446 +/- 1,733` | `16,179 +/- 1,202` | `2.52 +/- 0.45` | `2.99 +/- 0.41` |
| `gdn` | `263,177` | `921,353` | `9,519 +/- 2,673` | `9,705 +/- 445` | `5.62 +/- 2.82` | `4.63 +/- 0.21` |
| `cms` | `263,193` | `921,369` | `9,964 +/- 4,048` | `10,397 +/- 1,464` | `4.63 +/- 1.32` | `4.23 +/- 0.27` |
| `titans` | `263,181` | `921,357` | `2,117 +/- 93` | `337 +/- 253` | `19.15 +/- 0.44` | `103.59 +/- 31.37` |
| `tmt0 + Modular Adapter` | `266,249` | `925,449` | `37,555 +/- 301` | `7,075 +/- 8,912` | `1.51 +/- 0.02` | `3.79 +/- 1.69` |

## Audit Closures Verified in `3080d8b` (`M1–M3` & `L1–L6`)
1. **`M1` (Tests & Guards):** Extracted `check_detach_parity`; added CPU tests verifying exact `0.0` detach parity and base-drift failure detection, enforced `type(model.loss) is CEOnlyLoss` for Wake-to-Sleep (`test_wake_to_sleep_requires_ceonly_loss`), and added end-to-end `test_run_one_cpu_smoke` for `tmt0` and `titans`.
2. **`M2` (Wake-to-Sleep Budget & Slice Caveats):** Bold disclosure directly above the `dim=256` recall table documenting the `256` vs `4,096` (`16x` fewer) Sleep targets gap, `1,024` wake targets, and Save-only `corpus.base[:32]` / `corpus.shift[:32]` slicing.
3. **`M3` (`dim=128` & Artifact Scope):** Explicitly restricts `dim=128` to parameter counts, LM throughput, and wall time, notes aggregate-only table provenance, and notes `runs/` gitignore policy.
4. **`L1–L6`:** States `ceonly` loss, lists per-arch widths, documents `Rave code ->` wrapper probe, int32+fp16 vs 1-byte buffer accounting and `peak_mlx_active_bytes` baseline carryover, adds Titans grad-test comment, authors `3080d8b` with noreply identity, and documents the squash-before-upstream requirement for ancestor commits `84cfb17..e50a855`.

## Diff Scope & Verification
- **Diff vs `70fe692`:** `4` files changed (`+467 / -1`): `docs/mlx-metal-dim256-cl-matrix.md`, `src/tmt/runtime/metal_matrix.py`, `test/model/test_titans_block.py`, `test/runtime/test_metal_matrix.py`.
- **Full Pytest Suite:** `253 passed in 523.06s (0:08:43)` on Host R WSL1 CPU (`0` failed, `0` skipped; `R-W16-FIX-MLX-DIM256` `253 passed in 275.65s`; Metal GPU pre-remediation `249 passed`).
- **Pre-Upstream Condition (Documented `Low 1`):** Squash or rebase `84cfb17..e50a855` onto the GitHub noreply identity before opening any public or upstream PR; zero tracked `runs/` or PII in tracked file content.
