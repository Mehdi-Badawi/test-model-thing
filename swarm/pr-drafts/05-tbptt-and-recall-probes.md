> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/tbptt-and-recall-probes` (local commit pending push/sync to `Mehdi-Badawi/test-model-thing`) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `3f8ada63ea711d428f196d3eb4d41c64aae43888`
> - **Issue Reference:** Addresses Issue `#23` recall/tracking probes + windowed TBPTT
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 2 non-blocking Medium notes, 5 Low notes)

# PR Title: Add windowed TBPTT (`--tbptt-window`) and Issue #23 induction & state-tracking recall probes (`tmt probe`)

## Summary
- Adds configurable windowed truncated backpropagation through time (`--tbptt-window` in CLI/training/checkpoint config) alongside the default online eligibility-trace path (`tbptt_window=1`):
  - `tbptt_window=1` preserves exact `train_step` online loss, logits, snapshot, and trace parity against `experiments`.
  - `tbptt_window > 1` detaches recurrent state at window boundaries (`mx.stop_gradient`), unrolls `forward_from_state`, differentiates the window loss with `mx.value_and_grad`, and commits state with empty traces so online eligibility traces are not double-applied.
  - Enforces document-boundary and window-length validation and stores `tbptt_window` across checkpoint save/resume (including changing window size on resume).
- Adds seeded deterministic **Issue #23 recall & tracking probes** (`src/tmt/runtime/recall_probes.py` and `tmt probe` CLI command):
  - Evaluates hot vs length-matched cold-decoy continuation NLL (`gain_bpb`) on 48-byte induction needles while restoring caller recurrent state around `score_trial`.
  - Evaluates multi-item state-tracking top-1 accuracy (with conservative `<=` tie handling).

## Diff Scope vs `experiments`
- Touches `cli.py`, `commands.py`, `handlers.py`, `commands.md`, `blocks.py`, `model.py`, `checkpoint.py`, `runtime.py`, `recall_probes.py`, and new tests including `test/model/test_tbptt.py`.

## Verification
- **CPU Pytest Suite:** `85 passed in 3.88s` (`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ... -p no:cacheprovider`).
- **End-to-End CLI Audit Check:** Verified `train --tbptt-window 4`, `--resume --tbptt-window 2`, `--resume` retention, and `tmt probe` JSON output cleanly.

## Honest Smoke Benchmark Results & Transparent Notes from Audit
At fixed **2,048-target** smoke budgets across seeds `[11, 22, 33]` *(note: different `K` values take different numbers of optimizer steps under a fixed target token budget)*:
- **Issue #23 Induction Needle `gain_bpb` (negative values slightly favor cold decoy over hot needle on small smoke runs):**
  - `Online (K=1)`: `-0.00181` (6-byte cue) / `-0.00251` (16-byte cue)
  - `TBPTT K=4`: `-0.00338` (6-byte cue) / `-0.00389` (16-byte cue)
  - `TBPTT K=8`: `-0.00143` (6-byte cue) / `-0.00205` (16-byte cue)
  - `TBPTT K=16`: `-0.00500` (6-byte cue) / `-0.00867` (16-byte cue)
- **Multi-Item State-Tracking Top-1 (`2 / 4 / 8` items):**
  - `Online (K=1)`: `61.1% / 30.6% / 18.1%`
  - `TBPTT K=8`: `61.1% / 27.8% / 12.5%`
- **Audit Notes / Pre-Open Checklist:**
  - *(Medium #1)* Negative smoke gains are documented transparently here rather than inside `commands.md`.
  - *(Medium #2)* `test_gradients_flow_within_window_and_stop_at_boundary` verifies active embedding gradient rows and cross-boundary gradient stopping; adding a finite-difference magnitude check is a useful optional follow-up.
  - *(Low notes)* `tmt probe --data` assumes caller supplies held-out text; decoy overlap with continuation is theoretically unchecked; BPE splits cue vs continuation across merge boundaries compared to history; six modified files have minor EOF newline diffs; resuming `K>1` from `K=1` leaves unused old traces in state until `reset()`.
