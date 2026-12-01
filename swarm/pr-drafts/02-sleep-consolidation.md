> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/sleep-consolidation` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `53e7c53ff31b23e576f8a694d91bc6eda542d818`
> - **Cross-Family Audit Verdict:** **APPROVE** (`gemini-4-hydrogen`, 0 Critical / 0 High / 0 Medium, 2 Low notes)
> - **Follow-On Research:** Iteration #2 (`feat/sleep-consolidation-v2`) is evaluating surprise-gated anchor weighting to improve novel-fact absorption alongside prior retention.

# PR Title: Add wake-to-sleep episodic consolidation with arrival-logit KL anchor and FormatControl

## Summary
- Implements a modular wake/sleep continual learning runtime (`src/tmt/runtime/consolidation.py`) integrating cleanly with `Model`, `TrainingRun`, and `checkpoint`:
  - **Wake Phase (`wake_step`):** Adapts only a lightweight residual decoder while keeping slow model parameters and slow optimizer state isolated (`model.snapshot()` / `model.restore()`).
  - **Bounded Episodic Memory (`EpisodicMemory`):** Deterministic Algorithm R reservoir sampling storing bounded episodes with FP16 teacher & arrival logits.
  - **Sleep Phase (`sleep`):** Consolidates into slow weights via experience replay + forward KL distillation against post-adaptation teacher logits + KL anchor against pre-adaptation arrival logits, with rollback safety on exception and clearing of the fast residual on completion.
  - **`FormatControl` Verification:** Immutable snapshot of prior episodes prior to stream shift so sleep over prior clauses separates surface calibration/formatting shifts from genuine factual acquisition.
- Checkpoints save and restore both the episodic reservoir (`c.*` tensors) and active fast residual cleanly.

## Verification
- **Full Pytest Suite:** `82 passed in 8.87s` (all 72 original baseline tests + 10 new consolidation tests in `test/runtime/test_sleep_consolidation.py`).
- **Matched-Budget 3-Seed Sequential Forgetting Comparison (`seeds=[11, 22, 33]`, 64 slow updates per arm, 100% starting prior accuracy):**

| Seed | Arm | Prior Facts | New Facts | Format Confidence |
|---:|---|---:|---:|---:|
| 11 | Online | 100.0% | 100.0% | 99.7% |
| 11 | CE replay | 62.5% | 81.2% | 100.0% |
| 11 | Wake-to-sleep | 87.5% | 62.5% | 99.9% |
| 11 | `FormatControl` | 100.0% | 43.8% | 100.0% |
| 22 | Online | 87.5% | 100.0% | 100.0% |
| 22 | CE replay | 100.0% | 100.0% | 99.7% |
| 22 | Wake-to-sleep | 100.0% | 93.8% | 99.8% |
| 22 | `FormatControl` | 100.0% | 43.8% | 100.0% |
| 33 | Online | 100.0% | 100.0% | 100.0% |
| 33 | CE replay | 93.8% | 87.5% | 98.5% |
| 33 | Wake-to-sleep | 100.0% | 62.5% | 99.9% |
| 33 | `FormatControl` | 100.0% | 43.8% | 100.0% |

- **Honest Summary:** Wake-to-sleep matched Online on mean prior retention (**95.8%**) and outperformed `FormatControl` (`43.8%`) on new facts across all 3 seeds, while trailing Online and CE replay on mean new-fact accuracy (`72.9%`) due to the uniform arrival-logit KL anchor pulling toward pre-adaptation guesses on novel episodes (addressed in follow-on Iteration #2).

## Audit Notes
- Minor Low notes from audit: loop variable shadowing at `runtime.py:347` and one redundant lazy `mx.softmax` in `Model.step` when `fast=True` (already scheduled for cleanup in follow-on branch).
