> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/sleep-consolidation-v2` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `02bc35ce6cace57002f0b63d534d4e1e05c82b41`
> - **Cross-Family Audit Verdict:** **APPROVE** (`gemini-4-hydrogen`, **0 Critical / 0 High / 0 Medium / 0 Low**)
> - **Note for Maintainer:** Extends `feat/sleep-consolidation` (`53e7c53`, Draft #2); open either #2 or this combined #10 (supersedes #2).

# PR Title: Add wake-to-sleep episodic consolidation with uniform & surprise-gated arrival-logit KL anchors and `FormatControl`

## Summary
- Implements wake-to-sleep consolidation (`src/tmt/runtime/consolidation.py`) integrated cleanly with `Model`, `TrainingRun`, `blocks`, and `checkpoint`:
  - **Wake Slow-Weight Isolation (`wake_step`):** Adapts only a lightweight residual fast decoder while keeping slow model parameters and slow optimizer state isolated (`model.snapshot()` / `model.restore()` in `finally`).
  - **Bounded Episodic Memory (`EpisodicMemory`):** Deterministic reservoir storage keeping FP16 teacher and arrival logits.
  - **Uniform & Opt-In Surprise-Gated KL Sleep Anchors:** Consolidates during sleep via replay + post-adaptation KL distillation + arrival-logit KL anchor, supporting both default `uniform` weighting and opt-in `surprise_gated` weighting (`temperature=1.0`), with exception-safe rollback and fast-residual cleanup.
  - **`FormatControl` Verification:** Immutable snapshot prior to novel arrivals; leakage tests verify identical slow weights, optimizer state, and sleep metrics with and without novel exposure.
- Fixes both Low audit notes from v1 (`nll_name` loop-variable shadowing cleanup in `runtime.py` and eliminating duplicate `mx.softmax` in `Model.step`).

## Diff Scope vs `experiments`
- 7 files changed (`719 insertions(+), 12 deletions(-)`): `README.md`, `src/tmt/model/blocks.py`, `src/tmt/model/model.py`, `src/tmt/runtime/checkpoint.py`, `src/tmt/runtime/consolidation.py`, `src/tmt/runtime/runtime.py`, `test/runtime/test_sleep_consolidation.py`. `LICENSE.md` untouched.

## Verification & Reproducible 3-Seed Results (`seeds=[11, 22, 33]`, 64 Slow Updates/Arm)
- **Full Pytest Suite:** `93 passed in 22.51s` (independent cross-family audit re-run).
- **Harder Scoped-Overlap Stream** (4 of 8 subjects reused with flipped labels under distinct scope; prior accuracy starts at `100%`; `online` collapses by `62.5–87.5 pp`):

| Arm | Seed 11 (Old / New / Fmt) | Seed 22 (Old / New / Fmt) | Seed 33 (Old / New / Fmt) | 3-Seed Mean (Old / New) |
|---|---:|---:|---:|---:|
| `online` | `25.0% / 100.0% / 100.0%` | `37.5% / 100.0% / 99.7%` | `12.5% / 100.0% / 99.9%` | **`25.0% / 100.0%`** |
| `replay` (CE) | `50.0% / 62.5% / 100.0%` | `62.5% / 75.0% / 97.0%` | `75.0% / 50.0% / 99.8%` | **`62.5% / 62.5%`** |
| `consolidation_uniform` | `75.0% / 75.0% / 100.0%` | `75.0% / 62.5% / 99.4%` | `87.5% / 50.0% / 99.8%` | **`79.2% / 62.5%`** *(Pareto-dominates `replay`!)* |
| `consolidation_surprise_gated` | `87.5% / 62.5% / 100.0%` | `75.0% / 62.5% / 98.8%` | `87.5% / 50.0% / 99.5%` | **`83.3% / 58.3%`** *(highest prior retention)* |
| `FormatControl` | `100.0% / 18.8% / 100.0%` | `100.0% / 12.5% / 99.5%` | `100.0% / 37.5% / 100.0%` | `100.0% / 22.9%` |

- **Original Stream Means (`3 seeds`, preserved honestly):** `online` `95.8% / 100.0%`, `replay` (CE) `85.4% / 89.6%`, `consolidation_uniform` `95.8% / 72.9%`, `consolidation_surprise_gated` `79.2% / 68.8%`, `FormatControl` `100.0% / 43.8%` (`consolidation_uniform` remained stronger on both means in the low-interference regime, whereas `consolidation_surprise_gated` gave the highest retention under strong scoped interference).

## Transparent Notes / Pre-Open Checklist for Maintainer Review
- Cross-family audit completed with **0 Critical, 0 High, 0 Medium, and 0 Low findings**; zero blockers remain.
