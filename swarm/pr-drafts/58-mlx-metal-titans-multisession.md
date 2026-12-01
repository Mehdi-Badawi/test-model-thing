> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/mlx-metal-titans-multisession` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-compiled-3tier-multisession` `a8ed2f339bd9c90b837ee99a1a6cf3bdd5a73307`)*
> - **Commit SHA:** `690c878f87272e2f450e84671fa66b658cbe8fb2` *(final commit touches only `docs/mlx-metal-titans-multisession.md` and `docs/mlx-metal-titans-multisession-results.json`)*
> - **Cross-Family Audit Verdict:** **APPROVED WITH RESERVATIONS** (`R-AUDIT-CLAUDE-MLX-TITANS-METAL`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `4` Low**; **`203 passed, 22 skipped [Metal GPU], 0 failed in 369.90s (0:06:10)`** Host R WSL1 CPU with `PYTHONPATH=./src:.`; Apple Silicon Metal GPU run recorded **`225 passed in 50.17s`**)

# PR Title: Benchmark native Apple Silicon Metal compiled Titans with chunk checkpointing and 8-night sleep

## Summary & Honest Limitations
- Implements native chunk checkpointing (`mx.checkpoint(_titans_chunk)` keeping recurrent state attached) and benchmarks bucketed compiled Titans across `8`-night `dim=128` and `dim=256` Meta-Titans sleep curricula on Apple Silicon Metal GPU (`Device(gpu, 0)`).
- **Checkpointing Memory & Eager/Compiled Parity:**
  - Verified `<= 1e-6` full value-and-gradient parity with checkpointing on and off across both widths (`dim=128`, `dim=256`) and all `4` bucket sizes (`test_titans_chunked.py` & Metal bucket tests).
  - On a `4`-update pilot, peak allocation dropped `6,474,848,375 B -> 2,008,513,863 B` (`~69%` reduction) and runtime dropped `36.06s -> 4.50s` with max saved-tensor error `2.7e-7` across `38` leaves. Qualified batch size is `2` (`8`-presentation batching reached `2.39e-6` and is disclosed).
- **Recomputed 8-Night Evidence (`docs/mlx-metal-titans-multisession-results.json`):**
  - `20` runs, `640` arm-nights, `40,960` slow updates (`640 x 64`), `560` exact `0.0` untouched-prior drift checks (`80` night-1 nulls), and `640` `M=0` checks across `22` exit-`0` ledger processes (`0` GPU-collision offsets).
  - Exact `0` accuracy difference between eager and compiled across all `16` (`dimension x curriculum x arm x night`) combinations.
- **Speedups & Honest Weak Accuracy:**
  - Night-8 paired speedup is **`1.061 +/- 0.100x`** (`1.06x` at `dim=128`; compiled slower in `2/5` seeds) and **`1.019 +/- 0.082x`** (`1.02x` at `dim=256`; compiled slower in `1/5` seeds).
  - **Honest Weak Recall:** Night-8 sequential (`disjoint`) recall is **`55.78%`** (`dim=128`) and **`32.19%`** (`dim=256`), with revised-value recall near the `25%` chance floor — results do not establish a sequential-recall benefit from higher dimension.

## Pre-Upstream Conditions & Audit Findings (`4` Low)
1. **`L1` (Pytest Path Setting):** Bare `pytest` with `PYTHONPATH=./src` fails collection on `test/runtime/test_titans_metal.py:10` (`from scripts.benchmark_titans_metal import ...`); add `pythonpath = ["src", "."]` to `[tool.pytest.ini_options]` in `pyproject.toml` before upstream PR (`python -m pytest` and `PYTHONPATH=./src:.` already pass).
2. **`L2` (Ancestor Commit Identity):** Ancestor commits `b44d974` and `8a79fa5` carry `Mehdi Badawi <mehdibadawi@Mehdis-MacBook-Air.local>` author/committer metadata while `690c878` uses GitHub noreply; squash or rewrite onto noreply identity before any public or upstream PR.
3. **`L3` (Labeling & NLL Tolerance):** Note that doc prose uses `"sequential"` / `"conflicting"` where JSON keys use `disjoint` / `shared`, and eager vs compiled paired NLL differs by up to `3.9e-6` while accuracy is identical (`0` diff).
4. **`L4` (Compact Results JSON):** Note that `docs/mlx-metal-titans-multisession-results.json` is a `340 KB` pretty-printed summary storing `raw_sha256` hashes (not raw JSONL).

## Verification & Hygiene
- **Host R WSL1 CPU Pytest:** `203 passed, 22 skipped [Metal-gated fixtures requiring mx.metal.is_available()], 0 failed in 369.90s (0:06:10)` using `PYTHONPATH=./src:.` (`R-AUDIT-CLAUDE-MLX-TITANS-METAL`).
- **Apple Silicon Metal GPU Pytest:** Recorded `225 passed in 50.17s` (`0` failed, `0` skipped) (`MAC-W13-CODEX-MLX-TITANS-METAL`).
- **Hygiene:** Zero tracked `runs/` files (all gitignored) and zero PII or hardcoded personal paths in tracked file contents (`device` metadata contains only architecture, memory size, and MLX version).
