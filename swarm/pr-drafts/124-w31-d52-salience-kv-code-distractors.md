> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w31-d52-salience-kv-code-distractors` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `fca6b5d6dbe6879777be7040fa818bc4915bed0e` *(docs-only disclosure remediation over `24327c8572963970a019a8aea725ba7c1a8ef83d` and freeze `427c5ffa34f8d3641e1fc73fbb4c1967543a4f3d`, base `origin/feat/w30-d52-salience-kv-overload-multibind` @ `21b793934c2652a5bec8c69988414e2eb30028b7`; `git diff --binary 427c5ffa34f8d3641e1fc73fbb4c1967543a4f3d..HEAD -- src/ test/ scripts/ docs/w31-d52-salience-kv-code-distractors-prereg.md` is `0` bytes; `268/268` Markdown table rows unchanged; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`VPS-REAUDIT-CLAUDE-W31-D52-CODE-DOCS`, `claudeAgent/claude-sonnet-5-5`, **`341 passed, 0 failed, 0 skipped`** VPS Linux CPU; `M1–M2` & `L1–L3` closed; pre-note LF SHA-256 `a8481e7863cab93da2418ea5bf71b076a9c8264df655327594c6402283f10123`; Codex author `341 passed` Host R WSL1 `Ubuntu`)

# PR Title: `D#52`: Supervised Sparse Admission & Margin-Gated Overwrite Under Code-Snippet Distractors (`0% / 15% / 40%`, `n = 8`)

## Summary & Held-Out Results (`(28601, 28612, 28623, 28634, 28645, 28656, 28667, 28678)`, `df = 7`, `32` fits, `73,728` probes, `23.54 min`, `--workers 4`, `nice -n 10`, `/var/tmp/tmt-w31-d52-code-distractors-21b79393.lock`)
Additive Wave 31 benchmark (`src/tmt/model/w31_salience_sparse.py`, `src/tmt/runtime/w31_code_distractor_benchmark.py`, `scripts/run_w31_code_distractors.py`, `test/runtime/test_w31_code_distractors.py`) testing whether adding sparse admission/write regularization and margin-gated overwrite prevents distractor flooding under `0.00 / 0.15 / 0.40` synthetic Python code-snippet distractor ratios at **`0.24%` parameter spread** (`Dense = 42,545`; `Salience / Overwrite / Sparse = 42,646` each):

- **Supervised `Sparse` Arm (`100.00%` Recall & `0 / 292,429` Code Writes):**
  - Achieves **`100.00%`** K = 8, K = 16, latest, and unrevised recall with **`0.00%` obsolete intrusion** across all three distractor ratios (`0.00 / 0.15 / 0.40`).
  - Admits **`0 / 98,266` (`0.00%`)** code-origin writes at `15%` and **`0 / 194,163` (`0.00%`)** at `40%` (`0 / 292,429` pooled), **`0`** displaced definitions, and **`100.00%`** definition write rate.
- **Unsupervised Baselines (`Salience` vs `Overwrite`) & Honest Load-Interaction Finding:**
  - At `0.40` code ratio: `Salience` hits `51.63%` K = 16 / `51.17%` latest / `33.14%` obsolete (`21,928 / 194,163 = 11.29%` code writes, `2,066` displaced definitions); `Overwrite` hits `71.09%` / `71.74%` / `13.35%` (`100,723 / 194,163 = 51.88%`, `10,907` displaced; `+20.57 pp` latest `p_holm = 0.1057`, `−19.79 pp` obsolete `p_holm = 0.007294`, joint criterion = **`No`** across all `3` ratios: `0.00 / 0.15 / 0.40`).
  - Neither baseline degraded across ratios (`Holm p >= 0.44`; at `0.40`, latest recall moved `−0.07 pp` for `Salience` and `−0.78 pp` for `Overwrite`), and `Overwrite` already failed the joint criterion at `0%` code.

## Scope & Post-Audit Disclosure Summary (`M1–M2` & `L1–L3` Closed)
1. **`M1` (Supervision asymmetry):** `Sparse` received **oracle training-time layout supervision** (ground-truth `is_definition` positions and key-identity margin targets) whereas `Salience` and `Overwrite` were unsupervised; there is **no ablation isolating architecture from supervision**, and **`0` evaluation-time label leakage** (unsupervised regularization is studied separately in Wave 31/32).
2. **`M2` (Ratio invariance & byte-class separability):** Clarifies that baseline degradation across code ratios is non-significant (`Holm p >= 0.44`), so the `Sparse` advantage is constant across ratios rather than code-load-specific, and that synthetic code distractors contain no `~`, `?`, newline, or uppercase letters.
3. **`L1–L3`:** Pooled code-origin write denominator stated (`0 / 98,266 + 0 / 194,163 = 0 / 292,429`), per-metric `18`-test Holm pooling clarified, and `0B` freeze diff + `a8481e78...` pre-note LF SHA-256 documented.

## LF-Normalized SHA-256 Digest Manifest (`427c5ffa34f8d3641e1fc73fbb4c1967543a4f3d`, `5/5` Verified)
- `src/tmt/model/w31_salience_sparse.py`: `ed508ff57ee94cc0bc8038afb7989ff924f32fa781f7f069678b4b5eec682d9c`
- `src/tmt/runtime/w31_code_distractor_benchmark.py`: `9286975344eb94389d9e8704d0612a6ac0196f6abdfd889c6f931e33317534ff`
- `scripts/run_w31_code_distractors.py`: `23a7ae141ac2260b7d30024d99ba88c93e5563804e1ec14ff04414fa6157678c`
- `test/runtime/test_w31_code_distractors.py`: `9426d0bdc2f0c6ea8cd7af477c2a8c0650e270722dfdc982280c6a58ce308a3d`
- `docs/w31-d52-salience-kv-code-distractors-prereg.md`: `4b993abe28f7d5230090c2de9e106dc0eb0c0883ccafa142929c94431bd636b9`
