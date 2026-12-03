> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w33-d51-d47-pipeline-activation-byzantine` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `e445bf6e6cfecc21ea5b153c27e7385409e1f3bb` *(remediation over `f4eee80a473cbb6c26b1d38f6e075d6dcb83354a` and freeze `5c7bf9d4d5a3d3ab2034c2e25145582a6347a8ec`; `git diff --binary 5c7bf9d4d5a3d3ab2034c2e25145582a6347a8ec..HEAD -- docs/w33-d51-d47-pipeline-activation-byzantine-prereg.md` is `0` bytes; all held-out numeric table rows byte-identical to `f4eee80a`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`VPS-REAUDIT-CLAUDE-W33-D51-D47-BYZANTINE`, `claudeAgent/claude-sonnet-5-5`, **`1,003 passed, 0 failed, 0 skipped in 491 s`** VPS Linux CPU; author `R-W33-FIX-CODEX-D51-D47-BYZANTINE-M1M2` **`1,003 passed`** Host R WSL1 `Ubuntu`)

# PR Title: `D#51 x D#47`: Byzantine Pipeline Activation Verification (`100.0%` Full-Reexec Recovery vs Spot-Checks, `n = 8`)

## Summary & Held-Out Results (`(41101..41178)`, `n = 8`, `df = 7`, `4` Workers, Nice `10`, Wall `700.3 s` Host R)
Additive Wave 33 benchmark testing inter-stage forward activation verification across `4` parameter-matched pipeline cells (`tmt0x6+swa_rear_salience_kv/1-1-2-4` & `2-1-2-3` [`28,616` backbone / `24,081` local heads / `52,697` total], `tmt0x7+swa/1-1-2-4` & `2-1-2-3` [`28,305` backbone / `25,635` local heads / `53,940` total]; **`1.10%`** backbone spread `<= 2.00%`, `6.45%` local-head spread, `2.36%` total spread):

- **Attack Detection & Recovery (`336` attacked transfers/cell; `4,032` clean full-reexec messages):**
  - **`full_stage_reexec` (`1.61x` avg wall ratio):** Detected **`100.0%` (`336 / 336` per cell)** malicious transfers across all `4` attacks (`sign_flip`, `scale_10x`, `stealth_0.2x`, `post_commit_equivocation`) and recovered exact clean prose BPB & recall (`0 / 672` false rejects).
  - **`commit_only`:** Detected **`100.0%` (`336 / 336`)** `post_commit_equivocation`, while accepting **`100%` (`0 / 336`)** binding-consistent corrupted payloads.
  - **Stochastic Spot Checks (`p = 0.10 / 0.25 / 0.50`):** Pooled detection rates **`9.2% / 25.5% / 50.9%`** at avg forward wall ratios **`1.09x / 1.19x / 1.34x`** with **`0`** false rejects across all honest transfers.
- **Unverified Quality Degradation & Honest Baseline Notes:**
  - Unverified prose BPB increased **`+8.69–13.22`** (`sign_flip`), **`+9.49–11.69`** (`scale_10x`), and **`+0.61–0.76`** (`stealth_0.2x`).
  - Clean baseline recall sat at **`24.5%–29.4%`** against `25%` 4-choice chance (`53` BPB and `0` recall contrasts Holm-significant at pooled `alpha = 0.05`); recall contrasts should be interpreted in light of that low clean baseline.
- **Replica Determinism & Decoupled Gradient Check:**
  - **`0 / 27,734`** audited honest replica transfers differed across `233,061,552` fixed-point scalars (`int64` rounded from `hidden.astype(float32) * 2^20`).
  - All **`3,840 / 3,840`** decoupled training steps (`23,040` receiving paths) recorded max absolute receiving-activation gradient `0.0`.

## Closures (`M1`, `M2`, `L1`, `L2`, `L3` Closed & Verified `0/0/0/0`) + Disclosures
- **`M1` (Closed + Honest Disclosure):** Added a non-tautological **parameter-closure upstream gradient verifier** (rebuilding stale forward inside a differentiated closure over upstream stage parameter trees, plus finite Stage `0` / own-stage input parameter, loss, post-clip grad, and updated-parameter checks), while explicitly disclosing that the frozen `3,840/3,840` held-out run checked only `_receive` `stop_gradient`-detached activations and was not rerun.
- **`M2` (Closed):** Hardened Python `run('held_out', ...)` BEFORE `acquire_lock`: validates canonical/non-`..`/non-symlink lock paths, `workers` & `nice` exact types/bounds, `HEAD^ == BASE` (`5c7bf9d4`) & clean tree/freeze SHA, and pre-existing output collision (`FileExistsError`). *(Module constants `HP`/`HELDOUT_SEEDS` are not function arguments.)*
- **`L1–L3` (Closed):** Documented `float32`-ulp effective resolution at `|x| >= 16` (`0/27,734` exact integer parity on identical Host R hardware), clarified that each downstream spot check verifies a transfer only against its received input (binding-consistent upstream corruption is caught only if that upstream transfer is itself selected), added clean CLI atomic `os.link` `FileExistsError` exit code `2` with temp cleanup and no traceback, and derived workers/niceness dynamically (`HEAD^ == BASE` for `held_out` vs any-commit `report` mode). Analytic constraint counts (`348K–777K` constraints/transfer) apply to a hypothetical forward TMT0 scan arithmetic model — no real ZK circuit, prover, or verifier was constructed.

## Host R Artifact & Post-Audit LF SHA-256 Manifest (`5c7bf9d4` -> `e445bf6e`)
- **Host R Artifact (`/var/tmp/tmt-w33-d51-d47-pipe-byz/held_out.json`):** `06cd9339ddf0a04cdd75e93b27d3d88d6921f6fe5b59612285535717e976b79b`
- **Verified Post-Audit LF SHA-256 Digests (`4/4`):**
  - Pre-note `docs/w33-d51-d47-pipeline-activation-byzantine.md` prefix: `ddaed16bdaee7bc1ffc647c137d7f5e257bc56b14bd1cd8ab4e651185dfb6d88`
  - `scripts/w33_pipeline_byzantine_run.py`: `1cd2f465e2c19b011216b7e87f94a7ac6234f67d60fefe29d104c5f1960551c8`
  - `src/tmt/runtime/w33_pipeline_activation_byzantine.py`: `bb59372b7a06becfbcb23d4f3e5af0d1bbe4b43db079f28d97a72078cde40a70`
  - `test/runtime/test_w33_pipeline_byzantine.py`: `296c44023f578aad1d8a6433cd59506470e7b5d4308a051a2fc11d18f96a915f`
