> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w29-r12-hybrid-swa-unlearning-v2` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `6ce74c0ceeed3577c64164d25187cb65b42b6952` *(Note 5 over code/test `d03dc7664b63b415f4b9897f3f1b5d0f3986fa88`, freeze `3980e5386ffd81b280f4a8ba12b67f4515b0dffa`, report helper `65c3ef135ef9bfbaeab7e034e8e8187ff0443f6c`, parent showcase `f1cbe3c451c6fe4c360a415c938842ac376d75c4`; `git diff --binary 3980e5386ffd81b280f4a8ba12b67f4515b0dffa..HEAD -- src/tmt/runtime/w29_hybrid_unlearning.py docs/w29-r12-hybrid-swa-active-unlearning-prereg.md` and `git diff --binary 65c3ef135ef9bfbaeab7e034e8e8187ff0443f6c..HEAD -- src/tmt/runtime/w29_hybrid_report.py` are both `0` bytes; `448/448` table rows byte-identical; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Round-5 Native Linux Re-Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `0` blockers)** (`VPS-REAUDIT5-CODEX-W29-R12-HYBRID-LOCK`, `codex/gpt-6.2-sol`, **`579 passed, 0 failed, 0 skipped in 402.42s`** native Linux VPS; author `R-W29-FIX5-CLAUDE-R12-HYBRID-LOCK` **`578 passed, 1 skipped`** Host R WSL1 `Ubuntu` where `renameat2(RENAME_NOREPLACE)` returns `ENOSYS` + `4` new `run_token` regression tests)

# PR Title: `I#48 / R12 / R12b`: Parameter-Matched Hybrid `tmt0x3+swa` Under Active Unlearning (`(27701..27745)`, Honest Confirmatory Null & Full Safety Invariants, `n = 5`)

## Summary & Held-Out Results (`(27701..27745)`, `n = 5`, `df = 4`, `120` Cells / `240` Cadence Rows)
Additive Wave 29 experiment testing parameter-matched (`-0.33%` spread: `228,575` hybrid vs `229,331` `tmt0`) `tmt0x3+swa` vs pure recurrent `tmt0` across `R11`, `R12`, and `R12b` gates and `4` regimes (`5x` / `10x` cadences):

- **Honest Confirmatory Null Across All 4 Preregistered Tests (`Holm m = 4`, all `p_holm = 1`):**
  - **(a) Faster `5x` contested unlearning (`P4`, `contested-fresh` `5x` R12 obsolete, hybrid minus `tmt0`):** `+0.31 pp` (`[-10.08, 10.71]`, `Holm p = 1`; both backbones near `~21%` obsolete).
  - **(b) Close R12b `5x` repeated-stale lag (`P1` DiD obsolete / `P2` DiD revised):** `P1` `+1.88 pp` (`[-8.24, 11.99]`, `p = 0.634`, `Holm p = 1`); `P2` `-1.56 pp` (`[-20.37, 17.25]`, `p = 0.829`, `Holm p = 1`). Lag persists descriptively on hybrid (R12b - R12 obsolete `+13.44 pp`, revised `-15.63 pp`, nominal `p = 0.051` / `0.044`) and `tmt0` (`+11.56 pp`, nominal `p = 0.006`, `Holm 0.295`).
  - **(c) Non-inferiority on `5x` unchanged recall (`P3`, hybrid R12b - hybrid R11 vs `-2 pp` margin):** Not established — `-2.97 pp` (`[-17.17, +11.23]`, one-sided `p = 0.571`, `Holm p = 1`; hybrid R12b unchanged `88.6%` vs R11 `91.6%`, intervals too wide at `n = 5`, `df = 4`).
- **Hard Safety Constraints Held Across Both Backbones:**
  - `0` wrong and `0` stale pooled writes in every R12 and R12b cell (`0` nonzero cells).
  - `100%` genuine edit/novel handling (`1840/1840`, `3680/3680`, `1650/1650`, `3300/3300`; spoofed regime `1840/1840` / `3680/3680` counts pooled genuine writes across the whole spoofed regime including ordinary edits and novel updates).
  - Sidecar `max_preservation_state_bytes = 885 B <= 1,024 B`; `0` replay-floor violations.

## Security & Robustness Closures (`M1a`, `M1b`, `L1` Closed) + Remaining `1 Low` Disclosure
- **Closed (`M1a`, `M1b`, `L1`):** Per-invocation `run_token` written into one-shot lock, `.resume.lock`, and `started.json` closes catchable `SIGINT` cleanup at lock-handoff and initializer-return + native `renameat2(RENAME_NOREPLACE)` / collision lock stranding without ever unlinking a preexisting foreign lock.
- **Remaining `1 Low` (Non-Blocking Disclosure, `VPS-REAUDIT5-CODEX-W29-R12-HYBRID-LOCK`):** A catchable `SIGINT` landing immediately after `staging.mkdir()` and before `_initialize_fresh_output`'s `try` cleans the one-shot lock while leaving the empty staging directory behind (so an immediate same-process retry hits `FileExistsError`), and a few bytecodes between `os.open` lock creation and `acquire_*`'s guarded `try` plus uncatchable `SIGKILL`/OOM/power loss remain outside Python handler coverage.

## Held-Out & LF SHA-256 Manifests (`d03dc7664b63b415f4b9897f3f1b5d0f3986fa88` / `6ce74c0ceeed3577c64164d25187cb65b42b6952`)
- **Held-out JSON SHA-256 (`(27701..27745)`):**
  - `1ade8318c6c7aa40718ec212657da22c93b9d405599700eafc21a8050b4fb313`  `held-out-27701.json`
  - `55f57bf93986bf96122f42f43fdab1b4f7af36f91a5fbbc53763ca2af13cc118`  `held-out-27712.json`
  - `109bb3aa1860092b06610aa9f2b3ceb725df5a2d498493af564f0db92243c4eb`  `held-out-27723.json`
  - `5478665af93fd354efc483780aec3919e9c8bc46df3180c8bc0549c7bb944975`  `held-out-27734.json`
  - `320bfac7f52e2ee7dd8736aecd168158770866c41a35c9d08aefe9057a3da6ee`  `held-out-27745.json`
- **LF SHA-256 at `d03dc7664b63b415f4b9897f3f1b5d0f3986fa88`:**
  - `src/tmt/runtime/w29_hybrid_report.py`: `cf0019dac3c537ff5ea77cd567d97de3074bc97295ad299306b03b0b9cbb8e42`
  - `scripts/run_w29_hybrid_r12_unlearning.py`: `1c8a5c4b2dfdbc8914348515723792a1e0409d1e8ae36ebd4f05a417931d9f6b`
  - `test/runtime/test_w29_hybrid_r12_unlearning.py`: `9244b60767f2b36cf5172226ac187f0b38f42d054382b2c9620c1c135e68a881`
  - `docs/w29-r12-hybrid-swa-active-unlearning.md` *(before Note 5 heading)*: `9330f38bd1102df7da3bd0c90603db81d13ea992e32fe703ea6df30b0cc3802b`
