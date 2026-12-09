> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w62-d41-d49-i48-d52-tied-bigram-induction-soft-kv` *(local on Host R pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `3392b93dd10fe1ed9c89e905dd7fb07a18c2b48d` *(248-line / 19,860-byte report `docs/w62-d41-d49-i48-d52-tied-bigram-induction-soft-kv.md` directly over immutable freeze `e5b0c7b961ce546f799162dcdb03962260f73daa`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte non-report diff across all frozen code files; author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; clean `git status --short`; `0` tracked base seed hits on `e58ef9e9` across dev `8888001,8888012,8888023` & held-out `10001001..10001078`)*
> - **Experiment Worker (`codex`):**
>   `[R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)`
> - **Finalize Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-09T03:01:30.917Z`, settled Wake #229 `seq 1225424`):**
>   `[R-W62-FINALIZE-CODEX: Finalize Frozen Wave 62 Tied Bigram Induction Report, Evidence Checksums & Full WSL1 Pytest (e5b0c7b9, 0B Code Diff)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7fc012dfa15f4924ccd54ad11d0ad9e726af5d52083c1ce21d43a311a8a9e343)`
> - **Cross-Family Independent Audit (`antigravity/gemini-4-hydrogen`, `thought_level: high`, `full-access`, Turn 1 `2026-12-09T10:47:53Z`, settled Wake #238 `seq 1233761`; full WSL1 pytest verified & cleaned by `[R-PROBE-W238](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:92930473daf12dc526fc705376e457b346c07ed75dcbdb766692259cb080daee)` settled Wake #238 `seq 1233760`):**
>   `[R-AUDIT-GEMINI-W62-V3: Complete Independent Cross-Family Audit Report, Split Focused Pytest & Launch Full WSL1 Pytest of Wave 62 (3392b93d, freeze e5b0c7b9)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c0d6ede85ea5801bc6d560e7dd2fdd1d87345a58db37824e13b1c0d6b7debb5c)`
> - **Audit Verdict:** **`UNCONDITIONAL PASS` (`9.6/10` — `0 Blocker / 0 Major / 2 Minor / 2 Info`, `4,789 passed, 1 skipped, 1 warning in 1036.18s (0:17:16)` / `wall=1037.01 s`, `PYTEST_EXIT=0`, `SHA256_EXIT=0`, `WORKTREE_CLEAN=1` — PR Draft `#194` UNBLOCKED)**

# PR Title: `D#41 × D#49 × I#48 × D#52`: Wave 62 Tied Bigram Induction Addressing & Sharp Cosine+Sparse Routing for Soft-KV in Real `V=1,025` BPE + Tied ResHead (`n = 8`)

## 1. Summary & Held-Out Results (`10001001..10001078`, `n = 8`, `df = 7`)

Evaluates a `2 × 2` factorial (`tied_addr` bigram induction addressing `K = W_prev(older, prev)`, `Q = W_prev(prev, x)` × `sharp_sparse` cosine + sparse routing) alongside `pure_gdn_untied` and `sup_inplace_s16_reshead` in real `V = 1,025` BPE (`cabf81e4...`, `scored_tokens = 1,463`, `bytes = 3,374`) with tied ResHead on Ubuntu WSL1 CPU (`Host R`). **The primary arm (`reshead_soft_kv_s16_tied_addr_sharp_sparse`) reaches `89.29820589%` mean beyond-window recall (lags `25–156`), passing both `Holm p = 0.015625` primary contrasts and both prose `BPB` non-inferiority gates (`UCB90 <= +0.05`).**

### A. Calibration & Controls (`8888001, 8888012, 8888023` & Held-Out Sanity)

- **Development Calibration (`8888001, 8888012, 8888023`, `cal_wall_s = 536.636 s`):** Selected `b_gate = -3.0`, `lambda_bal = 0.5`, `updates = 925`, `projected_wall_seconds = 1390.3221763113772` (`ho_wall_s = 1441.008 s <= 1950 s`).
- **Adversarial & Untrained Controls:**
  - `ctrl_key_blind_full_beyond = 0.26702849389416555` (`984 / 3,685 <= 0.30`)
  - `ctrl_cutoff_beyond = 0.27598371777476255` (`1,017 / 3,685 <= 0.35`)
  - `ctrl_untrained_max = 0.328125`
  - `ho_untrained_max = 0.3333333333333333` (`< 0.45`)

### B. Primary Held-Out Results (`n = 8` Paired Seeds `10001001,10001012,10001023,10001034,10001045,10001056,10001067,10001078`)

- **Primary Arm (`reshead_soft_kv_s16_tied_addr_sharp_sparse`):**
  - **Mean Beyond-Window Recall:** **`89.29820589%`** (`6/8` seeds at `100.00%`; `10001012 = 89.95%` [`832/925`]; `10001056 = 24.44%` [`229/937`, `last_loss = 18.5503`, `in = 0.3103, mid = 0.2633, far = 0.2302, deep = 0.2286`], `1/8 <= 2/8` collapse bound — finding `m1`).
  - **Primary Contrasts (`Holm` step-down):**
    - vs `pure_gdn_untied`: **`+64.145544301 pp`** (`Holm p = 0.015625`)
    - vs `reshead_soft_kv_s16_untied_ref`: **`+64.656329533 pp`** (`Holm p = 0.015625`)
  - **Prose Non-Inferiority (`3.392248761 BPB`):**
    - `prose_ucb90` vs `pure_gdn_untied`: **`-0.111940922`** (`PASS <= +0.05`)
    - `prose_ucb90` vs `reshead_soft_kv_s16_untied_ref`: **`+0.007114207`** (`PASS <= +0.05`)
- **Factorial Synergy (`tied_addr` vs `tied_addr_sharp_sparse`):**
  - `reshead_soft_kv_s16_tied_addr` alone suffered `3/8` collapses (`10001001 = 26.02%`, `10001056 = 24.55%`, `10001078 = 24.67%`; `10001012` & `10001067` `100%`, `10001023 = 64.02%`, `10001034 = 87.72%`, `10001045 = 87.76%`), confirming that combining `tied_addr` with `sharp_sparse` routing reduced seed collapse from `3/8` to `1/8`.

### C. Parameter Count, Slot State & `step()` MACs/Token Verification

Verified across all 6 instantiated arms:

| Arm | Total Params | Backbone Params | State (`Attn / Rec`) | `step()` MACs/Token (`Pre / Attn / Rec+Head`) |
|---|---:|---:|---:|---:|
| `pure_gdn_untied` | `31,087` | `1,334` | `0 B / 448 B` | `16,044` (`1,694 / 0 / 14,350`) |
| `reshead_soft_kv_s16_untied_ref` | `16,988` | `1,459` | `1,528 B / 156 B` | `17,289` (`615 / 2,212 / 14,462`) |
| `reshead_soft_kv_s16_tied_addr` | `16,540` | `1,011` | `1,528 B / 156 B` | `17,065` (`615 / 1,988 / 14,462`) |
| `reshead_soft_kv_s16_untied_sharp_sparse` | `16,989` | `1,460` | `1,528 B / 156 B` | `17,289` (`615 / 2,212 / 14,462`) |
| `reshead_soft_kv_s16_tied_addr_sharp_sparse` | `16,541` | `1,012` | `1,528 B / 156 B` | `17,065` (`615 / 1,988 / 14,462`) |
| `sup_inplace_s16_reshead` | `16,988` | `1,459` | `1,536 B / 156 B` | `16,320` (`615 / 1,243 / 14,462`) |

### D. Minor & Info Disclosures (`B0 / M0 / m2 / I2`)

1. **`m1` Single-Seed Collapse in Primary Arm:** Primary arm collapsed on `1/8` held-out seeds (`10001056`: `229/937 = 24.44%`, `last_loss = 18.5503`), within the preregistered `<= 2/8` collapse bound (factorial `reshead_soft_kv_s16_tied_addr` without `sharp_sparse` collapsed `3/8`).
2. **`m2` `preflight_output` Standalone Path Check:** `preflight_output('/tmp/foo_w62_check_nonexistent.json')` in `src/tmt/runtime/w56_bpe_reshead_zero_pos_cue_symmetry.py#L899-L910` returns without validating `0700` directory ownership; real entrypoints `run_calibration` (`#L637-639`) and `run` (`#L906-909`) invoke `ensure_root` first and `publish` (`#L977`) rejects `/tmp` (also verified by `6/6` negative CLI `rc = 2`).
3. **`I1` Intentional Tying Parameter/MAC Asymmetry:** Tying `Q`/`K` projection reduces backbone parameters by `-448` (`1,459/1,460 -> 1,011/1,012`, `44.41%` backbone spread) and `-224` MACs/token (`17,289 -> 17,065`) while preserving `1,528 B` attention slot state parity; `pure_gdn_untied` uses `31,087` total parameters.
4. **`I2` Duplicate Helper Reference:** `src/tmt/model/w62_tied_bigram_induction_soft_kv.py#L223-L231` and `#L244-255` contain a duplicate `attention.project` inside `slot_balance`, with zero correctness impact.

---

## 2. Independent Cross-Family Audit Verification (`UNCONDITIONAL PASS`, `9.6/10`, `B0 / M0 / m2 / I2`)

- **Auditor:** `[R-AUDIT-GEMINI-W62-V3](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c0d6ede85ea5801bc6d560e7dd2fdd1d87345a58db37824e13b1c0d6b7debb5c)` (`antigravity/gemini-4-hydrogen`, `thought_level: high`, `full-access`, Turn 1 `2026-12-09T10:47:53Z`; full pytest harvested & temporary audit files cleaned via `[R-PROBE-W238](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:92930473daf12dc526fc705376e457b346c07ed75dcbdb766692259cb080daee)`).
  *(Audit chain transparency: prior blocked/paused attempts `R-AUDIT-ANTIGRAVITY-W62` quota exhausted, `R-AUDIT-OPENCODE-W62` OpenCode Go limit reached, `R-AUDIT-GEMINI-W62` & `R-AUDIT-GEMINI-W62-V2` completed cleanly into `R-AUDIT-GEMINI-W62-V3`.)*
- **Git & Freeze Integrity:** `3392b93dd10fe1ed9c89e905dd7fb07a18c2b48d` (`Report`, `+248 insertions`, `19,860 B`, BOM-free LF) over `e5b0c7b961ce546f799162dcdb03962260f73daa` (`Freeze`, `NON_REPORT_DIFF_BYTES=0`) over `e58ef9e9729b2bb5854ba57b4555a02e0a243709` (`Base`); author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `TRAILER_HITS=0`; `SEED_HITS_COUNT=0`; clean `git status --short` (`STATUS_LEN=0`, `WORKTREE_CLEAN=1`).
- **Stdlib & CLI Verification (`python3 -I`, `Ubuntu WSL1`):**
  - Independent `python3 -I` stdlib reconstruction across `48` held-out rows & `108` contrasts in `4` families (`{'primary_recall': 2, 'prose': 12, 'recall_exploratory': 91, 'recall_factorial': 3}`): `max_arm_mean_diff = 0.000e+00`, `max_stat_diff = 2.776e-17`, `max_holm_diff = 0.000e+00`; `prose_ucb90` `-0.111940922` / `+0.007114207` PASS.
  - `--mode audit --verify-report true`: `exit 0` (`Max Holm error 0`).
  - `6/6` negative CLI boundary checks: `rc = 2`.
- **Pytest Verification (`Ubuntu WSL1 CPU`, `CC=/usr/bin/gcc`, `/var/tmp/tmt-w62-final-toolchain.nvB3AM/bin/g++`, `/var/tmp/tmt-w62-audit-v2-shim/git`):**
  - Focused Wave 62 pytest (`30 passed` each): `umask 0077` `7.80 s` & `umask 0022` `2.65 s` (also `10.77 s` & `3.09 s` in finalize run).
  - Full WSL1 CPU pytest (`nice -n 10`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`): **`4,789 passed, 1 skipped, 1 warning in 1036.18s (0:17:16)` (`wall=1037.01 s`, `PYTEST_EXIT=0`, `SHA256_EXIT=0`, `WORKTREE_CLEAN=1`)**; `CLEANED_V2_TMP=1` & `NO_WSL_PROCS` verified.

---

## 3. Verified Held-Out & Evidence SHA-256 Manifest (`0` BOM, `0` CRLF, `0700` / `0600`)

Held-out manifest `/var/tmp/tmt-w62-evidence-held-out/SHA256SUMS` (`3c28060deaaa0b751facc7eeed07244b37fcf46ecd1defdfb2d88e51dbc2fd2e`, `250 B`, `3/3 OK`, `HELD_OUT_SHA_EXIT=0`) and `/var/tmp/tmt-w62-evidence` (`0700` dirs, `0600` files):

```text
417d4dd94fdd6542a9aa42074f9a49bdc6575cb71f405032a65d84c00f589264  /var/tmp/tmt-w62-evidence-held-out/held_out.json (243,244 B)
4d21730b414c16a8e0ce37e4be362bc80d334b8fbdc10411d7fd157ad4221da  /var/tmp/tmt-w62-evidence-held-out/held_out.rows.jsonl (49 lines, 177,284 B)
b682a6bb7e18c7262e852be8b7a254dfb9d5eb5e7f8d78cfa828f7cbbe28df02  /var/tmp/tmt-w62-evidence-held-out/held_out_w62.lock (420 B)
48e0a170b64a1218889012448c9e9a53f1de6908776e2f2221fb8dcee8f03810  /var/tmp/tmt-w62-evidence/calibration.json (109,208 B)
d41027ab837d6b92044ed75fc0799b1ef8c909d3457ab7987027eb8977712823  /var/tmp/tmt-w62-evidence/controls.json (30,644 B)
cabf81e4d66a7e537b8ada5093a9321db6eb8f740bad67b645ba8a9c60d2eaac  BPE merges (scored_tokens=1463, bytes=3374)
```
