> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w105-pr62-pr63-i61-i48-bptt-vs-staleness-hybrid-decomp` *(local on Host R `DESKTOP-RQ4U46R` `C:\Users\hbada\.t3\worktrees\test-model-thing\feat-w105-pr62-pr63-i61-3470a89cd03d6dd9` pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit Chain:** Head `f263f3c32712c3e7bc10d895f0260ff8323421ae` (`R-W105-FIX-CODEX`) -> `aad52119dfb8d6d854a0e5a7de9edeff03aae218` (*report*, `R-W105-V2-CODEX`) -> Freeze `7cfa86d6e5032308b9fca95af9116cc431a16dd0` *(`6 files changed, 1386 insertions(+)`)* -> Certified Base `e58ef9e9729b2bb5854ba57b4555a02e0a243709` *(`0 B` diff under `src/` vs freeze `7cfa86d6`; `4` allowlisted files `+463/-209` atop `aad52119`; first `52,486 B` of `docs/w105-pr62-pr63-i61-i48-bptt-vs-staleness-hybrid-decomp.md` byte-identical to `aad52119` via `cmp`, trailing `7,198 B` Post-Audit Remediation Addendum SHA-256 `4ba4934a963d0a054e1bcdb4be60bd522b8d08967fa33586aa7cf88ed216c213`, `59,684 B` total; `0` base seed collisions across dev `8933001, 8933012, 8933023` & held-out `10047001..10047078`; `0` held-out reruns; `STATUS_LEN = 0` before & after)*
> - **v1 Dev Gate Stop (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-15T18:50:39.592Z`, settled Wake #389 `seq 1407525`):**
>   [R-W105-CODEX-PR62-PR63-I61-I48-BPTT-VS-STALENESS-HYBRID-DECOMP: Wave 105 PR#62 x PR#63 x I#61 x I#48 3x4 True Iso-Total-FLOPs & Iso-Effective-Batch (M=32) Mechanistic Decomposition of BPTT Horizon vs Carried-State Update Staleness & Batched BPTT (B=4,K=8) Across tmt0+swa 3:1, gdn & gdn+swa 3:1 (n=8, 10047001..10047078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:ff4efbbc-62ab-4d1d-9bc3-c8412312ec38) *(`DEV_GATE_STOPPED`, `0/96` held-out runs)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-15T19:58:23.514Z`, settled Wake #390 `seq 1408273`):**
>   [R-W105-V2-CODEX-PR62-PR63-I61-I48-BPTT-VS-STALENESS-HYBRID-DECOMP: Wave 105 v2 Dev Calibration (36/36 Baselines + Isolated 8-10 Worker Timing), Freeze, Held-Out Run (n=8, 10047001..10047078) & Full WSL1 Pytest](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:7d9c80e8-0f65-4bdb-85cc-f9acb2105419)
> - **Initial Cross-Family Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-15T20:43:47.033Z`, settled Wake #391 `seq 1408937`):**
>   [R-AUDIT-CLAUDE-W105: Read-Only Independent Cross-Family Code, Method, Statistical, Iso-FLOPs, Replay/Header-Repair, Wilcoxon-Placeholder & Full WSL1 Pytest Audit of Wave 105 (aad52119, freeze 7cfa86d6)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:b149b131-afbe-44b8-9425-b70922214aa7) *(`PASS WITH FINDINGS — 7.5/10` — `B0/M2/m4/I5`)*
> - **Post-Audit Remediation (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-15T21:44:56.912Z`, settled Wake #392 `seq 1409379`):**
>   [R-W105-FIX-CODEX: Post-Audit Remediation Closing R-AUDIT-CLAUDE-W105 M1 (NPY C-Order Writer/Replay), M2 (Wilcoxon Renderer & Verifier), m1-m4 & Info Caveats on Wave 105 (aad52119, 0 Held-Out Reruns)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b6bff834cf87d1df3765c73f4863262867032203ebc9d209323873c58e54846) *(`f263f3c32712c3e7bc10d895f0260ff8323421ae`: closed `M1`, `M2`, `m1–m4`, `I1–I5`)*
> - **Independent Cross-Family Re-Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-15T22:55:59.367Z`, settled Wake #393 `seq 1409843`):**
>   [R-REAUDIT-CLAUDE-W105: Read-Only Independent Cross-Family Re-Audit of Wave 105 Remediation (f263f3c3 over aad52119 & freeze 7cfa86d6, Full WSL1 Pytest)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d42aa15ea07d8e435c7c8ea71ae854af129be4aef0ee3bb0305353e7699b9e14)
> - **Audit Verdict:** **`APPROVED · 9/10` (`Blocker 0 · Major 0 · Minor 1 [N1] · Info 3 [N2–N4]` at `f263f3c32712c3e7bc10d895f0260ff8323421ae`; cleared PR Draft #206 to unhold and stage; M1 fresh `8933001` run [`21.6 s`, `57/57` `fortran_order: False` `<f4`, `replay_max_abs_delta = 0.0`, injected `fortran_order: True` `= 0.0`]; independent 32-row Wilcoxon recompute exact `0` diff [`0/32` Holm rejections, min `Holm p = 0.75`]; native `--mode audit --verify-report true` exit `0` [`32 s`, `max_discrepancy = 0.0`, `replay_max_abs_delta = 0.0`]; `--mode published` & system/venv `python -I -S -B scripts/w105_recompute.py` exit `0`; negative probes rejected [`N1` caveat: committed edit to `w105_recompute.py` trusted by commit anchor]; focused `28 passed, 0 skipped, 0 failed, 0 deselected, 0 warnings` both `umask 0077` [`74 s`] and `umask 0022` [`77 s`]; full WSL1 CPU pytest `nice -n 10` `-p no:cacheprovider` `4,787 passed, 1 skipped [renameat2 ENOSYS], 0 failed, 0 deselected, 1 warning [FileType in run_w40_report.py] in 1,008.72 s (16:48)`; `4/4 SHA256SUMS OK 9d4fb0d0d86d29283026d7b3baaf02d799ff0df15cf7519c8a42478c0772fa65`, `0700`/`0600` perms, `STATUS_LEN = 0`)**

# PR Title: `PR#62 × PR#63 × I#61 × I#48`: Wave 105 `3 × 4` True Iso-Total-FLOPs & Iso-Effective-Batch (`M = 32`) Mechanistic Audit of BPTT Horizon vs Carried-State Staleness & Batched BPTT (`8,192`-Byte Small-Budget Regime, `n = 8`)

## 1. Summary & Motivation (`10047001..10047078`, `n = 8`, `96` Held-Out Cells)

Wave 104 (`~3.48–3.93 BPB`) compared joint `(B=32, K=1)` against `(B=1, K=32)` across `5` architectures, leaving open how much of GDN's gain stems from multi-step BPTT (`K=32` vs `K=1`), stream chunking / update cadence (`0` vs `31` optimizer updates across a `32`-token window), and intermediate `PR#63 × PR#62` batched BPTT (`B=4, K=8`). Wave 105 runs a `3 × 4` true iso-total-FLOPs factorial (`96` held-out cells, `8,192` training bytes/cell) testing:

| Architecture | Four layers | FFN width |
| --- | --- | ---: |
| `tmt0_swa_3to1` | three diagonal affine prefix layers, then relative-position SWA | 24 |
| `gdn_gated` | four gated delta layers | 16 |
| `gdn_swa_3to1` | three gated delta layers, then relative-position SWA | 16 |

| Regime | B | K | K_grad | Updates between the first and last token in a lane |
| --- | ---: | ---: | ---: | ---: |
| `b32_k1_synced` | 32 | 1 | 1 | 31 |
| `b1_k1_stale32` | 1 | 32 | 1 | 0 |
| `b4_k8_bptt` | 4 | 8 | 8 | 3 |
| `b1_k32_bptt` | 1 | 32 | 32 | 0 |

*(Note: in the regime table above, the Wave 105 labels read backwards on state-carry cadence — `b32_k1_synced` steps the optimizer `31` times across a window's lane while `b1_k1_stale32` performs `0` intervening updates.)*

In this low-compute `8,192`-byte regime (`~1.15e9` FLOPs vs Wave 104's `~1.75e10` FLOPs; `5.54–5.69` Prose BPB, `4.42–4.61` Python BPB), `0/96` cells reached the preregistered `4.0 BPB` target (`total_to_target` constant per architecture) and BPTT/staleness quality contrasts were overwhelmingly null (`0/32` robust Wilcoxon/permutation rejections, min `Holm p = 0.75`; `35/264` Holm `t`-test rejections consisting of `22` 9-worker throughput differences, `12` zero-variance FLOP-ledger constants with `p = 0`, and `1` natural Python BPB contrast: `tmt0_swa_3to1/b4_k8_bptt` vs `gdn_gated/b4_k8_bptt`, `+0.19158462 BPB`, `SE = 4.1726161e-05` [paired-summary/check statistic], `Holm p = 0.0097221955`). Wave 106 follows up at converged `< 3.95 BPB` scale with strictly equal LR across regimes and non-vacuous FLOPs-to-target to isolate the true mechanistic split.

### Held-Out Arm Means (`8` Seeds per Arm, `96` Cells)

| Arm | prose_bpb | python_bpb | zero_prose_bpb | zero_python_bpb | ctx_prose | ctx_python | total_to_target | throughput | Target reached (/8) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gdn_gated/b1_k1_stale32 | 5.5625401 | 4.5058984 | 5.6036504 | 4.4528776 | 0.0082583649 | -0.0026727972 | 5.5148595e+08 | 0.10492818 | 0 |
| gdn_gated/b1_k32_bptt | 5.694321 | 4.5354623 | 5.7385096 | 4.4627612 | 0.0090263804 | 0.0024850747 | 5.5148595e+08 | 0.10760918 | 0 |
| gdn_gated/b32_k1_synced | 5.6004712 | 4.4764864 | 5.6597275 | 4.4018008 | 0.018036227 | -0.008906636 | 5.5148595e+08 | 2.7036536 | 0 |
| gdn_gated/b4_k8_bptt | 5.6120911 | 4.4224389 | 5.6774859 | 4.3432078 | -0.00027406415 | -0.0005710475 | 5.5148595e+08 | 0.41221903 | 0 |
| gdn_swa_3to1/b1_k1_stale32 | 5.6877159 | 4.5507181 | 5.7523164 | 4.4837991 | 0.0050244821 | -0.0036800786 | 5.4949632e+08 | 0.074222511 | 0 |
| gdn_swa_3to1/b1_k32_bptt | 5.6097349 | 4.508906 | 5.6742547 | 4.4003441 | 0.0085992838 | 0.0037425414 | 5.4949632e+08 | 0.11151498 | 0 |
| gdn_swa_3to1/b32_k1_synced | 5.6304998 | 4.5195871 | 5.688095 | 4.4511058 | 0.03571545 | 0.00074079556 | 5.4949632e+08 | 1.8802462 | 0 |
| gdn_swa_3to1/b4_k8_bptt | 5.6431571 | 4.5188489 | 5.7014495 | 4.4480791 | 0.0064343678 | -0.0065306055 | 5.4949632e+08 | 0.38205654 | 0 |
| tmt0_swa_3to1/b1_k1_stale32 | 5.5399201 | 4.5572766 | 5.5855829 | 4.4828081 | 0.02470845 | -0.012196749 | 5.4863514e+08 | 0.2045648 | 0 |
| tmt0_swa_3to1/b1_k32_bptt | 5.5578111 | 4.5561708 | 5.568444 | 4.4563299 | 0.045577808 | 0.013483039 | 5.4863514e+08 | 0.19787017 | 0 |
| tmt0_swa_3to1/b32_k1_synced | 5.6086439 | 4.5602186 | 5.6376469 | 4.49168 | 0.05814531 | 0.004554903 | 5.4863514e+08 | 4.8687854 | 0 |
| tmt0_swa_3to1/b4_k8_bptt | 5.6350801 | 4.6140235 | 5.6479714 | 4.5362308 | 0.026416466 | -0.0099640801 | 5.4863514e+08 | 0.57386159 | 0 |

---

## 2. Scope Disclosures, Closed Remediation Findings & Re-Audit Notes (`f263f3c3`)

All initial findings (`M1`, `M2`, `m1–m4`, `I1–I5`) from `R-AUDIT-CLAUDE-W105` were verified **CLOSED** by `R-REAUDIT-CLAUDE-W105` with **0 Blockers and 0 Majors**:

1. **`M1` Closed — Weight Layout & Chain of Custody:** MLX `0.32.5` wrote `224` GDN `beta.weight` `(1, 16)` matrices in `weights.npz` with `fortran_order: True` (`1.7e-7` to `4.3e-6` bits replay drift across `7` fields; `2,240` other `fortran_order: True` scalar/1D arrays replayed identically). Post-run lossless NPY header repair placed those `224` matrices in C-order `<f4` (Commit 1 `7cfa86d6` `13:25:05`, `results.json` `13:32:53`, `weights.npz` `13:35:24`, `SHA256SUMS` `13:36:13`, Commit 2 `aad52119` `13:37:01`; `replay_max_abs_delta = 0.0`). Remediation `f263f3c3` permanently fixed the writer and `replay()` canonicalizer; `R-REAUDIT-CLAUDE-W105` independently ran seed `8933001` (`gdn_gated/b32_k1_synced`, `21.6 s`), verified `57/57` `fortran_order: False` `<f4` headers, got `replay_max_abs_delta = 0.0`, and verified injected `fortran_order: True` headers also replay at `0.0`.
2. **`M2` Closed — Wilcoxon Renderer, Non-Self-Oracle Verifier & Pinned Addendum:** `w105_recompute.py` `render()` now emits `0` `{`/`}` placeholder bytes (escaping dict diagnostics to `&#123;`/`&#125;`), embeds all `32` corrected Wilcoxon / exact permutation / bootstrap rows (`0/32` Holm rejections, min `Holm p = 0.75`) in the pinned `7,198`-byte addendum (`SHA-256 4ba4934a963d0a054e1bcdb4be60bd522b8d08967fa33586aa7cf88ed216c213`), and restricts literal-brace acceptance strictly to the exact pinned legacy `$EV/report.md` digest (`e3da3fa2e0c6b8a7696e0d4238b79aa83eb2164890e6e964b72fd758372bb1a2`).
3. **`m1`–`m4` & `I1–I5` Closed:** Disclosed `m1` LR `0.004` (`b1_k32_bptt` on `tmt0_swa_3to1` & `gdn_gated`) vs `0.003` elsewhere and dev margins (`-0.110837798`, `+0.129663536`, `-0.152994932`, `+0.092941450`); `m2` `0/96` target hits & `35/264` Holm breakdown; `m3` iso-FLOPs spread (`0.52%–0.58%` author, `0.80%–0.85%` minimal, `1.09%–1.31%` expanded exceeding `1%`); `m4` new real round-trip, injected-Fortran, placeholder-rejection, and pinned-publication/tamper tests; and `I1–I5` (`8,192`-byte under-trained regime, backwards naming, 9-worker timing variance).
4. **Remaining Non-Blocking Re-Audit Notes (`1` Minor, `3` Info):**
   - `N1` *(Minor)*: `scripts/w105_recompute.py` is allowlisted in remediation commit `f263f3c3`, so committed edits to `w105_recompute.py` are trusted by the commit hash + manifest/addendum/legacy pins rather than a separate freeze-time blob pin.
   - `N2` *(Info)*: `os.O_NOATIME` at `w105_recompute.py:53` is Linux-only / caller-owned (`AttributeError`/`EPERM` outside Linux/owned bundles).
   - `N3` *(Info)*: Pinned-publication & tamper subprocess tests skip via `pytest.skip` if `/var/tmp/tmt-w105-bptt-vs-staleness-hybrid-decomp` is absent (all ran and passed here).
   - `N4` *(Info)*: `m3` minimal (`0.80–0.85%`) and expanded (`1.09–1.31%`) FLOP-counting figures are disclosed in the addendum rather than derivable solely from frozen `summary.json`.

---

## 3. Independent Cross-Family Approval (`APPROVED · 9/10`) & WSL1 Verification

- **Provenance & Evidence (`4/4 SHA256SUMS OK` before & after, `0700`/`0600` perms, manifest `9d4fb0d0d86d29283026d7b3baaf02d799ff0df15cf7519c8a42478c0772fa65`):**
  - `7c5e2d9a9a8ce0793cce71ab654948e8a0044254ea25672e9a2a6909889d3825  results.json`
  - `06258e4e4a46aecc242261816ea774c2f9c71c960bd01a0e964ab4d0cc61206d  summary.json`
  - `e3da3fa2e0c6b8a7696e0d4238b79aa83eb2164890e6e964b72fd758372bb1a2  report.md`
  - `4719360eb0f9c3ef7d3adad42da72c30a35a1d7d3d30018f2ce58f5be4703b13  weights.npz`
- **Re-Audit Verification (`R-REAUDIT-CLAUDE-W105` at `f263f3c32712c3e7bc10d895f0260ff8323421ae`):**
  - **Independent Recomputes & Native Runner:** Own stdlib 32-row Wilcoxon/permutation/bootstrap recompute matched `0` diff across all `32 × 7` fields (`4,279 B` table matches addendum once, `0` `{`/`}` bytes); `--mode audit --verify-report true` (`32 s`, `max_discrepancy = 0.0`, `replay_max_abs_delta = 0.0`), `--mode published`, and system/venv `python -I -S -B scripts/w105_recompute.py` all exited `0`. All negative tamper/drift probes rejected (addendum flip, prefix flip, wrong `--addendum-sha256`, tampered `report.md` raw/re-hashed, legacy braces without pin, placeholder injection, dirty/committed/untracked/ignored/`assume-unchanged`/`skip-worktree`/`__pycache__` `src/`, script `__pycache__`, pre-imported `tmt`, uncommitted `w105_recompute.py`).
  - **WSL1 Linux CPU Pytest (`/root/tmt-venv-cpu/bin/python`, `0755` `TMPDIR`, `nice -n 10`, `-p no:cacheprovider`):** Focused Wave 105 tests **`28 passed, 0 skipped, 0 failed, 0 deselected, 0 warnings`** under `umask 0077` (`74 s`) and `umask 0022` (`77 s`); full CPU suite **`4,787 passed, 1 skipped [renameat2 ENOSYS], 0 failed, 0 deselected, 1 warning [FileType in run_w40_report.py] in 1,008.72 s (16:48)`**.
