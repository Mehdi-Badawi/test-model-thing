> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w94-pr63-i61-i36-batched-online-iso-flops-plasticity` *(local on Host R pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `29bf7ca2346bd8f7b9c5843c07e2f925f2beb6a1` *(`+106/-0` report-only `docs/w94-pr63-i61-i36-batched-online-iso-flops-plasticity.md` directly over immutable 6-file freeze `2dbfc653c36f12bbb3cddcfcf5821c15102c26ef`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 6 frozen files in `src/`, `test/`, `scripts/`; author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; clean `git status --short` before and after testing; `0` tracked seed collisions on `e58ef9e9` across dev `8922001,8922012,8922023` & held-out `10036001..10036078`; `726` distinct lane IDs/folded keys; `0` overlap across `220` windows)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-10T15:13:28.475Z`, settled Wake #266 `seq 1235994`):**
>   `[R-W94-CODEX-PR63-I61-I36-BATCHED-ONLINE-ISO-FLOPS-PLASTICITY: Wave 94 PR#63 x I#61 x I#36 x D#41 2x3 Factorial Testing Multi-Stream Batching (B=1 vs B=16 Fixed/Sqrt LR) on tmt0_pscan vs mamba_diag_pscan at Matched Bytes/Iso-FLOPs & Mid-Run Regime-Shift Plasticity (n=8, 10036001..10036078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:0eaebf415533c9e10ed9dbaded6b11f98cbc874da98ebc6b027fc675468ad982)`
> - **Cross-Family Independent Audit (`antigravity/gemini-4-hydrogen` `high` Part A completed `2026-12-10T15:46:29.142Z`, settled Wake #272 `seq 1243794` + `low` full WSL1 CPU pytest continuation Turn 2 `task-4`, harvested via `R-PROBE-W272` `settled seq 1243780`, settled Wake #272 `seq 1243796`):**
>   `[R-AUDIT-GEMINI-W94: Independent Cross-Family Code, Method, Statistical, MACs/FLOPs & Full WSL1 Pytest Audit of Wave 94 Batched Online Iso-FLOPs Plasticity (29bf7ca2, freeze 2dbfc653)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b9c8e7e22d71ffb68cc343bfc3cf14ffd5399808c65e842223726986a8b4451f)`
>   `[R-AUDIT-GEMINI-W94-FULL-PYTEST: Run Independent Full WSL1 CPU Pytest & Final Checksum Verification for Wave 94 Audit (29bf7ca2, freeze 2dbfc653)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:907da0ea6fd593110424388a3059594188f1883489a42eec29675628c1ef2dd5)`
> - **Audit Verdict:** **`UNCONDITIONAL PASS` (`9.4/10` — `0 Blocker / 0 Major / 0 Minor / 3 Info`, `4,775 passed, 1 skipped, 1 warning in 1242.05s (0:20:42)` / `wall=1249.10 s` exit `0`, `SHA256SUMS e03bae6e...` `3/3 OK`, `WORKTREE_CLEAN=1` — PR Draft `#196` UNBLOCKED)**

# PR Title: `PR#63 × I#61 × I#36 × D#41`: Wave 94 Batched vs Online Iso-FLOPs & Regime-Shift Plasticity (`n = 8`)

## 1. Summary & Registered Factorial Design (`10036001..10036078`, `n = 8`, `df = 7`, `90.039 s`)

Tests multi-stream batching (`B = 1` online vs `B = 16` fixed LR vs `B = 16` square-root `4x` LR) across `tmt0_pscan` (`selectivity = 0.0`) and `mamba_diag_pscan` (`selectivity = 1.0`) at matched parameters (`8,785`), matched Phase 1 byte budget (`12,288` transitions), dense FLOPs-to-target (`7.30` BPB), reference-GEMM wall-time calibration (`256^2` FP32 matmul), and mid-run Python regime-shift plasticity (`Phase 2`: `512` shifted lane-0 transitions alongside `7,680` background prose transitions for `B = 16`, `0` background for `B = 1`).

**Headline empirical findings across `48/48` held-out cells (`10036001..10036078`):**
- **FLOPs & Plasticity vs Wall-Clock Throughput:** `B = 1` online reaches the `7.30 BPB` threshold in `26,836,992` dense FLOPs (`6.595` / `6.589` ref units, `0.05277 s` / `0.05257 s`), strongly wins pre-shift prose (`4.730` / `4.723 BPB`) and mid-run shift gain (`0.8127` / `0.8641 BPB`), while `B = 16` with `4x` sqrt-scaled LR achieves the fastest raw & calibrated crossing (`0.04493 s` / `5.626` ref; `0.04604 s` / `5.770` ref) and highest Phase 1 throughput (`70.63` / `70.46 kB/s` vs `19.64` / `19.68 kB/s`) at ~`3.125x` higher dense FLOPs (`83,865,600`).
- **Fixed-LR `B = 16` Penalty (`Holm p <= 0.039`):** Keeping LR unscaled at `B = 16` costs `161.0M` / `157.7M` FLOPs (`Holm p = 0.011957` vs online; `4x` sqrt saves `-75.5M` FLOPs, `Holm p = 0.006135`) and degrades pre-shift prose BPB (`+1.0259`, `Holm p = 7.91e-5`).
- **Architecture Parity:** Across all `5` registered endpoints, zero `mamba_diag_pscan − tmt0_pscan` main effects survive Holm correction (`Holm p = 1.0`), with a single significant `architecture × (fixed − online)` interaction on post-shift BPB (`+0.038072`, `Holm p = 0.008336`).

### A. Development Calibration & Causal Chronology (`8922001, 8922012, 8922023`)

- **Frozen `attempt6` dev run (`scripts/w94_preregistration.json`):** `18/18` dev cells crossed `7.30 BPB` within `<= 50%` budget (`minimum_gain = 0.6570174299484464 BPB`, `worst_crossing_flops = 161,021,952`, padded projection `164.9002 s`; dev `rows.jsonl` SHA-256 `66579f8e236030e4b7d141f5f2043c09d2da2309e32fcf451a5ecfeb3758780`).
- **Strict causal ordering verified on disk and Git history:**
  1. Dev calibration (`attempt6`): `2026-12-10 08:50:30.74 -0600`
  2. Immutable freeze commit (`2dbfc653c36f12bbb3cddcfcf5821c15102c26ef`): `2026-12-10 08:52:32 -0600` (`6` files, `953` insertions)
  3. Held-out run (`rows.jsonl`, `summary.json`, `report.md`, `SHA256SUMS`): `2026-12-10 08:54:15.72 -0600` (`90.039 s` single run)
  4. Report-only commit (`29bf7ca2346bd8f7b9c5843c07e2f925f2beb6a1`): `2026-12-10 08:54:43 -0600` (`+106` lines in `docs/w94-pr63-i61-i36-batched-online-iso-flops-plasticity.md`, `0 B` diff in `src/`, `test/`, `scripts/`).

### B. Held-Out 6-Arm Factorial Means (`48/48` Cells Crossed `7.30 BPB` in `90.039 s`)

Independently reconstructed (`max error = 0.000e+00`) from `/var/tmp/tmt-w94-batched-online-iso-flops-plasticity/rows.jsonl` (`WIDTH=16`, `VOCAB=257`, `CHUNK=32`, `PHASE1_CHUNKS=384`, `SHIFT_CHUNKS=16`):

| Architecture | Regime | Hits | Restricted FLOPs | Hit Seconds | Restricted Ref Units | Phase 1 kB/s | Prose BPB | Shift BPB | Shift Gain | Forgetting |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tmt0_pscan` | `b1_online` | `8/8` | `26,836,992` | `0.052771` | `6.595466` | `19.6444` | `4.730327` | `5.120862` | `0.812672` | `+0.191525` |
| `tmt0_pscan` | `b16_fixed_lr` | `8/8` | `161,021,952` | `0.089447` | `11.211812` | `69.1318` | `5.752477` | `5.504626` | `0.240084` | `-0.368409` |
| `tmt0_pscan` | `b16_sqrt_lr` | `8/8` | `83,865,600` | `0.044933` | `5.626162` | `70.6348` | `5.388517` | `5.524837` | `0.101196` | `-0.331382` |
| `mamba_diag_pscan` | `b1_online` | `8/8` | `26,836,992` | `0.052573` | `6.588814` | `19.6814` | `4.723417` | `5.083862` | `0.864143` | `+0.174197` |
| `mamba_diag_pscan` | `b16_fixed_lr` | `8/8` | `157,667,328` | `0.087995` | `10.998454` | `68.7311` | `5.753048` | `5.505697` | `0.234034` | `-0.369696` |
| `mamba_diag_pscan` | `b16_sqrt_lr` | `8/8` | `83,865,600` | `0.046039` | `5.769966` | `70.4567` | `5.358683` | `5.526814` | `0.099285` | `-0.311550` |

### C. Registered `18`-Test Holm Step-Down Family (`df = 7`, `alpha = 0.05`, `6/18` Significant)

Recomputed via pure-stdlib `python3 -I` from raw cell JSON (`max estimate/SE diff = 0.000e+00`, `max raw p diff = 3.886e-15`, `max Holm p diff = 1.721e-15`):

| Endpoint | Contrast | Estimate | `t` (`df = 7`) | Raw `p` | Holm `p` |
|---|---|---:|---:|---:|---:|
| `flops_to_target_restricted` | `fixed − online` | `+132,507,648` | `+5.5565` | `8.54092e-4` | `0.011957` |
| `prose_before` | `fixed − online` | `+1.025890` BPB | `+12.6767` | `4.39639e-6` | `7.9135e-5` |
| `shift_after` | `architecture × (fixed − online)` | `+0.038072` BPB | `+5.9754` | `5.55761e-4` | `0.008336` |
| `forgetting` | `fixed − online` | `-0.551914` BPB | `-7.8839` | `1.00053e-4` | `0.001701` |
| `flops_to_target_restricted` | `sqrt − online` | `+57,028,608` | `+4.4318` | `3.03767e-3` | `0.039490` |
| `flops_to_target_restricted` | `sqrt − fixed` | `-75,479,040` | `-6.3549` | `3.83431e-4` | `0.006135` |

- Zero `mamba_diag_pscan − tmt0_pscan` architecture main effects survived Holm adjustment (`Holm p = 1.0` across all `5` endpoints).

### D. Parameter Count, Dense Compute & State Continuity Parity

- **Exact Parameters:** `8,785` on BOTH `tmt0_pscan` and `mamba_diag_pscan` (`embed 4,112 + mix 256 + head 4,112 + bias 257 + scale 16 + offset 16 + decay 16`).
- **Dense Compute / Transition:** `4,368` fwd dense MACs / `8,736` fwd dense FLOPs / `26,208` train dense FLOPs (`3x` fwd).
  - **Phase 1:** `12,288` transitions (`322,043,904` dense FLOPs across both `B=1` and `B=16`).
  - **Phase 2:** `512` shifted lane-0 transitions + `7,680` background prose transitions for `B=16` (`214,695,936` dense FLOPs) vs `0` background for `B=1` (`13,418,496` dense FLOPs).
- **Optimizer & Hidden-State Carryover (`48/48` rows):** `BOUNDARY_AND_SEED_INIT_PARITY_OK` verified `initial_parameters_sha256` matches across all 6 arms within every seed, and `optimizer_boundary_sha256 == optimizer_shift_entry_sha256`, `state_boundary_sha256 == state_shift_entry_sha256`, and `optimizer_step_at_shift == phase1_steps`.

### E. Methodological & Audit Findings (`UNCONDITIONAL PASS`, `9.4/10`, `B0 / M0 / m0 / I3`)

- **Blockers / Majors / Minors:** **`0` Blockers, `0` Majors, `0` Minors.**
- **Informational Methodological Notes (`3`, all transparently disclosed in `scripts/w94_preregistration.md` and `docs/w94-pr63-i61-i36-batched-online-iso-flops-plasticity.md`):**
  1. **`I1` Phase 2 Batch/FLOP Asymmetry:** `B = 16` receives `7,680` background prose transitions (`214,695,936` FLOPs) during the `512` shifted Python transitions while `B = 1` receives `0` background (`13,418,496` FLOPs), explaining `B = 16`'s negative forgetting (`-0.368` / `-0.370`) vs `B = 1`'s positive forgetting (`+0.192` / `+0.174`).
  2. **`I2` Base Span, Cadence & Checkpoint Granularity:** `B = 1` and `B = 16` consume distinct base prose spans and update cadences (`384` vs `24` updates), and with `1,024`-transition checkpoint evaluation all `16/16` `b1_online` cells cross `7.30 BPB` on the first non-zero checkpoint (`26,836,992` FLOPs, zero variance).
  3. **`I3` Simplified Scan Scope:** `mamba_diag_pscan` adds only `sigmoid(decay + embed[token])` selectivity (without full Mamba input/output projections), `tmt0_pscan` omits stock TMT0 eligibility traces, dense FLOPs exclude recurrence/norm/loss/optimizer kernels, and corpus is repo prose/Python.

---

## 2. Independent Cross-Family Audit & Full WSL1 CPU Verification (`9.4/10`, `4,775 passed, 1 skipped` in `1,242.05 s`)

- **Reviewers:**
  - Part A Audit: `[R-AUDIT-GEMINI-W94](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b9c8e7e22d71ffb68cc343bfc3cf14ffd5399808c65e842223726986a8b4451f)` (`antigravity/gemini-4-hydrogen` `high`, `full-access`, completed `2026-12-10T15:46:29.142Z`, settled Wake #272 `seq 1243794`).
  - Full WSL1 Pytest Continuation: `[R-AUDIT-GEMINI-W94-FULL-PYTEST](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:907da0ea6fd593110424388a3059594188f1883489a42eec29675628c1ef2dd5)` (`antigravity/gemini-4-hydrogen` `low`, `full-access`, Turn 2 `task-4`, harvested via `[R-PROBE-W272](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:0231360d-95ea-4a54-a7e9-8317db0fe07d)` `settled seq 1243780`, settled Wake #272 `seq 1243796`).
- **Git & Encoding:** `HEAD == 29bf7ca2346bd8f7b9c5843c07e2f925f2beb6a1`, `HEAD^ == 2dbfc653c36f12bbb3cddcfcf5821c15102c26ef`, base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `+106/-0` report-only (`0 B` diff in `src/`, `test/`, `scripts/`); `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` trailers / `.local` emails; BOM-free LF; clean `git status --short` (`STATUS_LEN_WIN=0`, `WORKTREE_CLEAN=1`) before and after testing.
- **CLI, Parity & Pytest (`/root/tmt-venv-cpu/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=...:$WT_REAL/src:$WT_REAL`):**
  - `--mode audit --verify-report true`: `exit 0` on both `HEAD` (`29bf7ca2`) and frozen `2dbfc653` extract (`rows=48`, `Holm=18`, `max_json_error=0`, `REPORT_BYTE_MATCH=1`); `5/5` negative CLI checks returned `exit 2`.
  - Pure-stdlib `/usr/bin/python3 -I`: `max arm/est/SE diff = 0.000e+00`, `max raw p = 3.886e-15`, `max Holm p = 1.721e-15`, `BOUNDARY_AND_SEED_INIT_PARITY_OK` (`48/48`).
  - Focused Wave 94 pytest (`test/runtime/test_w94_batched_online.py`): **`16 passed`** under `umask 0077` (`32.63 s`) & **`16 passed`** under `umask 0022` (`1.92 s`).
  - Full WSL1 CPU pytest (`nice -n 10`, `-p no:cacheprovider`): **`4,775 passed, 1 skipped, 1 warning in 1242.05s (0:20:42)`**, **`wall=1249.10 s`**, **`PYTEST_EXIT=0`**, **`DONE=1`**, **`WORKTREE_CLEAN=1`** (matching author's `4,775 passed, 1 skipped, 0 failed`).
- **Evidence Manifest:** `/var/tmp/tmt-w94-batched-online-iso-flops-plasticity/SHA256SUMS` (`3` entries in `0700` dir with `0600` perms; manifest SHA-256 **`e03bae6ebc65687b066020c4d2c5687074f7f9f6326fe8894d65029c54d1ecd1`**): `rows.jsonl` (`7f586dfeec412cc2c29a0bf7036d0f815cbd0612e49de64faf28950bda27b827`, `110,488 B`), `summary.json` (`d2d8ca1f510988de5fe29da9386da055cc86f6f0c74b69db5c7d4c2c5bb02d38`, `48,393 B`), `report.md` (`95ce5e8fa2e0437af16591355946a45ffaa6122957af993c3d36f4c70519fd81`, `23,860 B`) — **`3/3 OK` (`SHA256_EXIT=0`)** before and after testing.
