> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w93-d49-d51-i61-masked-diffusion-vs-hnet-ar` *(local on VPS `srv1910071` `/home/clresearch/.t3/worktrees/test-model-thing/feat-w93-d49-d51-i61-ma-6b4d9d9f0ea0d0b4` pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `fb9faece5a94a2505da89022daedb05078815219` *(`+34/-10` docs-only remediation in `docs/w93-d49-d51-i61-masked-diffusion-vs-hnet-ar.md` over initial report `7758571c3c65db92cd3237703077153c61b6f9e8` & immutable freeze `ce23c36d16caa37741c3fe31a69e51ce13e064c7`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte binary diff under `src/`, `test/`, `scripts/` since freeze; preregistration & embedded JSON byte-identical across remediation; author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; clean `git status --short` (`STATUS_LEN=0`) before and after testing; `0` tracked seed collisions & `overlap = [0, 24576]`)*
> - **Experiment Worker (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-10T12:27:02.891Z`, settled Wake #263 `seq 405912`):**
>   [VPS-W93-CLAUDE-D49-D51-I61-MASKED-DIFFUSION-VS-HNET-AR: Wave 93 D#49 Theme #4 x D#51 x I#61 2x2 Factorial Comparing Discrete Masked Diffusion Byte Decoder vs H-Net Dynamic Chunking vs Flat AR at Matched Params & Compute (n=8, 10035001..10035078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:264326fcce6362d07b8c1f3f0bfb174a4b3ce016f226363378e555b0eb9e8b4f)
> - **Initial Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-10T22:14:54.794Z`, settled Wake #273 `seq 425339`, `NEEDS REMEDIATION 6/10` — `B1 / M2 / m3 / I2`):**
>   [VPS-AUDIT-CODEX-W93: Independent Cross-Family Code, Method, Statistical, MACs & Full CPU Pytest Audit of Wave 93 Masked Diffusion vs H-Net AR (7758571c, freeze ce23c36d, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:f1d9f7ea-3e64-46cc-ba81-2131e71702a1)
> - **Remediation (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-10T22:44:47.428Z`, settled Wake #274 `seq 428450`, committed `fb9faece`):**
>   [VPS-W93-FIX-CLAUDE: 1-File Report-Only Remediation of Wave 93 Codex Audit M1-M2 & m1-m3 (0B Frozen Code/Test Diff over ce23c36d)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:8e0dc635-6fd0-4c5c-9ddd-e802ffe1a1d3)
> - **Final Cross-Family Re-Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-11T18:27:05.855Z`, settled Wake #293 `seq 447064`):**
>   [VPS-REAUDIT-CODEX-W93: Read-Only Independent Cross-Family Re-Audit of Wave 93 1-File Remediation (fb9faece over 7758571c & freeze ce23c36d, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:5489babe0c4b920471fc0decfcf6c95ebb528b6cd49f79f09e6db15ff55abfae)
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`9/10` — `0 Blocker / 0 Major / 1 Minor / 1 Info`; ALL `6` prior findings `M1, M2, m1, m2, m3, B1` CLOSED; `4,797 passed, 0 skipped, 0 failed, 0 errors in 1248.48s (0:20:48)` / `wall 1,249.79 s`, `72/72 SHA256SUMS OK`, `STATUS_LEN=0` — PR Draft `#197` UNBLOCKED)**

# PR Title: `D#49 Theme #4 × D#51 × I#61`: Wave 93 Discrete Masked Diffusion vs H-Net Dynamic Chunking vs Flat AR at Matched Params & Compute (`n = 8`)

## 1. Summary & Registered `2 × 2` Factorial (`10035001..10035078`, `n = 8`, `32` Held-Out Cells)

Tests a registered `2 × 2` factorial comparing front-end tokenization (`flat_byte` vs `hnet` dynamic chunking) against decoder family (`ar` autoregressive vs `mdm` discrete masked diffusion) at matched parameter budget (`38,352`–`38,440`) across `n = 8` held-out seeds (`10035001..10035078`, `32` cells in `1,600.697 s` vs `1,500 s` target / `1,259.887 s` dev projection; host load not captured in sealed evidence) following pre-freeze development runs (`8921001, 8921012, 8921023`, expanded pre-freeze from `20` to `22` Holm tests to include the frozen-router control, with all `12` registered dev cells identical across dev-v1 and dev-v2).

**Headline empirical findings (`0/6` H-Net × MDM interactions survive Holm correction, `p_holm >= 0.4576`):**
- **Likelihood:** Masked diffusion is substantially worse in BPB — its NELBO (`2.103` / `2.209`) exceeds AR exact BPB (`0.476` / `0.486`) by `+1.674719` (`p_holm = 1.3291e-8`), and even MDM exact NLL (`1.61` / `1.66`) remains far above AR.
- **Next-Byte Continuation:** At the registered `K = 4` steps, MDM trails AR by `-0.219360` (`0.307` / `0.313` vs `0.526` / `0.533`, `p_holm = 1.7059e-6`), while at one byte per step (`K = 8`) decoders are indistinguishable (`0.525` / `0.518` vs `0.526` / `0.533`, `4.91` / `5.16 ms` vs `1.20` / `1.31 ms`).
- **Infill vs Beam Search:** MDM leads naive fill-in-the-middle AR (`0.726` / `0.711` vs `0.115` / `0.134`, `+0.593872`, `p_holm = 1.6204e-8`), because FIM AR never learned that ordering; under width-16 AR beam search (`0.975` / `0.971`), AR beats MDM by `0.254578` (`-0.254578` MDM − AR, `p_holm = 6.0239e-7`, at `3,483,648` vs `1,394,688` constructed decode MACs).
- **Space-Removal Perturbation & Router Controls:** H-Net suffers a `+0.056110` larger accuracy drop than flat byte (`0.299` / `0.287` vs `0.240` / `0.233`, `p_holm = 0.014661`). Training with `W_q` and `W_k` frozen (while representations feeding them still learn) is non-inferior to learned routing (`-0.006722` BPB / `+0.011649` drop, `p_holm = 1.0` / `1.0`). Post-hoc random boundary substitution hurts (`+1.836197` / `+0.895010` BPB, `p_holm = 4.6665e-4` / `6.7303e-4`), and descriptively on collapsed text `hnet_ar` degrades (`7.988` learned vs `7.135` random boundaries).

### A. Held-Out `4`-Arm Means (`n = 8`, `10035001..10035078`, `235/235` Table Values Verified Against Sealed Summary)

| Metric | `flat_ar` | `hnet_ar` | `flat_mdm` | `hnet_mdm` |
|---|---:|---:|---:|---:|
| Parameters | `38,440` | `38,408` | `38,384` | `38,352` |
| BPB (AR exact, MDM NELBO) | `0.476` | `0.486` | `2.103` | `2.209` |
| Continuation (`K = 4`) | `0.526` | `0.533` | `0.307` | `0.313` |
| One byte per step (`K = 8`) | `0.526` | `0.533` | `0.525` | `0.518` |
| Infill (AR fill-in-the-middle) | `0.115` | `0.134` | `0.726` | `0.711` |
| Infill (AR width-16 beam search) | `0.975` | `0.971` | `0.726` | `0.711` |
| Accuracy drop on perturbed text | `0.240` | `0.299` | `0.233` | `0.287` |
| Zero-prefix accuracy | `0.063` | `0.064` | `0.066` | `0.085` |

### B. Registered `22`-Test Holm Step-Down Family (`7/22` Rejections; Recomputed Error `<= 1.67e-15`)

Native `--mode audit` (`exit 0`, `cells=32`, `family=22`, `overlap=[0,24576]`, `max_error = 1.5543122344752192e-15`) and independent `python3 -I -S -B` replay (`max_diff = 1.6653345369377348e-15`) match all `22` contrasts:

| Test | Mean Difference | Raw `p` | Holm `p` |
|---|---:|---:|---:|
| `bpb/decoder` | `+1.674719` | `6.0415e-10` | `1.3291e-8` |
| `continuation/decoder` | `-0.219360` | `8.9785e-8` | `1.7059e-6` |
| `infill/decoder` | `+0.593872` | `7.7163e-10` | `1.6204e-8` |
| `infill_search/decoder` | `-0.254578` | `3.0120e-8` | `6.0239e-7` |
| `ood_drop/frontend` | `+0.056110` | `9.1629e-4` | `0.014661` |
| `router_ablation/hnet_ar` | `+1.836197` | `2.5925e-5` | `4.6665e-4` |
| `router_ablation/hnet_mdm` | `+0.895010` | `3.9590e-5` | `6.7303e-4` |
| `router_frozen/bpb` | `-0.006722` | `0.284553` | `1.0` |
| `router_frozen/ood_drop` | `+0.011649` | `0.406685` | `1.0` |
| Remaining `13` tests (all `6` interactions + remaining main effects) | `[-0.012878, +0.096472]` | `>= 0.030506` | `>= 0.457593` |

### C. MACs & Decode Timing per Block (`flat_ar`, `hnet_ar`, `flat_mdm`, `hnet_mdm`)

| Metric | `flat_ar` | `hnet_ar` | `flat_mdm` | `hnet_mdm` |
|---|---:|---:|---:|---:|
| Constructed decode MACs (dense) | `217,728` | `217,728` | `1,394,688` | `1,394,688` |
| Extrapolated routed decode MACs | `206,976` | `182,434` | `935,936` | `840,884` |
| Decode time per block (`ms`) | `1.20` | `1.31` | `2.43` | `2.55` |
| One byte per step (`K = 8`, `ms`) | `1.20` | `1.31` | `4.91` | `5.16` |

- `flat_mdm` prefix encoding charges `1,745,280` constructed MACs (`1,528,064` reachable before further optimization); AR width-16 beam search charges `3,483,648` constructed decode MACs vs `1,394,688` for MDM; training FLOPs use a `3 × forward` heuristic and routed counts are disclosed as extrapolations.

### D. Prior Audit Remediation Closure (`6/6` Closed) & Re-Audit Findings (`B0 / M0 / m1 / I1`, `9/10`)

| Prior Finding | Re-Audit Status | Verification Summary (`fb9faece`) |
|---|---|---|
| `M1` — MAC accounting | **Closed** | Recounted `flat_mdm` prefix `1,745,280` constructed / `1,528,064` reachable; training `3 × forward` heuristic & routed counts labeled as extrapolations. |
| `M2` — Router controls | **Closed** | Override changes boundary placement & smoothing strength; diffusion draws depend on expanded batch row; collapsed `7.988` vs `7.135` BPB labeled descriptive; frozen control fixes `W_q, W_k` while upstream representations still learn. |
| `m1` — Wall time | **Closed** | Report records `1,600.697 s` held-out vs `1,500 s` target & `1,259.887 s` dev projection, stating historical host load was not captured. |
| `m2` — Infill comparisons | **Closed** | MDM led FIM AR (`+0.5939`, ~`0.72` vs ~`0.12`) and trailed width-16 AR beam search (`-0.2546`, `p_holm = 6.02e-7`, `1,394,688` vs `3,483,648` constructed decode MACs). |
| `m3` — Target shift & review history | **Closed** | Discloses space removal shifts which letters enter target block; updates review history cleanly (`VPS-AUDIT-CODEX-W93` recorded, `fb9faece` re-audit verified). |
| `B1` — Independent review | **Closed** | Independent `codex/gpt-6.2-sol` re-audit (`VPS-REAUDIT-CODEX-W93`) ran directly with `0` nested delegates under VPS rules. |

- **New Minor (`m1`):** Preregistration (`docs/w93-d49-d51-i61-masked-diffusion-vs-hnet-ar.md:21`) depicts `3` content words per sentence while generator (`src/tmt/runtime/w93_masked_diffusion_vs_hnet_ar.py:94`) draws `3`–`5`; all `4` arms used identical generated streams and statistical replay reproduced paired results.
- **New Info (`I1`):** Runner lacks a `--verify-report` flag (requested invocation exited `2`); supported `--mode audit` exited `0`, and report JSON/tables were verified separately.
- **Scope Limitation:** Toy language with `38k`-parameter models where all `256` eval target blocks occur somewhere in training bytes despite `0/24,576` exact window overlap.

---

## 2. Independent Cross-Family Re-Audit & Full Linux CPU Verification (`9/10`, `4,797 passed` in `1,248.48 s`)

- **Re-Auditor:** `[VPS-REAUDIT-CODEX-W93](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:5489babe0c4b920471fc0decfcf6c95ebb528b6cd49f79f09e6db15ff55abfae)` (`codex/gpt-6.2-sol medium`, `serviceTier: default`, `full-access`, `0` nested sub-delegates, completed `2026-12-11T18:27:05.855Z`, settled Wake #293 `seq 447064`).
- **Git & Encoding:** `HEAD = fb9faece5a94a2505da89022daedb05078815219`, `HEAD~1 = 7758571c3c65db92cd3237703077153c61b6f9e8`, freeze `ce23c36d16caa37741c3fe31a69e51ce13e064c7`, base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`. Remediation changed only `docs/w93-d49-d51-i61-masked-diffusion-vs-hnet-ar.md` (`+34/-10`); preregistration & embedded JSON are byte-identical; binary diff under `src/`, `test/`, `scripts/` since freeze is **`0` bytes**; all commits carry `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, `0` trailers / `.local` emails, BOM-free LF, clean `git status --short` (`STATUS_LEN=0`).
- **CLI, Replay & Pytest (`/home/clresearch/tmt-venv-cpu/bin/python`, `PYTHONPATH="$PWD/src"`, `PYTHONDONTWRITEBYTECODE=1`, read-only worktree & evidence mounts):**
  - `--mode audit`: `PASS`, exit `0`, `cells=32`, `family=22`, `overlap=[0,24576]`, `max_error = 1.5543122344752192e-15`; `-I -S -B` replay max diff `1.6653345369377348e-15`; `235/235` published table values match sealed summary; saved-weight replay matched all `4` arms on seed `10035001`.
  - Focused Wave 93 pytest: **`37 passed in 66.72s` (`wall 67.01 s`, `umask 0077`)** and **`37 passed in 67.58s` (`wall 67.86 s`, `umask 0022`)**.
  - Full Linux CPU pytest (`nice -n 15 /home/clresearch/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider`): **`4,797 passed in 1248.48s (0:20:48)`**, **`wall 1,249.79 s`**, **`0 skipped, 0 failed, 0 errors`**, **`exit 0`**.
- **Evidence Manifest:** `/var/tmp/tmt-w93-masked-diffusion-vs-hnet-ar/SHA256SUMS` (manifest SHA-256 **`20b66f220697122bb5a7c188434886a4ab5d2fac52e12fff1747d956959fb600`**) verified **`72/72 OK`** before and after testing (`STATUS_LEN=0`).
