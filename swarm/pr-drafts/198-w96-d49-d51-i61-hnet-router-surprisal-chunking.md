> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w96-d49-d51-i61-hnet-router-surprisal-chunking` *(local on VPS `srv1910071` `/home/clresearch/.t3/worktrees/test-model-thing/feat-w96-d49-d51-i61-hn-5cb9089bb40e074b` pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `d8a75d35c6169dd04f84418a46e68399ea9ee88d` *(report-only commit in `docs/w96-d49-d51-i61-hnet-router-surprisal-chunking.md` [single hunk `@@ -83,3 +83,1429 @@`] over immutable freeze `e5f63a8aec8a240ff17b65f9082c67c139b9a306` & certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte binary diff under `src/`, `test/`, `scripts/` since freeze; preregistration lines `1–85` unchanged; author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; clean `git status --short` (`STATUS_LEN=0`) before and after testing; `0` tracked seed collisions on `e58ef9e9`, `0` document overlap, and `overlap = [0, 192]`)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-13T01:41:42.697Z`, settled Wake #324 `seq 493341`):**
>   [VPS-W96-CODEX-D49-D51-I61-HNET-ROUTER-SURPRISAL-CHUNKING: Wave 96 D#49 x D#51 x I#61 4-Arm Matched-Param Study Testing H-Net Router Necessity & Space-Invariant Surprisal Chunking on Real Repo Prose & Python Bytes (n=8, 10038001..10038078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:a969b88b811184531df537af31b8b991a5dbdb1f5d320270d1adfaf9d88edbf4)
> - **Independent Cross-Family Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-13T02:47:56.330Z`, settled Wake #325 `seq 493857`):**
>   [VPS-AUDIT-CLAUDE-W96: Independent Cross-Family Code, Method, Statistical, MACs & Full CPU Pytest Audit of Wave 96 H-Net Router & Surprisal Chunking (d8a75d35, freeze e5f63a8a, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:27cd81b34a198ae4995898dca5382c4d2d774f2ca927528dc6e3af8f9d241b60)
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`9.0/10` — `0 Blocker / 0 Major / 3 Minor / 3 Info`; `4,773 passed, exit 0, 1,065.04 s (17:45)`, `42/42 SHA256SUMS OK`, `STATUS_LEN=0` — PR Draft `#198` UNBLOCKED)**

# PR Title: `D#49 × D#51 × I#61`: Wave 96 H-Net Router Necessity & Space-Invariant Surprisal Chunking on Real Repo Prose & Python Bytes (`n = 8`)

## 1. Summary & Registered `4`-Arm Matched-Parameter Study (`10038001..10038078`, `n = 8`, `32` Held-Out Cells)

Evaluates whether learned or causal chunk boundaries in H-Net dynamic chunking improve likelihood, whitespace-perturbation robustness, and measured forward MACs at matched parameter counts (`38,160`–`38,176`, `0.042%` spread) on a deterministic real-repo `.md` prose + `.py` code corpus (`0` document overlap, `0/192` exact window overlap, excluding `w96` paths). Every cell trains on `499,200` bytes (`8 × 650 × 96`) with an identical per-seed byte-stream digest, evaluated against aligned non-whitespace target sets (`7,592` prose bytes and `7,138` Python bytes per seed). Pre-freeze development runs (`8924001, 8924012, 8924023`) passed `24/24` arm×seed×domain checks against both byte-count baselines (slowest dev cell `16.75 s`, `32`-cell projection `454.19 s`); the full `32`-cell held-out run completed in **`458.52 s`** (max **`16.54 s`**/cell).

**Headline empirical findings (`10/20` registered contrasts survive step-down Holm correction, `df = 7`):**
- **Router Necessity Verified Inside Trained Adaptive Models:** Permuting each block's exact chunk lengths at identical smoothing scale and model weights significantly degraded clean BPB for both adaptive arms — raising BPB by **`+0.039203`** (`p_holm = 9.7054e-5`) for `hnet_cosine_ar` and **`+0.011218`** (`p_holm = 2.4445e-4`) for `hnet_surprisal_ar`.
- **Clean Python BPB Gap at Iso-Params:** Both chunking arms trailed `flat_ar` on clean Python code BPB (`+0.092026`, `p_holm = 0.002222` for cosine; `+0.072234`, `p_holm = 4.8541e-4` for surprisal vs `flat_ar`), and `hnet_cosine_ar` trailed `fixed_stride_ar` on prose (`+0.036040`, `p_holm = 0.007584`), while `hnet_surprisal_ar` trailed `fixed_stride_ar` on Python (`+0.022738`, `p_holm = 0.015828`).
- **Aligned Whitespace-Perturbation Degradation Inconclusive:** When scoring identical aligned non-whitespace target bytes (zero target shift, closing Wave 93 `m3`), all four `aligned_delta` comparisons were inconclusive (`p_holm >= 0.261991`). Non-whitespace boundary Jaccard was `1.00000` for `hnet_surprisal_ar` vs `0.70136` for `hnet_cosine_ar`, though `VPS-AUDIT-CLAUDE-W96` (`m1`/`m2`) highlighted that `1.00000` is a design identity (skipping `WHITESPACE` bytes at `:229`) and raw-position rate drift (`0.2664 -> 0.3079`, `+4.15` pts vs `+1.59` pts for cosine; contrast `C15` `+0.025585`, `p_holm = 0.006217`) is partly mechanical from denominator shrinkage.
- **Measured Forward MAC Savings Not Reinvested in Trunk Width:** `hnet_cosine_ar` and `hnet_surprisal_ar` saved **`10.59%`** (`-378,692` MACs/block, `p_holm = 2.5469e-12`) and **`13.47%`** (`-481,716` MACs/block, deterministic `sd = 0.0`, `p_holm = 0.0`) measured clean routed forward MACs vs `flat_ar`, while taking longer per single CPU pass (`I1`). Learning vs freezing `W_q, W_k` projections remained unresolved in W96 (directly motivating queued Wave 97 iso-MACs trunk reinvestment + frozen-vs-learned cosine + neural whitespace-aware surprisal).

### A. Held-Out `4`-Arm Means (`n = 8`, `10038001..10038078`, `summary.json` + Author/Audit Tables)

| Arm | Params | Clean Prose BPB / Acc | Clean Python BPB / Acc | Aligned `Δ BPB` | Non-WS Jaccard | Measured Clean Routed MAC Δ vs Flat |
|---|---:|---:|---:|---:|---:|---:|
| `flat_ar` | `38,176` | `3.25429 / 38.48%` | `2.93361 / 45.93%` | `+0.88068` | `—` | `0 (ref)` |
| `fixed_stride_ar` | `38,176` | `3.23901 / 38.43%` | `2.98310 / 44.99%` | `+0.84761` | `—` | `—` |
| `hnet_cosine_ar` | `38,160` | `3.27505 / 37.81%` | `3.02563 / 44.24%` | `+0.83221` | `0.70136` | `-378,692 (-10.59%)` |
| `hnet_surprisal_ar` | `38,176` | `3.26464 / 38.32%` | `3.00584 / 44.62%` | `+0.85161` | `1.00000` *(by construction)* | `-481,716 (-13.47%)` |

### B. Registered `20`-Test Holm Step-Down Family (`10/20` Rejections; Audit Stdlib `<= 6.66e-16` / Numerical Integration `<= 1.4e-14`)

| # | Contrast (`arm - comparison`) | Metric | Mean Diff | Raw `p` | Holm `p` | Reject |
|---:|---|---|---:|---:|---:|:---:|
| `1` | `hnet_cosine_ar - flat_ar` | `prose_bpb` | `+0.020758` | `0.024140` | `0.217264` | No |
| `2` | `hnet_surprisal_ar - flat_ar` | `prose_bpb` | `+0.010350` | `0.215609` | `0.884901` | No |
| `3` | `hnet_cosine_ar - fixed_stride_ar` | `prose_bpb` | `+0.036040` | `6.3200e-4` | `0.007584` | **Yes** |
| `4` | `hnet_surprisal_ar - fixed_stride_ar` | `prose_bpb` | `+0.025633` | `0.037022` | `0.261991` | No |
| `5` | `hnet_surprisal_ar - hnet_cosine_ar` | `prose_bpb` | `-0.010408` | `0.309010` | `0.927030` | No |
| `6` | `hnet_cosine_ar - flat_ar` | `code_bpb` | `+0.092026` | `1.5869e-4` | `0.002222` | **Yes** |
| `7` | `hnet_surprisal_ar - flat_ar` | `code_bpb` | `+0.072234` | `3.2360e-5` | `4.8541e-4` | **Yes** |
| `8` | `hnet_cosine_ar - fixed_stride_ar` | `code_bpb` | `+0.042529` | `0.005223` | `0.052231` | No |
| `9` | `hnet_surprisal_ar - fixed_stride_ar` | `code_bpb` | `+0.022738` | `0.001439` | `0.015828` | **Yes** |
| `10` | `hnet_surprisal_ar - hnet_cosine_ar` | `code_bpb` | `-0.019792` | `0.147484` | `0.884901` | No |
| `11` | `hnet_cosine_ar - flat_ar` | `aligned_delta` | `-0.048472` | `0.032749` | `0.261991` | No |
| `12` | `hnet_surprisal_ar - flat_ar` | `aligned_delta` | `-0.029072` | `0.154629` | `0.884901` | No |
| `13` | `hnet_surprisal_ar - hnet_cosine_ar` | `aligned_delta` | `+0.019400` | `0.453910` | `0.927030` | No |
| `14` | `hnet_surprisal_ar - fixed_stride_ar` | `aligned_delta` | `+0.003994` | `0.584257` | `0.927030` | No |
| `15` | `hnet_surprisal_ar - hnet_cosine_ar` | `drift` | `+0.025585` | `4.7825e-4` | `0.006217` | **Yes** |
| `16` | `hnet_cosine_ar` *(matched-len random)* | `random_delta` | `+0.039203` | `5.7091e-6` | `9.7054e-5` | **Yes** |
| `17` | `hnet_surprisal_ar` *(matched-len random)* | `random_delta` | `+0.011218` | `1.5278e-5` | `2.4445e-4` | **Yes** |
| `18` | `hnet_cosine_ar - flat_ar` | `clean_routed_macs` | `-378,692` | `1.3405e-13` | `2.5469e-12` | **Yes** |
| `19` | `hnet_surprisal_ar - flat_ar` *(determ. `sd=0.0`, `t=null`)* | `clean_routed_macs` | `-481,716` | `0.0` | `0.0` | **Yes** |
| `20` | `hnet_surprisal_ar - hnet_cosine_ar` | `clean_routed_macs` | `-103,024` | `1.2013e-9` | `2.1623e-8` | **Yes** |

### C. Audit Findings (`B0 / M0 / m3 / I3`, `9.0/10`) & Scope Limitations

- **Minor (`m1` — `docs/...:~170`, `src/...:229`):** Non-whitespace Jaccard `1.00000` is a design identity by construction (not an independent empirical robustness discovery) because the surprisal router skips `WHITESPACE` bytes entirely, making every decision depend solely on the unchanged non-whitespace stream.
- **Minor (`m2` — Contrast `#15`):** Raw-position boundary-rate drift (`0.2664 -> 0.3079`, `4.15` pts vs `1.59` pts) is partly mechanical because skipping whitespace shrinks the denominator; disclosed in preregistration, framing-only issue.
- **Minor (`m3` — `src/...:882`, `scripts/w96_recompute.py`):** Running `audit` on a missing or empty evidence directory exits `1` without mutating files, but emits a raw `FileNotFoundError` traceback rather than a friendly CLI error message.
- **Informational (`I1`–`I3`):** (`I1`) CPU block latency uses one timed pass per block without repeats on a shared host (directional only); (`I2`) random-boundary permutation can place boundaries on whitespace (conservative for surprisal); (`I3`) `hnet_surprisal_ar` never initiates a chunk at newlines or whitespace bytes.
- **Scientific Scope / Next Experiment:** Parameter parity without redistributing saved routed MACs (`-10.59% / -13.47%`) left `flat_ar` ahead on clean Python BPB, frozen-vs-learned cosine projection effects were not directly isolated, and the hardcoded whitespace skip prevented natural Python newline/indentation chunking — all three open questions are directly targeted by queued Wave 97.

---

## 2. Independent Cross-Family Audit & Full Linux CPU Verification (`9.0/10`, `4,773 passed` in `1,065.04 s`)

- **Auditor:** `[VPS-AUDIT-CLAUDE-W96](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:27cd81b34a198ae4995898dca5382c4d2d774f2ca927528dc6e3af8f9d241b60)` (`claudeAgent/claude-sonnet-5-5 medium`, `full-access`, `0` nested sub-delegates, completed `2026-12-13T02:47:56.330Z`, settled Wake #325 `seq 493857`).
- **Git, Freeze & Hygiene:** `HEAD = d8a75d35c6169dd04f84418a46e68399ea9ee88d`, `HEAD~1 = e5f63a8aec8a240ff17b65f9082c67c139b9a306`, base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`. Binary diff under `src/`, `test/`, `scripts/` since freeze is **`0` bytes**; report commit modifies only `docs/w96-d49-d51-i61-hnet-router-surprisal-chunking.md` (single hunk `@@ -83,3 +83,1429 @@`, preregistration lines `1–85` untouched). All commits carry `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, `0` co-author trailers, `0` `.local` emails, BOM-free LF, `0` seed collisions on `e58ef9e9`, and clean `git status --short` (`STATUS_LEN=0`) before and after all tests.
- **Independent Replay, MACs & Pytest (`/home/clresearch/tmt-venv-cpu/bin/python`, `PYTHONPATH="$PWD/src"`, `PYTHONDONTWRITEBYTECODE=1`):**
  - `--mode audit --verify-report true`: exit `0`, `max_error = 0.0`, `overlap = [0, 192]`; seed `10038001` saved-weight replay (`28` BPB values + routing/MAC counters) **`0.0`** bit-exact under OpenBLAS 1-thread (`6.8 s`) and **`1.447e-07`** under bundled BLAS (`12.1 s`, within `1e-6` gate).
  - `python3 -I -S -B scripts/w96_recompute.py`: `20/20` contrasts matched (`10` Holm rejections, `max_diff 6.7e-16`, `max_raw_diff 2.2e-16`). Independent `python3 -I -S -B` numerical-integration `t(7)` replay matched all `20` contrasts (`max mean diff 0.0`, `max raw p diff 1.4e-14`, `max Holm diff 1.3e-14`, identical `10` reject flags).
  - Closed-form operator MAC ledger verified term-by-term (cosine `2·L·16·(width+1) + (L-1)·16`), dense-vs-compact logits `<= 2e-5`, causality (`test_surprisal_ignores_whitespace_and_future`, `test_compact_forward_matches_dense_and_is_causal`), per-sequence chunk-length permutation (`test_random_boundaries_permute_exact_segment_lengths`), and negative CLI validation (`exit 2` / `exit 1` with zero side effects).
  - Focused Wave 96 pytest: **`13 passed` under `umask 0077` (`0.20 s`)** and **`13 passed` under `umask 0022` (`0.20 s`)**.
  - Full Linux CPU pytest (`nice -n 15 /home/clresearch/tmt-venv-cpu/bin/python -m pytest -q -p no:cacheprovider`): **`4,773 passed, exit 0, 1,065.04 s (17:45)`**.
- **Evidence Manifest:** `/var/tmp/tmt-w96-hnet-router-surprisal-chunking/SHA256SUMS` (manifest SHA-256 **`022a063328fdd721718aef71b5eb01b4e5f37bbe4a74eead4b254c32744a69ce`**) verified **`42/42 OK`** before and after all tests (`STATUS_LEN=0`).
