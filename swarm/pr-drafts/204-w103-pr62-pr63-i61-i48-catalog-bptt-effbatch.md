> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w103-pr62-pr63-i61-i48-catalog-bptt-effbatch` *(local on Host R `DESKTOP-RQ4U46R` `C:\Users\hbada\.t3\worktrees\test-model-thing\feat-w103-pr62-pr63-i61-b26ff926368a3461` pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit Chain:** Report `c3ff8fbbfe98d5304c22796e96d9d9d024ad4982` *(`1` file `+235/-0`: `docs/w103-pr62-pr63-i61-i48-catalog-bptt-effbatch.md`; `0 B` diff under `src/`, `test/`, `scripts/`; first `8,087` bytes byte-identical to freeze; matches freeze doc + `$EV/report.md` [`643837b589db7d1b8bb7ef23d5f1bb06be181bbd88a9342ea892a2fa7365fc9b`] + manifest anchor)* -> Freeze `d770fe95fb43e146ce092215b6e380305a342bdf` *(`9` files, `+1,278` insertions)* -> Certified Base `e58ef9e9729b2bb5854ba57b4555a02e0a243709` *(`0` base seed collisions across dev `8931001, 8931012, 8931023` & held-out `10045001..10045078` [all `101` integers checked]; `0` held-out reruns; `STATUS_LEN = 0` before & after)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-15T02:04:58.676Z`, settled Wake #372 `seq 1397213`):**
>   [R-W103-CODEX-PR62-PR63-I61-I48-CATALOG-BPTT-EFFBATCH: Wave 103 PR#62 x PR#63 x I#61 x I#48 4x2 Iso-MACs & Iso-Effective-Batch (M=B*K=32) Factorial Testing Block Catalog (tmt0, mamba, gdn, swa+relpos) x BPTT Split (B=32,K=1 vs B=1,K=32) & Context-Utilization Gain on Real Repo Prose & Python Bytes (n=8, 10045001..10045078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:a1b602ffe1b302414f9906ed98ac142b19afe0dd076bfb00bbdd7b259fcce503)
> - **Independent Cross-Family Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-15T03:00:41.028Z`, settled Wake #373 `seq 1398095`):**
>   [R-AUDIT-CLAUDE-W103: Independent Cross-Family Code, Method, Statistical, FLOPs, Context-Gain, Replay & Full WSL1 Pytest Audit of Wave 103 Block Catalog x Matched-M=32 BPTT (c3ff8fbb, freeze d770fe95)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:47e7776520eddc06a6b7f922b4b7889775fbd712688352cb7e7b3110884ca063)
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`8.5/10` — `0 Blocker / 0 Major / 4 Minor / 4 Info`; focused `25 passed` both umasks; author full WSL1 CPU pytest `4,784 passed, 1 skipped, 1 warning in 998.14 s`; auditor `nice -n 10` full suite `4,782 passed, 2 failed [environmental Wave 52 uid 65534 vs /root drwx------], 1 skipped, 2 warnings in 1,127 s`; `4/4 SHA256SUMS OK e7a1f13b...` before & after; no runner remediation commit required before staging PR Draft `#204`)**

# PR Title: `PR#62 × PR#63 × I#61 × I#48`: Wave 103 `4 × 2` Iso-Dense-MACs & Iso-Effective-Batch (`M = B * K = 32`) Factorial Across Block Catalog (`tmt0`, `mamba`, `gdn`, `swa+relpos`) & Context-Utilization Gain (`n = 8`)

## 1. Summary & Reconciling Wave 99 vs Wave 102 (`10045001..10045078`, `n = 8`, `64` Held-Out Cells)

Wave 99 reported strong `K = 32` gains across the `PR#62` block catalog at fixed `B`, whereas Wave 102 found `K = 32` vs `K = 1` non-significant for BPB when effective batch `M = B * K = 32` was held constant on diagonal `tmt0_pscan` and `mamba_diag_pscan`. Wave 103 tests all `4` core `PR#62` blocks (`tmt0_pscan`, `mamba_diag_pscan`, `gdn_gated`, `swa_relpos`) crossed with the `2` matched `M = 32` BPTT splits (`b32_k1`: `B = 32, K = 1` vs `b1_k32`: `B = 1, K = 32`, equal `4,416` updates across all `64` held-out rows) on real repository Prose and Python bytes, plus context-utilization gain (`ctx_gain = mean short4 BPB - final full-context BPB`).

Pre-freeze dev verification (`8931001, 8931012, 8931023`; `24` cells) cleared all baseline gates (worst margin `0.0245 BPB`, exact `0.0` gradient causality at `K=1` & `K=32` including non-zero carried state, `0` shared lines across `15` corpus pool pairs, `711.189 s` projected runtime). The single `64`-cell held-out run completed in **`626.01 s`** (`/var/tmp/tmt-w103-catalog-bptt-effbatch`), yielding **`32/180` Holm-Bonferroni rejections** (`df = 7`: `H1 8/36`, `H2 4/36`, `H3 20/108`):

- **Diagonal blocks reproduce Wave 102 while GDN (`gdn_gated`) benefits decisively from `K = 32` BPTT at matched `M = 32`:** Neither diagonal recurrence survived Holm on `prose_p1` (`tmt0_pscan` `-0.04236 BPB`, `p_holm = 1.0`; `mamba_diag_pscan` `-0.03640 BPB`, `p_holm = 1.0`) or `python_final` (`tmt0_pscan` `-0.09086 BPB`, `p_holm = 0.1191`; `mamba_diag_pscan` `-0.09495 BPB`, `p_holm = 0.2889`), whereas **`gdn_gated` `K32` beat `K1` on both Prose (`-0.15317 BPB`, `p = 5.714e-7`, `p_holm = 9.314e-5`) and Python (`-0.17588 BPB`, `p = 4.541e-5`, `p_holm = 0.007220`)**.
- **Long-range context utilization (`ctx_gain`) separates delta/attention blocks from diagonal scans:** `K = 32` increased Prose `ctx_gain` for `gdn_gated` and `swa_relpos`, and Python `ctx_gain` for `gdn_gated`.
- **Interactions, Targets & Pareto Frontier:** All `4` significant Arch × Horizon (`H2`) interactions concerned throughput; every cell reached the Prose target; no within-architecture FLOPs-to-target contrast survived Holm correction; and the throughput–BPB Pareto frontier contained both Mamba splits, `gdn_gated K32`, and `swa_relpos K32`.

### Verified Contrast Excerpts (`df = 7`, `180` Total Contrasts: `H1 8/36`, `H2 4/36`, `H3 20/108`)

| Family | Metric | Contrast | Estimate | SE | Raw `p` | Holm `p` | Rejected |
|---|---|---|---|---|---|---|---|
| `H1` | `prose_p1` | `tmt0_pscan: K32 - K1` | `-0.04236` | `0.02546` | `0.1401` | `1.0` | `False` |
| `H1` | `prose_p1` | `mamba_diag_pscan: K32 - K1` | `-0.03640` | `0.02178` | `0.1385` | `1.0` | `False` |
| `H1` | `prose_p1` | `gdn_gated: K32 - K1` | `-0.15317` | `0.00895` | `5.714e-7` | `9.314e-5` | **`True`** |
| `H1` | `prose_p1` | `swa_relpos: K32 - K1` | `-0.09669` | `0.01560` | `0.0004467` | `0.06567` | `False` |
| `H3` | `prose_p1` | `b32_k1: mamba_diag_pscan - swa_relpos` | `-0.03696` | `0.00470` | `0.0001018` | `0.01568` | **`True`** |
| `H1` | `python_final` | `tmt0_pscan: K32 - K1` | `-0.09086` | `0.01634` | `0.0008506` | `0.1191` | `False` |
| `H1` | `python_final` | `mamba_diag_pscan: K32 - K1` | `-0.09495` | `0.02022` | `0.002222` | `0.2889` | `False` |
| `H1` | `python_final` | `gdn_gated: K32 - K1` | `-0.17588` | `0.01973` | `4.541e-5` | `0.007220` | **`True`** |
| `H1` | `python_final` | `swa_relpos: K32 - K1` | `-0.07866` | `0.04109` | `0.09711` | `1.0` | `False` |
| `H3` | `total_to_target` | `b1_k32: gdn_gated - swa_relpos` | `+164,361,496` | `18,844,633` | `5.229e-5` | `0.008262` | **`True`** |

---

## 2. Scope, Caveats & Freeze-Checkout Audit Instructions

1. **`m1` — Native Audit Guard at Commit 2 `HEAD` (`scripts/run_w103_catalog_bptt_effbatch.py:130`):** Running `--mode audit --verify-report true` directly from report commit `c3ff8fbb` returns exit `2` (`"code differs from freeze"`) because the freeze check compares every registered file — including `docs/w103-pr62-pr63-i61-i48-catalog-bptt-effbatch.md` — against its freeze copy. Independent audit `R-AUDIT-CLAUDE-W103` confirmed that patching only the runner breaks its own freeze check and weakens the `0 B` freeze invariant, recommending instead documenting freeze-checkout auditing here:
   ```bash
   # Reproduce the verified native audit (exit 0) against Freeze d770fe95 without mutating the repo:
   TMP_AUDIT=$(mktemp -d)
   git archive d770fe95fb43e146ce092215b6e380305a342bdf | tar -x -C "$TMP_AUDIT"
   # Run scripts/run_w103_catalog_bptt_effbatch.py --mode audit inside $TMP_AUDIT against /var/tmp/tmt-w103-catalog-bptt-effbatch
   ```
2. **`m2` — Zip Trailing-Byte Handling:** One trailing NUL appended to `weights.npz` alongside a regenerated manifest is ignored by Python's `zipfile` reader; the separately anchored `SHA256SUMS` digest in `docs/w103-pr62-pr63-i61-i48-catalog-bptt-effbatch.md` catches it.
3. **`m3` — Line-Level Deduplication Distribution Shift:** Split-first assignment with `train > dev > held` priority dedup drops `66.4%` of raw dev Python lines and `61.6%` of raw held-out Python lines as train duplicates (leaving `~9–11%` near-duplicates in train), making eval pools harder than natural distribution; cross-arm comparisons remain internally valid.
4. **`m4` — Dense MACs vs Total Modeled FLOPs:** Parameter counts match within `1.257%` and dense GEMM MACs are identical at `5,136` across all `4` blocks, while total modeled FLOPs/transition differ by up to `34.6%` (`gdn K32 53,977` vs `tmt0 K1 40,109`; within `K32`, `swa` `+17%` and `gdn` `+33%` over `tmt0`), addressed cleanly under true iso-total-FLOPs in Wave 104.
5. **Informational (`I1–I4`):** Standalone recompute skips `weights.npz` by design (`I1`); evaluation accounts for `24–27%` of total modeled FLOPs (`I2`); two Holm rejections sit at `0.0485` with closest retained `0.0531` (`I3`); auditor's full WSL1 pytest had `2` environmental failures on Wave 52's unprivileged `uid 65534` test due to `/root` being `drwx------` (`0` Wave 103 failures, `I4`).

---

## 3. Independent Cross-Family Audit & WSL1 Verification (`8.5/10`)

- **Provenance & Checksums:** `c3ff8fbb` -> `d770fe95` -> `e58ef9e9` linear, `0 B` diff under `src test scripts`, first `8,087 B` byte-identical, clean BOM-free LF & author/trailer hygiene, `STATUS_LEN = 0`, `4/4 SHA256SUMS OK` (`e7a1f13bdc3e025a151fbdea4e910f1b79775597d466ea79e05aa714f0abc343`) before & after:
  - `643837b589db7d1b8bb7ef23d5f1bb06be181bbd88a9342ea892a2fa7365fc9b  report.md`
  - `867eda6ddb719696debe24bf040a968c554f30fba35539ee973cb55c57db6335  rows.jsonl`
  - `9ff84672c2d0f39d434a3cd8f8a880fade14f455b7dead9c3977da3743fd6f9c  summary.json`
  - `bc71b7821d30907176cdeacf2853f5927a7fd28f6faa4f87b4d84b0ca59ada6f  weights.npz`
- **Replay, Tamper & Independent Statistics:** Read-only `git archive d770fe95` native audit exited `0` (`64` cells, `1,152` arrays, `replay_max_bpb_diff = 0.0`, bit-exact `ctx_gain`); tamper matrix exited `2` on extra file (`N1`), all `5` missing/stale-manifest cases, regenerated-manifest tampering of `report.md`/`rows.jsonl`/`summary.json`, duplicate JSON keys (`1e999` & finite), `NaN`/`Infinity`/`-Infinity`, and `weights.npz` bit-flip; standalone `-I -S -B` recompute exited `0` (`64` cells, `180` Holm tests, `32` rejected); independent stdlib Simpson `t(7)` verifier matched all `180` contrasts with max relative error `3e-11`.
- **WSL1 Linux CPU Pytest (`/root/tmt-venv-cpu/bin/python`):** Focused Wave 103 tests passed `25/25` under both `umask 0077` (`4.46 s` author) and `umask 0022` (`4.35 s` author); author full WSL1 pytest `4,784 passed, 1 skipped, 1 warning in 998.14 s`; auditor `nice -n 10` full suite `4,782 passed, 2 failed [environmental W52 uid 65534 vs /root drwx------], 1 skipped, 2 warnings in 1,127 s`.
