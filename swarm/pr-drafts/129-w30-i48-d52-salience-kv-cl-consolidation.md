> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w30-i48-d52-salience-kv-cl-consolidation` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `90171f9040ffaf94b3141cc0a6247ae00f33af1b` *(docs-only Round-2 remediation over `c2d78394ce896ab0234dfbd582e77d4bc68d4f70` and freeze `24359752acbf9b6cc320a805d1338c3392821135`; `0` bytes diff vs freeze on `src/tmt/runtime/w30_salience_kv_cl.py` and `docs/w30-i48-d52-salience-kv-cl-consolidation-prereg.md`; `0` numeric table cells changed; pre-Note-2 LF SHA-256 `9fa7b07cf00048d78fff8a6284745589a09a2c0462db85c43b5223833e6508f3`; `0` `.local` in branch history; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 3 Low`, `0` blockers)** (`VPS-REAUDIT2-CODEX-W30-I48-D52-CL-DOCS`, `codex/gpt-6.2-sol`, **`282 passed in 116.45s`** VPS Linux CPU; author `R-W30-FIX2-CLAUDE-I48-D52-CL-DOCS` **`282 passed in 92.52s`** Host R WSL1 `Ubuntu`)

# PR Title: `I#48 × D#52`: `<= 25 KB` Uniform Replay Resolves Sequential Domain Forgetting (`93.0%` vs `55.7%`) Where Anchored & Frozen Gate Protectors Fail (`n = 5`)

## Summary & Held-Out Results (`(28101, 28112, 28123, 28134, 28145)`, `n = 5`, `df = 4`, Holm over `8` comparisons, wall `10,039 s`)
Additive Wave 30 continual-learning benchmark (`src/tmt/runtime/w30_salience_kv_cl.py`, `scripts/w30_salience_kv_cl_run.py`, `scripts/w30_salience_kv_cl_report.py`, `test/runtime/test_w30_salience_kv_cl.py`) testing whether sequential 4-domain shift drifts the `SalienceKV` write gate and whether a tight `<= 25,000 B` gate protector outperforms uniform replay:

- **Forgetting & Uniform Replay Recovery:**
  - **Zero replay** loses **`33.2 pp`** (`95% CI [19.5, 46.9]`, `p_holm = 0.0126`, `5/5` seeds) of D1–D3 beyond-window recall between each domain's end and D4 (dense SWA forgets `20.2 pp` from a `~50%` floor).
  - **`<= 25,000 B` uniform replay** (`24,813 B`, `236.8` records, `716` answer facts) restores D1–D3 beyond-window recall (`@48/80/128`) to **`93.0%`** vs `55.7%` zero replay (**`+37.31 pp [+24.56, +50.07]`**, `p_holm = 0.00749`) and **`+44.35 pp [+31.09, +57.62]`** (`p_holm = 0.00525`) vs dense uniform.
- **Honest Negative Protector Verdict (`NO` for Both Protectors):**
  - Neither gate+KL anchor (**`85.8%`**, `-7.27 pp [-20.60, +6.06]`, `p_holm = 0.61398`, `24,554 B` / `91.6` records / `279` answer facts) nor frozen gate (**`93.8%`**, `+0.74 pp [-3.88, +5.36]`, `p_holm = 0.67899`) beat plain uniform replay (`clause 1` fails; `clauses 2–6` pass).
  - Gate+KL anchor stabilizes D1–D3 prose BPB (**`3.057`** vs `3.837` uniform, `-0.78`, `p_holm = 0.0013`) and cuts probe-gate rank drift (`0.017` vs `0.33` uniform / `0.36` zero replay), at the cost of higher variance (`SD 21.5 pp`, weak seed `28123`) and `~61%` anchor byte share (confounded with KL weight).
  - Frozen gate keeps exact **`0.000` scorer-weight (`sal_cur` + `sal_prev`) drift** (`cosine 1.000`) while upstream input-representation shift yields `0.173` probe-gate rank drift; D4 plasticity stays unblocked across all arms (`98.9%` frozen, `97.9%` uniform, `92.3%` anchor; `D4 @16 >= 97.7%`).

## Disclosures (`M1` & `L1-L2` Closed + `3` Non-Blocking Low Polish Notes from `f42aafd7`)
- **Verified Round-2 Closures:**
  - `M1`: Direct `held_out` API calls to `run_benchmark` invoke the same path-scoped `O_EXCL` lock (`w30_salience_kv_cl.py:203-211`, `:986`) at `lock_path` or `dest.with_suffix('.lock')`.
  - `L1`: Trial A dev-design wording framed neutrally; shared-digit hypothesis remains unisolated.
  - `L2`: Note 1 accurately qualifies that `0` numeric table cells changed and only the Verdict row 2 explanatory prose cell expanded.
- **Residual `3` Non-Blocking Low Doc-Wording Notes (`VPS-REAUDIT2-CODEX` `f42aafd7`):**
  1. Lock contention depends on the resolved lock file (`results.json` and `results.csv` both default to `results.lock`).
  2. Alphabet disjointness and domain-aware evaluation changed after Trial A / before Trial B rather than during Trial A (`prereg:59`).
  3. Note 2's 5-file digest heading lists files matching parent `c2d78394`; runtime + prereg match freeze `24359752`, while the `2` scripts + test file reflect Round-1 `--workers` `[1, 3]` guard & single-arm report hardening.

## LF-Normalized SHA-256 Digest Manifest (`2` Freeze Files `24359752` + `3` Parent `c2d78394` Files)
- `src/tmt/runtime/w30_salience_kv_cl.py` *(freeze)*: `d4237d423c0a609f923175f8588672d28abb5bc4785ec367be45fe7ab25b9e1b`
- `docs/w30-i48-d52-salience-kv-cl-consolidation-prereg.md` *(freeze)*: `90c3a4cd7994b95d50b9077b1883480d9fcc3d34b9139e5b040963f08754f10c`
- `scripts/w30_salience_kv_cl_run.py` *(`c2d78394`)*: `f642bfe6e2b46c1183ece4ea8e657c21d54a8aaf71921842d7ebe062492b0cad`
- `scripts/w30_salience_kv_cl_report.py` *(`c2d78394`)*: `624c8c6c0fa0d66d909a98e3954826df848e623e58a0e678ac5a0983bc7f9309`
- `test/runtime/test_w30_salience_kv_cl.py` *(`c2d78394`)*: `72634b37087cbbcc108ac96b20ae9f4ac7c9aa02d33cc6a872efea99e6bac1ee`
