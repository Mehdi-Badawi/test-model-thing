> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w30-d52-salience-kv-overload-multibind` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `3b5b569aeb7f2e6b29d1ddf201432f846273ca51` *(remediation note 2 & worker-cap/zero-hit hardening over `9b991119da2fec77838c964c96e6377b0a075ab1` and freeze `844e2af510905cf58ab5ba51875ba163158d0914`; `git diff --binary 844e2af510905cf58ab5ba51875ba163158d0914..HEAD -- src/tmt/model/salience_kv_v2.py src/tmt/runtime/i48_benchmark.py docs/w30-d52-salience-kv-overload-multibind-prereg.md` is `0` bytes; `120/120` statistical rows unchanged; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Round-2 Re-Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `0` blockers, Codex `9/10`)** (`VPS-REAUDIT2-CODEX-W30-D52-OVERLOAD`, `codex/gpt-6.2-sol`, **`346 passed` in `48.97s`** VPS Linux CPU; author `R-W30-FIX2-CLAUDE-D52-OVERLOAD-M1L1` **`346 passed in 44.02s`** Host R WSL1 `Ubuntu`)

# PR Title: `D#52 / I#48`: Salience-KV Capacity Overload (`K <= 24` vs `M = 16`), Multi-Binding & In-Place Key Revision (`n = 5`)

## Summary & Held-Out Results (`(27901, 27912, 27923, 27934, 27945)`, `n = 5`, paired Student-$t$ `df = 4`, Holm `m = 6` per metric, `0.24%` param spread)
Additive Wave 30 benchmark testing whether `salience_kv` (`M = 16` slots) scales toward and past slot capacity (`K = 4, 8, 16, 24`) and whether a zero-extra-parameter content-addressed in-place overwrite (`salience_kv_overwrite`) curbs obsolete-value intrusion when definitions are revised:

- **Preregistered Verdict (`overwrite_wins`): NO (`4 / 6` clauses pass):**
  - `salience_kv_overwrite` beats dense SWA and stride on capacity and revision (`p_holm <= 0.0006` / `<= 0.0003`), causes no collateral damage on unrevised symbols (`96.4%`), and preserves prose BPB (`0.491` vs `0.506` `salience_kv` and `0.537` dense; `-0.046`, `p_holm = 0.038`).
  - However, the two clauses comparing directly against `salience_kv` miss Holm significance because one `salience_kv` seed failed to train (`SD = 21-24 pp`): latest-value recall `+19.8 pp` (`5/0/0`, `p_raw = 0.067`, `p_holm = 0.134`) and obsolete-value intrusion `-14.3 pp` (`0/5/0`, `p_raw = 0.023`, `p_holm = 0.091`).
- **Capacity Across `K = 4 / 8 / 16 / 24` (`@48/80/128`, `M = 16`, chance `25%`):**
  - `salience_kv_overwrite`: **`99.0% / 97.0% / 90.8% / 76.1%`** (holds through `K = M = 16`; smooth degradation above capacity; beats dense `48.6% / 44.8% / 36.5% / 34.1%` and stride `46.0% / 41.0% / 37.0% / 34.3%` at every `K`, `p_holm <= 0.0006`).
  - `salience_kv`: `88.0% / 85.4% / 77.9% / 67.2%`.
  - Within-window (`@16`): `100.0%` at every `K` for `salience_kv_overwrite` vs `86-91%` for `salience_kv`.
- **In-Place Revision (`K = 8`, `4` revised symbols):**
  - Latest-value beyond-window recall: `salience_kv_overwrite` **`95.3 +/- 6.7%`** vs `salience_kv` `75.5 +/- 23.8%` vs dense `37.1%` vs stride `35.1%`.
  - Obsolete-value intrusion: `salience_kv_overwrite` **`1.8 +/- 2.4%`** vs `salience_kv` `16.1 +/- 11.1%` vs dense `32.3%` / stride `31.6%`.
  - Bank slot telemetry: latest token present `92.4%` vs obsolete `6.6%` (`86.1%` clean overwrite) for `salience_kv_overwrite`, vs `68.0% / 69.0%` (`7.2%` clean) for `salience_kv`.
- **Throughput Cost (reported, non-gating, non-Holm-significant at `n = 5`):** Train `1,765 +/- 432` vs `2,068 +/- 240` tok/s (`salience_kv`, `~15%` scan overhead), probe forward `7,669 +/- 1,691` vs `8,571 +/- 614` tok/s (`~10%`), streaming eval `132 +/- 64` vs `143 +/- 59` vs `207 +/- 111` (dense) tok/s.

## Scope & Residual Low Disclosure (`M1` & `L1` Closed in Code; `1` Non-Blocking Low in Note 2)
- **`M1` closed:** `cond_acc` returns `n/a (0 hits)` whenever hit count is `0` (`@48`/`@128` `K=4` stride rows fixed), and Summary item 6 clarifies `99.8%` is bank availability rather than proving a bank-only route.
- **`L1` worker cap enforced:** Parser sets `allow_abbrev=False` and rejects abbreviations/out-of-range `--workers`; `run_benchmark` enforces `1 <= workers <= MAX_WORKERS = 4`.
- **Residual `Low` (disclosure only):** Remediation Note 2 states `cap_workers` rejects repeated `--workers` flags, whereas passing repeated in-range flags (e.g., `--workers 4 --workers=1`) is accepted by the parser with the last in-range value winning; the 4-worker cap still holds.

## LF-Normalized SHA-256 Digest Manifest (`3b5b569aeb7f2e6b29d1ddf201432f846273ca51`)
- `src/tmt/model/salience_kv_v2.py` *(unchanged vs freeze `844e2af5`)*: `12650f619d12d9752246622cda7649d6c77a0e33206516bf1727a5a087a30f6c`
- `src/tmt/runtime/i48_benchmark.py` *(unchanged vs freeze `844e2af5`)*: `fcc1546a6839f9ff9141b90f46af444c621fad8c627afb903bf2c9f73dafafb3`
- `docs/w30-d52-salience-kv-overload-multibind-prereg.md` *(unchanged vs freeze `844e2af5`)*: `67f1ba6cb399b61cc6c784a058e179ba0bf1d2c26f6b12df3cc7cede25a385fe`
- `src/tmt/runtime/w30_kv_overload_benchmark.py`: `7e99a1db064f757da711b43368a4fa8f2e4ca8c8fed00aef316899ef3818d1a7`
- `test/runtime/test_w30_kv_overload.py`: `137d603e9ee207d418139d06f33d67dc7c6f81837af26a2591500c2204e19ae2`
- `scripts/w30_kv_overload_run.py`: `892c4ba17eff84e6b2b4b15b38ff559c24c38b11294d2bda81ad864af5d481d1`
- `scripts/w30_report.py`: `0b145a4d9c2d4ccc1c749d3eb0fe8f613763962726c092cc9ff0db0fd0dfe183`
- `docs/w30-d52-salience-kv-overload-multibind.md` *(pre-note 2)*: `c8ce882c3c7c7370623d1d5979e2f1e6086c7e2b14190883d846fe7134ec2f8b`
