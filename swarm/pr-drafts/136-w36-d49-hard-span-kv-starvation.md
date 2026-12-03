> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w36-d49-hard-span-kv-starvation` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `6145a66e34eca7d2e7edf9c9a7bf4b1731b0956f` *(report commit over freeze `5c54e3c0fd3cb5912dc7c7418428665297637dd9` based on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d`; `git diff a1f64693db246e938c40bcdb194236f4fc7c889d..HEAD` touches ONLY the `5` new `w36` files [`0` bytes diff on all pre-existing Showcase files]; `git diff 5c54e3c0fd3cb5912dc7c7418428665297637dd9..HEAD` touches ONLY `docs/w36-d49-hard-span-kv-starvation.md` [`0` bytes diff on `src/`, `scripts/`, `test/`, and `*-prereg.md`]; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 4 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W36-D49-D52-STARVATION-KV`, `mcp:2b1a1a61-c82f-49ec-89d4-5ecb44558df7`, `claudeAgent/claude-sonnet-5-5`, **`1,527 passed, 0 failed, 0 skipped in 692.01s (0:11:32)`** native Linux VPS CPU, including `#131`'s `renameat2(RENAME_NOREPLACE)` test passing `0`-skipped natively; `5/5` LF SHA-256 digests and all Holm `df = 7` statistics independently verified; Host R WSL1 `1,526 passed, 1 skipped in 503.49s` on WSL1 `ENOSYS`)

# PR Title: `D#49` × `D#52`: High-Power `n = 8` Hard-Span Recurrence Starvation with CMS-FFN, Self-Modifying Titans, & `SalienceKVSWABlock` (`n = 8`)

## Summary & Held-Out Results (`(735001, 735012, 735023, 735034, 735045, 735056, 735067, 735078)`, `n = 8`, `df = 7`, `48` Cells, `45m 37s`, Matched `1.905% <= 2.0%`)
Wave 36 (`feat/w36-d49-hard-span-kv-starvation`) builds strictly additively (`0` bytes diff on `a1f64693`) to increase statistical power from `n = 5` (Wave 25) to `n = 8` on the `D#49` hard-span recurrence-starvation benchmark (random chance `12.5%` over `8` values across spans `32`, `64`, `96`), testing `6` parameter-matched arms (`24,929–25,404` params, spread `1.905% <= 2.0%`) including a parameter-matched `gdn@0.5+salience_kv` arm (`D#52`).

Means ± sample SD across the `8` held-out seeds (recall in `%`, gaps in `pp`, norms in `L2` units):

| Arm | Width | Params | Live `@32` | Live `@64` | Live `@96` | Live Mean | Reset Titans | Titans Gap | Reset All | All-State Gap | Prose BPB | Shifted OOD BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tmt0` | 44 | 24,941 | `20.77 ± 3.46` | `19.34 ± 4.00` | `18.95 ± 2.10` | `19.68 ± 2.30` | `19.68 ± 2.30` | `0.00 ± 0.00` | `10.00 ± 1.67` | `9.68 ± 2.12` | `13.036 ± 5.766` | `13.340 ± 5.845` |
| `gdn@0.5` | 40 | 25,221 | `53.26 ± 14.26` | `53.97 ± 16.32` | `50.20 ± 12.17` | `52.47 ± 13.94` | `52.47 ± 13.94` | `0.00 ± 0.00` | `12.65 ± 1.81` | `39.82 ± 14.56` | `11.433 ± 1.040` | `11.627 ± 1.098` |
| `gdn@1.0` | 40 | 25,221 | `66.47 ± 9.75` | `65.69 ± 11.46` | `64.45 ± 12.33` | **`65.54 ± 10.83`** | `65.54 ± 10.83` | `0.00 ± 0.00` | `13.15 ± 1.13` | **`52.39 ± 11.11`** | `12.983 ± 1.935` | `13.109 ± 1.841` |
| `gdn@0.5+cms` | 38 | 24,929 | `57.81 ± 17.40` | `60.29 ± 15.95` | `60.09 ± 18.74` | `59.40 ± 17.06` | `59.40 ± 17.06` | `0.00 ± 0.00` | `12.72 ± 1.30` | `46.68 ± 17.81` | `13.131 ± 1.404` | `13.119 ± 1.219` |
| `gdn@0.5+smt` | 38 | 25,231 | `31.45 ± 20.81` | `28.06 ± 21.80` | `28.84 ± 20.84` | `29.45 ± 21.04` | `30.14 ± 20.98` | `-0.69 ± 0.94` | `12.43 ± 1.56` | `17.01 ± 21.72` | `12.503 ± 1.694` | `12.614 ± 1.638` |
| `gdn@0.5+salience_kv` | 34 | 25,404 | `41.15 ± 11.56` | `43.75 ± 11.93` | `42.38 ± 13.80` | `42.43 ± 12.15` | `42.43 ± 12.15` | `0.00 ± 0.00` | `13.80 ± 1.38` | `28.62 ± 12.58` | `14.876 ± 2.008` | `14.679 ± 1.986` |

### Paired Student-t Contrasts (`df = 7`, Holm–Bonferroni per `7`-Contrast Family)
- **`gdn@1.0` vs `tmt0` (Significant):** Live recall **`+45.86 pp`** (`95% paired CI [+36.83, +54.88] pp`, `t(7) = 12.013`, `p_raw = 6.3122e-6`, **`p_holm = 4.4185e-5`**); all-state reliance gap **`+42.71 pp`** (`[+34.31, +51.10] pp`, `t(7) = 12.031`, **`p_holm = 4.3751e-5`**).
- **`gdn@0.5+smt` vs `gdn@0.5+cms` (Significant in favor of `cms`):** Live recall **`-29.95 pp`** (`95% paired CI [-44.61, -15.28] pp`, `t(7) = -4.8285`, `p_raw = 0.0019028`, **`p_holm = 0.011417`**; i.e., `CMS` beat `SMT` by `+29.95 pp`); all-state reliance gap **`-29.67 pp`** (`[-45.81, -13.52] pp`, `t(7) = -4.3444`, **`p_holm = 0.020268`**).
- **Remaining `5/7` Family Contrasts & Selective Titans Gap (Inconclusive / Non-Rejected):**
  - `gdn@1.0` vs `gdn@0.5`: `+13.06 pp` (`95% CI [-0.49, +26.61] pp`, `t = 2.2799`, `p_raw = 0.05664`, `p_holm = 0.23652`); all-state gap `+12.57 pp` (`p_holm = 0.25112`).
  - `gdn@0.5+salience_kv` vs `gdn@0.5`: `-10.05 pp` (`95% CI [-26.95, +6.85] pp`, `p_holm = 0.40505`).
  - `gdn@0.5+salience_kv` vs `gdn@0.5+smt`: `+12.98 pp` (`95% CI [-1.67, +27.62] pp`, `p_holm = 0.23652`).
  - `gdn@0.5+cms` vs `gdn@0.5`: `+6.92 pp` (`[-10.63, +24.47] pp`, `p_holm = 0.40505`).
  - `gdn@0.5+smt` vs `gdn@0.5`: `-23.03 pp` (`[-45.69, -0.36] pp`, `p_raw = 0.04730`, `p_holm = 0.23652`).
  - Selective Titans reliance gap (`gdn@0.5+smt` live vs selective Titans reset): **`-0.69 ± 0.94 pp`** (`95% CI [-1.48, +0.09] pp`, `t(7) = -2.0957`, `p_holm = 0.074336`; only `gdn@0.5+smt` contains Titans state, with measured Titans read norm `2.477 ± 0.776` alongside non-rejected selective reset gap).

## Honest Inconclusive / Limitations & Non-Blocking Audit Notes (`0/0/0/4`)
- **Inconclusive Recurrence Starvation & `SalienceKV`:** Neither a `gdn@1.0` vs `gdn@0.5` starvation effect (`p_holm = 0.23652`) nor an advantage for `gdn@0.5+salience_kv` over `gdn@0.5` (`-10.05 pp`, `p_holm = 0.40505`) was established. The 6-arm design has no joint `SalienceKV + SMT` arm or `SalienceKV` at `gdn@1.0`, `8/48` seed-arm cells ended `<= 20%` recall (`0/48` reached `>= 95%`), and BPB columns diagnose answer-only-trained transfer to unseen byte streams rather than language-model pretraining.
- **Audit `4` Low Hardening Notes (`L1–L4`, `0` blockers):**
  - `L1` (`w36_d49_hard_span_kv_starvation.py:135, :137`): `mkdir(parents=True)` precedes `resolve_pinned_lock` and `os.open` omits `O_NOFOLLOW` (minimal exposure under constant path since `run()` validates at `:411`).
  - `L2` (`:143–145, :153`): Eval/BPB rows are checked for NaN/Inf at `write_result` (training is checked at `:344`), after lock acquisition.
  - `L3` (`:154–156`): `write_result` checks existence before `write_atomic_text` instead of `os.link`/`O_EXCL`.
  - `L4` (`scripts/run_w36_d49_hard_span_kv_starvation.py:40`): Only `ValidationError` maps to CLI exit `2`; unexpected `OSError` raises exit `1`.

## Verified Audit History & LF SHA-256 Manifest (`6145a66e`)
- **Freeze Commit:** `5c54e3c0fd3cb5912dc7c7418428665297637dd9` (base `a1f64693db246e938c40bcdb194236f4fc7c889d`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w36-d49-kv-starvation/`, untracked):** `held_out.json` (`1a5310cfb32033d6660ce7c66198d9f8fa6f39734ac4798831da50c5af13b960`), `held_out_w36_d49_kv_starvation.lock` (`83104d22f4d7f563f18e722064ffc0b5aa8939c6f8cc38f7e4c70d7db86ae52f`), `wave36-evidence.tar.gz` (`2d0432a1c04df76b9891024262e79befb1f0c350fa11341214666dc72c9887f7`).
- **Tracked HEAD Files (`6145a66e34eca7d2e7edf9c9a7bf4b1731b0956f`, LF-normalized SHA-256):**
  - `docs/w36-d49-hard-span-kv-starvation-prereg.md`: `8e2a5e07d61a2493b51a38141b6b1e551e822c4b5353c9ec1bf4a5f978238b25`
  - `docs/w36-d49-hard-span-kv-starvation.md`: `d2593a05a90c7baca54bf89d411d8bbb97393154f7fecb9446c0409c0481ee5c`
  - `scripts/run_w36_d49_hard_span_kv_starvation.py`: `dfd8ceec5b0e85b893fbfdf2828c45b089f85845cb446188b9cf81170d6f6fbe`
  - `src/tmt/runtime/w36_d49_hard_span_kv_starvation.py`: `ab99379d709593b127b27daf0d6d4e2b22a0c8e4781caead283052b24c9c9a8e`
  - `test/runtime/test_w36_d49_hard_span_kv_starvation.py`: `c32be028616dbffc5446c4900d896ce8cef4b1de039228b78e69632965911f6a`
