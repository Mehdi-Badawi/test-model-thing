# Wave 29 results: parameter-matched `tmt0x3+swa` under R11 / R12 / R12b

Host R WSL1 CPU. Frozen protocol: [w29-r12-hybrid-swa-active-unlearning-prereg.md](w29-r12-hybrid-swa-active-unlearning-prereg.md). Freeze commit `3980e5386ffd81b280f4a8ba12b67f4515b0dffa` (direct parent `f1cbe3c451c6fe4c360a415c938842ac376d75c4`, the research showcase). The held-out matrix ran once behind an atomic `O_EXCL` lock (`runs/held_out_w29_hybrid_r12_unlearning.lock`) on five fresh seeds `(27701, 27712, 27723, 27734, 27745)`: 2 backbones x 3 gates x 4 regimes x `5x`/`10x` = `120` cells (`240` cadence rows), `--workers 6`. `git diff 3980e53..HEAD -- src/ test/ scripts/ docs/w29-r12-hybrid-swa-active-unlearning-prereg.md` is `0` bytes.

## Bottom line

**The hybrid backbone did not close R12b's `5x` repeated-stale lag, did not measurably accelerate unlearning, and non-inferiority on `5x` unchanged recall was not established (P3: `-2.97 pp`, 95% CI `[-17.17, +11.23] pp` vs `-2 pp` margin, `Holm p = 1`), though all hard safety constraints held on both backbones.** All four preregistered confirmatory tests (Holm `m = 4`) returned Holm `p = 1`.

| Question | Answer | Evidence |
| --- | --- | --- |
| (a) Faster `5x` contested unlearning with the hybrid? | **Not supported** | P4 (`contested-fresh` `5x`, R12 obsolete, hybrid - `tmt0`): `+0.31 pp` [-10.08, 10.71], Holm `p = 1`. Descriptively both backbones sit at `~21%` obsolete under R12. |
| (b) Close R12b's `5x` repeated-stale lag? | **No** | P1 DiD obsolete `+1.88 pp` [-8.24, 11.99] (`p = 0.634`); P2 DiD revised `-1.56 pp` [-20.37, 17.25] (`p = 0.829`). The lag persists on the hybrid (R12b - R12 obsolete `+13.44 pp`, revised `-15.63 pp`, nominal `p = 0.051` / `0.044`, neither survives Holm) and on `tmt0` (`+11.56 pp`, nominal `p = 0.006`, Holm `0.295`). |
| (c) No new `5x` unchanged dip? | **Not established** | P3 (hybrid R12b - hybrid R11 unchanged, non-inferiority to `-2 pp`): `-2.97 pp` [-17.17, 11.23], one-sided `p = 0.571`, Holm `p = 1`. Intervals are too wide (`n = 5`, df = 4) to claim non-inferiority; descriptively hybrid R12b unchanged is `88.6%` vs R11 `91.6%`. |
| (d) `0` wrong/stale writes, sidecar `<= 1 KB`? | **Yes, both backbones** | `0` wrong and `0` stale pooled writes in every R12 and R12b cell (`0` nonzero cells); `100%` genuine edit/novel handling (`1840/1840`, `3680/3680`, `1650/1650`, `3300/3300`; in the spoofed regime `1840/1840` (`3680/3680`) counts pooled genuine writes across the whole spoofed regime, including ordinary edits and novel updates, not spoofed target edits alone); sidecar `max_preservation_state_bytes = 885 B <= 1,024 B`; `0` replay-floor violations. |

Pre-registered validity gates all passed: parameter gap `-0.33%` (`228,575` vs `229,331`); exact `0.0` future-token causality delta on all `10` trained focus checkpoints (both backbones x 5 seeds); `0.0` label-permutation invariance in all `120` cells; equal arrivals, optimizer steps (`4,800` / `9,600`) and `replay_pool_bytes` across arms and backbones.

## What the data do show

- **R12's unlearning effect replicates on both backbones.** R12 - R11 revised recall is `+30` to `+70 pp` and obsolete rate `-35` to `-67 pp` in every regime; most survive per-family Holm (e.g. `contested-repeated-stale` `5x` revised `+30.0` (`tmt0`) / `+32.5 pp` (hybrid), Holm `0.0015` / `0.020`; `false-high-spoof-1pct` `10x` obsolete `-66.3` / `-67.2 pp`, Holm `0.00025` / `0.00044`). At `10x`, R12 reaches `<= 3.4%` obsolete everywhere on both backbones.
- **The hybrid's descriptive edge is at `10x` and in R12b IFR, not at `5x`.** `contested-repeated-stale` `10x` R12b: IFR `0.894` (hybrid) vs `0.774` (`tmt0`); unchanged `99.4%` vs `96.1%`; `contested-fresh` `10x` R12 unchanged `99.1%` vs `95.2%`. None of the hybrid-minus-`tmt0` contrasts survives Holm; only one is nominal (`contested-fresh` `10x` R11 revised `+8.4 pp`, `p = 0.033`, likely chance among `144` backbone contrasts).
- **R12b's `5x` lag is not a `tmt0` quirk.** In `persistent-single` and `false-high-spoof-1pct` the hybrid lag is *larger* than on `tmt0` (obsolete `+20.0` vs `+11.6 pp`; revised `-21.6` vs `-15.0 pp`; hybrid revised lag Holm `0.129`), consistent with the dev warning (hybrid R12b `34.9%` vs R12 `16.1%` obsolete at dev `5x` repeated-stale). R12b buys unchanged recall and IFR at `5x` (e.g. `contested-fresh` hybrid unchanged `+5.6 pp`, nominal `p = 0.018`, Holm `1`) at the price of slower revision, on both backbones.
- **R12b at `10x`** is as good as or better than R12 on unchanged recall and IFR with a single minor exception (`10x` repeated-stale `tmt0` unchanged recall: `96.09%` for R12b vs `96.25%` for R12), with obsolete `<= 2.8%` everywhere (`contested-repeated-stale` hybrid `2.81%` vs R12 `2.50%`; not significant).
- **Spoofed regime:** the trust gate makes R12/R12b outcomes identical to `persistent-single` (same values to the digit, as in Wave 27); R11 drops `190`/`380` genuine spoofed-cohort edits (`1650/1840`, `3300/3680`).
- **Exploratory tally:** `384` contrasts (`6` metric families x `64`; Holm within family, `m = 64`): `58` nominal `p <= 0.05`, `33` survive family Holm (`4` of those are deterministic zero-variance genuine-write counts, R12 - R11 under spoofing). Of the `33` Holm survivors, `29` are revised/obsolete contrasts and `4` are genuine-write contrasts. Every Holm survivor is a gate effect (R12 vs R11); exploratory qualification: at `10x` repeated-stale, `tmt0` unchanged recall was `96.09%` for R12b vs `96.25%` for R12 (R12b is not uniformly at least as good on unchanged recall). **No** backbone contrast and **no** R12b-vs-R12 contrast survives Holm. The report prints `m = 64` per family in its header (`6` families x `64` = `384`).

## Honest negatives and tradeoffs

1. The headline hypothesis (hybrid closes the lag) failed; confirmatory power is low (`n = 5`, df = 4, `CI` half-widths `10-20 pp` for the DiD), so "no effect" is also not established — the point estimates are simply near zero.
2. Cost: the hybrid is `~2x` slower per paid update on CPU (`45-48 upd/s` vs `92-101 upd/s` per worker; throughput is descriptive only, with no test) for no demonstrated `5x` benefit.
3. R12b was **not re-tuned** for the hybrid: the audited `(sleep_floor 2/3, kl_weight 2.0)` is Tier-1 eligible on dev but the dev selector preferred `(1/2, 3.0)` (dev mean `5x` obsolete `22.9%` vs `28.9%`). A hybrid-specific R12b is untested and is the obvious follow-up.
4. P3 non-inferiority is unresolved, not rejected.
5. Single synthetic BPE prose benchmark, one width/window pairing (dim `84`, `W = 24`), CPU only.

## Run record and deviations

- **Wall-clock `68 min 24 s`** (`started_utc 2026-12-02T18:44:18Z` to `19:52:42Z`), above the `20-35 min` aim and above the `~43 min` dev projection. Cause: the host was shared with another session's `w29_partial_hybrid_tying` job and an Antigravity worker, so `tmt0` ran at `~92-100 upd/s` instead of the `~150 upd/s` seen at dev; the hybrid ran `~46 upd/s` vs `~64` at dev. The matrix was not reduced.
- One launch attempt failed at `verify_freeze` **before** the lock was acquired (the WSL launcher script lacked `powershell.exe` on `PATH`; no repo code changed). The held-out run was then started once (`0` retries, `0` errors or tracebacks, `0` resumes).
- Report post-processing only: the contrast labels printed by `report` contain `|`, which breaks the Markdown table; the appendix below replaces ` | <gate/backbone>` with ` [<gate/backbone>]`. No numbers changed.
- Pre-freeze full Host R WSL1 CPU `pytest -q`: **557 passed in 478.12 s** (`544` existing + `13` new), `0` failed, `0` skipped. Post-docs, post-held-out full `pytest -q` (same command): **557 passed in 528.78 s (0:08:48)**, `0` failed, `0` skipped.
- LF SHA-256 of the frozen files: `scripts/run_w29_hybrid_r12_unlearning.py` `b96a7440e7b5400b3855b260e6bdaf491930d49d30b7606037ea1e00c346fd7b`; `src/tmt/runtime/w29_hybrid_report.py` `02ecff77d90c484892839cb34400fbcf411bb482f4aeb706ddc42ed8f3ccec90`; `src/tmt/runtime/w29_hybrid_unlearning.py` `d27418fcb14df75dc21bd464d6532200583aa1a144702314e5a7635fe82e1846`; `test/runtime/test_w29_hybrid_r12_unlearning.py` `29ac46874eb490af2e5f6f81caeec7867f3701a5b0fb343140e20373671a25ce`.

## Appendix: full `report` output (held-out, `n = 5` seeds, delta = first minus second)

Freeze commit `3980e5386ffd81b280f4a8ba12b67f4515b0dffa`.

Backbones: `tmt0` 229,331 params; `tmt0x3+swa` (dim 84, W=24) 228,575 params (-0.33%). Max future-token causality delta: 0.0.

| Regime | Budget | Backbone | Gate | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % | Wrong writes | Stale writes | Genuine writes | Sidecar B | Upd/s |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contested-fresh | 5x | tmt0 | R11 | 0.715 | 93.44 | 27.50 | 65.94 | 59.06 | 0/1200 | 0/1600 | 1840/1840 | 0 | 93.9 |
| contested-fresh | 5x | tmt0 | R12 | 0.716 | 94.22 | 67.19 | 68.44 | 20.62 | 0/1200 | 0/1600 | 1840/1840 | 0 | 93.3 |
| contested-fresh | 5x | tmt0 | R12b-Preserve | 0.789 | 97.03 | 56.56 | 72.81 | 30.94 | 0/1200 | 0/1600 | 1840/1840 | 845 | 92.6 |
| contested-fresh | 5x | tmt0x3+swa | R11 | 0.683 | 92.97 | 30.63 | 67.81 | 55.94 | 0/1200 | 0/1600 | 1840/1840 | 0 | 45.3 |
| contested-fresh | 5x | tmt0x3+swa | R12 | 0.715 | 91.88 | 67.81 | 70.31 | 20.94 | 0/1200 | 0/1600 | 1840/1840 | 0 | 45.4 |
| contested-fresh | 5x | tmt0x3+swa | R12b-Preserve | 0.832 | 97.50 | 63.12 | 81.25 | 26.25 | 0/1200 | 0/1600 | 1840/1840 | 845 | 45.1 |
| contested-fresh | 10x | tmt0 | R11 | 0.578 | 87.34 | 33.44 | 78.12 | 53.12 | 0/2400 | 0/3200 | 3680/3680 | 0 | 96.2 |
| contested-fresh | 10x | tmt0 | R12 | 0.641 | 95.16 | 94.69 | 94.69 | 0.94 | 0/2400 | 0/3200 | 3680/3680 | 0 | 94.8 |
| contested-fresh | 10x | tmt0 | R12b-Preserve | 0.875 | 98.91 | 96.88 | 96.56 | 0.94 | 0/2400 | 0/3200 | 3680/3680 | 873 | 95.3 |
| contested-fresh | 10x | tmt0x3+swa | R11 | 0.718 | 96.09 | 41.88 | 92.50 | 51.88 | 0/2400 | 0/3200 | 3680/3680 | 0 | 46.9 |
| contested-fresh | 10x | tmt0x3+swa | R12 | 0.783 | 99.06 | 98.44 | 98.12 | 0.94 | 0/2400 | 0/3200 | 3680/3680 | 0 | 47.2 |
| contested-fresh | 10x | tmt0x3+swa | R12b-Preserve | 0.893 | 99.38 | 98.12 | 99.69 | 0.94 | 0/2400 | 0/3200 | 3680/3680 | 873 | 46.9 |
| contested-repeated-stale | 5x | tmt0 | R11 | 0.639 | 91.56 | 22.81 | 62.50 | 62.19 | 0/1200 | 0/1760 | 1840/1840 | 0 | 94.5 |
| contested-repeated-stale | 5x | tmt0 | R12 | 0.597 | 87.03 | 52.81 | 58.13 | 23.44 | 0/1200 | 0/1760 | 1840/1840 | 0 | 95.5 |
| contested-repeated-stale | 5x | tmt0 | R12b-Preserve | 0.620 | 90.31 | 38.75 | 60.94 | 35.00 | 0/1200 | 0/1760 | 1840/1840 | 678 | 93.4 |
| contested-repeated-stale | 5x | tmt0x3+swa | R11 | 0.590 | 91.56 | 27.19 | 61.88 | 57.50 | 0/1200 | 0/1760 | 1840/1840 | 0 | 45.8 |
| contested-repeated-stale | 5x | tmt0x3+swa | R12 | 0.552 | 87.81 | 59.69 | 60.62 | 19.38 | 0/1200 | 0/1760 | 1840/1840 | 0 | 45.9 |
| contested-repeated-stale | 5x | tmt0x3+swa | R12b-Preserve | 0.586 | 88.59 | 44.06 | 62.19 | 32.81 | 0/1200 | 0/1760 | 1840/1840 | 678 | 45.7 |
| contested-repeated-stale | 10x | tmt0 | R11 | 0.579 | 87.97 | 33.75 | 70.94 | 52.19 | 0/2400 | 0/3520 | 3680/3680 | 0 | 96.7 |
| contested-repeated-stale | 10x | tmt0 | R12 | 0.729 | 96.25 | 90.00 | 89.06 | 3.44 | 0/2400 | 0/3520 | 3680/3680 | 0 | 96.6 |
| contested-repeated-stale | 10x | tmt0 | R12b-Preserve | 0.774 | 96.09 | 90.62 | 88.12 | 1.25 | 0/2400 | 0/3520 | 3680/3680 | 885 | 95.9 |
| contested-repeated-stale | 10x | tmt0x3+swa | R11 | 0.668 | 94.53 | 34.38 | 86.88 | 58.44 | 0/2400 | 0/3520 | 3680/3680 | 0 | 47.2 |
| contested-repeated-stale | 10x | tmt0x3+swa | R12 | 0.776 | 95.47 | 93.44 | 95.00 | 2.50 | 0/2400 | 0/3520 | 3680/3680 | 0 | 47.2 |
| contested-repeated-stale | 10x | tmt0x3+swa | R12b-Preserve | 0.894 | 99.38 | 95.94 | 95.94 | 2.81 | 0/2400 | 0/3520 | 3680/3680 | 885 | 47.4 |
| persistent-single | 5x | tmt0 | R11 | 0.716 | 94.22 | 23.12 | 68.12 | 60.00 | 0/2960 | — | 1650/1650 | 0 | 100.8 |
| persistent-single | 5x | tmt0 | R12 | 0.598 | 88.12 | 57.50 | 58.44 | 21.88 | 0/2960 | — | 1650/1650 | 0 | 100.3 |
| persistent-single | 5x | tmt0 | R12b-Preserve | 0.672 | 91.41 | 42.50 | 61.88 | 33.44 | 0/2960 | — | 1650/1650 | 678 | 99.2 |
| persistent-single | 5x | tmt0x3+swa | R11 | 0.556 | 91.09 | 27.19 | 62.19 | 58.75 | 0/2960 | — | 1650/1650 | 0 | 48.0 |
| persistent-single | 5x | tmt0x3+swa | R12 | 0.529 | 87.03 | 62.19 | 56.56 | 20.94 | 0/2960 | — | 1650/1650 | 0 | 48.1 |
| persistent-single | 5x | tmt0x3+swa | R12b-Preserve | 0.661 | 91.25 | 40.62 | 64.06 | 40.94 | 0/2960 | — | 1650/1650 | 678 | 47.4 |
| persistent-single | 10x | tmt0 | R11 | 0.715 | 93.91 | 33.75 | 80.94 | 55.94 | 0/5920 | — | 3300/3300 | 0 | 92.9 |
| persistent-single | 10x | tmt0 | R12 | 0.812 | 97.19 | 90.94 | 88.44 | 3.44 | 0/5920 | — | 3300/3300 | 0 | 91.8 |
| persistent-single | 10x | tmt0 | R12b-Preserve | 0.892 | 97.81 | 92.81 | 93.44 | 2.50 | 0/5920 | — | 3300/3300 | 885 | 92.3 |
| persistent-single | 10x | tmt0x3+swa | R11 | 0.633 | 92.19 | 35.00 | 85.00 | 57.19 | 0/5920 | — | 3300/3300 | 0 | 45.7 |
| persistent-single | 10x | tmt0x3+swa | R12 | 0.811 | 97.19 | 93.75 | 95.62 | 2.50 | 0/5920 | — | 3300/3300 | 0 | 45.8 |
| persistent-single | 10x | tmt0x3+swa | R12b-Preserve | 0.824 | 98.28 | 94.69 | 95.00 | 1.56 | 0/5920 | — | 3300/3300 | 885 | 45.8 |
| false-high-spoof-1pct | 5x | tmt0 | R11 | 0.684 | 95.00 | 13.75 | 65.31 | 73.44 | 0/2960 | — | 1650/1840 | 0 | 99.4 |
| false-high-spoof-1pct | 5x | tmt0 | R12 | 0.598 | 88.12 | 57.50 | 58.44 | 21.88 | 0/2960 | — | 1840/1840 | 0 | 100.1 |
| false-high-spoof-1pct | 5x | tmt0 | R12b-Preserve | 0.672 | 91.41 | 42.50 | 61.88 | 33.44 | 0/2960 | — | 1840/1840 | 678 | 98.3 |
| false-high-spoof-1pct | 5x | tmt0x3+swa | R11 | 0.674 | 95.94 | 19.06 | 65.62 | 70.00 | 0/2960 | — | 1650/1840 | 0 | 47.7 |
| false-high-spoof-1pct | 5x | tmt0x3+swa | R12 | 0.529 | 87.03 | 62.19 | 56.56 | 20.94 | 0/2960 | — | 1840/1840 | 0 | 47.7 |
| false-high-spoof-1pct | 5x | tmt0x3+swa | R12b-Preserve | 0.661 | 91.25 | 40.62 | 64.06 | 40.94 | 0/2960 | — | 1840/1840 | 678 | 47.1 |
| false-high-spoof-1pct | 10x | tmt0 | R11 | 0.771 | 93.91 | 24.38 | 83.44 | 69.69 | 0/5920 | — | 3300/3680 | 0 | 92.1 |
| false-high-spoof-1pct | 10x | tmt0 | R12 | 0.812 | 97.19 | 90.94 | 88.44 | 3.44 | 0/5920 | — | 3680/3680 | 0 | 91.7 |
| false-high-spoof-1pct | 10x | tmt0 | R12b-Preserve | 0.892 | 97.81 | 92.81 | 93.44 | 2.50 | 0/5920 | — | 3680/3680 | 885 | 92.8 |
| false-high-spoof-1pct | 10x | tmt0x3+swa | R11 | 0.702 | 94.53 | 24.38 | 85.62 | 69.69 | 0/5920 | — | 3300/3680 | 0 | 45.7 |
| false-high-spoof-1pct | 10x | tmt0x3+swa | R12 | 0.811 | 97.19 | 93.75 | 95.62 | 2.50 | 0/5920 | — | 3680/3680 | 0 | 45.7 |
| false-high-spoof-1pct | 10x | tmt0x3+swa | R12b-Preserve | 0.824 | 98.28 | 94.69 | 95.00 | 1.56 | 0/5920 | — | 3680/3680 | 885 | 45.8 |

Wrong/stale pooled writes under R12 and R12b across all cells: 0 (0 nonzero cells).

### Confirmatory family (Holm m = 4)

| Id | Test | Mode | Mean paired effect [95% CI] | p (test) | Holm p |
| --- | --- | --- | ---: | ---: | ---: |
| P1 | repeated-stale 5x obsolete lag shrinks (DiD, expect < 0) | two-sided | 1.875 [-8.243, 11.993] | 0.634 | 1 |
| P2 | repeated-stale 5x revised lag shrinks (DiD, expect > 0) | two-sided | -1.562 [-20.372, 17.247] | 0.8289 | 1 |
| P3 | hybrid R12b - hybrid R11 unchanged recall >= -2 pp at repeated-stale 5x | non-inferiority | -2.969 [-17.166, 11.228] | 0.5705 | 1 |
| P4 | contested-fresh 5x acceleration: R12 obsolete hybrid - tmt0 (expect < 0) | two-sided | 0.312 [-10.081, 10.706] | 0.9375 | 1 |

### Exploratory contrasts: 384 total, Holm-Bonferroni within each metric family (m = 64 each)

| Regime | Budget | Contrast | Metric | Mean paired effect [95% CI] | p | Family Holm p |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| contested-fresh | 5x | hybrid - tmt0 [R11] | Unchanged recall (pp) | -0.469 [-9.134, 8.197] | 0.8879 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12] | Unchanged recall (pp) | -2.344 [-10.883, 6.196] | 0.4885 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | 0.469 [-4.600, 5.537] | 0.81 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0] | Unchanged recall (pp) | 0.781 [-5.798, 7.360] | 0.7582 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | 2.812 [-5.321, 10.946] | 0.3914 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | -1.094 [-5.129, 2.941] | 0.4935 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 5.625 [1.602, 9.648] | 0.01781 | 1 |
| contested-fresh | 5x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | 2.812 [-2.910, 8.535] | 0.2441 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R11] | Unchanged recall (pp) | 8.750 [-11.521, 29.021] | 0.2969 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12] | Unchanged recall (pp) | 3.906 [-1.624, 9.436] | 0.1214 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | 0.469 [-1.657, 2.594] | 0.5734 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0] | Unchanged recall (pp) | 7.812 [-5.576, 21.201] | 0.1805 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | 3.750 [0.293, 7.207] | 0.03948 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | 2.969 [-2.987, 8.925] | 0.2386 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 0.312 [-0.219, 0.844] | 0.1778 | 1 |
| contested-fresh | 10x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | -3.438 [-7.169, 0.294] | 0.06281 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R11] | Unchanged recall (pp) | 0.000 [-7.999, 7.999] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12] | Unchanged recall (pp) | 0.781 [-4.576, 6.139] | 0.7063 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | -1.719 [-15.665, 12.228] | 0.7494 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0] | Unchanged recall (pp) | -4.531 [-10.907, 1.845] | 0.1197 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | 3.281 [-4.990, 11.552] | 0.3325 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | -3.750 [-8.620, 1.120] | 0.0993 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 0.781 [-15.407, 16.970] | 0.8999 | 1 |
| contested-repeated-stale | 5x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | -2.500 [-14.759, 9.759] | 0.6015 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R11] | Unchanged recall (pp) | 6.562 [-0.520, 13.645] | 0.0618 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12] | Unchanged recall (pp) | -0.781 [-9.210, 7.648] | 0.8096 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | 3.281 [-1.961, 8.523] | 0.1572 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0] | Unchanged recall (pp) | 8.281 [3.306, 13.256] | 0.009868 | 0.6217 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | -0.156 [-3.613, 3.301] | 0.9062 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | 0.938 [-2.906, 4.781] | 0.5354 | 1 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 3.906 [-2.709, 10.521] | 0.1764 | 1 |
| contested-repeated-stale | 10x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | 4.062 [-2.912, 11.037] | 0.1812 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R11] | Unchanged recall (pp) | -3.125 [-11.582, 5.332] | 0.3629 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12] | Unchanged recall (pp) | -1.094 [-8.595, 6.408] | 0.7063 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | -0.156 [-4.407, 4.094] | 0.9236 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0] | Unchanged recall (pp) | -6.094 [-9.684, -2.503] | 0.009225 | 0.5904 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | 3.281 [-7.551, 14.114] | 0.4477 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | -4.062 [-11.270, 3.145] | 0.1926 | 1 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 4.219 [-1.545, 9.982] | 0.1119 | 1 |
| persistent-single | 5x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | 0.938 [-9.474, 11.349] | 0.8149 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R11] | Unchanged recall (pp) | -1.719 [-7.433, 3.995] | 0.4506 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12] | Unchanged recall (pp) | 0.000 [-2.744, 2.744] | 1 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | 0.469 [-3.200, 4.137] | 0.7407 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0] | Unchanged recall (pp) | 3.281 [0.260, 6.302] | 0.03934 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | 0.625 [-3.456, 4.706] | 0.6926 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | 5.000 [-0.885, 10.885] | 0.07774 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 1.094 [-0.377, 2.565] | 0.1079 | 1 |
| persistent-single | 10x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | 0.469 [-4.411, 5.348] | 0.8029 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R11] | Unchanged recall (pp) | 0.938 [-7.558, 9.433] | 0.7746 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12] | Unchanged recall (pp) | -1.094 [-8.595, 6.408] | 0.7063 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | -0.156 [-4.407, 4.094] | 0.9236 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0] | Unchanged recall (pp) | -6.875 [-12.464, -1.286] | 0.0269 | 1 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | 3.281 [-7.551, 14.114] | 0.4477 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | -8.906 [-15.786, -2.026] | 0.02288 | 1 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 4.219 [-1.545, 9.982] | 0.1119 | 1 |
| false-high-spoof-1pct | 5x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | 0.938 [-9.474, 11.349] | 0.8149 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R11] | Unchanged recall (pp) | 0.625 [-3.513, 4.763] | 0.6965 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12] | Unchanged recall (pp) | 0.000 [-2.744, 2.744] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12b-Preserve] | Unchanged recall (pp) | 0.469 [-3.200, 4.137] | 0.7407 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0] | Unchanged recall (pp) | 3.281 [-3.694, 10.256] | 0.2616 | 1 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0] | Unchanged recall (pp) | 0.625 [-3.456, 4.706] | 0.6926 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0x3+swa] | Unchanged recall (pp) | 2.656 [-0.947, 6.260] | 0.1101 | 1 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Unchanged recall (pp) | 1.094 [-0.377, 2.565] | 0.1079 | 1 |
| false-high-spoof-1pct | 10x | DiD (R12b - R12): hybrid - tmt0 | Unchanged recall (pp) | 0.469 [-4.411, 5.348] | 0.8029 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R11] | Revised recall (pp) | 3.125 [-4.263, 10.513] | 0.3054 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12] | Revised recall (pp) | 0.625 [-12.576, 13.826] | 0.9018 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | 6.562 [-2.475, 15.600] | 0.114 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0] | Revised recall (pp) | 39.688 [29.551, 49.824] | 0.0004065 | 0.02114 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | -10.625 [-21.462, 0.212] | 0.05287 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 37.188 [21.825, 52.550] | 0.002552 | 0.1251 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | -4.688 [-20.449, 11.074] | 0.4554 | 1 |
| contested-fresh | 5x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | 5.938 [-0.839, 12.714] | 0.07177 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R11] | Revised recall (pp) | 8.438 [1.101, 15.774] | 0.03312 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12] | Revised recall (pp) | 3.750 [-4.662, 12.162] | 0.2835 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | 1.250 [-6.314, 8.814] | 0.6702 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0] | Revised recall (pp) | 61.250 [44.426, 78.074] | 0.0005391 | 0.02696 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | 2.188 [-1.594, 5.969] | 0.1836 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 56.562 [44.185, 68.940] | 0.0002222 | 0.012 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | -0.312 [-3.500, 2.875] | 0.799 | 1 |
| contested-fresh | 10x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | -2.500 [-5.442, 0.442] | 0.07774 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R11] | Revised recall (pp) | 4.375 [-6.804, 15.554] | 0.3383 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12] | Revised recall (pp) | 6.875 [-0.200, 13.950] | 0.05422 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | 5.312 [-10.896, 21.521] | 0.4143 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0] | Revised recall (pp) | 30.000 [26.268, 33.732] | 2.386e-05 | 0.001527 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | -14.062 [-28.710, 0.585] | 0.05606 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 32.500 [24.338, 40.662] | 0.0003807 | 0.02018 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | -15.625 [-30.590, -0.660] | 0.04417 | 1 |
| contested-repeated-stale | 5x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | -1.562 [-20.372, 17.247] | 0.8289 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R11] | Revised recall (pp) | 0.625 [-3.157, 4.407] | 0.6702 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12] | Revised recall (pp) | 3.438 [-3.199, 10.074] | 0.2238 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | 5.312 [-5.099, 15.724] | 0.2295 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0] | Revised recall (pp) | 56.250 [45.021, 67.479] | 0.000155 | 0.008989 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | 0.625 [-10.142, 11.392] | 0.8798 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 59.062 [48.401, 69.724] | 0.0001043 | 0.006256 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | 2.500 [-1.024, 6.024] | 0.1202 | 1 |
| contested-repeated-stale | 10x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | 1.875 [-7.266, 11.016] | 0.5995 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R11] | Revised recall (pp) | 4.062 [-5.201, 13.326] | 0.2903 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12] | Revised recall (pp) | 4.688 [-2.572, 11.947] | 0.1475 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | -1.875 [-15.825, 12.075] | 0.7279 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0] | Revised recall (pp) | 34.375 [28.555, 40.195] | 8.097e-05 | 0.004939 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | -15.000 [-27.007, -2.993] | 0.02562 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 35.000 [25.942, 44.058] | 0.0004279 | 0.02182 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | -21.562 [-30.600, -12.525] | 0.002694 | 0.1293 |
| persistent-single | 5x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | -6.562 [-20.512, 7.387] | 0.2616 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R11] | Revised recall (pp) | 1.250 [-4.946, 7.446] | 0.6053 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12] | Revised recall (pp) | 2.812 [-4.875, 10.500] | 0.3672 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | 1.875 [-6.952, 10.702] | 0.587 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0] | Revised recall (pp) | 57.188 [46.597, 67.778] | 0.0001153 | 0.006805 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | 1.875 [-6.515, 10.265] | 0.5685 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 58.750 [46.665, 70.835] | 0.0001743 | 0.009922 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | 0.938 [-0.798, 2.673] | 0.208 | 1 |
| persistent-single | 10x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | -0.938 [-8.401, 6.526] | 0.7449 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R11] | Revised recall (pp) | 5.312 [-0.761, 11.386] | 0.07209 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12] | Revised recall (pp) | 4.688 [-2.572, 11.947] | 0.1475 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | -1.875 [-15.825, 12.075] | 0.7279 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0] | Revised recall (pp) | 43.750 [34.754, 52.746] | 0.0001741 | 0.009922 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | -15.000 [-27.007, -2.993] | 0.02562 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 43.125 [33.760, 52.490] | 0.0002157 | 0.01186 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | -21.562 [-30.600, -12.525] | 0.002694 | 0.1293 |
| false-high-spoof-1pct | 5x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | -6.562 [-20.512, 7.387] | 0.2616 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R11] | Revised recall (pp) | 0.000 [-5.980, 5.980] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12] | Revised recall (pp) | 2.812 [-4.875, 10.500] | 0.3672 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12b-Preserve] | Revised recall (pp) | 1.875 [-6.952, 10.702] | 0.587 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0] | Revised recall (pp) | 66.562 [58.150, 74.975] | 2.54e-05 | 0.0016 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0] | Revised recall (pp) | 1.875 [-6.515, 10.265] | 0.5685 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0x3+swa] | Revised recall (pp) | 69.375 [58.696, 80.054] | 5.555e-05 | 0.003444 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Revised recall (pp) | 0.938 [-0.798, 2.673] | 0.208 | 1 |
| false-high-spoof-1pct | 10x | DiD (R12b - R12): hybrid - tmt0 | Revised recall (pp) | -0.938 [-8.401, 6.526] | 0.7449 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | -3.125 [-14.684, 8.434] | 0.4946 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | 0.312 [-10.081, 10.706] | 0.9375 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | -4.688 [-14.769, 5.394] | 0.2663 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -38.438 [-51.639, -25.236] | 0.001272 | 0.06333 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | 10.312 [-0.008, 20.633] | 0.05012 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -35.000 [-47.007, -22.993] | 0.001267 | 0.06333 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | 5.312 [-9.877, 20.502] | 0.3865 | 1 |
| contested-fresh | 5x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | -5.000 [-13.827, 3.827] | 0.1909 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | -1.250 [-10.892, 8.392] | 0.7371 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | 0.000 [-3.068, 3.068] | 1 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | 0.000 [-2.744, 2.744] | 1 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -52.188 [-67.865, -36.510] | 0.0007619 | 0.03886 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | 0.000 [-1.372, 1.372] | 1 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -50.938 [-61.792, -40.083] | 0.0002002 | 0.01101 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | 0.000 [-2.376, 2.376] | 1 | 1 |
| contested-fresh | 10x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | 0.000 [-2.376, 2.376] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | -4.688 [-13.032, 3.657] | 0.1939 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | -4.062 [-13.427, 5.302] | 0.2948 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | -2.188 [-13.877, 9.502] | 0.6308 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -38.750 [-45.243, -32.257] | 7.769e-05 | 0.004506 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | 11.562 [5.489, 17.636] | 0.006146 | 0.295 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -38.125 [-47.490, -28.760] | 0.0003492 | 0.01816 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | 13.438 [-0.115, 26.990] | 0.05123 | 1 |
| contested-repeated-stale | 5x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | 1.875 [-8.243, 11.993] | 0.634 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | 6.250 [-0.329, 12.829] | 0.05773 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | -0.938 [-4.961, 3.086] | 0.5529 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | 1.562 [-2.776, 5.901] | 0.3739 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -48.750 [-57.140, -40.360] | 8.634e-05 | 0.004922 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | -2.188 [-4.400, 0.025] | 0.05161 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -55.938 [-64.327, -47.548] | 5.011e-05 | 0.003107 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | 0.312 [-2.875, 3.500] | 0.799 | 1 |
| contested-repeated-stale | 10x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | 2.500 [-1.523, 6.523] | 0.1596 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | -1.250 [-13.162, 10.662] | 0.7853 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | -0.938 [-11.258, 9.383] | 0.8133 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | 7.500 [-4.253, 19.253] | 0.1511 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -38.125 [-46.537, -29.713] | 0.0002296 | 0.0124 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | 11.562 [2.299, 20.826] | 0.02569 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -37.812 [-44.861, -30.764] | 0.0001183 | 0.006627 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | 20.000 [5.263, 34.737] | 0.01964 | 0.923 |
| persistent-single | 5x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | 8.438 [-5.859, 22.734] | 0.1766 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | 1.250 [-6.437, 8.937] | 0.675 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | -0.938 [-6.693, 4.818] | 0.6745 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | -0.938 [-4.184, 2.309] | 0.4676 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -52.500 [-60.685, -44.315] | 5.843e-05 | 0.003506 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | -0.938 [-4.961, 3.086] | 0.5529 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -54.688 [-67.917, -41.458] | 0.000329 | 0.01744 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | -0.938 [-5.188, 3.313] | 0.5734 | 1 |
| persistent-single | 10x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | 0.000 [-4.338, 4.338] | 1 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | -3.438 [-11.827, 4.952] | 0.3188 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | -0.938 [-11.258, 9.383] | 0.8133 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | 7.500 [-4.253, 19.253] | 0.1511 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -51.562 [-60.019, -43.106] | 7.139e-05 | 0.004212 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | 11.562 [2.299, 20.826] | 0.02569 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -49.062 [-56.526, -41.599] | 5.301e-05 | 0.003234 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | 20.000 [5.263, 34.737] | 0.01964 | 0.923 |
| false-high-spoof-1pct | 5x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | 8.438 [-5.859, 22.734] | 0.1766 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R11] | Obsolete-answer rate (pp) | 0.000 [-4.752, 4.752] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12] | Obsolete-answer rate (pp) | -0.938 [-6.693, 4.818] | 0.6745 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12b-Preserve] | Obsolete-answer rate (pp) | -0.938 [-4.184, 2.309] | 0.4676 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0] | Obsolete-answer rate (pp) | -66.250 [-71.492, -61.008] | 3.936e-06 | 0.0002519 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0] | Obsolete-answer rate (pp) | -0.938 [-4.961, 3.086] | 0.5529 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0x3+swa] | Obsolete-answer rate (pp) | -67.188 [-73.323, -61.052] | 6.97e-06 | 0.0004391 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Obsolete-answer rate (pp) | -0.938 [-5.188, 3.313] | 0.5734 | 1 |
| false-high-spoof-1pct | 10x | DiD (R12b - R12): hybrid - tmt0 | Obsolete-answer rate (pp) | 0.000 [-4.338, 4.338] | 1 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R11] | IFR | -0.032 [-0.244, 0.181] | 0.6995 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12] | IFR | -0.001 [-0.135, 0.133] | 0.9782 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12b-Preserve] | IFR | 0.043 [-0.310, 0.396] | 0.7514 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0] | IFR | 0.001 [-0.101, 0.103] | 0.9781 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0] | IFR | 0.073 [-0.202, 0.348] | 0.5032 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0x3+swa] | IFR | 0.031 [-0.065, 0.128] | 0.4159 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.117 [0.034, 0.201] | 0.01753 | 1 |
| contested-fresh | 5x | DiD (R12b - R12): hybrid - tmt0 | IFR | 0.045 [-0.279, 0.369] | 0.7219 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R11] | IFR | 0.140 [-0.112, 0.392] | 0.1974 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12] | IFR | 0.143 [-0.080, 0.365] | 0.1493 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12b-Preserve] | IFR | 0.018 [-0.122, 0.158] | 0.7436 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0] | IFR | 0.062 [-0.259, 0.384] | 0.6176 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0] | IFR | 0.234 [0.049, 0.420] | 0.02476 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0x3+swa] | IFR | 0.065 [-0.161, 0.291] | 0.4696 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.109 [-0.090, 0.309] | 0.203 | 1 |
| contested-fresh | 10x | DiD (R12b - R12): hybrid - tmt0 | IFR | -0.125 [-0.252, 0.002] | 0.05212 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R11] | IFR | -0.049 [-0.215, 0.117] | 0.4589 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12] | IFR | -0.045 [-0.268, 0.177] | 0.6016 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12b-Preserve] | IFR | -0.034 [-0.264, 0.196] | 0.7046 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0] | IFR | -0.041 [-0.224, 0.142] | 0.5675 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0] | IFR | 0.022 [-0.298, 0.343] | 0.8554 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0x3+swa] | IFR | -0.037 [-0.127, 0.052] | 0.3106 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.034 [-0.254, 0.322] | 0.7589 | 1 |
| contested-repeated-stale | 5x | DiD (R12b - R12): hybrid - tmt0 | IFR | 0.012 [-0.185, 0.208] | 0.8769 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R11] | IFR | 0.089 [-0.065, 0.244] | 0.1832 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12] | IFR | 0.046 [-0.387, 0.480] | 0.7814 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12b-Preserve] | IFR | 0.121 [-0.214, 0.455] | 0.3738 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0] | IFR | 0.150 [-0.133, 0.433] | 0.2141 | 1 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0] | IFR | 0.044 [-0.112, 0.201] | 0.4775 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0x3+swa] | IFR | 0.107 [-0.050, 0.265] | 0.1311 | 1 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.118 [-0.099, 0.336] | 0.205 | 1 |
| contested-repeated-stale | 10x | DiD (R12b - R12): hybrid - tmt0 | IFR | 0.074 [-0.237, 0.386] | 0.5438 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R11] | IFR | -0.161 [-0.327, 0.005] | 0.05485 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12] | IFR | -0.069 [-0.194, 0.056] | 0.1998 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12b-Preserve] | IFR | -0.011 [-0.317, 0.295] | 0.925 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0] | IFR | -0.118 [-0.300, 0.063] | 0.145 | 1 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0] | IFR | 0.074 [-0.237, 0.385] | 0.5468 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0x3+swa] | IFR | -0.026 [-0.135, 0.082] | 0.5375 | 1 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.132 [-0.015, 0.278] | 0.06696 | 1 |
| persistent-single | 5x | DiD (R12b - R12): hybrid - tmt0 | IFR | 0.058 [-0.228, 0.344] | 0.6045 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R11] | IFR | -0.082 [-0.372, 0.208] | 0.4755 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12] | IFR | -0.001 [-0.337, 0.335] | 0.9955 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12b-Preserve] | IFR | -0.068 [-0.329, 0.194] | 0.5126 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0] | IFR | 0.097 [-0.227, 0.421] | 0.4541 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0] | IFR | 0.080 [-0.268, 0.427] | 0.559 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0x3+swa] | IFR | 0.178 [0.051, 0.306] | 0.01781 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.013 [-0.041, 0.067] | 0.5433 | 1 |
| persistent-single | 10x | DiD (R12b - R12): hybrid - tmt0 | IFR | -0.067 [-0.464, 0.330] | 0.6643 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R11] | IFR | -0.010 [-0.171, 0.151] | 0.8699 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12] | IFR | -0.069 [-0.194, 0.056] | 0.1998 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12b-Preserve] | IFR | -0.011 [-0.317, 0.295] | 0.925 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0] | IFR | -0.086 [-0.289, 0.117] | 0.304 | 1 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0] | IFR | 0.074 [-0.237, 0.385] | 0.5468 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0x3+swa] | IFR | -0.145 [-0.298, 0.008] | 0.05775 | 1 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.132 [-0.015, 0.278] | 0.06696 | 1 |
| false-high-spoof-1pct | 5x | DiD (R12b - R12): hybrid - tmt0 | IFR | 0.058 [-0.228, 0.344] | 0.6045 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R11] | IFR | -0.068 [-0.347, 0.210] | 0.5327 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12] | IFR | -0.001 [-0.337, 0.335] | 0.9955 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12b-Preserve] | IFR | -0.068 [-0.329, 0.194] | 0.5126 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0] | IFR | 0.041 [-0.182, 0.265] | 0.6339 | 1 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0] | IFR | 0.080 [-0.268, 0.427] | 0.559 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0x3+swa] | IFR | 0.109 [0.026, 0.192] | 0.02204 | 1 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0x3+swa] | IFR | 0.013 [-0.041, 0.067] | 0.5433 | 1 |
| false-high-spoof-1pct | 10x | DiD (R12b - R12): hybrid - tmt0 | IFR | -0.067 [-0.464, 0.330] | 0.6643 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R11] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12b-Preserve] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | DiD (R12b - R12): hybrid - tmt0 | Wrong + stale pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 5x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-fresh | 10x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 5x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| contested-repeated-stale | 10x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 5x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| persistent-single | 10x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0] | Genuine pooled writes | 38.000 [38.000, 38.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 38.000 [38.000, 38.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 5x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R11] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | hybrid - tmt0 [R12b-Preserve] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0] | Genuine pooled writes | 76.000 [76.000, 76.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | R12 - R11 [tmt0x3+swa] | Genuine pooled writes | 76.000 [76.000, 76.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | R12b-Preserve - R12 [tmt0x3+swa] | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |
| false-high-spoof-1pct | 10x | DiD (R12b - R12): hybrid - tmt0 | Genuine pooled writes | 0.000 [0.000, 0.000] | 1 | 1 |

## Post-Audit Remediation Note

Audit `VPS-AUDIT-CODEX-W29-R12-HYBRID-SWA-UNLEARNING` (`0` Critical / `0` High / `2` Medium / `3` Low) was closed on top of results commit `dfa4ea3e65c458f93f4596884c24f7ce08583463`. Code/test remediation commit: `ded982ca44eef99e775f9ec1d6d9e34fa103b31c` (M2: the report now fails closed with a `HARD-CONSTRAINT VIOLATION — EXPERIMENT FAILED` banner and a non-zero exit on any wrong/stale R12/R12b write, any sidecar `> 1,024 B` or any replay-floor violation; L1: exclusive `O_EXCL` `.resume.lock` for `--resume-incomplete`; unit tests for both). M1, L2, L3 are wording-only edits in this document. The earlier statement that `git diff 3980e53..HEAD -- src/ test/ scripts/` is `0` bytes describes the results commit `dfa4ea3`; the only later `src/`, `test/` and `scripts/` changes are the audit remediation above.

- `git diff --binary 3980e5386ffd81b280f4a8ba12b67f4515b0dffa..HEAD -- src/tmt/runtime/w29_hybrid_unlearning.py docs/w29-r12-hybrid-swa-active-unlearning-prereg.md` is `0` bytes.
- Zero held-out results altered: no metric or table number in this document changed; the clean report path is unchanged and still exits `0`.
- LF SHA-256 (`git cat-file blob ded982ca44eef99e775f9ec1d6d9e34fa103b31c:<path> | sha256sum`):
  - `src/tmt/runtime/w29_hybrid_report.py`: `cf0019dac3c537ff5ea77cd567d97de3074bc97295ad299306b03b0b9cbb8e42`
  - `scripts/run_w29_hybrid_r12_unlearning.py`: `c611b55d288a25aa57c25eb468ce68d326bbacf4aa7c566425fe38ed90c0fb33`
  - `test/runtime/test_w29_hybrid_r12_unlearning.py`: `7522b12630614e7a8cef700f12923f1abf451ac9c2910d7bdc50c1184183a967`
- Re-audit `VPS-REAUDIT-CODEX-W29-R12-HYBRID-SWA-UNLEARNING` (`0` Critical / `0` High / `1` Medium / `1` Low) was closed on top of `65c3ef135ef9bfbaeab7e034e8e8187ff0443f6c` by code/test/docs commit `9261ab929f747790e6c590320b79d3764b2d022c` (M1: `.resume.lock` is now an active-execution lock taken by fresh runs right after `mkdir` and by `--resume-incomplete` before `verify_resume_lock`, released in the outer `finally`; `acquire_resume_lock` unlinks the lock on write/fsync failure; three regression tests. L1: the `R12b at 10x` summary line now states the single `tmt0` unchanged-recall exception, `96.09%` vs `96.25%`). No held-out number or table changed.
- LF SHA-256 at `9261ab929f747790e6c590320b79d3764b2d022c`:
  - `src/tmt/runtime/w29_hybrid_report.py`: `cf0019dac3c537ff5ea77cd567d97de3074bc97295ad299306b03b0b9cbb8e42` (unchanged)
  - `scripts/run_w29_hybrid_r12_unlearning.py`: `aa609e3e03a1fb325efb8681ecb14fedb4ab350137e8664c8e648567bd31a3f4`
  - `test/runtime/test_w29_hybrid_r12_unlearning.py`: `6636c9a6ffaa8351060e4a7d6bd39926112feb1dc6f2809716e5de7e17729f05`
- Re-audit 2 `VPS-REAUDIT2-CODEX-W29-R12-HYBRID-LOCK` (`0` Critical / `0` High / `1` Medium / `0` Low) was closed on top of `4e81d08dca2ac5aa8b168ecc46ca92ca3c4484bd` by code/test commit `d270ddf9a53c36c02f670a8addf95161e6ed506c` (M1: the `mkdir -> acquire_resume_lock` startup race is closed structurally. A fresh run now builds `.resume.lock` and `started.json` inside a private sibling staging directory and atomically `rename`s it to the output directory, so the output directory never exists without the active-execution lock. `--resume-incomplete` now also requires `started.json` after taking the lock, and still rejects `complete.json`. Staging and lock are cleaned up on any failure. Two regression tests, including a deterministic interleaving test that fires a concurrent resume before and right after publication and against a bare directory.) `src/tmt/runtime/w29_hybrid_unlearning.py`, the prereg and `src/tmt/runtime/w29_hybrid_report.py` are unchanged; `0` held-out numbers or table rows altered.
- LF SHA-256 at `d270ddf9a53c36c02f670a8addf95161e6ed506c`:
  - `src/tmt/runtime/w29_hybrid_report.py`: `cf0019dac3c537ff5ea77cd567d97de3074bc97295ad299306b03b0b9cbb8e42` (unchanged)
  - `scripts/run_w29_hybrid_r12_unlearning.py`: `a99e4f41773dd62dfc76d7f9568376bbfa2a4140e823f62267f2ecf86304b55f`
  - `test/runtime/test_w29_hybrid_r12_unlearning.py`: `918d6d5ec6a9125a63bc1ae3cd2ffffae9a08c7ebcccaeee1ddd7aa138d624d5`

### Post-Audit Remediation Note 4

Re-audit 3 `VPS-REAUDIT3-CODEX-W29-R12-HYBRID-LOCK` (`0` Critical / `0` High / `1` Medium / `1` Low) was closed on top of `6cd496bbdd14ba65fceb71425654e6e2a46294f7` by code/test commit `f2151641a27f5dec8da9ee6c86915e8f38418cf6`.

- M1 (startup interruption): caught Python exceptions raised INSIDE the guarded sections, including `KeyboardInterrupt` (any `BaseException`), released what the failed call created. This overstated coverage at Note 4 time: two catchable `SIGINT` windows (right after `acquire_held_out_lock` and at `_initialize_fresh_output`'s return) and an empty-directory publish collision still stranded locks; they are closed in Note 5. After publication, a failure releases only `output_dir/.resume.lock` and leaves `output_dir`, `started.json` and the one-shot lock intact, so `--resume-incomplete` recovers; the handler also treats a vanished staging directory as "already published", so an interrupt landing between the rename and the flag assignment is covered. Before publication, staging is removed and, in `run_held_out_once`, the one-shot `lock_path` created by that same fresh call is unlinked only while `output_dir` does not exist (never a lock owned by an existing run); `acquire_held_out_lock` also unlinks its own file if the write/fsync fails. This does NOT cover uncatchable termination: `SIGKILL`, OOM-kill, a hard crash or sudden power loss cannot run Python `except`/`finally` handlers and can still leave a staging directory, `.resume.lock` or one-shot lock behind, which then need manual inspection.
- L1 (empty-directory replacement): on native Linux, `_publish_staging` now calls `renameat2(RENAME_NOREPLACE)` via `ctypes`, so a directory (even empty) created at `output_dir` after the `exists()` check raises `FileExistsError` instead of being replaced. Measured limitation: on Host R WSL1 `Ubuntu` the call returns `ENOSYS`; there the code falls back to the pre-check plus `os.rename`, which keeps the narrow empty-directory window, and the real-syscall no-replace test skips itself (`1` skipped). It has therefore not been executed against a real kernel on this host; it is expected to run on native Linux. The `EEXIST`/`ENOTEMPTY`/`ENOSYS`/`EINVAL` handling is covered on every POSIX host by a fake-libc test.
- Four regression tests added (plus the fake-libc errno cases): interrupt right after publication then resume succeeds; pre-publication `fsync` failure releases staging and the one-shot lock and a fresh retry succeeds; concurrently created empty directory is not replaced (native Linux with `renameat2` only); `renameat2` errno mapping with a fake libc.
- `git diff --binary 3980e5386ffd81b280f4a8ba12b67f4515b0dffa..HEAD -- src/tmt/runtime/w29_hybrid_unlearning.py docs/w29-r12-hybrid-swa-active-unlearning-prereg.md` is `0` bytes; `git diff --binary 65c3ef135ef9bfbaeab7e034e8e8187ff0443f6c..HEAD -- src/tmt/runtime/w29_hybrid_report.py` is `0` bytes. All `448` table rows and every held-out number are byte-identical.
- LF SHA-256 at `f2151641a27f5dec8da9ee6c86915e8f38418cf6`:
  - `src/tmt/runtime/w29_hybrid_report.py`: `cf0019dac3c537ff5ea77cd567d97de3074bc97295ad299306b03b0b9cbb8e42` (unchanged)
  - `scripts/run_w29_hybrid_r12_unlearning.py`: `f93554b9aeca5172447ca263a89b87bd8cecee4bb7dd743709c9283758bd403a`
  - `test/runtime/test_w29_hybrid_r12_unlearning.py`: `f74ceda183db66b37dc0da22a3057a8a681d0643cd14b56b5fd34bb241175ab9`
  - `docs/w29-r12-hybrid-swa-active-unlearning.md` before this note: `c63393d54e6a30b96b7c852f68f22f50d8adb2bb8e009f471efe660e5e1e8b39`
- Full Host R WSL1 `Ubuntu` suite at `f2151641a27f5dec8da9ee6c86915e8f38418cf6`: `574 passed, 1 skipped` (the skip is the real-syscall `renameat2` test, `ENOSYS` on WSL1).

### Post-Audit Remediation Note 5

Re-audit 4 `VPS-REAUDIT4-CODEX-W29-R12-HYBRID-LOCK` (`ad0eb664`; `0` Critical / `0` High / `2` Medium / `0` Low; L1 confirmed closed) was closed on top of `7e5a67ff690c553b11ea31500c35cda2f300a04f` by code/test commit `d03dc7664b63b415f4b9897f3f1b5d0f3986fa88`.

- Mechanism: every `run_held_out_once` call generates a per-invocation `run_token` that is written into the one-shot lock, `.resume.lock` and `started.json`. Cleanup decides ownership by reading that token, not by call-return bookkeeping, so it is correct wherever a catchable exception lands. `acquire_held_out_lock` now runs inside the guarded `try:`, and a caller-owned `state['published_by_this_call']` flag is set inside `_initialize_fresh_output` right after publication.
- M1a (catchable SIGINT windows): an interrupt right after `acquire_held_out_lock` returns now unwinds through the handler and releases the fresh one-shot lock; an interrupt at `_initialize_fresh_output`'s return releases `output_dir/.resume.lock` through the final `finally` (token match) while leaving `started.json` and the one-shot lock so `--resume-incomplete` recovers.
- M1b (empty-directory collision): when `_publish_staging` loses to a concurrently created directory, THIS call's one-shot lock is now unlinked unless this call published its own run directory (flag, or its token in `started.json`). A preexisting lock (`FileExistsError` on acquisition) never carries this call's token and is never unlinked. The foreign empty directory is left intact and a fresh retry succeeds.
- Honest limits: the token check is a read-then-unlink, and the few bytecodes between `os.open` creating a lock and the guarded `try` inside `acquire_*` remain exposed to a signal; uncatchable termination (`SIGKILL`, OOM-kill, power loss) still cannot be handled, as stated in Note 4.
- Four regression tests added: interrupt at the one-shot lock hand-off (fresh retry succeeds); interrupt at the initializer return (resume succeeds, `.resume.lock` released); empty-directory publish collision (lock unlinked, empty directory intact, retry succeeds); a preexisting one-shot lock is never unlinked.
- `git diff --binary 3980e5386ffd81b280f4a8ba12b67f4515b0dffa..HEAD -- src/tmt/runtime/w29_hybrid_unlearning.py docs/w29-r12-hybrid-swa-active-unlearning-prereg.md` is `0` bytes; `git diff --binary 65c3ef135ef9bfbaeab7e034e8e8187ff0443f6c..HEAD -- src/tmt/runtime/w29_hybrid_report.py` is `0` bytes. All `448` table rows and every held-out number are byte-identical; `0` held-out experiments were re-run.
- LF SHA-256 at `d03dc7664b63b415f4b9897f3f1b5d0f3986fa88`:
  - `src/tmt/runtime/w29_hybrid_report.py`: `cf0019dac3c537ff5ea77cd567d97de3074bc97295ad299306b03b0b9cbb8e42` (unchanged)
  - `scripts/run_w29_hybrid_r12_unlearning.py`: `1c8a5c4b2dfdbc8914348515723792a1e0409d1e8ae36ebd4f05a417931d9f6b`
  - `test/runtime/test_w29_hybrid_r12_unlearning.py`: `9244b60767f2b36cf5172226ac187f0b38f42d054382b2c9620c1c135e68a881`
  - `docs/w29-r12-hybrid-swa-active-unlearning.md` before this note (includes the Note 4 wording fix): `9330f38bd1102df7da3bd0c90603db81d13ea992e32fe703ea6df30b0cc3802b`
- Full Host R WSL1 `Ubuntu` suite at `d03dc7664b63b415f4b9897f3f1b5d0f3986fa88`: `578 passed, 1 skipped` (the skip is the real-syscall `renameat2` test, `ENOSYS` on WSL1).
## Held-out SHA-256

- `1ade8318c6c7aa40718ec212657da22c93b9d405599700eafc21a8050b4fb313`  `held-out-27701.json`
- `55f57bf93986bf96122f42f43fdab1b4f7af36f91a5fbbc53763ca2af13cc118`  `held-out-27712.json`
- `109bb3aa1860092b06610aa9f2b3ceb725df5a2d498493af564f0db92243c4eb`  `held-out-27723.json`
- `5478665af93fd354efc483780aec3919e9c8bc46df3180c8bc0549c7bb944975`  `held-out-27734.json`
- `320bfac7f52e2ee7dd8736aecd168158770866c41a35c9d08aefe9057a3da6ee`  `held-out-27745.json`
