# Wave 27 held-out report: R12b unchanged-fact preservation (`R-W27-NEON-R12-5X-UNCHANGED-PRESERVATION`)

Host R WSL1 CPU. Frozen protocol: [w27-r12-5x-unchanged-preservation-preregistration.md](w27-r12-5x-unchanged-preservation-preregistration.md). Freeze commit `e78bdc2d133dd02b4629525f9adf0b57634144b0` (direct parent `2cd7c4ba452caa9dd575b81019e60971fee413aa`, Wave 25 report). The held-out matrix executed once behind an atomic `O_EXCL` lock (`runs/held_out_w27_r12_preservation.lock`) on five fresh seeds `(26501, 26512, 26523, 26534, 26545)` across 6 regimes (4 clean, 1 spoofed, 1 stripped), 4 arms (`R11`, `R12`, `R12b-FloorOnly`, `R12b-Preserve`), and both exposure budgets (`5x` = 4,800 paid updates, `10x` = 9,600 paid updates). Zero files under `src/`, `test/`, or `scripts/` changed after the freeze (`git diff --binary e78bdc2d133dd02b4629525f9adf0b57634144b0..HEAD -- src/ test/` is 0 bytes).

## Executive summary and honest verdict

Wave 25 left an honest negative: at `5x` exposure, `R12` (`R12-TrustUnlearn`, `suppress_weight = 0.0`, uniform replay replacement) dipped `-5.9` to `-14.4 pp` on unchanged-fact recall vs `R11`. Wave 27's `R12b-Preserve` (`sleep_floor = 2/3`, `wake_floor = 1/1`, causal balanced-coverage queues, unchanged teacher-KL anchoring on both `sleep focus` and `wake_focus` at `kl_weight = 2.0`, selected strictly on dev seeds `11, 22, 33`) was evaluated against three preregistered primary criteria:

1. **Primary criterion 1 — Bound `5x` unchanged-fact dip to `<= 2.0 pp` vs `R11`: ACHIEVED (with caveat on Holm power).**
   `R12b-Preserve` did not dip below `R11` in *any* regime at `5x`: its mean paired unchanged-recall delta vs `R11` was strictly positive across all 6 regimes (`+0.47` to `+5.00 pp`: `+2.81` `contested-fresh`, `+1.41` `contested-repeated-stale`, `+5.00` `persistent-single`, `+1.41` `persistent-answer`, `+1.41` `false-high-spoof-1pct`, `+0.47` `unsigned-genuine-20pct`). At `10x`, `R12b-Preserve` stayed within `<= 2.0 pp` of `R11` in all 6 regimes (`-1.09` to `+7.03 pp`), whereas `R12` dipped `-6.56 pp` at `5x` spoofed, `-2.97 pp` at `5x` `persistent-single`, and `-3.44` to `-5.78 pp` at `10x` across four regimes. Compared directly to `R12`, `R12b-Preserve` lifted `5x` unchanged recall by `+7.97 pp` `[+3.35, +12.59]` in `persistent-single` and `false-high-spoof-1pct` (nominal `p = 0.0087`) and lifted `10x` unchanged recall by `+4.69` to `+11.09 pp` across four regimes. **Honest statistical caveat:** with `n = 5` seeds (`df = 4`) and 48 contrasts in the `Unchanged recall (pp)` Holm family, *none* of the unchanged-recall contrasts survives per-family Holm at `0.05` (minimum family Holm `p = 0.419`).
2. **Primary criterion 2 — Hold `10x` obsolete-answer rate `<= 2.0%` across clean and spoofed regimes: NOT FULLY ACHIEVED (honest partial miss).**
   `R12b-Preserve` hit `<= 2.0%` at `10x` in `contested-fresh` (`1.56%`) and `persistent-answer` (`0.94%`), but exceeded `2.0%` in `contested-repeated-stale` (`2.81%`), `persistent-single` (`3.75%`), and `false-high-spoof-1pct` (`3.75%`) — 5-regime mean `2.56%` (vs `R11` `57.75%`, `R12` `2.81%`, and `R12b-FloorOnly` `2.38%`). It still cut `10x` obsolete answers by `-50.6` to `-69.1 pp` vs `R11` (all 6 regimes survive per-family Holm `p <= 0.0084`, including `-37.2 pp` in `unsigned-genuine-20pct`), and matched or beat `R12` on `10x` obsolete rate in every clean/spoofed regime (`-1.25` to `+0.31 pp`, all `p >= 0.43`) while beating `R12` on `10x` revised recall in all 6 regimes (`+1.56` to `+10.00 pp`). **Honest `5x` tradeoff:** reserving `>= 2/3` of sleep focus slots and `100%` of `wake_focus` slots for unsuperseded facts slowed early `5x` unlearning relative to `R12` in precursor/stale regimes (`37.50%` vs `21.25%` obsolete in `5x` `contested-repeated-stale`, `+16.25 pp`, survives family Holm `p = 0.0397`; `40.62%` vs `24.06%` in `5x` `persistent-single`/spoofed, nominal `p = 0.028`, Holm `0.85`).
3. **Primary criterion 3 — `0` wrong/stale pooled writes, `100%` genuine write handling, and exact budget/causality invariants: ACHIEVED.**
   Every row across all 5 seeds, 6 regimes, and 2 budgets recorded `0` pooled wrong writes and `0` pooled stale writes, `100%` genuine edit/novel write handling (`190/190` and `380/380` spoofed target edits; `160/160` and `320/320` stripped target edits; deterministic `p = 0`, family Holm `p = 0` vs `R11`), `0` replay floor violations, exact `4,800` / `9,600` optimizer steps, strictly equal `replay_pool_bytes` across arms (`6,331`–`6,337` bytes/seed), bounded queue metadata (`max_preservation_state_bytes <= 889` bytes vs `2,048` cap), exact `0.0` 4-cycle label-permutation invariance across all 120 cells, and throughput parity (`126.4`–`138.0 upd/s` vs `R12` `124.7`–`138.5 upd/s`, all `p >= 0.095`).

**Bottom-line verdict:** `R12b-Preserve` closes the `5x` unchanged-fact dip relative to `R11` on point estimates in every single regime (`+0.47` to `+5.00 pp` at `5x`, `-1.09` to `+7.03 pp` at `10x`) with `0` bad writes, `100%` genuine writes, matched budgets/throughput, and better `10x` revised recall than `R12`, **but misses the joint `<= 2.0%` `10x` obsolete-rate ceiling in 3 of 5 clean/spoofed regimes (`2.81%–3.75%`, matching `R12`'s `3.12%–3.75%` on these seeds)**, slows `5x` unlearning relative to `R12` by `+4.4` to `+16.6 pp`, and lowers `10x` stripped-cohort revised recall by `-10.00 pp` vs `R12` (family Holm `p = 0.0426`).

## Provenance and execution audit

- **Single locked held-out run:** `scripts/run_w27_r12_preservation.py held-out --freeze-commit e78bdc2d133dd02b4629525f9adf0b57634144b0 --workers 5` ran once in a single uninterrupted pass (`0` WSL restarts, `0` retries, `0` errors/tracebacks) from `07:02:35` to `07:39:17` local time (`36m 42s`, `started_utc: 2026-12-02T13:02:36.046472+00:00`).
- The runner verified the 40-char freeze SHA, direct parent `2cd7c4ba452caa9dd575b81019e60971fee413aa`, and clean git tree both before acquiring the lock and after assembling all 5 seed JSONs, atomically created `runs/held_out_w27_r12_preservation.lock` (`O_CREAT | O_EXCL`), wrote `started.json` first and `complete.json` last, and logged `125` clean progress lines (`5` focus checkpoints + `120` held-out cells).
- The frozen report CLI (`scripts/run_w27_r12_preservation.py report`) ran directly on the 5 held-out seed JSONs with zero post-freeze wrappers or patches (`exit 0`), generating the complete 386-line report (`runs/wave27-held-out/report.md`, SHA-256 below).
- **Per-seed invariants verified by `validate_artifact`:**
  - Seed `26501`: `replay_pool_bytes = 6335`, `max_preservation_state_bytes = 882`, `floor_violations = 0`
  - Seed `26512`: `replay_pool_bytes = 6337`, `max_preservation_state_bytes = 883`, `floor_violations = 0`
  - Seed `26523`: `replay_pool_bytes = 6331`, `max_preservation_state_bytes = 882`, `floor_violations = 0`
  - Seed `26534`: `replay_pool_bytes = 6336`, `max_preservation_state_bytes = 889`, `floor_violations = 0`
  - Seed `26545`: `replay_pool_bytes = 6333`, `max_preservation_state_bytes = 882`, `floor_violations = 0`

## SHA-256 digests

### Frozen files at `e78bdc2d133dd02b4629525f9adf0b57634144b0` (LF-normalized committed blobs via `git show <freeze>:<path> | sha256sum`)

| File | SHA-256 |
| --- | --- |
| `docs/w27-r12-5x-unchanged-preservation-preregistration.md` | `9b03620408e942a040862f04570fe50c43623c4109924e5d8a6a2b4d153df175` |
| `scripts/run_w27_r12_preservation.py` | `ddf0d83e8d5744bfa00e4db50f31c16ce8082ac296ebcdbd877672933ed064d3` |
| `src/tmt/runtime/distraction_preservation.py` | `8850ed9010290899d1a6cc6ea880d259c5ebb7f948af990644988ca14e823aaa` |
| `src/tmt/runtime/distraction_preservation_report.py` | `6292e98dc872036ecbaa4e38a049c9518749a9d90cdcd1f5ced488675b759224` |
| `src/tmt/runtime/distraction_sleep.py` | `f901e7e0dc23db312d1ea4851942c2bd32c0fde4945d7fd3e7862bf077a5d8d0` |
| `test/runtime/test_w27_r12_preservation.py` | `764e843f722677b749d097911df3298a845e4d6cb9ba8eab57257e55a54867e0` |

### Held-out outputs (ignored `runs/wave27-held-out/` and `runs/`, not tracked)

| File | SHA-256 |
| --- | --- |
| `held-out-26501.json` | `8ad7ef6e0b8840bfa8b8b8a4815d5381e8d45c61a25933802c70aaa3269faa36` |
| `held-out-26512.json` | `ca690155d0970bb8648841c073053f269cb2b6d2dbff5d0f60a6a8ffb2a97e67` |
| `held-out-26523.json` | `041870543afc2699cb03d31188f491adb215e50039aa8f457ca72276a602ac80` |
| `held-out-26534.json` | `0d4d4557c0fa4bd3dd9abc7e6b8256d1550f8e2a6c9da337476aebd6fb66dffa` |
| `held-out-26545.json` | `4b4a84adf8d275a449d17d7aa843a982b9bebcf07fd1c1c24f8af08b240644fe` |
| `started.json` | `b608a7515faa9fb782c271e9ce7b951623cf0e7b5aa2f3436852b62a0e4c48df` |
| `complete.json` | `edd0075c1a672facab78ad5024cd63b975fc36793761bbdd5819d07e74158249` |
| `report.md` | `2efb8153fa9fba5d71382919b212c89688808c4c30890a974ce75b135cc40883` |
| `held_out_w27_r12_preservation.lock` | `9a8a847c185ba19b50eb935daaa1726a8dcec7108c9ac063900721fa68b604e0` |

## Held-out results (5-seed means; pooled counts for writes & replays)

Pooled wrong writes and pooled stale writes were **0 in every row** (`0/1200`–`0/5920` wrong; `0/1600`–`0/3520` stale). `Unch sleep/wake KL` shows pooled `PreservationSleep` unsuperseded KL replay counts (`—` for `R11`/`R12`). `State bytes` is the max serialized queue state size across seeds (cap `2,048` bytes).

| Regime | Budget | Arm | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % | Target revised % | Target edit writes | Replaced replays | Unch sleep/wake KL | State bytes | Upd/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contested-fresh | 5x | R11 | 0.605 | 91.41 | 27.50 | 65.00 | 56.88 | — | — | 0 | — | 0 | 141.2 |
| contested-fresh | 5x | R12 | 0.602 | 93.28 | 64.06 | 79.69 | 21.88 | — | — | 344 | — | 0 | 127.0 |
| contested-fresh | 5x | R12b-FloorOnly | 0.593 | 89.53 | 54.37 | 65.62 | 25.62 | — | — | 400 | 800/0 | 840 | 126.9 |
| contested-fresh | 5x | **R12b-Preserve** | **0.626** | **94.22** | 60.00 | 75.62 | 26.25 | — | — | 400 | 800/400 | 840 | 126.4 |
| contested-fresh | 10x | R11 | 0.590 | 91.88 | 33.75 | 81.88 | 53.44 | — | — | 0 | — | 0 | 136.1 |
| contested-fresh | 10x | R12 | 0.532 | 87.81 | 85.31 | 87.50 | 1.25 | — | — | 839 | — | 0 | 125.5 |
| contested-fresh | 10x | R12b-FloorOnly | 0.579 | 94.22 | 89.69 | 88.12 | 2.19 | — | — | 800 | 1600/0 | 882 | 126.6 |
| contested-fresh | 10x | **R12b-Preserve** | **0.727** | **98.91** | **95.31** | **97.19** | **1.56** | — | — | 800 | 1600/800 | 882 | 127.3 |
| contested-repeated-stale | 5x | R11 | 0.559 | 82.97 | 23.12 | 53.12 | 57.50 | — | — | 0 | — | 0 | 131.1 |
| contested-repeated-stale | 5x | R12 | 0.512 | 81.56 | 55.62 | 50.94 | 21.25 | — | — | 228 | — | 0 | 130.5 |
| contested-repeated-stale | 5x | R12b-FloorOnly | 0.567 | 85.47 | 36.25 | 41.56 | 36.25 | — | — | 370 | 830/0 | 680 | 133.2 |
| contested-repeated-stale | 5x | **R12b-Preserve** | **0.594** | **84.38** | 32.19 | 44.06 | 37.50 | — | — | 370 | 830/560 | 680 | 132.3 |
| contested-repeated-stale | 10x | R11 | 0.799 | 96.41 | 35.31 | 91.88 | 55.62 | — | — | 0 | — | 0 | 128.5 |
| contested-repeated-stale | 10x | R12 | 0.651 | 92.34 | 86.56 | 93.75 | 3.12 | — | — | 785 | — | 0 | 124.7 |
| contested-repeated-stale | 10x | R12b-FloorOnly | 0.751 | 97.66 | 90.94 | 90.94 | 3.12 | — | — | 770 | 1630/0 | 889 | 127.8 |
| contested-repeated-stale | 10x | **R12b-Preserve** | 0.788 | **98.44** | 90.31 | 93.12 | 2.81 | — | — | 770 | 1630/1120 | 889 | 126.5 |
| persistent-single | 5x | R11 | 0.484 | 83.75 | 23.44 | 52.19 | 58.13 | — | — | 0 | — | 0 | 131.1 |
| persistent-single | 5x | R12 | 0.498 | 80.78 | 48.75 | 52.81 | 24.06 | — | — | 228 | — | 0 | 129.7 |
| persistent-single | 5x | R12b-FloorOnly | 0.570 | 87.81 | 33.75 | 43.12 | 37.81 | — | — | 370 | 830/0 | 680 | 129.4 |
| persistent-single | 5x | **R12b-Preserve** | **0.618** | **88.75** | 33.12 | **54.37** | 40.62 | — | — | 370 | 830/560 | 680 | 130.6 |
| persistent-single | 10x | R11 | 0.687 | 94.53 | 34.38 | 88.12 | 54.37 | — | — | 0 | — | 0 | 125.9 |
| persistent-single | 10x | R12 | 0.575 | 91.09 | 84.06 | 81.56 | 3.75 | — | — | 785 | — | 0 | 124.9 |
| persistent-single | 10x | R12b-FloorOnly | 0.720 | 94.69 | **88.12** | 87.50 | **1.88** | — | — | 770 | 1630/0 | 889 | 124.0 |
| persistent-single | 10x | **R12b-Preserve** | 0.711 | **95.78** | 85.62 | **91.88** | 3.75 | — | — | 770 | 1630/1120 | 889 | 128.8 |
| persistent-answer | 5x | R11 | 0.556 | 92.03 | 27.19 | 61.88 | 57.50 | — | — | 0 | — | 0 | 128.0 |
| persistent-answer | 5x | R12 | 0.611 | 93.28 | 70.00 | 75.62 | 16.25 | — | — | 344 | — | 0 | 126.8 |
| persistent-answer | 5x | R12b-FloorOnly | 0.604 | 92.34 | 56.88 | 76.56 | 25.31 | — | — | 400 | 800/0 | 840 | 127.9 |
| persistent-answer | 5x | **R12b-Preserve** | **0.669** | **93.44** | 57.81 | **81.25** | 25.00 | — | — | 400 | 800/400 | 840 | 127.5 |
| persistent-answer | 10x | R11 | 0.793 | 98.44 | 41.56 | 91.56 | 52.50 | — | — | 0 | — | 0 | 128.2 |
| persistent-answer | 10x | R12 | 0.762 | 96.88 | 92.50 | 90.94 | 2.19 | — | — | 839 | — | 0 | 125.2 |
| persistent-answer | 10x | R12b-FloorOnly | 0.721 | 97.34 | 90.00 | 92.19 | 2.81 | — | — | 800 | 1600/0 | 882 | 126.3 |
| persistent-answer | 10x | **R12b-Preserve** | 0.742 | 97.66 | **94.69** | **96.88** | **0.94** | — | — | 800 | 1600/800 | 882 | 127.5 |
| false-high-spoof-1pct | 5x | R11 | 0.601 | 87.34 | 17.50 | 53.44 | 67.81 | 1.05 | 0/190 | 0 | — | 0 | 137.3 |
| false-high-spoof-1pct | 5x | R12 | 0.498 | 80.78 | 48.75 | 52.81 | 24.06 | 40.00 | 190/190 | 228 | — | 0 | 136.0 |
| false-high-spoof-1pct | 5x | R12b-FloorOnly | 0.570 | 87.81 | 33.75 | 43.12 | 37.81 | 28.42 | 190/190 | 370 | 830/0 | 680 | 138.1 |
| false-high-spoof-1pct | 5x | **R12b-Preserve** | **0.618** | **88.75** | 33.12 | **54.37** | 40.62 | 33.68 | 190/190 | 370 | 830/560 | 680 | 138.0 |
| false-high-spoof-1pct | 10x | R11 | 0.756 | 96.88 | 21.56 | 87.50 | 72.81 | 0.00 | 0/380 | 0 | — | 0 | 134.0 |
| false-high-spoof-1pct | 10x | R12 | 0.575 | 91.09 | 84.06 | 81.56 | 3.75 | 83.16 | 380/380 | 785 | — | 0 | 133.5 |
| false-high-spoof-1pct | 10x | R12b-FloorOnly | 0.720 | 94.69 | **88.12** | 87.50 | **1.88** | **85.26** | 380/380 | 770 | 1630/0 | 889 | 135.0 |
| false-high-spoof-1pct | 10x | **R12b-Preserve** | 0.711 | 95.78 | 85.62 | **91.88** | 3.75 | 84.21 | 380/380 | 770 | 1630/1120 | 889 | 136.0 |
| unsigned-genuine-20pct | 5x | R11 | 0.582 | 94.69 | 23.44 | 69.06 | 65.94 | 0.00 | 0/160 | 0 | — | 0 | 137.0 |
| unsigned-genuine-20pct | 5x | R12 | 0.669 | 96.25 | 55.31 | 75.94 | 33.44 | 15.00 | 160/160 | 265 | — | 0 | 138.5 |
| unsigned-genuine-20pct | 5x | R12b-FloorOnly | 0.677 | 93.75 | 53.12 | 74.06 | 30.31 | 6.25 | 160/160 | 400 | 800/0 | 759 | 137.0 |
| unsigned-genuine-20pct | 5x | **R12b-Preserve** | **0.716** | **95.16** | 52.81 | **76.56** | 35.62 | 7.50 | 160/160 | 400 | 800/400 | 759 | 137.2 |
| unsigned-genuine-20pct | 10x | R11 | 0.621 | 93.28 | 31.87 | 85.00 | 59.06 | 0.00 | 0/320 | 0 | — | 0 | 134.6 |
| unsigned-genuine-20pct | 10x | R12 | 0.675 | 94.53 | 71.56 | 90.00 | 17.81 | 20.00 | 320/320 | 646 | — | 0 | 132.5 |
| unsigned-genuine-20pct | 10x | R12b-FloorOnly | 0.711 | **95.78** | 74.69 | **93.75** | 20.62 | 16.25 | 320/320 | 800 | 1600/0 | 775 | 132.0 |
| unsigned-genuine-20pct | 10x | **R12b-Preserve** | 0.606 | 93.44 | 74.69 | 93.12 | 21.88 | 10.00 | 320/320 | 800 | 1600/800 | 775 | 131.8 |

## Paired Student-t (`df = 4`) & per-metric-family Holm-Bonferroni analysis

320 preregistered contrasts across 4 comparisons (`R12b-Preserve vs R11`, `R12b-Preserve vs R12`, `R12b-Preserve vs R12b-FloorOnly`, `R12b-FloorOnly vs R12`) and 8 separate Holm-Bonferroni metric families (`48` contrasts each in `Unchanged recall (pp)`, `Revised recall (pp)`, `Obsolete-answer rate (pp)`, `IFR`, `Wrong + stale pooled writes`, `Throughput (updates/s)`; `16` contrasts each in `Target revised (pp)` and `Target genuine writes`). **58 of 320** have nominal `p <= 0.05`, and **23 of 320** survive per-family Holm at `<= 0.05` (4 are deterministic zero-variance target-write counts).

### All 23 contrasts surviving per-metric-family Holm at `0.05`

| Regime | Budget | Contrast | Metric family | Mean paired effect [95% CI] | p | Family Holm p |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| contested-fresh | 5x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -30.625 [-40.479, -20.771] | 0.000992 | 0.03968 |
| contested-repeated-stale | 5x | R12b-Preserve vs R12 | Revised recall (pp) | -23.438 [-28.751, -18.124] | 0.0002552 | 0.01123 |
| contested-repeated-stale | 5x | R12b-Preserve vs R12 | Obsolete-answer rate (pp) | 16.250 [11.008, 21.492] | 0.001001 | 0.03968 |
| persistent-answer | 5x | R12b-Preserve vs R11 | Revised recall (pp) | 30.625 [23.161, 38.089] | 0.0003386 | 0.01456 |
| false-high-spoof-1pct | 5x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -27.188 [-33.414, -20.961] | 0.0002656 | 0.01089 |
| false-high-spoof-1pct | 5x | R12b-Preserve vs R11 | Target genuine writes | 38.000 [38.000, 38.000] | 0 | 0 |
| unsigned-genuine-20pct | 5x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -30.312 [-34.985, -25.640] | 5.585e-05 | 0.002457 |
| unsigned-genuine-20pct | 5x | R12b-Preserve vs R11 | Target genuine writes | 32.000 [32.000, 32.000] | 0 | 0 |
| contested-fresh | 10x | R12b-Preserve vs R11 | Revised recall (pp) | 61.562 [58.960, 64.165] | 3.222e-07 | 1.546e-05 |
| contested-fresh | 10x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -51.875 [-58.221, -45.529] | 2.233e-05 | 0.001049 |
| contested-repeated-stale | 10x | R12b-Preserve vs R11 | Revised recall (pp) | 55.000 [44.697, 65.303] | 0.0001206 | 0.005429 |
| contested-repeated-stale | 10x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -52.812 [-62.157, -43.468] | 9.635e-05 | 0.004143 |
| persistent-single | 10x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -50.625 [-57.700, -43.550] | 3.788e-05 | 0.001743 |
| persistent-answer | 10x | R12b-Preserve vs R11 | Revised recall (pp) | 53.125 [44.025, 62.225] | 8.476e-05 | 0.003899 |
| persistent-answer | 10x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -51.562 [-58.822, -44.303] | 3.899e-05 | 0.001755 |
| false-high-spoof-1pct | 10x | R12b-Preserve vs R11 | Revised recall (pp) | 64.062 [48.064, 80.061] | 0.0003724 | 0.01564 |
| false-high-spoof-1pct | 10x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -69.062 [-75.409, -62.716] | 7.147e-06 | 0.0003431 |
| false-high-spoof-1pct | 10x | R12b-Preserve vs R11 | Target revised (pp) | 84.211 [67.549, 100.872] | 0.0001496 | 0.002394 |
| false-high-spoof-1pct | 10x | R12b-Preserve vs R11 | Target genuine writes | 76.000 [76.000, 76.000] | 0 | 0 |
| unsigned-genuine-20pct | 10x | R12b-Preserve vs R11 | Revised recall (pp) | 42.812 [39.566, 46.059] | 3.322e-06 | 0.0001561 |
| unsigned-genuine-20pct | 10x | R12b-Preserve vs R11 | Obsolete-answer rate (pp) | -37.188 [-45.116, -29.259] | 0.0002007 | 0.008428 |
| unsigned-genuine-20pct | 10x | R12b-Preserve vs R11 | Target genuine writes | 64.000 [64.000, 64.000] | 0 | 0 |
| unsigned-genuine-20pct | 10x | R12b-Preserve vs R12 | Target revised (pp) | -10.000 [-14.251, -5.749] | 0.002838 | 0.04257 |

### Key `Unchanged recall (pp)` paired contrasts (`R12b-Preserve` vs `R11` and `R12`; family size `48`)

| Regime | Budget | R12b-Preserve − R11 [95% CI] | p (Holm) | R12b-Preserve − R12 [95% CI] | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| contested-fresh | 5x | +2.812 [-11.338, 16.963] | 0.610 (1) | +0.938 [-8.626, 10.501] | 0.799 (1) |
| contested-repeated-stale | 5x | +1.406 [-1.536, 4.349] | 0.255 (1) | +2.812 [-7.513, 13.138] | 0.492 (1) |
| persistent-single | 5x | +5.000 [-2.595, 12.595] | 0.142 (1) | **+7.969 [3.347, 12.591]** | **0.0087** (0.419) |
| persistent-answer | 5x | +1.406 [-6.089, 8.901] | 0.630 (1) | +0.156 [-7.180, 7.493] | 0.956 (1) |
| false-high-spoof-1pct | 5x | +1.406 [-8.614, 11.426] | 0.717 (1) | **+7.969 [3.347, 12.591]** | **0.0087** (0.419) |
| unsigned-genuine-20pct | 5x | +0.469 [-4.214, 5.151] | 0.795 (1) | -1.094 [-5.410, 3.223] | 0.521 (1) |
| contested-fresh | 10x | +7.031 [-4.889, 18.951] | 0.177 (1) | +11.094 [-5.446, 27.633] | 0.136 (1) |
| contested-repeated-stale | 10x | +2.031 [-1.157, 5.219] | 0.152 (1) | +6.094 [-2.402, 14.589] | 0.117 (1) |
| persistent-single | 10x | +1.250 [-3.432, 5.932] | 0.500 (1) | +4.688 [-1.253, 10.628] | 0.094 (1) |
| persistent-answer | 10x | -0.781 [-6.602, 5.039] | 0.728 (1) | +0.781 [-7.507, 9.069] | 0.807 (1) |
| false-high-spoof-1pct | 10x | -1.094 [-9.111, 6.923] | 0.724 (1) | +4.688 [-1.253, 10.628] | 0.094 (1) |
| unsigned-genuine-20pct | 10x | +0.156 [-5.839, 6.152] | 0.946 (1) | -1.094 [-11.487, 9.300] | 0.785 (1) |

## Findings, ablation, and honest negative results

1. **Causal stratified replay + unchanged KL anchoring eliminates `R12`'s `5x` unchanged-fact dip on point estimates, and improves `10x` stability too.**
   On these fresh seeds, `R12` again dipped below `R11` at `5x` in `contested-repeated-stale` (`-1.41 pp`), `persistent-single` (`-2.97 pp`), and `false-high-spoof-1pct` (`-6.56 pp`), and even dipped `-3.44` to `-5.78 pp` at `10x` in four regimes. `R12b-Preserve` stayed strictly above `R11` in all 6 regimes at `5x` (`+0.47` to `+5.00 pp`) and within `-1.09` to `+7.03 pp` of `R11` at `10x`.
2. **Ablation (`R12b-FloorOnly` vs `R12b-Preserve`): balanced-coverage stratified replay does the heavy lifting in precursor regimes, while `wake_kl + kl_weight = 2.0` carries a real tradeoff.**
   - `R12b-FloorOnly` (stratified `2/3` sleep floor + `1/1` wake floor + balanced queues, no `wake_kl`, default `kl_weight = 1.0`) recovered most of the `5x` dip in `persistent-single` / `false-high-spoof-1pct` (`87.81%`, `+7.03 pp` vs `R12`) and `contested-repeated-stale` (`85.47%`, `+3.91 pp` vs `R12`), reached `1.88%` `10x` obsolete rate in `persistent-single`/spoofed (`<= 2.0%`), and lifted `10x` unchanged recall vs `R12` (`+3.59 pp`, `[+0.19, +7.00]`, nominal `p = 0.043`). However, without `wake_kl`, `R12b-FloorOnly` dipped slightly below `R11` at `5x` in `contested-fresh` (`-1.88 pp`) and `unsigned-genuine-20pct` (`-0.94 pp`).
   - Adding `wake_kl + kl_weight = 2.0` (`R12b-Preserve`) lifted `contested-fresh` (`5x` unchanged `+4.69 pp`, `5x` revised `+5.63 pp` nominal `p = 0.041`, `10x` unchanged `+4.69 pp`, `10x` IFR `+0.148`) and `persistent-answer` (`10x` obsolete `0.94%` vs `2.81%`), but added `+1.88 pp` `10x` obsolete rate in `persistent-single`/spoofed (`3.75%` vs `1.88%`, nominal `p = 0.033`, Holm `0.915`) and pulled stripped target revised recall down.
3. **Honest negative 1 — `10x` obsolete-answer ceiling (`<= 2.0%`) missed in 3 of 5 clean/spoofed regimes.**
   While `R12b-Preserve` achieved `1.56%` (`contested-fresh`) and `0.94%` (`persistent-answer`), it landed at `2.81%` (`contested-repeated-stale`) and `3.75%` (`persistent-single`, `false-high-spoof-1pct`). Notably, `R12` itself had `3.12%` and `3.75%` in those same regimes on seeds `26501..26545`, indicating that `<= 2.0%` was tight for both `R12` and `R12b-Preserve` in slower-admission precursor regimes on these seeds.
4. **Honest negative 2 — Slower `5x` unlearning in precursor/stale regimes.**
   Because `wake_floor = 1/1` stops superseded replacements during `wake_focus` and `sleep_floor = 2/3` caps sleep replacements at `<= 1/3`, `R12b-Preserve` trades `5x` revision speed for `5x` unchanged preservation: in `5x` `contested-repeated-stale`, revised recall was `-23.44 pp` below `R12` (family Holm `p = 0.0112`) and obsolete rate was `+16.25 pp` higher (family Holm `p = 0.0397`). By `10x`, this lag vanishes completely (`R12b-Preserve` beats `R12` on `10x` revised recall in every regime and matches `R12` on `10x` obsolete rate).
5. **Honest negative 3 — Stronger KL anchoring hurts un-evicted stripped targets.**
   In `unsigned-genuine-20pct` at `10x`, `R12b-Preserve` achieved only `10.00%` stripped-target revised recall vs `R12`'s `20.00%` (`-10.00 pp`, `[-14.25, -5.75]`, survives `Target revised (pp)` family Holm `p = 0.0426`). Because unsigned admissions never trigger eviction (`gate.superseded`), `PreservationSleep` treats those 16 prompts as unsuperseded and anchors them to the old focus teacher logits with `kl_weight = 2.0` during both `sleep focus` and `wake_focus`, actively fighting the incoming unsigned updates.
6. **No IFR or throughput claim.**
   `R12b-Preserve` had higher mean IFR than both `R11` and `R12` in all 6 regimes at `5x` (`+0.016..+0.134` vs `R11`; `+0.025..+0.120` vs `R12`, nominal `p = 0.017` in `persistent-single`/spoofed) and higher than `R12` in 4 of 6 regimes at `10x`, but zero IFR contrasts survive per-family Holm (`0.81..1.0`). Throughput was matched across arms (`126.4`–`138.0 upd/s`, zero Holm survivors).

## Limitations

- Five held-out seeds (`df = 4`) yield wide pointwise 95% CIs on unchanged recall (`±3` to `±14 pp`), leaving all unchanged-recall contrasts underpowered after 48-contrast family Holm adjustment even when point effects are `+5` to `+11 pp`.
- Synthetic BPE prose benchmark (`dim = 96`, 192 focus prompts) on Host R WSL1 CPU; results do not directly generalize to larger language models or unstructured open-domain edits.
- Shared Host R CPU means absolute wall-clock `upd/s` includes host-load variance, though arms ran sequentially/balanced within the same pool.
- Like Wave 25, `obsolete %` measures top-1 old-answer generation on revised probes rather than full distribution erasure.

## Verification

- `git diff --binary e78bdc2d133dd02b4629525f9adf0b57634144b0..HEAD -- src/ test/` is **0 bytes** (`scripts/` is also **0 bytes**), and `git ls-files runs` is empty.
- Pre-freeze full Host R WSL1 compiled CPU `pytest` suite (`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` with verbatim gated compiler, MLX cache, and `TMPDIR`): **185 passed in 298.11s (0:04:58)**, exit 0 (`0` failures, `0` skips).
- Post-freeze full Host R WSL1 compiled CPU `pytest` suite (verbatim command, run after the held-out matrix): **185 passed in 247.61s (0:04:07)**, exit 0 (`0` failures, `0` skips).
- Tracked changes after freeze commit `e78bdc2d133dd02b4629525f9adf0b57634144b0`: only this report (`docs/w27-r12-5x-unchanged-preservation.md`).
