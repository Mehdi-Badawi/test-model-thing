# Wave 28 (`I#48` × `I#10`) Preregistration: Dilated/Landmark Causal SWA vs the Beyond-Window Recall Wall

Run id `R-W28-CLAUDE-I48-BEYOND-WINDOW-LANDMARK-SWA`. Built on `b6feacd` (Wave 26 report; all Wave 26 files unchanged). This file is committed inside the freeze commit, before the single held-out execution.

## Question

Wave 26 found that no arm exceeds `51.1%` recall at spans `48`/`80` beyond a dense `W = 24` window. Can a strictly causal, `O(T)` block that spends the **same** per-token budget (at most `24` attended causal taps, same heads/head-dim/params) but spreads the taps out to lag `>= 96` (`DilatedCausalSWABlock`, `dilated_swa`) beat the dense local window beyond `W`, and what does it cost in-window?

## Arms (5, parameter-matched, spread bound `<= 2%`; default config spread `0.68%`)

| Arm | Stack | TMT0 `spread` |
| --- | --- | ---: |
| `tmt0` | 4 × `tmt0` | 4 |
| `tmt0x3+swa` | 3 × `tmt0` + dense `swa` (`W=24`) | 4 |
| `tmt0_multiscalex3+swa` | same, multi-timescale | 96 |
| `tmt0x3+dilated_swa` | 3 × `tmt0` + `dilated_swa` (24 taps) | 4 |
| `tmt0_multiscalex3+dilated_swa` | same, multi-timescale | 96 |

A 6th `gdn`/`tmt1` + dilated arm is **not** included (the batched path supports only `tmt0` + the new block; `gdn` unrolls per token and would not fit the time budget).

Identical token/update budget (`800` updates, batch `8` assoc + `8` prose, spans `U[8,128]` with a `0.4` curriculum). Tokens/updates equality is asserted per seed.

## Block

Token `t` attends to `t - lag` for `lag` in a fixed sorted schedule (lag `0` = itself), `<= 24` taps, 2-tap causal key (`x_j`, `x_{j-1}`), learned per-tap bias, residual FFN: same parameters as `CausalSWABlock(W=24)`. The runtime cache holds the last `max_lag + 2` vectors but only the `24` gathered rows are projected/attended. Causality is by construction (non-negative lags) and unit-tested to exactly `0.0` future leakage (batched and step paths) plus an exact influence-set test (position `j` affects `t` only if `t - j` is a tap lag or a tap lag + 1).

## Dev calibration (seeds `11, 22, 33` only)

Selection rule, fixed before any dev run: among four 24-tap schedules, pick the one with the highest dev mean 4-choice recall over spans `{16, 48, 80, 128}` for `tmt0x3+dilated_swa`; tie-break (within 1 pp) on off-lattice mean recall. Candidates: `local12_stride8` (lags `0..11, 12, 20, ..., 100`), `local8_stride8` (`0..7, 8, 16, ..., 128`), `local17_stride16` (`0..16, 32, 48, ..., 128`), `geometric` (`0..7` + log-spaced `8 ... 128`).

Dev round 1 (800 updates, default hyperparameters, `tmt0x3+dilated_swa`; recall % at `16 / 48 / 80 / 128`, mean):

| Schedule | @16 | @48 | @80 | @128 | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `geometric` | 59.4 | 54.4 | 51.6 | 65.6 | **57.8** |
| `local12_stride8` | 56.5 | 55.7 | 52.1 | 56.0 | 55.1 |
| `local17_stride16` | 54.9 | 56.0 | 50.3 | 56.0 | 54.3 |
| `local8_stride8` | 50.0 | 54.9 | 53.6 | 58.3 | 54.2 |

Dev baselines (same hp): `tmt0` `28.6 / 27.6 / 29.9 / 25.3`; `tmt0x3+swa` `95.6 / 44.3 / 43.5 / 40.6`; `tmt0_multiscalex3+swa` `55.2 / 54.9 / 54.2 / 55.7`.

**Frozen schedule: `geometric`** = `0..7, 8, 10, 12, 14, 17, 20, 24, 29, 35, 42, 51, 61, 73, 88, 106, 128` (24 taps, max lag 128). It has a tap at lag `128` exactly but none at `16`, `48` or `80` (nearest `17`, `51`, `73`/`88`), so it is not lattice-aligned with the evaluated spans except `128`. No other hyperparameter was tuned. Dev runs used `runs/dev_r1_*.json` (gitignored).

## Held-out protocol

- Seeds `(27001, 27012, 27023, 27034, 27045)`: a word-boundary search of all git history (`git log --all -G`), all refs, and every worktree on disk found zero prior uses (hits were only digit runs inside float literals). Disjointness from Wave 25/26 and dev seeds is unit-tested.
- Single execution behind an `O_EXCL` lock `runs/held_out_w28_i48_beyond_window_dilated_swa.lock`; exact-cohort seed guard and "all arms" guard in code; output artifact must not pre-exist.
- Primary metrics (4-choice recall, chance `25%`): `@16` (in-window), `@48`, `@80`, `@128`, mean beyond (`@48/80/128`). Secondary: prose BPB, train/eval tok/s. Diagnostic: off-lattice spans `51 / 75 / 99`.
- Statistics: paired Student-*t* (`df = 4`, 95% CI), Holm-Bonferroni within each metric family over 6 comparisons: `dilated − dense` for each trunk (primary), `multiscale+dilated − tmt0x3+dilated`, `tmt0x3+dilated − tmt0`, `multiscale+swa − tmt0x3+swa`, `tmt0x3+swa − tmt0`. Each arm also against chance per span.
- Success criterion for "wall broken": `tmt0_multiscalex3+dilated_swa` beating `tmt0_multiscalex3+swa` on mean beyond-window recall with Holm `p < 0.05` and a mean beyond recall `> 55%`. In-window loss and nulls are reported either way.
