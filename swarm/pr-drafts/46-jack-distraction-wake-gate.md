> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-distraction-wake-gate` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/jack-distraction-sleep-eval` `187e001`)*
> - **Commit SHA:** `44f2c3ea8dc89669abf4461d9a500b6935a733a8` *(over `b7a36eafbf7e15659a0240c764b042123c124dba`)*
> - **Cross-Family Audit Verdict:** **APPROVED WITH RESERVATIONS** (`VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE-FINAL`, `claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High, `L1–L4` closed, `M1` partly closed, docs-only reservations `R-1..R-3`)

# PR Title: Gate distraction wake updates with frozen prompt surprisal and add exposure-matched control (`R7` / `R7_ungated_backfill`)

## Summary
- Adds `R7` (frozen prompt-surprisal wake gate, cutoff `~1.067` nats/token on seed `11`, admitting `720` revision arrivals and `0` of `2,160` chatter arrivals per `10x` seed) alongside an exposure-matched wake control `R7_ungated_backfill` that preserves every `R7` rehearsal exposure (`1,386` revision records and `1,494` focus replay records on seed `11`, `25,920` post-focus optimizer steps per seed) while restoring `R5`'s wake chatter via paired independent-trace gradient sums.
- Discloses seed-level vs cohort-mean IFR (`R5` `10x` dev IFR `0.24–0.44` per seed, syntax cohort means `0.2950` and `0.3213`; `R7` `10x` dev IFR `1.1030` original WSL1 vs `1.0921` Linux CPU / `1.0548` seed `11`) and pairs WSL1 vs Linux CPU variance disclosures directly in `docs/distraction-wake-gate-eval.md` and `src/tmt/commands.md`.
- Adds real-`Model` regression test `test_paired_wake_gradients_match_independent_model_runs` checking `0.0` maximum gradient deviation (`max_dev == 0.0`) against summed independent single-record model runs.

## Held-Out Matched-Syntax Highlights (`10x`, Seeds `44, 55`, Original WSL1 CPU)
| Syntax | Seeds | Arm | Unchanged % | Revised % | Seen chatter % | IFR | Stable NLL gain | Chatter NLL gap gain |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Matched syntax | `44, 55` | `R7` | `95.31` | `71.88` | `6.25` | `0.9200` | `0.0339` | `0.1193` |
| Matched syntax | `44, 55` | `R7_ungated_backfill` | `100.00` | `81.25` | `100.00` | `0.1801` | `0.0964` | `1.8125` |

## Cross-Platform & Optimizer Disclosures
- **Cross-platform numerical variance:** Independent Linux CPU re-evaluation reproduced routing decisions (`25,920` steps, `720` admitted revisions, `0` admitted chatter, `1,386`/`1,494` seed-11 rehearsal counts) while shifting recall (`R5` seed `44` unchanged `93.75%` WSL1 vs `78.12%` Linux, cohort `7.29 pp` spread, max control IFR diff `0.044`; control seen chatter `96.88–100.00%`).
- **Paired optimizer dynamics:** `R7_ungated_backfill` sums gradients of paired records into one AdamW step vs `R5`'s separate AdamW steps per wake token, matching wake chatter exposure count under different step dynamics.

## Diff Scope vs `187e001`
- `9` files changed (`+1,021` insertions, `-43` deletions): `docs/distraction-wake-gate-eval.md`, `src/tmt/cli/commands.py`, `src/tmt/cli/handlers.py`, `src/tmt/commands.md`, `src/tmt/model/model.py`, `src/tmt/runtime/distraction_benchmark.py`, `src/tmt/runtime/distraction_data.py`, `src/tmt/runtime/distraction_sleep.py`, `test/runtime/test_distraction_benchmark.py`.
- Zero tracked `runs/`, zero PII, local paths, or secrets.

## Verification
- **Full Pytest Suite:** `96 passed in 282.99s (0:04:42)` on independent VPS Linux CPU (`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider`).

## Remaining Docs-Only Audit Reservations (`R-1..R-3`)
1. **`R-1 / R-2` (Table completeness for Linux prose claims):** `docs/distraction-wake-gate-eval.md:45` includes Linux CPU rows only for `R7_ungated_backfill` without full Linux `R5`/`R7` rows or stable-NLL/chatter-gap columns; supporting `R5` seed-44 (`78.12%`) and `R7` IFR (`1.0921` / `1.0548`) figures appear in prose. Optional doc polish can append those columns/rows before upstreaming.
2. **`R-3` (Determinism scope):** `test_paired_wake_gradients_match_independent_model_runs` asserts `max_dev == 0.0` on deterministic CPU execution (as noted in the test comment).
