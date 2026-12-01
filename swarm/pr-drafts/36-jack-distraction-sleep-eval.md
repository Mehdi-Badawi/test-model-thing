> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-distraction-sleep-eval` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/jack-distraction-benchmark` `5930b57`)*
> - **Commit SHA:** `0050d2c4ac9c440080891998e0ef59f02a502bbc` *(remediated from `187e001`)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium / 5 Low)

# PR Title: Evaluate sleep KL, salience-gated consolidation, adversarial stress, and exposure-matched controls on distraction-benchmark

## Summary
- Evaluates wake-to-sleep KL consolidation (`R4`), surprisal-gated consolidation (`R5`), an adversarial familiar-chatter + novel-fact stress arm (`R5-Stress`), and a revision-exposure-matched control (`R5-Matched`) on the distraction benchmark across `0x..10x` distractor loads.
- Explicitly scopes the standard `R5` gate as a **familiar-prompt / entity-membership test** rather than general semantic importance filtering, and demonstrates that neither stress-arm adversarial gating nor exposure-matched controls solve general chatter rejection without follow-up wake/importance signals (explored further in `feat/jack-distraction-wake-gate` and `feat/jack-adversarial-importance-gate`).

## Diff Scope vs `feat/jack-distraction-benchmark` (`5930b57`)
- `6` files changed (`894` insertions, `62` deletions): `docs/distraction-sleep-eval.md`, `src/tmt/commands.md`, `src/tmt/runtime/distraction_benchmark.py`, `src/tmt/runtime/distraction_data.py`, `src/tmt/runtime/distraction_sleep.py`, `test/runtime/test_distraction_benchmark.py`.
- `LICENSE.md` identical to `origin/experiments`. Zero tracked files under `runs/`. Zero PII, email addresses, local paths, machine labels, or checkpoints. *(Note prior to PR submission: `docs/distraction-sleep-eval.md` includes non-PII CPU/OS/GCC toolchain fingerprints; strip them if zero host build details are preferred.)*

## Verification
- **Full Pytest Suite:** `89 passed in 312.22s` (`0:05:12`, independent CPU re-audit).
- **Closed Remediation Findings (`H1`, `M2`, `M3`, `L5`) & Spot-Checks:**
  - **Familiar-prompt scope & stress arm (`H1`):** Gate scores `prompt[1:]` (`context_surprisal`), confirming standard `72/72` bit-identical revision prompts and `0/216` chatter prompt matches pass by construction. In the stress arm (`3` seeds), `R5` admitted `6,071/6,071` familiar chatter and `0/409` novel fact; independent seed-11 `SleepConsolidation.plan` verification reproduced `2,029/2,029` familiar chatter, `0/131` novel fact (`form00` prompt surprisal `2.3712` vs `1.0669` cutoff), `1,031/74` wake exposures (`217` total novel wake exposures across 3 seeds, driving `6/6` novel fact accuracy), and `522` stress / `666` standard recent replays (`1,600` total chatter recent replays).
  - **Exposure-matched control (`M3`):** `R5-Matched` filters `ranked[:RECENT_REPLAYS]` by the gate (`521/525/547` = `531 +/- 14` revision records matching `R4` RNG draws), shifting `R4 -> R5-Matched` unchanged recall `87.50% -> 95.83%` (`+8.33 +/- 13.01` paired delta) and revised recall `52.08% -> 37.50%` (`-14.58 +/- 13.01`), explicitly showing no net carry-over once revision exposure is matched.
  - **Variance & CLI docs (`M2`, `L5`):** Discloses `3–20 pp` cross-build 10x CPU variance and registers `scripts/run_distraction_benchmark.py` options in `src/tmt/commands.md`.

## Low Audit Notes (Non-Blocking)
1. Stress novel-fact accuracy already scored `100 -> 100` at `0x` on seeds `22` and `33` (only seed `11` moved `0 -> 100`), so gate admission counts and NLL are the primary signal.
2. Stress "familiar chatter" reuses conflicting-value claims on board entities, deflating unchanged recall (`28–56%`) and shifting filtering ratios as disclosed in `src/tmt/commands.md`.
3. Seed-11 cutoff reproduced as `1.0669` vs `1.0670` rounding in doc; multi-seed `R5-Matched`/`R5-Stress` arithmetic reconciled without re-running full multi-hour training loops during re-audit.
