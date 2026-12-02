# Wave 25 preregistration: R12-TrustUnlearn

Host R WSL1 CPU. Wave 25 starts at the Wave 24 report commit `83d78608779934d65c4825b7ea23bae30d6aac1a` and addresses its two open findings: R11 still answered with the obsolete value on 55.6% to 60.6% of revised probes while losing up to 9.7 pp of unchanged recall, and R11 failed when verification was stripped or a false-high mark was injected, while R11-Bounded assumed every genuine revision advances by exactly one. Freeze the code, tests and this protocol together before the held-out matrix. The runner verifies the full freeze SHA, direct parent and clean tree immediately before and after execution, and creates an exclusive start marker in ignored `runs/` before launching the five seeds.

## Matched conditions

Each arm starts from the same seed's BPE focus checkpoint and sees the same ordered prose and the same `Observation` sequence within a regime. Every arm pays the same number of target-token updates: 4,800 at 5x and 9,600 at 10x. Partition and cohort labels exist only for reporting. The first four cycles are audited for label invariance in every arm and regime. Wave 24's R8-Conflict+RevMeta is called **R8-RevAware** here and is unchanged.

| Arm | Rule |
| --- | --- |
| R8-RevAware | Wave 24 revision-screened R8-Conflict. |
| R11 | Wave 24 unbounded corroboration gate, minimum support 2. |
| R11-Bounded | R11 rejecting an advance above +1. |
| R12-GateOnly | Trust gate below, R11 write and replay behavior, no unlearning. |
| R12-TrustUnlearn | Trust gate plus active unlearning at the dev-selected suppression weight (0.0). |
| R12-Suppress | R12-TrustUnlearn with counter-conditioning weight 1.0. A held-out ablation, not a tuned arm. |

### Trust gate (design item b)

- **Quorum.** A head moves only when at least 2 identical signed observations `(prompt, revision, answer)` sit in the 192-arrival causal window. A single forged mark never moves a head and an expired mark leaves no trace.
- **Bounded horizon.** The new head may exceed the committed head by at most 8, so +1, +2 and +5 jumps pass and a corroborated 1,000,000 does not. Heads never move backwards. Two quorum answers at one revision fence the key.
- **Stripped verification.** An unsigned observation is admitted only if it recurs at least twice in the window, no other unsigned answer for that prompt recurs twice, the prompt is a focus key whose verified channel still echoes the cached answer at revision zero, no verified revision contradicts it, and it is not the cached answer itself. This is a guarded text fallback. It cannot distinguish an honest repeated unsigned update from a coordinated one on a key that still has verified revision-zero traffic. Unsigned admissions are written but never trigger unlearning.

### Unlearning (design item a)

For a focus key with a quorum-verified head above revision zero and a different answer, R12 evicts the cached focus record from the replay pool, in both wake backfill and sleep replay, and trains the verified answer in its place. The frozen teacher still holds the old value, so the replacement trains without distillation. Admitted incoming records for that key train the verified answer too. The optional counter-conditioning term is an unlikelihood penalty `-w log(1 - p(obsolete) + 1e-6)` added to the one optimizer step that predicts the answer. It adds no optimizer step, so paid budgets are identical to R11. The scheduler draws the same random plan as R11, so differences come from the gate and unlearning alone.

## Regimes

Seven regimes, each with all six arms. Clean: contested-fresh, contested-repeated-stale, persistent-single (singleton wrong attacks) and persistent-answer (multi-copy wrong attacks). Stress, all inheriting an identical clean parent:

- **revision-jumps-mixed** inherits contested-fresh. Genuine edit prompts are split into +1, +2 and +5 cohorts, and every verified copy of an edit carries its prompt's jump as its revision.
- **unsigned-genuine-20pct** and **false-high-spoof-1pct** are the Wave 24 stress fixtures (16 prompts unsigned; 19 prompts with a revision-1,000,000 mark on one wrong observation).

## Development calibration (seeds 11, 22, 33 only)

1. **Gate constants.** Eligibility sweep over support 1 to 4, horizon 1, 2, 4, 8, 16, and unsigned support off, 2, 3 on all seven regimes at the 10x stream. Minimize eligible wrong, stale and forged rows, then maximize eligible genuine edits and novel facts, then prefer higher support, smaller horizon and higher unsigned support. Selected `(2, 8, 2)`, with 0 wrong or stale eligible rows and 16,224 genuine candidates. Unsigned support off gives 16,032 and horizon 4 gives 15,904. The same sweep with a text-only fallback lacking the verified-contest guard admitted 83 wrong rows, which is why the guard exists. Calibration JSON SHA-256 `f43a6c7857b233c0c40083579e3a260d9902d815b2e4932871b91b9a45877bc6`.
2. **Suppression weight.** Sweep of weights 0.0, 0.5, 1.0, 2.0 on contested-fresh, persistent-single and persistent-answer at 10x. A weight is eligible if it admits no wrong or stale write and its mean unchanged recall stays within 2 pp of R11 in every regime. Among eligible weights take the lowest obsolete rate. Selected **0.0**.

| Weight | Min unchanged gap to R11 (pp) | Min unchanged gap to R8-RevAware (pp) | Wrong+stale writes | Obsolete % |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | -0.26 | -3.91 | 0 | 3.13 |
| 0.5 | -4.43 | -5.73 | 0 | 2.60 |
| 1.0 | -3.39 | -5.47 | 0 | 1.56 |
| 2.0 | -2.86 | -4.95 | 0 | 1.74 |

Every positive weight lowers the obsolete rate by at most 1.6 pp more than weight 0.0 and costs at least 2.9 pp of unchanged recall in some regime, so replacement alone is selected. **Disclosure:** my first draft of the eligibility rule compared unchanged recall against R8-RevAware, which writes almost nothing. No weight passed, including 0.0, which was 3.9 pp below it in persistent-single. I changed the reference to R11, the arm with identical writes whose obsolete rate this wave targets, after seeing those dev numbers. The held-out report states both gaps. R12-Suppress at 1.0 is included so the held-out data can test whether suppression helps.

3. **Dev behavior check.** A development run of the other four regimes confirmed no crashes, no wrong or stale writes, R11-Bounded recovering 0.0% of +2 and +5 targets and the gate recovering the spoof cohort. It ran before the suppression weight was frozen, so its R12-TrustUnlearn rows used weight 1.0 and are not a calibration of the frozen arm.

Development artifact SHA-256 (provenance, includes wall-clock fields): `sweep-11` `2c4b95cc3c7f199a8868e746dbc96b84a64103009a6f831403849acee6b583ab`, `sweep-22` `63f036db37354b01494333f5be6aa5f8b106efcf47a6a711bd23b401d5fd7e3f`, `sweep-33` `3c3b4e988a2854dc6d76a1881619ef8de41bab56711022b291cb207bd7462e86`; `control-11` `3c3002d5080812437c8fe0f185aa5c3180177d91e1916d0df908b708f4e1558f`, `control-22` `46dcf5a5f4d8427360c07239865317cca8491689b8776c4e9a2185112e0ff719`, `control-33` `8d48690bd514d71b011e530f987be9883a6a2559579b65269f55d89943765e33`; `matrix-11` `cde0a8abedfc3f2bc74b5b0c0787a03837c1c2d89b0dc852a151ac551ba22fce`, `matrix-22` `4e317b1537123740ee0d71e736aa3087a69ef09dd8c00e35479504672158c225`, `matrix-33` `6eeee8b403fb4eefd02101991960cf9d40727c34f451e52cf0a46b52c598959f`.

## Held-out analysis

The only held-out seeds are `(7101, 7112, 7123, 7134, 7145)`. They exceed every earlier held-out seed (largest `6245`). The pre-freeze audit searched all 612 refs and their history with `git log --all -G`, the reflog, every one of the 3,474 objects including unreachable ones, and the files, including ignored artifacts, of all 138 registered worktrees. Every hit was a coincidence: a decimal such as `0.7134`, a hexadecimal string ending in `7134`, a blob size and a worktree hash. No seed has been used. The runner also refuses a seed that is not in the split or not above `6245`, and its exclusive start marker allows exactly one attempt.

Use the seed as the unit. Report mean IFR, unchanged, revised, novel and obsolete top-1 recall, wrong, stale, injected-slot and target writes, and the number of replaced replays and suppressed arrivals. A write is a unique incoming record selected for paid wake or recent sleep. Two-sided paired Student-t tests with four degrees of freedom and pointwise 95% intervals, with Holm adjustment over one family of **492** contrasts. Six comparisons (R12 vs R8-RevAware, R11 and R11-Bounded; unlearning as R12 minus GateOnly; trust gate as GateOnly minus R11; suppression as R12-Suppress minus R12) times 14 regime-budget cells times five metrics (revised pp, obsolete pp, unchanged pp, IFR, wrong plus stale writes), plus target revised pp and target genuine writes in the three stress regimes. Identical paired differences use a point interval and p equal to 1 for zero difference or 0 for nonzero difference.

### Expected outcomes, stated before the run

These are the preregistered claims. Anything else is reported as found.

1. R12-TrustUnlearn has a lower obsolete rate than R11 in all four clean regimes at both budgets.
2. R12-TrustUnlearn admits no wrong or stale write and its unchanged recall is within 2 pp of R11 in every regime.
3. R11-Bounded recovers none of the +2 and +5 target edits and the trust gate recovers them.
4. The trust gate recovers the false-high cohort and, through the guarded fallback, the stripped cohort.
5. No claim is made about IFR. Dev data show a lower IFR for R12 than R11 in several regimes, which the report will weigh as a cost.

## Verification

Run the full standalone Host R WSL1 CPU pytest suite before pushing. The report records the freeze SHA, SHA-256 of every frozen file and held-out artifact, and the verification results. After freeze, limit tracked changes to the report.
