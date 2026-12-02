# Wave 27 preregistration: R12b unchanged-fact preservation (`R-W27-NEON-R12-5X-UNCHANGED-PRESERVATION`)

Host R WSL1 CPU. Wave 27 starts directly from the Wave 25 report commit `2cd7c4ba452caa9dd575b81019e60971fee413aa` and targets Wave 25's primary honest negative: at `5x` exposure (4,800 paid updates), `R12-TrustUnlearn` (`suppress_weight = 0.0`, uniform replay replacement) lost `-5.94 pp` (`contested-repeated-stale`), `-10.16 pp` (`persistent-single`), and `-14.38 pp` (`false-high-spoof-1pct`) on unchanged-fact recall relative to `R11`, missing the `<= 2 pp` preservation expectation while Wave 25's dev calibration only checked the `10x` checkpoint.

## Root-cause diagnosis from Wave 25 `R12`

Inspection of `src/tmt/runtime/distraction_trust.py` and `src/tmt/runtime/distraction_sleep.py` identified four interacting causes of `R12`'s `5x` unchanged-fact dip:

1. **Replay-pool dilution & loss of teacher-KL slots:** `TrustSleep` samples both `sleep focus` and `wake_focus` uniformly across all 192 focus entries. As `gate.superseded` grows toward 64 prompts (33% of `self.focus`), up to one-third of KL-anchored sleep replays are replaced by un-distilled CE updates on newly revised answers.
2. **Coupon-collector starvation at `5x`:** Under i.i.d. per-cycle sampling from 192 records, `R12` draws ~167 unchanged sleep KL replays across 128 unchanged facts in `0..5x`, leaving ~27% (`e^{-167/128}`) of unchanged facts with **zero** KL-anchored sleep replays during the dense revision wave (cycles 12..40 of `persistent-single` and `contested-repeated-stale`).
3. **Un-anchored `wake_focus` backfill:** In precursor / lower-admission regimes (`persistent-single`, `contested-repeated-stale`, `false-high-spoof-1pct`), `wake_focus` fires 112 times in `0..5x` (vs 80 in `contested-fresh`), but `TrustSleep.replay_wake` trains unsuperseded focus entries with plain CE (`teacher_log_probs = None`) instead of using the already-cached frozen `FocusTeacher` targets.
4. **Spoofed-regime baseline asymmetry:** Under `false-high-spoof-1pct`, `R11` drops 190 genuine edits (turning them into extra focus replays), so even `R12-GateOnly` already starts `-4.2 pp` below `R11` at `5x` before unlearning removes another `-10.2 pp`.

## Matched conditions and budgets

Every arm starts from the same seed's BPE focus checkpoint (`BaseSettings(dim=96, warmup_epochs=12, focus_epochs=12, lr=0.0015)`), observes the exact same ordered prose and `Observation` sequence within each regime, and pays the exact same optimizer-step and target-token budget: **4,800** updates at `5x` (2,400 wake + 2,400 sleep) and **9,600** updates at `10x` (4,800 wake + 4,800 sleep). Every arm holds the identical 192-record focus replay pool (`replay_pool_bytes` strictly equal across arms) and the identical `FocusTeacher` cache. Partition and cohort labels are audit-only; the first 4 cycles are audited for exact partition-label permutation invariance (`0.0` leakage) in every regime and arm.

| Arm | Rule |
| --- | --- |
| `R11` | Wave 24/25 unbounded corroboration gate (`minimum_support = 2`), no unlearning. |
| `R12` | Wave 25 `R12-TrustUnlearn` (`minimum_support = 2`, `max_jump = 8`, `unsigned_support = 2`, `suppress_weight = 0.0`), uniform replay replacement. |
| `R12b-FloorOnly` | Ablation: `R12` trust gate + causal balanced-coverage stratified replay at the dev-selected `sleep_floor` and `wake_floor = 1/1`, with default `wake_kl = False` and `kl_weight = 1.0`. |
| `R12b-Preserve` | Full Wave 27 mechanism: `R12` trust gate + causal balanced-coverage stratified replay (`sleep_floor`, `wake_floor = 1/1`) + unchanged teacher-KL anchoring on both `sleep focus` and `wake_focus` at the dev-selected `(sleep_floor, kl_weight)`. |

### `R12b-Preserve` mechanism (`PreservationSleep`)

- **Trust gate unchanged:** Reuses Wave 25 `TrustGate(minimum_support=2, max_jump=8, unsigned_support=2)` verbatim, guaranteeing `0` wrong/stale writes and `100%` genuine write handling across clean, spoofed, and stripped regimes. Unsigned admissions continue to be written without triggering eviction.
- **Causal stratified unchanged replay floor + balanced coverage:** Causally splits `self.focus` using `self.gate.superseded` into unsuperseded (`U_t`) and superseded (`S_t`) indices. `wake_focus` enforces `wake_floor = 1/1` (100% unsuperseded). `sleep focus` guarantees at least `ceil(sleep_floor * k)` unsuperseded entries per cycle (`floor_violations == 0`). Both pools are drawn via causal shuffled-epoch queues (`unsup_queue`, `sup_queue`, indices `0..191` only; zero extra records; serialized queue state strictly capped at `<= 2048` bytes). Dedicated RNG keeps `plan.wake` and `plan.recent` bit-for-bit identical to `R12`.
- **Unchanged logit/KL anchor:** Applies teacher KL distillation with strength `kl_weight` on all unsuperseded replays in both `sleep focus` and `wake_focus` using the already-cached `FocusTeacher.replay_targets(focus)` (zero extra parameters, zero extra optimizer steps). Replaced superseded replays train with plain CE (`suppress_weight = 0.0`, `teacher_log_probs = None`).

## Regimes

Six BPE prose regimes covering clean, spoofed, and stripped settings at `5x` and `10x`:

- **Clean (4):** `contested-fresh`, `contested-repeated-stale`, `persistent-single`, `persistent-answer`.
- **Spoofed (1):** `false-high-spoof-1pct` (19 target prompts injected with a single revision-1,000,000 forged wrong observation).
- **Stripped (1):** `unsigned-genuine-20pct` (16 target prompts with verification metadata stripped to `None`).

## Strict development calibration (seeds `11, 22, 33` only)

Candidate grid: `(sleep_floor, kl_weight) ∈ {(1/2, 2.0), (1/2, 3.0), (2/3, 1.0), (2/3, 2.0), (2/3, 3.0)}` (all with `wake_floor = 1/1`, `wake_kl = True`, `balanced = True`), evaluated on dev seeds `(11, 22, 33)` across `contested-fresh`, `contested-repeated-stale`, `persistent-single`, and `false-high-spoof-1pct` at both `5x` and `10x`.

### Preregistered selection rule (`select_preservation`)

- **Tier 1 (primary criteria):**
  1. `0` wrong or stale pooled writes across all calibration regimes and both budgets (`5x`, `10x`).
  2. `0` genuine edit/novel write shortfall relative to `R12` (`100%` genuine write handling).
  3. Worst-case (minimum across calibration regimes) mean unchanged-recall delta vs `R11` is `>= -2.0 pp` at **both** `5x` and `10x`.
  4. Mean `10x` obsolete-answer rate across calibration regimes is `<= 2.0%`.
  Among Tier-1 eligible candidates, select by lowest `(mean_10x_obsolete_pp, mean_5x_obsolete_pp, -min_5x_unchanged_gap_to_r11_pp, kl_weight)`.
- **Tier 2 (fallback if Tier 1 is empty):** Meet conditions 1–3 (`0` bad writes, `100%` genuine writes, `<= 2.0 pp` unchanged dip at `5x` and `10x`), then select lowest `(mean_10x_obsolete_pp, mean_5x_obsolete_pp, -min_5x_unchanged_gap_to_r11_pp, kl_weight)`.

### Dev calibration results (seeds `11, 22, 33`)

Every candidate achieved `0` wrong or stale pooled writes, `0` genuine edit/novel write shortfall vs `R12`, `0` replay floor violations, matched `replay_pool_bytes` (`6,332` / `6,325` / `6,323` bytes on seeds `11` / `22` / `33`), and `max_preservation_state_bytes <= 903` bytes (vs `2,048` cap).

| Candidate (`sleep_floor : kl_weight`) | Min 5x Δ Unch vs R11 (pp) | Min 10x Δ Unch vs R11 (pp) | Mean 5x Obsolete % | Mean 10x Obsolete % | Max 10x Obsolete % | Mean 10x Revised % | Wrong+Stale | Tier 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1/2 : 2.0` | -3.39 | -4.43 | 21.74 | 1.30 | 2.08 | 89.97 | 0 | No |
| `1/2 : 3.0` | -7.03 | -0.52 | 23.18 | 1.82 | 2.60 | 90.76 | 0 | No |
| `2/3 : 1.0` | -2.08 | +1.82 | 31.12 | 2.21 | 2.60 | 93.10 | 0 | No |
| **`2/3 : 2.0` (selected)** | **+0.52** | **+2.08** | **31.90** | **1.82** | **3.13** | **93.23** | **0** | **Yes** |
| `2/3 : 3.0` | +0.26 | +2.08 | 31.51 | 2.21 | 3.13 | 91.41 | 0 | No (Tier 2) |

Per-regime dev baseline vs selected `R12b-Preserve` (`sleep_floor = 2/3`, `wake_floor = 1/1`, `kl_weight = 2.0`, `wake_kl = True`, `balanced = True`):

| Regime | 5x Unch R11 / R12 / R12b (%) | 10x Unch R11 / R12 / R12b (%) | 10x Obsolete R11 / R12 / R12b (%) | 10x Revised R11 / R12 / R12b (%) |
| --- | ---: | ---: | ---: | ---: |
| `contested-fresh` | 95.05 / 90.63 / **96.61** | 96.61 / 96.35 / **98.70** | 51.04 / 3.65 / **1.04** | 38.02 / 88.54 / **96.35** |
| `contested-repeated-stale` | 91.93 / 80.99 / **92.45** | 87.50 / 94.79 / **96.88** | 50.00 / 3.13 / **3.13** | 29.69 / 90.63 / **88.02** |
| `persistent-single` | 84.90 / 76.82 / **91.41** | 95.31 / 95.05 / **100.00** | 55.21 / 3.13 / **1.56** | 32.81 / 89.06 / **94.27** |
| `false-high-spoof-1pct` | 86.46 / 76.82 / **91.41** | 94.27 / 95.05 / **100.00** | 65.63 / 3.13 / **1.56** | 22.92 / 89.06 / **94.27** |

**Frozen constants (unique Tier-1 winner, verified via `scripts/run_w27_r12_preservation.py select --check-frozen`):** `FROZEN_SLEEP_FLOOR = (2, 3)`, `FROZEN_WAKE_FLOOR = (1, 1)`, `FROZEN_KL_WEIGHT = 2.0`, `FROZEN_WAKE_KL = True`, `FROZEN_BALANCED = True`.

Development artifact SHA-256 (provenance, in ignored `runs/w27-dev-sweep-merged/`):
- `af8faf4190ee8c28b95bd93855c1ee74cb0c6fb7f4669dadc9bfe5e958f6a1d4`  `dev-sweep-11.json`
- `d4ab6feb4cbb016d6f7786ef28ff501964935a5cab55553689f3ba40f071e8d7`  `dev-sweep-22.json`
- `249829ee4015241283a16040b637f107a10d0ce30433e171940422972b48490c`  `dev-sweep-33.json`

## Held-out protocol and primary success criteria

- **Fresh held-out seeds:** `(26501, 26512, 26523, 26534, 26545)` — strictly greater than Wave 25's max seed `7145`, confirmed `0` prior experimental uses across all refs via `git log --all --oneline -G "\b(26501|26512|26523|26534|26545)\b" -- src/ test/ scripts/ docs/` and `git grep` on the worktree.
- **Single-run `O_EXCL` lock:** `scripts/run_w27_r12_preservation.py held-out --freeze-commit <40-hex-sha>` atomically creates `runs/held_out_w27_r12_preservation.lock` (`O_CREAT | O_EXCL`), verifies the exact freeze SHA, direct parent (`2cd7c4ba452caa9dd575b81019e60971fee413aa`), and clean working tree before and after execution.
- **Statistical analysis:** Seed-level paired Student-t tests (`df = 4`) with pointwise 95% confidence intervals and **Holm-Bonferroni correction strictly within each metric family**:
  1. `Unchanged recall (pp)`
  2. `Revised recall (pp)`
  3. `Obsolete-answer rate (pp)`
  4. `IFR`
  5. `Wrong + stale pooled writes`
  6. `Throughput (updates/s)`
  7. `Target revised (pp)` (spoofed and stripped regimes)
  8. `Target genuine writes` (spoofed and stripped regimes)
- **Primary held-out success criteria (stated before held-out execution):**
  1. `R12b-Preserve` bounds the `5x` unchanged-recall dip vs `R11` to `<= 2.0 pp` (mean paired delta `>= -2.0 pp`) across all clean, spoofed, and stripped regimes.
  2. `R12b-Preserve` holds `10x` obsolete-answer rate `<= 2.0%` across all clean and spoofed regimes (and reduces obsolete answers substantially vs `R11` at `5x` and in stripped).
  3. `R12b-Preserve` achieves `0` pooled wrong/stale writes and `100%` genuine write handling (including spoofed and stripped target cohorts).
  4. All invariants hold: matched update/token budget, matched `replay_pool_bytes`, `max_preservation_state_bytes <= 2048`, `floor_violations == 0`, exact `0.0` label-permutation invariance.
