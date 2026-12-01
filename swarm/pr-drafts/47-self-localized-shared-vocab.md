> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/self-localized-shared-vocab` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/self-localized-titans-sleep` `47083fa`)*
> - **Commit SHA:** `e24bd33bef666e14c54c812254a725bb45e5b972` *(freeze commit `76a63430efc4dedbc86f8e816df20af5b89043e8` strictly precedes docs-only diff `+152` lines in `docs/self-localized-shared-vocab.md`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-HARD-SELF-LOCALIZED`, `claudeAgent/claude-sonnet-5-5`, all `M-1..M-3` & `L-1..L-8` closed in docs; zero Crit/High)

# PR Title: Add shared-vocabulary variable-count adaptive self-localized Tier-2 -> Tier-3 Meta-Titans sleep

## Summary
- Removes two key simplifications from `feat/self-localized-titans-sleep` (`47083fa`):
  1. **Shared vocabulary:** evaluation entity tokens are matched to nonzero pretraining query DF (`1.786%`), closing `M1`'s `DF = 0` structural separation on pretraining queries.
  2. **Variable fact counts & held-out disjoint pools:** nightly fact counts vary (`8/12/16/20`, shuffled) with disjoint dev `(11..33)` vs held-out `(44..88)` entity IDs and wrappers, selecting an adaptive score multiplier (`x 0.75` dev winner) for label-free Tier-2 -> Tier-3 parameter scoping.
- On held-out seeds `(44..88)`, **`Adaptive (x 0.75 dev winner)`** achieved **`97.56%` precision / `95.94%` recall / `96.48%` F1** and **`0.087` peak prior drift** (vs `Fixed top-16`: `80.78% / 94.53% / 84.85% / 0.384`, `DF threshold`: `33.33% / 100.00% / 50.00% / 0.308`, and `Unlocalized`: `62.617` peak prior drift).

## Held-Out Results (`seeds=[44, 55, 66, 77, 88]`)
| Held-Out (`44..88`) Arm | Precision (%) | Recall (%) | F1 (%) | Peak Prior Drift | Disjoint N4 (%) | Shared N4 (%) | S3 Rev / Obs (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Adaptive (x 0.75 dev winner)`** | **`97.56`** | **`95.94`** | **`96.48`** | **`0.087`** | `33.84` | `34.07` | `31.25 / 30.00` |
| `Fixed top-16` | `80.78` | `94.53` | `84.85` | `0.384` | — | — | — |
| `DF threshold` | `33.33` | `100.00` | `50.00` | `0.308` | — | — | — |
| `Unlocalized` | — | — | — | `62.617` | — | — | — |
| `Oracle` (skyline) | — | — | `100.00` | `0.000` | `33.30` | `33.69` | `31.88 / 28.75` |

## Disclosures Closed in Docs Remediation (`e24bd33`, `M-1..M-3`, `L-1..L8`)
1. **Context+query DF asymmetry (`M-1`):** DF matching covers pretraining queries (`1.786%`), while support-side entity context DF remains unmatched (`~7.14%` deduplicated; `~8.9%` summed context+query exposure vs `1.8%` for wrappers). *(Addressed in follow-up Wave 16 sprint `feat/self-localized-any-position`.)*
2. **N4 & S3 near chance floor (`M-2`):** Held-out N4 (`33–34%`, SD `~10 pp`, vs dev Seed 11 `97.8%` disjoint / `95.7%` shared) sits near the `25%` 4-choice floor, and the `S3` obsolete-recall shift (`25% -> 30%`) sits within noise (`SE = 6.06 pp`).
3. **Constant `1/3` prior & comparator gap (`M-3`, `L-2`):** Discloses the constant `1/3` entity composition prior, lack of a `top-1/3` energy comparator, and that `x 0.75` sits at the lower tested grid edge.
4. **Positional & guard scope (`L-1..L8`):** Discloses ordered wrapper-pair pool sharing between Wake/pretraining, fixed last-token entity position (position invariance untested here -> `feat/self-localized-any-position`), non-discriminative `DF threshold` baseline, `Session.facts` (vs `Session.groups`) guard-test scope, `src/tmt/commands.md` follow-up entry gap (`titans-shared-vocab`), and dev/Seed-11 breakdown.

## Verification & Hygiene
- **Full Pytest Suite:** `134 passed in 193.20s` (VPS Linux CPU, final re-audit `VPS-REAUDIT-CLAUDE-HARD-SELF-LOCALIZED`).
- **Post-Freeze Scope:** `git diff --stat 76a63430efc4dedbc86f8e816df20af5b89043e8..e24bd33bef666e14c54c812254a725bb45e5b972` touches ONLY `docs/self-localized-shared-vocab.md` (`+152` lines).
- **Hygiene:** Zero tracked `runs/`, zero hardcoded local paths, secrets, or PII.
