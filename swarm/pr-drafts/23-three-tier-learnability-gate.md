> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-learnability-gate` (extends PR Draft #16) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `1f253adf8281cb78f06fb087d21fd1033921e41c`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 2 Medium methodological/wording notes, 4 Low notes)

# PR Title: Add label-free learnability & recurrence wake gates and prior-balanced sleep replay to 3-tier memory

## Summary
- Upgrades the 3-tier wake-to-sleep pipeline (`bf0060e`, [PR Draft #16](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/16-three-tier-memory-bridge.md)) to reject random rare noise chatter during wake without oracle labels and rebalance sleep updates (`80` prior / `48` wake within the fixed `128`-step budget):
  - **100% Label-Free Wake Gating:** `wake_step` receives only `(current, observed_next_token, end)` and prefix; `learnability gain` and `recurrence + surprise` never access oracle partition labels or held-out tags.
  - **Rare Chatter Rejection (`0/48`):** Both new gates rejected **all `48` rare-chatter arrivals** on `dev` (`11, 22, 33`) and **`0` across all `6` independent held-out audit seeds (`44, 55, 66, 77, 88, 99`)**, improving fact promotion precision from `35.64%` (`raw`) to **`74.44%` / `80.95%`** (`91.1%` / `95.5%` on the `6` held-out seeds).
  - **Prior Retention Recovery (`80/48` Split):** Rebalancing fixed `128` slow sleep steps (`80` prior / `48` wake) raised raw-surprise prior retention from **`54.17% -> 93.75%`** (`93.75%` vs `56.25%` on the `6` held-out seeds).

## Diff Scope vs `experiments`
- Extends `feat/three-tier-memory-bridge` (`bf0060e`). `LICENSE.md` untouched (MIT). Generic CLI commands in `THREE-TIER-MEMORY.md`; zero secrets, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `128 passed in 25.71s` (independent CPU audit).
- **Dev (`11, 22, 33`) & Independent Held-Out 6-Seed Audit (`44, 55, 66, 77, 88, 99`, `36/36` outcome checks passed):**

| Wake Gate | Routine Write (Dev) | Rare Write (Dev / 6 Held-Out) | Fact Write (Dev) | Fact Precision (Dev / 6 Held-Out) | Live − Reset M (Dev / 6 Held-Out) |
|---|---:|---:|---:|---:|---:|
| Raw Surprise (`bf0060e`) | `29.86%` | `100.00%` | `53.12%` | `35.64%` | `+64.58 pp` |
| Learnability Gain (`80/48`) | `8.33%` | **`0.00%` / `0.00%`** | `32.29%` | `74.44%` / **`91.1%`** | `+58.33 ± 7.22 pp` / `+59.4 ± 8.6 pp` |
| Recurrence + Surprise (`80/48`) | **`5.56%`** | **`0.00%` / `0.00%`** | `35.42%` | **`80.95%` / `95.5%`** | — |

- **Honest Wake-Recall & Prior Trade-Off:** Tighter filtering reduced fact write rate (`53.12% -> 32.29–35.42%`) and final post-sleep wake recall (`54.17%` for learnability vs `58.33%` `CE Replay`); on held-out seeds `44–99`, learnability prior retention (`77.1%`) trailed `CE Replay` (`81.3%`) and `raw balanced` (`93.75%`) while beating `raw balanced` on wake recall (`74.0%` vs `51.0%`).

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Medium #1 — Active mechanism clarity)* On this benchmark stream, `wake_min_gain` (`0.75` nats) is non-binding; rare chatter (`!?~+` tokens at ~`26` nats NLL) is filtered cleanly by `wake_max_post_loss=2.0`, while recurrence filters rotating targets. State this mechanism clearly in docs/PR text.
2. *(Medium #2 — Held-out split scope)* Because `80/48` and gate thresholds were tuned on seeds `11, 22, 33`, keep any "matches CE Replay prior retention (`87.50%`)" comparison explicitly scoped to those tuning seeds and include the held-out `6`-seed validation numbers transparently.
3. *(Low #2)* Scrub the one remaining environment-alias label in the `THREE-TIER-MEMORY.md` Results prose before opening upstream.
