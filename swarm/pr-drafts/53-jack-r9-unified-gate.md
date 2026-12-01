> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-r9-unified-gate` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/jack-adversarial-importance-gate` `14bfdaa`)*
> - **Commit SHA:** `d94786310c766c6c8ae4639e9a54583ce634604a` *(pushed on `origin`; freeze commit `28608802350b44e98ed7b66fe301fe03047ad2d4` strictly precedes docs-only post-freeze diff `+165/-28` in `docs/distraction-unified-eval.md`)*
> - **Cross-Family Audit Verdict:** **APPROVED WITH RESERVATIONS** (`R-REAUDIT-CLAUDE-R9-UNIFIED-GATE`, `claudeAgent/claude-sonnet-5-5`, `0` blocking findings — *"Nothing I found needs a code or doc fix before merge"*; ALL `H1`, `M1–M3`, `L1–L4` closed)

# PR Title: Add label-free R9 unified gate (`prefix_threshold_nats`), first-token equivalence baseline, and same-wrapper chatter stress

## Summary
- Evaluates `R9` (`UnifiedSleep` using `prefix_threshold_nats` + `RecurrenceGate` / `PairRecurrence`, pin-tested for exact compatibility with `14bfdaa` via a live `git archive` golden recurrence trace) across `Standard`, `Hard Adversarial`, `Mixed`, and `Consistent Same-Wrapper Stress`.
- **Crucial Scientific Finding Closing `H1`:** An explicit trivial **`FirstToken` rule + pair recurrence** matched `R9` **identically on every held-out run** (`100%` Standard `10x`, `100%` Mixed distinct-wrapper cohort vs `38.77% / 44.12%` when `prefix-off`). When chatter shares the focus wrapper under **`Consistent Same-Wrapper Stress (10x)`**, `R9`, `FirstToken`, and `prefix-off` ALL fell to **`38.77%` chatter rejection** and reproduced every fixed same-wrapper chatter answer on probes.
- **Hard Adversarial Tradeoff:** `R9` raised Hard revision recall to **`91.67%` (`5x`) & `100.00%` (`10x`)** (vs `R8` `29.17% / 66.67%`), while Hard IFR fell (`5x`: `0.7938` vs `R8` `0.9340` with seed 66 `55%` vs `95%`; `10x`: **`0.7610`** vs `R8` `0.9689`) — per-seed decomposition (`IFR = exp(stable - penalty)`) confirms `10x` stable-answer NLL improved on all 3 seeds (`+0.0085` mean) while larger chatter-NLL-gap penalties (`0.2686` / `0.4501`) outweighed that gain on every seed. *(Motivates Wave 16 wrapper-agnostic content gate `feat/jack-r10-content-gate`.)*

## Held-Out Verification Tables (`10x`, Seeds `44, 55, 66`)
| Held-Out Chatter Rejection (`10x`) | `R9` | `First-Token Rule` | `Prefix Off` |
|---|---:|---:|---:|
| Standard | `100%` | `100%` | `38.77%` |
| Mixed (distinct-wrapper cohort) | `100%` | `100%` | `44.12%` |
| Consistent same-wrapper stress | `38.77%` | `38.77%` | `38.77%` |

| Hard Held-Out | `R7` Rev Recall | `R8` Rev Recall | `R9` Rev Recall | `R8` IFR | `R9` IFR |
|---|---:|---:|---:|---:|---:|
| `5x` | `50.00%` | `29.17%` | **`91.67%`** | `0.9340` | `0.7938` *(seed 66 `55%` vs `95%`)* |
| `10x` | `54.17%` | `66.67%` | **`100.00%`** | `0.9689` | **`0.7610`** *(exp `0.0085` - penalty)* |

## Diff Scope & Verification
- **Diff vs `14bfdaa`:** `7` files changed (`+643` insertions, `-47` deletions): `docs/distraction-unified-eval.md`, `src/tmt/cli/{commands,handlers}.py`, `src/tmt/runtime/distraction_{benchmark,data,gate}.py`, `test/runtime/test_distraction_unified.py`.
- **Full Pytest Suite:** `105 passed in 192.35s` (Host R WSL1, final Claude re-audit; author run `289.79s`).
- **Golden Recurrence & Hygiene:** Independent `git archive 14bfdaa` check verified `[F,F,T,F,T,F,T,T,T,T]` admissions and identical state snapshots against `test_recurrence_gate_golden_trace_from_14bfdaa`. Zero tracked `runs/`, zero PII, local paths, or secrets.

## Non-Blocking Audit Reservations
- `31` SHA-256 hashes (`16` original + `15` remediation) reference untracked raw JSONs (`runs/` gitignored) and could not be hashed externally; seeds `44/55/66` were shared across the original and remediation evaluations; minor copy edits noted in `docs/distraction-unified-eval.md:7,121,218` (`10x` stable-NLL qualifier, phrasing of "both evaluations" and slightly over half penalty share).
