> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w50-d41-i48-d52-allcolon-convergence-slots` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `f1c5a0e0aa4d9e48af635df16a93680313e90bd2` *(freeze `0c41d0d181dee1ee1cad745e8a226444695b118a`, based on `origin/mehdi/research-showcase` @ `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`; `6` Wave 50 files added, `0`-byte freeze diff on all `5` frozen files, `1`-file docs-only diff `+5/-1` vs `582023d21bfa4de62abeb27d258a24ceb902c5a0`; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 3 Low`, `9.5/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W50-D41-I48-D52-ALLCOLON-CONVERGENCE-SLOTS`, `mcp:8af3ff65-08f0-4e87-a8a9-a6d51327d056`, `claudeAgent/claude-sonnet-5-5`, **`2535 passed in 757.46s (0:12:37)`** natively on Linux VPS CPU, plus `188 passed` under BOTH `umask 0077` `27.32s` & `umask 0022` `26.74s` VPS)

# PR Title: `D#41 × I#48 × D#52`: All-Colon Convergence & `8`-vs-`16`-Slot Hadamard Soft-KV (`Ortho S16 79.85%` / `0/8` Collapses vs `Hard S8 27.21%` `+52.64 pp`, `Holm p = 0.0194`, `Ortho S8 72.82%` `+45.61 pp`, `n = 8`)

## Summary & Held-Out Results (`(9931001, 9931012, 9931023, 9931034, 9931045, 9931056, 9931067, 9931078)`, `n = 8`, `df = 7`, `2,162.80 s`)
Wave 50 (`feat/w50-d41-i48-d52-allcolon-convergence-slots`) evaluates raw-byte convergence and `8`-vs-`16`-slot Hadamard Soft-KV capacity across `6` arms (`1,125` updates per cell, `3` workers at `nice 10`, Host R WSL1 Python `3.14.4` / MLX `0.32.5` CPU) when all `12` write operations per episode share the identical `:` syntax (removing the `:` vs `;` delimiter cue), paired with `3,363` scored held-out prose transitions (`10` training docs / `2` held-out scoring docs with `1` overlapping record excluded, training-only unigram **`4.849528671 BPB`**, bigram **`4.084264981 BPB`**):
1. **Both Orthogonal Hadamard Soft-KV Arms Passed All Joint Recall & Prose Criteria:** **`Ortho S16`** (`79.85% ± 18.90%` beyond-window recall, `0/8` collapses `< 40%`, range `48.18%–100.00%`) beat `Hard S8` (`27.21%`, `8/8` collapses) by **`+52.64 pp`** (`Holm p = 0.01944822`) and `Pure GDN` (`25.49%`, `8/8`) by **`+54.36 pp`** (`Holm p = 0.00591988`), while **`Ortho S8`** (`72.82% ± 21.60%`, `1/8` collapses) beat `Hard S8` by **`+45.61 pp`** (`Holm p = 0.04901890`) and `Pure GDN` by **`+47.33 pp`** (`Holm p = 0.03092544`).
2. **Overwrite Selectivity & Prose Modeling (`3,363` Scored Bytes):** Both `Ortho S16` (`81.10%` latest-4 vs `8.64%` stale-4, `-15.72 pp` stale reduction vs `Hard S8` `Holm p = 0.00466546`; `86.91%` latest-2) and `Ortho S8` (`74.17%` latest-4 vs `10.30%` stale-4, `Holm p = 0.04752470`) cleanly suppressed stale writes while beating both `Hard S8` (`3.595593 BPB`) and `Global` (`3.650740 BPB`) on held-out prose (`Ortho S8` `3.541546 BPB` `-0.054047 BPB` vs `Hard S8` `Holm p = 0.01131777`; `Ortho S16` `3.551667 BPB`). Both `Ortho` arms also beat supervised `Sup S8` (`38.83%`, `5/8` collapses) by `+41.02 pp` (`Holm p = 0.04901890`) and `+33.98 pp` (`Holm p = 0.04991869`).
3. **Capacity Contrast (`Ortho S16 - Ortho S8`):** `Ortho S16` averaged `+7.03 pp` beyond-window recall (`-0/8` vs `1/8` collapses), though the paired contrast was non-significant (`+7.0312 pp`, `[-7.2618, +21.3243]`, `raw p = 0.282846141`, `Holm p = 1`) and co-varies slot count (`8` vs `16`) with orthogonal routing geometry (`1,536` vs `768` KV bytes).

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,363` Scored Bytes)
| Arm | Params (BB / Total) | `16 B` | `48 B` | `80 B` | `128 B` | Beyond (`Mean ± SD`) | Collapses | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Bigram Gain`) | Tok/s | KV / Rec B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pure GDN` | `2,572 / 15,213` | `25.88%` | `26.07%` | `25.10%` | `25.29%` | `25.49% ± 0.82%` | `8/8 (100.0%)` | `25.73%` | `25.05%` | `49.17%` | **`3.466170`** (`+0.618095`) | `387.6` | `0 / 384 B` |
| `Global` | `2,545 / 15,186` | `54.00%` | `52.83%` | `53.81%` | `50.98%` | `52.54% ± 29.54%` | `4/8 (50.0%)` | `46.68%` | `26.37%` | `60.40%` | `3.650740` (`+0.433525`) | `439.4` | `20,580 / 288 B` |
| `Hard S8` | `2,594 / 15,235` | `26.66%` | `26.76%` | `27.64%` | `27.25%` | `27.21% ± 3.87%` | `8/8 (100.0%)` | `27.20%` | `24.37%` | `51.46%` | `3.595593` (`+0.488672`) | `227.4` | `888 / 240 B` |
| `Ortho S8` | `2,595 / 15,236` | `76.66%` | `75.49%` | `70.70%` | `72.27%` | `72.82% ± 21.60%` | `1/8 (12.5%)` | `74.17%` | `10.30%` | `82.67%` | `3.541546` (`+0.542719`) | `298.2` | `768 / 240 B` |
| `Ortho S16` | `2,595 / 15,236` | **`88.09%`** | **`84.47%`** | **`79.79%`** | **`75.29%`** | **`79.85% ± 18.90%`** | **`0/8 (0.0%)`** | **`81.10%`** | **`8.64%`** | **`86.91%`** | `3.551667` (`+0.532598`) | `321.5` | `1,536 / 240 B` |
| `Sup S8` | `2,594 / 15,235` | `43.75%` | `41.41%` | `38.57%` | `36.52%` | `38.83% ± 13.89%` | `5/8 (62.5%)` | `40.19%` | `24.07%` | `59.28%` | `3.580540` (`+0.503725`) | `244.4` | `888 / 240 B` |

### Key Registered Paired Holm Contrasts (`m = 96` Recall, `m = 12` Prose, `n = 8`, `df = 7`)
- `Ortho S16 - Hard S8`: Beyond **`+52.6367 pp`** (`[+34.4895, +70.7840]`, **`Holm p = 0.01944822`**), `@16 +61.4258 pp` (`0.00127420`), `@48 +57.7148 pp` (`0.00501149`), `@80 +52.1484 pp` (`0.02605669`), `@128 +48.0469 pp` (`0.04442958`), Latest-4 `+53.9062 pp` (`0.00746812`), Stale-4 `-15.7227 pp` (`0.00466546`), Prose `-0.043926 BPB` (`Holm p = 0.07605814`).
- `Ortho S8 - Hard S8`: Beyond **`+45.6055 pp`** (`[+26.0730, +65.1379]`, **`Holm p = 0.04901890`**), Latest-4 `+46.9727 pp` (`0.03673817`), Stale-4 `-14.0625 pp` (`0.04752470`), Prose **`-0.054047 BPB`** (`[-0.079154, -0.028940]`, **`Holm p = 0.01131777`**).
- `Ortho S16 - Pure GDN`: Beyond **`+54.3620 pp`** (`Holm p = 0.00591988`), Prose `+0.085497 BPB` (`Holm p = 0.01906948`).
- `Ortho S8 - Pure GDN`: Beyond **`+47.3307 pp`** (`Holm p = 0.03092544`), Prose `+0.075376 BPB` (`Holm p = 0.01906948`).
- `Ortho S16 - Ortho S8`: Beyond `+7.0312 pp` (`[-7.2618, +21.3243]`, `raw p = 0.282846141`, `Holm p = 1`), Prose `+0.010121 BPB` (`Holm p = 0.59381952`).
- `Sup S8 - Ortho S16` / `Sup S8 - Ortho S8`: Beyond **`-41.0156 pp`** (`Holm p = 0.04901890`) / **`-33.9844 pp`** (`Holm p = 0.04991869`).

## Cue-Isolation & Audit Disclosure (`APPROVED`, `9.5/10`, `0/0/0/3`)
- **Explicit Positional-Grid & Alphabet Disclosure:** As documented in [`docs/w50-d41-i48-d52-allcolon-convergence-slots.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/154-w50-d41-i48-d52-allcolon-convergence-slots.md) and [`src/tmt/runtime/w50_allcolon_convergence_slots.py#L221`](../src/tmt/runtime/w50_allcolon_convergence_slots.py#L221), Wave 50 removes the `:` vs `;` delimiter cue, while keys (`A–H`) and values (`W–Z`) use disjoint byte alphabets and the episode generator inherits Wave 48's 3-byte alignment grid (`SUPPORT_STRIDE = 3`: all `12` `K:V` bindings fall on one residue modulo `3` determined by query lag across `4,800/4,800` episodes per lag, while `W–Z` noise spans all three residues). Wave 53 tests the exchangeable zero-positional-cue regime.
- **Cross-Family Verification:** `VPS-REAUDIT-CLAUDE-W50` verified `0`-byte freeze diff across all `5` frozen files vs `0c41d0d1`, `1`-file docs-only diff vs `582023d2` preserving all held-out tables verbatim, `6/6` LF digests, independent payload reconstruction (`1.77e-13` max Holm error), `188 passed` under BOTH `umask 0077` (`27.32s`) & `umask 0022` (`26.74s`), and **`2535 passed in 757.46s (0:12:37)`** natively on Linux VPS CPU. (Remaining `3` Low notes in re-audit are purely editorial/timing-variance notes.)

## Verified LF SHA-256 Manifest (`f1c5a0e0aa4d9e48af635df16a93680313e90bd2`)
- **Freeze Commit:** `0c41d0d181dee1ee1cad745e8a226444695b118a` (direct child of Showcase `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`).
- **Held-Out Artifacts (Host R untracked, verified in report & independent audit; Holm max abs error `1.77e-13`):**
  - `run4-controls.json`: `011707ccade634236b7b3f58f2c74bfd71a2380b6832f867de27306411051dee`
  - `run4-trial2-dev.json`: `428fb4c966a2d6cc277479e1fe8db098b218f3f9388b6fe75ef5a86e954b4aa9`
  - `run4-trial2-stability.json`: `b3f5928a18caa1b2eea63e378c52a4b13963adbf508c237d02fca97c786f51dc`
  - `held_out_w50.lock`: `3b52ecd818ba066ea441c9fdaa5ade1d1aeb60b7b6eff642601bb9a219632e2d`
  - `held_out.rows.jsonl`: `554801261f9118ea30a7d60abba03ddab95a2a976630232ad553d3baba56f382`
  - `held_out.json`: `de942e52cc1e4a1fdc55f816c93a52d6f12379c7fd3db4005a65585b4c19fa1e`
  - `run4-audit.log`: `d9f01eb31fd3ce3d2572b91211532274917e5a0129d6b39b8700eed2916aef4e`
  - `Training prose`: `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`
  - `Scoring prose`: `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`
- **Tracked HEAD Files (`f1c5a0e0aa4d9e48af635df16a93680313e90bd2`, LF-normalized SHA-256, `0` CR):**
  - `docs/w50-d41-i48-d52-allcolon-convergence-slots-prereg.md`: `3050f72760662e1e9bd3018966863d0c49bf09aed2132de5311144af41ba7b16`
  - `docs/w50-d41-i48-d52-allcolon-convergence-slots.md`: `fdfabe858b4fe551653044687f2a3aed47a2ae1ac965102a3d3e1a610de6ba00`
  - `scripts/run_w50_allcolon_convergence_slots.py`: `5a62ee5504256e689cce13c1cdb5f5c6661376c15a873553105a68b6ea0f659e`
  - `src/tmt/model/w50_allcolon_convergence_slots.py`: `44eaaf5703cb34ddeb5adafb0e084528d58b070bf8cd3d3a093f45427df89375`
  - `src/tmt/runtime/w50_allcolon_convergence_slots.py`: `299df750af7284885245be4c3f951e4bb91d7c270d4800b46b93515aff1f5865`
  - `test/runtime/test_w50_allcolon_convergence_slots.py`: `052ececbeeaf08f49e5060fb7f749ca6002e65a2cf1741666844d015af915c5c`
