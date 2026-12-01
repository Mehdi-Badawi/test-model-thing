> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/mlx-metal-dim256-8night-rebased` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(cleanly stacked on `feat/mlx-metal-dim256-cl-matrix` `3080d8bd8aaaccb3bfbba7a6ec57e25916432cd6`)*
> - **Commit SHA:** `6ffee15254df158b464688e6269b6f35e3146eaf` *(rebased freeze `a72c2df9c4701acd03511166da3a0e13d6319691` mapped from `7519f311596b26886b115bdb295c2b79cf201f08`; code+tests `f834fc545f65e7a32dd33cc6024101bbc0aff337`; all `4` commits `a72c2df..6ffee15` authored and committed with GitHub noreply identity; zero `3080d8b` changes reverted)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`R-REAUDIT-CLAUDE-MLX-DIM256-8NIGHT`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, **`263 passed in 708.43s (0:11:48)`** Host R WSL1 CPU; remediation author run `263 passed in 530.34s`; Metal GPU pre-rebase run `254 passed in 89.94s`)

# PR Title: Benchmark Apple Silicon Metal dim=256 4-layer 8-night revision matrix and exact-key multi-slot adapter router

## Summary & Honest Limitations
- Evaluates a native Apple Silicon Metal GPU (`Device(gpu, 0)`) `dim=256` `4`-layer `8`-night revision matrix (`16` optimizer updates & `4,096` CE targets/night; seeds `44, 55` reused from the `5`-seed matrix; competing Metal benchmark observed in `824/831` matrix samples and `87/87` router samples) and an exact-key-table multi-slot adapter router (`1,664–2,304` active targets/night; Titans excluded).
- **Night-8 Updated-Key Recall (Mean %):** `1:1 Replay` retained more unchanged keys across architectures while `Online` led Night-8 updated-key recall across all `4` tested architectures:

| Architecture | `Online` | `Plain LwF` | `Selective LwF` | `Hybrid` | `1:1 Replay` |
|---|---:|---:|---:|---:|---:|
| `tmt0` | **`67.5`** | `58.8` | `63.8` | `56.2` | `25.0` |
| `tmt1` | **`78.8`** | `53.8` | `61.2` | `52.5` | `26.2` |
| `gdn` | **`73.8`** | `48.8` | `57.5` | `58.8` | `41.2` |
| `cms` | **`68.8`** | `56.2` | `65.0` | `67.5` | `32.5` |

- **Exact-Key-Table Multi-Slot Router (`30/30` runs exact `0.0` detached & off/unseen-query logit diff; Oracle/Routed identical by design as exact-key correctness control):**
  - `Single slot`: **`60.0%`** N8 updated / `31.2%` N8 new
  - `K=2 routed`: **`62.5%`** N8 updated / `38.8%` N8 new
  - `K=4 routed`: **`65.0%`** N8 updated / `53.8%` N8 new
  - `Base + Selective LwF`: `63.8%` N8 updated / `100.0%` N8 new

## Audit Closures Verified in `6ffee15` (`H1–H2`, `M1–M3`, `L1–L5`)
1. **`H1` (Clean Base Preservation):** Stacked cleanly onto remediated `feat/mlx-metal-dim256-cl-matrix` (`3080d8b`); `git diff 3080d8b..HEAD` touches ONLY the `5` new 8-night files with zero regressions to `metal_matrix.py`, `test_metal_matrix.py`, `test_titans_block.py`, or `docs/mlx-metal-dim256-cl-matrix.md`.
2. **`H2` (Identity & Pre-Upstream Squash Note):** All `4` 8-night commits `a72c2df..6ffee15` carry `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `docs/mlx-metal-dim256-8night.md` records the `7519f31 -> a72c2df` freeze mapping and notes older base ancestors `84cfb17..e50a855` must be squashed/rebased onto noreply identity before any public/upstream PR.
3. **`M1` (Tests & Negative Guards):** Added CPU smoke tests in `test/runtime/test_metal_eight_night.py` and `test/runtime/test_metal_router.py`, plus monkeypatched raise tests for target-budget mismatch, optimizer-budget mismatch, and nonzero detach drift.
4. **`M2–M3` (Effective Budget, Scaling & Provenance):** Explicitly defines `optimized_tokens` vs `adapter_active_targets`, explains zero-gated off-key rows entering the mean-CE denominator (`metal_router.py:142-145, 68`), notes JSONLs are untracked Apple Silicon runner artifacts, and scopes Host R CPU tests to code/test logic validation.
5. **`L1–L5`:** Marks `"shared reference"` labels on all `4` shared-reference rows, documents Titans exclusion and Oracle/Routed exact-key identity, moves `tree_map` import to module top in `metal_router.py`, and preserves all `28` benchmark table rows intact.

## Verification & Hygiene
- **Final Cross-Family Re-Audit Pytest:** `263 passed in 708.43s (0:11:48)` on Host R WSL1 CPU (`R-REAUDIT-CLAUDE-MLX-DIM256-8NIGHT`, `0` failed, `0` skipped; author remediation run `263 passed in 530.34s`; Apple Silicon Metal pre-rebase `254 passed in 89.94s`).
- **Hygiene:** Zero tracked `runs/` files (`git ls-files` clean), `git diff --check` clean, and zero user paths or personal emails in the diff.
