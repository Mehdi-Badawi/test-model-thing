> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-entity-free-erase` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-conflict-erase-ablation`)*
> - **Commit SHA:** `5e4279959c5f571ce42a83954aeabb7acfccbb5c` *(strict docs-only diff in `docs/titans-entity-free-erase.md` over freeze commit `fdcbb1a471ee24bc66f7ee82c3b4589a67910bb1`; zero `src/` or `test/` changes; noreply author)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-ENTITY-FREE-TITANS`, `claudeAgent/claude-sonnet-5-5`, **`0` open / `0` new findings**, `4/4` prior findings closed, **`196 passed in 66.05s`** VPS CPU; remediation author run `75.07s`; initial audit `70.03s`)

# PR Title: Evaluate strictly entity-free content-addressed Titans conflict detector across 8 fresh seeds

## Summary & Held-Out (`99..176`, `64` Revised Facts / Endpoint) Results
- Replaces exact entity-ID dictionary lookup with a strictly **content-addressed Tier-2 conflict detector** (`read_content` reads ONLY the model, live Tier-2 state `M`, and raw incoming prompt tokens `prompts[:, :-1]`; monkeypatch tests fail if `_entity_keys`, `prior_reads`, `_update_bank`, `_initial_wake`, or `arrivals` are accessed; causal read-before-write verified).
- **Entity-Free Detection & Untouched-Prior Invariance:**
  - Across `8` fresh unseen seeds (`99..176`), the dev-calibrated detector (`conf > 0.25`, `entropy <= 1.38 nats`) achieved **`60.76%`** 4N and **`57.39%`** 8N revised-fact F1 (`88.84%` recall / `42.39%` precision), with `334` novel arrivals and `207` unchanged repeats false-flagged as revisions disclosed in the confusion matrix.
  - Maximum untouched-prior logit drift remained exact **`0.0`** across all `224` scored arm-nights (`8` seeds x `4` arms x `7` nights).

## Honest Limitations & Verified Closures (`M1`, `L1–L3`)
1. **`M1` (Non-Beneficial Active Beta on Dev & Inconclusive Held-Out Effect):** Explicitly states that on dev `(11, 22, 33)`, NO active `beta > 0` improved revised accuracy over mask-only (`-2.08`, `-2.08`, and `-4.17 pp` for `beta = 0.25, 0.5, 1.0`), and `beta = 0.0` was excluded from the dev selection grid so `beta = 0.25` was the least harmful active candidate rather than a beneficial one — framing held-out 8N paired delta `+3.12 +/- 8.84 pp [-4.26, +10.51]` clearly as inconclusive.
2. **`L1` (Lower Grid Boundary):** Discloses that selected confidence `0.25` sits on the lower edge of the dev calibration grid, so dev confidence calibration may be boundary-truncated.
3. **`L2` (Audit Citation):** Cites completed Claude Sonnet 5.5 audit `VPS-AUDIT-CLAUDE-ENTITY-FREE-TITANS` (`196 passed in 70.03s` VPS CPU).
4. **`L3` (Lookup-Assisted Skyline Scope):** Frames the `-33.78 to -52.92 pp` (`~-33 to -53 pp`) F1 gaps against the exact-ID skyline as upper bounds in F1 terms on removing bank lookup (since exact-ID gets novel detection from bank lookup and scores `100%` by construction), rather than like-for-like detector comparisons.

## Diff Scope & Verification
- **Post-Freeze Diff (`fdcbb1a..5e42799`):** Touches ONLY `docs/titans-entity-free-erase.md` (zero `src/` or `test/` changes vs freeze `fdcbb1a`).
- **Full Pytest Suite:** `196 passed in 66.05s` on VPS CPU (`VPS-REAUDIT-CLAUDE-ENTITY-FREE-TITANS`, `0` failed, `0` skipped; remediation run `75.07s`; initial audit `70.03s`).
- **Hygiene:** Zero tracked `runs/` files and zero PII, paths, or personal email leaks (`fdcbb1a..5e42799` all use GitHub noreply identity).
