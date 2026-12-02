> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/mlx-metal-strong-t0-temporal-wiki` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `229a530fec1e6441a7848c0d08ebb766e0832324` *(remediation over `045fb0266cd9689a65d6f95c1e30a4bb5c49ba95` and `src/` freeze `32467c134ae984dc53c2a80e52b6a272a4c4a303`; `git diff 32467c1..HEAD -- src/` is `0` bytes; `045fb02..HEAD` touches ONLY `docs/mlx-metal-strong-t0-temporal-wiki.md` and `test/runtime/test_strong_temporal_wiki.py`)*
> - **Final Re-Audit Verdict:** **`APPROVED`** (`R-REAUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, **`294 passed in 298.99s (0:04:58)`** standalone Host R WSL1 CPU with compiled MLX CPU env vars; remediation author run **`294 passed in 165.76s (0:02:45)`**; Apple Silicon Metal GPU `Device(gpu, 0)` **`294 passed, 0 failed, 0 skipped in 66.44s`**; **pre-upstream note:** owner-authorized squash of `3` inherited `.local` ancestor commits `e50a855`, `f9e217d`, `84cfb17` required before opening any upstream PR)

# PR Title: Evaluate Strong-T0 Metal BPE TemporalWiki (`dim=256/512`) with Salience Micro-Replay (`docs/mlx-metal-strong-t0-temporal-wiki.md`)

## Summary & Apple Silicon Metal GPU Results
- **Honest Negative on Fresh Held-Out Seeds `(308, 319, 330)`:**
  - While `cms/256` cleared `75%` T1 on dev, **all held-out T1 cohorts fell to `25%–53.125%`** near the `25%` chance floor on 16-fact cohorts (`cms/256`: `33.3/34.4%` T1 -> `25.0/28.1%` T2; `tmt0/512`: `29.2/31.2%` T1 -> `32.3/26.0%` T2), leaving T2 replay comparisons across all `3` seeds explicitly **exploratory**.
- **Micro-Replay Payload & BPB Disclosures:**
  - Micro-replay retained `1,168–1,280 B` (`26.6–29.1%` CE / `~0.07%` Full Sleep).
  - Unseen/learned BPB values (`7–55`) exceeded the `8` bits/byte uniform byte floor, indicating degenerate/miscalibrated token distributions under weighted fact training.
- **Remediation & Audit Closure (`M1` & `L1–L3` Closed -> `0/0/0/0`):**
  - **`M1` (`test/runtime/test_strong_temporal_wiki.py`):** Patched `test_held_out_marker_rejects_a_second_attempt` via `mx.default_device`/`mx.metal.is_available` monkeypatch so the held-out attempt marker guard (`runs/strong-t0/heldout-started`) runs and passes cleanly off-Metal (`4/4` tests in `test/runtime/test_strong_temporal_wiki.py` pass on CPU).
  - **`L1–L3` (`docs/mlx-metal-strong-t0-temporal-wiki.md`):** Additive prose clarifications documenting exploratory T2 framing, `>8` BPB distribution shift, tee'd `calibration-1536` / `calibration-lr-001` identical log SHA-256 pairs, untracked `runs/` caveat, and owner-authorized `.local` ancestor squash note, while preserving every metric table row and SHA-256 digest intact.

## Verification & Hygiene
- **Final Cross-Family Re-Audit (`R-REAUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI`):** **`294 passed in 298.99s (0:04:58)`** on Host R WSL1 CPU (`0` failed, `0` skipped, **`0` Critical/High/Medium/Low**).
- **Hygiene:** `git diff 32467c134ae984dc53c2a80e52b6a272a4c4a303..HEAD -- src/` is `0` bytes; `229a530fec1e6441a7848c0d08ebb766e0832324` uses noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; clean tree, zero tracked `runs/`, zero PII or local paths in remediation diff.
