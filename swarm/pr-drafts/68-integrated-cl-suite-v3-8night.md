> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/integrated-cl-suite-v3-8night` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `891610c0a55409c075c7c63ff8c27bc661bd1627` *(strict docs-only diff in `docs/integrated-cl-suite-v3.md` over freeze `00519e51a2e32b96d342acfaee913e2560d27da4`; zero `src/`, `test/`, or `scripts/` edits; `314/314` benchmark table lines identical vs `9a9ac9f`; noreply identity `313264730+Mehdi-Badawi@users.noreply.github.com`)*
> - **Cross-Family Audit Verdict:** **APPROVED WITH RESERVATIONS** (`R-REAUDIT-CLAUDE-UNIFIED-CL-V3`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `2` Low non-blocking** [documented merge snippet is not a tracked CLI so `c8f72f54…` cannot be bit-reproduced across variable wall timings, and `max_min_parameter_gap_pct` is copied from shard 1 after asserting equal `protocol`]; all `5/5` prior findings `M1` & `L1–L4` closed; **`260 passed, 0 failed in 180.03s (0:03:00)`** Host R WSL1 CPU; remediation `130.19s`; initial audit `260 passed in 151.87s`)

# PR Title: Add multi-night epoch-matched unified CL suite v3 and shard merge/guard disclosures (`docs/integrated-cl-suite-v3.md`)

## Summary & Held-Out (`99, 110, 121, 132, 143`) Results
- **Epoch-Matched Matrix (`src/tmt/runtime/cl_suite_v3.py`, `455` trajectories / `3,640` adaptation nights):** Evaluates `6` CL methods (`Online`, `CE Replay`, `Hybrid`, `Modular Adapter`, and baselines) across `7` architectural/protocol configurations on unseen seeds `(99, 110, 121, 132, 143)`, reported across three explicit budget views (`16 updates/night`, `1 shift epoch`, and `2 shift epochs`).
- **Key Findings:** At `8` nights (`2 shift epochs`), `CE Replay` led `49.64%` vs `Online 45.00%` (explicitly disclosing `CE Replay`'s extra prior-replay epoch and steps), whereas under matched `16 updates/night` `Online` led `45.00%` vs `33.21%`.
- **Modular-Adapter Detach Parity:** All **`520/520`** adapter-nights (`13` trajectories per seed x `5` seeds x `8` nights) enforced exact **`0.0`** detach logit parity, frozen base parameters, and unchanged base optimizer step at runtime (`cl_suite_v3.py:367` `RuntimeError` guard).

## Verified Audit Closures (`M1`, `L1–L4`)
1. **`M1` (Combined `runs/cl-suite-v3.json` Provenance):** Explicitly labels the combined summary hash (`c8f72f54…`) as a locally merged summary assembled after the five seed shards finished (not produced by a tracked merge CLI in freeze `00519e5`), documents the exact field-by-field construction (`schema_version`, `benchmark`, `protocol`, `verification` from shard 1; rebuilt `seeds`, concatenated `runs`, `summary` via `summarize(rows, horizons)`; added `wall_seconds=3560`, `freeze_commit`, `source_sha256`), and notes shard/batch timing variation across re-runs.
2. **`L1` (Overwrite Warning):** Explicitly warns that running an unsharded command with default `--json` (`runs/cl-suite-v3.json`) overwrites a locally merged summary and instructs passing explicit `--json` paths.
3. **`L2` (`atomic_report` Scope):** Documents `handlers.py:176-192` limitations accurately (`NamedTemporaryFile` mode `0600` rather than umask default, `fsync` on file only without directory fsync, independent JSON and Markdown replacements, and failure-path unit test vs suite execution for success).
4. **`L3` (`verification` Block Semantics):** Clarifies the raw JSON `verification` block stores literal booleans/zeros (`True`, `True`, `0`, `0.0` at `cl_suite_v3.py:447`), backed by runtime `RuntimeError` guards (`cl_suite_v3.py:367`) enforcing all `520/520` detach checks.
5. **`L4` & Audit Provenance:** Records the two pre-wave `Co-authored-by: Cursor` ancestors (`7613659`, `ccc6c33`) and cites initial audit `R-AUDIT-CLAUDE-UNIFIED-CL-V3` (`APPROVED WITH RESERVATIONS`, `0/0/1/4`, `260 passed in 151.87s`).

## Diff Scope & Verification
- **Post-Freeze Diff (`00519e5..891610c`):** Touches ONLY `docs/integrated-cl-suite-v3.md` (`314/314` table lines identical vs `9a9ac9f`, zero `src/`/`test/`/`scripts/` edits).
- **Full Pytest Suite (Host R WSL1 CPU):** `260 passed, 0 failed in 180.03s (0:03:00)` (`R-REAUDIT-CLAUDE-UNIFIED-CL-V3`; remediation `130.19s`; initial audit `151.87s`).
- **Hygiene:** Zero tracked `runs/` files, zero PII/local paths, and GitHub noreply identity (`313264730+Mehdi-Badawi@users.noreply.github.com`) verified on `891610c`.
