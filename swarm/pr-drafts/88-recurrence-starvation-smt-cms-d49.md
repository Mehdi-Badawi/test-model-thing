> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/recurrence-starvation-smt-cms` *(VPS local branch pending push/sync — Partner Discussion **`D#49`** `Goshujinsama`, `jrz97619761`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `96bae67466cfdf44501c0c54072473d507742f31` *(strict docs-only diff in `docs/recurrence-starvation-smt-cms.md` over code/test freeze `bcac0d90046796f6ee15d39ee7446eb5045abab0`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`PASS`, `VPS-AUDIT-CLAUDE-RECURRENCE-STARVATION-D49`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `2` minor wording Low**, **`287 passed, 0 failed, 0 skipped in 185.71s (0:03:05)`** VPS CPU; independent recomputation of all `105` rows [`21` variants x `5` fresh seeds `1056..1100`], `17,948` param parity, `live M` vs `reset M` isolation, headline Student-t CIs, `calibration.json` & `heldout.json` SHA-256 digests)

# PR Title: Benchmark local-recurrence Titans starvation, Self-Modifying Titans (SMT), and CMS-FFN on VPS CPU (`docs/recurrence-starvation-smt-cms.md`, D#49)

## Summary & Held-Out (`105` Rows, `21` Variants x `5` Seeds) VPS CPU Results
- **Partner Question (`D#49`):** Evaluates `Goshujinsama`'s warning that strong local recurrence can starve a Titans core memory on long-span NIAH and tests `CMS-FFN` and `Self-Modifying Titans (SMT)` under strict **`17,948`** trainable parameter parity (`calibration.json` SHA-256 `23c8a2ba2d4180c8aeec32080cd2c5eafcbbff2b4bf57a6c2fcdef89778e3c21`, `heldout.json` `68c55d67dac01734f59c9f59dbf3c9b2c4de06011ccdb8320001fc1a207e9af3`).
- **Honest Inconclusive v1 (Near-Chance ~25% Floor on Long Spans):**
  - On spans `8/32/64`, live recall sat near the `25%` chance floor across variants (best mean live `28.5% / 30.0% / 29.0%`; only `tmt1/1` at span `0` cleared `25%` at **`30.2% [26.4, 34.0]`**).
  - Pooled `32/64` GDN starvation contrast (`mix 1 − 0.125`): **`-3.85 pp [-8.06, +0.35]`** (all `5` seed differences negative: `-7.29, -7.81, -1.04, -1.56, -1.56`; low-mix GDN gap **`+3.02 [-1.42, +7.46]`**).
  - Format-adjusted `GDN+CMS-FFN` vs `GDN` (`mix 1`) stable retention: **`+8.54 pp [-0.20, 17.29]`** (and **`+8.33 pp [1.19, 15.48]`** on the `M`-reset probe); `SMT+CMS-FFN` long-span gap vs `GDN` (`mix 0.5`): **`+3.54 pp [-1.86, 8.94]`**. None of the `84` within-variant or `38` paired stable contrasts survived Holm adjustment (`min Holm p ≈ 0.12` / `0.22`).
- **Follow-Up Status:** Wave 24 `feat/nondegen-starvation-smt-d49` is running at a non-degenerate `>=75%` zero-delay regime to test starvation cleanly above chance.

## Independent Audit Verification & Minor Wording Notes (`0` Crit / `0` High / `0` Med / `2` Low)
- **Independent Recompute (`VPS-AUDIT-CLAUDE-RECURRENCE-STARVATION-D49`):** Verified exact `17,948` params across all `21` variants, verified `reset_memory` zeros only `M` while preserving momentum/previous key/local state/CMS state from identical pre-probe snapshots, confirmed zero overlap for held-out seeds `1056..1100`, and reproduced all headline Student-t CIs.
- **Two Minor Doc Low Notes:** (1) Line 3 prints `+0.20 [−0.17, 0.59]` where recomputed upper bound is `0.58` (`-0.1739, 0.5773`; doc table already matches); (2) Line 7 labels `26.2 pp [−0.2, 52.7]` next to format-adjusted `8.5 pp` without noting it is the raw Shift-arm contrast (format-adjusted `25.6 [−0.6, 51.9]`; same conclusion spanning zero). Doc also discloses missing Grok/Hydrogen check.

## Diff Scope & Hygiene
- **Post-Freeze Diff (`bcac0d9..96bae67`):** Touches ONLY `docs/recurrence-starvation-smt-cms.md` (`0`-byte `src/ test/` diff).
- **Full Pytest Suite (VPS CPU):** **`287 passed, 0 failed, 0 skipped in 185.71s (0:03:05)`**, clean working tree, zero tracked `runs/`, zero PII/local paths, noreply identity verified.
