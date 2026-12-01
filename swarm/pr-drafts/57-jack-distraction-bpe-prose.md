> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-distraction-bpe-prose` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/jack-adversarial-importance-gate`)*
> - **Commit SHA:** `f990f078800e6bf907395289ec50abf8c0177a11` *(freeze commit `2fbb76420600bb8223009d209ee1815d204aaa19`; `src/tmt/` is byte-identical to freeze and only `docs/distraction-bpe-prose.md` and `scripts/audit_distraction_bpe_prose.py` were modified post-freeze)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-DISTRACTION-BPE`, `claudeAgent/claude-sonnet-5-5`, **`0` blocking / `0` reservations / `0` nits**, **`102 passed in 336.11s (0:05:36)`** VPS CPU)

# PR Title: Bridge R5/R7/R8 distraction importance gating to natural-language BPE prose and add leakage/integrity verification script

## Summary & Honest Negative Result
- Bridges the `R5/R7/R8` synthetic distraction importance-gating protocol to natural-language BPE prose and evaluates whether importance-gated replay transfers from byte-level regimes to BPE prose across development and held-out splits (`seeds 44, 55, 66`).
- **Routing-vs-Recall Gap (Honest Negative):** Under `R8` `10x` adversarial chatter, importance routing carried over cleanly (`81.67%` novel writes and `99.81% / 99.69%` chatter rejection), yet novel recall dropped `25.00% -> 8.33%` (`6/24 -> 2/24` probes, matching the no-exposure `R7` `8.33%` control across `24` probes/cell over a `10.42–14.58%` `0x` unchanged floor; Standard BPE `~50%` rejection; `R7` `0%` novel and `100%` familiar adversarial chatter writes).
- **Independent Verification (`scripts/audit_distraction_bpe_prose.py`):**
  - Audited `12` corpora (`640` distinct instantiated clozes per corpus), `0` leaks across tokenizer fit / warmup / focus / arrivals, and `12` run JSONs read in `4.74s` with matching SHA-256 fingerprints.
  - Verified exact pooled `10x` recurrence counts across splits/regimes (`Revision / Novel fact / Familiar chatter / Novel chatter`):
    - Development Standard: `445 / 443 / 1323 / 1321`
    - Development Adversarial: `440 / 443 / 4 / 5`
    - Held-out Standard: `446 / 441 / 1333 / 1341`
    - Held-out Adversarial: `442 / 441 / 3 / 5`
  - Verified all `8` (`3+2+3`: `1+2`, `1+1`, `1+2` for seeds `44`, `55`, `66`) held-out adversarial chatter R8 sleep qualifications.

## Audit Closures Verified in `f990f07` (`M1–M3`, `L4–L8`)
1. **`M1–M3` (Verification Script, Guards & Metric Clarity):** Added `scripts/audit_distraction_bpe_prose.py` with vacuous-pass guards requiring `640` distinct instantiated clozes and `10x` rows per arm; documented first-token handling in NLL and the recurrence key; specified probe cell sizes (`24` and `48`, `4.17 pp` per probe).
2. **`L4–L5, L8` (Provenance, Outliers & Held-Out Disclosure):** Added full commit SHAs and commit ordering; flagged outlier-driven development IFR means (`62.5073` standard R7, `64.8662` adversarial R8) alongside median and geometric-mean tables; added held-out results, verification section, and SHA-256 run fingerprints.
3. **`L6–L7` (Clean Deferral):** Explicitly deferred both items to `feat/jack-bpe-prose-strong-base` to preserve the `src/tmt/` freeze at `2fbb764`.

## Diff Scope & Verification
- **Post-Freeze Diff (`2fbb764..f990f07`):** Touches ONLY `docs/distraction-bpe-prose.md` and `scripts/audit_distraction_bpe_prose.py` (`src/tmt/` byte-identical to `2fbb764`).
- **Full Pytest Suite:** `102 passed in 336.11s (0:05:36)` on VPS CPU (`VPS-REAUDIT-CLAUDE-DISTRACTION-BPE`, `0` failed, `0` skipped; remediation author run `102 passed in 356.06s`; initial audit `102 passed in 389s`).
- **Hygiene:** Zero tracked `runs/` files, zero `.pyc` files, and zero PII or hardcoded machine paths (`scripts/audit_distraction_bpe_prose.py` derives runs path from `__file__` and sets `sys.dont_write_bytecode = True`).
