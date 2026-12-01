> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-bpe-prose-strong-base` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `eb25302113fc15ea5660e401ff14060306b73635` *(strict docs-only diff in `docs/distraction-bpe-strong-base.md` [+13/-6 prose vs `3291c3c`, all `150` table lines & all `15` SHA-256 lines identical] over freeze `d15fa59`; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`R-REAUDIT-CLAUDE-BPE-PROSE-STRONG`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, all `7/7` prior findings `M1–M2` & `L3–L7` closed; **`110 passed, 0 failed in 339.22s (5:39)`** Host R WSL1 CPU; remediation `280.18s`; initial audit `220.79s`)

# PR Title: Benchmark strong-base BPE prose distraction gating with R8-Conflict construction & statistical disclosures (`docs/distraction-bpe-strong-base.md`)

## Summary & Held-Out (`44, 55, 66`) Host R CPU Results
- **Strong-Base Floor & Persistent-Answer `10x`:** Cleared `0x` floor across every seed (`384/384 = 100%` dev, **`383/384 = 99.74%`** held-out). At persistent-answer `10x`, **`R8-Conflict`** cut wrong arrivals from `960/1,920` to **`0/1,920`**, lifted unrelated novel recall `165/192 -> 179/192`, and scored **`1.0078`** mean / **`0.9979`** median / **`1.0077`** geometric-mean IFR (vs `R8` `0.0868`), with **`72/72`** two-cycle invariance checks passing and zero `_finite_report` private imports. Standard `10x` IFR `0.0612`; High-entropy `0.9585`.
- **Follow-Up:** `R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT` launched to generalize conflict gating to single-occurrence wrong answers and contested legitimate edits on `6` fresh seeds.

## Verified Audit Closures (`M1–M2`, `L3–L7`)
1. **`M1` (Attack-Construction Scope):** Headline now clarifies **`R8-Conflict`** was evaluated against this single attack construction (`2` true + `4` wrong arrivals per visit within a `192`-arrival window), explicitly lists **single-occurrence wrong answers per visit** and **legitimate edits with repeated old answers** as untested, and reports blocked legitimate contested edits (**`0/192` revised / `192/192` obsolete**).
2. **`M2` (Small-Sample & IFR Framing):** States **`n=3` seeds** per split, zero confidence intervals, and pooled probes sharing entities; notes Seed 55 (`1.0277`) drives the `1.0078` mean vs `0.9979` median, frames this as `"no loss"` rather than improvement, attributes IFR > `1` to replay lowering unchanged-fact NLL, and confirms the `max(0, gain)` floor at `distraction_prose.py:185`.
3. **`L3–L7` & Provenance:** Documents exhaustive pair merging in `prose_tokenizer` (`distraction_prose_data.py:45-50`) and `4+1+1` record layout (`:78`), verifies structural guard passing only `slot.incoming` to `train_cycle` (`distraction_benchmark.py:339`), scopes `describe()` (`report`), documents `--freeze` `[0-9a-f]{40}` validation & `freeze: null` on dev (`audit_distraction_prose.py:121,124`), notes ignored `runs/` artifacts with `raw-json.zip` / `SHA256SUMS` note, and cites `R-AUDIT-CLAUDE-BPE-PROSE-STRONG` (`110 passed in 220.79s`).

## Diff Scope & Verification
- **Post-Freeze Diff (`d15fa59..eb25302`):** Touches ONLY `docs/distraction-bpe-strong-base.md` (zero `src/`, `test/`, or `scripts/` edits vs freeze `d15fa59`; all `150` table lines & `15` SHA-256 lines identical vs `3291c3c`).
- **Full Pytest Suite (Host R WSL1 CPU):** `110 passed, 0 failed in 339.22s (5:39)` (`R-REAUDIT-CLAUDE-BPE-PROSE-STRONG`; remediation `280.18s`; initial audit `220.79s`).
- **Hygiene:** Zero tracked `runs/` files, zero PII/local paths/emails/usernames, and noreply identity on all three branch commits.
