> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-conflict-erase-ablation` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-fast-kernel-bench` `f999b2c`)*
> - **Commit SHA:** `124f6572fb4968fda7b165024937740a735a6bfe` *(strict docs-only diff in `docs/titans-conflict-erase-ablation.md` over freeze commit `d027727e5ce2dcee28d442776b57c049e87fc50f`; zero `src/`, `test/`, or `scripts/` changes; `0` changed table lines vs `86b02c0`; noreply identity `313264730+Mehdi-Badawi@users.noreply.github.com` on `86b02c0` and `124f657`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`R-REAUDIT-CLAUDE-TITANS-ERASE-ABLATION`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `1` Low informational** noting gitignored `runs/wave16/*` JSONs already disclosed under `M-2`, **`191 passed, 0 failed, 0 skipped in 44.23s`** on Host R WSL1 CPU; remediation run `227.46s`; initial audit `121.96s`; pre-freeze `96.01s`)

# PR Title: Ablate Titans conflict erasure vs sleep masking with label-free Tier-2 mismatch detection and direct-read Wake teacher

## Summary & Held-Out (`44..88`) Results
- **`M1` Label-Free Tier-2 Mismatch Detection Under Unchanged-Repeat Stress:** A weight-only readout (decoder bias dropped; `Decoder.decode` is `nn.Linear(dim, vocab, bias=True)`) over stored Tier-2 memory/momentum reads achieves **`97.5%`** (4N) and **`97.9%`** (8N: **`97.9%` precision**, **`97.9%` recall**, `137 TP / 3 FP / 3 FN / 137 TN`, `0` novel FP by exact-ID routing) on held-out seeds `(44..88)` vs naive `Seen ID` baseline **`66.7%`** F1 (`50.0%` precision / `100.0%` recall; dev `100.0%` F1).
- **`M2` Matched 4-Arm `M=0` Morning Ablation (`beta=1.0`, `64` Scoped KL Updates/Night):**
  - Across held-out seeds `(44..88)` (`20` revised facts, `5 pp = 1 fact`), 8N `latest / revised / unchanged-repeat %` = `Scoped KL` **`86.39 / 80.00 / 90.00`**, `Mask only` **`88.06 / 85.00 / 90.00`**, `Erase + mask` **`88.06 / 90.00 / 90.00`**, `Erase only` **`87.22 / 85.00 / 90.00`** (4N: `88.00 / 65.00 / 90.00`, `88.50 / 70.00 / 90.00`, `89.00 / 75.00 / 95.00`, `88.50 / 75.00 / 95.00`), with exact **`0.0` untouched-prior logit drift** across all scored arm-nights.
  - Both 8N `+5 pp` masking and `+5 pp` active-erasure revised-fact deltas are single-fact/single-seed effects (`Seed 77` for `mask@beta=0` and `erase-without-mask`, `Seed 44` for `erase-with-mask`, sample SD `11.18 pp`, not statistically distinguishable). `Erase + mask` ties `Mask only` at `88.06%` on 8N latest-fact accuracy, the 4N mask-with-erase delta is `0 pp`, and dev `mask@beta=0` deltas were `-8.33 pp` (4N) and `+8.33 pp` (8N).
- **`M3` Direct-Key-Read Wake Teacher Diagnostic:** Direct memory reads raised the weakest Wake teacher (`Seed 88`) from **`38.28% -> 70.31%`** on night 8 (morning latest-fact accuracy still ranged `50.00%–54.17%` across arms).

## Honest Limitations & Verified Closures (`M-1/M-2`, `L-1..L-4`)
1. **`M-1` (Statistical Qualification & Ties):** Lead/abstract explicitly qualifies the 8N `+5 pp` masking and active-erasure deltas as single-fact/single-seed shifts across `20` held-out revised facts (`Seed 77` / `Seed 44`, SD `11.18 pp`, not statistically distinguishable), discloses the `88.06%` 8N latest-fact tie between `Erase + mask` and `Mask only`, and records the `0 pp` 4N mask-with-erase and `-8.33 / +8.33 pp` dev deltas.
2. **`M-2` (Artifact Provenance):** Repo policy gitignores `runs/wave16/*` JSON/JSONL outputs; tables rest on frozen-run attestation, CLI reproduction commands from freeze `d027727`, and the three verified SHA-256 hashes:
   - `runs/wave16/dev-teacher-exploration.jsonl`: `1982553ac194c2dc2e4a3c768501d83eb0d902f4cce02f4f2d7c7ea4c677068f`
   - `runs/wave16/dev.json`: `cc33dd8c2f4f9335d3615af218d28c38804afda7bd3ee90f40111a7708ae2958`
   - `runs/wave16/held-out.json`: `f67e168aa53cdf7cb33d6fd3eb3c30e9b53688052c4efe8ee5c01541d5a75c81`
3. **`L-1..L-4` (Methodological & Deferred Scope):** Replaces `"Bias-free decoder"` with `"weight-only readout (decoder bias dropped)"`, discloses the 1-fact (`90.0%` vs `92.5%`) 4N novel-arrival drop on erase arms, exact-ID routing bank / `VALUES` margin assumption / shared synthetic entity pool (`separated by seed only`), cites initial Claude Sonnet 5.5 audit `R-AUDIT-CLAUDE-TITANS-ERASE-ABLATION` (`APPROVED WITH RESERVATIONS`, `191 passed in 121.96s`), and documents items deferred beyond freeze `d027727`.

## Diff Scope & Verification
- **Post-Freeze Diff (`d027727..124f657`):** Touches ONLY `docs/titans-conflict-erase-ablation.md` (zero `src/`, `test/`, or `scripts/` edits; `0` changed table lines vs `86b02c0`).
- **Full Pytest Suite:** `191 passed, 0 failed, 0 skipped in 44.23s` on Host R WSL1 CPU (`R-REAUDIT-CLAUDE-TITANS-ERASE-ABLATION`; remediation run `227.46s`; initial audit `121.96s`; pre-freeze `96.01s`).
- **Hygiene:** Zero tracked `runs/` files, zero PII/local paths, and GitHub noreply identity (`313264730+Mehdi-Badawi@users.noreply.github.com`) verified on `86b02c0` and `124f657`.
