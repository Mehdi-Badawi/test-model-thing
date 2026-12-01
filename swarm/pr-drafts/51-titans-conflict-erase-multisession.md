> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-conflict-erase-multisession` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-compiled-3tier-multisession` `a8ed2f3`)*
> - **Commit SHA:** `f6d952cee227d4d0f17400a2aceaa8d48f70dc2c` *(freeze commit `0bfb06d5903eb2fd5611c95af598dd787281106a` strictly precedes docs-only diff `+70/-9` in `docs/titans-conflict-multisession.md`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-TITANS-CONFLICT-8N`, `claudeAgent/claude-sonnet-5-5`, ALL `M1–M3` & `L1–L4` closed; 1 non-blocking nit on `S5/S7` teacher table columns / `:96` internal link)

# PR Title: Add conflict-masked scoped Sleep and Tier-2 conflict erasure across 4-night and 8-night Titans multisession consolidation

## Summary
- Evaluates **conflict-masked scoped Sleep** (with Tier-2 active erasure `beta=0.10` enabled via development tie-break over `beta=0`, where `beta=0` mask-only tied `beta=0.10` on every dev metric; causal separation between `beta=0` mask-only and `beta>0` active erasure is deferred to held-out ablation `feat/titans-conflict-erase-ablation`) across 4-night and 8-night multi-session Meta-Titans consolidation.
- Across `4` of `5` held-out seeds `(44..88)`, **`S3` revised recall reached `80.00%` (`SD = 31.37`) through Night 8 (`+37.50 pp` over both `42.50%` baselines, and `+25.00 / +35.00 pp` over `a8ed2f3`)**, raising `N8` pooled revised recall to `81.67%` (vs `42.50%` `Scoped KL` and `40.83%` `Scoped + Rolling-LwF`), `N4` shared latest to `78.57%` (vs `73.21%`), `N8` shared latest to `81.73%` (vs `72.69% / 72.31%`), and matching `82.34%` `N8` disjoint latest, with **exact `0.0` untouched-prior logit drift across `210` checks** and `M=0` morning probe state (`64` slow updates/night across `240` arm-nights).

## Honest Mechanism, Proxy & Per-Seed Disclosures (`M1–M3`, `L1–L4` Closed)
1. **Mask-only vs active erasure unresolved on held-out (`M2`):** On dev, `beta=0` (mask-only) tied `beta=0.10` on every metric (`beta=0.10` beat `beta=0.35` on `N4` `86.90 vs 85.12` and `N8` `82.05 vs 81.41`, and was selected via tie-break to retain active erasure). Because no held-out `beta=0` arm was included here, the held-out contribution of Tier-2 active erasure beyond conflict-masked Sleep alone remains unresolved here *(investigated directly in `feat/titans-conflict-erase-ablation`)*.
2. **Curriculum revision proxy (`M1`):** Formal revision-label exclusion still relies on `seen_ids` acting as a curriculum revision proxy because every repeated entity in this stream changes; false-positive rates on unchanged repeats are not estimated here *(tested in `feat/titans-conflict-erase-ablation`)*.
3. **Seed 88 Wake teacher collapse (`M3`):** Raw Wake teacher averaged `44.06%` vs masked teacher `85.94%` (`90.6–100%` on 4 seeds). Seed 88's raw Wake teacher collapsed to `25.00%` (chance) with masked `S3` teacher at `40.6%` (`42/64` rows masked), explaining Seed 88's chance-level morning recall (`+37.50 pp` gain reflects `4` of `5` seeds).
4. **Optional doc polish note:** Auditor noted adding `S5/S7` columns to the per-seed teacher table (or narrowing `:90` wording to `S3`) and dropping the internal `t3-thread://` link at `:96` as non-blocking polish before upstreaming.

## Diff Scope & Verification
- **Diff vs `origin/feat/titans-compiled-3tier-multisession` (`a8ed2f3`):** `7` files changed; post-freeze `0bfb06d..f6d952c` touches ONLY `docs/titans-conflict-multisession.md` (`+70 / -9` lines).
- **Full Pytest Suite:** `194 passed in 104.55s` on VPS CPU (`VPS-REAUDIT-CLAUDE-TITANS-CONFLICT-8N`; author remediation run `140.02s`).
- **Hygiene:** Zero tracked `runs/`, zero hardcoded local paths, emails, secrets, or PII.
