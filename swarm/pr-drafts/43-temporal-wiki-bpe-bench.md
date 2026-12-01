> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/temporal-wiki-bpe-bench` *(local approved branch; push to fork before opening PR)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/lwf-sleep-pareto` `1371a3d`)*
> - **Commit SHA:** `3279c83e4e0d31864663ec1d7014c6a356ab0490` *(freeze commit `2969700e890abac6a9a49187fc8d6cb2b88b16bb` strictly precedes `docs/temporal-wiki-bpe-bench.md` with zero `src`/`test` edits post-freeze)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 2 Medium framing caveats / 5 Low)

# PR Title: Add deterministic natural-language Mini-TemporalWiki (`T0 -> T1 -> T2`) BPE continual-learning benchmark

## Summary
- Introduces a deterministic natural-language Mini-TemporalWiki (`T0 -> T1 -> T2`) continual-learning benchmark trained with a real T0-fit BPE tokenizer (`270` merges, `vocab=527`) under exact `15,516 / 680 / 680` optimizer updates (`tmt0`), comparing `Online`, `Plain LwF` (`0%` buf), `Rolling Plain LwF` (`0%` buf), `10%-Buffer Hybrid LwF-Sleep` (`148,240 B` prior reservoir), `Full Sleep Uniform KL` (`1,482,400 B`), `Sleep CE Replay`, `Decoupled EWC`, and `FormatControl`.
- Reports all 5 held-out seeds `(44..88)` transparently alongside honest negative boundaries: `Full Sleep Uniform KL` holds highest `T2` unchanged recall (`65.00 ± 11.35%` vs `Online` `48.75 ± 16.18%`) while `Online` scores highest revised recall (`32.50 ± 5.23%`, `49.38%` obsolete suppression, `-0.0487` nats).

## Diff Scope vs `1371a3d`
- Pre-freeze implementation (`849`-line diff including `docs/temporal-wiki-bpe-bench.md`), `LICENSE.md` identical to `origin/experiments`, zero `runs/` tracked, zero PII/local paths/emails.

## Verification
- **Full Pytest Suite:** `130 passed in 70.60s` (`0:01:10`, independent CPU audit).
- **Independent Audit Checks & Full 5-Seed Held-Out Reproduction:**
  - From-scratch BPE trainer reproduced all `270` merges identically; `decode(encode(x)) == x` across all `119` corpus texts and cloze prompts; zero train/eval paraphrase leakage.
  - Exact `15,516 -> 16,196 -> 16,876` slow optimizer steps across all `8` arms, `0` buffer reads on buffer-free arms, exact `148,240 B` (`10%`) Hybrid prior reservoir (`748` peak rows = `1,630,640 B` including `680` transient sleep rows), and full 5-seed held-out `(44..88)` reproduction with `0` mismatches against summary tables.

## Audit Disclosures (`M1`, `M2`, `L3`–`L7`)
1. **Peak memory vs reservoir (`M1`):** `148,240 B` (`10%`) measures the persistent prior reservoir only; during sleep consolidation, Hybrid also holds the transient `680`-episode wake buffer (`748` rows = `1,630,640 B` peak vs `1,482,400 B` full buffer).
2. **Chance-level update accuracy (`M2`):** No arm cleanly learns updates above the `25%` 4-choice floor while preserving unchanged facts (`Online` revised `32.50%`, `49.38%` suppression, negative obsolete log-prob margin `-0.0487` nats across all arms at `T2`).
3. **Low notes (`L3`–`L7`):** Base prose BPB (`~5.4`) is undertrained so negative `Δ BPB` mainly reflects continued in-domain training rather than forgetting resistance; `4` paraphrase templates shared across relations repeat T0 lead phrasing closely; seed variation fixes the single 16-entry corpus; early dev claims rely on ignored `runs/`.
