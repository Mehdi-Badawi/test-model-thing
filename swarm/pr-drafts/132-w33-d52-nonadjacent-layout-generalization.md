> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w33-d52-nonadjacent-layout-generalization` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `e1465d2e9e97c0ba23c95a7003070e2e07b1d98e` *(remediation over `71e932be2ccb17add58fd5bf98f84c01c4d2fcef` and freeze `cb5d07433f4f6193fa996bd4d714a61f750f7e71`; `git diff --binary cb5d07433f4f6193fa996bd4d714a61f750f7e71..HEAD -- src/tmt/model/w33_generalized_kv.py docs/w33-d52-nonadjacent-layout-generalization-prereg.md` is `0` bytes; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`VPS-REAUDIT-CLAUDE-W33-D52-NONADJACENT-LAYOUT`, `claudeAgent/claude-sonnet-5-5`, **`404 passed, 0 failed, 0 skipped`** VPS Linux CPU; `0/150` Holm mismatches across all `5` families; author `R-W33-FIX-CODEX-NONADJACENT-H1M1M3` **`404 passed, 0 failed, 0 skipped`** Host R WSL1 `Ubuntu`)

# PR Title: `D#52 / I#48`: Non-Adjacent & Lexical-Overlap Layout Generalization (`ContextSurprise` vs 1-Byte `Carried`, `n = 8`)

## Summary & Held-Out Results (`n = 8`, `df = 7`, `55,296` Probes/Arm, Wall `528.9 s` Host R)
Additive Wave 33 benchmark testing whether a rarity-weighted 4-byte `ContextSurprise` writer + learned `32,898`-parameter reader (over a `42,646`-parameter base model; `16`-slot bank outside a `24`-byte window) generalizes when breaking Wave 32b's 1-byte adjacent predecessor assumption:

- **Adjacent Control (`0.40` Code Load):**
  - `Carried` arm meets both adjacent targets: **`100.00%` (`1,536 / 1,536`)** `K = 16` retention, **`0 / 193,334` (`0.00%`)** code writes, `97.07%` (`1,491 / 1,536`) `revised`, and `100.00%` recall given hit.
  - `Context` arm retains **`0 / 1,536`** `K = 16` (`24.1–26.2%` 4-choice recall), `21 / 1,536` `revised`, and writes **`4.14%` (`8,009 / 193,334`)** eligible code bytes (paired `K = 16` at `0.40`: **`-100 pp`** retention & **`-75.7 pp`** recall, `p_holm < 0.001`).
- **Broken Layouts (`Multi-Byte Separators` & `Lexical Overlap`, `0.40` Code Load):**
  - `Carried` drops to **`0 / 1,536`** retention across every non-adjacent cell including load `0.00` (`24.2–25.9%` recall), with `0.400%` (`1,082 / 270,703`) multi-byte and `3.71%` (`8,935 / 240,912`) lexical-overlap code writes.
  - `Context` lifts retention **`+28.5 to +35.1 pp`** (`p_holm < 0.001` across all 8 `K16`/`revised` contrasts; multi-byte `K16` `32.88%`, overlap `K16` `31.51% -> 28.45%`) and 4-choice recall **`+21.1 to +23.8 pp`** (`p_holm < 0.001`), reading retained targets accurately (**`98.2–99.4%` conditional recall given a hit**), while failing the `1%` code-write bar (**`1.72%`** [`4,645 / 270,703`] multi-byte; **`39.80%`** [`95,892 / 240,912`] lexical overlap).
  - All `36` paired recall-given-hit contrasts are unavailable (`Carried` had `0` hits on broken layouts) and enter the `36`-test Holm family conservatively at placeholder `p_raw = 1.0`.
- **Dev Cutoff Diagnostic (`DEV_SEEDS = 11, 22, 33`, cutoff `2.962–2.984` nats):** Across all `1,728` adjacent `K16` target definition-digit offers (`3 seeds × 192 × 3 loads`), context surprise scored `1.20–1.64` nats with `0 / 1,728` offers reaching cutoff.

## Closures (`H1`, `M1`, `M2`, `M3` Closed & Verified `0/0/0/0`) + Audit Caveat
- **`H1` (Closed):** `run_benchmark` now sorts the reloaded `held_out.rows.jsonl` journal by seed prior to stats computation; `scripts/w33_layout_generalization_run.py --publish-from-journal <journal> --out <json>` rebuilds the exact payload (`150/150` contrasts, ordered seed rows, pooled disclosures, decisions matching `held_out.json`) while keeping `FileExistsError` read-only safe and permanently preserving the one-shot lock.
- **`M1–M3` (Closed):** Published all `3` Host R `/var/tmp` artifact SHA-256s, frozen + post-audit LF SHA-256 manifests, full metrics tables for loads `0.00` / `0.15` / `0.40`, all `150` paired contrast rows with CIs and raw/Holm p-values, dev-only (`11/22/33`) writer-cutoff diagnostic, and explicit conservative `p_raw = 1.0` Holm note.
- **Cross-Family VPS Caveat:** Host R `/var/tmp/tmt-w33-d52-layout-gen/` held-out artifacts reside on Host R outside the VPS audit sandbox, so byte-for-byte JSON comparison was verified via doc SHA-256 manifests plus the reversed-completion dev journal regression test and independent Holm (`0/150` mismatches) + CI/t recomputation.

## Host R Artifact, Frozen & Post-Audit SHA-256 Manifests (`cb5d0743` -> `e1465d2e`)
- **Host R `/var/tmp/tmt-w33-d52-layout-gen/` Artifacts:**
  - `held_out.lock`: `2b34025fa06c2f56e2e098f86eafa3effb40cde8264cd4fc7339d48682d8435b`
  - `held_out.rows.jsonl`: `41ba603eb6fe4f1a5e20afe904fe14e056731133c05debe76f92334952c7528c`
  - `held_out.json`: `c27cbf9646624bfbf25b395786c9711545afeb6c3f462ecd7f48259a69fe5ece`
- **Frozen LF SHA-256 (`cb5d07433f4f6193fa996bd4d714a61f750f7e71`, `5/5`):**
  - `src/tmt/model/w33_generalized_kv.py`: `df724ddacbdc148b06735f5a8d08ee89446a5816f15905a35e006153152d8e9b` *(unchanged at `e1465d2e`)*
  - `src/tmt/runtime/w33_layout_generalization.py`: `d36e86229c2a13a607253d8641b806f06c608690b4d199fa` -> Post-Audit: `adb9cd268ca864525d0a73a784618e0490410c2470282a48ad893698675f5f99`
  - `scripts/w33_layout_generalization_run.py`: `d804ad9d66ae6602473d9411f8f9d2b9ab310e5886fc532b22e477f15a8834bb` -> Post-Audit: `7f2d00cccb195154069814edf9f738df8f14899fe28daf2f09f91253457dbf9d`
  - `test/runtime/test_w33_layout_generalization.py`: `378ad5b47fbff96f6d6cc5f202a67114e610f2b9f5cc7ccc91ceb8ea3128cb76` -> Post-Audit: `aa89bdb005abc1749b602d56733f3b230cdf9506bf5c1cb92dee0175ef4f1e74`
  - `docs/w33-d52-nonadjacent-layout-generalization-prereg.md`: `3820b6628295761e080298a8767e78475402c74376293b2e0b7d3c3394e4032c` *(unchanged at `e1465d2e`)*
- **Pre-Note Report LF SHA-256 (`docs/w33-d52-nonadjacent-layout-generalization.md` at `71e932be`):** `bfec1470913f04368f89c6b38253cc19e10993a08b8f4712ccddeb1e4d1ecbaf`
