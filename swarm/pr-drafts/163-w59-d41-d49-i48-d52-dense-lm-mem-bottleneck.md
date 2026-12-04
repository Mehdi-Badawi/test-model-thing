> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd` *(parent `b4bbd2ff854dc1f33d844327cd1ba5a4b3c83261`, freeze `a95365a22cc742c09285c23cf089e84e70bd7f74`, certified Showcase base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `4`-file closure diff vs `b4bbd2ff`, `0`-byte freeze diff on prereg & model vs `a95365a2`; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`9/10`, `0 Critical / 0 High / 0 Medium / 0 Low`)** (`VPS-REAUDIT-CODEX-W59-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK`, `mcp:launch:e3b4019e80dd69e992fa650199a3f7b3a7e15e7804c13023e5463ed948ec9eaf`, `codex/gpt-6.1-terra medium default`, **`4818 passed in 1234.75s (0:20:34)`** natively on Linux VPS CPU with `0` failures and `0` skips, `test/model/test_model.py::test_optimizer_traces_once 1 passed in 0.18s`, `umask 0077`: `58 passed in 22.14s`, `umask 0022`: `58 passed in 22.44s`)

# PR Title: `D#41 × D#49 × I#48 × D#52`: Dense Causal-LM & Auxiliary Memory-Bottleneck Objectives in Real `V = 1,025` BPE + Tied `ResHead` Under Zero Positional Cues (`n = 8`, `900` Updates)

## Summary & Held-Out Results (`(9997001, 9997012, 9997023, 9997034, 9997045, 9997056, 9997067, 9997078)`, `n = 8`, `df = 7`, `2,234.615 s <= 2,400 s` vs `2,208.71 s` Projection, `900` Updates/Cell, `(λ_d, λ_m) = (0.25, 1.0)`)
Wave 59 (`feat/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck`) tests whether dense causal language modeling (`dense_lm`, `λ_d = 0.25`) and/or decoding directly from the associative read bottleneck (`mem_bottleneck`, `λ_m = 1.0`) break the zero-positional-cue Soft-KV symmetry saddle in real `V = 1,025` BPE (`768` merges, `3,374` UTF-8 bytes / `1,463` scored targets, training-only add-0.5 unigram `4.864044` BPB / boundary-aware bigram `4.089213` BPB):
1. **Honest Overall Negative (`30.34%` Beyond-Window, `7/8 < 40%`):** Neither isolated factor nor their combination met the preregistered joint gate across all eight seeds. Primary `reshead_soft_kv_s16_dense_mem_bottleneck` reached `30.34%` beyond-window recall (`7/8` collapses below `40%`, `3.408043` prose BPB). Paired beyond-window recall differences vs comparators were `+5.5483 pp` vs `pure_gdn_untied` (`raw p = 0.3386, Holm p = 1.0`) and `+5.4295 pp` vs `reshead_soft_kv_s16_sparse` (`raw p = 0.3587, Holm p = 1.0`). Paired one-sided 90% prose BPB upper bounds were `-0.114052` vs `pure_gdn_untied` (Pass) and `+0.067809` vs `reshead_soft_kv_s16_sparse` (Fail, `> +0.05`).
2. **Simple Factor Contrasts:** `reshead_soft_kv_s16_dense_lm` alone scored `24.91%` (`-0.0016 pp` vs sparse, `raw p = 0.9963, Holm p = 1.0`, `8/8` collapses). `reshead_soft_kv_s16_mem_bottleneck` alone scored `30.83%` (`+5.9217 pp` vs sparse, `raw p = 0.3366, Holm p = 1.0`, `7/8` collapses). Primary minus `dense_lm` was `+5.4310 pp` (`raw p = 0.37, Holm p = 1.0`), and primary minus `mem_bottleneck` was `-0.4923 pp` (`raw p = 0.0958, Holm p = 1.0`).
3. **Seed `9997034` Mechanistic Breakout (`71.71%`):** On seed `9997034`, removing the dense term (`reshead_soft_kv_s16_mem_bottleneck`) broke through the zero-positional-cue saddle at **`71.71%`** beyond-window recall (`8.20%` Stale-4, `82.03%` Latest-2), with `reshead_soft_kv_s16_dense_mem_bottleneck` reaching **`69.72%`**, whereas `reshead_soft_kv_s16_sparse` and `reshead_soft_kv_s16_dense_lm` remained collapsed (`8/8`). Meanwhile `sup_inplace_s16_reshead` reached `100.00%` (`0.00%` Stale-4, `+69.6599 pp` over primary). This single-seed breakout directly motivated Wave 60's decoupled recall-only bottleneck + lag curriculum.

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,374` Bytes / `1,463` BPE Targets)
| Arm | `16–24` | `25–64` | `65–104` | `105–156` | Beyond-Window (`25–156`) | `Latest-4` | `Stale-4` | `Latest-2` | Prose BPB | Seeds `<40%` | Assoc. Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `24.68%` | `24.60%` | `24.55%` | `25.44%` | `24.79%` | `25.12%` | `25.10%` | `49.73%` | `3.548636` | `8/8` | `0` |
| `reshead_soft_kv_s16_sparse` | `25.58%` | `24.62%` | `24.74%` | `25.60%` | `24.91%` | `24.95%` | `23.95%` | `50.10%` | `3.376902` | `8/8` | `1528` |
| `reshead_soft_kv_s16_dense_lm` | `25.41%` | `24.33%` | `25.32%` | `25.43%` | `24.91%` | `24.88%` | `24.39%` | `50.76%` | `3.381718` | `8/8` | `1528` |
| `reshead_soft_kv_s16_mem_bottleneck` | `31.20%` | `30.38%` | `31.01%` | `31.40%` | `30.83%` | `30.96%` | `21.53%` | `55.40%` | `3.422755` | `7/8` | `1528` |
| `reshead_soft_kv_s16_dense_mem_bottleneck` | `32.13%` | `30.95%` | `30.13%` | `29.65%` | `30.34%` | `30.42%` | `22.88%` | `53.83%` | `3.408043` | `7/8` | `1528` |
| `sup_inplace_s16_reshead` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`0.00%`** | **`100.00%`** | `3.421350` | **`0/8`** | `1536` |

## Cross-Family Audit & Closure (`APPROVED`, `9/10`, `0/0/0/0`)
- **Remediation & Re-Audit Closure:** Following `VPS-AUDIT-CODEX-W59` (`b4bbd2ff`, `0/0/1/3`), `R-W59-FIX1-CLAUDE-M1` (`7c192e82`, `claudeAgent/claude-haiku-5-5`) pushed an exact `4`-file closure commit without rerunning held-out cells (`0`-byte diff on prereg & model vs freeze `a95365a2`), closing:
  - **M1:** Enforced `type(verify_published) is not bool` at `scripts/run_w59_dense_lm_mem_bottleneck.py:158`, `audit_journal`, and `_audit_journal`, with proxy regression tests covering all three entry points.
  - **L1:** Added post-publish deadline cleanup after `write_json_excl` (unlink output file, truncate journal to pre-trailer length, fsync, raise) with regression test.
  - **Post-freeze verifier check:** `_verify_report_digests` verifies `freeze` ancestor relationship, `0`-byte freeze diff on prereg/model, report modification, allowed 4-file subset restriction, and pinned evidence hashes, with 8 parametrized tests.
  - **L3:** Updated `docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md` line 3 wording and appended the VPS verification bullet without changing any table numbers, counts, p-values, or hashes.
- **Independent Cross-Family Certification (`VPS-REAUDIT-CODEX-W59`):** `codex/gpt-6.1-terra medium default` verified ancestry, `4`-file diff, `0`-byte prereg/model freeze diff, `6/6` LF SHA-256 digests, `0` CR / `0` BOM / `0` `.local` / `0` `Co-Authored-By`, `umask 0077` (`58 passed in 22.14s`), `umask 0022` (`58 passed in 22.44s`), `test_optimizer_traces_once` (`1 passed in 0.18s`), and the full Linux VPS CPU suite (**`4818 passed in 1234.75s (0:20:34)`**, `0` failed, `0` skipped) — **`APPROVED 9/10`, `0/0/0/0`**.

## Verified LF SHA-256 Manifest (`7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd`)
- **Freeze Commit:** `a95365a22cc742c09285c23cf089e84e70bd7f74` (on certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; prior report commit `b4bbd2ff854dc1f33d844327cd1ba5a4b3c83261`).
- **Held-Out Artifacts (Host R untracked, `--mode audit` `exit 0`, Student-t & Holm max abs error `1.19e-15`):**
  - `journal_sha256`: `a6678f1df1d49cb710d27456d74cb16300966802d383d78f66af8710b0cc0adb`
  - `payload_sha256`: `d78fc2bfe81f31eab850640fe19a167520f866b0fcc14a4cd556a653f4522ce9`
  - `controls_sha256`: `a28cc3afdf48dd130617933373897a3280190d1b9fb842aed18bed5d35c901c9`
  - `dev_sha256`: `952d8d3d6c147d5b030ae4a8c9c12a58d038ad1f50e9c0f52dd66ce002d961ee`
- **Tracked HEAD Files (`7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd`, LF-normalized SHA-256, `0` CR, `0` BOM):**
  - `docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck-prereg.md`: `96df450f69dae84f9e4b3c7d7bdd55b919d256345c562eeb25ada0094f0008f3`
  - `docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md`: `b4ae3c9c2f8e662c4d6238788267858a13119d14683b22a7ec4eda456b5f3d14`
  - `scripts/run_w59_dense_lm_mem_bottleneck.py`: `715fb999f8bcabaf4bb0c9289eece5f6ce1b1f257fd9b8b89102647e2b5fdb92`
  - `src/tmt/model/w59_dense_lm_mem_bottleneck.py`: `16cd74f9135e8757855e91fecb79d9f1fdcb5a089f8c34b2ab43e6a32f32eadc`
  - `src/tmt/runtime/w59_dense_lm_mem_bottleneck.py`: `b5309306884e278a22d270e487010a55c520d7796a3dd90f223e91816ad42d50`
  - `test/runtime/test_w59_dense_lm_mem_bottleneck.py`: `1100aa7a3e83ed2433b3a6c61c0d360695be8a7d1d013c677c4666801e780355`
