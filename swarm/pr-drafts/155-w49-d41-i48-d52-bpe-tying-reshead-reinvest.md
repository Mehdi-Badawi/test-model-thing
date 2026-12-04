> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w49-d41-i48-d52-bpe-tying-reshead-reinvest` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `5febb251b47b14d0c113e2f5e1486cc60b436781` *(freeze `f6cde0f3605d99b90b478fc4a35b0e57116040f2`, based on `origin/mehdi/research-showcase` @ `5b68ae13602e2ac337f71461ed7f3b8e40486727`; `6` Wave 49 files added, `0`-byte freeze diff on `prereg`, `script`, and `model`, `3`-file remediation diff vs `0b6be41b` preserving all held-out tables verbatim; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `10/10`, `0` blockers)** (`VPS-REAUDIT3-CODEX-W49-D41-I48-D52-BPE-TYING-RESHEAD-REINVEST`, `mcp:7a777ec2-357a-435e-b496-19573c88019d`, `codex/gpt-6.2-sol`, **`2474 passed in 701.15s (0:11:41)`** natively on Linux VPS CPU, plus `398 passed` under BOTH `umask 0077` `35.19s` & `umask 0022` `33.19s` VPS + `1 passed in 1.09s` independent synthetic probe)

# PR Title: `D#41 × I#48 × D#52`: Residual-Adapter Weight Tying (`ResHead`, `-45.8%` Params, `0/10` Collapses, `85.76%` Recall, `3.4373 BPB`) & Stabilised Deep Reinvestment (`3.3845 BPB`) in Real `V = 1,025` BPE (`n = 10`)

## Summary & Held-Out Results (`(9921001..9921100)`, `n = 10`, `df = 9`, `1,504.85 s` / `25.1 min`)
Wave 49 (`feat/w49-d41-i48-d52-bpe-tying-reshead-reinvest`) evaluates residual-adapter weight tying (`gdn_soft_kv_tied_reshead`, `16,848` total params vs `31,072` untied) and parameter-budget reinvestment (`gdn_soft_kv_tied_reinvested_stab`, `30,992` total params) under real training-only `V = 1,025` BPE (`768` merges, tokenizer SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`) across `10` fresh seeds (`900` Adam updates per cell, `3` workers `nice 10`, `3,374` held-out prose bytes / `1,474` BPE tokens / `11` paragraphs after `1` overlap exclusion, training-only unigram **`4.864044 BPB`**, bigram **`4.089213 BPB`**):
1. **Q1 (`ResHead`, `16,848` Params, `0/10` Seed Collapses):** **`gdn_soft_kv_tied_reshead`** achieved **`85.76%`** beyond-window recall (seed SD `4.47 pp`, range `75.26%–90.62%`, **`0/10`** collapses `< 40%`), statistically indistinguishable on recall from `Decoupled` (`87.66%`, diff `-1.90 pp`, `95% CI [-6.12, +2.31]`, `Holm p = 1`) and `Untied` (`77.19%`, `+8.57 pp`, `[-7.05, +24.18]`, `Holm p = 1`), while cutting head parameters by `14,224` (`-45.78%` total params vs untied) and cleanly beating `Decoupled` on held-out prose (**`3.437260` vs `3.644101 BPB`**, **`-0.206842 BPB`**, `[-0.2840, -0.1296]`, **`Holm p = 0.00132`**) and `Untied` (**`-0.127349 BPB`**, **`Holm p = 0.00395`**), while preserving plain tying's prose (`-0.013710 BPB` vs `Full`, `CI [-0.0760, +0.0486]`, upper bound `+0.0486 < +0.05` margin). *(Because `ResHead`'s recall point estimate is below `Decoupled`, the registered strict Pareto rule is not met even though prose dominance is Holm-significant.)*
2. **Q2 (Stabilised Reinvestment, `30,992` Params, Lowest Prose `3.3845 BPB`):** **`gdn_soft_kv_tied_reinvested_stab`** matched untied total parameters to `0.2581%` and achieved the lowest prose BPB (**`3.384501 BPB`**, **`-0.180107 BPB`** vs `Untied`, `[-0.2311, -0.1291]`, **`Holm p = 0.0002`**), yet did **not** improve recall or eliminate collapses (`66.51%`, `-10.68 pp` vs `Untied`, `[-27.17, +5.82]`, `Holm p = 1`, `2/10` collapses on `9921001` & `9921056`) while training `2.6x` slower (`140.6 s` vs `54.4–55.6 s`).
3. **Soft-KV vs Pure GDN Baseline:** Untied soft KV beat `pure_gdn_untied` (`23.91%`, `10/10`) by **`+53.28 pp`** (`Holm p = 0.00159`) and `reinvested_stab` beat it by **`+42.60 pp`** (`Holm p = 0.0442`).

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 10`, `df = 9`, `3,374` Bytes / `1,474` BPE Tokens)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond (`Mean / SD`) | Collapses | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Bigram Gain`) | Tok/s | KV / Rec B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `1,334 / 31,087` | `26.17%` | `22.11%` | `24.69%` | `24.92%` | `23.91%` / `1.40` | `10/10` | `25.16%` | `24.84%` | `50.43%` | `3.565513` (`+0.523700`) | `488.5` | `0 / 448 B` |
| `gdn_soft_kv_untied` | `1,319 / 31,072` | `85.08%` | `80.00%` | `76.80%` | `74.77%` | `77.19%` / `20.72` | `1/10` | `76.88%` | `10.35%` | `84.80%` | `3.564608` (`+0.524605`) | `392.1` | `728 / 156 B` |
| `gdn_soft_kv_tied_full` | `1,319 / 15,697` | `89.06%` | `79.92%` | `75.62%` | `74.14%` | `76.56%` / `11.23` | `0/10` | `76.56%` | `11.29%` | `86.45%` | `3.450969` (`+0.638244`) | `392.6` | `728 / 156 B` |
| `gdn_soft_kv_tied_decoupled` | `1,319 / 16,834` | **`94.38%`** | **`88.91%`** | **`88.28%`** | **`85.78%`** | **`87.66%`** / `3.26` | `0/10` | **`87.19%`** | **`7.77%`** | **`91.80%`** | `3.644101` (`+0.445112`) | `385.4` | `728 / 156 B` |
| `gdn_soft_kv_tied_reshead` | `1,319 / 16,848` | `93.75%` | `87.34%` | `85.86%` | `84.06%` | `85.76%` / `4.47` | **`0/10`** | `85.08%` | `7.85%` | `91.21%` | `3.437260` (`+0.651954`) | `381.8` | `728 / 156 B` |
| `gdn_soft_kv_tied_reinvested_stab` | `15,463 / 30,992` | `75.31%` | `69.92%` | `67.27%` | `62.34%` | `66.51%` / `25.92` | `2/10` | `66.91%` | `13.59%` | `78.20%` | **`3.384501`** (`+0.704713`) | `248.9` | `728 / 644 B` |

### Key Registered Paired Holm Contrasts (`m = 80` Recall, `m = 10` Prose, `n = 10`, `df = 9`)
- `Reshead - Decoupled`: Beyond `-1.90 pp` (`[-6.12, +2.31]`, `raw p = 0.334`, `Holm p = 1`, `3/7` wins/losses), Prose **`-0.206842 BPB`** (`[-0.2840, -0.1296]`, **`Holm p = 0.00132`**).
- `Reshead - Full`: Beyond `+9.19 pp` (`[+0.49, +17.90]`, `raw p = 0.0406`, `Holm p = 1`, `7/3`), Prose `-0.013710 BPB` (`[-0.0760, +0.0486]`, `Holm p = 1`, upper bound `+0.0486 < +0.05` non-inferiority margin).
- `Reshead - Untied`: Beyond `+8.57 pp` (`[-7.05, +24.18]`, `raw p = 0.246`, `Holm p = 1`), Prose **`-0.127349 BPB`** (`[-0.1840, -0.0707]`, **`Holm p = 0.00395`**).
- `Stab - Untied` / `Stab - Reshead`: Beyond `-10.68 pp` (`Holm p = 1`) / `-19.24 pp` (`Holm p = 1`), Prose **`-0.180107 BPB`** (`Holm p = 0.0002`) / `-0.052759 BPB` (`Holm p = 0.123`).
- `Untied - Pure`: Beyond **`+53.28 pp`** (`Holm p = 0.00159`), Latest-4 `+51.72 pp` (`0.0029`), Stale-4 `-14.49 pp` (`0.00866`), Latest-2 `+34.38 pp` (`0.00182`).

## Scope & Third Re-Audit Certification (`APPROVED`, `10/10`, `0/0/0/0`)
- **Delimiter Cue & Init Note:** Target and decoy bindings use `:` and `;` (see Wave 48 / 50 / 51 / 53 / 54 for matched-delimiter and zero-positional-cue follow-ups); `reshead` starts approximately equal to full tying (`4.83e-6` initial logit diff).
- **Third Cross-Family Audit (`APPROVED 10/10`, `0/0/0/0`):** `VPS-REAUDIT3-CODEX-W49` verified `5febb251` closes the final `M2` lock-only wrong-parent `60`-row journal `JournalError` ordering edge case while preserving `evidence=False` `ValidationError`, verified `0`-byte freeze diff `f6cde0f3`, `6/6` LF digests, all `n=10` summary recalculations, **`398 passed`** under BOTH `umask 0077` (`35.19s`) & `umask 0022` (`33.19s`), and **`2474 passed in 701.15s (0:11:41)`** natively on Linux VPS CPU.

## Verified LF SHA-256 Manifest (`5febb251b47b14d0c113e2f5e1486cc60b436781`)
- **Freeze Commit:** `f6cde0f3605d99b90b478fc4a35b0e57116040f2` (Showcase base `5b68ae13602e2ac337f71461ed7f3b8e40486727`).
- **Held-Out Artifacts (Host R untracked, verified in report & audit; Holm max abs error `2.12e-13`):**
  - `controls.json`: `bae4b07aeabb3ba273e497c64ba73b2fdc0efc952fa1619a39d0f0ecb0a72811`
  - `dev.json`: `cd86ce001b02fb1ba2467d514fb1dda51f84b95ebcaed7137a017ba79ab27dc5`
  - `held_out_w49.lock`: `73f5ee84cb2035fc9d12fbad9d56047a7cff94a475063759b1834f5ad04619c2`
  - `held_out.rows.jsonl`: `8f8c839b55a183b6d7894814b532dfd8513a07b92707032c0ab6fe79cd35c200`
  - `held_out.json`: `8fed0ffa95aadef081e64f191265bffa86a2faeec4de5bb02131edcb9ebafd45`
  - `held-run.log`: `14b7b6a961e3827078a7ff75042661226cd25c90ce5a4ba34d87677399ac699c`
  - `BPE merges`: `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`
  - `Training corpus`: `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`
  - `Scoring corpus`: `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`
- **Tracked HEAD Files (`5febb251b47b14d0c113e2f5e1486cc60b436781`, LF-normalized SHA-256, `0` CR):**
  - `docs/w49-d41-i48-d52-bpe-tying-reshead-reinvest-prereg.md`: `b5b4e40d2be0b969f4f1fde41ab65d926643cb538e8b3ceae21bc807491e0017`
  - `docs/w49-d41-i48-d52-bpe-tying-reshead-reinvest.md`: `9eedc3889b1bf1f590c5a688bfc630e7172cdee8fb4068bd6895b900bfb3f520`
  - `scripts/run_w49_bpe_tying_reshead_reinvest.py`: `cd856c00a1a4cdc9e4554cf207222f32416d882247eae63fae3580e793535cff`
  - `src/tmt/model/w49_bpe_tying_reshead_reinvest.py`: `df7b50919619445002169522ba3f6db01822be747ada1f063002f86f6a7f33dc`
  - `src/tmt/runtime/w49_bpe_tying_reshead_reinvest.py`: `3abede364b05af179039e497bb69d2aa338968276da70fd56586509c5b10f6e9`
  - `test/runtime/test_w49_bpe_tying_reshead_reinvest.py`: `b6fd46b90d075d114f11388c0ef92d0fbf4b753481f4ec359d17798d19a82349`
