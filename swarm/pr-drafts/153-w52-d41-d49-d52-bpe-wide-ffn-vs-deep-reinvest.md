> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `52fb93b028858bed0892d4071d9520fa1681179d` *(freeze `0ac5a6a455c3838e7b6e4c60c8fc29735235e643`, based on `origin/mehdi/research-showcase` @ `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`; `6` Wave 52 files added, `0`-byte diff on Showcase, 1-file report-only diff `freeze..HEAD`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 3 Low`, `9.4/10`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W52-D41-D49-D52-BPE-WIDE-FFN-VS-DEEP-REINVEST`, `mcp:launch:fc086429350dbe2640108034b8a3ef32dcf9ed1dffadd50a56d593167c92659f`, `claudeAgent/claude-sonnet-5-5`, **`2463 passed in 888.28s (0:14:48)`** natively on Linux VPS CPU, plus `116 passed` under BOTH `umask 0077` `26.63s` & `umask 0022` `25.56s` VPS)

# PR Title: `D#41 × D#49 × D#52`: Real `V = 1025` BPE Weight-Tying Reinvestment Showdown — Wide-FFN & Wide-GDN vs Deep Stack Under ResHead + Soft-KV (`3.3586` Deep BPB, Wide-FFN > Wide-GDN `-0.2610 BPB` `p = 9.32e-5`, `n = 8`)

## Summary & Held-Out Results (`(9941001, 9941012, 9941023, 9941034, 9941045, 9941056, 9941067, 9941078)`, `n = 8`, `df = 7`, `1,977.20 s` / `33.0 min`)
Wave 52 (`feat/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest`) tests how weight-tying parameter savings (~`15.5k` backbone budget) should be reinvested under real training-only `V = 1025` BPE (`768` merges, tokenizer LF SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`) with zero auxiliary labels across all `6` arms (`500` updates per arm, `728 B` KV carry, `2`-doc non-overlapping held-out prose `3,374` bytes / `1,474` tokens / `11` paragraphs after `1` overlap exclusion, training-only unigram **`4.864044 BPB`**, bigram **`4.089213 BPB`**):
1. **Q1 (Width vs Depth — Joint Fail on Both Wide Arms):** Neither shallow wide arm beat the deep stack on seed collapses (`Wide FFN` `4/8` vs `Deep` `4/8`, beyond-window `-0.59 pp`, `Holm p = 1`, `420.3 vs 250.7 tok/s`; `Wide GDN` `8/8` collapses, `-26.66 pp` vs `Deep`, `Holm p = 1`, `261.2 vs 250.7 tok/s`). Registered recall/prose/compact/speed criteria were **`fail / fail / fail / pass`** (joint **`fail`**) for both wide arms. `Deep` achieved the lowest prose BPB (`3.358554`, `-0.117225 BPB` vs untied soft KV `Holm p = 0.006495`, `-0.088489 BPB` vs `Compact ResHead` `Holm p = 0.019691`).
2. **Q2 (Feed-Forward vs Recurrent Width Under GDN+Soft-KV):** Expanding recurrent state width (`Wide GDN`, `4,956 B` recurrent state vs `156 B`) severely degraded both stability (`8/8` collapses vs `Wide FFN` `4/8`, `-41.28 pp` vs `Compact ResHead`) and language modeling (`Wide FFN` beat `Wide GDN` by **`-0.260985 BPB`**, **`Holm p = 9.32177e-05`**; `Wide GDN` also trailed `Compact ResHead` by `+0.238707 BPB`, **`Holm p = 9.32177e-05`**, and trailed `Untied soft KV` by `-50.65 pp` recall `Holm p = 0.012717` & `+0.209971 BPB` `Holm p = 0.000822`), reinforcing `D#49` recurrence interference under wider recurrent capacity at this budget.
3. **Compact Untied/ResHead Baseline:** `Untied soft KV` (`31,072` params) led recall at **`76.56%`** (`1/8` collapses, **`+50.49 pp`** vs `Pure GDN` `Holm p = 0.014739`), while `Compact ResHead` (`16,848` params) scored **`67.19%`** (`2/8` collapses, `3.447044 BPB`) at `399.5 tok/s`.

### Held-Out Recall, Overwrite Selectivity & 2-Doc BPE Prose Table (`n = 8`, `df = 7`, `3,374` Bytes / `1,474` Tokens)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Gain` vs Bigram) | Collapses | Tok/s | KV / Rec B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pure GDN` | `1,334 / 31,087` | `25.10%` | `25.49%` | `25.78%` | `26.95%` | `26.07%` | `26.46%` | `23.58%` | `52.39%` | `3.433281` (`+0.655932`) | `8/8` | `546.8` | `0 / 448 B` |
| `Untied soft KV` | `1,319 / 31,072` | `85.16%` | `78.32%` | `77.05%` | `74.32%` | **`76.56%`** | **`76.12%`** | **`10.45%`** | **`84.77%`** | `3.475780` (`+0.613434`) | **`1/8`** | `409.5` | `728 / 156 B` |
| `Compact ResHead` | `1,319 / 16,848` | `76.66%` | `70.31%` | `67.48%` | `63.77%` | `67.19%` | `66.65%` | `14.50%` | `78.71%` | `3.447044` (`+0.642170`) | `2/8` | `399.5` | `728 / 156 B` |
| `Deep` | `15,463 / 30,992` | `57.91%` | `54.88%` | `55.08%` | `47.75%` | `52.57%` | `51.95%` | `18.95%` | `67.24%` | **`3.358554`** (`+0.730659`) | `4/8` | `250.7` | `728 / 644 B` |
| `Wide FFN` | `15,522 / 31,051` | `58.59%` | `54.49%` | `54.10%` | `47.36%` | `51.99%` | `52.98%` | `16.26%` | `69.68%` | `3.424765` (`+0.664448`) | `4/8` | `420.3` | `728 / 156 B` |
| `Wide GDN` | `15,527 / 31,056` | `25.78%` | `26.46%` | `26.56%` | `24.71%` | `25.91%` | `25.29%` | `25.78%` | `48.97%` | `3.685751` (`+0.403463`) | `8/8` | `261.2` | `728 / 4956 B` |

### Key Registered Paired Holm Contrasts (`m = 88` Recall, `m = 11` Prose, `n = 8`, `df = 7`)
- `Untied soft KV - Pure GDN`: Beyond **`+50.488281 pp`** (`Holm p = 0.01473881018`), Latest-4 `+49.658203 pp` (`0.01433242205`), Stale-4 `-13.134766 pp` (`0.02338356408`), Latest-2 `+32.373047 pp` (`0.01324847538`), Prose `+0.042499 BPB` (`0.1902603984`).
- `Wide FFN - Deep`: Beyond `-0.585938 pp` (`[-32.539733, +31.367858]`, `Holm p = 1`), Prose `+0.066211 BPB` (`Holm p = 0.319157444`).
- `Wide GDN - Deep`: Beyond `-26.660156 pp` (`[-51.687080, -1.633232]`, `Holm p = 1`), Prose **`+0.327196 BPB`** (`[+0.266785, +0.387608]`, **`Holm p = 4.513435394e-05`**).
- `Wide FFN - Wide GDN`: Beyond `+26.074219 pp` (`[+1.904084, +50.244353]`, `Holm p = 1`), Prose **`-0.260985 BPB`** (`[-0.315438, -0.206533]`, **`Holm p = 9.321773521e-05`**).
- `Deep - Untied soft KV`: Beyond `-23.990885 pp` (`Holm p = 1`), Prose **`-0.117225 BPB`** (`[-0.167826, -0.066624]`, **`Holm p = 0.006495423124`**).
- `Wide GDN - Compact ResHead`: Beyond `-41.276042 pp` (`[-63.759517, -18.792566]`, `Holm p = 0.2340229506`), Prose **`+0.238707 BPB`** (`[+0.188698, +0.288716]`, **`Holm p = 9.321773521e-05`**).

## Cross-Family Audit & Scope Notes (`APPROVED`, `9.4/10`, `0/0/0/3`)
- `VPS-AUDIT-CLAUDE-W52-D41-D49-D52-BPE-WIDE-FFN-VS-DEEP-REINVEST` independently verified `6/6` added files vs Showcase `3c28e2cd`, 1-file report-only diff `freeze..HEAD`, BPE refit (`1,025` pieces, merge digest `7ea85415...`), all `11` prose Holm contrasts & all `6` arm recall means, `0.0` future-token influence, `float64` `0.0` / `float32` parity, zero auxiliary labels, validator hardening (`0177`/`0277`, `JournalError`, `10**400`, `100k` nesting), and passed `116/116` under BOTH `umask 0077` (`26.63s`) & `umask 0022` (`25.56s`) plus **`2463 passed in 888.28s (0:14:48)`** natively on Linux VPS CPU.
- **Cue & Scope Disclosure (Non-Blocking `L1–L3`):** Target bindings use `:` and decoys use `;`, queried keys are always target keys, and stale writes always precede current bindings across all `6` arms (`500` updates per arm; `n = 8` leaves recall CIs wide across `±30 pp`). See Waves 48, 51, 53, and 54 for matched-delimiter / zero-positional-cue follow-ups.

## Verified LF SHA-256 Manifest (`52fb93b028858bed0892d4071d9520fa1681179d`)
- **Freeze Commit:** `0ac5a6a455c3838e7b6e4c60c8fc29735235e643` (Showcase base `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`).
- **Held-Out Artifacts (Host R untracked, verified in report; Holm max abs error `1.29e-13`):**
  - `Run JSON`: `943b5937405a93fe8698cdaa471395c1ba742669bc10584a3f9575a54505ba59`
  - `Journal`: `0b6f1e7f9b1c3875bd06b9031f03b1cbcd635778937b9211267e25dcbda2121f`
  - `Controls`: `00a5d3ad9dbf53ca6184ff67c136c885d22cb7c3d424ed465a930af8845d0775`
  - `Dev`: `ed70631956f2c190063ef25e1bb8a6ef3ec541a30de8d5d3bba717cd0ff81918`
  - `Training prose`: `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`
  - `Scoring prose`: `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`
- **Tracked HEAD Files (`52fb93b028858bed0892d4071d9520fa1681179d`, LF-normalized SHA-256):**
  - `docs/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest-prereg.md`: `7a129a43da30fc3f5833e1fedc9a017255315e7c7c953a2cf85dd791df640e29`
  - `docs/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest.md`: `93e11a17fe9643bbbfe81af0387cda92be5c913f70fd5264b976edd3db80f0d6`
  - `scripts/run_w52_bpe_wide_ffn_vs_deep_reinvest.py`: `31645679c42079438a904b0524ce024bbfaf5888a0fce7825f785d5931f4bb3a`
  - `src/tmt/model/w52_bpe_wide_ffn_vs_deep_reinvest.py`: `c01c5ec5fa2290c0463ef9ccc150883b791a2424136b11df5c4616a0b0778981`
  - `src/tmt/runtime/w52_bpe_wide_ffn_vs_deep_reinvest.py`: `1900b013c1a279ad80a72373db95b706bce46b6b2a2f67a3ac4c32a2f73bf370`
  - `test/runtime/test_w52_bpe_wide_ffn_vs_deep_reinvest.py`: `1307b6a8f9a0c4cb4ab600a0734297b0b77de0c52552f53fedf7e9f2d12f5280`
