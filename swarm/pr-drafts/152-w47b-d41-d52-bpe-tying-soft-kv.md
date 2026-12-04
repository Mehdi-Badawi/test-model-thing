> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w47b-d41-d52-bpe-tying-soft-kv` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `f7f03ffa8fbecf4026ade6cb21d44a89d2632d8a` *(Note 1 & validator/framing remediation over `8cc20fa8cc9277410810bc35576fd35ab63c96ea` and freeze `4017e742ea0af67890e49446163f1744e04b17d3`, based on `origin/mehdi/research-showcase` @ `431ee975883915220a5d00706916644236229444`; `6` Wave 47B files added, `0`-byte diff on Showcase; `0`-byte freeze diff on `docs/w47b-d41-d52-bpe-tying-soft-kv-prereg.md`, `scripts/run_w47b_bpe_tying_soft_kv.py`, and `src/tmt/model/w47b_bpe_tying_soft_kv.py`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `8.5/10`, `0` blockers)** (`VPS-REAUDIT-CODEX-W47B-D41-D52-BPE-TYING-SOFT-KV`, `mcp:5172c571-30f6-4a61-87b9-0f3aa8ffd0ef`, `codex/gpt-6.2-sol`, **`1992 passed in 774.37s (0:12:54)`** natively on Linux VPS CPU, plus `144 passed` under BOTH `umask 0077` `45.44s` & `umask 0022` `46.95s` VPS)

# PR Title: `D#41 × I#48 × D#52`: Real `V = 1025` BPE Weight-Tying & Decoupled Low-Rank Head With Label-Free Orthogonal Soft-KV (`85.94%` Untied, `80.86%` Decoupled, `3.4431` Full-Tied BPB, `n = 8`)

## Summary & Held-Out Results (`(9881001, 9881012, 9881023, 9881034, 9881045, 9881056, 9881067, 9881078)`, `n = 8`, `df = 7`, `1,747.74 s` / `29.1 min`)
Wave 47B (`feat/w47b-d41-d52-bpe-tying-soft-kv`) combines real training-only `V = 1025` BPE (`768` merges, tokenizer LF SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`) with label-free orthogonal Hadamard soft-KV (`728 B` KV carry, `0` auxiliary labels across all `6` arms; `1,024` queries per lag, `2,048` pooled overwrite queries, `2`-doc non-overlapping held-out prose `3,374` scored bytes / `1,474` BPE tokens across `11` paragraphs after `1` overlap exclusion, training-only smoothed byte unigram **`4.864044 BPB`**, bigram **`4.089213 BPB`**; `1.1372%` backbone spread across arms `1–5`, `0.0322%` total spread between untied `31,072` & reinvested `31,062`):
1. **Backbone-Matched Soft-KV Wins (`8–0`):** `gdn_soft_kv_untied` reaches **`85.94%`** beyond-window recall (**`+62.08 pp`** vs `pure_gdn_untied` `23.86%`, **`Holm p = 1.27903e-08`**, `8/8` seeds) with `2.98 pp` SD; `gdn_soft_kv_tied_decoupled` (`16,834` params, `-45.8%` vs untied) reaches **`80.86%`** (**`+55.24 pp`** vs `pure_gdn_tied_decoupled` `25.62%`, **`Holm p = 0.00125806`**, `8/8` seeds).
2. **Question A (Tying Recall Interference vs Prose Trade-Off):** Against `untied` (`85.94%`, `3.573856 BPB`), `tied_full` (`15,697` params) drops to `72.98%` (`-12.96 pp`, `95% CI [-24.35, -1.57]`, `Holm p = 1`) and `tied_decoupled` (`16,834` params) hits `80.86%` (`-5.08 pp`, `95% CI [-18.21, +8.06]`, `Holm p = 1`) — both inconclusive under the registered `±10 pp` / Holm rule while raising seed SD (`12.80 pp` / `14.71 pp` vs `2.98 pp`). On prose, `tied_full` improves BPB to **`3.443088`** (**`-0.130768 BPB`** vs untied `Holm p = 0.0183002`, **`-0.170320 BPB`** vs decoupled `Holm p = 0.0105342`).
3. **Question B (Depth Reinvestment Negative Result):** Reinvesting the `15.4k` tying savings into a deeper stack (`gdn_soft_kv_tied_decoupled_reinvested`, `31,062` params) loses on both recall (`53.68%`, `-32.26 pp` vs untied `Holm p = 0.902`, `4/8` chance-collapsed seeds `23.18%–30.47%` vs `4/8` high `63.28%–90.36%`, `7–1` vs pure untied losing `9881045`) and prose (`3.650225 BPB`, `+0.076369` vs untied `Holm p = 0.156`). Neither Question B win condition holds (directly motivating Wave 49 & Wave 52).

### Held-Out Recall, Overwrite Selectivity & 2-Doc BPE Prose Table (`n = 8`, `df = 7`, `3,374` Scored Bytes / `1,474` BPE Tokens)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond (`SD`) | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Gain` vs Unigram) | Attn/KV / Rec B | Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `1,334 / 31,087` | `26.07%` | `21.68%` | `25.59%` | `24.32%` | `23.86%` (`1.92`) | `25.44%` | `24.95%` | `50.20%` | `3.611286` (`+1.252758`) | `0 / 448 B` | No |
| `pure_gdn_tied_decoupled` | `1,334 / 16,849` | `24.80%` | `24.90%` | `25.39%` | `26.56%` | `25.62%` (`2.24`) | `25.68%` | `24.56%` | `51.12%` | `3.633289` (`+1.230755`) | `0 / 448 B` | No |
| `gdn_soft_kv_untied` | `1,319 / 31,072` | `94.43%` | `89.55%` | `86.33%` | `81.93%` | **`85.94%`** (`2.98`) | **`87.21%`** | **`6.15%`** | **`92.87%`** | `3.573856` (`+1.290188`) | `728 / 156 B` | **Yes** |
| `gdn_soft_kv_tied_full` | `1,319 / 15,697` | `86.43%` | `78.32%` | `70.70%` | `69.92%` | `72.98%` (`12.80`) | `75.29%` | `10.60%` | `84.81%` | **`3.443088`** (`+1.420956`) | `728 / 156 B` | **Yes** |
| `gdn_soft_kv_tied_decoupled` | `1,319 / 16,834` | `90.92%` | `83.89%` | `80.27%` | `78.42%` | **`80.86%`** (`14.71`) | `81.69%` | `8.94%` | `88.43%` | `3.613408` (`+1.250636`) | `728 / 156 B` | **Yes** |
| `gdn_soft_kv_tied_decoupled_reinvested` | `15,547 / 31,062` | `59.96%` | `56.64%` | `53.12%` | `51.27%` | `53.68%` (`30.17`) | `54.93%` | `16.31%` | `70.85%` | `3.650225` (`+1.213819`) | `728 / 644 B` | No |

### Key Registered Paired Holm Contrasts (`m = 72` Recall, `m = 9` Prose, `n = 8`, `df = 7`)
- `Untied - Pure untied`: Beyond **`+62.08 pp`** (`Holm p = 1.27903e-08`), Latest-4 `+61.77 pp` (`5.82486e-08`), Stale-4 `-18.80 pp` (`0.000221028`), Latest-2 `+42.68 pp` (`9.0981e-07`), Prose `-0.037430 BPB` (`Holm p = 0.72272`).
- `Decoupled - Pure decoupled`: Beyond **`+55.24 pp`** (`Holm p = 0.00125806`), Latest-4 `+56.01 pp` (`0.000344236`), Stale-4 `-15.62 pp` (`0.000582216`), Latest-2 `+37.30 pp` (`0.000173103`).
- `Full - Untied`: Beyond `-12.96 pp` (`[-24.35, -1.57]`, `raw p = 0.0311`, `Holm p = 1`), Prose **`-0.130768 BPB`** (`[-0.1970, -0.0646]`, `Holm p = 0.0183002`).
- `Decoupled - Full`: Beyond `+7.88 pp` (`[-10.69, +26.45]`, `Holm p = 1`), Prose **`+0.170320 BPB`** (`[+0.0938, +0.2469]`, `Holm p = 0.0105342`).
- `Reinvested - Untied`: Beyond `-32.26 pp` (`[-57.21, -7.30]`, `raw p = 0.0184`, `Holm p = 0.902073`), Prose `+0.076369 BPB` (`Holm p = 0.156167`).

## Cross-Family Audit & Scope Notes (`PASS WITH FINDINGS`, `8.5/10`, `0/0/0/1`)
- `VPS-REAUDIT-CODEX-W47B-D41-D52-BPE-TYING-SOFT-KV` closed ALL prior `0/0/2/2` items (M1 revised-vs-lag count invariants, exact `TokenModel(arm)` `int` param pinning, `[0-9a-f]{64}` corpus SHA-256 & BPE `1,025`/`768`/`1,474`/`3,374` checks; M2 accurate `8-0`/`7-1` opening & registered Q1/Q2 framing; L1 `100k` `RecursionError` -> `JournalError` & `5e-324` timing rejection; L2 exact `155.1–251.7 s` train / `162.7–263.1 s` wall reinvested timing in Note 1), passed `144/144` under BOTH `umask 0077` (`45.44s`) & `umask 0022` (`46.95s`), and passed **`1992 passed in 774.37s (0:12:54)`** natively on Linux VPS CPU.
- **Single Non-Blocking Low Remaining (`0` blockers):** Extreme forged prose byte counts (`10**400`) or extreme `nll_nats=1e300` raise `OverflowError` during BPB/paired-variance math before corpus comparison (`still aborts audit`).

## Verified LF SHA-256 Manifest (`f7f03ffa8fbecf4026ade6cb21d44a89d2632d8a`)
- **Freeze Commit:** `4017e742ea0af67890e49446163f1744e04b17d3` (Showcase base `431ee975883915220a5d00706916644236229444`).
- **Held-Out Artifacts (Host R untracked, verified in report; Holm max abs error `3.17e-13`):**
  - `controls.json`: `d2e0e5413c938907f56f45cf72223bfbd273173437d7263aa24a3e25aff30919`
  - `dev-b.json`: `3b1128a8fe276e0c7350c303a65e9f716057082701f7a6c147cd91a47d9529b2`
  - `held_out_w47b.lock`: `f0c8b76f90e156ff7c348a9cf7131d0f964bd18885a199083ecd7914aeebc5a4`
  - `held_out.rows.jsonl`: `f741b951fd6a14d173a47824767736b15f76b188c48815d11272cd03ec41276a`
  - `held_out.json`: `4ff861b89934d3b7a4baed8198c77d27c2f543a9eb0435a097b1759a2a757aa8`
  - `held-run.log`: `942ea21a1cff1c7cb08be5217a1bf61508f3aba247b5a543fff064bf0a42fc4a`
- **Tracked HEAD Files (`f7f03ffa8fbecf4026ade6cb21d44a89d2632d8a`, LF-normalized SHA-256):**
  - `docs/w47b-d41-d52-bpe-tying-soft-kv-prereg.md`: `c435f3c6f7f4adbf0f2fdc2dde7ca10c0b4c380281cbe6fb2942cbd13b366f74`
  - `docs/w47b-d41-d52-bpe-tying-soft-kv.md`: `f941e3947d91d60c0639621e85e9e9d7a4b161e86b47c9b3ff8fc04571497ecf`
  - `scripts/run_w47b_bpe_tying_soft_kv.py`: `2b8b833c765911ce2464a0b464de1b802e70f927e52703fd51118fa4e2b4cffd`
  - `src/tmt/model/w47b_bpe_tying_soft_kv.py`: `d9d0da7ed9c8be2bdb9a0b223a1630ce0c36c7062fadac460380b22b8d48bec6`
  - `src/tmt/runtime/w47b_bpe_tying_soft_kv.py`: `77e964bb2fe71d4f972c4c3bdcab89b40edea7a8e5fe65ee77cf37c3e63aec40`
  - `test/runtime/test_w47b_bpe_tying_soft_kv.py`: `c63fbe5dfd9e96d98cd794993061fdf38229bd73407df8f4270049e4864e4276`
