> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w47-d41-i48-d52-keymatch-soft-e2e` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `f1efae4ee3c1b000ad7854ef66d6693f6d155521` *(Note 1 & validator remediation over `8294accc606fcbfdc6c2706d8cfa77b3cef412f7` and freeze `668b348c3b5da932f015a91eadb81949db4f620a`, based on `origin/mehdi/research-showcase` @ `431ee975883915220a5d00706916644236229444`; `6` Wave 47 files added, `0`-byte diff on Showcase; `0`-byte freeze diff on `docs/w47-d41-i48-d52-keymatch-soft-e2e-prereg.md`, `scripts/run_w47_keymatch_soft_e2e.py`, and `src/tmt/model/w47_keymatch_soft_e2e.py`; report lines `1..173` LF SHA-256 `f8a67265f3af58d944a27d7aae490c37a200b04c888ee710e523f44680b193e2` preserved byte-for-byte; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS` (`0 Critical / 0 High / 0 Medium / 0 Low`, `9/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W47-D41-I48-D52-KEYMATCH-SOFT-E2E`, `mcp:f3d670eb-bf92-426d-b168-73dba649c686`, `claudeAgent/claude-sonnet-5-5`, **`1980 passed in 742.63s (0:12:22)`** natively on Linux VPS CPU, plus `132 passed` under BOTH `umask 0077` `11.93s` & `umask 0022` `16.48s` VPS)

# PR Title: `D#41 × I#48 × D#52`: Content-Addressed Key-Matched Differentiable Soft Overwrite vs Static Hadamard Soft-KV (`83.72%` Ortho vs `50.03%` Keymatch, `14.80x` Variance, `n = 10`)

## Summary & Held-Out Results (`(9771001, 9771012, 9771023, 9771034, 9771045, 9771056, 9771067, 9771078, 9771089, 9771100)`, `n = 10`, `df = 9`, `1,875.88 s`)
Wave 47 (`feat/w47-d41-i48-d52-keymatch-soft-e2e`, diagnostic negative result) tests content-addressed key-matched differentiable soft-KV write routing (`gdn_soft_kv_e2e_keymatch`) against Wave 46's static Hadamard soft-KV (`gdn_soft_kv_e2e_ortho`), an intermediate ortho-erase ablation (`gdn_soft_kv_e2e_ortho_erase`), `pure_gdn`, `tmt0_global_attn` (`20,580 B` KV), and supervised `gdn_salience_kv_sup_inplace` on unified `A–P` overwrite recall (`:`/`:` vs `;` input cue disclosed in Note 1, `1,280` queries per lag, `2,560` pooled overwrite queries, `2`-doc non-overlapping held-out prose `3,363` transitions, training-only smoothed byte unigram **`4.849528671 BPB`**, bigram **`4.084264981 BPB`**; `1.9639%` backbone spread, `0.3292%` total spread):
1. **Static Hadamard Orthogonal Anchors Beat Content-Addressed Keymatch:** Static `gdn_soft_kv_e2e_ortho` (`768 B` KV) reaches **`83.72%`** beyond-window recall (`6.84%` Stale-4, `SD = 8.73 pp`, `0/10` seeds below `61.98%`, `3.501504 BPB`), and `gdn_soft_kv_e2e_ortho_erase` reaches **`75.62%`** (`10.62%` Stale-4, `SD = 17.40 pp`). By contrast, `gdn_soft_kv_e2e_keymatch` (`768 B` KV, `0` aux labels) drops to **`50.03%`** beyond-window (`15.39%` Stale-4, `3.511698 BPB`), with `6/10` seeds collapsing near chance (`21.88%–27.34%`) vs `4/10` high seeds (`77.86%–98.44%`, `SD = 33.57 pp`, `14.8002x` Ortho sample variance, `3.7203x` Ortho-erase variance).
2. **Registered Contrasts:** `Keymatch - Ortho` is `-33.70 pp` beyond-window (`95% CI [-56.72, -10.68]`, `raw p = 0.00906026`, `Holm p = 0.2782685`), `-32.93 pp` Latest-of-4 (`Holm p = 0.3045871`), and `+8.55 pp` Stale-4 (`Holm p = 0.7508558`). `Keymatch` achieves **`-0.115070 BPB`** lower prose than `tmt0_global_attn` (**`Holm p = 4.562348e-05`**) and **`-0.040988 BPB`** lower prose than `gdn_salience_kv_sup_inplace` (**`Holm p = 0.0004525341`**).

### Held-Out Recall, Overwrite Selectivity & 2-Doc Prose Table (`n = 10`, `df = 9`, `3,363` Scored Bytes)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond (`SD`, Range) | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Gain` vs Unigram) | Attn/KV / Rec B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `25.00%` | `24.38%` | `24.61%` | `25.39%` | `24.79%` (`1.86`, `21.09–27.34`) | `25.35%` | `24.80%` | `49.61%` | `3.454126` (`+1.395403`) | `0 / 384 B` |
| `tmt0_global_attn` | `2,546 / 15,187` | `49.45%` | `48.20%` | `48.67%` | `44.92%` | `47.27%` (`24.50`, `22.14–89.06`) | `44.45%` | `26.72%` | `58.67%` | `3.626767` (`+1.222761`) | `20,580 / 288 B` |
| `gdn_soft_kv_e2e_ortho` | `2,595 / 15,236` | `92.03%` | `86.09%` | `84.61%` | `80.47%` | **`83.72%`** (`8.73`, `61.98–91.41`) | **`84.57%`** | **`6.84%`** | **`91.56%`** | `3.501504` (`+1.348024`) | `768 / 240 B` |
| `gdn_soft_kv_e2e_ortho_erase` | `2,596 / 15,237` | `84.92%` | `78.44%` | `75.62%` | `72.81%` | `75.62%` (`17.40`, `28.91–89.06`) | `75.35%` | `10.62%` | `85.08%` | `3.495295` (`+1.354234`) | `768 / 240 B` |
| `gdn_soft_kv_e2e_keymatch` | `2,596 / 15,237` | `55.47%` | `51.33%` | `49.53%` | `49.22%` | `50.03%` (`33.57`, `21.88–98.44`) | `51.64%` | `15.39%` | `68.83%` | `3.511698` (`+1.337831`) | `768 / 240 B` |
| `gdn_salience_kv_sup_inplace` | `2,594 / 15,235` | `99.84%` | `99.14%` | `97.58%` | `94.69%` | `97.14%` (`0.95`, `95.57–98.44`) | `97.70%` | `0.78%` | `98.32%` | `3.552686` (`+1.296843`) | `888 / 240 B` |

### Key Registered Paired Holm Contrasts (`m = 40` Recall, `m = 5` Prose, `n = 10`, `df = 9`)
- `Keymatch - Ortho`: Beyond `-33.70 pp` (`[-56.72, -10.68]`, `raw p = 0.00906026`, `Holm p = 0.2782685`), Latest-4 `-32.93 pp` (`Holm p = 0.3045871`), Stale-4 `+8.55 pp` (`Holm p = 0.7508558`), Prose `+0.010193 BPB` (`Holm p = 0.957758`).
- `Keymatch - Ortho erase`: Beyond `-25.60 pp` (`[-51.39, +0.19]`, `raw p = 0.05136659`, `Holm p = 1`), Prose `+0.016403 BPB` (`Holm p = 0.6044553`).
- `Keymatch - Global attention`: Beyond `+2.76 pp` (`Holm p = 1`), Stale-4 `-11.33 pp` (`Holm p = 0.7508558`), Prose **`-0.115070 BPB`** (`Holm p = 4.562348e-05`, `0/10` seeds).
- `Keymatch - Supervised in-place`: Beyond `-47.11 pp` (`[-71.13, -23.09]`, `raw p = 0.001631385`, `Holm p = 0.06362402`), Prose **`-0.040988 BPB`** (`Holm p = 0.0004525341`).
- `Ortho erase - Ortho`: Beyond `-8.10 pp` (`Holm p = 1`), Prose `-0.006209 BPB` (`Holm p = 0.957758`).

## Cross-Family Audit & Scope Disclosures (`PASS`, `9/10`, `0/0/0/0`)
- `VPS-REAUDIT-CLAUDE-W47-D41-I48-D52-KEYMATCH-SOFT-E2E` closed ALL 5 prior findings (`0/0/0/0`, `0` blockers) without re-running held-out: Note 1 M1 delimiter role-cue disclosure (`:` vs `;`), L1 `RecursionError` guard on 200k-deep JSON, L2 strict trailer/manifest validation, L3 exact registered `int` per-arm `params`/`backbone_params` & bounded `< 1e6` prose NLL, L4 VPS (`1,959 -> 1,980 passed`) vs Host R WSL1 `test_optimizer_traces_once` reconciliation + `float32` `1e-5` parity boundary, `132/132` under BOTH `umask 0077` & `0022` VPS, and **`1980 passed in 742.63s (0:12:22)`** natively on Linux VPS CPU.

## Verified LF SHA-256 Manifest (`f1efae4ee3c1b000ad7854ef66d6693f6d155521`)
- **Freeze Commit:** `668b348c3b5da932f015a91eadb81949db4f620a` (Showcase base `431ee975883915220a5d00706916644236229444`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w47-d41-i48-d52-keymatch-soft-e2e`, untracked, verified in report; Holm max abs error `1.88e-13`):**
  - Untrained controls: `9e248e6c7e03ef9d82bb3b134d30de4c70d1849a745921776d66fedf652b3d52`
  - Frozen calibration: `d7488e5adf0f5472dda53700db9083ad2ef296aae7ccfe2aaa2b0d94b71d5b7b`
  - Single-use lock: `eeb6d97f0fae98af750ac33f97f0e052221ec45b988bf8d4e9244ec6da77cc9e`
  - Held-out journal: `97fbc427df8ba34766eef4a9ae33aa6fba802b5d03c5dba49cb2dd91d949c0ef`
  - Held-out payload: `60471b8833b3c8797c941a661a998e54251769075e2101d9f64bc812fe9af943`
- **Tracked HEAD Files (`f1efae4ee3c1b000ad7854ef66d6693f6d155521`, LF-normalized SHA-256):**
  - `docs/w47-d41-i48-d52-keymatch-soft-e2e-prereg.md`: `259aa3f44ce12d64f0523e108e221b6d4060f5bfa9662e33421baf5474d553df`
  - `docs/w47-d41-i48-d52-keymatch-soft-e2e.md`: `3257b0d1a79dc7e6814a18266a1a167678a0812cba4870378ad5c43f48e0fae6`
  - `scripts/run_w47_keymatch_soft_e2e.py`: `f79e3956da2d2a7672f41dccaa803294e032036fd4e591ffa59d3d25ecefdee4`
  - `src/tmt/model/w47_keymatch_soft_e2e.py`: `21c590226fdb01be59eb348fd1191497bf796cc136a26b7eb3e8e16f32869cfa`
  - `src/tmt/runtime/w47_keymatch_soft_e2e.py`: `88c0913b44f5c9152f01179221dbc471630516cc022c6ffc6d39fd89de9fa1a7`
  - `test/runtime/test_w47_keymatch_soft_e2e.py`: `8dd55f2a4904726697166479006785eb4fbd0c06e7abec7c07054f5c4213d03e`
