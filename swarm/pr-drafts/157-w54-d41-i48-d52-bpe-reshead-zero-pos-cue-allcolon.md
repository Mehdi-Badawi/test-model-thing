> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `aca2b855a2d7241a4488589ff36a1b7899fdb49a` *(freeze `9bddd71a621c128a85e4e895820a32671a7f1029`, based on `origin/mehdi/research-showcase` @ `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`; `6` Wave 54 files added, `0`-byte freeze diff on all `5` frozen files, `1`-file docs-only closure `+9/-5` vs `8e9b7377eb58c3d0ef724b9f150d324387dd92ae` preserving all `224` held-out table rows byte-identically; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `9.5/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W54-D41-I48-D52-BPE-RESHEAD-ZERO-POS-CUE-ALLCOLON`, `mcp:cb58d0e2-fb6f-42d5-9e36-979fe7d0e171`, `claudeAgent/claude-sonnet-5-5`, **`2557 passed in 786.54s (0:13:06)`** natively on Linux VPS CPU, plus `210 passed in 51.41s` under `umask 0077` & `210 passed in 50.68s` under `umask 0022`)

# PR Title: `D#41 × I#48 × D#52`: Real `V = 1,025` BPE Tied `ResHead` & Hadamard Soft-KV Under True Zero-Positional-Cue All-Colon Recall (`0/6` Pass `60%`, `ResHead S16` `40.87%` Carried by `2/8` Seeds at `3.4049 BPB` / `-45.17%` Params, `n = 8`)

## Summary & Held-Out Results (`(9992001, 9992012, 9992023, 9992034, 9992045, 9992056, 9992067, 9992078)`, `n = 8`, `df = 7`, `1,777.25 s`)
Wave 54 (`feat/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon`) tests Wave 51's parameter-halved BPE `ResHead S16` and Hadamard Soft-KV arms under the Wave 53 true zero-delimiter AND zero-positional-cue exchangeable all-colon control (`1,463` scored held-out BPE targets across `3,374` UTF-8 bytes / `1,474` total sequence tokens, training-only BPE `V = 1,025` / `768` merges, add-0.5 unigram `4.8640 BPB` and contextual bigram `4.0892 BPB`; two workers `nice 10`):
1. **Honest Negative Result — `0/6` Arms Meet the `60%` Joint Criterion Without Positional Cues:** Under uniform exchangeable episode layouts with no delimiter cue and no fixed-lag/stride grid, every beyond-window paired recall contrast has `Holm p = 1` except `Soft S16 - Pure GDN` (negative `-0.78 pp`, `Holm p = 0.4579`). For `ResHead S16`, `6/8` seeds collapsed to `~24%–27%` near chance, while `2/8` breakthrough seeds (`9992067` at `826/826 = 100.00%` and `9992023` at `72.14%`) carried its `40.87% ± 28.89 pp` mean.
2. **Prose Non-Inferiority & Registered Recall-Preservation Pass Qualification:** `ResHead S16` achieved `3.4049 ± 0.0385 BPB` at `-45.17%` fewer trainable parameters than untied `Soft S16` (`17,268` vs `31,492`), passing prose non-inferiority vs `Full tied S16` (`-0.0470 BPB`, paired 90% upper endpoint `+0.0011 < +0.05`), while prose gains over `Soft S16` (`-0.1021`, `raw p = 0.0076`) and `Hard S8` (`-0.1112`, `raw p = 0.0085`) both landed at `Holm p = 0.0686`. The registered `ResHead` mean-recall-preservation check (`+16.43 pp` vs `Soft S16`, `+7.29 pp` vs `Full tied S16`) is explicitly qualified as **vacuous near chance** because `6/8` to `8/8` seeds collapsed on every arm.
3. **Dual Key-Blind Positional Controls:** On `4,096` control episodes (`3,231` beyond-window), the colon-position-only reader scored `24.45%` and the fitted full-context key-blind reader scored **`27.76%`** (`<= 30%` ceiling). The cutoff-aware modal predictor (`lag > 24`) scored **`30.89%`** (`998/3,231` beyond-window, `24.39%` overall, `<= 35%` ceiling; conditional Bayes `31.68%`; analytical pigeonhole lower bound `31.32%`, `31.28%` on sampled contexts, SE `~0.8 pp`).

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,374` Bytes / `1,463` BPE Targets)
| Arm | Params (Total / BB) | `In <=24` | `Mid 25-64` | `Far 65-104` | `Deep 105-156` | Beyond-Window (`± SD`) | Latest-4 | Stale-4 | Latest-2 | Prose BPB | Seeds `<40%` | State (Att / Rec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Pure GDN` | `31,087 / 1,334` | `24.74%` | `24.99%` | `25.38%` | `25.47%` | `25.22% ± 0.51 pp` | `25.22%` | `24.66%` | `50.61%` | `3.5574` | `8/8` | `0 / 448 B` |
| `Hard S8` | `31,071 / 1,318` | `25.65%` | `23.68%` | `25.45%` | `23.81%` | `24.23% ± 1.03 pp` | `24.93%` | `25.44%` | `50.37%` | `3.5161` | `8/8` | `848 / 156 B` |
| `Soft S8` | `31,072 / 1,319` | `27.12%` | `27.90%` | `29.26%` | `28.44%` | `28.51% ± 6.73 pp` | `27.78%` | `24.41%` | `52.76%` | `3.5559` | `7/8` | `728 / 156 B` |
| `Soft S16` | `31,492 / 1,739` | `23.69%` | `23.57%` | `24.46%` | `25.65%` | `24.44% ± 0.82 pp` | `24.68%` | `25.29%` | `49.80%` | `3.5070` | `8/8` | `2,168 / 156 B` |
| `Full tied S16` | `16,117 / 1,739` | `31.59%` | `33.30%` | `33.69%` | `33.84%` | `33.58% ± 21.96 pp` | `33.47%` | `22.56%` | `55.37%` | `3.4519` | `7/8` | `2,168 / 156 B` |
| `ResHead S16` | `17,268 / 1,739` | **`40.24%`** | **`39.44%`** | **`41.59%`** | **`42.09%`** | **`40.87% ± 28.89 pp`** | **`40.58%`** | **`20.34%`** | **`60.25%`** | **`3.4049`** | `6/8` | `2,168 / 156 B` |

## Cross-Family Audit & Scope Disclosures (`APPROVED`, `9.5/10`, `0/0/0/0`)
- **Multi-Variable Contrast Disclosure & Errata:** `S16` vs `S8` co-varies slot count and key width (`8 × 10` to `16 × 16`) alongside `+420` backbone parameters, so those contrasts bundle capacity and key dimension. As documented in the report, the frozen preregistration at `9bddd71a` retains the cosmetic character typo `Gauss?Legendre` byte-identically.
- **Audit Verification:** `VPS-REAUDIT-CLAUDE-W54` independently verified all `M1` & `L2–L5` closures, `0`-byte freeze diff `9bddd71a`, `1`-file docs diff `8e9b7377..aca2b855` with all `224` table rows byte-identical, `6`-file diff vs `3c28e2cd`, `6/6` LF digests (`0` CR), `210 passed in 51.41s` (`umask 0077`), `210 passed in 50.68s` (`umask 0022`), and **`2557 passed in 786.54s (0:13:06)`** natively on Linux VPS CPU (`test_optimizer_traces_once` passed cleanly on VPS).

## Verified LF SHA-256 Manifest (`aca2b855a2d7241a4488589ff36a1b7899fdb49a`)
- **Freeze Commit:** `9bddd71a621c128a85e4e895820a32671a7f1029` (direct child of Showcase `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`).
- **Held-Out Artifacts (Host R untracked in `/var/tmp/tmt-w54-...-r2`, Holm max abs error `3.33e-16`):**
  - `held_out.rows.jsonl`: `06e91445c4754f3003a32d48adc3330428162adf78d4cc46deabeeb1dcb8c3c5`
  - `held_out.json`: `2c76a3ea5f3f9684834016359adf71b43f70bffff9ba5e9fa0481e10d8fe0d63`
- **Tracked HEAD Files (`aca2b855a2d7241a4488589ff36a1b7899fdb49a`, LF-normalized SHA-256, `0` CR):**
  - `docs/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon-prereg.md`: `0ccf01c9adc51ef67ea0a6c49809c76edf5918cd374e264c1d6685acbc397ecd`
  - `docs/w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon.md`: `49420714f674b2eda9c23698ffc7ed000e0c4a7978120d4fb6da10607d966307`
  - `scripts/run_w54_bpe_reshead_zero_pos_cue_allcolon.py`: `caba947b43200a3c6b3b1084c9817aefc4bd7e47699bab10145c91c80d7ecf5b`
  - `src/tmt/model/w54_bpe_reshead_zero_pos_cue_allcolon.py`: `13b271285fca558047780b77d25a03711f4d29d25cf350ecd47ad8280190507d`
  - `src/tmt/runtime/w54_bpe_reshead_zero_pos_cue_allcolon.py`: `dc33661dbc66dcce69b4b986e9e3db80527c01b6569f5fe2c9d510fbdb1a3107`
  - `test/runtime/test_w54_bpe_reshead_zero_pos_cue_allcolon.py`: `c7b471d0d3a998ffbfcd148c54ad358eeb5476d5d9eb16f04ef89883d8c47bea`
