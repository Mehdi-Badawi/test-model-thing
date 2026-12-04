> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `23a19cdb2a905b02643824f853b4eb530a7f9733` *(freeze `2d1a90934abd985d565d6740f301c1e8cef27070`, based on `origin/mehdi/research-showcase` @ `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`; `6` Wave 53 files added, `0`-byte freeze diff on `prereg`, `script`, and `model`, `3`-file remediation diff vs `d97a9658` preserving all held-out figures verbatim; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low` cosmetic wording note, `9/10`, `0` blockers)** (`VPS-REAUDIT-CODEX-W53-D41-I48-D52-ZERO-POS-CUE-JITTERED-ALLCOLON`, `mcp:ee5e710d-222d-4a77-bbd7-4bac7df57598`, `codex/gpt-6.2-sol`, **`2705 passed in 759.27s (0:12:39)`** natively on Linux VPS CPU, plus `358 passed` under BOTH `umask 0077` `33.39s` & `umask 0022` `33.42s` VPS)

# PR Title: `D#41 × I#48 × D#52`: True Zero-Delimiter AND Zero-Positional-Cue Exchangeable All-Colon Recall (`0/5` Label-Free Arms Pass `60%`, Supervised In-Place `71.94%`, Dual Key-Blind Controls `28.07%` / `32.08%`, `n = 8`)

## Summary & Held-Out Results (`(9951001, 9951012, 9951023, 9951034, 9951045, 9951056, 9951067, 9951078)`, `n = 8`, `df = 7`, `2,270.61 s`)
Wave 53 (`feat/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon`) removes BOTH the `:` vs `;` delimiter cue AND every fixed-lag / stride-3 positional-grid cue (`4,800/4,800` in W48/W50/W51) by making binding positions uniform, non-overlapping, and exchangeable across `12` `K:V` writes per episode (`1,125` updates, `2` workers `nice 10`, `3,363` scored held-out prose transitions, training-only unigram **`4.849529 BPB`**, bigram **`4.084265 BPB`**):
1. **Preregistered Claim Outcome (`not supported` Without Positional Cues):** Removing positional cues collapsed all label-free arms below `60%` beyond-window recall: `gdn_soft_kv_e2e_s16` averaged **`37.01%`** (`6/8 < 40%`, driven by two breakthrough seeds `71.9%`/`62.1%`, `37.2%` on `1` seed, `5` near `25%`), `tmt0_global_attn` **`38.44%`** (`6/8 < 40%`, `93.4%` on `9951045`), `gdn_soft_kv_e2e_s8` **`25.35%`** (`8/8`), `gdn_soft_kv_e2e_s16_bal` **`25.53%`** (`8/8`), and `pure_gdn` **`24.67%`** (`8/8`). No label-free contrast had `Holm p < 1`.
2. **Supervised Ceiling Proves Learnability (`71.94%`):** `gdn_salience_kv_sup_inplace_s16` reached **`71.94%`** beyond-window recall (`0/8 < 40%`, weakest seed `43.7%`, `77.81%` latest-4 vs `8.81%` stale-4), beating `S8` by **`+46.60 pp`** (`Holm p = 0.0023`), `bal S16` by **`+46.42 pp`** (`Holm p = 0.0028`), and `S16` by `+34.94 pp` (`raw p = 0.0048`, `Holm p = 0.367`).
3. **Dual Key-Blind Positional Controls:** The registered two-family key-blind gate (`colon-position` and `full-context-minus-query-key`) scored **`1,054/4,096 = 25.73%`** overall and **`904/3,220 = 28.07%`** beyond-window (`<= 30%`, vs `95.31%` on W48). Conditioning on `lag > 24` alone raises a lag-filtered latest-binding majority reader to **`1,033/3,220 = 32.08%`** on the registered control set (`1,013/3,248 = 31.19%` on a second independent synthetic set; `31.70%` in independent audit probe), showing why near-30% means without seed stability represent chance/marginal symmetry breaking.

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,363` Scored Bytes)
| Arm | Params (BB / Total) | `In <=24` | `Mid 25-64` | `Far 65-104` | `Deep 105-156` | Beyond-Window | Latest-4 | Stale-4 | Latest-2 | Prose BPB | Seeds `<40%` | KV / State |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `25.19%` | `24.31%` | `24.07%` | `25.80%` | `24.67%` | `24.29%` | `25.95%` | `49.73%` | **`3.481064`** | `8/8` | `0 B` |
| `tmt0_global_attn` | `2,545 / 15,186` | `37.13%` | `38.25%` | `37.82%` | `39.33%` | `38.44%` | `35.62%` | `25.17%` | `55.44%` | `3.627364` | `6/8` | `20,580 B` |
| `gdn_soft_kv_e2e_s8` | `2,595 / 15,236` | `25.99%` | `26.03%` | `25.33%` | `24.30%` | `25.35%` | `25.56%` | `25.32%` | `51.00%` | `3.514738` | `8/8` | `768 B` |
| `gdn_soft_kv_e2e_s16` | `2,595 / 15,236` | `37.40%` | `36.94%` | `35.91%` | `38.36%` | `37.01%` | `37.28%` | `20.90%` | `59.67%` | `3.511919` | `6/8` | `1,536 B` |
| `gdn_soft_kv_e2e_s16_bal` | `2,595 / 15,236` | `25.88%` | `24.75%` | `25.32%` | `26.96%` | `25.53%` | `25.37%` | `24.29%` | `51.37%` | `3.498637` | `8/8` | `1,536 B` |
| `gdn_salience_kv_sup_inplace_s16` | `2,594 / 15,235` | **`86.13%`** | **`79.03%`** | **`71.54%`** | **`61.93%`** | **`71.94%`** | **`77.81%`** | **`8.81%`** | **`85.11%`** | `3.591286` | **`0/8`** | `1,592 B` |

## Cross-Family Audit & Scope Disclosures (`PASS WITH FINDINGS`, `9/10`, `0/0/0/1`)
- **Multi-Variable Contrast Disclosure:** As documented in [`docs/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon.md`](../docs/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon.md), `S16` vs `S8` co-varies slot count (`16` vs `8`) with routing width (`16-D` vs `10-D`, `model:198`), and `balanced S16` vs `S16` co-varies the balance regularizer (`0.05` vs `0`) with the write-gate offset (`-0.4` vs `-1.2`, `model:30`), so those comparisons measure combined configuration effects rather than single-factor ablations. *(Sole non-blocking cosmetic Low from `VPS-REAUDIT-CODEX-W53`: line 30's results bullet uses `"balance regularizer"` shorthand whereas the Contrasts & Decisions sections state the combined configuration change.)*
- **Audit Verification:** `VPS-REAUDIT-CODEX-W53` independently verified `0`-byte freeze diff `2d1a9093` on `prereg`/`script`/`model`, `3`-file remediation diff `d97a9658..23a19cdb`, `6`-file Showcase diff vs `3c28e2cd`, `6/6` LF digests, closure of `H1`/`M1`/`M2`/`L1`/`L2` (wall cap `0 < wall_seconds <= 2400`, consistent `JournalError` in evidence mode, `S8` `207/788 = 26.27%`, `pure_gdn` counts, reader probes `1,033/3,220` & `1,013/3,248`), `358 passed` under BOTH `umask 0077` (`33.39s`) & `umask 0022` (`33.42s`), and **`2705 passed in 759.27s (0:12:39)`** natively on Linux VPS CPU.

## Verified LF SHA-256 Manifest (`23a19cdb2a905b02643824f853b4eb530a7f9733`)
- **Freeze Commit:** `2d1a90934abd985d565d6740f301c1e8cef27070` (direct child of Showcase `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`).
- **Held-Out Artifacts (Host R untracked, verified in report & Host R `--mode audit`; Holm max abs error `3.55e-13`):**
  - `held_out.rows.jsonl`: `2bce5915aae5de3bd649595f2de95a0c9aa0730501824705126873e48fb92864`
  - `held_out.json`: `493f49378921c7d811532e31cdc26a5702eafade933374443ba7aabf9617eeea`
- **Tracked HEAD Files (`23a19cdb2a905b02643824f853b4eb530a7f9733`, LF-normalized SHA-256, `0` CR):**
  - `docs/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon-prereg.md`: `b70e860b7cd74180a41d1f4fd6226b2fbd1ebd5b04eea2913154a522b58e4782`
  - `docs/w53-d41-i48-d52-zero-pos-cue-jittered-allcolon.md`: `55a2213de379dfe3a0036fe5515a243fe5dd76d972b91aea04fdc4c5bc6eb346`
  - `scripts/run_w53_zero_pos_cue_jittered_allcolon.py`: `4d65b35785c38639c27377db17acdd6414d1e6d3522a39b4bb149a4a10ea4e42`
  - `src/tmt/model/w53_zero_pos_cue_jittered_allcolon.py`: `86feb41f84dae1f0b558ccf8012dc314c5fc30b8d047270914f175d1bed0af54`
  - `src/tmt/runtime/w53_zero_pos_cue_jittered_allcolon.py`: `82a08ce88c2c7f70a941a374809a47d03fc9a134ca9d415a62fe0fbe9608dab2`
  - `test/runtime/test_w53_zero_pos_cue_jittered_allcolon.py`: `37bbb83ba28141e4eab78ce294d4b6452bcdf735c4c0b786f5400d9100a61750`
