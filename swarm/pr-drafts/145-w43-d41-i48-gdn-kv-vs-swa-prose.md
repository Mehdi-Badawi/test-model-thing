> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w43-d41-i48-gdn-kv-vs-swa-prose` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `0e36ecd3363e3ab2d815152a376880dfedb6deb9` *(remediation commit over `4dd900300ec42049b4ac92db6b545a6742717417`, freeze `c919d45c026288c6042e7ad1a55c082872aed676`, based on `origin/mehdi/research-showcase` @ `431ee975883915220a5d00706916644236229444`; `6` Wave 43 files added, `0`-byte diff on Showcase; `0`-byte diff vs freeze `c919d45c` on all 4 prereg/model/runtime/script files; report lines `1..111` `77ab3c1e...` preserved byte-for-byte; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `10/10`)** (`VPS-REAUDIT-CLAUDE-W43-D41-I48-GDN-KV-PROSE`, `mcp:launch:e09f962909487ea81c807b39aeb53df68b94649b4caf34d7bd50cb6c0e744ce0`, `claudeAgent/claude-sonnet-5-5`, **`1,926 passed, 0 failed, 0 skipped in 750.61s (12m30s)`** natively on VPS Linux CPU under default `umask 0077` incl. `test_optimizer_traces_once` & `#131` `renameat2`, plus `78/78` under both `umask 0077` & `umask 0022`)

# PR Title: `D#41 × I#48 × D#52`: Parameter-Matched `GDN + SalienceKV` vs `TMT0 + SWA + SalienceKV` Joint Long-Lag Recall & Sub-Bigram Prose (`n = 8`)

## Summary & Held-Out Results (`(8437001, 8437012, 8437023, 8437034, 8437045, 8437056, 8437067, 8437078)`, `n = 8`, `df = 7`, `1,286.00 s` / `21.43 min`)
Wave 43 (`feat/w43-d41-i48-gdn-kv-vs-swa-prose`) directly answers `jrz97619761`'s `D#41` / `I#48` question across six parameter-matched architectures (`1.9654%` backbone spread `2,544–2,594`, `0.3293%` total spread `15,185–15,235`, both within the `2.00%` cap) evaluated jointly on synthetic long-lag recall (`1,024` probes/lag across `@16`, `@48`, `@80`, `@128`) and unseen held-out technical prose (`2,301` transitions across `8` unseen paragraphs, `0` overlap exclusions; training-only add-0.5 smoothed byte-unigram **`4.739504173 BPB`**, bigram **`3.969212253 BPB`**, joint prose cutoff `4.239504173 BPB`; `264` untrained control checks max `35.94% < 45%`).

### Held-Out Recall, Prose BPB, State & Throughput Table (`n = 8`, `df = 7`)
| Arm | Backbone / Total Params | `@16` | `@48` | `@80` | `@128` | Prose BPB (`+Gain` vs Unigram) | Peak Attn/KV / Rec B | Stream tok/s | Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `24.71%` | `21.00%` | `23.54%` | `23.63%` | `3.348021` (`+1.391483`) | `0 / 384 B` | `560.0` | No |
| `gdn_salience_kv` | `2,594 / 15,235` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`3.437877`** (`+1.301627`) | **`1,524 / 240 B`** | `395.0` | **Yes** |
| `tmt0_swa` | `2,544 / 15,185` | `100.00%` | `25.10%` | `24.71%` | `27.73%` | `3.523271` (`+1.216233`) | `2,656 / 288 B` | `761.6` | No |
| `tmt0_swa_salience_kv` | `2,592 / 15,233` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `3.501113` (`+1.238392`) | `4,128 / 288 B` | `488.6` | **Yes** |
| `tmt0_global_attn` | `2,544 / 15,185` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `3.488725` (`+1.250779`) | `20,576 / 288 B` | `769.1` | **Yes** |
| `tmt0_linear_attn_salience_kv` | `2,592 / 15,233` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `3.509165` (`+1.230339`) | `4,568 / 288 B` | `441.1` | **Yes** |

### Key Registered Paired Holm Contrasts (`m = 40` Recall, `m = 10` Prose, `n = 8`, `df = 7`)
- **Four Joint Winners (`100.00%` across `@16/@48/@80/@128` + strictly sub-bigram prose):** `gdn_salience_kv`, `tmt0_swa_salience_kv`, `tmt0_global_attn`, and `tmt0_linear_attn_salience_kv` all achieved `100.00%` across all four lags, beating `pure_gdn` (`21.00%–24.71%`) and `tmt0_swa` at `@48/@80/@128` (`+72.27` to `+75.29 pp`, `p_holm <= 2.74888e-09`), whereas `tmt0_swa` held `100.00%` inside its window (`@16`) and collapsed to chance (`24.71%–27.73%`) beyond it.
- **Memory Footprint Advantage:** `gdn_salience_kv` (`1,524 B` persistent attention/KV state over a 256-byte stream) uses **`63.1%` less attention/KV state** than `tmt0_swa_salience_kv` (`4,128 B`), `66.6%` less than `tmt0_linear_attn_salience_kv` (`4,568 B`), and **`92.6%` less** than `tmt0_global_attn` (`20,576 B`).
- **Held-Out Prose Contrasts (`m = 10`, `df = 7`):**
  - `pure_gdn - tmt0_swa`: **`-0.175250 BPB`** (`raw p = 0.00048721`, **`p_holm = 0.0048721`**).
  - `gdn_salience_kv - tmt0_swa`: **`-0.085394 BPB`** (`raw p = 0.00530026`, **`p_holm = 0.0424021`**).
  - `gdn_salience_kv - tmt0_linear_attn_salience_kv`: **`-0.071288 BPB`** (`raw p = 0.00660161`, **`p_holm = 0.0462113`**).
  - `gdn_salience_kv - pure_gdn`: **`+0.089856 BPB`** (`raw p = 0.00245226`, **`p_holm = 0.0220704`** — adding the KV bank trades `+0.0899 BPB` on prose relative to devoting all matched capacity to recurrence).
  - `gdn_salience_kv - tmt0_swa_salience_kv`: `-0.063235 BPB` (`raw p = 0.0672725`, `p_holm = 0.336363`).
  - `gdn_salience_kv - tmt0_global_attn`: `-0.050848 BPB` (`raw p = 0.0452623`, `p_holm = 0.271574`).

## Cross-Family Audit & Scope Disclosures (`APPROVED`, `10/10`, `0/0/0/0`)
- **Remediation & Audit Verification:** Initial `VPS-AUDIT-CLAUDE-W43` flagged `0/0/0/2` (unequal auxiliary supervision framing + `umask 0077` `test_artifact_root_security[safe]`). `R-W43-FIX` (`0e36ecd3`) added `Note 1 — Post-audit remediation` and `root.chmod(0o755)` in the safe test fixture without touching the freeze code (`0`-byte diff vs `c919d45c` on prereg, model, runtime, script). `VPS-REAUDIT-CLAUDE-W43` independently closed L1 & L2 with **`0 Crit / 0 High / 0 Med / 0 Low` (`APPROVED 10/10`)**, verifying **`1,926 passed, 0 failed, 0 skipped in 750.61s`** natively on VPS Linux CPU under default `umask 0077` (`78/78` targeted under both `0077` & `0022`).
- **Scope Caveats:** Wave 43 retains Wave 42's supervised synthetic recall setup (`address` and `salience` supervision enters training only, and `pure_gdn` / `tmt0_swa` / `tmt0_global_attn` vs `*_salience_kv` differ in auxiliary loss terms as disclosed in Note 1; `100%` recall ceiling limits separation among the four passing readers; prose uses one technical held-out document). Matched supervision vs end-to-end training and 8-slot overload are isolated in Wave 44 (`#144`), Wave 45 (`#146`), and Wave 46.

## Verified LF SHA-256 Manifest (`0e36ecd3363e3ab2d815152a376880dfedb6deb9`)
- **Freeze Commit:** `c919d45c026288c6042e7ad1a55c082872aed676` (Showcase base `431ee975883915220a5d00706916644236229444`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w43-...`, untracked, verified in report & re-audit):**
  - `held_out.json`: `58123f4b16b0d94a9264da031e02c5796595efff7cf503ea6a0ceea29f221408`
  - `held_out.rows.jsonl`: `d8d6ffbe50dc82d9fbe5d8e0428b47753e7245ebaaa52508327935d6d7bec761`
  - `held_out_w43.lock`: `c152b2d17b4dcfdd4f190b810332371aabe380076d7f9a30b3abdebd0424269b`
  - `independent_audit.json`: `63821cddfd4ba48d2e6b0c23614967891b3ccb82356d880cfd49d5991bfb849d`
  - `rebuilt_summary.json`: `06c2a516be3b8b15c420a1c5ce28e48e3b33ed57ca4bd732899017046f8b9214`
- **Tracked HEAD Files (`0e36ecd3363e3ab2d815152a376880dfedb6deb9`, LF-normalized SHA-256):**
  - `docs/w43-d41-i48-gdn-kv-vs-swa-prose-prereg.md`: `b0b8f9d467ba07986e8f7ce9e36cdab04deb2b77db05aa6ae703a0ed7123662f`
  - `docs/w43-d41-i48-gdn-kv-vs-swa-prose.md`: `fa71e85e982e2110bcc938bdd993ff786f9e159925f172e0bcfd8c84bd2912cf`
  - `scripts/run_w43_gdn_kv_prose.py`: `1c831d6e7461f03c62845246598d76c11ea3564ec61c544baa008dd889ece69d`
  - `src/tmt/model/w43_gdn_kv_prose.py`: `9175b48472df7181f683b2952f816a92912697542837302761d59074e99efb36`
  - `src/tmt/runtime/w43_gdn_kv_prose.py`: `6676d27a3d7d126a6d245f79511d33fee96e365d16a996424566ca5e6aaf9aa8`
  - `test/runtime/test_w43_gdn_kv_prose.py`: `0d0d59153f592ceaab093a208eaeb94de669641dc39d46b14fa69ef7ac6b94d5`
