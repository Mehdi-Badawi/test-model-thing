> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w58-d41-d49-i48-d52-causal-shifted-delta-fwm` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `2aa72f806f871585956be27ea6eff7e02c20e72b` *(direct-child freeze `3957b88d7a7d90bc2b3232c9ef30da30563ce51e` on certified 63-topic `origin/mehdi/research-showcase` @ `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `6`-file Showcase diff, `1`-file report-only freeze diff, `0`-byte diff on `src/`/`test/`/`scripts/`/prereg vs freeze; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `8/10`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W58-D41-D49-I48-D52-CAUSAL-SHIFTED-DELTA-FWM`, `mcp:c994b089-aac4-4ded-91cd-60cdf3fdc880`, `claudeAgent/claude-sonnet-5-5 medium`, **`4799 passed in 1321.16s (0:22:01)`** natively on Linux VPS CPU with `0` failures and `0` skips — confirming Host R's `test_optimizer_traces_once` is WSL1-only — plus `39 passed in 13.51s` under `umask 0077` & `39 passed in 13.42s` under `umask 0022`)

# PR Title: `D#41 × D#49 × I#48 × D#52`: Strictly-Causal Shifted-Key Tied-Query Delta-Rule FWM in Real `V = 1,025` BPE + Tied `ResHead` Under Zero Positional Cues (`25.37%` vs `100.00%` Oracle at Full `900` Updates, `n = 8`)

## Summary & Held-Out Results (`(9996001, 9996012, 9996023, 9996034, 9996045, 9996056, 9996067, 9996078)`, `n = 8`, `df = 7`, `1,216.63 s <= 2,400 s`)
Wave 58 (`feat/w58-d41-d49-i48-d52-causal-shifted-delta-fwm`) tests a shifted-key (`k_t = unit(W_k h_{t-1})`), tied-query (`q_t = unit(W_k h_t)`) delta-rule fast-weight associative matrix (`569 B` associative state) with lag curriculum and write-sparsity/retention regularization in real `V = 1,025` BPE (`768` merges `cabf81e4...d2eaac`, `11` paragraphs / `1` exclusion / `3,374` bytes / `1,463` scored targets, unigram `4.864044087 BPB` / bigram `4.089213425 BPB`; key-blind readers `25.13%..27.08%`, empirical conditional Bayes `27.76%`; full `900` updates/cell in `1,216.63 s` vs `1,329.45 s` projection, after an honestly disclosed clean restart following a 6-cell tier-switch interruption on the same immutable freeze `3957b88d`):
1. **Honest Negative Result — Primary Arm Missed Preregistered Joint Criterion at Full `900` Updates:** `reshead_delta_fwm_shifted_curr` averaged **`25.37%`** beyond-window recall with **`8/8`** seeds `< 40%` and **`3.428638 BPB`**. Paired beyond-window recall deltas vs `pure_gdn_untied` (`-0.4345 pp`, `raw p = 0.1482`, `Holm p = 1.0`, `90%` prose upper `-0.101165` Pass) and `reshead_soft_kv_s16` (`+0.4171 pp`, `raw p = 0.2782`, `Holm p = 1.0`, `90%` prose upper `+0.041536` Pass) missed the recall gates (`mean >= 65%`, `<= 2` collapses, `Holm p < 0.05`).
2. **All Four Label-Free Arms Collapsed `8/8` Near Chance While Supervised Oracle Hit `100.00%`:** At the full `900`-update budget (eliminating Wave 57's under-budget confound), `pure_gdn_untied` (`25.80%`), `reshead_soft_kv_s16` (`24.95%`), `reshead_delta_fwm_same` (`25.32%`), `reshead_delta_fwm_shifted` (`25.15%`, `-0.1645 pp` vs `same`, `Holm p = 1.0`), and `reshead_delta_fwm_shifted_curr` (`25.37%`) all failed `8/8 < 40%`, whereas `sup_inplace_s16_reshead` scored **`100.00%`** across every lag band (`+74.6311 pp` vs primary, `0.00%` Stale-4, `3.401227 BPB`, `0/8` collapses). `reshead_soft_kv_s16` (`-0.1626 BPB`, `Holm p = 0.00747`) and `reshead_delta_fwm_shifted_curr` (`-0.1484 BPB`, `Holm p = 0.0238`) outperformed `pure_gdn_untied` (`3.577001 BPB`) on prose.

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,374` Bytes / `1,463` BPE Targets)
| Arm | Params (Total / BB) | `16-24` | `25-64` | `65-104` | `105-156` | Beyond-Window (`25-156`) | Latest-4 | Stale-4 | Latest-2 | Prose BPB | Seeds `<40%` | Associative Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `31,087 / 1,334` | `24.02%` | `26.33%` | `25.45%` | `25.40%` | `25.80%` | `25.90%` | `25.59%` | `49.95%` | `3.577001` | `8/8` | `0` |
| `reshead_soft_kv_s16` | `16,988 / 1,459` | `22.95%` | `24.97%` | `24.56%` | `25.35%` | `24.95%` | `24.58%` | `24.39%` | `50.22%` | `3.414388` | `8/8` | `1,528` |
| `reshead_delta_fwm_same` | `16,793 / 1,264` | `21.70%` | `26.14%` | `24.40%` | `25.10%` | `25.32%` | `25.05%` | `25.85%` | `50.07%` | `3.442895` | `8/8` | `569` |
| `reshead_delta_fwm_shifted` | `16,681 / 1,152` | `23.33%` | `25.96%` | `23.93%` | `25.22%` | `25.15%` | `24.80%` | `25.42%` | `50.27%` | `3.404098` | `8/8` | `569` |
| `reshead_delta_fwm_shifted_curr` | `16,681 / 1,152` | `24.77%` | `24.88%` | `25.38%` | `25.95%` | `25.37%` | `25.07%` | `24.39%` | `50.51%` | `3.428638` | `8/8` | `569` |
| `sup_inplace_s16_reshead` | `16,988 / 1,459` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`0.00%`** | **`100.00%`** | **`3.401227`** | **`0/8`** | `1,536` |

## Cross-Family Audit & Disclosures (`PASS WITH FINDINGS`, `8/10`, `0/0/0/2`)
- **Verified Mechanics & Integrity:** `VPS-AUDIT-CLAUDE-W58` verified strict causality (`k_t = _previous(unit(k(h)))`, `q_t = unit(k(h_t))`, `beta_0 = 0`, `0.0` float32/float64 future-token influence, streaming-vs-sequence scan parity), Option 1 report-enforced pinning (`journal_sha256` & `payload_sha256` checked in `HEAD` report on default audit), zero-TOCTOU in-memory reconstruction (`4.44e-16` Holm error), BPE/prose/key-blind checks, honest disclosure of the tier-switch restart, and **`4799 passed in 1321.16s (0:22:01)`** natively on Linux VPS CPU (`0` failures/skips) + `39 passed` under `umask 0077` (`13.51s`) and `umask 0022` (`13.42s`).
- **Remaining Non-Blocking Findings (`2` Low, `0` Critical/High/Medium):**
  1. `L1` (`src/tmt/runtime/w58_causal_shifted_delta_fwm.py:876`): `if verify_published:` uses truthiness instead of `type(verify_published) is bool`, so passing `None` or `0` opts out (CLI default path never passes the argument, leaving report pinning intact).
  2. `L2` (`runtime:1157-1161`): fallback post-trailer truncation on clock overflow has a narrow fail-safe crash window between write and `ftruncate` (audit still rejects missing payload).

## Verified LF SHA-256 Manifest (`2aa72f806f871585956be27ea6eff7e02c20e72b`)
- **Freeze Commit:** `3957b88d7a7d90bc2b3232c9ef30da30563ce51e` (direct child of certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (Host R untracked in `/var/tmp/tmt-w58-d41-d49-i48-d52-causal-shifted-delta-fwm`, Holm max abs error `4.44e-16`):**
  - `held_out.rows.jsonl`: `1c36a31b253f6a40a903f223b8b063308519214d69587fac5f985f47d398afc5`
  - `held_out.json`: `c87f7e948e788c96f07e73306d861a92e57d0fa44ce14b5947bca530e318effb`
- **Tracked HEAD Files (`2aa72f806f871585956be27ea6eff7e02c20e72b`, LF-normalized SHA-256, `0` CR):**
  - `docs/w58-d41-d49-i48-d52-causal-shifted-delta-fwm-prereg.md`: `7a4e4be3f9f55e5617fe15429f2e95763dbae3586ad514a672f80eb7e4d7529b`
  - `docs/w58-d41-d49-i48-d52-causal-shifted-delta-fwm.md`: `60c6047770a92a1337c957447e3cb7b2cd32936379c26135ac6f6c3b0d4bbf32`
  - `scripts/run_w58_causal_shifted_delta_fwm.py`: `b3126ab911e2ecdbfc43cac5d0675683748781631d5c4a89c1f4fd4e2dce17b1`
  - `src/tmt/model/w58_causal_shifted_delta_fwm.py`: `47b79e9a0d5919ee0d9b5125ac77705c3afc0ddd9f6c35997b369f8465fbeb84`
  - `src/tmt/runtime/w58_causal_shifted_delta_fwm.py`: `6fb4facf1f23dda458ac60ebcf19abf13ffd35f1b1442c2344ed889354d3bec3`
  - `test/runtime/test_w58_causal_shifted_delta_fwm.py`: `e681ac926d0c6ec4fa1bb17890138307ba352c7ce38451966a5df7554cc4ba2e`
