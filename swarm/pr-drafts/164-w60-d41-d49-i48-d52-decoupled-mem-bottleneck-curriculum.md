> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `787f209a7361f0780419ad336ddae84db233d0d6` *(1-file report-only child of freeze `27abc85f34fc1793aeb73ef0ee88b50b1c5364b9`, certified Showcase base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `6`-file Showcase diff; exact `1`-file freeze diff; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`9.5/10`, `0 Critical / 0 High / 0 Medium / 2 Low`)** (`VPS-AUDIT-CLAUDE-W60-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM`, `mcp:launch:b0b23e0d4e0692e6001640b68c5df6347ba4543a8d20f34e945336c01e0e4acd`, `claudeAgent/claude-sonnet-5-5 medium`, **`4813 passed in 1230.77s (0:20:30)`** natively on Linux VPS CPU with `0` failures and `0` skips, `test/model/test_model.py::test_optimizer_traces_once 1 passed in 0.17s`, `umask 0077`: `53 passed in 20.23s`, `umask 0022`: `53 passed in 20.19s`, full independent pure-Python recomputation of all `48` cells and `72 + 9` Holm tests)

# PR Title: `D#41 × D#49 × I#48 × D#52`: Decoupled Recall-Only Memory Bottleneck & Short-to-Long Lag Curriculum in Real `V = 1,025` BPE + Tied `ResHead` Under Zero Positional Cues (`1,200` Updates, `n = 8`)

## Summary & Held-Out Results (`(9998001, 9998012, 9998023, 9998034, 9998045, 9998056, 9998067, 9998078)`, `n = 8`, `df = 7`, `1,791.037 s <= 2,400 s` vs `1,850.624 s` Projection, `λ_m = 1.0`, Lag Caps `(64, 88, 156)`)
Wave 60 (`feat/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum`) decouples the associative read bottleneck from prose language modeling (zero auxiliary prose loss) and pairs it with a training-only short-to-long lag curriculum `(64, 88, 156)` at `1,200` updates/cell in real `V = 1,025` BPE (`768` merges `cabf81e4...d2eaac`, `3,374` UTF-8 bytes / `1,463` scored targets, unigram `4.86404` / bigram `4.08921` BPB; key-blind pos `25.40%`, pos+val `24.86%`, full `24.86%`, cutoff `27.77%`, empirical conditional Bayes `27.70%`, exact pigeonhole floor `24641794055970/88788342977927`):
1. **Landmark Unsupervised `100.00%` Breakthrough (`9998056`) + Both Prose Bounds Pass:** On held-out seed `9998056`, the zero-supervision primary arm `reshead_soft_kv_s16_mem_decoupled_curr` achieved **`100.00%` (`918/918`)** beyond-window recall (`106/106` `16–24`, `375/375` `25–64`, `310/310` `65–104`, `233/233` `105–156`), **`0.00%` (`0/512`)** Stale-4, **`100.00%` (`512/512`)** Latest-2, and **`3.35989` prose BPB**. Across all eight seeds, both one-sided paired 90% prose BPB upper bounds PASSED: **`-0.15317 BPB`** vs `pure_gdn_untied` (`<= +0.05`) and **`+0.04778 BPB`** vs `reshead_soft_kv_s16_baseline` (`<= +0.05`). Additionally, seed `9998023` broke through on `baseline` (`709/915 = 77.49%`), `mem_decoupled` (`48.42%`), and `mem_decoupled_curr` (`43.50%`), while seed `9998012` reached `50/86` (`58.14%`) on `16–24`.
2. **Honest Overall Joint-Gate Failure (`37.93%` Mean, `6/8 < 40%`):** Because `6/8` seeds remained trapped in the initial Soft-KV multiplicative saddle, `reshead_soft_kv_s16_mem_decoupled_curr` failed the recall clauses of the joint gate (`37.93% < 65%`, `6/8` collapses `> 2/8`, paired gain `+12.51 pp` vs Pure `raw p = 0.20821, Holm p = 1`, `+6.17 pp` vs Baseline `raw p = 0.59093, Holm p = 1`). Simple contrasts showed `Full - Baseline = -6.96 pp` (`Holm p = 1`), `Decoupled - Full = +3.20 pp` (`Holm p = 1`), and `Curriculum - Decoupled = +9.93 pp` (`Holm p = 1`), directly isolating Soft-KV's unnormalized cosine read and unregularized routing saturation as Wave 61's next target. `sup_inplace_s16_reshead` scored `100.00%` (`0.00%` Stale-4, `3.41759 BPB`).

### Held-Out Recall, Overwrite Selectivity, Prose & Throughput Table (`n = 8`, `df = 7`, `3,374` Bytes / `1,463` BPE Targets)
| Arm | `25–156` | `16–24` | `25–64` | `65–104` | `105–156` | `Latest-4` | `Stale-4` | `Latest-2` | Prose BPB | Collapsed | Assoc. Bytes | Stream tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `25.41%` | `25.23%` | `24.66%` | `27.09%` | `24.70%` | `25.37%` | `25.73%` | `50.76%` | `3.56653` | `8/8` | `0` | `618.7` |
| `reshead_soft_kv_s16_baseline` | `31.76%` | `32.29%` | `32.08%` | `32.64%` | `30.20%` | `32.08%` | `24.12%` | `54.10%` | `3.37760` | `7/8` | `1528` | `433.8` |
| `reshead_soft_kv_s16_mem_full` | `24.80%` | `23.23%` | `25.38%` | `25.95%` | `22.57%` | `24.71%` | `25.78%` | `49.37%` | `3.43129` | `8/8` | `1528` | `431.9` |
| `reshead_soft_kv_s16_mem_decoupled` | `28.00%` | `26.98%` | `28.28%` | `27.63%` | `28.08%` | `27.51%` | `26.29%` | `50.63%` | `3.43348` | `7/8` | `1528` | `434.2` |
| `reshead_soft_kv_s16_mem_decoupled_curr` | `37.93%` | `39.40%` | `39.53%` | `37.94%` | `35.43%` | `38.28%` | `21.83%` | `58.37%` | `3.39010` | `6/8` | `1528` | `436.6` |
| `sup_inplace_s16_reshead` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`0.00%`** | **`100.00%`** | `3.41759` | **`0/8`** | `1536` | `418.8` |

## Cross-Family Audit (`APPROVED`, `9.5/10`, `0/0/0/2`)
- **Independent Verification (`VPS-AUDIT-CLAUDE-W60`):** `claudeAgent/claude-sonnet-5-5 medium` verified exact ancestry (`787f209a -> 27abc85f -> e58ef9e9`), `6/6` LF SHA-256 digests, `0` CR / `0` BOM / `0` `.local` / `0` `Co-Authored-By`, exact parameter/state parity (`16,988` params / `1,459` backbone / `1,528 B` assoc state across all four Soft-KV arms; bit-identical initial weights), strict zero-supervision and decoupling invariants, day-1 `type(verify_published) is not bool` and post-publish deadline cleanup guards, and independently recomputed all 48 cells, 72 recall Holm p-values, and 9 prose contrasts in pure Python. Native VPS Linux CPU tests passed **`53 passed in 20.23s`** (`umask 0077`), **`53 passed in 20.19s`** (`umask 0022`), `test_optimizer_traces_once` **`1 passed in 0.17s`**, and **`4813 passed in 1230.77s (0:20:30)`** (`0` failed, `0` skipped).
- **Non-Blocking Low Disclosures (`2` Low, `0` Critical/High/Medium):**
  1. `L1`: Exclusive artifact helper (`write_json_excl`) sets stricter `0o600` file permissions consistently under both umasks rather than `0o644` mentioned in the checklist.
  2. `L2`: Streaming-vs-sequence tests assert bounded floating-point tolerance (`5e-5` relative / `1e-5` float32 / `1e-12` float64), while strict `0.0` equality applies to future-token causality invariance as specified in preregistration.

## Verified LF SHA-256 Manifest (`787f209a7361f0780419ad336ddae84db233d0d6`)
- **Freeze Commit:** `27abc85f34fc1793aeb73ef0ee88b50b1c5364b9` (direct child of certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (Host R untracked, `--mode audit` `exit 0`, Student-t & Holm max abs error `1.22e-15`):**
  - `journal_sha256`: `e771e89256492299102342408f50013a4834e3963ee1106767ca7c55d95a813b`
  - `payload_sha256`: `d8d5cb1f3294f778637c14a21c020847490e98bafad9017e2b151fd1d7723a84`
  - `controls_sha256`: `0d94762c6e40d2bc7fe7c9642d56d75fe29448044893e9f0d69626dc60583349`
  - `calibration_sha256`: `edb34ae202d05529a8dfa996110e745cbcbe7904d36f610b9191b24f29a29925`
  - `merges_sha256`: `cabf81e4d66a7e537b8ada5093a9321db6eb8f740bad67b645ba8a9c60d2eaac`
  - `training_prose_sha256`: `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6`
  - `scoring_prose_sha256`: `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba`
- **Tracked HEAD Files (`787f209a7361f0780419ad336ddae84db233d0d6`, LF-normalized SHA-256, `0` CR, `0` BOM):**
  - `docs/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum-prereg.md`: `40d02b732181154beccf1b3e67850a626f21c3543e26c50e4e05ddbde1fa0cc5`
  - `docs/w60-d41-d49-i48-d52-decoupled-mem-bottleneck-curriculum.md`: `a9a1a94173e5eea7a149f48d2a6f02e2cf78291e1652ef52ec8ea3dd0b144d13`
  - `scripts/run_w60_decoupled_mem_bottleneck_curriculum.py`: `cabdf5f16577d70961dfac0b3c2eeb3045ddd701cd7da97b396a7d4f042b2cc5`
  - `src/tmt/model/w60_decoupled_mem_bottleneck_curriculum.py`: `7069aa9e1721354c321a8230d199174fd451ee3f6eb98f7e1b97c806fea1d715`
  - `src/tmt/runtime/w60_decoupled_mem_bottleneck_curriculum.py`: `9185001dccf1c4efc54a603bd70402a992745bf30ac6f0b93592d8ac7b44935c`
  - `test/runtime/test_w60_decoupled_mem_bottleneck_curriculum.py`: `aaa54dc9a4d0063668feaf74e28724a03ca0e74d2a70f35239c50a4b25d6ecb0`
