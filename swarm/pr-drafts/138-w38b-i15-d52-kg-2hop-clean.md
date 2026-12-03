> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w38b-i15-d52-kg-2hop-clean` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `91c5c5a2319861b71f35ae1cff9fab1b3d4a1e75` *(post-audit remediation chain through Note 1 over `7b9b4e6496345f505aaadb6d99f09007b004fd7e` and freeze `c24a1c29cccfafa50e1879f05327c49b8b884c8a` based on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d`; `git diff --name-status a1f64693..HEAD` touches ONLY the `9` added Wave 38b files [`0` bytes diff on all existing Showcase files]; `0` bytes diff on `docs/w38b-i15-d52-kg-2hop-clean-prereg.md` since freeze; lines `1–148` of `docs/w38b-i15-d52-kg-2hop-clean.md` byte-identical to `7b9b4e64` [`6fd25e8067c7e41c525a30213268303ba3b646cd3ba1741c1797d72a454cd96f`]; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `9.5/10`, `0` blockers; `2` optional non-blocking nits)** (`VPS-REAUDIT-CLAUDE-W38B-I15-D52-KG-2HOP`, `mcp:43de8a8b-cf53-447f-a1c6-edf895d6ac66`, `claudeAgent/claude-sonnet-5-5`, **`1,498 passed, 0 failed, 0 skipped in 607.86s (0:10:07)`** natively on Linux VPS CPU incl. `#131`'s `renameat2(RENAME_NOREPLACE)` and `test_optimizer_traces_once`; `9/9` LF SHA-256 digests and all prior `M1/M2/L3–L6` closures verified)

# PR Title: `I#15` × `D#52`: Clean `n = 8` Two-Hop Knowledge Graph Recall with Learned Personalized PageRank, `SalienceKV`, & OOD Prose Preservation Gate

## Summary & Held-Out Results (`(5839001..5839078)`, `n = 8`, `df = 7`, `32` Rows, Matched `0.0278%` Spread)
Wave 38b (`feat/w38b-i15-d52-kg-2hop-clean`) evaluates learned internal Personalized PageRank (`PPR`) and `SalienceKV` on `I#15` 1-hop, 2-hop, and revised KG probes (`192` four-choice probes per row) alongside a `+0.10` OOD prose BPB preservation gate (`486` bytes across `8` prose sentences) across `4` parameter-matched `GDN` arms (`21,619–21,625` trainable params, spread `0.0278%`, random chance `25.00%`). Pre-freeze untrained dev controls scored `20.31%–31.25%` (`6/6` `< 45%`), and committed 112-byte causal perturbation tests confirm exact `0.0` change on `logits[:, :104, :]` across all `4` arms.

Held-out means across the `8` fresh seeds (`5839001, 5839012, 5839023, 5839034, 5839045, 5839056, 5839067, 5839078`):

| Arm | Trainable Params | 1-Hop Recall | 2-Hop Recall | Revised Recall | OOD Prose BPB | `+0.10` BPB Preservation vs Base |
|---|---:|---:|---:|---:|---:|---|
| `gdn_base` | `21,619` | `21.61%` (`0.216146`) | `25.52%` (`0.255208`) | `24.48%` (`0.244792`) | `5.803040` | `reference` |
| `gdn_ppr_gated` | `21,623` | **`100.00%`** (`1.000000`) | **`95.57%`** (`0.955729`) | **`77.99%`** (`0.779948`) | `6.662568` | **`fail`** (`+0.859528`, 95% CI `[+0.632194, +1.086863]`) |
| `gdn_salience_kv` | `21,621` | `22.14%` (`0.221354`) | `23.18%` (`0.231771`) | `25.39%` (`0.253906`) | `6.001522` | **`fail`** (`+0.198482`, 95% CI `[-0.099365, +0.496329]`) |
| `gdn_ppr_salience_kv` | `21,625` | `99.74%` (`0.997396`) | `92.19%` (`0.921875`) | `70.31%` (`0.703125`) | `6.590085` | **`fail`** (`+0.787045`, 95% CI `[+0.486778, +1.087312]`) |

### Key Holm–Bonferroni Paired Contrasts (`m = 24`, `df = 7`)
- **`gdn_ppr_gated` vs `gdn_base` (Recall Wins):**
  - 1-hop recall: **`+78.39 pp`** (`+0.783854`, `t = 42.5071`, `95% CI [+0.740249, +0.827459]`, `p_raw = 1.04068e-9`, **`p_holm = 2.49763e-8`**)
  - 2-hop recall: **`+70.05 pp`** (`+0.700521`, `t = 26.5422`, `95% CI [+0.638112, +0.762930]`, `p_raw = 2.75967e-8`, **`p_holm = 4.9674e-7`**)
  - Revised recall: **`+53.52 pp`** (`+0.535156`, `t = 22.7383`, `95% CI [+0.479504, +0.590809]`, `p_raw = 8.05932e-8`, **`p_holm = 1.37008e-6`**)
- **OOD Prose Preservation Gate Failure (Motivating Wave 40):** `gdn_ppr_gated` (`+0.860` BPB, `p_holm = 0.000534485`), `gdn_ppr_salience_kv` (`+0.787` BPB, `p_holm = 0.00490716`), and `gdn_salience_kv` (CI upper `+0.496 > +0.10`, `p_holm = 0.954507`) all fail the `+0.10` OOD preservation gate, so no arm satisfies the joint criterion.
- **Combining KV + PPR (`gdn_ppr_salience_kv` vs `gdn_ppr_gated`):** No Holm-significant difference on any registered metric (`-0.26 pp` 1-hop `p_holm = 1`, `-3.39 pp` 2-hop `p_holm = 1`, `-7.68 pp` revised `p_holm = 0.238331`, `-0.072` OOD BPB `p_holm = 1`).

## Honest Scope Disclosures & Audit Closure (`0/0/0/0`)
- **All `2` Medium / `4` Low Findings Closed (`91c5c5a2`):** Added `_PATH_MAX = 4095` raw/abs/sibling check + `lstat` scan and strict UTF-8 surrogate rejection (`U+D800–U+DFFF`, including `surrogateescape` `U+DC80–U+DCFF`) + leafless `/` & `.` rejection + safe pre-`try:` `O_EXCL` open + `os.fsync(dir_fd)` propagating `EIO` + committed 112-byte 4-arm causality test + Note 1 disclosures covering the 96-update `gdn_salience_kv` recipe scope, historical WSL1/VPS runs, `lexists` vs `O_EXCL`, and report provenance (`2` optional non-blocking audit nits only).
- **Fixed Implementation Details:** Arm contrasts evaluate the full PPR reader including its learned recency prior `exp(recency) * index / 64` (not isolated from content scores).

## Verified Audit History & LF SHA-256 Manifest (`91c5c5a2`)
- **Freeze Commit:** `c24a1c29cccfafa50e1879f05327c49b8b884c8a` (Showcase base `a1f64693db246e938c40bcdb194236f4fc7c889d`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/`, untracked):** `dev.json` (`bc9608bc1eb76cbab7e1cbdc87d22daa713f38d751ee4418e5c1ba05795c9aa8`), `held_out_w38b.lock` (`566bfce516a727c743be0624c53349a54dd192bed5c9c28f8f1e55ab83ba98d8`), `held_out.rows.jsonl` (`804a2f5b7b78f571bd94ac103dd22560eea7bd1eb10c0c202cb8d7391953ace2`), `held_out.json` (`7e4dba80dc9a00db5c8b16c1b6381ae68e430459bae2e8f228f8753e15624c54`).
- **Tracked HEAD Files (`91c5c5a2319861b71f35ae1cff9fab1b3d4a1e75`, LF-normalized SHA-256):**
  - `docs/w38b-i15-d52-kg-2hop-clean-prereg.md`: `e255574d660b7c2e1655265292b3b3bc8403afa2c5e6e8524e7f16979b17420f`
  - `docs/w38b-i15-d52-kg-2hop-clean.md`: `733487f263613f3568743903db20b544987a167477df439eec6ad562f8a380e9` *(lines `1–148` prefix SHA-256 `6fd25e8067c7e41c525a30213268303ba3b646cd3ba1741c1797d72a454cd96f`)*
  - `scripts/run_w38b_kg.py`: `30156895b0847fdfe10ec458428b314646fda82aaaf5dae1d14de1960c9e52f6`
  - `scripts/run_w38b_report.py`: `8b965a7b8bb0747925cc1731783696282ba6c7d30649e757154960fac3249f2d`
  - `src/tmt/model/w38b_kg_ppr.py`: `b0627cff85e5c7e6feb32165726da74f4f2185b02558b0a75e9bd04a8bb6d710`
  - `src/tmt/runtime/w38b_kg_benchmark.py`: `3d0d8f53b687d988634e96f99f87a093a4a6c2a50b533b044ddde6ae4ddb18eb`
  - `src/tmt/runtime/w38b_kg_publication.py`: `03593de3c49fe93315c083800527e9b8a14d938a34ca673f63556914a31b1993`
  - `src/tmt/runtime/w38b_kg_task.py`: `96652511495d62176de1996155fd20d9af6d48e2522319f1e469e98bda5e728c`
  - `test/runtime/test_w38b_kg.py`: `397463a500195275fc8425830763b8446c5d9cea0dae7e9cd392d3687777a4cd`
