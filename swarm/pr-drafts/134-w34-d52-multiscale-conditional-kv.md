> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w34-d52-multiscale-conditional-kv` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `87e984bcb43b5740117ff0507807babd89656ea6` *(remediation by Codex over Grok `49d789ea9e47fc5df0f9d1f480529d3b9ee78b05` and freeze `18c6188722b1b36d9f47978710da360ceca6d338`; `git diff --binary 18c6188722b1b36d9f47978710da360ceca6d338..HEAD -- docs/w34-d52-multiscale-conditional-kv-prereg.md` is `0` bytes; `0` held-out reruns; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **3rd-Family Cross-Family Final Re-Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W34-D52-MULTISCALE-KV`, `claudeAgent/claude-sonnet-5-5`, **`433 passed, 0 failed, 0 skipped in 61.17s`** VPS Linux CPU; `H1/M1/M2/M3/L1` ALL CLOSED; `DEV_SEEDS = (11, 22, 33)` diagnostic table matched identically; `300/300` Holm contrasts verified with `0` mismatches; `run_job(11)` byte-identical across `49d789ea` and `87e984bc`)

# PR Title: `D#52` / `I#10` / `I#48`: Multi-Scale Gap Admission & Dual-Teacher Reader Across Broken Adjacency Layouts (`n = 8`)

## Summary & Held-Out Results (`(41501..41578)`, `n = 8`, `df = 7`, `4` Workers, `701.6 s` Host R WSL1)
Wave 34 (`feat/w34-d52-multiscale-conditional-kv`) evaluates a parameter-matched multi-scale conditional KV writer and dual-teacher reader (`42,646` base + `32,898` reader params, `16`-slot bank outside a `24`-byte causal window, `55,296` probes per arm across `3` regimes × `3` code loads × `4` cells × `3` spans) against `carried` and `context` baselines. Context surprise cutoffs spanned `2.956–2.975`; multi-scale gap cutoffs spanned `0.269–0.270` (`4` admitted byte types per seed).

- **Adjacent Control (Load `0.40`):**
  - `multi` matched `carried` at `100.00%` `K16` retention and `100.00%` recall (`0.00%` code writes; `0.00 pp` `p_holm = 1.0000`), while improving `revised` retention (**`+3.32 pp`**, `[1.81, 4.83]`, `p_holm = 0.0124`) and recall (**`+3.19 pp`**, `[1.62, 4.76]`, `p_holm = 0.0195`).
  - Against `context` (which retained `0/1536` `K16` slots), `multi` improved `K16` `bank_hit` by **`+100.00 pp`** (`p_holm = 0.0`) and recall by **`+74.67 pp`** (`[72.59, 76.76]`, `p_holm = 5.652e-10`), and `revised` recall by **`+74.80 pp`** (`[71.98, 77.63]`, `p_holm = 4.276e-09`).
- **Broken Adjacency — Multi-Byte Separators (Load `0.40`):**
  - `multi` retained **`100.00% (1536/1536)`** on `K16` and `revised` (`0/271,300` `0.00%` code writes vs `carried` `1,052/271,300` `0.39%` and `context` `4,799/271,300` `1.77%`).
  - **`K16` recall:** **`77.67%`** (**`+53.45 pp`** vs `carried` `24.22%`, `p_holm = 1.637e-05`; **`+31.77 pp`** vs `context` `45.90%`, `p_holm = 4.003e-04`).
  - **`revised` recall:** **`62.43%`** (**`+37.96 pp`** vs `carried` `24.48%`, `p_holm = 1.011e-04`; **`+14.13 pp`** vs `context` `48.31%`, `p_holm = 7.718e-03`).
- **Broken Adjacency — Lexical Overlap (Load `0.40`):**
  - `multi` retained **`99.61% (1530/1536)`** on `K16` and **`99.67% (1531/1536)`** on `revised`.
  - **`K16` recall:** **`77.80%`** (**`+52.80 pp`** vs `carried` `25.00%`, `p_holm = 6.306e-06`; **`+31.71 pp`** vs `context` `46.09%`, `p_holm = 2.028e-04`).
  - **`revised` recall:** **`59.64%`** (**`+34.38 pp`** vs `carried` `25.26%`, `p_holm = 1.011e-04`; **`+17.64 pp`** vs `context` `41.99%`, `p_holm = 8.617e-03`).

## Honest Limitations & Mechanistic Diagnostics
- **Lexical-Overlap Code Writes Missed `1%` Bar:** At load `0.40` under lexical overlap, `multi` code writes were **`2.09%` (`4,991 / 238,637`)** (and `2.01%` `2,241 / 111,318` at load `0.15`), lower than `carried` (`3.74%`) and `context` (`40.18%`), yet above the `1%` target bar.
- **Conditional Accuracy Gap (`acc_given_hit`, Own Retained Probes):** At load `0.40` across `K16` and `revised` on both broken layouts, `multi` scored **`59.70–78.04%`** (`77.67%`, `62.43%`, `78.04%`, `59.70%`) vs `context` **`97.84–98.88%`** (`-20.60` to `-39.10 pp`, all `4` Holm-significant `p_holm <= 0.01262`; paired `carried` conditional tests unavailable where `carried` retained `0` probes).
- **Teacher Discrepancy & Verified Dev Diagnostic (`DEV_SEEDS = (11, 22, 33)`, `2,304` probes/cell):** Both frozen teachers include `1e-6 * slot_position` + overlap scoring (plus `1000` predecessor identity bonus) and can choose an older match over preregistration line 21's newest-match rule (`0%` multi-byte all loads; `8.38% / 8.20% / 8.29%` bag-only on adjacent `0.00 / 0.15 / 0.40`; **`25.87%` at load `0.15` and `45.53%` at load `0.40`** for both bag & identity under `lexical_overlap`).

## Audit Closures & Non-Blocking Findings
- **Closed (`H1`, `M1`, `M2`, `M3`, `L1`):** Enforced exact-type/full-grid validation before certification or lock creation (`_require_held_out_grid`, `_require_complete_rows`), added `--publish-from-journal JOURNAL --out JSON` with clean exit `2` on collisions, enforced causal `slots <= pos - window` masking inside `MultiScaleReader.__call__`, disclosed frozen teacher semantics + verified `DEV_SEEDS` diagnostic, published all `300` contrasts (`4` families × `72` + `12` code-write, `0` Holm/CI mismatches), and narrowed conditional-accuracy prose.
- **Remaining Non-Blocking Low Notes (`0/0/0/2`):**
  1. `Low-1`: `MultiScaleReader.__call__` / `attention_logits` accepts unsigned integer slot dtypes (`uint32`), which can wrap `slots - 1` (`0 -> 4294967295`); shipped pipeline passes signed slots (`int32`/`int64`).
  2. `Low-2`: Structurally complete journals missing inner metric keys (`reader.recall`, `code_offers`, etc.) fail later with `KeyError` (`rc 1`) instead of clean `rc 2` (nothing is certified `complete`).
- **Locality Note:** Original held-out artifact bundle (`/var/tmp/tmt-w34-d52-multiscale-kv/`) resides only on Host R and could not be re-hashed on VPS.

## Artifact & LF SHA-256 Manifest (`18c61887` -> `87e984bc`)
- **Host R Bundle (`/var/tmp/tmt-w34-d52-multiscale-kv/`):**
  - `held_out.lock`: `f5d93f9a144f3f123c0d2e49f295df1b69c9bf11311d6d4178b3e49f6837a8db` (`964` bytes)
  - `held_out.rows.jsonl`: `42469e1a9b9184481defe8a69d39ed5d88cede2b9ddeceabd48ffa6131759613` (`1,008,055` bytes)
  - `held_out.json`: `30c537fae3c3537409d752bdcaa9e67b656a783e79c24ea0859fe7a909010ff1` (`2,574,356` bytes)
- **Verified LF SHA-256 Digests (`5` frozen / `5` remediated + pre-note report):**
  - `docs/w34-d52-multiscale-conditional-kv-prereg.md` (unchanged vs `18c61887`): `14fb9ac16b198e6a0e7d026b2aacb20759ad3f034bef6bb927468c970d288d39`
  - Pre-note `docs/w34-d52-multiscale-conditional-kv.md` slice: `d821332019724af302c2153cf363fc1492e135bdd13358f63aaa6c656d9c22d5`
  - `src/tmt/model/w34_multiscale_kv.py`: `7a6611949cb722ffc069a0ae7e397895badbe2052b8618abe7197304f95c10d2` -> `c6e62f8a8f887888fd65a8c9ff6120731f8e149117fe2c74778748bc2508d02d`
  - `src/tmt/runtime/w34_multiscale_layout.py`: `69a947ae1dd8f4c7fccfd7e3b09ed15f3b8bd3cd57a3edcdc2c7277b5f1262cf` -> `767203a165fee16310cd742ad2a6845334b18e16fc19d5e12f194da1993197b3`
  - `scripts/w34_multiscale_layout_run.py`: `a91e62848bf0f04f25d60e5e72efa4f27079b31d8b41612fa8df8c6bd2c1bc3c` -> `8377b7ff8fb1e66cc1eb9fd10bf3518e44cf78fa82451297fa6bc7d5b6b6b4a8`
  - `test/runtime/test_w34_multiscale_layout.py`: `3c8428edc308eb321dcef1cb37bf4e806c05b17c0f80c7f1a7e90da21806b1cc` -> `618cff2bca7a5fba295d98c744a982f426217d39a4ed7ef005284e361a95da26`
