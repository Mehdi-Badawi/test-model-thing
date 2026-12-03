> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w32b-d52-unsupervised-retention-neural` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `2387d5380578210af568b08f183e97cee6fafbf4` *(docs-only remediation over `b8aa62913d9533878f69c3dc4103d7a06b22dd34` and freeze `d4e29bf2cdb80fd4f4df5e3454249a017430bfc1`; `git diff --binary d4e29bf2cdb80fd4f4df5e3454249a017430bfc1..HEAD -- src/ test/ scripts/ docs/w32b-d52-unsupervised-retention-neural-prereg.md` is `0` bytes; `149/149` table rows byte-identical to `b8aa6291`; pre-note LF SHA-256 `7eb177c2bd17d0f0c7a9d0f89f3e1bc8ef47813186784d976ac8fee425312147` [`b8aa6291`] & `4089d91d098ee63831450682489b4ae05137f9d26868221ad563985de54e06ed` [before note heading]; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`VPS-REAUDIT-CLAUDE-W32B-D52-RETENTION-DOCS`, `claudeAgent/claude-sonnet-5-5`, **`391 passed in 51.51s`** VPS Linux CPU; author `R-W32B-FIX-CODEX-D52-RETENTION-DOCS` **`391 passed, 0 failed, 0 skipped`** Host R WSL1 `Ubuntu`)

# PR Title: `D#52`: Label-Free Count Retention (`100.00%` K16, `0.00%` Closed-Pool Code Writes) & Learned Neural Reader (`100.00%` Conditional Recall, `n = 8`)

## Summary & Held-Out Results (`(33501..33578)`, `n = 8`, `df = 7`, `18,432` probes / `73,728` predictions, wall `474.8 s`)
Additive Wave 32b benchmark (`src/tmt/model/w32b_retention_neural.py`, `src/tmt/runtime/w32b_retention_neural.py`, `scripts/w32b_retention_neural_run.py`, `test/runtime/test_w32b_retention_neural.py`) testing uniform-weight bank retention via a zero-parameter transition-count writer (`1,780–1,793` supported contexts across seeds) paired with a learned cosine-attention neural reader (`+32,898` fitted parameters over the `42,646`-parameter base model):

- **Bank Retention & Code Suppression (`0.40` Code Load):**
  - `K = 16` retention lifted from **`22.92%` (`352 / 1,536`)** (`W32`) to **`100.00%` (`1,536 / 1,536`)** (`+77.08 pp [+65.18, +88.99]`, `p_holm = 9.784e-06`).
  - `revised` retention lifted **`66.60% (1,023) -> 97.72% (1,501 / 1,536)`** (`+31.12 pp [+15.30, +46.94]`, `p_holm = 0.0070036`); `unrevised` lifted **`14.32% (220) -> 100.00% (1,536 / 1,536)`** (`+85.68 pp [+80.00, +91.35]`, `p_holm = 3.8757e-08`).
  - Pooled code writes fell **`3.61% (6,936 / 192,328) -> 0.00% (0 / 192,328)`** (`0` definitions displaced by code vs `1`), admitting **`99.56% (70,814 / 71,124)`** eligible definitions vs `68.72% (48,874 / 71,124)`.
- **Learned Neural Reader Performance (`100.00%` Given Hit Across All Loads `0.00`, `0.15`, `0.40`):**
  - Overall four-choice recall at `0.40`: **`100.00%`** (`K = 16`) vs `25.59%` `W32 Neural` (**`+74.41 pp [+70.37, +78.45]`**, `p_holm = 1.1434e-08`), **`97.72%`** (`revised`) vs `24.61%` (`+73.11 pp [+71.34, +74.88]`, `p_holm = 6.8783e-11`), and **`100.00%`** (`unrevised`) vs `25.98%` (`+74.02 pp [+71.38, +76.67]`, `p_holm = 7.1477e-10`), remaining errors strictly on the `35` `revised` bank misses.
  - **Tied Ceilings vs `Aligned`:** `Learned` and `Aligned` tied at **`+0.00 pp`** on every seed across all `4` noninferiority tests (`100%` ceiling in `K16` / `unrevised` / given-hit; `97.72%` shared bank-hit ceiling in `revised`), yielding degenerate zero variance (`p = 1` / `p_ni = 0`).

## Scope & Disclosures (`M1`, `M2`, `L1` Closed & Verified `0/0/0/0`)
- **`M1` (Dev Cutoff Selection Used Provenance Audit):** Zero explicit labels entered training or inference; the writer cutoff was selected on dev seeds using a provenance-based code/definition score audit as documented in the preregistration.
- **`M2` (Closed `14`-Snippet Pool & Adjacent-Byte Scope):** `0 / 192,328` code writes applies to the closed `14`-entry `CODE_SNIPPETS` distractor pool used to fit the count writer. In the cross-family audit (`67d5a7d1`) with `8` unseen synthetic snippets, code writes rose from `0/3,441 (0.00%)` to `31/3,524 (0.88%)` and one cell's retention fell to `94%`. Under a non-adjacent layout (`~k=v\n`, query `?k=`), both `Learned` and `Aligned` dropped to `25%` four-choice chance; the 1-byte adjacent predecessor is a hard scope requirement (addressed in Wave 33 `feat/w33-d52-nonadjacent-layout-generalization` / Wave 34).
- **`L1` (Ceiling Noninferiority Variance):** Exact seed-by-seed ties (`+0.00 pp`) explain zero gap variance (`p = 0`); those checks verify ceiling agreement and carry no statistical power beyond this setup.

## Host R Artifact SHA-256 & Frozen LF SHA-256 Manifest (`d4e29bf2cdb80fd4f4df5e3454249a017430bfc1`, `5/5` Verified)
- Host R `/var/tmp` artifacts: `held_out.rows.jsonl` (`7e4ffb1057c4decc9ab87c896a0cc21787423659b274ee4403cd4cff56d47cb9`), `held_out.json` (`5b2fd76288946c1a009668a768a604b2e53e446906adf1897324342860686b9a`), `verify.py` (`68d1e7c18e47cc36360bd49662edffda97adc1eb3398974fc43bee897790b132`).
- `src/tmt/model/w32b_retention_neural.py`: `d764f26d60a718ee7b236c59ab8e93cfd501856ab691f7bb86a7af7fd232f0f5`
- `src/tmt/runtime/w32b_retention_neural.py`: `3225e798e3b6c88f11a10ef83f448fb320a36ee7bd079efd9ec11b35e293bc99`
- `scripts/w32b_retention_neural_run.py`: `14d872a5781d0945da92643f90a2d9c616d6d2ce74548f2e6b22de8e76245a6f`
- `test/runtime/test_w32b_retention_neural.py`: `2b00a5d7a3dfd2ba9305915ada5ed1b20c9a1b11524d30d8f0c63734edd11cd6`
- `docs/w32b-d52-unsupervised-retention-neural-prereg.md`: `92e46e32cc0e125fce8c0bd5060c864f9e937bd5a7863877f72eb0437647a336`
