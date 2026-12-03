> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w35-d52-multiscale-teacher-overlap-fix` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `9f5f361f2c6dd6933fd98462b624dc7623ec60ec` *(remediation commit over `249620350ec1bd6489fc74d305ae0cf9566caf22`, freeze `2129449ef39b0b1e1f6b56904abe36b37723ab4c`, based on Wave 34 `87e984bcb43b5740117ff0507807babd89656ea6`; `6` Wave 35 files added, `0`-byte diff vs freeze `2129449e` on preregistration; `24962035..9f5f361f` modifies ONLY the report, runtime module, and runtime test; lines `1..823` LF SHA-256 `94f56063de27a07936ebb57a273474c056ab323f8e7f3adc9134542f517f36cd` intact; `0` `.local` emails across branch commits; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 3 Low`, `9/10`, `0` blockers)** (`VPS-REAUDIT6-CODEX-W35-D52-MULTISCALE-TEACHER-FIX`, `mcp:launch:52cc956c49b289244b817daad0c39ee6e0c3760d37d5bd56f0e89c221e16db30`, `codex/gpt-6.2-sol`, **`533 passed in 125.87s (0:02:05)`** natively on VPS Linux CPU + `100 passed in 65.18s (umask 0077)` & `100 passed in 64.45s (umask 0022)`)

# PR Title: `D#52`: Newest-Match Teacher & Witness-Gated Multi-Scale Admission Under Multi-Byte Separators & Lexical Overlap (`n = 8`)

## Summary & Held-Out Results (`(521001, 521012, 521023, 521034, 521045, 521056, 521067, 521078)`, `n = 8`, `df = 7`, `846.1 s` / `4` Workers)
Wave 35 (`feat/w35-d52-multiscale-teacher-overlap-fix`) closes two gaps in Wave 34 (`87e984bc`) across eight held-out seeds, three separator/overlap regimes (`adjacent`, `nonadjacent_multibyte`, `nonadjacent_lexical_overlap`), and three code loads (`0.00`, `0.15`, `0.40`; `55,296` probes per arm, `1,536` probes/cell over a `16`-slot bank outside a `24`-byte window; matched `42,646` base + `32,898` reader params): (1) a signed-position **newest-match** teacher replaces Wave 34's unsigned index selection across matching slots, and (2) a **witness-gated multi-scale offer rule** admits recurring value bytes only when preceded within `4` positions by a witness byte in the `26`-byte training key cluster.

### Load `0.40` Held-Out Performance Table (`1,536` Probes per Cell, `df = 7`)
| Regime (`load = 0.40`) | Arm | K16 Retained | K16 Recall | K16 Unrestricted | K16 Given Hit | Revised Recall | Code Write Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| `adjacent` | `w32b_carried` | `100.00%` (`1536/1536`) | `100.00%` | `100.00%` | `100.00%` (`1536`) | `97.79%` | `0/193,334` (`0.00%`) |
| `adjacent` | `w33_context_kv` | `0.00%` (`0/1536`) | `25.26%` | `0.00%` | — | `28.06%` | `7975/193,334` (`4.12%`) |
| `adjacent` | **`w35_multiscale_kv`** | **`100.00%`** (`1536/1536`) | **`100.00%`** | **`100.00%`** | **`100.00%`** (`1536`) | **`100.00%`** | **`0/193,334` (`0.00%`)** |
| `nonadjacent_multibyte` | `w32b_carried` | `0.00%` (`0/1536`) | `25.59%` | `0.00%` | — | `25.78%` | `1076/273,093` (`0.39%`) |
| `nonadjacent_multibyte` | `w33_context_kv` | `29.88%` (`459/1536`) | `47.20%` | `23.11%` | `99.35%` (`459`) | `49.22%` | `4710/273,093` (`1.72%`) |
| `nonadjacent_multibyte` | **`w35_multiscale_kv`** | **`100.00%`** (`1536/1536`) | **`100.00%`** | **`100.00%`** | **`100.00%`** (`1536`) | **`100.00%`** | **`0/273,093` (`0.00%`)** |
| `nonadjacent_lexical_overlap` | `w32b_carried` | `0.00%` (`0/1536`) | `24.09%` | `0.00%` | — | `24.67%` | `8736/238,909` (`3.66%`) |
| `nonadjacent_lexical_overlap` | `w33_context_kv` | `24.54%` (`377/1536`) | `42.84%` | `23.76%` | `98.41%` (`377`) | `44.86%` | `95480/238,909` (`39.97%`) |
| `nonadjacent_lexical_overlap` | **`w35_multiscale_kv`** | **`99.74%`** (`1532/1536`) | **`99.54%`** | **`99.54%`** | **`99.80%`** (`1532`) | **`99.28%`** | **`1,672/238,909` (`0.70%`)** |

### Key Holm-Adjusted Paired Contrasts at Load `0.40` (`m = 72` Recall/Retention/Acc-Given-Hit, `m = 12` Code Writes, `df = 7`)
- `adjacent`: `w35_multiscale_kv` matches `w32b_carried` on K16 (`100.00%`), improves revised recall by **`+2.21 pp`** (`p_holm = 0.000391`) & retention (`p_holm = 0.000489`), and beats `w33_context_kv` K16 recall by **`+74.74 pp`** (`p_holm = 4.59e-11`) with `0.00%` code writes vs `4.12%`.
- `nonadjacent_multibyte`: `w35_multiscale_kv` retains `100.00%` (`1536/1536`) with `0.00%` code writes (`0/273,093`), beating `w32b_carried` K16 by **`+74.41 pp`** (`p_holm = 5.52e-10`) & revised by **`+74.22 pp`** (`p_holm = 3.14e-11`), and beating `w33_context_kv` K16 by **`+52.80 pp`** (`p_holm = 1.06e-07`) & revised by **`+50.78 pp`** (`p_holm = 1.72e-06`).
- `nonadjacent_lexical_overlap`: `w35_multiscale_kv` achieves **`99.74%` K16 retention**, **`99.54%` K16 recall** (`+75.46 pp` vs `carried` `p_holm = 9.67e-10`; `+56.71 pp` vs `context` `p_holm = 1.86e-08`), **`99.28%` revised recall** (`+74.61 pp` vs `carried` `p_holm = 1.98e-11`; `+54.43 pp` vs `context` `p_holm = 6.78e-07`), `99.80%`/`99.48%` conditional acc-given-hit, and **`0.70%` code writes (`1,672/238,909`)** — clearing both the `>= 80%` retention and `< 1%` code-write bars (vs Wave 34's `2.09%`, carried `3.66%`, context `39.97%`).

## Cross-Family Audit & Scope Disclosures (`PASS WITH FINDINGS`, `9/10`, `0/0/0/3`)
- Six-round Codex remediation & cross-family verification closed all prior Critical/High/Medium findings (including unweighted equal-span `acc_given_hit` accounting in Note 1, invalid-slot masking before teacher comparison, `round(unrestricted_recall * n) <= correct`, canonical dyadic/ULP count rates, `umask 0077`/`0022` safety, and full-line argparse stderr assertion in Note 6), with **`533 passed in 125.87s (0:02:05)`** on native Linux VPS CPU + **`100 passed` under both `umask 0077` (`65.18s`) and `umask 0022` (`64.45s`)**.
- **Scope Caveat & Three Non-Blocking Lows Noted (`VPS-REAUDIT6-CODEX-W35`):**
  - *Scope caveat:* Paired conditional accuracy (`acc_given_hit`) against `w32b_carried` is undefined on broken layouts where carried retains `0` probes (retained in the Holm family with `p_raw = 1.0`).
  - **L1:** At synthetic giant dev counts (`n = 33,554,432`), float32 `mx.mean` loses 1-count precision (the frozen 64-probe held-out grid is unaffected; all 192 boundary probes rejected).
  - **L2:** Direct library `rebuild_from_journal` raises `OverflowError` on `unrestricted_recall = 10**309` before the range check; the CLI wrapper cleanly converts it to `W35ValidationError`.
  - **L3:** Note 6 slightly overstates stderr matching (`re.fullmatch(r'[^:]+: error: ...')` accepts any colon-free program name prefix).

## Verified LF SHA-256 Manifest (`9f5f361f2c6dd6933fd98462b624dc7623ec60ec`)
- **Freeze Commit:** `2129449ef39b0b1e1f6b56904abe36b37723ab4c` (Wave 34 base `87e984bcb43b5740117ff0507807babd89656ea6`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w35-d52-multiscale-fix/`, untracked, verified in report):**
  - `held_out_w35_d52_multiscale_fix.lock`: `190b8f2b0d79e9efe23afdfac3d22eed8878639eeb655eac3677acf54494ee68` (`1,002` bytes)
  - `held_out.rows.jsonl`: `30cc4b96c7ce1bd42959151712a7c83ba86cdf7e3495c713575544001cb902ce` (`1,001,065` bytes)
  - `held_out.json`: `ab6d953adfb96eb65738e4865edb186cd1b708ee072613ae3a8c85d5cd9cfcd4` (`2,557,853` bytes)
- **Tracked HEAD Files (`9f5f361f2c6dd6933fd98462b624dc7623ec60ec`, LF-normalized SHA-256):**
  - `docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md`: `ab5037e38b6706afd436c9de1a6afcb64a72f144ff7853178b6d6a657a5299d9`
  - `docs/w35-d52-multiscale-teacher-overlap-fix.md`: `a79dee03ffc5dfa015ddb0a085d33e292c3afd3d2e94b460c0d8f86e23b706eb` *(lines `1..823` byte-identical to `89824732`: `94f56063de27a07936ebb57a273474c056ab323f8e7f3adc9134542f517f36cd`)*
  - `scripts/run_w35_d52_multiscale_fix.py`: `fcbe7ade9866cabcff5ebc07534a1386e04c369991c159015f340e2d79d1a7fb`
  - `src/tmt/model/w35_multiscale_kv.py`: `66a50f0b7c01155374b473f66a849b43e9c41fbe752790f196692f9e00217d81`
  - `src/tmt/runtime/w35_multiscale_layout.py`: `790efaebd05de63fb39de19f855351d492febda7d01f1d9f4ec56ca996703a0a`
  - `test/runtime/test_w35_multiscale_layout.py`: `638ab297f29d004f0aff2dd74fe476ec960cab790b9b31ce4cec66d7f1d7c4c9`
