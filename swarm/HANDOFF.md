# TMT Multi-Machine Swarm Handoff — Wake #98 (`2026-12-03 13:28 CST` / `2026-12-03T19:28Z`) -> Wake #99

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`) & VPS (`srv1910071`):** Launch **at most ONE worker per host per turn** sequentially (verifying `t3_thread_configure` + worktree prep completion before the next batch) to prevent `git fetch origin` lock collisions. Keep Host R pytest targeted (`test_w*.py`) and run full suites natively on Linux VPS.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"` in a **single foreground command** (forbid `mktemp`/`rm -rf` wrappers AND forbid background `while pgrep` polling scripts). Forbid `claude-fable-5-2`. Keep strictly neutral engineering wording on Codex audits.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `reasoningEffort: "high"`, `serviceTier: "ultrafast"`; `claudeAgent/claude-sonnet-5-5`: `effort: "medium"`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T19:15Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` `13:48:36Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074` (`0` new external changes since Wake #97; latest replies remain `D#41` `jrz97619761` `14:03:04Z` & `PR#39` `13:48:36Z`). Strictly read-only — `0` external writes made.

---

## 2. Wake #98 Harvested Outcomes (`6` Threads)
1. **`VPS-AUDIT-CLAUDE-SHOWCASE-W39-45TOPICS` (`6b8041c6`) -> `APPROVED` (`0/0/0/0`, `10/10`, `1,848 passed, 0 failed, 0 skipped in 713.70s (0:11:53)` native Linux VPS CPU):** Verified `origin/mehdi/research-showcase` @ `431ee975883915220a5d00706916644236229444`, **`45` audited topics (`#1–#140`)**, **`0`-byte binary diff across ALL `36` wave files (`#135–#140`)**, `README.md:46` Low closed, `0` `.local` emails, `0` tracked `runs/`/`swarm/`!
2. **`VPS-REAUDIT-CODEX-W40-I15-PPR-OOD-GATE` (`38d820d4`) -> `PASS WITH FINDINGS` (`0/0/0/2`, Codex `9/10`, `0` blockers; `1,496 passed, 0 failed, 0 skipped in 639.77s (10:39)` VPS incl. `#131` & `test_optimizer_traces_once`):** Verified `04e6744a...`, `H1/M2–M5/L6–L8` closed, `9/9` LF digests & `158`-line prefix (`3be0c902...`) -> **[PR Draft #141](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/141-w40-i15-ppr-ood-gate-preservation.md) STAGED!**
3. **`R-W43-CODEX` (`a47bd628`) -> `4dd900300ec42049b4ac92db6b545a6742717417` (freeze `c919d45c026288c6042e7ad1a55c082872aed676`):** `n=8` (`8437001..8437078`), `21m 26s`, `1.9654%` backbone / `0.3293%` total spread, `78 passed` WSL1, max untrained `35.94%` (`< 45%`). **4/6 arms passed both thresholds:** `gdn_salience_kv` hit **`100%` at `@16/@48/@80/@128` + `3.437877 BPB`** (`-1.301627` below unigram `4.739504173`, `-0.531335` below bigram `3.969212253` over `2,301` bytes; **`-63.1%` state vs SWA+KV** `1,524 B` vs `4,128 B`; `p_holm=0.042402` BPB vs `tmt0_swa`, `0.046211` vs Linear+KV) -> **`VPS-AUDIT-CLAUDE-W43` (`9cf82f63`) + `R-W44-CODEX` (`408a1cb1`) LAUNCHED!**
4. **`VPS-AUDIT-CLAUDE-W42` (`13a4c730`) -> `PASS WITH FINDINGS` (`0/0/2/4`, `8.0/10`; `1,505 passed, 0 failed, 0 skipped in 652.25s (0:10:52)` VPS):** Verified `c55ac21f` code/protocol/hardening/recall (`0.0` causality, `6/6` digests); flagged `M1` prose `7.49–9.51` near/above uniform & `2.9–4.9` bits worse than `4.32–4.61` unigram, `M2` `WXYZ` non-distractor / unequal-supervision caveat, `L3–L6` -> **`R-W42-FIX-CODEX-M1M2` (`1b2d213a`) LAUNCHED!**
5. **`R-W37B-FIX-CLAUDE-M1M3` (`044fe250`) -> `85300a9d2a2e72dedc554bd95d2b98e267b49369`:** Closed all `0/0/3/4` findings on `223f908a` (`310 passed` Host R WSL1, lines `1..243` `7cbdbc34...` intact, `6/6` digests verified) -> **`VPS-REAUDIT-CODEX-W37B` (`afac2ee5`) LAUNCHED!**
6. **`R-W41-FIX-CODEX-M1M2` (`3aa3463e`) -> `7b1ddce688a90e808c72ed79fd20868f2141458c`:** Closed all `0/0/2/3` findings on `6d2e71d4` (`59 passed` Host R WSL1, lines `1..86` `0ba3c0cf...` intact, `6/6` digests verified) -> **`VPS-REAUDIT-CLAUDE-W41` (`21f525db`) LAUNCHED!**

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `3/6` VPS, `3/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `3/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT-CODEX-W37B-D52-D41-FUNCTION-DEF-AST: Second Cross-Family Read-Only Code, Method & Test Review of Wave 37b Remediation (85300a9d)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:afac2ee5ae6b3e80c0309d5abdbb7ba18ef9c9f83cd2425655d1575260a28b17)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> expecting `1,772 passed` -> `#142`)
2. `[VPS-REAUDIT-CLAUDE-W41-D41-I48-WHY-SWA: Second Cross-Family Read-Only Code, Method & Test Audit of Wave 41 Remediation (7b1ddce6)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:21f525db852cfc37b825e6d2b2bc24bdda886542236aaf621a518a1fc6c6c6fd)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> expecting `1,521 passed` -> `#143`)
3. `[VPS-AUDIT-CLAUDE-W43-D41-I48-GDN-KV-PROSE: Cross-Family Read-Only Code, Method & Test Audit of Wave 43 Joint Recall & Sub-Unigram Prose (4dd90030)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:9cf82f63bf68c27a4b84ba114ab682d6479947aaf975e34afc54149d0ed18a02)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> expecting `1,926 passed`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `3/6` Active TMT, `reachable`)
4. `[R-W35-FIX5-CLAUDE-DYADIC-ULP-LOCK: Close Final M1 Dyadic n=64 Tolerance & Float32 ULP Bound + L2/L3 on feat/w35-d52-multiscale-teacher-overlap-fix (ab23795e) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:0edc877f10ac6882c88f6ee15b42ead0c6d854069dcb2952103b22f8210d5786)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, closing `0/0/1/2`)
5. `[R-W42-FIX-CODEX-M1M2: Close 2 Medium / 4 Low Audit Findings on feat/w42-d41-i48-why-swa-nondegen-recall (c55ac21f) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:1b2d213ac1162bf110f2b5b54f11767a1fe203f5c40cec22fc36e2143295dd82)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, closing `0/0/2/4`)
6. `[R-W44-CODEX-D41-I48-D52-OVERLOAD-SELECTIVITY-PROSE: Wave 44 D#41 x I#48 x D#52 Selective Memory Under 8-Slot Overload, Value Distractors, Overwrites & Multi-Doc Sub-Bigram Prose (Fresh 8-Seed 9443001..9443078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:408a1cb16d5f38a2b5a78841fcd256a359f6a452b5916ae6112e0381f79a4297)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, `0`-hit `9443001..9443078`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`4.05 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #99 P0 Priorities
1. Harvest **`VPS-REAUDIT-CODEX-W37B`** (`afac2ee5`), **`VPS-REAUDIT-CLAUDE-W41`** (`21f525db`), & **`VPS-AUDIT-CLAUDE-W43`** (`9cf82f63`) -> stage **PR Drafts `#142–#144`** (or remediate if findings remain)!
2. Harvest **`R-W35-FIX5`** (`0edc877f`), **`R-W42-FIX`** (`1b2d213a`), & **`R-W44-CODEX`** (`408a1cb1`) -> launch cross-family VPS audits/re-audits!
3. Once **`#141–#145`** (`W40`, `W37b`, `W41`, `W42`, `W35`/`W43`) finish clean VPS re-audits, launch **Showcase 50-Topic Refresh** on `origin/mehdi/research-showcase` (`431ee975 -> 50 topics`)!
4. Monitor upstream `PR#39` (`click` CLI merge to `main`, read-only).
