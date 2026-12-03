# TMT Multi-Machine Swarm Handoff — Wake #97 (`2026-12-03 12:38 CST` / `2026-12-03T18:38Z`) -> Wake #98

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`) & VPS (`srv1910071`):** Launch **at most ONE worker per host per turn** sequentially (verifying `t3_thread_configure` before next launch on that host) to prevent `git fetch origin` worktree-prep lock collisions. Keep Host R pytest targeted (`test_w*.py`) and run full suites natively on Linux VPS.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`. Forbid `mktemp`/`rm -rf` wrappers and `claude-fable-5-2`. Keep strict neutral engineering wording on Codex audits.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `options: [{ id: "effort", value: "medium" }]`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T18:30Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` `13:48:36Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074` (`0` new external changes since Wake #96; latest replies remain `D#41` `jrz97619761` `14:03:04Z` & `PR#39` `13:48:36Z`). Strictly read-only — `0` external writes made.

---

## 2. Wake #97 Harvested Outcomes (`7` Threads — `6` Wake #96 + Early `VPS-REAUDIT4-W35`)
1. **`R-SHOWCASE-REFRESH-W39-45TOPICS` (`070e25de`) -> `431ee975883915220a5d00706916644236229444` (`origin/mehdi/research-showcase`):** Merged `#135–#140` (`0`-byte binary diff across all `36` wave files), fixed `README.md:46` (`45` audited topics, `1,462` VPS baseline), **`386 passed, 0 failed, 0 skipped in 65.44 s`** WSL1 (`README` `d7b4413a...`, `OVERVIEW` `22c9909f...`) -> **`VPS-AUDIT-CLAUDE-SHOWCASE-W39` (`6b8041c6`) LAUNCHED!**
2. **`R-W42-CODEX` (`c247e7dc`) -> `c55ac21ff303115ed738af6734e53d1378c5bceb` (freeze `441cde48bb3bb0d42dedd7dde4e83da3551fd875`):** `n=8` (`7429001..7429078`), `19m 10.68s`, `1.9654%` backbone / `0.3293%` total spread, `43 passed` WSL1. **`gdn_salience_kv` hit `100%` recall at `@16/@48/@80/@128` with `1,524 B` peak state (`-63.1%` vs SWA+KV `4,128 B`, `-92.6%` vs Global `20,576 B`) & lowest prose BPB `7.4936`** (`p_holm=0.007318` vs SWA, `9.253e-5` vs SWA+KV); SWA `100%` `@16` / chance beyond (`24.1–24.8%`); `pure_gdn` chance (`24.9–28.3%`); prose BPB `7.49–9.51` near/above uniform -> **`VPS-AUDIT-CLAUDE-W42` (`13a4c730`) + `R-W43-CODEX` (`a47bd628`) LAUNCHED!**
3. **`R-W40-FIX2` (`f89cd233`) -> `04e6744afc66e619cd5e4d08814ad4715c5a3509`:** Closed all `0/1/4/3` findings incl. `prereg:70` (`34 passed` WSL1, lines `1..158` `3be0c902...` intact) -> **`VPS-REAUDIT-CODEX-W40` (`38d820d4`) LAUNCHED!**
4. **`R-W35-FIX4` (`2f877c66`) -> `ab23795e...` -> `VPS-REAUDIT4-CODEX-W35` (`5a77627e`) -> `NEEDS REMEDIATION` (`0/0/1/2`, Codex `7.5/10`; `520 passed in 104.96s` VPS):** `L1` (Note 4) closed & `6/6` digests verified; remaining `M1` (`_is_count_rate` float32 route relaxes `n=64` past `1e-9` accepting `0.5000000596046448`), `L2` (surrogate `--lock` diagnostic) -> **Wake #98 P0 `R-W35-FIX5`!**
5. **`VPS-AUDIT-CODEX-W37B` (`73ccb044`) -> `PASS WITH FINDINGS` (`0/0/3/4`, Codex `7.5/10`; `1,731 passed in 691.66 s` VPS incl. `#131` & `test_optimizer_traces_once`):** `M1` complete-recipe/dev copy `384/384` disclosure, `M2` journal `null`/impossible-record validation (`exit 2`), `M3` `0o700`/`geteuid`/`0o022` artifact-root check, `L4–L7` -> **`R-W37B-FIX-CLAUDE-M1M3` (`044fe250`) LAUNCHED!**
6. **`VPS-AUDIT-CLAUDE-W41` (`294fea50`) -> `PASS WITH FINDINGS` (`0/0/2/3`, `8.0/10`; `1,501 passed in 627.76 s` VPS):** `0` code defects; `M1` headline tempering, `M2` `6.03–7.03` vs `4.24` unigram caveat, `L3–L5` (`1`-seed control, `_stream`/`verify_freeze`/t-test coverage, `_git`/`finally`/`tokens` typecheck) -> **`R-W41-FIX-CODEX-M1M2` (`3aa3463e`) LAUNCHED!**

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `3/6` VPS, `3/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `3/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT-CODEX-W40-I15-PPR-OOD-GATE: Second Cross-Family Read-Only Code, Method & Test Review of Wave 40 Remediation (04e6744a)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:38d820d41757b6491e459df5e3911c27e26b69d7f360cc6a078764b975f23026)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> expecting `1,496 passed` -> `#141`)
2. `[VPS-AUDIT-CLAUDE-SHOWCASE-W39-45TOPICS: Cross-Family Read-Only Full-Suite & Parity Audit of 45-Topic Showcase Refresh (431ee975)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:6b8041c678f7a81340ecb82f6216aa909ce1a5b365e5b53685e07226afe5bd9a)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> expecting `1,848 passed`)
3. `[VPS-AUDIT-CLAUDE-W42-D41-I48-WHY-SWA-NONDEGEN: Cross-Family Read-Only Code, Method & Test Audit of Wave 42 D#41 x I#48 Non-Degenerate Why-SWA Recall (c55ac21f)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:13a4c73083be5226fa69f63ab6a42ec7e34da394470fbcda31b926d318d89a3e)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> expecting `1,505 passed`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `3/6` Active TMT, `reachable`)
4. `[R-W37B-FIX-CLAUDE-M1M3: Close 3 Medium / 4 Low Audit Findings on feat/w37b-d52-d41-function-def-ast-recall (223f908a) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:044fe250bc11250d19713e623f87587aae5c59568e96bff2dd31f2a2ffa74ffc)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, closing `0/0/3/4`)
5. `[R-W41-FIX-CODEX-M1M2: Close 2 Medium / 3 Low Audit Findings on feat/w41-d41-i48-swa-vs-alternatives (6d2e71d4) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:3aa3463e3f19fe53557e4108f17fd4c0fbc49889ac05fa58ca288c1f146902aa)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, closing `0/0/2/3`)
6. `[R-W43-CODEX-D41-I48-GDN-KV-VS-SWA-PROSE-REGIME: Wave 43 D#41 x I#48 Joint Non-Degenerate Beyond-Window Recall & Sub-Unigram Prose Modeling (GDN+KV vs SWA+KV vs Global vs Linear, Fresh 8-Seed 8437001..8437078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:a47bd62826a4cdbe04052c80de66e376234d8f30ae49f78d0ebb196a7a32cf04)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, `0`-hit `8437001..8437078`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`4.45 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #98 P0 Priorities
1. **Launch `R-W35-FIX5`** on `ab23795e25598da423c0dab329d50bcd6fd57989`: keep strict `1e-9` float64 route ONLY when `n` is a power of 2 (like `n=64`), restrict the float32 fallback strictly to `abs(val - f32(k/n)) <= 1 * f32_ulp` (or exact `float32` representation of `mx.mean` for non-dyadic `n`), close `L2` surrogate `--lock` diagnostic, append Note 5!
2. Harvest **`VPS-REAUDIT-CODEX-W40`** (`38d820d4`), **`VPS-AUDIT-CLAUDE-SHOWCASE-W39`** (`6b8041c6`), & **`VPS-AUDIT-CLAUDE-W42`** (`13a4c730`) -> stage **PR Drafts `#141–#142`** or remediate!
3. Harvest **`R-W37B-FIX`** (`044fe250`), **`R-W41-FIX`** (`3aa3463e`), & **`R-W43-CODEX`** (`a47bd628`) -> launch cross-family VPS audits/re-audits!
4. Check `PR#39` (`click` CLI) upstream status for `main` merge & click-CLI impact.
