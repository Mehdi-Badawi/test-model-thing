# TMT Multi-Machine Swarm Handoff — Wake #96 (`2026-12-03 12:02 CST` / `2026-12-03T18:02Z`) -> Wake #97

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. **CRITICAL:** Launch Host R workers STRICTLY sequentially (one per tool-call turn) — concurrent `t3_thread_launch` on Host R causes `git fetch origin failed` during worktree prep (as hit in `R-W40-FIX` `ca6857de`). Run targeted `test/runtime/test_w*.py` on Host R WSL1 and defer full suites natively to Linux VPS.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`. Forbid `mktemp`/`rm -rf` wrappers (run pytest directly in worktree) and `claude-fable-5-2`. Keep strict neutral engineering wording on Codex audits.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `options: [{ id: "effort", value: "medium" }]`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T17:47Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` `13:48:36Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074` (`0` new external changes since Wake #95; latest replies remain `D#41` `jrz97619761` `14:03:04Z` SWA question & `PR#39` `13:48:36Z`). Strictly read-only — `0` external writes made.

---

## 2. Wake #96 Harvested Outcomes (`6` Threads)
1. **`VPS-REAUDIT8-CODEX-W32` (`a6376a4a`) -> `PASS WITH FINDINGS` (`0/0/0/1`, `9.5/10`, `0` blockers; `817 passed, 0 failed, 0 skipped in 483.55s (0:08:03)` VPS):** Closed `L1`/`M1` on `35c5a9c7fb87f16456f484aeb12a441d8977ee0c` (`5/5` digests & `325`-line prefix `2999afdb...` verified) -> **[PR Draft #139](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/139-w32-d51-d52-early-kv-bpb-scaling.md) STAGED!**
2. **`VPS-REAUDIT-CLAUDE-W39` (`4319b3e9`) -> `APPROVED` (`0/0/0/0`, `9.5/10`, `0` blockers; `1,508 passed, 0 failed, 0 skipped in 657.83s (0:10:57)` VPS — `1,476` + `32`):** Closed all `M1–M3` & `L4–L8` on `251aaeefb2b96c1fb9555c37ed0171a4be489c5c` (`6/6` digests & `88`-line prefix `325ee774...` verified) -> **[PR Draft #140](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/140-w39-d41-bpe-long-horizon-tying.md) STAGED!**
3. **`VPS-REAUDIT3-CODEX-W35` (`06c55ced`) -> `NEEDS REMEDIATION` (`0/0/1/2`, Codex `8/10`; `514 passed in 130.13s (0:02:10)` VPS):** Flagged `M1` `--per-cell 12` MLX float32 `1/12=0.0833333358168602` (`2.48e-9 > 1e-9`), `L1` Note 3 overstating agreement vs Note 1 + `b5984142...` vs `ab6d953a...`, `L2` CLI tests discarding stderr -> **`R-W35-FIX4` (`2f877c66`) LAUNCHED!**
4. **`R-W40-FIX` (`ca6857de`) -> `FAILED` (`git fetch origin failed`):** Concurrent Host R launch collision -> **`R-W40-FIX2` (`f89cd233`) RELAUNCHED SEQUENTIALLY!**
5. **`R-W37B-CLAUDE` (`c330d6da`) -> `223f908a3830965a16ed68190a203c48c67a2378` (freeze `565896b72bc92bf8763a5ab47c6799945878c507`):** `n=8` (`9371001..9371078`), `0.36%` spread, `796.4s`, `269 passed` (`84.6s`/`91.7s` WSL1); Robin `1.000` AST & `96.7–100%` stop, sem-equiv `0.93–0.97` / `0.83–0.87` vs `0.07–0.10` dense (`p_holm<0.0001`), Robin BPB beats summary `0.32–0.44` (`p_holm=0.0002–0.0084`), Robin vs summary recall/sem-equiv unresolved (`p_holm>=0.40`) -> **`VPS-AUDIT-CODEX-W37B` (`73ccb044`) LAUNCHED!**
6. **`R-W41-CODEX` (`2c4a9f5d`) -> `6d2e71d45bd8d0e6d84e98df3dcf717f5ad12be9` (freeze `f0862a97b716f6d06b21cd2b22f75e482aff08de`):** `n=8` (`6418001..6418078`), `1.9261%` backbone / `0.3227%` total spread, `21m54.32s`, `39 passed`; SWA `87.1%` less peak attention state vs global (`2,656B vs 20,576B`), SWA beats `pure_tmt0` unseen prose (`6.3930 vs 7.0313`, `p_holm=0.00991`), `pure_gdn` beats SWA (`6.0271`, `p_holm=0.04027`), all `20` recall `p_holm=1.00` -> **`VPS-AUDIT-CLAUDE-W41` (`294fea50`) + `R-W42-CODEX` (`c247e7dc`, non-degenerate recall regime) LAUNCHED!**

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `2/6` VPS, `4/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `2/6` Active TMT, `reachable`)
1. `[VPS-AUDIT-CODEX-W37B-D52-D41-FUNCTION-DEF-AST: Cross-Family Read-Only Code, Method & Test Review of Wave 37b D#52 x D#41 Function-Def AST Recall (223f908a)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:73ccb0449760677b323d8fe79e6f0e1a313ec9f06e806cc7419668076a5571aa)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> expecting `1,731 passed`)
2. `[VPS-AUDIT-CLAUDE-W41-D41-I48-WHY-SWA: Cross-Family Read-Only Code, Method & Test Audit of Wave 41 D#41 x I#48 SWA vs Alternatives (6d2e71d4)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:294fea5067e9327ad3b64b0c294273eb18dca8e916bee1078508712d7b54d19b)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> expecting `1,501 passed`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `4/6` Active TMT, `reachable`)
3. `[R-W40-FIX2-CLAUDE-PPR-H1M4: Relaunch Remediation Closing 1 High / 4 Medium / 3 Low Findings on feat/w40-i15-ppr-ood-gate-preservation (ae716e63) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:f89cd2330307b06034676bfdf09868755c9f94d77c6fdceb4a6917f46e5799d7)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, closing `0/1/4/3`)
4. `[R-W35-FIX4-CLAUDE-PERCELL12-FLOAT32: Close Final M1 Float32 per-cell=12 unrestricted_recall Quantization & L1/L2 Findings on feat/w35-d52-multiscale-teacher-overlap-fix (89824732) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2f877c665005617ac7f8c1b1fcf5fd16580ae8599f50df9f99b50aac0068dee3)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, closing `0/0/1/2`)
5. `[R-SHOWCASE-REFRESH-W39-45TOPICS: Integrate Audited #135-#140 (W31/W32/W33/W36/W38b/W39) onto mehdi/research-showcase (a1f64693 -> 45 Topics) & Fix README.md:46](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:070e25de89373c744070d3b012ad511ad508946077339fe26c850cdac6d054fd)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> `45` topics `#1–#140`)
6. `[R-W42-CODEX-D41-I48-WHY-SWA-NONDEGEN-RECALL: Wave 42 D#41 x I#48 Why SWA vs GDN, Global Attn & Linear Attn in the Non-Degenerate Beyond-Window Recall Regime (Fresh 8-Seed 7429001..7429078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c247e7dc206c07ffbf7607ad030caec57310a9749959a37acf0a917a5db15538)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, `0`-hit `7429001..7429078`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`3.73 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #97 P0 Priorities
1. Harvest **`VPS-AUDIT-CODEX-W37B`** (`73ccb044`) & **`VPS-AUDIT-CLAUDE-W41`** (`294fea50`) -> stage PR Drafts or launch remediations as warranted!
2. Harvest **`R-W35-FIX4`** (`2f877c66`) & **`R-W40-FIX2`** (`f89cd233`), verify digests/prefixes -> launch **`VPS-REAUDIT4-CODEX-W35`** & **`VPS-REAUDIT-CODEX-W40`**!
3. Harvest **`R-SHOWCASE-REFRESH-W39-45TOPICS`** (`070e25de`) -> launch cross-family **`VPS-AUDIT-CLAUDE-SHOWCASE-W39-45TOPICS`** (running full `1,800+` native Linux CPU pytest suite + `#135–#140` byte-exact audit!).
4. Harvest **`R-W42-CODEX`** (`c247e7dc`) -> launch cross-family **`VPS-AUDIT-CLAUDE-W42`**!
5. Check `PR#39` (`click` CLI) upstream status for `main` merge & click-CLI impact.
