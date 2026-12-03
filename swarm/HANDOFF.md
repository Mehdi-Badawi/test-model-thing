# TMT Multi-Machine Swarm Handoff — Wake #93 (`2026-12-03 09:36 CST` / `2026-12-03T15:36Z`) -> Wake #94

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Launch Host R workers sequentially (one at a time). On W38b (`1,488 passed`), W39 (`1,475+1 ENOSYS skip`), and VPS Linux (`873` W33), `test_optimizer_traces_once` passed cleanly; run targeted suites for light Host R remediations and run full suites natively on Linux VPS.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`. Explicitly instruct auditors: **NEVER use `mktemp`/`rm -rf` wrappers** (run pytest directly in worktree) and **NEVER delegate to `claude-fable-5-2`**. Keep strict neutral engineering wording on Codex audits.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `effort: "medium"`; `cursor/grok-4.7`: `reasoning_effort: "medium"`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T15:29Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` `13:48:36Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074` (`0` new changes since Wake #92; latest replies remain `D#41` `jrz97619761` `14:03:04Z` SWA question & `PR#39` `13:48:36Z`). Strictly read-only — `0` external writes made.

---

## 2. Wake #93 Harvested Outcomes (`5` Completed)
1. **`VPS-AUDIT-CLAUDE-W38B` (`f1d9acd7`) -> `PASS WITH FINDINGS` (`0/0/2/4`, `8.5/10`, `1,488 passed, 0 failed, 0 skipped in 604.51s` VPS Linux):**
   - Verified `7b9b4e6496345f505aaadb6d99f09007b004fd7e`, `9/9` LF digests, `24/24` Holm rows (`df=7`), `6/6` untrained PPR controls `<45%`, `112`-byte causality locally (`0.0`). Sent `M1` (`PATH_MAX`/sibling+surrogate), `M2` (committed `112`-byte causality test), & `L3–L6` (incl. `os.fsync(dir_fd)` + Note 1 disclosures) to **`R-W38B-FIX` (`d6a4c1ac`)**.
2. **`R-W39-GROK-D41` (`37738643`) -> `ffed92e507ae44e83075107f239fc9c712f066db` (Freeze `2b1dfaab6101206582a2494abadf767fea1409d1`):**
   - `n=8` (`7841001..7841078`, `1,287.13s`), `1,475 passed, 1 skipped` (`#131` `ENOSYS`; `test_optimizer_traces_once` passed). Early `+0.008` lag null (`p_holm=1`); peak BPB at step 80 (`1.243–1.279`), yet **`tied_full` slope `-0.607` (`p_holm=0.0379`)** & **`decoupled` `-0.988` (`p_holm=0.0308`)** via slower post-step-80 overfitting (`2.060`/`1.827` vs `2.659` untied; syntax `0.656/0.656/0.812/0.312` n.s.) -> **`VPS-AUDIT-CLAUDE-W39` (`6d969f7e`) LAUNCHED!**
3. **`R-W32-FIX7` (`46d28f5c`) -> `cfb11cab1b9d9f0a479ae7b620fde828637c3c72`:** Fixed 24B `.w32tmp.<16hex>`, `_PATH_MAX=4095` sibling check, surrogate guard, `is` identity (`74` W32 passed, `303`-line prefix `1d243301...` intact) -> **`VPS-REAUDIT7-CODEX-W32` (`ce1a61b1`) LAUNCHED!**
4. **`R-W33-FIX5` (`caaee4fc`) -> `b5543422ee648ee2183251e02cebb6d48eeedd4d`:** Closed `M1/L1/L2` (`132` W33 passed in `38.95s`, `317`-line prefix `6dc115fa...` & `120` orig table lines intact) -> **`VPS-REAUDIT5-CODEX-W33` (`508eecd5`) LAUNCHED!**
5. **`R-W35-FIX2` (`effd9e14`) -> `5a2d8f271cf5138f140940b2961ecdb0280bc6fe`:** Closed `M3` (`seed_metric` count-derived `bank_hit`/`recall`, `b5984142...` exact rebuild of `30cc4b96...` journal with `0/72` & `0/300` changes) & `L1` (Note 2 clarifying `9` context unavailable = 3 loads × `{adj K8, adj K16, adj unrevised}` + `24` carried = `33`), + `PATH_MAX`/surrogate (`66` W35 passed, `750`-line prefix `88b7a9cc...` intact) -> **`VPS-REAUDIT2-CODEX-W35` (`653ad60d`) LAUNCHED!**

---

## 3. Active Multi-Machine Fleet (`7` Active TMT Workers: `4/6` VPS, `3/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `4/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT7-CODEX-W32-D51-D52-EARLY-KV-BPB: Seventh Read-Only Code & Test Review of Wave 32 Early-KV BPB Scaling (cfb11cab)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:ce1a61b1c6727ce3de50806e1286400545c54ee63675594a4180f03fd34c9a10)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#137`)
2. `[VPS-REAUDIT5-CODEX-W33-D51-D52-BIMODAL-STABILITY: Fifth Read-Only Code & Test Review of Wave 33 Bimodal Stability (b5543422)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:508eecd51016423ceef63d55ee8e556818c4671149fdd378b5f2a243895352d5)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#138`)
3. `[VPS-REAUDIT2-CODEX-W35-D52-MULTISCALE-TEACHER-FIX: Third Read-Only Code, Method & Test Review of Wave 35 Remediation (5a2d8f27)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:653ad60d005174f6c42fb900bc49c8698815ced5de45894fab75f5aa9c68635d)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#139`)
4. `[VPS-AUDIT-CLAUDE-W39-D41-BPE-TYING-CROSSOVER: Cross-Family Read-Only Code, Method & Test Audit of Wave 39 D#41 Long-Horizon BPE Weight-Tying Crossover (ffed92e5)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:6d969f7e90217be1973234c1aa946589d2e7d208b215495d864ca5d7f13ae8af)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> PR Draft `#140`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `3/6` Active TMT, `reachable`)
5. `[R-W38B-FIX-CODEX-KG-M1M2: Close 2 Medium / 4 Low Audit Findings on feat/w38b-i15-d52-kg-2hop-clean (7b9b4e64) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d6a4c1ac0e027c3c0b907922aad6aa92a5a057f772759d4703e17f69423da403)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, closing `M1`/`M2`/`L3–L6`)
6. `[R-W40-GROK-I15-PPR-OOD-GATE-PRESERVATION: Wave 40 I#15 x D#52 Confidence-Gated PPR OOD Prose Preservation vs Two-Hop KG Recall (Fresh 8-Seed 8913001..8913078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:4ec2a279a74deb5122d821823f224b9ab2c62f2ce1149e9b3022aa88c4d06f83)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`, `8913001..8913078`)
7. `[R-W37-CLAUDE-D52-D41-FUNCTION-DEF-AST-RECALL: Wave 37 D#52 x D#41 Made-Up Python Function Definition Recall, AST Validity & Semantic Equivalence (Base vs Context SWA vs Summary-Tree KV vs Internal Robin KV, Fresh 8-Seed 3589001..3589078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:31ad4130-37fa-4071-9069-ce1cc11b27c8)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, frozen `44f0e35d`, `O_EXCL` held-out running)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`3.96 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #94 P0 Priorities
1. Harvest **`VPS-REAUDIT7-W32`** (`ce1a61b1`), **`VPS-REAUDIT5-W33`** (`508eecd5`), **`VPS-REAUDIT2-W35`** (`653ad60d`), & **`VPS-AUDIT-CLAUDE-W39`** (`6d969f7e`) -> stage **PR Drafts `#137–#140`**!
2. Harvest **`R-W38B-FIX`** (`d6a4c1ac`), verify `148`-line prefix `6fd25e80...`, and launch **`VPS-REAUDIT-CLAUDE-W38B`** -> **PR Draft `#141`**.
3. Harvest **`R-W37`** (`31ad4130`) & **`R-W40`** (`4ec2a279`) -> launch cross-family VPS audits -> **PR Drafts `#142–#143`**.
4. Once `#137–#140` clear and/or `PR#39` (`click` CLI) merges to `upstream/main`, launch `mehdi/research-showcase` refresh updating `README.md:46`, folding `#135–#140`, and verifying `click` compatibility.
