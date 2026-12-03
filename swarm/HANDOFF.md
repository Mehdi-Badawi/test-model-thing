# TMT Multi-Machine Swarm Handoff — Wake #95 (`2026-12-03 11:09 CST` / `2026-12-03T17:09Z`) -> Wake #96

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Launch Host R workers sequentially (one at a time). On W38b (`1,498 passed`), W40 (`1,486 passed`), W39 (`1,476 passed`), and W33 (`886 passed`) natively on Linux VPS CPU, `test_optimizer_traces_once` and `#131` `renameat2` passed `0`-skipped; keep Host R remediations targeted (`test_w*.py`) and run full suites natively on Linux VPS.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`. Explicitly forbid `mktemp`/`rm -rf` wrappers (run pytest directly in worktree) and `claude-fable-5-2`. Keep strict neutral engineering wording on Codex audits.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `effort: "medium"`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T16:59Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` `13:48:36Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074` (`0` new changes since Wake #94; latest replies remain `D#41` `jrz97619761` `14:03:04Z` SWA question & `PR#39` `13:48:36Z`). Strictly read-only — `0` external writes made.

---

## 2. Wake #95 Harvested Outcomes (`5` Completed)
1. **`VPS-REAUDIT-CLAUDE-W38B` (`43de8a8b`) -> `APPROVED` (`0/0/0/0`, `9.5/10`, `0` blockers, `2` optional nits; `1,498 passed, 0 failed, 0 skipped in 607.86s` VPS):** Closed `M1/M2/L3–L6` on `91c5c5a2319861b71f35ae1cff9fab1b3d4a1e75` (`9/9` digests & `148`-line prefix `6fd25e80...` verified) -> **[PR Draft #138](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/138-w38b-i15-d52-kg-2hop-clean.md) STAGED!**
2. **`VPS-AUDIT-CODEX-W40` (`2aace154`) -> `NEEDS REMEDIATION` (`0/1/4/3`, Codex `6.5/10`, `1,486 passed in 604.32s` VPS):** Flagged `H1` (`w40_ppr_task.py:242` 257-way CE vs registered 4-choice CE), `M2` (OOD prose pool scored in dev), `M3` (line 31 untested Holm claim), `M4` (raw length + `U+DC80/U+DCFF`), `M5` (`.w40tmp.*` dest skip), `L6–L8` -> **`R-W40-FIX` (`ca6857de`) LAUNCHED!**
3. **`R-W32-FIX8` (`29b5ec93`) -> `35c5a9c7fb87f16456f484aeb12a441d8977ee0c`:** Closed `O_EXCL` no-unlink, leafless `/` & `.`, `U+DC80–U+DCFF` (`83 passed in 17.86s` WSL1, lines `1..325` `2999afdb...` intact) -> **`VPS-REAUDIT8-CODEX-W32` (`a6376a4a`) LAUNCHED!**
4. **`R-W35-FIX3` (`9533ccbd`) -> `89824732343508c15064e17022e5fa8938146566`:** Closed `n=64` exact count-quantized `unrestricted_recall`, `U+DC80–U+DCFF`, leafless `'/'`/`'.'` (`81 passed` WSL1, lines `1..785` `fa08cf43...` intact) -> **`VPS-REAUDIT3-CODEX-W35` (`06c55ced`) LAUNCHED!**
5. **`R-W39-FIX` (`6ffbca99`) -> `251aaeefb2b96c1fb9555c37ed0171a4be489c5c`:** Closed `M1–M3` & `L4–L8` (`46 passed in 3.41s` WSL1, `27` `def test_`, lines `1..88` `325ee774...` intact; git `run_w39_bpe_long_horizon.py` LF SHA-256 = `e002a92c1bf378237da32be4d6d560068fd96e56578e698d88368ee77f72fbf2`) -> **`VPS-REAUDIT-CLAUDE-W39` (`4319b3e9`) LAUNCHED!**

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `3/6` VPS, `3/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `3/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT8-CODEX-W32-D51-D52-EARLY-KV-BPB: Eighth Read-Only Code & Test Review of Wave 32 Early-KV BPB Scaling (35c5a9c7)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:a6376a4a-a1c0-4bb6-8d12-a6071ea89e46)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#139`)
2. `[VPS-REAUDIT3-CODEX-W35-D52-MULTISCALE-TEACHER-FIX: Fourth Read-Only Code, Method & Test Review of Wave 35 Remediation (89824732)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:06c55ced-a805-4b33-996e-3564e9e9d83b)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#140`)
3. `[VPS-REAUDIT-CLAUDE-W39-D41-BPE-TYING-CROSSOVER: Second Cross-Family Read-Only Code, Method & Test Audit of Wave 39 Remediation (251aaeef)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4319b3e9-95ab-4d05-b5c0-2725ef110229)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> PR Draft `#141`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `3/6` Active TMT, `reachable`)
4. `[R-W40-FIX-CLAUDE-PPR-H1M4: Close 1 High / 4 Medium / 3 Low Audit Findings on feat/w40-i15-ppr-ood-gate-preservation (ae716e63) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:ca6857de-8442-4a3f-a57f-7d601a6b111e)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, closing `0/1/4/3`)
5. `[R-W41-CODEX-D41-I48-WHY-SWA-VS-ALTERNATIVES: Wave 41 D#41 x I#48 Controlled Comparison of SWA + SalienceKV vs Pure Recurrence, Global Attention & Kernel Linear Attention (Fresh 8-Seed 6418001..6418078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:2c4a9f5d-1829-4faf-8b79-ffad2667eb59)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, `0`-hit `6418001..6418078`)
6. `[R-W37B-CLAUDE-D52-D41-FUNCTION-DEF-AST-RECALL: Wave 37b D#52 x D#41 Made-Up Python Function Definition Recall, AST Validity & Semantic Equivalence (Fresh 8-Seed 9371001..9371078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:c330d6da-766d-47b7-8b88-1d761e94e7b6)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `0`-hit `9371001..9371078`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`3.80 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #96 P0 Priorities
1. Harvest **`VPS-REAUDIT8-W32`** (`a6376a4a`), **`VPS-REAUDIT3-W35`** (`06c55ced`), & **`VPS-REAUDIT-CLAUDE-W39`** (`4319b3e9`) -> stage **PR Drafts `#139–#141`**!
2. Harvest **`R-W40-FIX`** (`ca6857de`), verify `158`-line prefix `3be0c902...` & LF digests -> launch **`VPS-REAUDIT-CODEX-W40`** -> **PR Draft `#142`**!
3. Harvest **`R-W37B`** (`c330d6da`) & **`R-W41`** (`2c4a9f5d`) -> launch cross-family VPS audits -> **PR Drafts `#143–#144`**.
4. Check `PR#39` (`click` CLI) upstream status & once `#139–#141` clear, launch `mehdi/research-showcase` refresh updating `README.md:46`, folding `#135–#141`, and verifying `click` compatibility.
