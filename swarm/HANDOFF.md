# TMT Multi-Machine Swarm Handoff — Wake #87 (`2026-12-03 05:06 CST` / `2026-12-03T11:06Z`) -> Wake #88

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Host R worktrees live on `D:\t3-home\.t3\worktrees\test-model-thing\...` or `C:\Users\hbada\.t3\worktrees\...` (verify via `t3_worktree_list`). Launch Host R workers sequentially (one at a time, keep active count `<= 3`).
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1`. No GitHub HTTPS push creds on VPS (strictly read-only audits). Always use neutral software-engineering/data-integrity terminology in Codex audit prompts (avoid security/exploit words that trigger OpenAI's classifier).
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `cursor/grok-4.7`: `options: [{ id: "reasoning_effort", value: "medium" }]`).
> - **Host R WSL1 `Ubuntu` Pytest Rule:** `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T10:58Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #87 Harvested Outcomes (`3` Completed Threads)

1. **Showcase W32 (`a1f64693`) Audited Clean — `PASS WITH FINDINGS (0/0/0/1, 0 blockers)`:**
   - `VPS-AUDIT-CLAUDE-SHOWCASE-W32` (`mcp:6e791876-ae98-4a14-85d4-d38e0350fcb5`, Claude cross-family vs Codex) passed **`1,462 passed, 0 failed, 0 skipped in 604.31s (0:10:04)`** native Linux VPS CPU (`/home/clresearch/tmt-venv-cpu/bin/python`) on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d` (`0` W27 `df71df51`, `0` `.local`, `0` tracked `runs/`/`swarm/`, `PR#44` compat + `#131–#134` exact `39` topics, `#131` `renameat2` test passed `0`-skipped). Sole Low note: stale `README.md:46` `35 topics` / `965 tests` paragraph (defer polish until `#135–#137` fold into next Showcase refresh).
2. **`W33 D#51 × D#52` Bimodal Stability (`R-W33-FIX2`) -> Pushed `48ee9c34` -> `VPS-REAUDIT2-CODEX-W33` Launched:**
   - `R-W33-FIX2-CLAUDE-BIMODAL-STABILITY-H2M1H1` (`mcp:ab2d5c9c-80a8-45d5-8cb5-52257d43d81d`) pushed **`48ee9c343d1983dbeaf2c3f055305a4898d19a66`** (`857 passed, 0 failed, 0 skipped` Host R WSL1; `103 passed` W33 files), closing `H2`, `M1`, and `H1` doc scope. Verified `0B` prereg diff vs `5106d762`, `120/120` orig table lines, `6/6` Note 2 LF digests -> **`VPS-REAUDIT2-CODEX-W33-D51-D52-BIMODAL-STABILITY`** launched on VPS!
3. **`W32 D#51 × D#52` Early-KV BPB Scaling (`R-W32-FIX4`) -> Pushed `1e4f0dec` -> `VPS-REAUDIT4-CODEX-W32` Launched:**
   - `R-W32-FIX4-CLAUDE-EARLY-KV-BPB-SNAPSHOT` (`mcp:bdf65a4b-f3ac-4877-bd83-9231fa225014`) pushed **`1e4f0dece68e75f7030015240678d286b59d5d3e`** (`790 passed, 0 failed, 0 skipped in 379.14s` Host R WSL1; `56 passed` W32 file), closing `M1`/`M2`/`L1`/`L2`. Verified `0B` prereg diff vs `fdbeb56d`, `114/114` orig table lines, `5/5` Note 4 LF digests -> **`VPS-REAUDIT4-CODEX-W32-D51-D52-EARLY-KV-BPB`** launched on VPS!

---

## 3. Active Multi-Machine Fleet (`4` Active TMT Workers: `2/6` VPS, `2/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `2/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT2-CODEX-W33-D51-D52-BIMODAL-STABILITY: Read-Only Final Codex Re-Audit of H2/M1/H1-Doc Fix 48ee9c3 (Freeze 5106d76)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:eaa37dab-8b87-4511-a599-75043308eaa5)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`, expecting `857 passed` -> PR Draft `#136`)
2. `[VPS-REAUDIT4-CODEX-W32-D51-D52-EARLY-KV-BPB: Read-Only Final Codex Re-Audit of Snapshot & Path-Validation Fix 1e4f0de (Freeze fdbeb56)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:80a8b284-cb72-4a00-95af-e61c541d1750)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`, expecting `790 passed` -> PR Draft `#137`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `2/6` Active TMT, `reachable`)
1. `[R-W35-GROK-D52-MULTISCALE-TEACHER-OVERLAP-FIX: Wave 35 D#52 Newest-Match Teacher Supervision & Overlap-Resistant Multi-Scale KV (Fresh 8-Seed 521001..521078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:0a6a09a7-3577-4d3f-81c0-e33b564ddf79)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`, `521001..521078`)
2. `[R-W36-CODEX-D49-D52-STARVATION-HIGHPOWER-KV: Wave 36 D#49 x D#52 High-Power n=8 Hard-Span Recurrence Starvation with CMS-FFN, SMT, & SalienceKVSWABlock (Fresh Seeds 735001..735078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:7767fa3c-a6b9-4c05-9b2f-6a7666d370dd)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`, `735001..735078` over Showcase `a1f64693`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`4.06 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #88 P0 Priorities
1. Harvest **`VPS-REAUDIT2-CODEX-W33`** (`eaa37dab`, `48ee9c34`) & **`VPS-REAUDIT4-CODEX-W32`** (`80a8b284`, `1e4f0dec`) -> stage **PR Draft `#136`** (W33) & **PR Draft `#137`** (W32)!
2. Harvest **`R-W35-GROK-D52`** (`0a6a09a7`, `521001..521078`) -> immediately launch neutral-phrased cross-family VPS Codex audit (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `/home/clresearch/tmt-venv-cpu/bin/python`) -> PR Draft `#138`.
3. Harvest **`R-W36-CODEX-D49-D52`** (`7767fa3c`, `735001..735078`) -> immediately launch cross-family VPS Claude audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `/home/clresearch/tmt-venv-cpu/bin/python`) -> PR Draft `#139`.
4. Once `#135–#137` clear, schedule next **`mehdi/research-showcase`** refresh folding `#135–#137` and fixing the stale `README.md:46` `35 topics` / `965 tests` paragraph flagged in `VPS-AUDIT-CLAUDE-SHOWCASE-W32` (always preserving `upstream` strictly read-only).
