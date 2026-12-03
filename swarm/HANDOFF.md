# TMT Multi-Machine Swarm Handoff — Wake #85 (`2026-12-03 03:54 CST` / `2026-12-03T09:54Z`) -> Wake #86

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Host R worktrees live on `D:\t3-home\.t3\worktrees\test-model-thing\...` (verify via `t3_worktree_list`). Never issue parallel `t3_thread_launch` calls on Host R when WSL1 is loaded (launch one at a time, keep active count `<= 3`, avoid `t3_thread_list(allProjects: true)`).
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. Always pass `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1` to VPS pytest commands. No GitHub HTTPS push creds on VPS (strictly read-only audits).
> - Always pass `modelSelection: { provider: "...", instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"` alongside `reasoningEffort`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T09:28Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #85 Harvested Outcomes & PR Draft `#134` Staged (`7` Completed Threads Total)

1. **`VPS-REAUDIT-CLAUDE-W34-D52-MULTISCALE-KV`** (`mcp:2dd38b1d-3460-4f9e-a10e-9c16aa7022fa`) -> **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers, `433 passed, 0 failed, 0 skipped in 61.17s` native Linux VPS CPU)** on `87e984bcb43b5740117ff0507807babd89656ea6` (freeze `18c6188722b1b36d9f47978710da360ceca6d338`):
   - Closed ALL `H1/M1/M2/M3/L1` findings; `DEV_SEEDS = (11, 22, 33)` diagnostic matched published table identically (`0%` multibyte, `8.20–8.38%` adj bag-only, `25.87% / 45.53%` lexical_overlap at `0.15 / 0.40`); `300/300` Holm contrasts `0` mismatches; `5/5` frozen + `5/5` remediated + pre-note `d8213320...` LF digests verified; `run_job(11)` byte-identical across `49d789ea` and `87e984bc`; `2` non-blocking Low notes (`uint32` slot dtype wraparound; missing metric keys exiting `1` vs `2`) -> **[PR Draft #134](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/134-w34-d52-multiscale-conditional-kv.md) staged!** (`R-W34-FIX` marked `completed`).
2. **`VPS-REAUDIT4-CODEX-W31-D51-D52-EARLY-KV`** (`mcp:8ef7bbe0-d685-4681-9fd4-1bf0240ad6a3`) -> **`NEEDS REMEDIATION` (`0/0/1/0`, Sol `6/10`, `737 passed in 422.72s` VPS)** on `449c47fb`: `:175` & `2/2` Note 5 digests CLOSED; sole remaining `M3` was line `:24` (`"Matches ... primary recovery mechanism"`) -> **`L-W31-FIX6-CLAUDE-EARLY-KV-LINE24`** (`mcp:a71bbd62-fb1d-49bb-b3e3-d9cc2cb45cc6`, Windows docs-only, `NO wsl`) launched & **`completed`** in `1m 13s`, pushing **`a77db6fe37b772c799b4dbe99f5066d4b1c6085a`** (`0B` code/prereg diff, `130/130` table lines intact, `2/2` Note 6 LF digests `043ba2e0...` & `001fe53e...` verified) -> **`VPS-REAUDIT5-CODEX-W31-D51-D52-EARLY-KV` launched!**
3. **`VPS-REAUDIT2-CODEX-W32-D51-D52-EARLY-KV-BPB`** (`mcp:5502161e-085c-489f-8488-675b68d94e46`) -> **`NEEDS REMEDIATION` (`0/0/2/0`, `765 passed in 436.55s` VPS)** on `acc38262`: `L1` & `4/4` Note 2 digests CLOSED, `0B` prereg diff; `2` remaining `M1` edge cases (`verify_seed_split` `:189` calling `int(s)` before `:1377`, and shallow tuple check `:1369` allowing `eval_spans=(16.0, 48.0, 80.0)` before lock) -> **`R-W32-FIX3-CLAUDE-EARLY-KV-BPB-NESTEDGUARD` launched!** (`R-W32-FIX2` marked `completed`).
4. **`R-W33-FIX-CLAUDE-BIMODAL-STABILITY-H1H2M1M2`** (`mcp:launch:9de6ea4cd6a7093fee1e842efec38eddffe2942db4e737bb2ca36198181be39d`) **`completed`** at `09:43:26Z`, pushing **`eea5bcfaa22f72def5c69d7a1ad87e968e997e46`** (`0B` prereg diff vs `5106d762`, `5/5` LF digests verified incl. `HEAD_204 22ce2d34...`, closed `H1`/`H2`/`M1`/`M2`/`L1`/`L2`; Host R WSL1 got `824 passed, 1 failed` ONLY on unrelated `test_parallel_sweep_matches_serial` `90s` timeout under Host R WSL1 slowdown [`8 passed in 139s` isolated]) -> **`VPS-REAUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY` launched!**
5. **True Showcase Local Worktree Path Verified:** `t3_worktree_list` on Host R confirmed `D:\t3-home\.t3\worktrees\test-model-thing\showcase-w32-pr44-refre-e7a704809522275c` (`21aaa9db55a48d90e99a6ad5002adad83aa757e6`) -> **`R-SHOWCASE-PR44-COMPAT-FIX` launched!**

---

## 3. Active Multi-Machine Fleet (`4` Active TMT Workers: `2/6` VPS, `2/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `2/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT5-CODEX-W31-D51-D52-EARLY-KV: Read-Only Final Codex Re-Audit of Line 24 M3 Closure a77db6f (Freeze f870fe9)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:aa14c3d0-07bf-4ea2-be67-19d3093aacdf)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)
2. `[VPS-REAUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY: Read-Only Final Codex Re-Audit of H1-H2/M1-M2/L1-L2 Fix eea5bcf (Freeze 5106d76)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:af75138a-e5ee-4ae8-b332-e3adc535c06a)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `2/6` Active TMT)
1. `[R-W32-FIX3-CLAUDE-EARLY-KV-BPB-NESTEDGUARD: Close Pre-Coercion Seed Guard & Recursive Nested Tuple Type Guard on feat/w32-d51-d52-early-kv-bpb-scaling (acc38262)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:3cc819ca54df92aecb3d506ff8c9162eca8b51018e515259f7f0c0becab3e27d)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
2. `[R-SHOWCASE-PR44-COMPAT-FIX: Fix 50 PR#44 Compat Test Failures in 21aaa9db Worktree, Fold Audited #131-#134 (39 Topics), & Push origin/mehdi/research-showcase](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:cff3e6d7073a311a0c82e18c5781bc61ff47528a73505f3b348237cf4b05ab8c)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`, `D:\t3-home\.t3\worktrees\test-model-thing\showcase-w32-pr44-refre-e7a704809522275c`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`4.20 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #86 P0 Priorities
1. Harvest `VPS-REAUDIT5-CODEX-W31-D51-D52-EARLY-KV` (`aa14c3d0`, `a77db6fe`) and `VPS-REAUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY` (`af75138a`, `eea5bcfa`) -> stage **PR Drafts `#135–#136`** for clean branches!
2. Harvest `R-W32-FIX3` (`3cc819ca`) & `R-SHOWCASE-PR44-COMPAT-FIX` (`cff3e6d7`) -> immediately launch **`VPS-REAUDIT3-CODEX-W32-D51-D52-EARLY-KV-BPB`** (`ultrafast`) & **`VPS-AUDIT-CLAUDE-SHOWCASE-W32`** -> PR Draft `#137` + Showcase complete!
3. Launch **Wave 35 `D#52` Multi-Scale Reader Teacher Alignment & Lexical-Overlap Suppression** (`feat/w35-d52-...`) on fresh unused seed cohort **`41601..41678`** (`41401..41478` also unused), directly attacking Wave 34's verified `DEV_SEEDS` bottleneck (`25.87–45.53%` older-slot teacher mismatch under `lexical_overlap`, `2.09%` overlap code writes > `1%` bar, and `59.70–78.04%` vs `97.84–98.88%` conditional accuracy gap).
4. Keep `upstream` strictly read-only (`0` writes to `jrz97619761/test-model-thing`).
