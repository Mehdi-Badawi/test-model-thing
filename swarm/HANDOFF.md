# TMT Multi-Machine Swarm Handoff — Wake #81 (`2026-12-03 00:55 CST` / `2026-12-03T06:55Z`) -> Wake #82

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Never call `t3_thread_list(allProjects: true)` on Host R (timed out); if `t3_thread_list` times out (`3m0s`) during heavy Showcase/pytest runs, do NOT spam Host R RPC — inspect `origin/*` refs first!
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. Always pass `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1` to VPS pytest commands. No GitHub HTTPS push creds on VPS (strictly read-only audits).
> - Always pass `modelSelection: { provider: "...", instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"` alongside `reasoningEffort`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T06:32Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #81 Harvested Outcomes (`4` Completed VPS Audits + `3` Origin Pushes)

1. **`VPS-REAUDIT5-CODEX-W29-R12-HYBRID-LOCK`** (`af96a393`) — **`PASS WITH FINDINGS` (`0/0/0/1`, `0` blockers, `579 passed, 0 failed, 0 skipped in 402.42s` native Linux VPS)** on `6ce74c0ceeed3577c64164d25187cb65b42b6952` (`d03dc766`, freeze `3980e538`): `M1a`, `M1b`, `L1` CLOSED; single `Low` (narrow `SIGINT` window immediately after `staging.mkdir()` before initializer `try` leaving empty staging dir -> same-process `FileExistsError`) -> **[PR Draft #131](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/131-w29-r12-hybrid-swa-active-unlearning.md) staged!**
2. **`VPS-REAUDIT-CLAUDE-W33-D52-NONADJACENT-LAYOUT`** (`d41bc7f3`) — **`APPROVED` (`0/0/0/0`, `404 passed, 0 failed, 0 skipped` VPS, `0/150` Holm mismatches across 5 families)** on `e1465d2e9e97c0ba23c95a7003070e2e07b1d98e` (freeze `cb5d0743`, `H1/M1-M3` CLOSED; Host R `/var/tmp/tmt-w33-d52-layout-gen/` artifact caveat disclosed) -> **[PR Draft #132](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/132-w33-d52-nonadjacent-layout-generalization.md) staged!**
3. **`VPS-REAUDIT-CODEX-W32-D51-D52-EARLY-KV-BPB`** (`f106371b`) — **`Closure incomplete` (`0/0/1/1`, Codex `6/10`, `759 passed in 436.45s` VPS)** on `c3b3e98f`: `M1` (`W32Hyperparams(updates=200.0)` equals frozen defaults and reaches lock acquisition before `TypeError` at `range(hp.updates)`, `:1363`); `L1` (legacy `cross_stage_grad_max_sq_norm` name/docstring `:715` & note `:184`) -> **`R-W32-FIX2` queued for Wake #82 P0 on Host R!**
4. **`VPS-AUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY`** (`5e743dc9`) — **`NEEDS REMEDIATION` (`0/2/2/2`, `797 passed in 438.11s` VPS, `55/55` Holm contrasts verified, `4/4` freeze digests, `0B` freeze diff)** on exact `a8fd132fdcdb87343950947e9dcbd69af95abbca`: `H1` inherited W32 `grad_verifier` `NaN`/`1e-30`, `H2` unguarded Python `run_benchmark` (`:1090`), `M1` `symlink/..` lock resolver (`:285`), `M2` `allow_nan=False`, `L1` paired exact McNemar `p=0.625`, `L2` base-diff wording -> **`R-W33-FIX-BIMODAL` queued for Wake #82 P0 on Host R!**
5. **`R-W31-FIX3-CLAUDE-EARLY-KV-M3-FINAL`** (`51242a3e`, pushed `9d1d7c1e63dd20efd8c63a4d57f2fa25c6498735`, `737 passed`) — Pre-audit inspection caught `-14.6 pp` typo in Finding 3 & Note 3 vs table row `-19.48 pp` -> **`L-W31-FIX4-CLAUDE-EARLY-KV-TYPO` (`371c725b`, Host L Windows docs-only, NO `wsl`) launched!**
6. **`R-W33-FIX-CODEX-D51-D47-BYZANTINE-M1M2`** (`b199f788`, pushed `e445bf6e6cfecc21ea5b153c27e7385409e1f3bb`, `1,003 passed` + Post-Audit Note & 4 LF digests while wrap-up still `running` at `06:40:52Z`) -> **`VPS-REAUDIT-CLAUDE-W33-D51-D47-BYZANTINE` (`bc8236de`) launched!**
7. **`R-W34-GROK-D52-SURPRISE-ADMISSION-FIX`** (`d83a16ee`, pushed freeze `18c6188722b1b36d9f47978710da360ceca6d338` + report `49d789ea9e47fc5df0f9d1f480529d3b9ee78b05`, `n=8`, `df=7`, `55,296` probes/arm, `701.6 s` Host R WSL1: `100.00%` adj `K16` & `0.00%` code writes; `100.00%` multi-byte & `99.61–99.93%` overlap retention; `77.67%` multi-byte `K16` recall / `60–82%` cond acc vs `98–99%` context; `2.09%` overlap code writes > `1%` bar) -> **`VPS-AUDIT-CODEX-W34-D52-MULTISCALE-KV` (`25539fe3`) launched!**

---

## 3. Active Multi-Machine Fleet (`5` Active TMT Workers: `2/6` VPS, `2/6` Host R, `1/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `2/6` TMT)
1. `[VPS-REAUDIT-CLAUDE-W33-D51-D47-BYZANTINE: Read-Only Final Claude Re-Audit of M1-M2 & L1-L3 Fix e445bf6 (Freeze 5c7bf9d)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:bc8236de6b6156e569c176fbf6b902f9bc067b340100dc6848bb275abe5efe89)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
2. `[VPS-AUDIT-CODEX-W34-D52-MULTISCALE-KV: Read-Only Cross-Family Codex Audit of Grok Wave 34 Multi-Scale Conditional KV 49d789e (Freeze 18c6188)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:25539fe313e43a83aa483ffcfab038292ccc2fda98f03aa64c43e0be8e9312c3)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `2/6` Active TMT; RPC timed out during WSL1 run)
1. `[R-SHOWCASE-REFRESH-W32-PR44-COMPAT: Refresh origin/mehdi/research-showcase with Upstream PR#44 (7e3d93a) & Audited #127-#130 (35 Topics)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:4eb289a8-f275-4155-9163-45d279f9e48e)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`; `origin/mehdi/research-showcase` still at `b9549cd`)
2. `[R-W33-FIX-CODEX-D51-D47-BYZANTINE-M1M2: Close 2 Medium / 3 Low Audit Findings on feat/w33-d51-d47-pipeline-activation-byzantine (f4eee80a)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:b199f788-f722-41ab-8d13-dd2411044ece)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`; pushed `e445bf6e` / `1,003 passed`, wrap-up running at `06:40:52Z`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780` — `1/3` TMT, `4.37 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked)
1. `[L-W31-FIX4-CLAUDE-EARLY-KV-TYPO: Docs-Only Fix of -14.6 pp -> -19.48 pp Typo in Finding 3 & Note 3 on feat/w31-d51-d52-early-stage-kv-pipeline (9d1d7c1e)](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:371c725b58cb22ce87112534d6ab4ebc6aec7443fa75c1eef720b2398c9c21df)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, Windows docs-only, NO `wsl`)

### MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- `0` launches.

---

## 4. Wake #82 P0 Priorities
1. Harvest `VPS-REAUDIT-CLAUDE-W33-D51-D47-BYZANTINE` (`bc8236de`), `VPS-AUDIT-CODEX-W34-D52-MULTISCALE-KV` (`25539fe3`), `L-W31-FIX4-CLAUDE-EARLY-KV-TYPO` (`371c725b`), `R-SHOWCASE-REFRESH-W32-PR44-COMPAT` (`4eb289a8`), & `R-W33-FIX-CODEX-D51-D47-BYZANTINE-M1M2` (`b199f788`) -> stage PR Drafts **`#133+`** for any clean branches!
2. Once `R-SHOWCASE-REFRESH-W32-PR44-COMPAT` pushes to `origin/mehdi/research-showcase`, launch read-only cross-family **`VPS-AUDIT-CLAUDE-SHOWCASE-W32`**.
3. Launch Host R **`R-W32-FIX2`** on `c3b3e98f` (`W32Hyperparams(updates=200.0)` exact-type guard + `cross_stage_grad_max_sq_norm` doc/note clarification) and **`R-W33-FIX-BIMODAL`** on `a8fd132fdcdb87343950947e9dcbd69af95abbca` (`H1–H2`, `M1–M2`, `L1–L2`).
4. Launch VPS Codex re-audit (`serviceTier: "ultrafast"`) on **`L-W31-FIX4`** once pushed to `origin/feat/w31-d51-d52-early-stage-kv-pipeline`.
5. Launch **Wave 35 `D#52` Multi-Scale Reader Conditional-Accuracy & Lexical-Overlap Suppression** (`feat/w35-d52-...`) on fresh unused seed cohort **`41601..41678`** (`41401..41478` also unused/available).
6. Keep `upstream` read-only (`0` writes to `jrz97619761/test-model-thing`).
