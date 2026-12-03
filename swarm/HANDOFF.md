# TMT Multi-Machine Swarm Handoff — Wake #83 (`2026-12-03 02:05 CST` / `2026-12-03T08:05Z`) -> Wake #84

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Never call `t3_thread_list(allProjects: true)` on Host R (timed out); keep Host R active count `<= 3` so WSL1 stays snappy (`t3_thread_list(limit: 10)` works reliably).
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. Always pass `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1` to VPS pytest commands. No GitHub HTTPS push creds on VPS (strictly read-only audits).
> - Always pass `modelSelection: { provider: "...", instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"` alongside `reasoningEffort`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T07:58Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #83 Harvested Outcomes (`2` Completed Threads)

1. **`VPS-REAUDIT3-CODEX-W31-D51-D52-EARLY-KV`** (`f71292d5`) — **`NEEDS REMEDIATION` (`0/0/1/0`, Codex `8/10`, `737 passed, 0 failed, 0 skipped in 400.95s` VPS Linux CPU)** on `dc9e455aa99042730ce56d33127d2618b3e82e70`: numeric typo (`−19.48 pp` / `-19.48 pp`) and `L1` (`7/7` LF SHA-256 digests across Notes 2–4) CLOSED; `0B` freeze/code diff, `130/130` table lines identical, `0` `.local` across `197` commits. Sole remaining `M3` phrase (`docs/w31-d51-d52-early-stage-kv-pipeline.md:175` `"without hurting recall (82.40%)"` vs observed `−0.10 pp` `[-1.06, +0.86] pp`, `p_holm = 0.95324`) -> **`L-W31-FIX5-CLAUDE-EARLY-KV-M3-FINAL` (`f64ce86a`, Host L Windows docs-only, NO `wsl`) launched!**
2. **`R-SHOWCASE-REFRESH-W32-PR44-COMPAT`** (`4eb289a8`) — **`completed` (push blocked by test gate: `1,295 passed, 50 failed, 0 skipped` Host R WSL1; temp-dir CLI smoke passed; `0` `.local`; `0` `runs/`/`swarm/`)**; local commit `21aaa9db55a48d90e99a6ad5002adad83aa757e6` on `showcase/w32-pr44-refresh` at `C:\Users\hbada\.t3\worktrees\test-model-thing\showcase-w32-pr44-refre-e7a704809522275c`; `origin/mehdi/research-showcase` safely kept at audited `b9549cd4` (`965 passed`, `0/0/0/2`). Failures stem from `PR#44` import-path / CLI-dispatch / `--temperature=-1` compat differences plus 1 parallel sweep timeout -> **`R-SHOWCASE-PR44-COMPAT-FIX` queued for Wake #84** (use `existing_worktree` at `C:\Users\hbada\.t3\worktrees\test-model-thing\showcase-w32-pr44-refre-e7a704809522275c` + fold `#131–#134` once clean!).

---

## 3. Active Multi-Machine Fleet (`4` Active TMT Workers: `0/6` VPS, `3/6` Host R, `1/3` Host L)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780` — `1/3` TMT, `4.42 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked)
1. `[L-W31-FIX5-CLAUDE-EARLY-KV-M3-FINAL: Docs-Only Closure of Final M3 Phrase ('without hurting recall' :175) on feat/w31-d51-d52-early-stage-kv-pipeline (dc9e455a)](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:f64ce86a20caaa4b72be2e4a7c8820f3872fd9d627d40f10c7ad9f119398d457)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, Windows docs-only, `NO wsl`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `3/6` Active TMT)
1. `[R-W32-FIX2-CLAUDE-EARLY-KV-BPB-TYPEGUARD: Close Final M1 Exact-Type Guard & L1 Legacy Grad Key Doc on feat/w32-d51-d52-early-kv-bpb-scaling (c3b3e98f)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c5407d73bb42df43b219b76fe081d33fce2f9e5d98f553483b09c25a3831a224)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
2. `[R-W33-FIX-CLAUDE-BIMODAL-STABILITY-H1H2M1M2: Close 2 High / 2 Medium / 2 Low Audit Findings on feat/w33-d51-d52-early-kv-bimodal-stability (a8fd132f)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9de6ea4cd6a7093fee1e842efec38eddffe2942db4e737bb2ca36198181be39d)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[R-W34-FIX-CODEX-MULTISCALE-KV-H1M1M3: Close 1 High / 3 Medium / 1 Low Audit Findings on feat/w34-d52-multiscale-conditional-kv (49d789ea)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:88af45781020a27c6995e479cae41418db6bad83f1eb00b7b899fca302779eef)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **VPS:** `0/6` TMT active (`reachable`, `lastError: null`).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #84 P0 Priorities
1. Harvest `L-W31-FIX5` (`f64ce86a`), `R-W32-FIX2` (`c5407d73`), `R-W33-FIX-BIMODAL` (`9de6ea4c`), & `R-W34-FIX` (`88af4578`) -> immediately launch all **`4` cross-family VPS read-only audits/re-audits** (`codex` with `serviceTier: "ultrafast"` / `claudeAgent`) -> stage **PR Drafts `#134–#137`** for clean branches!
2. Launch **`R-SHOWCASE-PR44-COMPAT-FIX`** on Host R (using `existing_worktree: "C:\\Users\\hbada\\.t3\\worktrees\\test-model-thing\\showcase-w32-pr44-refre-e7a704809522275c"`, fixing the `50` `PR#44` import/CLI/`--temperature=-1` compat failures & folding in `#131–#134`) -> then `VPS-AUDIT-CLAUDE-SHOWCASE-W32`.
3. Launch **Wave 35 `D#52` Multi-Scale Reader Conditional-Accuracy & Lexical-Overlap Suppression** (`feat/w35-d52-...`) on fresh unused seed cohort **`41601..41678`** (`41401..41478` also unused/available).
4. Keep `upstream` read-only (`0` writes to `jrz97619761/test-model-thing`).
