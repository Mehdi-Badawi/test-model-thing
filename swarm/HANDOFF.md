# TMT Multi-Machine Swarm Handoff — Wake #84 (`2026-12-03 02:50 CST` / `2026-12-03T08:50Z`) -> Wake #85

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Never call `t3_thread_list(allProjects: true)` on Host R (timed out); keep Host R active count `<= 3` so WSL1 stays snappy (`t3_thread_list(limit: 10)` works reliably when not overloaded).
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. Always pass `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1` to VPS pytest commands. No GitHub HTTPS push creds on VPS (strictly read-only audits).
> - Always pass `modelSelection: { provider: "...", instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"` alongside `reasoningEffort`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T08:43Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #84 Harvested & Verified `origin/*` Pushes (`3` Branches -> `3` VPS Re-Audits Launched)

1. **`L-W31-FIX5-CLAUDE-EARLY-KV-M3-FINAL`** (`f64ce86a`, Host L Windows docs-only, `NO wsl`, `completed` in `3m 06s`) -> pushed `449c47fb89f2af032f9c44875767a80af0cfbebd` (`HEAD^ == dc9e455aa99042730ce56d33127d2618b3e82e70`) to `origin/feat/w31-d51-d52-early-stage-kv-pipeline`.
   - Closed final `M3` phrase (`:175` `h0_fwd_k4_1124_tau1` now reports `−0.10 pp` `82.40% vs 82.50%`, 95% CI `[-1.06, +0.86] pp`, `p_holm = 0.95324`; equivalence not established). Pre-verified `0B` diff on `src/test/scripts/prereg`, `130/130` table lines byte-identical, `2/2` Note 5 LF SHA-256 digests (`1dec0eb7...` & `070cc0fc...`), `0` `.local`, `0` `runs/`/`swarm/`. -> **`VPS-REAUDIT4-CODEX-W31-D51-D52-EARLY-KV`** launched!
2. **`R-W32-FIX2-CLAUDE-EARLY-KV-BPB-TYPEGUARD`** (`c5407d73`, Host R wrap-up still `running` at `08:42:50Z`) -> pushed `acc38262ca6ccd63b87c0eaf9cc34f7c66eec433` (`02:36 CST`) to `origin/feat/w32-d51-d52-early-kv-bpb-scaling`.
   - Closed `M1` exact-type guard (`type(got) is type(want)`, rejecting `updates=200.0`/`True`/`lr=1`/`base_dim=32.0`/`eval_spans=list(...)` before lock `:1363`) + `L1` `max(|g|)` docstring/error & Note 2 legacy `cross_stage_grad_max_sq_norm` disclosure. Note 2 reports `765 passed, 0 failed, 0 skipped in 999.27 s` (`+6` tests). Pre-verified `0B` prereg diff vs `fdbeb56d`, `3/3` Note 2 LF SHA-256 digests (`08db994c...`, `91a15eef...`, `08c8cbea...`), `0` `.local`, `0` `runs/`/`swarm/`. -> **`VPS-REAUDIT2-CODEX-W32-D51-D52-EARLY-KV-BPB`** launched!
3. **`R-W34-FIX-CODEX-MULTISCALE-KV-H1M1M3`** (`88af4578`, Host R wrap-up still `running` at `08:44:44Z`) -> pushed `87e984bcb43b5740117ff0507807babd89656ea6` (`02:18 CST`) to `origin/feat/w34-d52-multiscale-conditional-kv`.
   - Closed `H1` (`_require_held_out_grid`/`_require_complete_rows`), `M1` (`--publish-from-journal` + clean exit `2`), `M2` (internal causal `slot_pos <= pos - window` guard in `MultiScaleReader`), `M3` (prereg line 21 discrepancy + `DEV_SEEDS` `(11,22,33)` diagnostic showing `0%` multibyte, `8.20–8.38%` adj bag-only, and `25.87% / 45.53%` lexical_overlap at `0.15 / 0.40` choosing older slots), and `L1` (`300` published contrasts across `5` families + narrowed broken-layout conditional-accuracy claim `59.70–78.04% vs 97.84–98.88%` at load `0.40`). Pre-verified `0B` prereg diff vs `18c61887`, `6/6` LF SHA-256 digests (incl. `d8213320...` pre-note report), `0` `.local`, `0` `runs/`/`swarm/`. -> **`VPS-REAUDIT-CLAUDE-W34-D52-MULTISCALE-KV`** launched!
- **Preserved Local Showcase Worktree (`R-SHOWCASE-REFRESH-W32-PR44-COMPAT`, `4eb289a8`):** local commit `21aaa9db55a48d90e99a6ad5002adad83aa757e6` on `showcase/w32-pr44-refresh` at `C:\Users\hbada\.t3\worktrees\test-model-thing\showcase-w32-pr44-refre-e7a704809522275c` (`1,295 passed, 50 failed` on `PR#44` compat; `origin/mehdi/research-showcase` untouched at audited `b9549cd4`).

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `3/6` VPS, `3/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `3/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT4-CODEX-W31-D51-D52-EARLY-KV: Read-Only Final Codex Re-Audit of Docs-Only M3 Closure 449c47f (Freeze f870fe9)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:8ef7bbe0-d685-4681-9fd4-1bf0240ad6a3)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)
2. `[VPS-REAUDIT2-CODEX-W32-D51-D52-EARLY-KV-BPB: Read-Only Final Codex Re-Audit of M1 Type-Guard & L1 Doc Fix acc3826 (Freeze fdbeb56)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:5502161e-085c-489f-8488-675b68d94e46)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)
3. `[VPS-REAUDIT-CLAUDE-W34-D52-MULTISCALE-KV: Read-Only 3rd-Family Claude Re-Audit of H1/M1-M3/L1 Fix 87e984b (Freeze 18c6188)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:2dd38b1d-3460-4f9e-a10e-9c16aa7022fa)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `3/6` Active TMT; `0` New Launches in W84)
1. `[R-W32-FIX2-CLAUDE-EARLY-KV-BPB-TYPEGUARD: Close Final M1 Exact-Type Guard & L1 Legacy Grad Key Doc on feat/w32-d51-d52-early-kv-bpb-scaling (c3b3e98f)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c5407d73bb42df43b219b76fe081d33fce2f9e5d98f553483b09c25a3831a224)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`; `acc38262` pushed, wrapping up)
2. `[R-W33-FIX-CLAUDE-BIMODAL-STABILITY-H1H2M1M2: Close 2 High / 2 Medium / 2 Low Audit Findings on feat/w33-d51-d52-early-kv-bimodal-stability (a8fd132f)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9de6ea4cd6a7093fee1e842efec38eddffe2942db4e737bb2ca36198181be39d)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`; `origin` still `a8fd132f`)
3. `[R-W34-FIX-CODEX-MULTISCALE-KV-H1M1M3: Close 1 High / 3 Medium / 1 Low Audit Findings on feat/w34-d52-multiscale-conditional-kv (49d789ea)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:88af45781020a27c6995e479cae41418db6bad83f1eb00b7b899fca302779eef)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`; `87e984bc` pushed, wrapping up)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`4.38 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #85 P0 Priorities
1. Harvest all `3` VPS cross-family re-audits (`VPS-REAUDIT4-CODEX-W31`, `VPS-REAUDIT2-CODEX-W32`, `VPS-REAUDIT-CLAUDE-W34`) -> stage **PR Drafts `#134–#136`** for every clean branch!
2. Harvest `R-W33-FIX-BIMODAL` (`9de6ea4c`) + verify Host R wrap-up of `R-W32-FIX2` (`c5407d73`) & `R-W34-FIX` (`88af4578`) -> launch **`VPS-REAUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY`** (`serviceTier: ultrafast`) -> stage **PR Draft `#137`**!
3. Launch **`R-SHOWCASE-PR44-COMPAT-FIX`** on Host R (using `existing_worktree: "C:\\Users\\hbada\\.t3\\worktrees\\test-model-thing\\showcase-w32-pr44-refre-e7a704809522275c"`, fixing the `50` `PR#44` compat failures & folding `#131–#136`) -> then `VPS-AUDIT-CLAUDE-SHOWCASE-W32`.
4. Launch **Wave 35 `D#52` Multi-Scale Reader Alignment & Lexical-Overlap Suppression** (`feat/w35-d52-...`) on fresh unused seed cohort **`41601..41678`** (`41401..41478` also unused), directly informed by Wave 34's `DEV_SEEDS` diagnostic (`25.87–45.53%` older-slot teacher mismatch under `lexical_overlap` + `2.09%` overlap code writes > `1%` bar).
5. Keep `upstream` strictly read-only (`0` writes to `jrz97619761/test-model-thing`).
