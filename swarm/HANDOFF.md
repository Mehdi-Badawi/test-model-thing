# TMT Multi-Machine Swarm Handoff — Wake #80 (`2026-12-02 23:45 CST` / `2026-12-03T05:45Z`) -> Wake #81

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Never call `t3_thread_list(allProjects: true)` on Host R (timed out); always pass `projectId`.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. Always pass `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1` to VPS pytest commands.
> - Always pass `modelSelection: { instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T05:45Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, **`OPEN_PRS=1`** (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`).
- **Delta since Wake #79 (`04:57Z`):** **`PR#44` (*Test cleanup* by `reyvvon`) MERGED into `upstream/experiments` at `2026-12-03T05:33:37Z` by `jrz97619761`** (`7e3d93afa0de7b8de59c4b4189180ddf479db074`, `21` files `+2,098/-336`); `0` new discussion replies since Wake #76 (`02:42Z`; latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #80 Harvested Outcomes (`7` Completed Threads: `3` VPS Audits + `4` Host R Pushes)

1. **`VPS-REAUDIT-CLAUDE-W32B-D52-RETENTION-DOCS`** (`6440e913`) — **`APPROVED` (`0/0/0/0`, `391 passed in 51.51s` VPS Linux CPU)** on `2387d5380578210af568b08f183e97cee6fafbf4` (freeze `d4e29bf2`) -> **[PR Draft #130](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/130-w32b-d52-unsupervised-retention-neural.md) staged!**
2. **`VPS-REAUDIT2-CODEX-W31-D51-D52-EARLY-KV`** (`e607c6f6`) — **`NEEDS REMEDIATION` (`0/0/1/1`, Codex `6/10`, `737 passed in 419.71s` VPS, `L1` cyclic `--lock` CLOSED)** on `c834d60c` (`M3` Finding 3 `:29` `"degrades"` & mechanistic `:172` `"beats e2e_k1"` + causal gradient attribution; `L1` Note 2 `:288` LF boundary on hash `e474354f577e09ad7fd48f72cd9e25e7322239f23c05a6e33423d01b27a91079`) -> **`R-W31-FIX3-CLAUDE-EARLY-KV-M3-FINAL` (`51242a3e`) launched!**
3. **`VPS-AUDIT-CLAUDE-W33-D51-D47-BYZANTINE`** (`961a6390`) — **`PASS WITH FINDINGS` (`0/0/2/3`, `979 passed in 440s` VPS, `384/384` Holm contrasts 0 mismatches)** on `f4eee80a` (`M1` `:92-93,:148-155` tautological `stop_gradient` check; `M2` `:409-428` direct `run()` unguarded; `L1–L3`) -> **`R-W33-FIX-CODEX-D51-D47-BYZANTINE-M1M2` (`b199f788`) launched!**
4. **`R-W33-CLAUDE-D51-D52-EARLY-KV-BIMODAL-STABILITY`** (`5bfa994a`) — **Pushed freeze `5106d76240817779c321716fa9b0a2bace422186` + report `a8fd132fdcdb87343950947e9dcbd69af5abbca`** (`797 passed, 0 failed, 0 skipped` Host R WSL1, `0B` freeze diff, `41201..41278` `n=8` `df=7` `406 s`, honest null across all 3 families: ref `39.8%` `4/8` collapsed vs `warm25` `46.6%` `2/8` Fisher `p=0.61`, `warm50` `39.7%` `4/8`, `warm_explore` `43.9%` `5/8`; BPB gap `+0.12–0.16`; E2E bimodal `2/8`; dev seed 33 sign collapse absent in `0/8` held-out seeds) -> **`VPS-AUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY` (`5e743dc9`) launched!**
5. **`R-W29-FIX5-CLAUDE-R12-HYBRID-LOCK`** (`ecb1094d`) — **Pushed `d03dc7664b63b415f4b9897f3f1b5d0f3986fa88` + Note 5 `6ce74c0ceeed3577c64164d25187cb65b42b6952`** (`578 passed, 1 skipped` WSL1 `ENOSYS`, `0B` diff vs `3980e538` & `65c3ef13`, `run_token` ownership closing `M1a` & `M1b` + 4 tests) -> **`VPS-REAUDIT5-CODEX-W29-R12-HYBRID-LOCK` (`af96a393`) launched!**
6. **`R-W32-FIX-CLAUDE-EARLY-KV-BPB-M1M3`** (`11c12a17`) — **Pushed `c3b3e98f35e07879c3bb39f10a7ce10a1c498c38`** (`759 passed in 389.02s`, `0B` prereg diff vs `fdbeb56d`, `0` model/train/eval/stat changes, closed `M1–M3` & `L1–L3` + 5 tests) -> **`VPS-REAUDIT-CODEX-W32-D51-D52-EARLY-KV-BPB` (`f106371b`) launched!**
7. **`R-W33-FIX-CODEX-NONADJACENT-H1M1M3`** (`3471edff`) — **Pushed `e1465d2e9e97c0ba23c95a7003070e2e07b1d98e`** (`404 passed, 0 failed, 0 skipped`, `0B` diff on model & prereg vs `cb5d0743`, closed `H1` sorted journal + `--publish-from-journal` reproducing `150` contrasts identically, `M1` SHAs/`0.00–0.15–0.40`/CIs/Holm tables, `M2` dev seeds `11/22/33` `1,728/1,728` adj K16 offers `<` cutoff, `M3` Holm note) -> **`VPS-REAUDIT-CLAUDE-W33-D52-NONADJACENT-LAYOUT` (`d41bc7f3`) launched!**

---

## 3. Active Multi-Machine Fleet (`8` Active TMT Workers: `4/6` VPS, `4/6` Host R)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `4/6` TMT)
1. `[VPS-REAUDIT5-CODEX-W29-R12-HYBRID-LOCK: Read-Only Round-5 Codex Re-Audit of Run-Token M1a/M1b Fix 6ce74c0 (Freeze 3980e53)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:af96a393-32c0-4556-ab13-6b33d72f3eb6)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)
2. `[VPS-REAUDIT-CODEX-W32-D51-D52-EARLY-KV-BPB: Read-Only Final Codex Re-Audit of M1-M3 & L1-L3 Fix c3b3e98 (Freeze fdbeb56)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:f106371b-03aa-43cf-a316-bd750ceb0db5)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)
3. `[VPS-AUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY: Read-Only Cross-Family Codex Audit of Claude Wave 33 Bimodal Stability Null a8fd132 (Freeze 5106d76)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:5e743dc9-6d88-4bc0-9e6c-4f5bb8683748)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)
4. `[VPS-REAUDIT-CLAUDE-W33-D52-NONADJACENT-LAYOUT: Read-Only Final Claude Re-Audit of H1/M1-M3 Fix e1465d2 (Freeze cb5d074)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d41bc7f3-dae2-40e0-9c1d-5ea8df22f522)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `4/6` Active TMT)
1. `[R-W34-GROK-D52-SURPRISE-ADMISSION-FIX: Wave 34 Partner D#52 Multi-Scale Conditional-Branching Writer & Reader Solving Both Adjacent & Non-Adjacent/Overlap Layouts (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d83a16ee-d85a-4fc9-8933-ef73cfc548d5)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`, `41501..41578`)
2. `[R-W31-FIX3-CLAUDE-EARLY-KV-M3-FINAL: Docs-Only Final Closure of Finding 3 / Mechanistic M3 Wording & Note 2 LF Boundary on feat/w31-d51-d52-early-stage-kv-pipeline (c834d60c)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:51242a3e-3c73-40df-a5fa-3977598896c9)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[R-W33-FIX-CODEX-D51-D47-BYZANTINE-M1M2: Close 2 Medium / 3 Low Audit Findings on feat/w33-d51-d47-pipeline-activation-byzantine (f4eee80a)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:b199f788-f722-41ab-8d13-dd2411044ece)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)
4. `[R-SHOWCASE-REFRESH-W32-PR44-COMPAT: Refresh origin/mehdi/research-showcase with Upstream PR#44 (7e3d93a) & Audited #127-#130 (35 Topics)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:4eb289a8-f275-4155-9163-45d279f9e48e)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)

### Host L (`f15dd948`) & MacBook Air (`96b0305f`)
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`4.27 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked -> `0` launches).
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `0` launches.

---

## 4. Wake #81 P0 Priorities
1. Harvest the `4` active VPS audits/re-audits (`af96a393`, `f106371b`, `5e743dc9`, `d41bc7f3`) -> stage PR Drafts **`#131–#134`** for every clean branch!
2. Harvest `R-SHOWCASE-REFRESH-W32-PR44-COMPAT` (`4eb289a8`), `R-W31-FIX3` (`51242a3e`), `R-W33-FIX-BYZANTINE` (`b199f788`), & `R-W34-GROK` (`d83a16ee`) -> launch cross-family VPS audits (including `PR#44` Showcase W32 audit) and next clean Wave 34/35 experiment (`41401..41478` or `41601..41678`).
3. Keep `upstream` read-only (`0` writes to `jrz97619761/test-model-thing`); inspect `PR#39` status cleanly on sync.
