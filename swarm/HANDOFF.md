# TMT Multi-Machine Swarm Handoff — Wake #79 (`2026-12-02 23:08 CST` / `2026-12-03T05:08Z`) -> Wake #80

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

## 1. Upstream Read-Only Sync (`2026-12-03T04:57Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`PR#44` by `reyvvon` *Test cleanup*, `2026-12-02T14:05:09Z`; `PR#39` by `jrz97619761` *Code cleanup before final merge*, `2026-11-30`).
- **Delta since Wake #76 (`02:42Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #79 Harvested Outcomes (`7` Completed Threads: `4` VPS Audits + `3` Host R Pushes)

1. **`VPS-AUDIT-CLAUDE-SHOWCASE-W31`** (`755211fe`) — **`PASS WITH FINDINGS` (`0/0/0/2`, `0` blockers, `965 passed in 521.08s` VPS Linux CPU)** on `origin/mehdi/research-showcase` @ `b9549cd49bd87ff2850cc1c600eae8c29b3dd07d` (`c607b165` + `#122–#126` ancestors `exit 0`, `df71df51` excluded `exit 1`, `model.py`/CLI clean, `tmt init+train` pass, `L1–L2` minor phrasing/timing notes).
2. **`R-W33-CODEX-D51-D47-PIPELINE-ACTIVATION-BYZANTINE`** (`ff42dedb`) — **Pushed freeze `5c7bf9d4` + report `f4eee80a473cbb6c26b1d38f6e075d6dcb83354a`** (`979 passed, 0 failed, 0 skipped` pre-freeze & post-report Host R WSL1 `Ubuntu`, `0B` freeze diff, `41101..41178` `n=8` `df=7`): full stage re-exec (`1.61x`) detected `100%` attacks & restored clean BPB/recall; commit-only caught `100%` equivocation; spot checks `9.2%/25.5%/50.9%` (`1.09x–1.34x`); `0.0` grad (`3,840/3,840` steps), `0/27,734` drift, `0/88,704` false rejects -> **`VPS-AUDIT-CLAUDE-W33-D51-D47-BYZANTINE` (`961a6390`) launched!**
3. **`R-W31-FIX2-CLAUDE-EARLY-KV-M3`** (`e3155b63`) — **Pushed `c834d60c03f023238fcf52e7d75b6711865c14fd`** (`737 passed in 466.8s` Host R WSL1 `Ubuntu`, `0B` freeze diff on runtime/prereg vs `f870fe93`, `0` table edits, `M3` inline wording + `L1` cyclic `--lock` exit `2`) -> **`VPS-REAUDIT2-CODEX-W31-D51-D52-EARLY-KV` (`e607c6f6`) launched!**
4. **`R-W32B-FIX-CODEX-D52-RETENTION-DOCS`** (`d3e21209`) — **Pushed docs-only `2387d5380578210af568b08f183e97cee6fafbf4`** (`391 passed` Host R WSL1 `Ubuntu`, `0B` freeze diff vs `d4e29bf2`, `149/149` rows intact, closed `M1`/`M2`/`L1`) -> **`VPS-REAUDIT-CLAUDE-W32B-D52-RETENTION-DOCS` (`6440e913`) launched!**
5. **`VPS-REAUDIT4-CODEX-W29-R12-HYBRID-LOCK`** (`ad0eb664`) — **`NEEDS REMEDIATION` (`0/0/2/0`, `575 passed in 435.23s` native Linux VPS, `L1` CLOSED!)** on `7e5a67ff` (`M1a` catchable `SIGINT` at lock-handoff `:304` / initializer return `:292`; `M1b` empty-dir collision `:323` lock stranding) -> **`R-W29-FIX5-CLAUDE-R12-HYBRID-LOCK` (`ecb1094d`) launched!**
6. **`VPS-AUDIT-CODEX-W32-D51-D52-EARLY-KV-BPB`** (`83a5633b`) — **`PASS WITH FINDINGS` (`0/0/3/3`, `754 passed in 466.41s` VPS Linux CPU)** on `f01d8a2b` (`M1` grad verifier `:515` `NaN`/`1e-30` underflow, `M2` Python `run_benchmark` `:1323` guards, `M3` BPB parity phrasing `:8`, `L1–L3`) -> **`R-W32-FIX-CLAUDE-EARLY-KV-BPB-M1M3` (`11c12a17`) launched!**
7. **`VPS-AUDIT-CLAUDE-W33-D52-NONADJACENT-LAYOUT`** (`1c8c4cc4`) — **`PASS WITH FINDINGS` (`0/1/3/3`, `403 passed in 54s` VPS Linux CPU)** on `71e932be` (`H1` `:609-624` out-of-order journal crash + missing publisher, `M1` missing SHAs/CIs/raw p/`0.00`+`0.15` tables, `M2` writer `ln 4 < 2.97` collapse hypothesis, `M3` `p_raw=1.0` ranks last) -> **`R-W33-FIX-CODEX-NONADJACENT-H1M1M3` (`3471edff`) & Wave 34 `R-W34-GROK-D52-SURPRISE-ADMISSION-FIX` (`d83a16ee`) launched!**

---

## 3. Active Multi-Machine Fleet (`8` Active TMT Workers: `3/6` VPS, `5/6` Host R)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `3/6` TMT + `0` Sibling TremOR)
1. `[VPS-REAUDIT2-CODEX-W31-D51-D52-EARLY-KV: Read-Only Final Codex Re-Audit of M3 Inline Wording & L1 Cyclic --lock Fix c834d60 (Freeze f870fe9)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:e607c6f6-ed8e-4d2e-9942-c3de5f86856b)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
2. `[VPS-REAUDIT-CLAUDE-W32B-D52-RETENTION-DOCS: Read-Only Final Claude Re-Audit of Docs-Only M1-M2 & L1 Fix 2387d53 (Freeze d4e29bf)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:6440e913-5c6a-4f26-ac4c-c01d225aa87d)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[VPS-AUDIT-CLAUDE-W33-D51-D47-BYZANTINE: Read-Only Cross-Family Claude Audit of Codex Wave 33 Pipeline Activation Byzantine f4eee80 (Freeze 5c7bf9d)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:961a6390-7a24-466d-9dea-5413bb94284a)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `5/6` Active TMT)
1. `[R-W33-CLAUDE-D51-D52-EARLY-KV-BIMODAL-STABILITY: Wave 33 Partner D#51 x D#52 Stabilizing Bimodal Early-Stage SalienceKV Recall & Closing Remaining BPB Gap in K=4 Pipelines (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:5bfa994a5b201539849c6d6697cf97030e50a8baf37e2251e203c6e5c40f121a)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `41201..41278`, freeze `5106d76`, held-out done -> writing honest-null report)
2. `[R-W29-FIX5-CLAUDE-R12-HYBRID-LOCK: Close Remaining 2 Mediums (SIGINT Lock Handoff & Empty-Dir Collision Lock Stranding) on feat/w29-r12-hybrid-swa-unlearning-v2 (7e5a67ff)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:ecb1094d-5420-4366-9c50-26eedec687b7)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[R-W32-FIX-CLAUDE-EARLY-KV-BPB-M1M3: Close 3 Medium / 3 Low Audit Findings on feat/w32-d51-d52-early-kv-bpb-scaling (f01d8a2b)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:11c12a17-dce3-45e5-bee3-4c1266d927db)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
4. `[R-W33-FIX-CODEX-NONADJACENT-H1M1M3: Close H1 Out-of-Order Journal Bug, M1 Full Stats/SHA Manifest, M2 Writer-Cutoff Dev Diagnostic, & M3 Holm Note on feat/w33-d52-nonadjacent-layout-generalization (71e932be)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:3471edff-cab4-4c79-bd44-0b2adf09b1c1)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
5. `[R-W34-GROK-D52-SURPRISE-ADMISSION-FIX: Wave 34 Partner D#52 Multi-Scale Conditional-Branching Writer & Reader Solving Both Adjacent & Non-Adjacent/Overlap Layouts (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d83a16ee-d85a-4fc9-8933-ef73cfc548d5)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`, `41501..41578`)

### Host L (`f15dd948`) & MacBook Air (`96b0305f`)
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`4.67 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked -> `0` launches).
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `0` new TMT launches (`codex` quota reset Dec 7; `claudeAgent` needs login).

---

## 4. Wake #80 P0 Priorities
1. Harvest the `3` active VPS audits/re-audits (`c834d60c`, `2387d538`, Wave 33 Byzantine `f4eee80a`) -> stage PR Drafts **`#130–#132`** for every clean branch!
2. Harvest `R-W33-CLAUDE-D51-D52-EARLY-KV-BIMODAL-STABILITY` (`5bfa994a`), `R-W29-FIX5`, `R-W32-FIX`, `R-W33-FIX`, & `R-W34-GROK` -> launch cross-family VPS audits/re-audits!
3. Refresh `origin/mehdi/research-showcase` once Wave 31/32b/32/33 clean audits clear (verified unused seed cohort `41401..41478` still ready!).
