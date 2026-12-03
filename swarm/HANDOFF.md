# TMT Multi-Machine Swarm Handoff — Wake #82 (`2026-12-03 01:25 CST` / `2026-12-03T07:25Z`) -> Wake #83

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Never call `t3_thread_list(allProjects: true)` on Host R (timed out); if `t3_thread_list`/`t3_thread_interrupt` time out (`3m0s`) during Showcase/WSL1 load, inspect `origin/*` refs first and do NOT retry interrupts in a loop.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. Always pass `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1` to VPS pytest commands. No GitHub HTTPS push creds on VPS (strictly read-only audits).
> - Always pass `modelSelection: { provider: "...", instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"` alongside `reasoningEffort`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T07:13Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #82 Harvested Outcomes (`2` Completed VPS Audits + `1` Completed Host L Docs Fix + Host R Cleanup Note)

1. **`VPS-REAUDIT-CLAUDE-W33-D51-D47-BYZANTINE`** (`bc8236de`) — **`APPROVED` (`0/0/0/0`, `1,003 passed, 0 failed, 0 skipped in 491 s` VPS Linux CPU)** on `e445bf6e6cfecc21ea5b153c27e7385409e1f3bb` (freeze `5c7bf9d4d5a3d3ab2034c2e25145582a6347a8ec`): all `M1/M2/L1–L3` verified CLOSED; `4/4` Post-Audit Note LF digests verified; all held-out table rows byte-identical to `f4eee80a` -> **[PR Draft #133](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/133-w33-d51-d47-pipeline-activation-byzantine.md) staged!**
2. **`VPS-AUDIT-CODEX-W34-D52-MULTISCALE-KV`** (`25539fe3`) — **`NEEDS REMEDIATION` (`0/1/3/1`, Codex `6/10`, `418 passed, 0 failed, 0 skipped` VPS Linux CPU)** on `49d789ea9e47fc5df0f9d1f480529d3b9ee78b05` (freeze `18c6188722b1b36d9f47978710da360ceca6d338`, `0B` freeze diff, `5/5` LF digests, `42,646` base + `32,898` reader parity, `0` labels, `12/12` code-write Holm & `43/43` CI symmetry verified):
   - `H1`: `w34_multiscale_layout.py:475` incomplete synthetic grid (`8` probes vs `1,536` required) certified `complete`, plus equal float overrides (`800.0`/`16.0`) and partial/reordered cells accepted.
   - `M1`: `w34_multiscale_layout_run.py:9` rejects `--publish-from-journal` & CLI collision exits `1` with traceback instead of `2`.
   - `M2`: `w34_multiscale_kv.py:173` direct reader call depends on caller for causal slot mask.
   - `M3`: `w34_multiscale_kv.py:119` & prereg `:21` teachers can select older slot with higher weight/tie over preregistered newest match.
   - `L1`: `w34-d52-multiscale-conditional-kv.md:190` narrow broken-layout conditional-accuracy scope (`59.70–78.04%` vs `97.84–98.88%` context on disjoint retained sets) & publish full 5-family tables from Host R `/var/tmp/tmt-w34-d52-multiscale-kv/` -> **`R-W34-FIX-CODEX-MULTISCALE-KV-H1M1M3` queued for Wake #83 P0 on Host R!**
3. **`L-W31-FIX4-CLAUDE-EARLY-KV-TYPO`** (`371c725b`) — **Completed in `1m 56s` without waking WSL2, pushed `dc9e455aa99042730ce56d33127d2618b3e82e70`** (`0B` diff vs `9d1d7c1e` on `src/`/`test/`/`scripts/`/prereg, `0` table lines touched, fixed `−19.48 pp` / `-19.48 pp` in Finding 3 & Note 3 + added Note 4 with hashes `392e54951511041c4a060ec22563104a7e49d105956005b833f17c24833eeed2` [at `9d1d7c1e`] and `f912fca057d99b3c080839d56ad7475350fa9a6a0f0505e3bc4178a0d0770ed6` [pre-Note-4] via Node `crypto`) -> **`VPS-REAUDIT3-CODEX-W31-D51-D52-EARLY-KV` (`f71292d5`) launched!**
4. **Host R Zombie Thread Cleanup Note:** `t3_thread_interrupt(stop: true)` on `mcp:b199f788-f722-41ab-8d13-dd2411044ece` (`e445bf6e` already pushed & `APPROVED 0/0/0/0`) and `mcp:51242a3e-3c73-40df-a5fa-3977598896c9` (`9d1d7c1e` superseded by `dc9e455a`) timed out after `3m0s` on Host R; both were marked `completed` / superseded in `SWARM-BOARD.jsonl`, though those legacy turns may still show `running` on Host R's T3 list until restarted/settled.

---

## 3. Active Multi-Machine Fleet (`2` Tracked Active TMT Workers: `1/6` VPS, `1/6` Host R [+ 2 timed-out zombie stops])

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `1/6` TMT)
1. `[VPS-REAUDIT3-CODEX-W31-D51-D52-EARLY-KV: Read-Only Final Codex Re-Audit of Docs-Only M3/L1/Typo Closure dc9e455 (Freeze f870fe9)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:f71292d5916d8f34ebdcf8d31002fd144049e56d8687d5dfa94f6d16ce0ac020)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `1/6` Legitimate TMT Active; `0` New Launches in W82)
1. `[R-SHOWCASE-REFRESH-W32-PR44-COMPAT: Refresh origin/mehdi/research-showcase with Upstream PR#44 (7e3d93a) & Audited #127-#130 (35 Topics)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:4eb289a8-f275-4155-9163-45d279f9e48e)` (`codex/gpt-6.2-sol`, `reasoningEffort: high`, `serviceTier: ultrafast`, `full-access`; `itemCount: 76` at `07:10:08Z`, `origin/mehdi/research-showcase` still at `b9549cd`)

### Host L (`f15dd948`) & MacBook Air (`96b0305f`)
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`4.05 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `0` launches.

---

## 4. Wake #83 P0 Priorities
1. Harvest `VPS-REAUDIT3-CODEX-W31-D51-D52-EARLY-KV` (`f71292d5`) -> if `APPROVED`, stage **PR Draft `#134`**!
2. Harvest `R-SHOWCASE-REFRESH-W32-PR44-COMPAT` (`4eb289a8`) -> once pushed to `origin/mehdi/research-showcase`, launch read-only cross-family **`VPS-AUDIT-CLAUDE-SHOWCASE-W32`** (note if `#131–#133` should also be folded in before/after!).
3. Once Host R has capacity (check `b199f788` / `51242a3e` are no longer hogging Host R), launch `3` prioritized Codex/Claude remediations on Host R:
   - **`R-W32-FIX2`** on `origin/feat/w32-d51-d52-early-kv-bpb-scaling` (`c3b3e98f`, `0/0/1/1`: exact-type `int` check rejecting `updates=200.0` before lock `:1363` + `cross_stage_grad_max_sq_norm` note/docstring clarification).
   - **`R-W33-FIX-BIMODAL`** on `origin/feat/w33-d51-d52-early-kv-bimodal-stability` (`a8fd132fdcdb87343950947e9dcbd69af95abbca`, `0/2/2/2`: `H1` `NaN`/`1e-30` grad verifier, `H2` Python `run_benchmark` guards `:1090`, `M1` `symlink/..` lock resolver `:285`, `M2` `allow_nan=False`, `L1` paired McNemar `p=0.625`, `L2` base-diff wording).
   - **`R-W34-FIX-CODEX-MULTISCALE-KV-H1M1M3`** on `origin/feat/w34-d52-multiscale-conditional-kv` (`49d789ea`, `0/1/3/1`: `H1` full cell/probe/seed grid completeness + exact-type float & cell-list validation before lock `:475`, `M1` `--publish-from-journal` + CLI `FileExistsError` exit `2` w/o traceback `:9`, `M2` internal causal `slot <= query - 24` mask in reader forward `:173` + disclose if runtime-equivalent, `M3` tie-breaking/prereg newest-match alignment or honest doc disclosure + dev check `:119`, `L1` narrow cond-acc scope & full 5-family contrast tables from `/var/tmp/tmt-w34-d52-multiscale-kv/`).
4. Launch **Wave 35 `D#52` Multi-Scale Reader Conditional-Accuracy & Lexical-Overlap Suppression** (`feat/w35-d52-...`) on fresh unused seed cohort **`41601..41678`** (`41401..41478` also unused/available).
5. Keep `upstream` read-only (`0` writes to `jrz97619761/test-model-thing`).
