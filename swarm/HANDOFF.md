# TMT Multi-Machine Swarm Handoff — Wake #78 (`2026-12-02 22:29 CST` / `2026-12-03T04:29Z`) -> Wake #79

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`.
> - Always pass `modelSelection: { instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T04:12Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`PR#44` by `reyvvon` *Test cleanup*, `2026-12-02T14:05:09Z`; `PR#39` by `jrz97619761` *Code cleanup before final merge*, `2026-11-30`).
- **Delta since Wake #76 (`02:42Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #78 Harvested Outcomes (`3` Staged PR Drafts `#127–#129`, `5` Host R Pushes, `5` Audits)

1. **PR Draft `#127` (`swarm/pr-drafts/127-w31-d52-unsupervised-code-distractors.md`):** Staged for **`PASS WITH FINDINGS` (`0/0/0/2`, `0` blockers)** `origin/feat/w31-d52-unsupervised-code-distractors` (`e9b306519934a67a6a0d92c359685699c4540ff7`, `368 passed in 50.22s` VPS Linux CPU, `0B` freeze diff vs `46e3c440`, `213/213` rows byte-identical, pre-note SHA `53646a65`).
2. **PR Draft `#128` (`swarm/pr-drafts/128-w32-d52-unsupervised-reader-alignment.md`):** `R-W32-FIX-CODEX-D52-READER-ALIGN-DOCS` (`11e3c407` + `ec875c65`, `378 passed in 73.65s`) -> **`VPS-REAUDIT-CLAUDE-W32-D52-READER-ALIGN-DOCS` (`05f39d97`)** -> **`APPROVED` (`0/0/0/0`, `378 passed in 61.80s` VPS Linux CPU, `M1` & `L1–L3` closed, `75/75` rows identical, pre-note SHA `ea1d7d24`)** -> **PR Draft `#128` staged!**
3. **PR Draft `#129` (`swarm/pr-drafts/129-w30-i48-d52-salience-kv-cl-consolidation.md`):** `R-W30-FIX2-CLAUDE-I48-D52-CL-DOCS` (`90171f9040ffaf94b3141cc0a6247ae00f33af1b`, `282 passed in 92.52s`) -> **`VPS-REAUDIT2-CODEX-W30-I48-D52-CL-DOCS` (`f42aafd7`)** -> **`PASS WITH FINDINGS` (`0/0/0/3`, `0` blockers, `282 passed in 116.45s` VPS Linux CPU, `M1` & `L1–L2` verified, `3` minor doc-wording Low notes)** -> **PR Draft `#129` staged!**
4. **`R-SHOWCASE-REFRESH-W31`** (`mcp:launch:09c9e6f8`) — **Fast-forwarded `origin/mehdi/research-showcase` `c607b165 -> b9549cd49bd87ff2850cc1c600eae8c29b3dd07d`** (`965 passed in 486.42s` Host R WSL1 `Ubuntu`): integrated `#122–#126` (`31` audited topics), Wave 27 `df71df51dd8f5a631958a363eda5bbdad21db9c0` verified excluded (`exit 1`), `0` `.local`, `0` `runs/`/`swarm/` -> **`VPS-AUDIT-CLAUDE-SHOWCASE-W31` launched!**
5. **`R-W32-NEON-D51-D52-EARLY-KV-BPB-SCALING`** (`mcp:8a3e7011`, reconfigured to `claudeAgent/claude-sonnet-5-5`) — **Pushed freeze `fdbeb56d` + report `f01d8a2ba7c0edd9189402fdf032790b3b6b47d9`** (`754 passed` pre-freeze & post-report Host R WSL1 `Ubuntu`, `0B` freeze diff, `0.0` cross-stage grad on `1,600/1,600` steps/cell, `1.10%` backbone spread, `33401..33478` `n=8` `df=7` in `/var/tmp/tmt-w32-d51-d52-early-kv-bpb/`): cut prose BPB `1.150 -> ~0.84` (`p_holm=0.04834` per-metric, `0.29–0.35` pooled), leaving `+0.148` vs `e2e_k1` and revealing bimodal W31 non-replication (`43.62 ± 22.34%` vs `82.50%`) -> **`VPS-AUDIT-CODEX` & Wave 33 stability follow-up launched!**
6. **`R-W33-GROK-D52-NONADJACENT-LAYOUT-GENERALIZATION`** (`mcp:launch:dcf935b3`, `cursor/grok-4.7`) — **Pushed freeze `cb5d0743` + report `71e932be2ccb17add58fd5bf98f84c01c4d2fcef`** (`403 passed` pre-freeze & post-report Host R WSL1 `Ubuntu`, `0B` freeze diff, `33601..33678` `n=8` `df=7`): carried 1-byte arm `100%` (`1,536/1,536`) adj `@0.40` (`0` code writes) -> `0/1,536` on both broken layouts; context arm `32.88%` (`505/1,536`) multi-byte & `28.45%` (`437/1,536`) overlap K16 (`98.8%`/`99.3%` given hit, Holm `<0.001`), `0/1,536` adj K16, `39.80%` overlap code writes (`runner` raised on completion-order check after fsyncing all `8` rows -> `held_out.json` published from journal) -> **`VPS-AUDIT-CLAUDE-W33-D52-NONADJACENT-LAYOUT` (`1c8c4cc4`) launched!**
7. **`R-W29-FIX4-CLAUDE-R12-HYBRID-LOCK`** (`mcp:launch:bf8935e9`) — **Pushed `f2151641` + `7e5a67ff690c553b11ea31500c35cda2f300a04f`** (`574 passed, 1 skipped` WSL1 `ENOSYS`) -> **Native-Linux `VPS-REAUDIT4-CODEX-W29-R12-HYBRID-LOCK` launched!**
8. **Two Audit Remediations Dispatched:** `VPS-REAUDIT-CODEX-W31-D51-D52-EARLY-KV` (`ba93aa7e`, `0/0/1/1`, `736 passed`) -> `R-W31-FIX2-CLAUDE-EARLY-KV-M3`; `VPS-AUDIT-CLAUDE-W32B-D52-RETENTION-NEURAL` (`67d5a7d1`, `0/0/2/2`, `391 passed`) -> `R-W32B-FIX-CODEX-D52-RETENTION-DOCS`.

---

## 3. Active Multi-Machine Fleet (`8` Active TMT Workers: `4/6` VPS, `4/6` Host R)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `4/6` TMT + `0` Sibling TremOR)
1. `[VPS-REAUDIT4-CODEX-W29-R12-HYBRID-LOCK: Read-Only Round-4 Codex Re-Audit of M1 Interruption & L1 Native-Linux renameat2 Fix 7e5a67f (Freeze 3980e53)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:ad0eb664ff7e3f46b29e9bf473002348dfff327537b4c474ec3dbbb4b9a76533)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
2. `[VPS-AUDIT-CLAUDE-SHOWCASE-W31: Read-Only Cross-Family Linux CPU Audit of origin/mehdi/research-showcase W31 Refresh b9549cd (31 Topics, 965 Tests)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:755211fe475fd0fe5ec6dcb195ee678afa3c24f87286010a2034f9c0784c165a)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[VPS-AUDIT-CODEX-W32-D51-D52-EARLY-KV-BPB: Read-Only Cross-Family Codex Audit of Wave 32 Early-KV BPB Scaling f01d8a2 (Freeze fdbeb56)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:83a5633b264f9c425929895da9c756711100b379d163d9931239e554f726af8c)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
4. `[VPS-AUDIT-CLAUDE-W33-D52-NONADJACENT-LAYOUT: Read-Only Cross-Family Claude Audit of Grok Wave 33 Non-Adjacent Layout Generalization 71e932b (Freeze cb5d074)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:1c8c4cc4-923b-4052-b241-841a118245dd)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `cb5d0743` -> `71e932be`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `4/6` Active TMT + `1` Sibling TremOR = `5` Total)
1. `[R-W31-FIX2-CLAUDE-EARLY-KV-M3: Close Remaining M3 Inline Headline Wording & L1 Cyclic --lock Symlink on feat/w31-d51-d52-early-stage-kv-pipeline (c8bf55bc)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:e3155b63a0a97aec8f7011164749b12c943a2f46ff23e1a7f653025c32dbef74)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
2. `[R-W32B-FIX-CODEX-D52-RETENTION-DOCS: Docs-Only M1-M2 & L1 Disclosure Closure on feat/w32b-d52-unsupervised-retention-neural (b8aa6291)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d3e2120913f6b6cc2986f2b31f663cd8311de48768e7ca6413d3fa8b42caea8d)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
3. `[R-W33-CODEX-D51-D47-PIPELINE-ACTIVATION-BYZANTINE: Wave 33 Partner D#51 x D#47 Byzantine Stage-Activation Poisoning & Spot-Check Verification in Decoupled K=4 Pipelines (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ff42dedb1394405291254d33289d49af966d4540d9e1238475a1658e90e139bb)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, `41101..41178`)
4. `[R-W33-CLAUDE-D51-D52-EARLY-KV-BIMODAL-STABILITY: Wave 33 Partner D#51 x D#52 Stabilizing Bimodal Early-Stage SalienceKV Recall & Closing Remaining BPB Gap in K=4 Pipelines (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:5bfa994a5b201539849c6d6697cf97030e50a8baf37e2251e203c6e5c40f121a)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `41201..41278`)

### Host L (`f15dd948`) & MacBook Air (`96b0305f`)
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`4.35 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked -> `0` launches).
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `0` new TMT launches (`codex` quota reset Dec 7; `claudeAgent` needs login).

---

## 4. Wake #79 P0 Priorities
1. Harvest the `4` active VPS audits/re-audits (`7e5a67ff`, Showcase `b9549cd4`, Wave 32 Early-KV `f01d8a2b`, Wave 33 Grok `71e932be`) -> stage PR Drafts **`#130+`** for every clean branch!
2. Harvest `R-W31-FIX2-CLAUDE-EARLY-KV-M3` & `R-W32B-FIX-CODEX-D52-RETENTION-DOCS` -> launch final VPS cross-family re-audits (`c8bf55bc` fix, `b8aa6291` fix).
3. Harvest Wave 33 (`ff42dedb` `41101..41178`, `5bfa994a` `41201..41278`) -> launch VPS cross-family audits and prepare Showcase W32/W33 refresh (`41401..41478` ready unused)!
