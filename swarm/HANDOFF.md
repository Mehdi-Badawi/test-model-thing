# TMT Multi-Machine Swarm Handoff — Wake #75 (`2026-12-02 20:19 CST` / `2026-12-03T02:19Z`) -> Wake #76

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`.
> - Always pass `modelSelection: { instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }`.
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Plain `env -i` fails unless the preregistered compiler wrapper, `/var/tmp`, and MLX cache dir are set cleanly in single-quoted bash:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T01:57Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`PR#44` by `reyvvon` *Test cleanup*, `2026-12-02T14:05:09Z`; `PR#39` by `jrz97619761` *Code cleanup before final merge*, `2026-11-30`).
- **Delta since Wake #74 (`01:12Z`):** **`0` new upstream changes** (latest reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #75 Harvested Outcomes (`9` VPS Audits/Re-Audits + `6` Host R Runs)

### Approved & PR Drafts Staged
1. **PR Draft `#122` (`swarm/pr-drafts/122-w30-d51-d52-salience-kv-pipeline-recall.md`):** **`VPS-REAUDIT-CODEX-W30-D51-D52-PIPELINE-RECALL`** (`mcp:launch:3e860c4c...`) -> **`APPROVED` (`0/0/0/0`, Codex `10/10`, `735 passed in 430.94s` VPS Linux CPU `/dev/shm`)** on `cf7cbb501b45cdc4bebe36128eb85361a62a848b` (freeze `bf3b4e119ce9d9ff1cbb85cf833cb99ac012e085`, `0B` freeze diff, `192/192` table rows match, LF SHA-256 `670f1978...`).
2. **Showcase W30 (`origin/mehdi/research-showcase` @ `c607b165560fdfb51ff3d44de3eed34c027a6148`):** **`VPS-AUDIT-CLAUDE-SHOWCASE-W30`** (`mcp:launch:fda600b1...`) -> **`APPROVED` (`0/0/0/0`, `796 passed in 423.29s` VPS Linux CPU)** (`26` audited topics, `D#47` `df71df51` excluded exit `1`, `0` `.local`, `0` tracked `runs/`/`swarm/`).
3. **PR Draft `#123` (`swarm/pr-drafts/123-w31-d41-partial-vocab-high-power.md`):** **`VPS-AUDIT-CLAUDE-W31-D41-PARTIAL-VOCAB-HIGH-POWER`** (`mcp:8ef88ba6...`) -> **`PASS WITH FINDINGS` (`0/0/0/3`, `0` blockers, `230 passed in 19.21s` VPS Linux CPU)** on `d3cacb63aa74bb1933a15d549a0bf65ed45b2670` (freeze `9867406ece34422e05ad31efe01070f08357404e`, `n=8` `28801..28878` `df=7` `m=4`: `3/4` gates PASS, joint gate FAIL on `byte:tmt0` `+0.049 p_holm=0.46113`).
4. **Ready for PR Draft `#124` (Wake #76):** **`R-W31-FIX-CODEX-D52-CODE-DOCS`** (`mcp:launch:f7fe2c18...`) pushed `fca6b5d6dbe6879777be7040fa818bc4915bed0e` (`341 passed` Host R WSL1 `Ubuntu`) -> **`VPS-REAUDIT-CLAUDE-W31-D52-CODE-DOCS`** (`mcp:f473488d...`) -> **`APPROVED` (`0/0/0/0`, `341 passed` VPS Linux CPU, `0B` freeze diff `427c5ffa..fca6b5d6`, `268/268` table rows identical, pre-note SHA `a8481e78...`)**.

### Remediations Pushed & Audits Requiring Follow-Up
5. **`R-W30-FIX2-CLAUDE-D52-OVERLOAD-M1L1`** (`mcp:d15cada4...`) -> pushed `3b5b569aeb7f2e6b29d1ddf201432f846273ca51` (`346 passed in 44.02s` Host R WSL1 `Ubuntu`, `14` new tests, `M1` `n/a (0 hits)` + line 14 wording, `L1` `allow_abbrev=False` + `MAX_WORKERS=4`, `0B` diff vs `844e2af5` on `salience_kv_v2.py`/`i48_benchmark.py`/prereg). **Queue Wake #76 `VPS-REAUDIT2-CODEX-W30-D52-OVERLOAD`!**
6. **`VPS-AUDIT-CODEX-W30-I48-D52-CL-CONSOLIDATION`** (`mcp:4e9badb3...`) on `a7a5279f` (freeze `24359752`) -> **`PASS WITH FINDINGS` (`0/0/2/3`, `280 passed in 118.58s` VPS Linux CPU)**: `M1` `--workers 2 --workers=5` bypass & path-scoped lock, `M2` reporter `IndexError` on single-arm dev summary, `L1–L3`. **Host R fix `R-W30-FIX-CLAUDE-I48-D52-CL-M1M2` (`mcp:d9c53f41`) RUNNING.**
7. **`VPS-AUDIT-CODEX-W31-D51-D52-EARLY-KV`** (`mcp:746f76cf...`) on `4fc2db84` (freeze `f870fe93`) -> **`NEEDS REMEDIATION` (`0/2/3/3`, `734 passed in 496.07s` VPS Linux CPU)**: `H1` dev calibration `11,22,33` reversed on VPS MLX `0.32.5` (`69.27%` periodic_fb vs `68.75%` local_ce vs prereg `60.76%` vs `63.02%`), `H2` path-scoped `--lock`, `M1–M3` (`9.4%/10.9%` vs critical-path `11.1%/27.3%`, per-seed ceiling `455.6/486.0` vs mean `452.2/482.4`, causal hypotheses), `L1–L3` (`m=5/6/6` vs pooled `m=25/30/30`). **Queue Wake #76 remediation on `4fc2db84`!**
8. **`VPS-AUDIT-CLAUDE-W31-D52-UNSUPERVISED-CODE-DISTRACTORS`** (`mcp:aba24fcc...`) on `e5a3a637` (freeze `46e3c440`) -> **`PASS WITH FINDINGS` (`0/0/2/3`, `368 passed in 62.7s` VPS Linux CPU)**: `M1` `byte_weights` `1+32*exp(-d/12)` stream-end positional prior + `raw_cache_loss` narrows zero-label phrasing, `M2` overwrite-vs-salience claim driven by single seed `33134` (`p_holm=1`), `L1–L3`. **Queue Wake #76 docs remediation `R-W31-FIX-CODEX-D52-UNSUPERVISED-DOCS` on `e5a3a637`!** (Wave 32 `R-W32-CODEX-D52-UNSUPERVISED-READER-ALIGNMENT` already drops the positional prior and uses uniform `1.0` weights!)

---

## 3. Active Multi-Machine Fleet (`5` Active TMT Workers: `5/6` Host R, `0/6` VPS)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `5/6` Active)
1. `[R-W31-FIX-CLAUDE-D47-ZK-DOCS: Docs-Only M1-M3 & L1-L3 Disclosure Closure on feat/w31-d47-zk-bound-vs-spotcheck (31bf44ba)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7ccd1beb3e57b2333aa5f66ff0dc7dde2a5e816a37e838540a9756cf09ac295d)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, switched & steered)
2. `[R-W29-FIX3-CLAUDE-R12-HYBRID-RACE: Close Remaining M1 Fresh-vs-Resume Startup Race on feat/w29-r12-hybrid-swa-unlearning-v2 (4e81d08d)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e727adbd-3ea1-4144-939a-b4d711c5be28)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[R-W30-FIX-CLAUDE-I48-D52-CL-M1M2: Close M1-M2 & L1-L2 Findings on feat/w30-i48-d52-salience-kv-cl-consolidation (a7a5279f)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d9c53f41-a49f-4c0d-9f5a-9f5898e4c786)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
4. `[R-W32-CODEX-D52-UNSUPERVISED-READER-ALIGNMENT: Wave 32 Partner D#52 Label-Free Reader Query-Key Alignment for High-Recall Unsupervised SalienceKV (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:671dcbf2-a212-44da-8880-426c5ebc806b)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, uniform `1.0` byte weights, `33301..33378`)
5. `[R-W32-NEON-D51-D52-EARLY-KV-BPB-SCALING: Wave 32 Partner D#51 x D#52 Closing Prose BPB Penalty in Zero-Grad early_stage_kv K=4 Pipelines (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:8a3e7011-ffcd-4365-b994-34708a02ab14)` (`antigravity/gemini-4-neon`, `thought_level: medium`, `full-access`, `33401..33478`)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `0/6` Active) & Host L (`f15dd948`)
- **VPS:** All `5` Wake #75 audits completed (`6/6` slots open for Wake #76 re-audits).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`3.98 / 15.92 GB` Free RAM, `75.0%` used, `GATE: OK`).

---

## 4. Wake #76 P0 Priorities
1. Stage **PR Draft `#124`** for **`APPROVED`** `origin/feat/w31-d52-salience-kv-code-distractors` (`fca6b5d6`, `VPS-REAUDIT-CLAUDE-W31-D52-CODE-DOCS` `0/0/0/0`).
2. Launch **`VPS-REAUDIT2-CODEX-W30-D52-OVERLOAD`** on **`3b5b569a`** (`origin/feat/w30-d52-salience-kv-overload-multibind`).
3. Harvest `7ccd1beb` (`D47-ZK-DOCS`) -> launch 3rd-family **`R-REAUDIT-GROK-W31-D47-ZK-BOUND`** (`cursor/grok-4.7`) on Host R once pushed.
4. Harvest `e727adbd` (`W29-R12` race) -> launch `VPS-REAUDIT3-CODEX-W29-R12-HYBRID-LOCK`; harvest `d9c53f41` (`CL-M1M2`) -> launch `VPS-REAUDIT-CODEX-W30-I48-D52-CL-CONSOLIDATION`.
5. Launch **`R-W31-FIX-CLAUDE-EARLY-KV-H1H2`** (on `4fc2db84` closing `H1` VPS dev diff note, `H2` cohort lock, `M1–M3`, `L1–L3`) and **`R-W31-FIX-CODEX-D52-UNSUPERVISED-DOCS`** (on `e5a3a637` closing `M1` stream-end positional prior, `M2` seed `33134` outlier, `L1–L3`) on Host R.
6. Monitor/harvest Wave 32 **`671dcbf2`** (`D#52` uniform-weight reader alignment) and **`8a3e7011`** (`D#51 x D#52` early-KV BPB scaling).
