# TMT Multi-Machine Swarm Handoff — Wake #76 (`2026-12-02 20:49 CST` / `2026-12-03T02:49Z`) -> Wake #77

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`.
> - Always pass `modelSelection: { instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T02:42Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`PR#44` by `reyvvon` *Test cleanup*, `2026-12-02T14:05:09Z`; `PR#39` by `jrz97619761` *Code cleanup before final merge*, `2026-11-30`).
- **Delta since Wake #75 (`01:57Z`):** **`0` new upstream changes** (latest reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #76 Harvested Outcomes (`4` Host R Pushes, `1` Staged PR Draft, `1` Neon Steer)

1. **PR Draft `#124` (`swarm/pr-drafts/124-w31-d52-salience-kv-code-distractors.md`):** Staged for **`APPROVED`** `origin/feat/w31-d52-salience-kv-code-distractors` (`fca6b5d6dbe6879777be7040fa818bc4915bed0e`, `VPS-REAUDIT-CLAUDE-W31-D52-CODE-DOCS` **`0/0/0/0`**, `341 passed`, `268/268` table rows identical).
2. **`R-W31-FIX-CLAUDE-D47-ZK-DOCS`** (`mcp:launch:7ccd1beb...`) — **Pushed `6e481504884d0a60137c2c82bb18dfe2848bc0b3`** (`740 passed in 495.10s` Host R WSL1 `Ubuntu`): docs-only closure of `M1–M3` & `L1–L3` (`0B` freeze diff vs `68a8ada8`, `0` deleted table rows, pre-note SHA `85f24d6ddf5ef456d0cc486c5f17e88a2b2aa6d80141e52793357eb4a122c1ef`) -> **3rd-family `cursor/grok-4.7` re-audit launched!**
3. **`R-W29-FIX3-CLAUDE-R12-HYBRID-RACE`** (`mcp:e727adbd...`) — **Pushed `d270ddf9` + `6cd496bbdd14ba65fceb71425654e6e2a46294f7`** (`568 passed, 0 failed, 0 skipped` Host R WSL1 `Ubuntu`): closed `M1` startup race via atomic private sibling staging-dir + `.resume.lock` + `started.json` + concurrency regression tests (`0B` diff vs `3980e538` on `w29_hybrid_unlearning.py`/prereg & `65c3ef13` on `w29_hybrid_report.py`, `448` rows intact) -> **VPS Codex round-3 re-audit launched!**
4. **`R-W30-FIX-CLAUDE-I48-D52-CL-M1M2`** (`mcp:d9c53f41...`) — **Pushed `c2d78394ce896ab0234dfbd582e77d4bc68d4f70`** (`282 passed in 121.54s` Host R WSL1 `Ubuntu`): closed `M1` (`cap_workers` abbrev/repeat + lock note), `M2` (`w30_salience_kv_cl_report.py` empty-family `IndexError`), & `L1–L2` (`0B` freeze diff vs `24359752`, `2` new tests, pre-note SHA `628add6e...`) -> **VPS Codex re-audit launched!**
5. **`R-W32-CODEX-D52-UNSUPERVISED-READER-ALIGNMENT`** (`mcp:671dcbf2...`) — **Pushed `ff30e96f589de2c71cc7cba4c8ebdd53b84ebe55`** over freeze `12e73eb0cf15c92fa360ba8c4a4040e41294f034` (`378 passed` pre-freeze `82.27s` & post-report `43.14s`, `0B` freeze diff, `0.0%` param spread `42,646`, `0.0` causality, `33301..33378` `n=8` `df=7` in `/var/tmp/tmt-w32-d52-reader-align/`): uniform `1.0` real-successor byte weights + deterministic raw-byte aligned reader reached **`100.00%` recall given hit** (`4-choice` at `0.40`: `K16` **`24.35% -> 59.70%`** `+35.35 pp` **`p_holm=0.000946`**, `revised` **`24.93% -> 82.75%`** `+57.81 pp` **`p_holm=0.0000545`**; missed `90%` overall target due to `47.72%`/`76.95%` bank retention & `4.24%` code writes) -> **VPS Claude audit + Host R Wave 32b follow-up launched!**
6. **`R-W32-NEON-D51-D52-EARLY-KV-BPB-SCALING`** (`mcp:8a3e7011...`) — Turn 1 paused waiting dev calibration probe on `(11, 22, 33)`; resumed synchronously (`t3_thread_send`) for freeze, `O_EXCL` held-out (`33401..33478`), report, gated WSL1 pytest, & push.

---

## 3. Active Multi-Machine Fleet (`9` Active TMT Workers: `4/6` VPS, `5/6` Host R)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `4/6` TMT + `1` Sibling TremOR = `5` Total)
1. `[VPS-REAUDIT2-CODEX-W30-D52-OVERLOAD: Read-Only Round-2 Codex Re-Audit of M1 & L1 Fix 3b5b569 (Freeze 844e2af)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:a3304381-1d44-4736-ae7d-d71f06585334)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
2. `[VPS-REAUDIT3-CODEX-W29-R12-HYBRID-LOCK: Read-Only Round-3 Codex Re-Audit of M1 Staging-Dir Race Fix 6cd496b (Freeze 3980e53)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:b1ed9bc6-bcc2-449b-b2cf-cee1edef67a1)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
3. `[VPS-REAUDIT-CODEX-W30-I48-D52-CL-CONSOLIDATION: Read-Only Codex Re-Audit of M1-M2 & L1-L2 Fix c2d7839 (Freeze 2435975)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:8eede9ff-da7a-42cd-89c0-3ab2fc995ee3)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
4. `[VPS-AUDIT-CLAUDE-W32-D52-UNSUPERVISED-READER-ALIGNMENT: Read-Only Cross-Family Claude Audit of Codex Wave 32 Reader Alignment ff30e96 (Freeze 12e73eb)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:5c2fb317-eb03-458b-996d-a2407466fed5)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `5/6` Active)
1. `[R-REAUDIT-GROK-W31-D47-ZK-BOUND: Read-Only 3rd-Family Grok Re-Audit of Docs-Only M1-M3 & L1-L3 Fix 6e48150 (Freeze 68a8ada8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a979f4b9-12b5-421c-b9a2-50cf2cbca164)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`)
2. `[R-W32-NEON-D51-D52-EARLY-KV-BPB-SCALING: Wave 32 Partner D#51 x D#52 Closing Prose BPB Penalty in Zero-Grad early_stage_kv K=4 Pipelines (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:8a3e7011-ffcd-4365-b994-34708a02ab14)` (`antigravity/gemini-4-neon`, `thought_level: medium`, `full-access`, `33401..33478`, resumed synchronously)
3. `[R-W31-FIX-CLAUDE-EARLY-KV-H1H2: Close H1-H2, M1-M3 & L1-L3 Findings on feat/w31-d51-d52-early-stage-kv-pipeline (4fc2db84)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:bc7fa89f-df19-43d3-9c30-a0a900b7ef33)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
4. `[R-W31-FIX-CODEX-D52-UNSUPERVISED-DOCS: Docs-Only M1-M2 & L1-L3 Disclosure Closure on feat/w31-d52-unsupervised-code-distractors (e5a3a637)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:42aedcbd-8f93-49cf-a6db-dcde1edbc716)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
5. `[R-W32-CODEX-D52-UNSUPERVISED-RETENTION-NEURAL: Wave 32b Partner D#52 Lifting Uniform-Weight Bank Retention & Learned Neural Reader Under Code Distractors (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:b45c3592-74eb-4170-9d87-fd41c49151bb)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, `33501..33578`)

### Host L (`f15dd948`) & MacBook Air (`96b0305f`)
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`4.42 / 15.92 GB` Free RAM, `GATE: OK`).
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `0` new TMT launches (`codex` quota reset Dec 7; `claudeAgent` needs login).

---

## 4. Wake #77 P0 Priorities
1. Harvest the `3` VPS Codex re-audits (`3b5b569a`, `6cd496bb`, `c2d78394`) + `R-REAUDIT-GROK-W31-D47-ZK-BOUND` (`6e481504`) -> stage PR Drafts **`#125–#128`** for every clean `APPROVED`/`0/0/0/*` branch!
2. Harvest `VPS-AUDIT-CLAUDE-W32-D52-UNSUPERVISED-READER-ALIGNMENT` (`ff30e96f`).
3. Harvest `R-W31-FIX-CLAUDE-EARLY-KV-H1H2` (`4fc2db84` fix) & `R-W31-FIX-CODEX-D52-UNSUPERVISED-DOCS` (`e5a3a637` fix) -> queue VPS cross-family re-audits.
4. Harvest Wave 32/32b (`8a3e7011` `33401..33478` & `b45c3592` `33501..33578`) -> launch VPS cross-family audits and refresh Showcase W32 if clean approvals stack up!
