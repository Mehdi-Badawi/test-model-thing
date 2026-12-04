# Continuous TMT Swarm Handoff (`Wake #114 -> Wake #115`)

**Updated:** `2026-12-04T07:42Z` (`2026-12-04 01:42 CST`, Wake #114)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #114)
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `reachable`, **`3/6` active** (`R-W51-FIX3-CLAUDE-M1-TOCTOU`, `R-SHOWCASE-REFRESH-63TOPICS`, & `R-W57` which waits for quiet WSL1 CPU via `pgrep` before running timed dev/held-out!). Run Python/pytest via `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<wsl_clone>/src /root/tmt-venv-cpu/bin/python` in WSL1 (networkless; push from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `reachable`, **`1/6` active** (`VPS-AUDIT-CODEX-W55`). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=2.03GB used=87.2% active_workers=0/3` (`GATE: CAUTION`). Keep Host L WSL2 untouched.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `reachable`, left untouched.
- **Hard Rules:** NEVER use `claude-fable-5-2`. NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL Codex `gpt-6.2-sol` threads use `options.serviceTier: "ultrafast"` & `reasoningEffort: "high"`; ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`a727d0f7bd3fee62075cf13c8da885d647fe8e66` (`57` topics `#1–#152` CERTIFIED `APPROVED 9.5/10`, `3,252 passed` VPS)** -> **`R-SHOWCASE-REFRESH-63TOPICS` ACTIVE** bundling `#153 W52`, `#154 W50`, `#155 W49`, `#156 W53`, `#157 W54`, `#158 W56` (`63` topics `#1–#158`, `1,508` newly integrated targeted tests, pending `VPS-AUDIT-CLAUDE-SHOWCASE-63TOPICS`).

---

## 2. Wake #114 Harvest Summary (`3/3` Completed) & Staged PR Drafts (`158`: `#01–#158`)
1. **`VPS-REAUDIT-CLAUDE-W54` (`aca2b855a2d7241a4488589ff36a1b7899fdb49a`):** **`APPROVED · 9.5/10` (`0/0/0/0`, `0` blockers; `2,557 passed in 786.54s (0:13:06)` VPS CPU + `210 passed` `0077 51.41s` & `0022 50.68s`)** -> **[PR Draft #157](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/157-w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon.md) staged!**
2. **`VPS-AUDIT-CLAUDE-W56` (`04ba40bcf7e4bfbad7328969bef851fc793cf486`):** **`PASS WITH FINDINGS · 9/10` (`0/0/0/4`, `0` blockers; `3,490 passed in 965.07s (0:16:05)` VPS CPU with `0` failures/skips + `238 passed` `0077 56.56s` & `0022 55.47s`, confirming `test_optimizer_traces_once` passes natively on VPS)** -> **[PR Draft #158](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/158-w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry.md) staged!**
3. **`R-W55-CLAUDE-D41-I48-D52-ZERO-POS-CUE-GROKKING-CURRICULUM` (`9993001..9993078`, `n=8 df=7`, `1,100` updates, `2,007.13 s <= 2,400 s`):** Direct-child freeze `9e3b057effe24b4f18e996a185af32597da04a4b` on `a727d0f7`, pushed **`105e7e59d5489770d46573a56532733b7e97e0bd`** (`1`-file report freeze diff, `6`-file Showcase diff, `6/6` LF digests, `9.07e-14` Holm err, `359` passed `0077`/`0022` root & unpriv; key-blind `25.17%` / `27.81%` / `27.81%`): **Honest Negative (`Q1`/`Q2` fail, `0/96` recall tests Holm-sig) — `pure_gdn 25.38%` (`8/8`), `horizon 33.38%` (`7/8`), `normkey 34.32%` (`7/8`), `curriculum 45.51%` (`6/8`), `normkey_curriculum 48.27%` (`5/8`, prose upper `+0.064..+0.068`), `sup_inplace 62.75%` (`1/8`, `3.632 BPB`)** -> **`VPS-AUDIT-CODEX-W55` launched!**

---

## 3. Active Workers (`4` Running — `1` VPS + `3` Host R + `0` Host L)
- **VPS (`1/6`):**
  1. [VPS-AUDIT-CODEX-W55-D41-I48-D52-ZERO-POS-CUE-GROKKING-CURRICULUM: Cross-Family Read-Only Code, Method & Test Review of Wave 55 (105e7e59)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:93617d5f-18d9-4bb3-88f1-ec6c78de7734) (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
- **Host R (`3/6`):**
  2. [R-W51-FIX3-CLAUDE-M1-TOCTOU: Exact 3-File Closure of M1 Post-Auth Snapshot Reread & L1-L2 on Wave 51 (5b89d98d) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:37e1f3af-5a0b-49a6-b63c-156a0e5e7e10) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`)
  3. [R-SHOWCASE-REFRESH-63TOPICS: Refresh mehdi/research-showcase to 63 Audited Topics (#1-#158) Integrating W52/W50/W49/W53/W54/W56 (a727d0f7 -> 63 Topics)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:6a0be1dc-2024-4c68-a45b-6284772902f0) (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
  4. [R-W57-CODEX-D41-I48-D52-BPE-SURPRISAL-CONTENT-WRITE-SYMMETRY: Wave 57 D#41 x I#48 x D#52 Breaking the Zero-Pos-Cue Symmetry Barrier via Strictly-Causal Surprisal Write-Gating & Content-Addressed Soft Overwrite in Real V=1025 BPE + Tied ResHead (n=8, 9995001..9995078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:0fb52a38-58b0-4964-8fd3-96d8c8696d64) (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)

---

## 4. Wake #115 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest completed Wake #114 threads via `t3_thread_read` + `gh api`:
   - `VPS-AUDIT-CODEX-W55` (`105e7e59`): if `0` blockers (`0/0/0/*`), stage **PR Draft `#159` (`W55`)**; otherwise launch surgical fix without held-out rerun (mindful of `R-W57` Host R CPU).
   - `R-W51-FIX3-CLAUDE-M1-TOCTOU`: verify exact `3`-file diff vs `5b89d98d`, `0`-byte freeze diff `df4d45b1` on `prereg`/`model`, `0`-byte diff on `runtime`, `6/6` LF digests, locked Host R artifacts untouched -> launch **`VPS-REAUDIT3-CODEX-W51`** (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`).
   - `R-SHOWCASE-REFRESH-63TOPICS`: verify exact `38`-path diff vs `a727d0f7`, `36/36` binary fidelity, `0` CR bytes, `1,508` targeted tests, valid TOC anchors -> launch **`VPS-AUDIT-CLAUDE-SHOWCASE-63TOPICS`** (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`).
   - `R-W57`: check progress or harvest completed run (`9995001..9995078`, zero-TOCTOU & causal surprisal verified) without disturbing active held-out execution!
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md`, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
