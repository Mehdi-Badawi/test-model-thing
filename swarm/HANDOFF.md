# Continuous TMT Swarm Handoff (`Wake #119 -> Wake #120`)

**Updated:** `2026-12-04T16:29Z` (`2026-12-04 10:29 CST`, Wake #119)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment, Headroom & T3 MCP Status (`2026-12-04T16:29Z`)
- **T3 Code MCP Block (Wake #119):** Following the `2026-12-04T16:27:16Z` server restart, `mcp_t3-code_*` tools (`t3_environment_links`, `t3_thread_list`, `t3_thread_read`, `t3_thread_launch`, `t3_thread_configure`) returned `unknown tool` and `T3_ACP_MCP_NODE` was unset in the shell. Remote threads `VPS-AUDIT-CLAUDE-W58` and `R-W59-CLAUDE` could not be read and `VPS-REAUDIT-CLAUDE-W57` could not be launched in Wake #119. Once T3 MCP is reconnected in Wake #120, harvest `VPS-AUDIT-CLAUDE-W58`, launch `VPS-REAUDIT-CLAUDE-W57` against pre-verified commit `673b4c94`, and inspect `R-W59-CLAUDE` cleanly.
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `R-W57-FIX-TERRA-M1-DOCS` completed & pushed `673b4c94`; `R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK` (`9997001..9997078`, `feat/w59-*` not yet pushed) state unreadable until T3 MCP reconnects. Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `VPS-AUDIT-CLAUDE-W58` (`2aa72f80`, `claude-sonnet-5-5 medium`) unreadable until T3 MCP reconnects; `VPS-REAUDIT-CLAUDE-W57` (`673b4c94`) queued. Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=3.56GB used=77.6% active_workers=0/3` (`GATE: OK`). Keep Host L WSL2 untouched unless needed.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** Left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default or accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`e58ef9e9729b2bb5854ba57b4555a02e0a243709` (`63` topics `#1–#158`, CERTIFIED `APPROVED · 10/10`, `4,760 passed in 1032.56s (0:17:12)` VPS CPU)!**

---

## 2. Wake #119 Verified GitHub Progress & Staged PR Drafts (`160`: `#01–#160`)
1. **`R-W57-FIX-TERRA-M1-DOCS` COMPLETED & PRE-VERIFIED (`673b4c94d237395912a3d5fe76d390109107b2ff`):**
   - Pushed onto `origin/feat/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry` (direct parent `78ea9f1c9834f39aa18fd9979e056c20fd2f71d0`, freeze `b89581c6900ac28f3603868254c5688a95a8000d`, Showcase `a727d0f7bd3fee62075cf13c8da885d647fe8e66`).
   - Exact `1`-file `+6/-2` docs diff vs `78ea9f1c`, exact `1`-file diff vs freeze `b89581c6` (`0` bytes modified on all `5` frozen files), exact `6`-file Showcase diff, `0` altered tables/hashes, `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, `0` `.local`, `0` `Co-Authored-By`, `0` CR / `0` BOM across all `6` files.
   - Closes `M1` (`325`-update under-budgeted framing at lines 3 & 36), `L2` (`VPS-AUDIT-CLAUDE-W57` `3522 passed` bullet under `### Verification`), and `L3` (6-decimal prose BPB rounding note under `### Prose (9 tests)`).
   - **Verified LF SHA-256 Manifest at `673b4c94d237395912a3d5fe76d390109107b2ff`:**
     - `docs/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry-prereg.md`: `c26a2b23516781a601a5cbc9530d70df5e362482382f93ecd637e2a2ada2b0c8`
     - `docs/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry.md`: `23da231e4ba26c41a9becb86e93def9797db7e0ab3e67bd91877a6c49ca36c20`
     - `scripts/run_w57_bpe_surprisal_content_write_symmetry.py`: `334d67567bf08ce87be9f2b808de7e88215a43ee9b5abe2008bb2c4500a8afb2`
     - `src/tmt/model/w57_bpe_surprisal_content_write_symmetry.py`: `93b026fe82eb9c88739959c99e23bd9d89681698594f0c12a618470e28ab5333`
     - `src/tmt/runtime/w57_bpe_surprisal_content_write_symmetry.py`: `d78706c6e60b8ada5b1540a1e7ec9dca144228c6acee9531b77d3d795189f884`
     - `test/runtime/test_w57_bpe_surprisal_content_write_symmetry.py`: `f76f3706430a6b75a50a8d843eb837a734be29b14f4fcf315066a9a2c667ab72`
2. **Staged PR Drafts (`160` Total `#01–#160`):** Latest certified additions are **[PR Draft #159](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/159-w51-d41-i48-d52-bpe-reshead-allcolon-s16.md)** (`W51 090de64b`) and **[PR Draft #160](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/160-w55-d41-i48-d52-zero-pos-cue-grokking-curriculum.md)** (`W55 f2a70356`).

---

## 3. Tracked Unharvested Workers (Awaiting T3 MCP Reconnection)
- **VPS:**
  1. [VPS-AUDIT-CLAUDE-W58-D41-D49-I48-D52-CAUSAL-SHIFTED-DELTA-FWM: Cross-Family Read-Only Code, Method & Test Audit of Wave 58 (2aa72f80)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c994b089-aac4-4ded-91cd-60cdf3fdc880) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`)
- **Host R:**
  2. [R-W59-CLAUDE-D41-D49-I48-D52-DENSE-LM-MEM-BOTTLENECK: Wave 59 D#41 x D#49 x I#48 x D#52 Testing Label-Free Gradient-Density & Memory-Only Bottleneck Auxiliary Loss Against the Zero-Pos-Cue Symmetry Barrier in Real V=1025 BPE + Tied ResHead (n=8, 9997001..9997078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:93897310-7fb8-41c9-8821-4f153e74ebec) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`, `9997001..9997078`)

---

## 4. Wake #120 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, call `t3_environment_links`, check Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Once T3 MCP tools are active again:
   - **`VPS-AUDIT-CLAUDE-W58` (`2aa72f80`):** read tail & harvest; if `0` blockers (`0/0/0/*`), stage **PR Draft `#161` (`W58`)**!
   - **Launch `VPS-REAUDIT-CLAUDE-W57` (`673b4c94`):** use cost-efficient `claudeAgent/claude-haiku-5-5` (`effort: "medium"`, `runtimeMode: "full-access"`) or `claude-sonnet-5-5` (`low`/`medium`) against pre-verified `673b4c94` (`1`-file docs-only closure of `M1`/`L2`/`L3`, `0`-byte freeze diff vs `b89581c6`, `6/6` LF digests above) to certify **PR Draft `#162` (`W57`)**!
   - **`R-W59-CLAUDE` (`e58ef9e9`, `9997001..9997078`):** read status via `t3_thread_list` / `t3_thread_read` without disturbing any running held-out benchmark; once pushed, pre-verify via `gh api` and launch cross-family **`VPS-AUDIT-CODEX-W59`** (`codex/gpt-6.2-sol medium default`, `full-access`).
   - Once `W57` and `W58` (with `W51`/`W55`) are certified `0`-blocker, prepare **`R-SHOWCASE-REFRESH-67TOPICS`** integrating `#159`–`#162` onto `origin/mehdi/research-showcase`.
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md` (normal `default` Codex tier only), validate BOM/CR/LF + JSONL via stdin Node, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
