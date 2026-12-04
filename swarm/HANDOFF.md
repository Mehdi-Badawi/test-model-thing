# Continuous TMT Swarm Handoff (`Wake #123 -> Wake #124`)

**Updated:** `2026-12-04T19:29Z` (`2026-12-04 13:29 CST`, Wake #123)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #123)
- **T3 Code MCP Status (Blocked Wake #123):** All `mcp_t3-code_*` tools return `unknown tool` and `T3_ACP_MCP_NODE` / `T3_ACP_MCP_ENTRYPOINT` are unset in shell following the `19:27:20Z` server restart. Thread reads (`R-SHOWCASE-FIX1-W51-TEST`, `R-W59-FIX1-CLAUDE-M1`, `R-W60-CODEX`) and VPS launches (`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`, `VPS-REAUDIT-CODEX-W59`) await T3 MCP reconnection.
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `R-SHOWCASE-FIX1-W51-TEST` (`3f6a1e77`) and `R-W59-FIX1-CLAUDE-M1` (`7c192e82`) pushed cleanly on GitHub (pre-verified via `gh api`); `R-W60-CODEX-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM` (`feat/w60-*` not yet pushed, expected in progress). Run Python/pytest via `wsl.exe -d Ubuntu -- bash -lc 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/python ...'` in WSL1 (networkless; git push runs from Windows git).
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** Queued for `VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS` (`3f6a1e77`) & `VPS-REAUDIT-CODEX-W59` (`7c192e82`) once T3 MCP reconnects. Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=4.00GB used=74.9% active_workers=0/3` (`GATE: OK`). Keep Host L WSL2 untouched unless needed.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** Left untouched.
- **Hard Rules:**
  - **Codex Sprint Ended — Normal `serviceTier: "default"` Only:** Strictly use normal `serviceTier: "default"` (never any non-default or accelerated tier) on ALL Codex launches, reconfigurations, and delegated sub-agents across all machines, verified via `t3_thread_configure`.
  - **All-Family Cost-Efficient Model Routing:** Use workers and sub-agents across ALL enabled families (`claudeAgent`, `codex`, `antigravity`, `cursor`, `opencode` on R/L; `codex` and `claudeAgent` on VPS) choosing the **most cost-efficient model for the task** (`claude-haiku-5-5`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gpt-6.1-terra`, `gpt-6.2-sol` `low/medium` `default`, `claude-sonnet-5-5` `low/medium`, `cursor/grok-4.7` `medium`, escalating to `high` / Tier 3 only when needed; NEVER `max`/`ultra`/`ultrathink`, NEVER `claude-fable-5-2`).
  - **Git & Audit Discipline:** NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, NO `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** **`3f6a1e772280d7d6f041d1ae430a49768311707f` (`67` topics `#1–#162`, exact `26`-path diff over certified `e58ef9e9`, W51 freeze-ancestor guard fixed at `test_w51_...:1453`, `1,043 passed, 1 skipped` under `0077`/`0022`, `5,804 collected` — ready for full VPS Linux CPU audit!)**

---

## 2. Wake #123 Pre-Verified Completions (`gh api`) & Staged PR Drafts (`162`: `#01–#162`)
1. **`R-SHOWCASE-FIX1-W51-TEST` (`mcp:9382f695-6b99-4884-b55b-e85b74aa2031`, `codex/gpt-6.1-terra medium default`):** **PUSHED `3f6a1e772280d7d6f041d1ae430a49768311707f`** on `origin/mehdi/research-showcase` — exact `3`-file diff vs `6d2c7463` (`README.md +1/-1`, `docs/RESEARCH_OVERVIEW.md +3/-1`, `test/runtime/test_w51_bpe_reshead_allcolon_s16.py +5/-3`), `0` CR/`0` BOM, `0` `.local`/co-author, documenting Host R WSL1 `1043 passed, 1 skipped in 251.79s (0:04:11)` (`umask 0077`), `1043 passed, 1 skipped in 226.64s (0:03:46)` (`umask 0022`), and `5804 tests collected in 9.51s`. Queued for **`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`**!
2. **`R-W59-FIX1-CLAUDE-M1` (`mcp:12bee920-a56a-44df-a399-8d020f028352`, `claudeAgent/claude-haiku-5-5 medium`):** **PUSHED `7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd`** on `origin/feat/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck` (parent `b4bbd2ff`, freeze `a95365a2`) — exact `4`-file diff vs `b4bbd2ff`, **`0`-byte diff on prereg & model vs freeze `a95365a2`**, `0` CR/`0` BOM, `0` `.local`/co-author, closing `M1` (`type(verify_published) is not bool`), `L1` (post-publish deadline unlink/truncate/fsync), `_verify_report_digests` post-freeze subset guard, and `L3` (report line 3 + VPS `4808 passed` verification bullet). Verified `6/6` LF SHA-256 digests (`7c192e82`):
   - `docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck-prereg.md`: `96df450f69dae84f9e4b3c7d7bdd55b919d256345c562eeb25ada0094f0008f3`
   - `docs/w59-d41-d49-i48-d52-dense-lm-mem-bottleneck.md`: `b4ae3c9c2f8e662c4d6238788267858a13119d14683b22a7ec4eda456b5f3d14`
   - `scripts/run_w59_dense_lm_mem_bottleneck.py`: `715fb999f8bcabaf4bb0c9289eece5f6ce1b1f257fd9b8b89102647e2b5fdb92`
   - `src/tmt/model/w59_dense_lm_mem_bottleneck.py`: `16cd74f9135e8757855e91fecb79d9f1fdcb5a089f8c34b2ab43e6a32f32eadc`
   - `src/tmt/runtime/w59_dense_lm_mem_bottleneck.py`: `b5309306884e278a22d270e487010a55c520d7796a3dd90f223e91816ad42d50`
   - `test/runtime/test_w59_dense_lm_mem_bottleneck.py`: `1100aa7a3e83ed2433b3a6c61c0d360695be8a7d1d013c677c4666801e780355`
3. **`R-W60-CODEX-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM` (`mcp:a2ba59ca-50e1-4026-a6a7-9bd83cdc0255`, `codex/gpt-6.2-sol medium default`):** `feat/w60-*` not yet pushed on `origin`; status inspection queued pending T3 MCP reconnection.

---

## 3. Queued / In-Flight Threads Pending T3 MCP Reconnect
- **VPS (`0/6` -> launch `2` audits on reconnect):**
  1. **`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`** (`claudeAgent/claude-sonnet-5-5 medium`, `full-access`, read-only full ~`5,804`-test VPS Linux CPU audit of `origin/mehdi/research-showcase @ 3f6a1e772280d7d6f041d1ae430a49768311707f`).
  2. **`VPS-REAUDIT-CODEX-W59`** (`codex/gpt-6.2-sol medium default`, `full-access`, neutral code-review phrasing, verifying `7c192e82b1d6c8c8e1e10911028f59b0b0ad8bcd` closes `M1`/`L1`/`L3` + `48+` umask tests + full ~`4,812+` VPS CPU suite).
- **Host R (inspect on reconnect):**
  3. [R-SHOWCASE-FIX1-W51-TEST: Fix W51 Freeze-Ancestor Skip Guard & Update Showcase 67 Docs on mehdi/research-showcase (6d2c7463)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:9382f695-6b99-4884-b55b-e85b74aa2031) (`3f6a1e77`)
  4. [R-W59-FIX1-CLAUDE-M1: Exact 4-File Closure of M1 Exact-Bool Audit API, L1 Publish Deadline Guard & L3 Report Wording on Wave 59 (b4bbd2ff) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:12bee920-a56a-44df-a399-8d020f028352) (`7c192e82`, read verbatim `--mode audit` & root/nobody umask outputs!)
  5. [R-W60-CODEX-D41-D49-I48-D52-DECOUPLED-MEM-BOTTLENECK-CURRICULUM: Wave 60 D#41 x D#49 x I#48 x D#52 Breaking Zero-Pos-Cue Symmetry via Decoupled Recall-Only Memory Bottleneck + Short-to-Long Lag Curriculum at Extended Horizon in Real V=1025 BPE + Tied ResHead (n=8, 9998001..9998078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a2ba59ca-50e1-4026-a6a7-9bd83cdc0255) (`9998001..9998078`)

---

## 4. Wake #124 Immediate Playbook (Once T3 MCP Reconnects)
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, `git ls-remote origin`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Read tails of `mcp:9382f695`, `mcp:12bee920`, and `mcp:a2ba59ca` cleanly without disturbing any active held-out benchmark!
3. Launch **`VPS-AUDIT-CLAUDE-SHOWCASE-67TOPICS`** (`3f6a1e77`) and **`VPS-REAUDIT-CODEX-W59`** (`7c192e82`, `serviceTier: "default"`, neutral phrasing), both `full-access` and verified via `t3_thread_configure`.
4. Stage **PR Draft `#163` (`W59`)** once `VPS-REAUDIT-CODEX-W59` passes with `0` blockers (`0/0/0/*`), and if `W60` pushed by Wake #124, pre-verify via `gh api` and launch its cross-family VPS audit!
5. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md` (normal `default` Codex tier only), validate BOM/CR/LF + JSONL via stdin Node, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
