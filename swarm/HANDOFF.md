# Continuous TMT Swarm Handoff (`Wake #107 -> Wake #108`)

**Updated:** `2026-12-04T02:15Z` (`2026-12-03 20:15 CST`, Wake #107)
**Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops`)
**Upstream Target:** `jrz97619761/test-model-thing` (`defaultBranch=experiments@7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`; strictly read-only — NEVER push, open PRs, or comment on upstream)

---

## 1. Environment & Headroom Snapshot (Wake #107)
- **Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`):** `reachable`, **`5/6` active** (`R-W50` Run 4, `R-W51`, `R-W52`, `R-SHOWCASE-REFRESH-57TOPICS`, `R-W53` Zero-Pos-Cue Jittered All-Colon). Run Python/pytest via `/root/tmt-venv-cpu/bin/python` in WSL1 with explicit `PYTHONPATH=<wsl_clone>/src`.
- **VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`):** `reachable`, **`1/6` active** (`VPS-REAUDIT-CODEX-W49` on `97a0df0e`). Allowed providers: `codex`, `claudeAgent` ONLY (`opencode`, `cursor`, `antigravity` disabled on VPS; use `/home/clresearch/tmt-venv-cpu/bin/python`, neutral review phrasing on Codex, and NEVER write `rm -rf`, `trap ... rm`, or spawn subagents!).
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`):** `HostRAM: total=15.92GB free=4.26GB used=73.2% active_workers=0/3` (`GATE: OK`). Keep Host L WSL2 untouched.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `reachable`, left untouched.
- **Hard Rules:** NEVER use `claude-fable-5-2`. NEVER commit `@*.local` emails (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` only, no `Co-Authored-By` trailers). NEVER track `runs/` or `swarm/` on experiment branches. DO NOT touch `origin/mehdi/research-showcase` except via `R-SHOWCASE-REFRESH-57TOPICS` (and protect once pushed for VPS Showcase audit!). Keep `SWARM-BOARD.jsonl` BOM-free LF JSONL. ALL Codex `gpt-6.2-sol` threads use `options.serviceTier: "ultrafast"` & `reasoningEffort: "high"`; ALL threads use `runtimeMode: "full-access"`.
- **Research Showcase HEAD (`origin/mehdi/research-showcase`):** `b4f00c424ac89cb452139257cd37b080bc239edd` (`55` audited topics `#1–#150`, `2,976 passed` VPS -> **`R-SHOWCASE-REFRESH-57TOPICS` active** integrating `+#151` W47 `f1efae4e` & `+#152` W47B `f7f03ffa` + closing Showcase `M1`, `M2`, `L1–L4`).

---

## 2. Wake #107 Harvest Summary (`2` Completed; `R-W50`, `R-W51`, & `R-W52` Continuing) & Staged PR Drafts (`152`: `#01–#152`)
1. **`VPS-AUDIT-CODEX-SHOWCASE-55TOPICS` (`b4f00c42`):** **`PASS WITH FINDINGS` (`8/10`, `0/0/2/5`, `0` blockers; `2,976 passed in 880.60s (0:14:40)` natively on Linux VPS CPU + `629 passed` `umask 0077` `115.23s` & `0022` `120.83s`)** — `18/18` raw blobs identical (`0`-byte fidelity), `README.md` (`90789c14...`) & `RESEARCH_OVERVIEW.md` (`309310f0...`) LF digests verified; `M1` W48 retains a fixed-grid positional role cue (`(anchor - 2) % SUPPORT_STRIDE`, key-blind colon-position predictor `5,856/6,144` = `95.31%` on synthetic probes — updated [PR Draft #150](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/150-w48-d41-i48-d52-zero-role-cue-allcolon.md)); `M2` W37b overview repeated retracted stop-byte causal claim; `L1–L5` docs/parity-tolerance/TOC-anchor/EOF-blank-line -> **`R-SHOWCASE-REFRESH-57TOPICS` + `R-W53-CLAUDE-D41-I48-D52-ZERO-POS-CUE-JITTERED-ALLCOLON` launched!**
2. **`R-W49-FIX-CLAUDE-M1-M4-VALIDATORS`:** Pushed **`97a0df0e04901f6aaddae152bf06e7e2ec444d5b`** (`391 passed` BOTH `umask 0077` & `0022` WSL1; closed ALL `M1–M4` & `L1–L3` findings WITHOUT re-running held-out; exact `3`-file diff `624264bc..97a0df0e`; `0`-byte freeze diff `f6cde0f3` on prereg/launcher/model; `6/6` LF digests & `0` `.local` verified; Host R locked journal `8fed0ffa...` verified read-only at `2.12e-13` Holm error) -> **`VPS-REAUDIT-CODEX-W49` launched!**

---

## 3. Active Workers (`6` Running — `1` VPS + `5` Host R + `0` Host L)
- **VPS (`1/6`):**
  1. [VPS-REAUDIT-CODEX-W49-D41-I48-D52-BPE-TYING-RESHEAD-REINVEST: Cross-Family Read-Only Code, Method & Test Re-Review of Wave 49 Remediation (97a0df0e)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:2803539230f184977f6bbde6587dd5747f10694dde1258d4548c3f35ad5ceba4) (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
- **Host R (`5/6`):**
  2. [R-W50-CODEX-D41-I48-D52-ALLCOLON-CONVERGENCE-SLOTS: Wave 50 D#41 x I#48 x D#52 True Zero-Role-Cue All-Colon Convergence & 8-vs-16-Slot Hadamard Headroom (n=8, 9931001..9931078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:28b8da4b26297b5a8fa52cc302ef3c0ec884f03ec4c25759e3f82af44aa7b257) (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` — `Run 4`)
  3. [R-W51-CLAUDE-D41-I48-D52-BPE-RESHEAD-ALLCOLON-S16: Wave 51 D#41 x I#48 x D#52 Real BPE Tied Residual-Adapter Head + 16-Slot Hadamard Soft-KV Under True Zero-Role-Cue All-Colon (n=8, 9961001..9961078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:bdbd1eee-b05c-4d68-ac81-44c0a4fb717c) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`)
  4. [R-W52-CODEX-D41-D49-D52-BPE-WIDE-FFN-VS-DEEP-REINVEST: Wave 52 D#41 x D#49 x D#52 Real BPE Weight-Tying Reinvestment Showdown — Shallow Wide-FFN & Wide-GDN vs Deep Stack Under ResHead + Label-Free Soft-KV (n=8, 9941001..9941078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:f49787b4-8f82-492d-baa3-2d1339f4fb62) (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
  5. [R-SHOWCASE-REFRESH-57TOPICS: Integrate Audited #151 W47 & #152 W47B and Close Showcase 55-Topic Audit Findings (b4f00c42 -> 57 Topics)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b542424cc55fd5397bcd6869590da83d2c12c9e6bf2710f6c70a1938159ba379) (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
  6. [R-W53-CLAUDE-D41-I48-D52-ZERO-POS-CUE-JITTERED-ALLCOLON: Wave 53 D#41 x I#48 x D#52 True Zero-Delimiter AND Zero-Positional-Cue Exchangeable All-Colon Recall & 8-vs-16-Slot Soft-KV (n=8, 9951001..9951078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:21e6dca225429871a2434fbf72861147f05323916cc9328d56bec36d3c411e37) (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`)

---

## 4. Wake #108 Immediate Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, Host L headroom, `git fetch origin --prune`, and `jrz97619761/test-model-thing` GraphQL (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1`).
2. Harvest completed Wake #107 threads via `t3_thread_read`:
   - `VPS-REAUDIT-CODEX-W49` (`97a0df0e`, expecting `391 passed` `0077`/`0022` & full VPS CPU): if `0` blockers, stage PR Draft `#153` (`W49`), and check whether `W49` can be integrated next into Showcase (`58` topics) alongside Showcase 57-topic audit!
   - `R-SHOWCASE-REFRESH-57TOPICS`: verify `14`-path diff vs `b4f00c42` (`12/12` fidelity on `W47`/`W47B`, `0`-byte diff on existing `18` `W46`/`W37b`/`W48` blobs, `276` passed BOTH `0077` & `0022` WSL1, LF digests on `README.md` & `RESEARCH_OVERVIEW.md`) -> launch cross-family `VPS-AUDIT-CLAUDE-SHOWCASE-57TOPICS` (`claude-sonnet-5-5 medium`, neutral read-only full suite expecting `3,252` VPS CPU).
   - `R-W50`, `R-W51`, `R-W52`, & `R-W53`: verify `6`-file scope, `0`-byte Showcase `3c28e2cd` diff, freeze..HEAD report-only diff, LF digests, `0` `.local`, `<= 1e-12` audit errors -> launch cross-family VPS audits (`Claude` for Codex `W50`/`W52`, `Codex` neutral review for Claude `W51`/`W53`). Also check W50/W51 positional-grid scope note vs W53 exchangeable generator!
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, `HANDOFF.md`, and push `origin HEAD:swarm/ops` as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
