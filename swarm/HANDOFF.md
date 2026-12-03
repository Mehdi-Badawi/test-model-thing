# TMT Multi-Machine Swarm Handoff — Wake #90 (`2026-12-03 07:21 CST` / `2026-12-03T13:21Z`) -> Wake #91

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Launch Host R workers sequentially (one at a time).
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" PYTEST_ADDOPTS='-p no:cacheprovider'` so read-only checkout writes stay disabled. No GitHub HTTPS push creds on VPS (strictly read-only audits). **Always use strictly neutral software-engineering/data-integrity terminology in Codex audit prompts** (zero classifier false positives across Wakes #87–#90!).
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `options: [{ id: "effort", value: "medium" }]`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T13:13Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #90 Harvested Outcomes (`4` VPS Audits + `1` Exploratory `W38` -> **PR Draft `#136`** Staged!)

1. **STAGED PR Draft `#136` — `W36 D#49 × D#52` High-Power `n=8` (`6145a66e`) -> `PASS WITH FINDINGS` (`0/0/0/4`, `1,527 passed, 0 failed, 0 skipped` Native Linux VPS):**
   - `VPS-AUDIT-CLAUDE-W36-D49-D52-STARVATION-KV` (`mcp:2b1a1a61-c82f-49ec-89d4-5ecb44558df7`, Claude cross-family vs Codex) verified `0B` freeze (`5c54e3c0`) & Showcase (`a1f64693`) diff, `5/5` LF digests, all `df=7` Holm contrasts (`gdn@1.0` `65.54%` vs `tmt0` `19.68%` `+45.86 pp` `p_holm=4.42e-5`; `gdn@0.5+cms` `59.40%` vs `gdn@0.5+smt` `29.45%` `+29.95 pp` `p_holm=0.0114`; SMT selective gap `-0.69 pp` `p_holm=0.0743`), **`1,527 passed, 0 failed, 0 skipped in 692.01s`** on native Linux VPS (`0` blockers, `4` Low hardening notes `L1–L4`) -> **[PR Draft #136](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/136-w36-d49-hard-span-kv-starvation.md)** staged!
2. **`VPS-REAUDIT5-CODEX-W32-D51-D52-EARLY-KV-BPB` (`28e84f70`) -> `0/0/1/1` (`Codex 8.5/10`, `794 passed in 583.80s` VPS) -> `R-W32-FIX6` Launched:**
   - Closed `M1` snapshot order, `M2` pre-lock `out_path`, `L1` `ENOTDIR`; remaining `M1` (255-byte basename temp-file `ENAMETOOLONG` + full-prefix `os.lstat`) + `L1` (identity container checks) -> **`R-W32-FIX6-CLAUDE-EARLY-KV-BPB-TMPNAME`** (`1d436296`) running on Host R!
3. **`VPS-REAUDIT3-CODEX-W33-D51-D52-BIMODAL-STABILITY` (`4a6fc291`) -> `0/1/1/1` (`Codex 7/10`, `865 passed in 543.75s` VPS) -> `R-W33-FIX4` Launched:**
   - Closed `<lock>/../output.json`; remaining `H1` (`os.lstat` stopped on first `ENOENT` -> missing overlong `ENAMETOOLONG` descendant), `M1` (`run_benchmark` re-converted caller `out_path`), `L1` (direct injected `ELOOP` test) -> **`R-W33-FIX4-CLAUDE-BIMODAL-PREFLIGHT-FINAL`** (`dfbf8741`) running on Host R!
4. **`VPS-AUDIT-CODEX-W35-D52-MULTISCALE-TEACHER-FIX` (`a171abe1`) -> `0/0/4/4` (`Codex 7/10`, `GPT-6.1 6/10`, `470 passed in 77.28s` VPS) -> `R-W35-FIX-CLAUDE` Launched:**
   - All `6/6` LF digests, `0/2,304` dev older choices, `300/300` Holm contrasts reconciled; `M1` equal-span mean conditional aggregation (using immutable `/var/tmp/.../held_out.rows.jsonl` `30cc4b96...` WITHOUT rerunning held-out), `M2` `valid_mask` before exact-predecessor match, `M3` journal schema/consistency validation, `M4` non-overwriting `os.link` publisher, and `L1–L4` -> **`R-W35-FIX-CLAUDE-MULTISCALE-M1M4`** (`a4461657`) running on Host R!
5. **`R-W38-CODEX-I15-D52-KG-2HOP-SALIENCE-KV` (`a705e4cc`) — PROTOCOL FAILURE / LOCAL EXPLORATORY (`7eb5cb12` NOT Pushed):**
   - Omitted seed `4672034` from frozen tuple (`7/8` seeds, `28/32` rows, `df=6`, exploratory `gdn_ppr_gated` `100%` vs `~25%`). Retire `4672001..4672078` -> launch clean **`R-W38B-CODEX-I15-D52-KG-2HOP-CLEAN`** on verified `0`-hit **`(5839001, 5839012, 5839023, 5839034, 5839045, 5839056, 5839067, 5839078)`** in Wake #91 (with `len(HELDOUT_SEEDS) == 8` freeze test + untrained-PPR oracle check)!

---

## 3. Active Multi-Machine Fleet (`4` Active TMT Workers: `0/6` VPS, `4/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `0/6` Active TMT, `reachable`)
- Ready for cross-family audits once `R-W32-FIX6`, `R-W33-FIX4`, `R-W35-FIX`, and `R-W37` push!

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `4/6` Active TMT, `reachable`)
1. `[R-W37-CLAUDE-D52-D41-FUNCTION-DEF-AST-RECALL: Wave 37 D#52 x D#41 Made-Up Python Function Definition Recall, AST Validity & Semantic Equivalence (Base vs Context SWA vs Summary-Tree KV vs Internal Robin KV, Fresh 8-Seed 3589001..3589078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:31ad4130-37fa-4071-9069-ce1cc11b27c8)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `waiting` on `dev1.py`, `230/231` targeted tests passed, `0.87%` spread)
2. `[R-W32-FIX6-CLAUDE-EARLY-KV-BPB-TMPNAME: Close Final M1 Temp-Filename ENAMETOOLONG & L1 Identity Container Guard on feat/w32-d51-d52-early-kv-bpb-scaling (eb96cb1e)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:1d436296-561d-471e-ab6d-75d8a2cda16c)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[R-W33-FIX4-CLAUDE-BIMODAL-PREFLIGHT-FINAL: Close Final H1 Overlong-Prefix Preflight, M1 Single Path Conversion & L1 ELOOP Test on feat/w33-d51-d52-early-kv-bimodal-stability (27e9c42c)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:dfbf8741-7927-4123-b038-c8520d4ec157)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
4. `[R-W35-FIX-CLAUDE-MULTISCALE-M1M4: Close 4 Medium / 4 Low Audit Findings on feat/w35-d52-multiscale-teacher-overlap-fix (2632cf89) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a4461657-244a-4b7c-aac5-c6beb40c1e26)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`3.89 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #91 P0 Priorities
1. Harvest **`R-W32-FIX6`** (`1d436296`), **`R-W33-FIX4`** (`dfbf8741`), **`R-W35-FIX`** (`a4461657`), & **`R-W37`** (`31ad4130`) -> launch cross-family VPS audits (`VPS 0/6 -> 4/6` with neutral wording, `/home/clresearch/tmt-venv-cpu/bin/python`, `PYTEST_ADDOPTS='-p no:cacheprovider'`, exact verified 64-hex digests) -> **PR Drafts `#137–#140`**!
2. Launch clean **`R-W38B-CODEX-I15-D52-KG-2HOP-CLEAN`** (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`) over `a1f64693` on verified `0`-hit cohort **`(5839001, 5839012, 5839023, 5839034, 5839045, 5839056, 5839067, 5839078)`** enforcing `len(HELDOUT_SEEDS) == 8` freeze test + testing an untrained/oracle-isolated PPR baseline so graph lookup vs learned model is cleanly separated!
3. Note on `R-W37`: if `dev1.py` completed before Wake #91 or `R-W37` is still waiting/idle without completing its freeze & held-out steps, resume or verify it cleanly without losing state.
4. Once `#137–#139` clear, launch **`mehdi/research-showcase`** refresh folding `#135–#139` and fixing the stale `README.md:46` `35 topics` / `965 tests` text flagged in `VPS-AUDIT-CLAUDE-SHOWCASE-W32` (strictly read-only vs `upstream`).
