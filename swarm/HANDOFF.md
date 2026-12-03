# TMT Multi-Machine Swarm Handoff — Wake #92 (`2026-12-03 08:54 CST` / `2026-12-03T14:54Z`) -> Wake #93

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Launch Host R workers sequentially (one at a time). Note: Host R WSL1 `mlx_cpu 0.32.5` intermittently fails unrelated `test/model/test_model.py::test_optimizer_traces_once` on W32/W33 (`passed` on W38b & `0.20s` VPS Linux); run targeted tests during fixes under WSL1 load and verify full suites natively on Linux VPS.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`. Explicitly instruct auditors: **NEVER use `mktemp`/`rm -rf` wrappers** (run pytest directly in worktree; avoids `approval_request` stalls) and **NEVER delegate to `claude-fable-5-2`**. Keep strict neutral engineering wording on Codex audits.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `effort: "medium"`; `cursor/grok-4.7`: `reasoning_effort: "medium"`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T14:44Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` `13:48:36Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **New `D#41` Nested Replies (`2026-12-03T14:00:35Z` & `14:03:04Z`, strictly read-only — NEVER auto-post):**
  - `reyvvon` (`14:00:35Z`): shared general LM interleaved SWA background.
  - `jrz97619761` (`14:03:04Z`): followed up to clarify *"I was wondering why the original commenter chose to test SWA over any other ideas though."* Owner-review draft reply was presented to Mehdi (zero external writes made).
- **Watch `PR#39`:** `jrz97619761` plans to finish Click (`click`) CLI migration + `AGENTS.md`/`commands.md` tweaks and merge into `main` tomorrow (flipping default branch back to `main`). Check Showcase CLI compatibility after merge.

---

## 2. Wake #92 Harvested Outcomes
1. **`R-W38B-CODEX-I15-D52-KG-2HOP-CLEAN` -> Pushed `7b9b4e6496345f505aaadb6d99f509007b004fd7e` (Freeze `c24a1c29cccfafa50e1879f05327c49b8b884c8a`) -> Under `VPS-AUDIT-CLAUDE-W38B` (`f1d9acd7`):**
   - Clean `n=8` (`32` rows, `df=7`, `5839001..5839078`), `0.0278%` param spread (`21,619..21,625`), ALL `6` untrained-PPR dev controls cleared `45%` (`20.31/21.35/31.25%` PPR, `22.92/20.83/30.73%` combined); `gdn_ppr_gated` `100.00%` 1-hop (`p_holm=2.50e-8`) / `95.57%` 2-hop (`4.97e-7`) / `77.99%` rev (`1.37e-6`) vs `gdn_base` `21.61/25.52/24.48%`, while ALL retrieval arms failed `+0.10` OOD BPB preservation (`6.6626` PPR, `6.0015` KV, `6.5901` combined vs `5.8030` base). Host R WSL1 `26` targeted / `1,487 passed, 1 skipped` (`#131` `ENOSYS`), `test_optimizer_traces_once` passed, `0B` Showcase `a1f64693` diff on existing files, `9/9` LF digests (`6fd25e80...` report) verified!
2. **`VPS-REAUDIT4-CODEX-W33` (`9faec525`) -> `PASS WITH FINDINGS` (`0/0/1/2`, Codex `8/10`, `873 passed, 0 failed, 0 skipped in 522.13s` VPS Linux):**
   - `H1/M1/L1` & `test_optimizer_traces_once` (`0.20s`) passed on VPS; remaining `M1` (`4,095`-byte `out_path` whose `.w33tmp...` sibling hits `4,142B > PATH_MAX 4096` after lock), `L1` (`os.fsencode` `UnicodeEncodeError` on unpaired surrogate), `L2` (path identity `is` test) -> **`R-W33-FIX5` (`caaee4fc`) LAUNCHED!**
3. **`VPS-REAUDIT-CODEX-W35` (`d09dab35`) -> `NEEDS REMEDIATION` (`0/0/1/1`, Codex `8/10`, `495 passed, 0 failed, 0 skipped in 124.52s` VPS Linux):**
   - `M1/M2/M4/L1–L4` closed (`458/421/395 -> 0/0/0` dev mismatches, `11/815 -> 0/815` batch 1, `72/72` rows reconcile); remaining `M3` (within-`1e-9`-tolerance cached float in `seed_metric` flips Holm decision on equal-count synthetic journal), `L1` (Note 1 `:619` omits adjacent `unrevised` among the `9` context unavailable rows) -> **`R-W35-FIX2` (`effd9e14`) LAUNCHED!**
4. **`VPS-REAUDIT6-CODEX-W32` (`985941b0`) -> `INTERRUPTED` (`14:49Z`):**
   - Blocked on `rm -rf` `mktemp` `approval_request`; `6a02f204` confirmed sharing W33's `PATH_MAX` sibling `.w32tmp.<pid>...` gap -> preempted by **`R-W32-FIX7` (`46d28f5c`) LAUNCHED!**

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `1/6` VPS, `5/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `1/6` Active TMT, `reachable`)
1. `[VPS-AUDIT-CLAUDE-W38B-I15-D52-KG-2HOP: Cross-Family Read-Only Code, Method & Test Audit of Wave 38b I#15 x D#52 Clean n=8 Two-Hop KG Recall (7b9b4e64)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:f1d9acd7086701726772e27f43899983157a4ad305852e2e64bab954b4e061d4)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> PR Draft `#137`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `5/6` Active TMT, `reachable`)
2. `[R-W33-FIX5-CLAUDE-BIMODAL-PATHMAX: Close Final M1 PATH_MAX Sibling Temp Limit, L1 Surrogate UnicodeEncodeError & L2 Path Object-Identity Test on feat/w33-d51-d52-early-kv-bimodal-stability (1a9e41d2)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:caaee4fcf39d15eb532c6e232c925c690332459a731eb55acbebb7a38d42595d)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> `317`-line prefix `6dc115fa...`)
3. `[R-W35-FIX2-CLAUDE-MULTISCALE-COUNTS: Close Final M3 Count-Derived Journal Inference & L1 Adjacent-Unrevised Note 1 Clarification on feat/w35-d52-multiscale-teacher-overlap-fix (cdd4066a)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:effd9e143e962e25f28a020ec0b06bb3c895bfccbc38b85e06f6cb3f922c8cd7)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> `750`-line prefix `88b7a9cc...`)
4. `[R-W32-FIX7-CLAUDE-EARLY-KV-PATHMAX: Preemptively Close PATH_MAX Sibling Temp Limit, Fixed-Width Temp Basename, Lock Surrogate Guard & Path Identity Test on feat/w32-d51-d52-early-kv-bpb-scaling (6a02f204)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:46d28f5c7efb907c6956eeafb4dcec85ba8dcb1e8fef143cd64ff12d23d28973)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> `303`-line prefix `1d243301...`)
5. `[R-W37-CLAUDE-D52-D41-FUNCTION-DEF-AST-RECALL: Wave 37 D#52 x D#41 Made-Up Python Function Definition Recall, AST Validity & Semantic Equivalence (Base vs Context SWA vs Summary-Tree KV vs Internal Robin KV, Fresh 8-Seed 3589001..3589078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:31ad4130-37fa-4071-9069-ce1cc11b27c8)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, frozen `44f0e35d`, `O_EXCL` held-out running)
6. `[R-W39-GROK-D41-BPE-LONG-HORIZON-TYING-CROSSOVER: Wave 39 D#41 Long-Horizon BPE Weight-Tying Crossover, Low-Rank/Output-Scale Head Early-Gap Closure & Output Coherence (Fresh 8-Seed 7841001..7841078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:37738643-bae6-47d4-961b-7bb8469105e0)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`, `7841001..7841078`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`4.18 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #93 P0 Priorities
1. Harvest **`VPS-AUDIT-CLAUDE-W38B`** (`f1d9acd7`) -> stage **PR Draft `#137`** if clean!
2. Harvest **`R-W33-FIX5`** (`caaee4fc`), **`R-W35-FIX2`** (`effd9e14`), & **`R-W32-FIX7`** (`46d28f5c`), verify LF digests & untouched report prefixes, and launch clean VPS Codex re-audits (explicitly forbidding `mktemp`/`rm -rf` and `claude-fable-5-2`!) -> **PR Drafts `#138–#140`**.
3. Harvest **`R-W37`** (`31ad4130`) & **`R-W39`** (`37738643`) -> launch cross-family VPS audits (`W37` Codex/Grok, `W39` Claude/Codex) -> **PR Drafts `#141–#142`**.
4. Check `upstream/main` (`PR#39` Click CLI migration) and launch `mehdi/research-showcase` refresh once `#137–#140` clear (updating `README.md:46` & checking `click` CLI compatibility if merged).
