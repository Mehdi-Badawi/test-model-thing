# TMT Multi-Machine Swarm Handoff — Wake #91 (`2026-12-03 08:04 CST` / `2026-12-03T14:04Z`) -> Wake #92

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Launch Host R workers sequentially (one at a time). Note: Host R WSL1 `mlx_cpu 0.32.5` began failing unrelated `test/model/test_model.py::test_optimizer_traces_once` (`assert 20 <= 2`) independently of W32/W33; VPS Linux CPU tests W32 (`799`) and W33 (`873`) cleanly (`0` failed).
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`. No GitHub HTTPS push creds on VPS (strictly read-only audits). **Always use strictly neutral software-engineering/data-integrity terminology in Codex audit prompts**.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `cursor/grok-4.7`: `options: [{ id: "reasoning_effort", value: "medium" }]`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T13:58Z`) — **`3` New External Updates!**
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **New Partner Replies (`D#41` & `PR#39`, strictly read-only — NEVER auto-post):**
  1. `D#41` (`reyvvon`, `2026-12-03T13:25:59Z`): updated `tmt0` so blocks (not embeddings) dominate params in BPE mode, and reported on BPE weight tying: *"+0.105 at 2k, +0.086 at 4k, and it slowly overtook the other model"* — asking whether our low-rank/output-scale head closes that early BPB gap -> **directly translated into Wave 39 (`R-W39-GROK-D41`)!**
  2. `D#41` (`jrz97619761`, `2026-12-03T13:53:33Z`): *"interesting! why specifically did you choose sliding window attention @Mehdi-Badawi? I'll ask about the other parts later I'm really tired lol"* -> **Owner-Review Draft Reply Guide (post ONLY if Mehdi explicitly approves):**
     * *Concise answer for `jrz97619761`:* SWA gave a strictly bounded, constant-RAM local attention window (`O(W)` per step, matching TMT's edge/minimal-compute target rather than quadratic full attention), handling short-range syntax & local pattern matching while keeping long-span factual lookup isolated to the small salience-gated KV slots (`2.19 KB` fixed state) so `tmt0`/GDN don't have to allocate capacity for exact verbatim spans. Let him know whenever he's rested we also have clean results on `D#51`/`D#52`/`D#47`/`D#49`!
  3. `PR#39` (`jrz97619761`, `2026-12-03T13:48:36Z`, replying to `reyvvon` `13:27:12Z`): bundling CLI `click` migration (`click` replacing `argparse`) + `AGENTS.md`/`commands.md` updates, planning to merge into `main` tomorrow and switch the default branch back to `main` -> **Watch for Showcase W33 CLI compatibility test once `PR#39` merges to `main`!**

---

## 2. Wake #91 Harvested Outcomes (`3` Pushed Remediations on `origin/*`)
1. **`W32 D#51 × D#52` Early-KV BPB Scaling (`R-W32-FIX6` -> `6a02f204`) -> Under `VPS-REAUDIT6-CODEX-W32` (`985941b0`):**
   - Closed `M1` (short fixed `.w32tmp...` sibling temp name, full-prefix `os.lstat`, single `_plain_out_path`, `<= 255`-byte component validation) & `L1` (identity container checks), `+5` tests (`65` W32 passed; WSL1 `798 passed, 1 unrelated test_optimizer_traces_once`; `0B` prereg & W31 diff vs `fdbeb56d`; `114/114` orig table lines; `5/5` LF digests verified).
2. **`W33 D#51 × D#52` Bimodal Stability (`R-W33-FIX4` -> `1a9e41d2`) -> Under `VPS-REAUDIT4-CODEX-W33` (`9faec525`):**
   - Closed `H1` (full-prefix `os.lstat` + `<= 255`-byte component validation + short temp name), `M1` (single `Path` conversion + identity container checks), & `L1` (direct `ELOOP` test), `+8` tests (`119` W33 passed; WSL1 `872 passed, 1 unrelated test_optimizer_traces_once` confirmed identical on pristine `27e9c42c`; `0B` prereg & W31/32 diff vs `5106d762`; `120/120` orig table lines & `292` pre-Note-4 lines intact; `6/6` LF digests verified).
3. **`W35 D#52` Multi-Scale Teacher & Overlap-Resistant KV (`R-W35-FIX` -> `cdd4066a`) -> Under `VPS-REAUDIT-CODEX-W35` (`d09dab35`):**
   - Closed ALL `4 Med / 4 Low` (`M1` equal-span mean vs pooled reconciliation from `30cc4b96...` journal: `0/72` Holm changes; `M2` `valid & (slot > 0)` before `exact_match`: `0/0/0` dev mismatches; `M3` `15` journal corruption tests; `M4` exclusive `os.link` publisher; `L1–L4`), **`62` W35 / `495 passed, 0 failed, 0 skipped`** WSL1, `0B` prereg & W34-base diff, `60,003B` prefix intact, `6/6` digests verified.

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `3/6` VPS, `3/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `3/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT6-CODEX-W32-D51-D52-EARLY-KV-BPB: Sixth Read-Only Code & Test Review of Wave 32 Early-KV BPB Scaling (6a02f204)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:985941b0-d428-4d14-8b90-abf8825e7cdd)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#137`)
2. `[VPS-REAUDIT4-CODEX-W33-D51-D52-BIMODAL-STABILITY: Fourth Read-Only Code & Test Review of Wave 33 Bimodal Stability (1a9e41d2)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:9faec525-8180-4e98-aa9c-c5fe2d77db16)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#138`)
3. `[VPS-REAUDIT-CODEX-W35-D52-MULTISCALE-TEACHER-FIX: Second Read-Only Code, Method & Test Review of Wave 35 Remediation (cdd4066a)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d09dab35-9041-41db-88d7-b160f94b815e)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#139`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `3/6` Active TMT, `reachable`)
4. `[R-W37-CLAUDE-D52-D41-FUNCTION-DEF-AST-RECALL: Wave 37 D#52 x D#41 Made-Up Python Function Definition Recall, AST Validity & Semantic Equivalence (Base vs Context SWA vs Summary-Tree KV vs Internal Robin KV, Fresh 8-Seed 3589001..3589078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:31ad4130-37fa-4071-9069-ce1cc11b27c8)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, frozen `44f0e35d`, held-out running `3589001..3589078`)
5. `[R-W38B-CODEX-I15-D52-KG-2HOP-CLEAN: Wave 38b I#15 x D#52 Clean n=8 Two-Hop KG Recall, Learned-PPR Untrained-Ablation & OOD Prose Preservation (Fresh Seeds 5839001..5839078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:44884b7a-4cb8-42f0-98b7-67fed6b2716a)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, additive over `a1f64693`, `5839001..5839078`)
6. `[R-W39-GROK-D41-BPE-LONG-HORIZON-TYING-CROSSOVER: Wave 39 D#41 Long-Horizon BPE Weight-Tying Crossover, Low-Rank/Output-Scale Head Early-Gap Closure & Output Coherence (Fresh 8-Seed 7841001..7841078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:37738643-bae6-47d4-961b-7bb8469105e0)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`, additive over `a1f64693`, `7841001..7841078`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`3.98 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #92 P0 Priorities
1. Harvest **`VPS-REAUDIT6-W32`** (`985941b0`), **`VPS-REAUDIT4-W33`** (`9faec525`), & **`VPS-REAUDIT-W35`** (`d09dab35`) -> stage **PR Drafts `#137`, `#138`, & `#139`**!
2. Harvest **`R-W37`** (`31ad4130`), **`R-W38B`** (`44884b7a`), & **`R-W39`** (`37738643`) -> launch cross-family VPS audits (`VPS-AUDIT-CODEX-W37`, `VPS-AUDIT-CLAUDE-W38B`, `VPS-AUDIT-CLAUDE-W39` / `CODEX-W39`) -> **PR Drafts `#140–#142`**.
3. Check `upstream/main` (`PR#39` Click CLI migration planned by `jrz97619761` tomorrow) and, once `#137–#139` clear, launch **`mehdi/research-showcase`** refresh folding `#135–#139` and updating `README.md:46` (`35 topics`/`965 tests`) while checking `click` CLI compatibility if `PR#39` has merged (strictly read-only vs `upstream`).
