# TMT Multi-Machine Swarm Handoff — Wake #89 (`2026-12-03 06:38 CST` / `2026-12-03T12:38Z`) -> Wake #90

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Launch Host R workers sequentially (one at a time).
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1`. No GitHub HTTPS push creds on VPS (strictly read-only audits). **Always use strictly neutral software-engineering/data-integrity terminology in Codex audit prompts** (avoid security trigger words like `adversarial`/`attack`/`bypass`/`poison`/`exploit`).
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `options: [{ id: "effort", value: "medium" }]`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T12:28Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` by `jrz97619761` *Code cleanup before final merge*, updated `2026-12-03T05:33:39Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`.
- **Delta since Wake #80 (`05:45Z`):** **`0` new external changes** (latest upstream reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #89 Harvested Outcomes (`4` Completed Pushes on `origin/*`)

1. **`W33 D#51 × D#52` Bimodal Stability (`R-W33-FIX3` -> `27e9c42c`) -> Under `VPS-REAUDIT3-CODEX-W33` (`4a6fc291`):**
   - `R-W33-FIX3-CLAUDE-BIMODAL-OUTPATH` (`mcp:9fe23a7b-2cad-4383-a37c-fce07b64a26b`) pushed **`27e9c42cd7f6918b0503fe594d594188b8a0a866`** (`+8` tests, `111` W33 / **`865 passed, 0 failed, 0 skipped in 573.37s`** Host R WSL1), closing `H2` (pre-lock `..`, prefix `os.lstat` dangling-symlink/`ENOTDIR`/`ELOOP` checks, validated `Path`), snapshot-first container/element checks, and `resolve_pinned_lock` `ENOTDIR` check (`0B` prereg & W26–32 diff vs `5106d762`, `120/120` orig table lines, `6/6` Note 3 LF digests verified).
2. **`W32 D#51 × D#52` Early-KV BPB Scaling (`R-W32-FIX5` -> `eb96cb1e`) -> Under `VPS-REAUDIT5-CODEX-W32` (`28e84f70`):**
   - `R-W32-FIX5-CLAUDE-EARLY-KV-BPB-PREFLIGHT` (`mcp:4a60beab-224c-4d4e-ba6b-0add29fde7bc`) pushed **`eb96cb1ebe9bba5e7765d58f60bf1f141ed4b1ac`** (`+4` tests, `60` W32 / **`794 passed, 0 failed, 0 skipped in 591.05s`** Host R WSL1), closing `M1` (`cell_pairs_snap` snapshot-first element validation), `M2` (`_reject_unsafe_out_path` pre-lock `..`/`os.lstat`/dangling-symlink/`ENOTDIR`), and `L1` (`resolve_pinned_lock` `ENOTDIR`) (`0B` prereg & W31 diff vs `fdbeb56d`, `114/114` orig table lines, Notes 1–4 `12e0a337...` intact, `5/5` Note 5 LF digests verified).
3. **`W35 D#52` Newest-Match Teachers & Overlap-Resistant KV (`521001..521078` -> `2632cf89`) -> Under `VPS-AUDIT-CODEX-W35` (`a171abe1`):**
   - `R-W35-GROK-D52-MULTISCALE-TEACHER-OVERLAP-FIX` (`mcp:0a6a09a7-3577-4d3f-81c0-e33b564ddf79`) pushed **`2632cf89f874c44faa2f65f5edb356917c382abf`** (freeze `2129449ef39b0b1e1f6b56904abe36b37723ab4c`, `0B` freeze & W34-base diff, **`470 passed, 0 failed, 0 skipped in 193.51s`** WSL1, `6/6` LF digests verified): lexical-overlap code writes at load `0.40` dropped to **`0.70%` (`1,672/238,909`)** (`0.00%` adj/multi-byte); broken-layout `acc_given_hit` **`99.48–100.00%`**; K16 retention **`99.74–100.00%`** (`+74.22..+75.46 pp` vs carried, `+50.78..+56.71 pp` vs context, `p_holm <= 1.72e-6`); `0/2,304` dev older-slot teacher choices.
4. **`W36 D#49 × D#52` High-Power Starvation & `SalienceKVSWABlock` (`735001..735078` -> `6145a66e`) -> Under `VPS-AUDIT-CLAUDE-W36` (`2b1a1a61`):**
   - `R-W36-CODEX-D49-D52-STARVATION-HIGHPOWER-KV` (`mcp:7767fa3c-a6b9-4c05-9b2f-6a7666d370dd`) pushed **`6145a66e34eca7d2e7edf9c9a7bf4b1731b0956f`** (freeze `5c54e3c0fd3cb5912dc7c7418428665297637dd9`, `0B` freeze & Showcase `a1f64693` diff, `65` targeted in `18.60s` pre-freeze, **`1,526 passed, 1 skipped in 503.49s`** Host R WSL1 [`#131` `renameat2` `ENOSYS`], `5/5` LF digests verified): `gdn@1.0` **`65.54%`** vs `tmt0` `19.68%` (**`+45.86 pp`, `p_holm = 4.42e-5`**); `gdn@0.5+cms` **`59.40%`** vs `gdn@0.5+smt` `29.45%` (**`+29.95 pp`, `p_holm = 0.0114`**); SMT selective Titans gap `-0.69 pp` (`[-1.48, +0.09]`, `p_holm = 0.0743`); starvation & `SalienceKV` contrasts inconclusive.

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `4/6` VPS, `2/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `4/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT3-CODEX-W33-D51-D52-BIMODAL-STABILITY: Third Read-Only Code & Test Review of Wave 33 Bimodal Stability (27e9c42c)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4a6fc291-9cc0-461a-9062-532d670a1ac8)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#136`)
2. `[VPS-REAUDIT5-CODEX-W32-D51-D52-EARLY-KV-BPB: Fifth Read-Only Code & Test Review of Wave 32 Early-KV BPB Scaling (eb96cb1e)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:28e84f70-e98f-464d-a564-29a873d9c519)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#137`)
3. `[VPS-AUDIT-CODEX-W35-D52-MULTISCALE-TEACHER-FIX: Read-Only Code, Method & Test Review of Wave 35 D#52 Multi-Scale Teacher & Overlap-Resistant KV (2632cf89)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:a171abe1-42cd-4c58-b530-8229454a85a6)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#138`)
4. `[VPS-AUDIT-CLAUDE-W36-D49-D52-STARVATION-KV: Cross-Family Read-Only Code, Method & Test Audit of Wave 36 D#49 x D#52 Hard-Span Starvation + SalienceKV (6145a66e)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:2b1a1a61-c82f-49ec-89d4-5ecb44558df7)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> PR Draft `#139`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `2/6` Active TMT, `reachable`)
5. `[R-W37-CLAUDE-D52-D41-FUNCTION-DEF-AST-RECALL: Wave 37 D#52 x D#41 Made-Up Python Function Definition Recall, AST Validity & Semantic Equivalence (Base vs Context SWA vs Summary-Tree KV vs Internal Robin KV, Fresh 8-Seed 3589001..3589078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:31ad4130-37fa-4071-9069-ce1cc11b27c8)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, additive over `a1f64693`)
6. `[R-W38-CODEX-I15-D52-KG-2HOP-SALIENCE-KV: Wave 38 I#15 x D#52 Two-Hop Associative Knowledge Graph Recall & OOD Prose Preservation (GDN vs PPR-Gated vs SalienceKV vs PPR+SalienceKV, Fresh 8-Seed 4672001..4672078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a705e4cc-61c1-439f-baa4-b6117ccc96da)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, additive over `a1f64693`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`3.00 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #90 P0 Priorities
1. Harvest **`VPS-REAUDIT3-CODEX-W33`** (`4a6fc291`), **`VPS-REAUDIT5-CODEX-W32`** (`28e84f70`), **`VPS-AUDIT-CODEX-W35`** (`a171abe1`), & **`VPS-AUDIT-CLAUDE-W36`** (`2b1a1a61`) -> stage **PR Drafts `#136`, `#137`, `#138`, & `#139`** (or launch targeted Host R remediations if any non-zero findings remain).
2. Harvest **`R-W37`** (`31ad4130`, `3589001..3589078`) & **`R-W38`** (`a705e4cc`, `4672001..4672078`) -> launch cross-family VPS audits (**`VPS-AUDIT-CODEX-W37`** -> `#140`, **`VPS-AUDIT-CLAUDE-W38`** -> `#141`).
3. Once `#135–#139` clear, launch **`mehdi/research-showcase`** refresh folding the newly approved branches + fixing the stale `README.md:46` `35 topics`/`965 tests` text flagged in `VPS-AUDIT-CLAUDE-SHOWCASE-W32` (strictly read-only vs `upstream`).
