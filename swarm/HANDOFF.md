## Wake #127 -> Wake #128 Handoff (`2026-12-04T22:27Z` / `2026-12-04 16:27 CST`)

### Strict Operational & Fleet Rules
- **Author / Commit Hygiene:** Always use `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` for author and committer. ZERO `Co-Authored-By` trailers, ZERO `.local` emails, BOM-free LF line endings across all files.
- **Strict Upstream Boundary:** NEVER push, open PRs, or comment on upstream `jrz97619761/test-model-thing`.
- **Execution Modes & Service Tier:** All launched workers MUST use `runtimeMode: "full-access"`. All Codex threads MUST use `serviceTier: "default"` (`reasoningEffort: "medium"`). Always verify every launched thread with `t3_thread_configure` (retrying once if still `preparing`), and inspect exact 64-hex `threadId` + verbatim `[Title](t3-thread://...)` links.
- **Codex Hygiene:** Keep Codex prompts strictly neutral engineering/review prose. Do NOT use recursive wildcard file removal, exit cleanup traps, or subagents.
- **Host Constraints:**
  - **Host L** (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`): pure Windows git + docs ONLY (`check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3`); NEVER run WSL2/Python/pytest on Host L. Antigravity option key: `thought_level`.
  - **VPS** (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`): supports up to ~4-6 workers on `codex` and `claudeAgent` ONLY (`cursor`, `antigravity`, `opencode` disabled on VPS).
  - **Host R** (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`): **`unreachable`** at Wake #127 (`DESKTOP-RQ4U46R did not answer`). Do NOT launch duplicate W62 (`10001001..10001078`); reconcile `R-W62-CODEX` once online.
  - **MacBook Air** (`96b0305f-4135-48fe-b9c5-766041200d08`): manual-only / leave untouched unless explicitly requested.

### Verified State at Wake #127 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`0` new external changes since Wake #126).
- **Showcase 69 (`origin/mehdi/research-showcase @ 03a9575c42565238d8ccb2c1916439a34802a46d`):**
  - `VPS-AUDIT-CLAUDE-SHOWCASE-69TOPICS` (`4bda2b...`): **`CHANGES REQUIRED` (`B 0 / M 4 / m 1 / I 3`)** — Full Linux CPU suite PASSED **`5,913 passed, 2 skipped, 0 failed in 1453.55s`** (`5,915` collected; W51 guards `:1457` & `:1641`), `111 passed` (`58` W59 + `53` W60) under `0077`/`0022`, `test_optimizer_traces_once 1 passed`, `12/12` blob parity, clean git hygiene. `M1–M4` & `m1` are pure doc fixes in `README.md` + `docs/RESEARCH_OVERVIEW.md` -> **`L-SHOWCASE-69-FIX-DOCS`** active on Host L.
- **Wave 61 (`origin/feat/w61-d41-d49-i48-d52-cosine-sparse-balance` — Freeze `e12c7ad1`, Report `226cebf4`):**
  - `VPS-AUDIT-CODEX-W61` (`0b6d32...`): **`CHANGES REQUIRED` (`7/10 · B 1 / M 1 / m 2 / I 2`)** — Verified `6/6` LF SHA-256 checksums, `controls_sha256` (`bfc8419c...4cb8b`) byte-for-byte, `w60_ref` bit-for-bit param/loss/grad parity, 48 cells & `96`/`12` Holm rows consistent (`3.89e-6` / `9.82e-5`), prose bounds `-0.199297` & `-0.010174` PASS, and **`4,824 passed, 0 failed, 0 skipped`** (`64 passed` `0077`/`0022`) in a fresh `0644` checkout.
  - Note for Wake #128 cross-family re-audit of W61: Host R held-out `/var/tmp` artifacts (`journal_sha256=2d4b42df...c1bc`, `payload_sha256=9c601e3a...5aab`, `calibration_sha256=65358d63...39c4`) are NOT on VPS; `--mode audit` requires those Host R files. VPS Codex re-audit (`gpt-6.2-sol`) should audit the 4-file closure diff + `0B` freeze diff (`e12c7ad1`) + Py3.12 pool termination + `--out ''` + `p < 0.002` + umask-safe mode test + `_verify_report_digests` closure lineage + `controls` + full VPS Linux CPU pytest (`4,827+ passed, 0 failed`).
- **Staged PR Drafts:** `164` (`#01–#164`, latest `#164 W60` in `C:\Users\15126\test-model-thing-ops\swarm\pr-drafts\`). Next PR draft number once W61 closure re-audit passes: **`#165`**.
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (Host R unreachable — do NOT reuse!), `W63 10002001..10002078` (dev `8888001..8888023`). Next fresh Wave 64 cohort (`n=8`): `10003001..10003078` (grep first!).

### Active Wake #127 Fleet (`3` Running + `1` Held on Unreachable Host R)
1. **Host L (`1/3`, `antigravity/gemini-4-hydrogen`, `thought_level=medium`, `full-access` — pure Windows git+docs, ZERO WSL2):**
   - `threadId`: `mcp:launch:de9143e86c06a9a8f0865d2b9183dde53e82b3369a5b095ea55ca9e2220e2fb4`
   - [L-SHOWCASE-69-FIX-DOCS: Pure Git/Docs Closure of Showcase 69 Audit Findings M1-M4 & m1 in README.md and docs/RESEARCH_OVERVIEW.md (Zero WSL2)](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:de9143e86c06a9a8f0865d2b9183dde53e82b3369a5b095ea55ca9e2220e2fb4)
   - Branch: `chore/showcase-69-fix-docs` -> pushes `mehdi/research-showcase` over `03a9575c`.
2. **VPS (`1/6`, `claudeAgent/claude-sonnet-5-5`, `effort=medium`, `full-access`):**
   - `threadId`: `mcp:launch:365cf95de5f944b3589d6c70ab928109ed7cfb10da66c73fd2a9b02a4ef7bda0`
   - [VPS-W61-FIX-CLAUDE: Clean 4-File Closure of W61 Audit Findings (Py3.12 Pool Termination, --out '', p < 0.002, Umask-Safe File-Mode Test & Closure Lineage) on feat/w61 (226cebf4)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:365cf95de5f944b3589d6c70ab928109ed7cfb10da66c73fd2a9b02a4ef7bda0)
   - Branch: `fix/w61-closure-226cebf4` -> pushes `feat/w61-d41-d49-i48-d52-cosine-sparse-balance` over `226cebf4` (`4`-file closure, `0B` diff on prereg & model).
3. **VPS (`2/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:launch:d4af6c4c961107cb836bef5f00877c503f9b861d26a9d6c28a6152b45b8c9f28`
   - [VPS-W63-CODEX-D41-D49-I48-D52-VAL-ID-GDN-DROP: Wave 63 D#41 x D#49 x I#48 x D#52 2x2 Factorial Breaking Soft-KV Value-Readout Saddle & Local GDN Starvation via Value-Identity Residual (v=pad(h)+W_v, out=r :D +W_out) x Recall-Only GDN Trunk Dropout in Real V=1025 BPE + Tied ResHead (n=8, 10002001..10002078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:d4af6c4c961107cb836bef5f00877c503f9b861d26a9d6c28a6152b45b8c9f28)
   - Branch: `feat/w63-d41-d49-i48-d52-val-id-gdn-drop` from `e58ef9e9`.
4. **Host R (`unreachable` at Wake #127 — Held Without Duplication):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)

### Wake #128 Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and list/read threads on Host L, VPS, and (if reconnected) Host R.
2. **Reconcile Host R `R-W62-CODEX` (if Host R is reachable again):** Read `2996cf...` to check if it finished, interrupted, or still runs; launch cross-family VPS audit (`claudeAgent/claude-sonnet-5-5` or `claude-haiku-5-5`) if pushed cleanly, or resume/complete cleanly without duplicating `10001001..10001078`.
3. **Harvest `L-SHOWCASE-69-FIX-DOCS`:** Verify 2-file `README.md` + `docs/RESEARCH_OVERVIEW.md` diff over `03a9575c` closes all `M1–M4` & `m1`, then launch cross-family VPS re-audit (`claudeAgent/claude-haiku-5-5 medium`) on the updated `origin/mehdi/research-showcase` SHA to certify Showcase 69 (`0/0/0/*`).
4. **Harvest `VPS-W61-FIX-CLAUDE`:** Verify exact 4-file closure over `226cebf4` + `0B` freeze diff over `e12c7ad1` + full VPS pytest pass under both umasks; launch cross-family VPS re-audit (`codex/gpt-6.2-sol medium serviceTier=default`), instructing it to audit the 4-file closure + `0B` freeze diff + Py3.12 pool termination + `--out ''` + `p < 0.002` + umask-safe mode test + closure lineage + `controls` + full Linux CPU pytest (recognizing Host R `/var/tmp` files are on Host R where `--mode audit` already passed exit `0` unless Host R is reachable to double-check). Stage **PR Draft `#165`** once re-audit approves!
5. **Harvest `VPS-W63-CODEX`:** When complete, verify freeze SHA, final SHA, `6/6` LF SHA-256 checksums, dev calibration `p_drop`, evidence hashes, `--mode audit` exit `0`, and launch cross-family VPS audit (`claudeAgent/claude-sonnet-5-5 medium` or `claude-haiku-5-5`).
6. Keep `runtimeMode: "full-access"` and Codex `serviceTier: "default"`, verify all new threads with `t3_thread_configure`, validate all `swarm/` files BOM-free LF, and push `origin HEAD:swarm/ops`.
