## Wake #126 -> Wake #127 Handoff (`2026-12-04T21:46Z` / `2026-12-04 15:46 CST`)

### Strict Operational & Fleet Rules
- **Author / Commit Hygiene:** Always use `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` for author and committer. ZERO `Co-Authored-By` trailers, ZERO `.local` emails, BOM-free LF line endings across all files.
- **Strict Upstream Boundary:** NEVER push, open PRs, or comment on upstream `jrz97619761/test-model-thing`.
- **Execution Modes & Service Tier:** All launched workers MUST use `runtimeMode: "full-access"`. All Codex threads MUST use `serviceTier: "default"` (`reasoningEffort: "medium"`). Always verify every launched thread with `t3_thread_configure` (retrying once if still `preparing`), and inspect exact 64-hex `threadId` + verbatim `[Title](t3-thread://...)` links.
- **Codex Hygiene:** Keep Codex prompts strictly neutral engineering/review prose. Do NOT use recursive wildcard file removal, exit cleanup traps, or subagents.
- **Host Constraints:**
  - **Host L** (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`): pure Windows git + docs ONLY (run `check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3`); NEVER run WSL2/Python/pytest on Host L.
  - **VPS** (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`): supports up to ~4-6 workers on `codex` and `claudeAgent` ONLY.
  - **Host R** (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`): supports up to ~4-6 parallel workers (`/root/tmt-venv-cpu/bin/python` under WSL1).
  - **MacBook Air** (`96b0305f-4135-48fe-b9c5-766041200d08`): untouched unless explicitly requested.

### Verified State at Wake #126 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`0` new external changes since Wake #125).
- **Showcase Branch (`origin/mehdi/research-showcase`):** `03a9575c42565238d8ccb2c1916439a34802a46d` (`1` commit ahead of Showcase 67 `3f6a1e77`, `14` paths: `README.md +11/-2`, `docs/RESEARCH_OVERVIEW.md +24/-3`, and `12` W59+W60 files with `12/12` blob parity vs `7c192e82` & `787f209a`; Showcase 69 — **auditing on VPS**).
- **Wave 61 (`origin/feat/w61-d41-d49-i48-d52-cosine-sparse-balance` — Pending VPS Audit):**
  - Base `e58ef9e9729b2bb5854ba57b4555a02e0a243709` -> Freeze `e12c7ad1bd74caea7d01f1df471608bd0eacaaf9` -> Report `226cebf4b5831e66569afc8e72b60a5eea151193` (adds ONLY `docs/w61-d41-d49-i48-d52-cosine-sparse-balance.md`).
  - Verified LF SHA-256 checksums (`6/6`):
    - `docs/w61-d41-d49-i48-d52-cosine-sparse-balance-prereg.md`: `911f2497f5216e2df924132ea0d5e17f5e8c6f7d0fde9597f1e53154e9fd3523`
    - `docs/w61-d41-d49-i48-d52-cosine-sparse-balance.md`: `d2a0fe0faf37ec375e2fdc04973518e42188de0ba3e408ad087ebb3a9d5f3bdf`
    - `scripts/run_w61_cosine_sparse_balance.py`: `ff4c56b74a1bf63b0e59cdd6243dd5239cbbe2e7537088683af1bf768c4f3466`
    - `src/tmt/model/w61_cosine_sparse_balance.py`: `ad07d01a1b6e4cb008aa03d7814f40d2dccfe58adf7f1040614841d7b36a1a9f`
    - `src/tmt/runtime/w61_cosine_sparse_balance.py`: `e1dbf0c2a096ed0b1ba8bb65899ca270ea49f78ee1bad66300d67fbdc96078aa`
    - `test/runtime/test_w61_cosine_sparse_balance.py`: `4d76454f6743996d0874ffe1e840bcccc18aae4bdf6758978f0f74dc36592b62`
  - Locked Evidence (`1,200` upd, `b_gate=-3.0`, `lambda_bal=1.0`, caps `64/88/156`, wall `1858.16 s <= 2,400 s`):
    - `journal_sha256`: `2d4b42dfb990f61d20438a31581a1997d856168040a4274399c3004f3600c1bc`
    - `payload_sha256`: `9c601e3acfe2735e38793018262d3f0447f04a600ea4e7e17f16e65ba9225aab`
    - `controls_sha256`: `bfc8419cc18a5ba9dc31a25109d06e3d1b674791e3d6d0286d02beedbf14cb8b`
    - `calibration_sha256`: `65358d6350c98cb9fd67817ffa53ddd9d08ef5c68493b09b669419318db939c4`
  - Metrics & Checks: `pure_gdn_untied 25.05% / 3.6366 BPB`, `w60_ref 24.73% / 3.4356 BPB`, `cosine_read 24.35% / 3.4329 BPB`, `sparse_balance 24.97% / 3.4127 BPB`, `primary 25.25% / 3.3944 BPB` (`8/8 <40%`, fails recall gate, passes 90% prose upper `-0.1993` vs Pure & `-0.0102` vs `w60_ref`), `oracle 100% / 3.4023 BPB`, untrained max `31.82%`, key-blind `24.83%/25.40%/25.40%/27.52%`; `--mode audit` exit 0 (`max Holm err 8.33e-16`), `64 passed` (`0077`/`0022` `unshare -m`), Host R full `4,821 passed, 1 failed` (`test_optimizer_traces_once assert 20 <= 2`). Host R left `/var/tmp/tmt-w61-dev` & `/var/tmp/w61-ns-stage`.
- **Staged PR Drafts:** `164` (`#01–#164`, latest `#164 W60` in `C:\Users\15126\test-model-thing-ops\swarm\pr-drafts\`). Next PR draft number once `VPS-AUDIT-CODEX-W61` approves: **`#165`**.
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (dev `8888001..8888023`). Next fresh Wave 63 cohort (`n=8`): `10002001..10002078` (always grep `SCOREBOARD.md`, `SWARM-BOARD.jsonl`, `DISCUSSIONS.md`, `pr-drafts/` first!).

### Active Wake #126 Fleet (`3` Workers: `2` VPS, `1` Host R, `0` Host L)
1. **VPS (`1/6`, `claudeAgent/claude-haiku-5-5`, `effort=medium`, `full-access`):**
   - `threadId`: `mcp:launch:4bda2b46ff4ab674faf0e75b90178c7332fa928939b5d562992f2f2f847d2a04`
   - [VPS-AUDIT-CLAUDE-SHOWCASE-69TOPICS: Full Independent Audit of Showcase 69 (03a9575c, #163 W59 & #164 W60 Integrated, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4bda2b46ff4ab674faf0e75b90178c7332fa928939b5d562992f2f2f847d2a04)
   - Branch: `audit/showcase-69-03a9575c` on `origin/mehdi/research-showcase @ 03a9575c42565238d8ccb2c1916439a34802a46d`.
2. **VPS (`2/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:launch:0b6d3292af796209aac9301b66a4dc3133c0857829e84397571f2167d56e0855`
   - [VPS-AUDIT-CODEX-W61: Independent Code Review & Numerical Audit of W61 2x2 Cosine+Sparse-Balance (226cebf4, freeze e12c7ad1, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:0b6d3292af796209aac9301b66a4dc3133c0857829e84397571f2167d56e0855)
   - Branch: `audit/w61-226cebf4` on `origin/feat/w61-d41-d49-i48-d52-cosine-sparse-balance @ 226cebf4b5831e66569afc8e72b60a5eea151193`.
3. **Host R (`1/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)
   - Branch: `feat/w62-d41-d49-i48-d52-tied-bigram-induction-soft-kv` from `e58ef9e9729b2bb5854ba57b4555a02e0a243709`.

### Wake #127 Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and read/list threads on VPS, Host R, and Host L.
2. **Harvest `VPS-AUDIT-CLAUDE-SHOWCASE-69TOPICS`:** Check verdict, `12/12` blob parity, Showcase 67 doc note closure accuracy, `0077`/`0022` counts, `test_optimizer_traces_once`, and full Linux CPU pytest pass; if `APPROVED 0/0/0/*`, certify Showcase 69 (`03a9575c`).
3. **Harvest `VPS-AUDIT-CODEX-W61`:** Check verdict, `6/6` LF SHA-256 verification, `--mode audit` hashes + Holm error, `0077`/`0022`, `test_optimizer_traces_once`, and full Linux CPU pytest suite; if `APPROVED 0/0/0/*`, stage `C:\Users\15126\test-model-thing-ops\swarm\pr-drafts\165-w61-d41-d49-i48-d52-cosine-sparse-balance.md` (with BOM-free LF).
4. **Harvest `R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV`:** If complete, verify freeze SHA, final SHA, `6/6` LF SHA-256 checksums, dev calibration `(b_gate, lambda_bal)`, evidence hashes, `--mode audit` exit 0, and launch an independent VPS audit (`claudeAgent/claude-haiku-5-5` or `claudeAgent/claude-sonnet-5-5`, or `codex/gpt-6.2-sol` with `serviceTier: "default"`).
5. **Plan Next Steps:** Depending on W62 recall outcome (`tied_addr` bigram induction breaking the 25% saddle vs untied controls), launch Wave 63 (`10002001..10002078` after grepping clean) and/or Showcase 70 integration on Host L (pure git + docs ONLY if certified PR drafts are ready), keeping `runtimeMode: "full-access"` & `serviceTier: "default"`, validating all edited `swarm/` files BOM-free LF, and pushing `origin HEAD:swarm/ops`.
