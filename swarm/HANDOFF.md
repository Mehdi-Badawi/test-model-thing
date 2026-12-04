## Wake #128 -> Wake #129 Handoff (`2026-12-04T23:12Z` / `2026-12-04 17:12 CST`)

### Strict Operational & Fleet Rules
- **Author / Commit Hygiene:** Always use `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` for author and committer. ZERO `Co-Authored-By` trailers, ZERO `.local` emails, BOM-free LF line endings across all files.
- **Strict Upstream Boundary:** NEVER push, open PRs, or comment on upstream `jrz97619761/test-model-thing`.
- **Execution Modes & Service Tier:** All launched workers MUST use `runtimeMode: "full-access"`. All Codex threads MUST use `serviceTier: "default"` (`reasoningEffort: "medium"`). Always verify every launched thread with `t3_thread_configure` (retrying once if still `preparing`), and inspect exact 64-hex `threadId` + verbatim `[Title](t3-thread://...)` links.
- **Codex Hygiene:** Keep Codex prompts strictly neutral engineering/review prose. Do NOT use recursive wildcard file removal, exit cleanup traps, or subagents.
- **Host Constraints:**
  - **Host L** (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`): pure Windows git + docs ONLY (`check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3`); NEVER run WSL2/Python/pytest on Host L. Antigravity option key: `thought_level`.
  - **VPS** (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`): supports up to ~4-6 workers on `codex` and `claudeAgent` ONLY (`cursor`, `antigravity`, `opencode` disabled on VPS). **No GitHub HTTPS push credentials / `gh` auth on VPS** — commits made on VPS remain in VPS local branches and are audited via `startFromOrigin: false` until pushed externally.
  - **Host R** (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`): **`unreachable`** since Wake #127 (`DESKTOP-RQ4U46R did not answer`). Do NOT launch duplicate W62 (`10001001..10001078`); reconcile `R-W62-CODEX` once online.
  - **MacBook Air** (`96b0305f-4135-48fe-b9c5-766041200d08`): manual-only / leave untouched unless explicitly requested.

### Verified State at Wake #128 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`0` new external changes since Wake #127).
- **Showcase 69 (`origin/mehdi/research-showcase @ f498935a72223c33762f801688f604660899bad9`):**
  - `L-SHOWCASE-69-FIX-DOCS` (`de9143...`) pushed `f498935a` (1 commit ahead of `03a9575c`, exact 2-file closure `README.md +3/-3` & `docs/RESEARCH_OVERVIEW.md +4/-6` for `M1–M4` & `m1`, zero `.py` changes) -> **`VPS-REAUDIT-CLAUDE-SHOWCASE-69TOPICS` ACTIVE**.
- **Wave 61 (`fix/w61-closure-226cebf4` on VPS @ `b9da0e3c25397ba1b264dbf3ec6d28eba77e35cf` — Freeze `e12c7ad1`, Report `226cebf4`):**
  - `VPS-W61-FIX-CLAUDE` (`365cf9...`) closed all audit items in 1 local VPS commit (push blocked solely by missing GitHub credentials on VPS), `0`-byte diff on prereg & model vs `e12c7ad1`, **`72 passed, 0 failed`** (`umask 0077` & `0022`), `test_optimizer_traces_once 1 passed`, full Linux CPU **`4,832 passed, 0 failed` (`18m01s`)** -> **`VPS-REAUDIT-CODEX-W61` ACTIVE** (local VPS `startFromOrigin: false`).
  - Exact 6/6 LF SHA-256 checksums (`b9da0e3c`):
    - `src/tmt/model/w61_cosine_sparse_balance.py`: `ad07d01a1b6e4cb008aa03d7814f40d2dccfe58adf7f1040614841d7b36a1a9f` (`0B` diff vs freeze)
    - `src/tmt/runtime/w61_cosine_sparse_balance.py`: `993501cd5e8756380dd0199fabda3e43b68ec4644137b60e12678e8c445962c8`
    - `scripts/run_w61_cosine_sparse_balance.py`: `b46cf446e4aa51a954ad79e04ae5615bbd55139f1c60deefee3489766f9254a`
    - `test/runtime/test_w61_cosine_sparse_balance.py`: `b959152e00850d0f1c0cbdc6f0693673492f8f877b1eadbca2aa6a56eb430d9f`
    - `docs/w61-d41-d49-i48-d52-cosine-sparse-balance-prereg.md`: `911f2497f5216e2df924132ea0d5e17f5e8c6f7d0fde9597f1e53154e9fd3523` (`0B` diff vs freeze)
    - `docs/w61-d41-d49-i48-d52-cosine-sparse-balance.md`: `a507bc0583ba5711475e59db53b1f09dbab64947efeec5e3156c937dbdb3cf`
  - Host R evidence pins (unchanged): `journal_sha256=2d4b42df...c1bc`, `payload_sha256=9c601e3a...5aab`, `controls_sha256=bfc8419c...4cb8b`, `calibration_sha256=65358d63...39c4`.
- **Staged PR Drafts:** `164` (`#01–#164`, latest `#164 W60` in `C:\Users\15126\test-model-thing-ops\swarm\pr-drafts\`). Next PR draft number once `VPS-REAUDIT-CODEX-W61` approves: **`#165`**.
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (Host R unreachable — do NOT reuse!), `W63 10002001..10002078` (dev `8888001..8888023`). Next fresh Wave 64 cohort (`n=8`): `10003001..10003078` (grep first!).

### Active Wake #128 Fleet (`3/6` VPS Running, `0/3` Host L, Host R Unreachable)
1. **VPS (`1/6`, `claudeAgent/claude-haiku-5-5`, `effort=medium`, `full-access`):**
   - `threadId`: `mcp:launch:c62e8ea90f3b002f61bf76ef98961f20a7b2aff9cd6afea6a4b9aebe0da38df6`
   - [VPS-REAUDIT-CLAUDE-SHOWCASE-69TOPICS: Read-Only Closure Verification of Showcase 69 Docs Fix M1-M4 & m1 (f498935a over 03a9575c, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:c62e8ea90f3b002f61bf76ef98961f20a7b2aff9cd6afea6a4b9aebe0da38df6)
   - Branch: `audit/showcase-69-f498935a` on `origin/mehdi/research-showcase @ f498935a72223c33762f801688f604660899bad9`.
2. **VPS (`2/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:launch:b6c3a59e461627f69b90b7fb5b2241eee33983cf548cf6257dafb2f97565edd8`
   - [VPS-REAUDIT-CODEX-W61: Independent Cross-Family Closure Audit of W61 4-File Remediation (b9da0e3c over 226cebf4, freeze e12c7ad1, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:b6c3a59e461627f69b90b7fb5b2241eee33983cf548cf6257dafb2f97565edd8)
   - Branch: `audit/w61-b9da0e3c` on local VPS `fix/w61-closure-226cebf4 @ b9da0e3c25397ba1b264dbf3ec6d28eba77e35cf`.
3. **VPS (`3/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access` — Resumed with Option 2):**
   - `threadId`: `mcp:launch:d4af6c4c961107cb836bef5f00877c503f9b861d26a9d6c28a6152b45b8c9f28`
   - [VPS-W63-CODEX-D41-D49-I48-D52-VAL-ID-GDN-DROP: Wave 63 D#41 x D#49 x I#48 x D#52 2x2 Factorial Breaking Soft-KV Value-Readout Saddle & Local GDN Starvation via Value-Identity Residual (v=pad(h)+W_v, out=r :D +W_out) x Recall-Only GDN Trunk Dropout in Real V=1025 BPE + Tied ResHead (n=8, 10002001..10002078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:d4af6c4c961107cb836bef5f00877c503f9b861d26a9d6c28a6152b45b8c9f28)
   - Branch: `feat/w63-d41-d49-i48-d52-val-id-gdn-drop` (local on VPS until pushed).
4. **Host R (`unreachable` at Wake #127–#128 — Held Without Duplication):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)

### Wake #129 Playbook
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and list/read threads on Host L, VPS, and (if reconnected) Host R.
2. **Harvest `VPS-REAUDIT-CLAUDE-SHOWCASE-69TOPICS`:** If `APPROVED 0/0/0/*`, certify Showcase 69 (`f498935a`).
3. **Harvest `VPS-REAUDIT-CODEX-W61`:** If `APPROVED 0/0/0/*`, stage `C:\Users\15126\test-model-thing-ops\swarm\pr-drafts\165-w61-d41-d49-i48-d52-cosine-sparse-balance.md` (marking W61 closure `b9da0e3c` local on VPS pending push/sync) and trigger a follow-up note if VPS push credentials are needed or mirror once pushed.
4. **Harvest `VPS-W63-CODEX`:** If complete, collect freeze SHA, report SHA, `6/6` LF SHA-256 digests, evidence hashes, `--mode audit`, and launch cross-family VPS Claude audit (`startFromOrigin: false` reading local `feat/w63-...`).
5. **Reconcile Host R `R-W62-CODEX` (if back online):** Read `2996cf...` without duplicating `10001001..10001078`. Next fresh seed block (`n=8`) if launching W64: `10003001..10003078` (grep first!). Keep `runtimeMode: "full-access"` & Codex `serviceTier: "default"`, verify with `t3_thread_configure`, validate BOM-free LF, and push `origin HEAD:swarm/ops`.
