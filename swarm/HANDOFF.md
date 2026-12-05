## Wake #133 -> Wake #134 Handoff (`2026-12-05T03:00Z` / `2026-12-04 21:00 CST`)

### Strict Operational & Fleet Rules
- **Author / Commit Hygiene:** Always use `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` for author and committer. ZERO `Co-Authored-By` trailers, ZERO `.local` emails, BOM-free LF line endings across all files.
- **Strict Upstream Boundary:** NEVER push, open PRs, or comment on upstream `jrz97619761/test-model-thing`.
- **Execution Modes & Service Tier:** All launched workers MUST use `runtimeMode: "full-access"`. All Codex threads MUST use `serviceTier: "default"` (never a non-default tier; `reasoningEffort: "medium"`). Always verify every launched thread with `t3_thread_configure` (retrying once if still `preparing`), and inspect exact 64-hex `threadId` + verbatim `[Title](t3-thread://...)` links.
- **Codex Hygiene:** Keep Codex prompts strictly neutral engineering/review prose. Do NOT use recursive wildcard file removal, exit cleanup traps, or subagents.
- **Host Constraints:**
  - **Host L** (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`): pure Windows git + docs ONLY (`check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3`); NEVER run WSL2/Python/pytest on Host L. Antigravity option key: `thought_level`.
  - **VPS** (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`): supports up to ~4-6 workers on `codex` and `claudeAgent` ONLY (`cursor`, `antigravity`, `opencode` disabled on VPS). **No GitHub HTTPS push credentials / `gh` auth on VPS** — commits made on VPS remain in VPS local branches and are audited via `startFromOrigin: false` until pushed externally.
  - **Host R** (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`): **`unreachable`** since Wake #127 (`DESKTOP-RQ4U46R did not answer`). Do NOT launch duplicate W62 (`10001001..10001078`); reconcile `R-W62-CODEX` once online.
  - **MacBook Air** (`96b0305f-4135-48fe-b9c5-766041200d08`) & **Mac Mini** (`95b14385-7254-4046-818f-d6b9a588f45f`): manual-only / leave untouched unless explicitly requested.

### Verified State at Wake #133 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`0` new external changes).
- **Showcase 69 CERTIFIED (`origin/mehdi/research-showcase @ f498935a72223c33762f801688f604660899bad9`):** `APPROVED 9.0/10 0/0/1/3` (`111 passed` `0077`/`0022`, `5,915` collected; non-blocking `m1` `"69 audited topics"` phrasing deferred to Showcase 70+ refresh).
- **Staged PR Drafts (`167` Total, `#01–#167`):**
  - **[PR Draft #165](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/165-w61-d41-d49-i48-d52-cosine-sparse-balance.md) (`W61`):** `APPROVED 10/10 0/0/0/0` (`VPS-REAUDIT2-CODEX-W61`), `4,840 passed, 0 failed, 0 skipped` (`20m 47s`), `80 passed` (`0077`/`0022`), `test_optimizer_traces_once 1 passed`.
  - **[PR Draft #166](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/166-w63-d41-d49-i48-d52-val-id-gdn-drop.md) (`W63`):** `APPROVED 9/10 0/0/2/3` (`VPS-AUDIT-CLAUDE-W63`), `4,799 passed` (`1278.11s`), `val_id 43.88% (+18.826 pp vs w60_ref, 6/8 <40%, 3.37656 BPB)`.
  - **[PR Draft #167](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/167-w64-d41-d49-i48-d52-val-id-lag-tied-qk.md) (`W64`):** `APPROVED 10/10 0/0/0/0` (`VPS-AUDIT-CODEX-W64`), `4,838 passed, 0 failed, 0 skipped` (`20m 27s`), `78 passed` (`0077`/`0022`), `test_optimizer_traces_once 1 passed`, live `--mode audit` `exit 0` (`1.11e-15`), stdlib recompute (`6.11e-15` raw / `2.89e-15` Holm), `controls_sha256 0a42463a...`, real Py3.14 SIGTERM reap `5/5`, `val_id_lag_tied_qk` `25.12% / 3.36124 BPB` (prose bounds PASS, recall gate missed, `+65 B` state confound disclosed).
  - **Local-on-VPS Branches Awaiting External Push/Sync Before Showcase 70+ Integration:**
    1. `fix/w61-closure2-b9da0e3c` @ `ace4ed007c0a1a310e4c68243a6a3a89236c02c0` (`W61`, certified)
    2. `feat/w63-d41-d49-i48-d52-val-id-gdn-drop` @ `543221fc7963636109c916948a946a36a3d66e7b` (`W63`, certified)
    3. `feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk` @ `d3534d4e663b200341e60137c9b6b14b284d58b9` (`W64`, certified)
    4. `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id` @ `ad203d8+` (`W65`, running `34/48` cells)
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (Host R unreachable — do NOT reuse!), `W63 10002001..10002078`, `W64 10006001..10006078`, `W65 10007001..10007078`. **Verified `0`-hit Wave 66 seed cohort ready (`git grep` checked at Wake #132):** `(10008001, 10008012, 10008023, 10008034, 10008045, 10008056, 10008067, 10008078)`.

### Active Wake #133 Fleet (`1/6` VPS Running, `0/3` Host L, Host R Unreachable)
1. **VPS (`1/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:939b1b3e-498d-41aa-bdab-983296204ee7`
   - [VPS-W65-CODEX-D41-D49-I48-D52-SURPRISAL-EVICT-LAG-VAL-ID: Wave 65 D#41 x D#49 x I#48 x D#52 2x2 Factorial Eliminating Soft-KV Distractor Decay via Vectorized Backbone-Surprisal Hard 1-Slot Eviction x Lagged Tied-QK + Val-ID in Real V=1025 BPE + Tied ResHead (n=8, 10007001..10007078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:939b1b3e-498d-41aa-bdab-983296204ee7)
   - Branch: `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id` over `e58ef9e9729b2bb5854ba57b4555a02e0a243709` (freeze `ad203d8`, `34/48` held-out cells completed within `<= 2,400 s` wall cap at Wake #133 close; protected without concurrent VPS load).
2. **Host R (`unreachable` at Wake #127–#133 — Held Without Duplication):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)

### Wake #134 Priorities
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and list/read threads on Host L, VPS, and (if online) Host R.
2. **Harvest `VPS-W65-CODEX` (`mcp:939b1b3e-...`):** Verify freeze `ad203d8` & report SHA, 6/6 verbatim `sha256sum`, 4/4 evidence hashes, `--mode audit`, full Linux CPU pytest, and launch cross-family VPS Claude audit (`VPS-AUDIT-CLAUDE-W65`, `claudeAgent/claude-sonnet-5-5 medium`, `full-access`, `startFromOrigin: false`).
3. **Design & Launch Wave 66 (`(10008001, 10008012, 10008023, 10008034, 10008045, 10008056, 10008067, 10008078)`, verified `0` hits):** Build directly on W65's `surprisal_evict × lag_qk_val_id` empirical results and `DISCUSSIONS.md` (either VPS after W65's timed held-out run finishes, or Host R if back online).
4. **Reconcile Host R `R-W62-CODEX` (if back online):** Read `2996cf...` without duplicating `10001001..10001078` and coordinate external push/sync of VPS local certified branches (`W61`/`W63`/`W64`/`W65`) before Showcase 70+ refresh. Always keep `runtimeMode: "full-access"` & Codex `serviceTier: "default"`, verify via `t3_thread_configure`, validate BOM-free LF, and push `origin HEAD:swarm/ops`.
