## Wake #135 -> Wake #136 Handoff (`2026-12-05T04:30Z` / `2026-12-04 22:30 CST`)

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

### Verified State at Wake #135 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`0` new external changes).
- **Showcase 69 CERTIFIED (`origin/mehdi/research-showcase @ f498935a72223c33762f801688f604660899bad9`):** `APPROVED 9.0/10 0/0/1/3` (`111 passed` `0077`/`0022`, `5,915` collected; non-blocking `m1` `"69 audited topics"` phrasing deferred to Showcase 70+ refresh).
- **Staged PR Drafts (`168` Total, `#01–#168`):**
  - **[PR Draft #165](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/165-w61-d41-d49-i48-d52-cosine-sparse-balance.md) (`W61`):** `APPROVED 10/10 0/0/0/0` (`VPS-REAUDIT2-CODEX-W61`), `4,840 passed` (`20m 47s`).
  - **[PR Draft #166](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/166-w63-d41-d49-i48-d52-val-id-gdn-drop.md) (`W63`):** `APPROVED 9/10 0/0/2/3` (`VPS-AUDIT-CLAUDE-W63`), `4,799 passed` (`1278.11s`), `val_id 43.88%`.
  - **[PR Draft #167](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/167-w64-d41-d49-i48-d52-val-id-lag-tied-qk.md) (`W64`):** `APPROVED 10/10 0/0/0/0` (`VPS-AUDIT-CODEX-W64`), `4,838 passed` (`20m 27s`), `val_id_lag_tied_qk` `25.12% / 3.36124 BPB`.
  - **[PR Draft #168](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/168-w65-d41-d49-i48-d52-surprisal-evict-lag-val-id.md) (`W65`):** `APPROVED 9/10 0/0/0/4` (`VPS-AUDIT-CLAUDE-W65`), `4,838 passed` (`19m 07s`), `78 passed` (`0077`/`0022`), live `--mode audit` `exit 0` (`1.11e-15`), stdlib recompute (`1.3e-14` recall / `1.8e-15` prose), `controls_sha256 2c1c3c22...`, `25.23% / 3.47002 BPB`.
  - **Local-on-VPS Branches Awaiting External Push/Sync Before Showcase 70+ Integration:**
    1. `fix/w61-closure2-b9da0e3c` @ `ace4ed007c0a1a310e4c68243a6a3a89236c02c0` (`W61`, certified)
    2. `feat/w63-d41-d49-i48-d52-val-id-gdn-drop` @ `543221fc7963636109c916948a946a36a3d66e7b` (`W63`, certified)
    3. `feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk` @ `d3534d4e663b200341e60137c9b6b14b284d58b9` (`W64`, certified)
    4. `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id` @ `77743f50c0db9a0b5a5eb6327f1924520d30b78b` (`W65`, certified)
    5. `feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate` @ freeze `eddd30aab420b80b654c22d8de2dc913276aef37` (`W66`, `30/48` held-out cells)
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (Host R unreachable — do NOT reuse!), `W63 10002001..10002078`, `W64 10006001..10006078`, `W65 10007001..10007078`, `W66 10008001..10008078`. Next candidate Wave 67 cohort to `git grep`-check at launch: `(10009001, 10009012, 10009023, 10009034, 10009045, 10009056, 10009067, 10009078)`.

### Active Wake #135 Fleet (`1/6` Active Timed VPS Run, `0/3` Host L, Host R Unreachable)
1. **VPS (`1/6`, `claudeAgent/claude-sonnet-5-5`, `effort=medium`, `full-access`):**
   - `threadId`: `mcp:launch:72f5041efd6cc48279874d6aab567b693d838732e5224e23515d3fc0d8c6b5b9`
   - [VPS-W66-CLAUDE-D41-D49-I48-D52-VAL-ID-TOP1-STE-EMA-GATE: Wave 66 D#41 x D#49 x I#48 x D#52 2x2 Factorial Eliminating Soft-KV 1/16 Dilution & Gate Collapse via Straight-Through Top-1 Slot Routing x Causal EMA-Centered Sparse Write Gate over W63 Val-ID in Real V=1025 BPE + Tied ResHead (n=8, 10008001..10008078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:72f5041efd6cc48279874d6aab567b693d838732e5224e23515d3fc0d8c6b5b9)
   - Branch: `feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate` over `e58ef9e9729b2bb5854ba57b4555a02e0a243709` (calibrated `gamma_gate=2.0`, `b_gate=-2.0`, `1,000` updates, projected `1,851.6 s <= 2,400 s`; freeze `eddd30aab420b80b654c22d8de2dc913276aef37`; `30/48` held-out cells completed at `04:28Z`, protected without concurrent VPS load).
   *(Note: `VPS-AUDIT-CLAUDE-W65` `mcp:launch:9451551f...` completed its full audit `APPROVED 9/10` at `04:12Z`; leave its two idle shell `pgrep` watchers untouched.)*
2. **Host R (`unreachable` at Wake #127–#135 — Held Without Duplication):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)

### Wake #136 Priorities
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and list/read threads on Host L, VPS, and (if online) Host R.
2. **Harvest `VPS-W66-CLAUDE` (`mcp:launch:72f504...`):** Verify freeze `eddd30aa` & report SHA, 6/6 verbatim `sha256sum`, 4/4 evidence hashes, `--mode audit`, full Linux CPU pytest, and launch cross-family VPS Codex audit (`codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`, `startFromOrigin: false`).
3. **Design & Launch Wave 67 (`(10009001, 10009012, 10009023, 10009034, 10009045, 10009056, 10009067, 10009078)`, `git grep`-verify `0` hits):** Build directly on W66's `top1_ste × ema_gate` empirical results and `DISCUSSIONS.md` (either on VPS once W66's timed held-out run finishes, or on Host R if online).
4. **Reconcile Host R `R-W62-CODEX` (if back online):** Read `2996cf...` without duplicating `10001001..10001078` and coordinate external push/sync of VPS local certified branches (`W61`/`W63`/`W64`/`W65`/`W66`) before Showcase 70+ refresh. Always keep `runtimeMode: "full-access"` & Codex `serviceTier: "default"`, verify via `t3_thread_configure`, validate BOM-free LF, and push `origin HEAD:swarm/ops`.
