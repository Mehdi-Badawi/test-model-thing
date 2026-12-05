## Wake #132 -> Wake #133 Handoff (`2026-12-05T02:13Z` / `2026-12-04 20:13 CST`)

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

### Verified State at Wake #132 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`0` new external changes).
- **Showcase 69 CERTIFIED (`origin/mehdi/research-showcase @ f498935a72223c33762f801688f604660899bad9`):** `APPROVED 9.0/10 0/0/1/3` (`111 passed` `0077`/`0022`, `5,915` collected; non-blocking `m1` `"69 audited topics"` phrasing deferred to Showcase 70+ refresh).
- **Staged PR Drafts (`166` Total, `#01–#166`):**
  - **[PR Draft #165](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/165-w61-d41-d49-i48-d52-cosine-sparse-balance.md) (`W61`):** `APPROVED 10/10 0/0/0/0` (`VPS-REAUDIT2-CODEX-W61`), `4,840 passed, 0 failed, 0 skipped` (`20m 47s`), `80 passed` (`0077`/`0022`), `test_optimizer_traces_once 1 passed`.
  - **[PR Draft #166](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/166-w63-d41-d49-i48-d52-val-id-gdn-drop.md) (`W63`):** `APPROVED 9/10 0/0/2/3` (`VPS-AUDIT-CLAUDE-W63`), `4,799 passed` (`1278.11s`), `val_id 43.88% (+18.826 pp vs w60_ref, 6/8 <40%, 3.37656 BPB)`.
  - **Local-on-VPS Branches Awaiting External Push/Sync Before Showcase 70+ Integration:**
    1. `fix/w61-closure2-b9da0e3c` @ `ace4ed007c0a1a310e4c68243a6a3a89236c02c0` (`W61`, certified)
    2. `feat/w63-d41-d49-i48-d52-val-id-gdn-drop` @ `543221fc7963636109c916948a946a36a3d66e7b` (`W63`, certified)
    3. `feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk` @ `d3534d4e663b200341e60137c9b6b14b284d58b9` (`W64`, under Codex audit)
- **Wave 64 Ready for Audit -> PR Draft `#167` (`d3534d4e663b200341e60137c9b6b14b284d58b9` on local VPS `feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk`):**
  - Ancestry: `e58ef9e9` base -> `af689758510c10375eb2aebeffb739212b059f72` freeze -> `d3534d4e663b200341e60137c9b6b14b284d58b9` report (`0B` freeze diff).
  - Calibration (`8888001..8888023`): `1,000` upd, `qk_scale = 4.0`; held-out `48/48` cells in `1,947.4 s <= 2,400 s` (proj `1,875.7 s`); `--mode audit` `exit 0` (max Holm err `1.11e-15`), `78 passed` (`0077`/`0022`), `test_optimizer_traces_once 1 passed`, **`4,838 passed in 18:30`**.
  - Arms (`10006001..10006078`, `n=8`): `pure_gdn_untied 25.32% / 3.58838 BPB` (`31,087`, `0B`, `8/8`), `w60_ref 25.12% / 3.38037 BPB` (`16,988`, `1,528B`, `8/8`), `val_id 27.24% / 3.40502 BPB` (`16,988`, `1,528B`, `7/8`), `lag_tied_qk 25.38% / 3.38374 BPB` (`16,988`, `1,593B`, `8/8`), `val_id_lag_tied_qk` (primary) **`25.12% / 3.36124 BPB`** (`16,988`, `1,593B`, `8/8`, misses recall gate, passes both prose bounds `+0.0247` vs `w60_ref` & `-0.197` vs pure; `+65B` state confound disclosed), `sup_inplace 100.00% / 3.43666 BPB` (`16,988`, `1,536B`, `0/8`); controls max `34.34% <= 45%`.
  - 6/6 LF SHA-256 (`d3534d4e`): model `0da861743b31d7d4cd49165d31348d981d12d9d7694c87d67d3ba8304c5e3e6f`, runtime `01b50e4398c6dac80c11d81558b1e9044cc85ed5770f38cbc5cbdf5d41e34fb7`, runner `7f5dca84d896c1d6f32610b602d1a88095cf607717cea7ba6e8d154a7cb2a51e`, test `58feba18a784e84ffea01eb6385a7098002282463cb1582d2a2b0a4e569038d7`, prereg `acd924dfc37167447dbd26fddb979de7b794a6b36122d407fda80e5e3140e6d4`, report `7ee14df1d1c3fa56cd612486d0e0bf95990ba29d449cf7e27d703e8d797a5341`.
  - VPS `/var/tmp` evidence pins: `journal=e84c2212cc16b4916b35e60228c8e24c44b948f2897e7e5833705c7d095f9a25`, `payload=1b92b80a05ce00a49a754867ae0c4d0fd650dfc478512bdc5d23a7ee8af2954e`, `controls=0a42463a6697fd936ff711b6c29fece8d544da2d71ce0c49e208ac706bfc959e`, `calibration=5d95f365c4c13ff95ab37930845d1bca2bb294a1cf404bc7c27ec1eed18d3d21`.
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (Host R unreachable — do NOT reuse!), `W63 10002001..10002078`, `W64 10006001..10006078`, `W65 10007001..10007078`. **Verified `0`-hit Wave 66 seed cohort ready (`git grep` checked at Wake #132):** `(10008001, 10008012, 10008023, 10008034, 10008045, 10008056, 10008067, 10008078)`.

### Active Wake #132 Fleet (`2/6` VPS Running, `0/3` Host L, Host R Unreachable)
1. **VPS (`1/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:d0876575-3614-4cb3-82b1-8ab5bcfc48d4`
   - [VPS-AUDIT-CODEX-W64: Independent Cross-Family Code, Method, Evidence & Full Pytest Audit of Wave 64 2x2 val_id x lag_tied_qk (d3534d4e, freeze af689758, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d0876575-3614-4cb3-82b1-8ab5bcfc48d4)
   - Branch: `audit/w64-d3534d4e` over local VPS `feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk @ d3534d4e663b200341e60137c9b6b14b284d58b9`.
2. **VPS (`2/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:939b1b3e-498d-41aa-bdab-983296204ee7`
   - [VPS-W65-CODEX-D41-D49-I48-D52-SURPRISAL-EVICT-LAG-VAL-ID: Wave 65 D#41 x D#49 x I#48 x D#52 2x2 Factorial Eliminating Soft-KV Distractor Decay via Vectorized Backbone-Surprisal Hard 1-Slot Eviction x Lagged Tied-QK + Val-ID in Real V=1025 BPE + Tied ResHead (n=8, 10007001..10007078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:939b1b3e-498d-41aa-bdab-983296204ee7)
   - Branch: `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id` over `e58ef9e9729b2bb5854ba57b4555a02e0a243709`.
3. **Host R (`unreachable` at Wake #127–#132 — Held Without Duplication):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)

### Wake #133 Priorities
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and list/read threads on Host L, VPS, and (if online) Host R.
2. **Harvest `VPS-AUDIT-CODEX-W64` (`mcp:d0876575-...`):** If `APPROVED (0/0/0/*)`, stage **`pr-drafts/167-w64-d41-d49-i48-d52-val-id-lag-tied-qk.md`**; otherwise queue surgical remediation on VPS (`startFromOrigin: false`).
3. **Harvest `VPS-W65-CODEX` (`mcp:939b1b3e-...`):** If complete, verify freeze & report SHAs, 6/6 verbatim `sha256sum`, 4/4 evidence hashes, `--mode audit`, and launch cross-family VPS Claude audit (`claudeAgent/claude-sonnet-5-5 medium`, `full-access`, `startFromOrigin: false`).
4. **Wave 66 (`10008001..10008078`, verified `0` hits):** Design on VPS (or Host R if online) building on W65's outcome and `DISCUSSIONS.md`.
5. **Reconcile Host R `R-W62-CODEX` (if back online):** Read `2996cf...` without duplicating `10001001..10001078` and plan external push/sync of VPS local branches (`W61`/`W63`/`W64`/`W65`). Always keep `runtimeMode: "full-access"` & Codex `serviceTier: "default"`, verify via `t3_thread_configure`, validate BOM-free LF, and push `origin HEAD:swarm/ops`.
