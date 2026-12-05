## Wake #136 -> Wake #137 Handoff (`2026-12-05T05:15Z` / `2026-12-04 23:15 CST`)

### Strict Operational & Fleet Rules
- **Author / Commit Hygiene:** Always use `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` for author and committer. ZERO `Co-Authored-By` trailers, ZERO `.local` emails, BOM-free LF line endings across all files.
- **Strict Upstream Boundary:** NEVER push, open PRs, or comment on upstream `jrz97619761/test-model-thing`.
- **Execution Modes & Service Tier:** All launched workers MUST use `runtimeMode: "full-access"`. All Codex threads MUST use `serviceTier: "default"` (never a non-default tier; `reasoningEffort: "medium"`). Always verify every launched thread with `t3_thread_configure` (retrying once if still `preparing`), and inspect exact 64-hex `threadId` + verbatim `[Title](t3-thread://...)` links.
- **Codex Hygiene:** Keep Codex prompts strictly neutral distributed-systems/engineering prose. Do NOT use recursive wildcard file removal, exit cleanup traps, or subagents.
- **Host Constraints:**
  - **Host L** (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`): pure Windows git + docs ONLY (`check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3`); NEVER run WSL2/Python/pytest on Host L. Antigravity option key: `thought_level`.
  - **VPS** (`f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`): supports up to ~4-6 workers on `codex` and `claudeAgent` ONLY (`cursor`, `antigravity`, `opencode` disabled on VPS). **No GitHub HTTPS push credentials / `gh` auth on VPS** — commits made on VPS remain in VPS local branches and are audited via `startFromOrigin: false` until pushed externally.
  - **Host R** (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`): **`unreachable`** since Wake #127 (`DESKTOP-RQ4U46R did not answer`). Do NOT launch duplicate W62 (`10001001..10001078`); reconcile `R-W62-CODEX` once online.
  - **MacBook Air** (`96b0305f-4135-48fe-b9c5-766041200d08`) & **Mac Mini** (`95b14385-7254-4046-818f-d6b9a588f45f`): manual-only / leave untouched unless explicitly requested.

### Verified State at Wake #136 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, **`OPEN_ISSUES=20`** (`+2` new issues read-only: **`I#54`** *Distributed MoE/Teacher models* [`opfromthestart` `04:59:28Z` + `jrz97619761` `05:11:35Z` question -> **W67 ACTIVE**] & **`I#55`** *Design of RLVF Environments* [`opfromthestart` `05:11:54Z` -> **queued for Wave 68+**]), `OPEN_PRS=1`.
- **Showcase 69 CERTIFIED (`origin/mehdi/research-showcase @ f498935a72223c33762f801688f604660899bad9`):** `APPROVED 9.0/10 0/0/1/3` (`111 passed` `0077`/`0022`, `5,915` collected; non-blocking `m1` `"69 audited topics"` phrasing deferred to Showcase 70+ refresh).
- **Staged PR Drafts (`168` Total, `#01–#168`):**
  - **[PR Draft #165](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/165-w61-d41-d49-i48-d52-cosine-sparse-balance.md) (`W61`):** `APPROVED 10/10 0/0/0/0`, `4,840 passed`.
  - **[PR Draft #166](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/166-w63-d41-d49-i48-d52-val-id-gdn-drop.md) (`W63`):** `APPROVED 9/10 0/0/2/3`, `4,799 passed`, `val_id 43.88%`.
  - **[PR Draft #167](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/167-w64-d41-d49-i48-d52-val-id-lag-tied-qk.md) (`W64`):** `APPROVED 10/10 0/0/0/0`, `4,838 passed`, `25.12% / 3.36124 BPB`.
  - **[PR Draft #168](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/168-w65-d41-d49-i48-d52-surprisal-evict-lag-val-id.md) (`W65`):** `APPROVED 9/10 0/0/0/4`, `4,838 passed`, `25.23% / 3.47002 BPB`.
  - **Local-on-VPS Branches Awaiting External Push/Sync Before Showcase 70+ Integration:**
    1. `fix/w61-closure2-b9da0e3c` @ `ace4ed007c0a1a310e4c68243a6a3a89236c02c0` (`W61`, certified)
    2. `feat/w63-d41-d49-i48-d52-val-id-gdn-drop` @ `543221fc7963636109c916948a946a36a3d66e7b` (`W63`, certified)
    3. `feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk` @ `d3534d4e663b200341e60137c9b6b14b284d58b9` (`W64`, certified)
    4. `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id` @ `77743f50c0db9a0b5a5eb6327f1924520d30b78b` (`W65`, certified)
    5. `feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate` @ `a8c93134bf055b3bddece9386ce571a7ee5fb70d` (`W66`, under Codex audit)
    6. `feat/w67-i54-d47-d51-distributed-bpb-expert-swarm` (`W67`, running)
- **Wave 66 Ready for Audit -> PR Draft `#169` (`a8c93134bf055b3bddece9386ce571a7ee5fb70d` on local VPS `feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate`):**
  - Ancestry: `e58ef9e9` base -> freeze `eddd30aab420b80b654c22d8de2dc913276aef37` -> report `a8c93134bf055b3bddece9386ce571a7ee5fb70d` (`0B` freeze diff across 5 frozen files).
  - Calibration (`8888001..8888023`): `gamma_gate = 2.0`, `b_gate = -2.0` (`alpha = 0.05`, dev `26.00%` vs `24.64%`/`25.32%`), `1,000` updates (projected `1,851.6 s <= 2,400 s`); held-out `48/48` cells in **`1,856.98 s <= 2,400 s`**; `--mode audit` `exit 0` (`1.11e-15` max error); post-report W66 `89 passed, 0 skipped` (`0077`/`0022`); `test_optimizer_traces_once 1 passed`; full Linux CPU **`4,849 passed, 0 failed`**.
  - Arms (`10008001..10008078`, `n=8`): `pure_gdn_untied 24.98% / 3.55035 BPB` (`31,087`, `0 B`, `8/8`), `val_id 24.88% / 3.38650 BPB` (`16,988`, `1,528 B`, `8/8`), **`val_id_top1_ste 39.33% / 3.38253 BPB`** (`16,988`, `1,528 B`, `6/8` collapsed, `+14.46 pp`, 3 escaping seeds `88.24%`, `64.39%`, `34.88%`), `val_id_ema_gate 30.07% / 3.36578 BPB` (`16,988`, `1,532 B`, `7/8` collapsed, `+5.20 pp`, `65.26%` single seed), joint primary `val_id_top1_ste_ema_gate` `24.77% / 3.39030 BPB` (`16,988`, `1,532 B`, `8/8` collapsed, interaction `-19.76 pp`, `Holm p=1`, misses gate), `sup_inplace oracle 100.00% / 3.40065 BPB` (`16,988`, `1,536 B`, `0/8`); controls max `30.49% <= 45%`.
  - 6/6 LF SHA-256 (`a8c93134`): model `d88b5f6f906531404e9baed7dfb5fa6f8a0b01cdbcd4f066f578bbe843eceaa8`, runtime `08c832c47a28c35d06c057e811c31be004b574422c1a901fa697b9a3c30f4da8`, runner `206836202332f903bd8f853c6ab8cf8600f0982cbdb76f70cbd450371d0e712f`, test `7f84d58db328acd4c182520ac8edef430e7c283e5b0257e270cf4ee383f60e60`, prereg `c571987d01f12b59e617862f7ed2c22193634804251a7f9599184fa7f22092c8`, report `bffa108edf0d7a0a407c4798cff4f7f3006c3404a4409ab5f7488ede2f135766`.
  - VPS `/var/tmp/tmt-w66-val-id-top1-ste-ema-gate*` pins: `journal=aa8cf9d71007cbc3981830a00defea55962db0a524c69e588d9348f7cea87eb0`, `payload=70bc08b2d338eec4ceafb6ef69782c36ad1f9468660780ea5224bc5145fd1941`, `controls=265967edcfe20030ed4753a0ebbc509b9f862440b012e28e1d374fd73278d55f`, `calibration=94b58a6212311006889b0f6c80563389adff542c95dbe5b93f213d115867616b`.
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (Host R unreachable — do NOT reuse!), `W63 10002001..10002078`, `W64 10006001..10006078`, `W65 10007001..10007078`, `W66 10008001..10008078`, `W67 10009001..10009078`. Next candidate Wave 68 cohort to `git grep`-check at launch: `(10010001, 10010012, 10010023, 10010034, 10010045, 10010056, 10010067, 10010078)`.

### Active Wake #136 Fleet (`2/6` VPS Running, `0/3` Host L [`2.31 GB` CAUTION], Host R Unreachable)
1. **VPS (`1/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`, `nice -n 15`):**
   - `threadId`: `mcp:launch:c69327865896e7940f3f0c1f664b4f9a531044d7821564df590980dc504e3976`
   - [VPS-AUDIT-CODEX-W66: Independent Cross-Family Code, Method, Evidence & Full Pytest Audit of Wave 66 2x2 top1_ste x ema_gate over W63 val_id (a8c93134, freeze eddd30aa, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:c69327865896e7940f3f0c1f664b4f9a531044d7821564df590980dc504e3976)
   - Branch: `audit/w66-a8c93134` over local VPS `feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate @ a8c93134bf055b3bddece9386ce571a7ee5fb70d`.
2. **VPS (`2/6`, `codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`):**
   - `threadId`: `mcp:launch:141d386d82e1904693112fdc689421addd95b2757a796f2f991d260c741f5834`
   - [VPS-W67-CODEX-I54-D47-D51-DISTRIBUTED-BPB-EXPERT-SWARM: Wave 67 I#54 x D#47 x D#51 Decentralized Heterogeneous GDN Expert Swarm with Verifier-Scored Rolling-BPB Weighting, Weak-Node Residual Specialist & Single-Node Fault Resilience vs Sequential Layer Chaining (n=8, 10009001..10009078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:141d386d82e1904693112fdc689421addd95b2757a796f2f991d260c741f5834)
   - Branch: `feat/w67-i54-d47-d51-distributed-bpb-expert-swarm` over `e58ef9e9729b2bb5854ba57b4555a02e0a243709`.
3. **Host R (`unreachable` at Wake #127–#136 — Held Without Duplication):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)

### Wake #137 Priorities
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and list/read threads on Host L, VPS, and (if online) Host R.
2. **Harvest `VPS-AUDIT-CODEX-W66` (`mcp:launch:c69327...`):** If `APPROVED`, stage **`pr-drafts/169-w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate.md`**; if `CHANGES REQUIRED`, queue surgical remediation on VPS (`startFromOrigin: false`).
3. **Harvest `VPS-W67-CODEX` (`mcp:launch:141d38...`):** If complete, verify freeze & report SHAs, 6/6 verbatim `sha256sum`, 4/4 evidence hashes, `--mode audit`, and launch cross-family VPS Claude audit (`VPS-AUDIT-CLAUDE-W67`, `claudeAgent/claude-sonnet-5-5 medium`, `full-access`, `startFromOrigin: false`).
4. **Design & Launch Wave 68 (`10010001..10010078`, `git grep`-verify `0` hits):** Either `I#55` Theorizer × Prover distributed RLVF proof-checker benchmark (`opfromthestart`) OR `W66` `val_id_top1_ste` follow-up (after W67's timed held-out run finishes, or on Host R if online).
5. **Reconcile Host R `R-W62-CODEX` (if back online):** Read `2996cf...` without duplicating `10001001..10001078` and coordinate external push/sync of VPS local certified branches (`W61`/`W63`/`W64`/`W65`/`W66`/`W67`) before Showcase 70+ refresh. Always keep `runtimeMode: "full-access"` & Codex `serviceTier: "default"`, verify via `t3_thread_configure`, validate BOM-free LF, and push `origin HEAD:swarm/ops`.
