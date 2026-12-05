## Wake #134 -> Wake #135 Handoff (`2026-12-05T03:45Z` / `2026-12-04 21:45 CST`)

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

### Verified State at Wake #134 Close
- **Upstream (`jrz97619761/test-model-thing` GraphQL):** `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074`, `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`0` new external changes).
- **Showcase 69 CERTIFIED (`origin/mehdi/research-showcase @ f498935a72223c33762f801688f604660899bad9`):** `APPROVED 9.0/10 0/0/1/3` (`111 passed` `0077`/`0022`, `5,915` collected; non-blocking `m1` `"69 audited topics"` phrasing deferred to Showcase 70+ refresh).
- **Staged PR Drafts (`167` Total, `#01–#167`):**
  - **[PR Draft #165](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/165-w61-d41-d49-i48-d52-cosine-sparse-balance.md) (`W61`):** `APPROVED 10/10 0/0/0/0` (`VPS-REAUDIT2-CODEX-W61`), `4,840 passed` (`20m 47s`).
  - **[PR Draft #166](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/166-w63-d41-d49-i48-d52-val-id-gdn-drop.md) (`W63`):** `APPROVED 9/10 0/0/2/3` (`VPS-AUDIT-CLAUDE-W63`), `4,799 passed` (`1278.11s`), `val_id 43.88%`.
  - **[PR Draft #167](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/167-w64-d41-d49-i48-d52-val-id-lag-tied-qk.md) (`W64`):** `APPROVED 10/10 0/0/0/0` (`VPS-AUDIT-CODEX-W64`), `4,838 passed` (`20m 27s`), `val_id_lag_tied_qk` `25.12% / 3.36124 BPB`.
  - **Local-on-VPS Branches Awaiting External Push/Sync Before Showcase 70+ Integration:**
    1. `fix/w61-closure2-b9da0e3c` @ `ace4ed007c0a1a310e4c68243a6a3a89236c02c0` (`W61`, certified)
    2. `feat/w63-d41-d49-i48-d52-val-id-gdn-drop` @ `543221fc7963636109c916948a946a36a3d66e7b` (`W63`, certified)
    3. `feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk` @ `d3534d4e663b200341e60137c9b6b14b284d58b9` (`W64`, certified)
    4. `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id` @ `77743f50c0db9a0b5a5eb6327f1924520d30b78b` (`W65`, under Claude audit)
    5. `feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate` (`W66`, running)
- **Wave 65 Ready for Audit -> PR Draft `#168` (`77743f50c0db9a0b5a5eb6327f1924520d30b78b` on local VPS `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id`):**
  - Ancestry: `e58ef9e9` base -> freeze `ad203d8367fe256104ea22c27db6123247faadd7` -> report `77743f50c0db9a0b5a5eb6327f1924520d30b78b` (`0B` freeze diff across 5 frozen files).
  - Calibration (`8888001..8888023`): `tau_overwrite = 0.75`, `600` updates (projected `1,770.938 s <= 2,400 s`); held-out `48/48` cells in `1,585.326 s <= 2,400 s`; `--mode audit` `exit 0` (`1.11e-15` max error); pre-freeze W65 `77 passed, 1 skipped` (report-file skip); `test_optimizer_traces_once 1 passed`; full Linux CPU **`4,838 passed in 1,098.77 s`**. Disclosed `9.54e-7` nats float32 sequence-vs-streaming surprise difference & Factor B bare tied query vs contextual write key init note.
  - Arms (`10007001..10007078`, `n=8`): `pure_gdn_untied 24.29% / 3.49567 BPB` (`31,087`, `0 B`, `8/8`), `reshead_soft_kv_s16_w60_ref 24.60% / 3.39477 BPB` (`16,988`, `1,528 B`, `8/8`), `reshead_soft_kv_s16_surprisal_evict 24.96% / 3.43870 BPB` (`16,988`, `1,649 B`, `8/8`), `reshead_soft_kv_s16_lag_qk_val_id 24.88% / 3.38739 BPB` (`16,988`, `1,593 B`, `8/8`), joint primary **`25.23% / 3.47002 BPB`** (`+0.628 pp` vs `w60_ref`, `Holm p=1`, `8/8` collapsed, `16,988`, `1,713 B`), `sup_inplace_s16_reshead 100.00% / 3.41166 BPB` (`16,988`, `1,536 B`, `0/8`); controls max `33.71% <= 45%`.
  - 6/6 LF SHA-256 (`77743f50`): model `ab8cc1db81712bd2ec8820042d724f08783abb8953b9d75874eed12f8d09e5e1`, runtime `b2b3de6f757212ab9e9bb0812ae089896513ae27d35bae42e08e5247bdac1818`, runner `fd9499e41cc63bd39e17b9285e47493f13361b879115d143ccf6e1caebba7490`, test `ba5058802dab5ac639be6898f3f43125c1e7a99097ea7b41081bbfb77cb88989`, prereg `a3ecc3b65f01379dc9815e9d4044dcc25c2140e6ee37ca4c49681bf28523404d`, report `bd3abfe044e4f4d06e371926efe811505e8897650cb75000ce3aba4aede5c284`.
  - VPS `/var/tmp/tmt-w65-surprisal-evict-lag-val-id*` pins: `journal=240c8760eb7ca4c1b4f90669a066c3ffe009a4063503f9c4a10e0131315ae5f8`, `payload=4ff7997a69a2bb660e0040d44fafdaeec93e5ce12469d4adc24f85ae9a47d5e0`, `controls=2c1c3c225a83501853d9eb0765838010fe0d6941022e85a6f352007c12cc3485`, `calibration=777b4631d2b34c8b26fe2f7ace739bc1bb5ab8099877d910ceb39567bd845d32`.
- **Held-Out Seed Cohorts Used Recently:** `W59 9997001..9997078`, `W60 9998001..9998078`, `W61 9999001..9999078`, `W62 10001001..10001078` (Host R unreachable — do NOT reuse!), `W63 10002001..10002078`, `W64 10006001..10006078`, `W65 10007001..10007078`, `W66 10008001..10008078`. Next candidate Wave 67 cohort to `git grep`-check at launch: `(10009001, 10009012, 10009023, 10009034, 10009045, 10009056, 10009067, 10009078)`.

### Active Wake #134 Fleet (`2/6` VPS Running, `0/3` Host L, Host R Unreachable)
1. **VPS (`1/6`, `claudeAgent/claude-sonnet-5-5`, `effort=medium`, `full-access`, `nice -n 15`):**
   - `threadId`: `mcp:launch:9451551f093250a3c878b37ead95c3027f47ab56a177396a23554674eeec0e21`
   - [VPS-AUDIT-CLAUDE-W65: Independent Cross-Family Code, Method, Evidence & Full Pytest Audit of Wave 65 2x2 surprisal_evict x lag_qk_val_id (77743f50, freeze ad203d83, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:9451551f093250a3c878b37ead95c3027f47ab56a177396a23554674eeec0e21)
   - Branch: `audit/w65-77743f50` over local VPS `feat/w65-d41-d49-i48-d52-surprisal-evict-lag-val-id @ 77743f50c0db9a0b5a5eb6327f1924520d30b78b`.
2. **VPS (`2/6`, `claudeAgent/claude-sonnet-5-5`, `effort=medium`, `full-access`):**
   - `threadId`: `mcp:launch:72f5041efd6cc48279874d6aab567b693d838732e5224e23515d3fc0d8c6b5b9`
   - [VPS-W66-CLAUDE-D41-D49-I48-D52-VAL-ID-TOP1-STE-EMA-GATE: Wave 66 D#41 x D#49 x I#48 x D#52 2x2 Factorial Eliminating Soft-KV 1/16 Dilution & Gate Collapse via Straight-Through Top-1 Slot Routing x Causal EMA-Centered Sparse Write Gate over W63 Val-ID in Real V=1025 BPE + Tied ResHead (n=8, 10008001..10008078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:72f5041efd6cc48279874d6aab567b693d838732e5224e23515d3fc0d8c6b5b9)
   - Branch: `feat/w66-d41-d49-i48-d52-val-id-top1-ste-ema-gate` over `e58ef9e9729b2bb5854ba57b4555a02e0a243709`.
3. **Host R (`unreachable` at Wake #127–#134 — Held Without Duplication):**
   - `threadId`: `mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e`
   - [R-W62-CODEX-D41-D49-I48-D52-TIED-BIGRAM-INDUCTION-SOFT-KV: Wave 62 D#41 x D#49 x I#48 x D#52 2x2 Factorial Fixing Soft-KV Write/Read Asymmetry via Tied Bigram Induction Addressing (K=W_prev(older,prev), Q=W_prev(prev,x)) & Sharp Cosine+Sparse Routing in Real V=1025 BPE + Tied ResHead (n=8, 10001001..10001078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2996cf214d3858e0395255570597e4637fec7634ca1e5a535a66c83584ca094e)

### Wake #135 Priorities
1. Read `HANDOFF.md`, `DISCUSSIONS.md`, `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, check `t3_environment_links`, upstream GraphQL (`jrz97619761/test-model-thing`), Host L `check_headroom.ps1`, and list/read threads on Host L, VPS, and (if online) Host R.
2. **Harvest `VPS-AUDIT-CLAUDE-W65` (`mcp:launch:945155...`):** If `APPROVED`, stage **`pr-drafts/168-w65-d41-d49-i48-d52-surprisal-evict-lag-val-id.md`**; if `CHANGES REQUIRED`, queue surgical remediation on VPS (`startFromOrigin: false`).
3. **Harvest `VPS-W66-CLAUDE` (`mcp:launch:72f504...`):** If complete, verify freeze & report SHAs, 6/6 verbatim `sha256sum`, 4/4 evidence hashes, `--mode audit`, and launch cross-family VPS Codex audit (`codex/gpt-6.2-sol`, `reasoningEffort=medium`, `serviceTier=default`, `full-access`, `startFromOrigin: false`).
4. **Wave 67 (`10009001..10009078`, `git grep`-verify `0` hits):** Design & launch building on W66's `top1_ste x ema_gate` outcome (after W66's timed held-out cells finish, or on Host R if online).
5. **Reconcile Host R `R-W62-CODEX` (if back online):** Read `2996cf...` without duplicating `10001001..10001078` and coordinate external push/sync of VPS local certified branches (`W61`/`W63`/`W64`/`W65`/`W66`) before Showcase 70+ refresh. Always keep `runtimeMode: "full-access"` & Codex `serviceTier: "default"`, verify via `t3_thread_configure`, validate BOM-free LF, and push `origin HEAD:swarm/ops`.
