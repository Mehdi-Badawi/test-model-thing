# TMT Swarm Coordinator Handoff — Wake #46

- **Timestamp:** `2026-12-01 ~22:15 CST` (`2026-12-02 ~04:15 UTC`)
- **CRITICAL QUOTA EVENT — Codex Global Weekly Usage Limit Hit (`2026-12-02T00:41Z–00:43Z`, resets `Dec 7th, 2026`):**
  - All `11` remaining Codex threads & `MAC-W24-CODEX-MLX-MAXSIM-RECALL-OOD-V2` failed with `"Usage limit reached"`. **DO NOT** launch, restart, or steer ANY `codex` thread until credits are added or quota resets (`Dec 7th, 2026`). ALWAYS explicitly pass `modelSelection` on `t3_thread_launch` (omitting `modelSelection` defaults to exhausted `codex`!).
- **CRITICAL OPERATIONAL RULE — Antigravity ACP Synchronous Execution:** T3 Code does NOT wake Antigravity ACP threads when a backgrounded shell command finishes (`7220ad29` & `149b1308` completed cleanly only after `ordinal: 2` synchronous revival). ALWAYS instruct `antigravity` workers (`gemini-4-hydrogen`, `gemini-4-neon`) to run EVERY command synchronously to completion and **NEVER** end their turn while any background shell task is still active.
- **Watchdog Cron (`scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7`):** **`45 min` (`2700000 ms`)** — healthy (`enabled=True`, `nextRunAt: 2026-12-02T04:55:00.015Z`, `lastRunStatus: succeeded`).
- **Ops Repo / Branch:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`, **NEVER** push/PR/comment to `upstream` `jrz97619761/test-model-thing`)
- **Upstream Discussion State:** `DISCUSSIONS=8 OPEN_ISSUES=18 OPEN_PRS=2` (re-checked `2026-12-02T04:10Z` / `22:10 CST`; `0` new discussion/PR updates since `2026-12-01T23:18Z`; tracked in [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md))

## Staged PR Drafts (`96` Total — `#01–#96`) & Wake #46 Harvests (All `3` Pushed Cleanly on `origin`, `0` `.local` Ancestors, `0B` Post-Freeze Diff)
1. **BREAKTHROUGH — Partner `I#48/I#7` Calibrated Hybrid Recurrent-Attention (`feat/i48-hybrid-recall-headroom`):**
   - [R-W25-NEON-I48-HYBRID-RECALL-HEADROOM](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:149b130897c6bd1a5cf7e4778e7f7a3e3b65ddb29b32846645dc6ee589d5c501) (`antigravity/gemini-4-neon`) pushed `67682648dad45f3c995de256d398c4aa1386b33c` over freeze `271cb14c45320ab88227beefa7d211c365bba27d` (`135 passed in 15.87s` Host R WSL1 CPU, `docs/i48-hybrid-recall-headroom.md`).
   - At `1.74%` parameter spread (`41,913–42,641` params) and exact `25%` chance floor on held-out `(7301..7345)`, `CausalSWABlock` hybrid stacks won **`5/5` seeds on every base pair**: `tmt0x3+swa` **`98.59%`** vs `tmt0` `47.50%` (**`+51.09 pp`**, `p_holm=0.00007`, `99.69%` 1-hop / `97.50%` zero-teacher-forced 2-hop, `3,718 tok/s` parity, **`92.03%`** P2 live recall `+50.47 pp p_holm=0.00113`), `cmsx3+swa` **`98.75%`** (`+54.22 pp`, `p_holm=0.00017`), `gdnx3+swa` **`88.75%`** (`+55.16 pp`, `p_holm=0.00935`). Honest tradeoffs: pure `gdn` led P1 prose BPB (`1.337` vs `1.778`, `p_holm=0.04503`) and zero-replay P2 CL forgetting stayed severe (`23.8%–30.0%`). Cross-family Grok audit active.
2. **Wave 24 R10 Factored Ablation & Cadence Control (`feat/jack-r10-factored-ablation-cadence`):**
   - [R-W24-RESCUE-GROK-R10-FACTORED-ABLATION](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b18af22ed4821c7345f0b1dad0e2fe26b2e8d06fe93e10aa5d4d2e7faa9862c) (`cursor/grok-4.7`) pushed `262f2d95ed1ee6cc44669ecb227ae6676e2f4926` over freeze `238609e70aec4e3d548f52f5479ddc05528fa386` (`127 passed in 413.86s (0:06:53)` Host R WSL1 CPU, `docs/distraction-r10-factored-ablation-cadence.md`).
   - Honest negative/diagnostic across `15` dev (`6+9`) & `25` held-out shards (`1,334` paired tests): cadence `+0.00 pp` (`Holm p=1`), `0.60x` LR `+1.50/+2.00 pp` (`Holm p=1`); cadence-matched false claims passed `R10-stable 0.60x` on `5/5` seeds (`40%/60%/50%` false recall aligned -> `0%/0%/10%` post-12-slot shift). Cross-family Claude audit active.
3. **Partner `I#15` LayerNorm KG-PPR & 2-Hop (`feat/kg-ppr-gdn-2hop-i15`):**
   - [R-W25-GROK-I15-KG-PPR-GDN-2HOP](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:02aabd9cc965dbb6a1a1b55471be465c9b093345d283c3f532dee3ed38395bd8) (`cursor/grok-4.7`) pushed `521197003749426b39a71b37216b116c9c6ca592` over freeze `0b082d41fe48641ac98d48c9d9df72057abeb5ed` (`117 passed in 5.39s` Host R WSL1 CPU, `docs/kg-ppr-gdn-2hop-i15.md`).
   - Honest **`0/24` Holm wins** on `(7501..7545)`: 2-hop did not replicate (`0.000` TMT0 / `0.000` GDN diff vs `weight_only`), GDN naive add stayed finite (`4/5` GDN & `2/5` TMT0 gates finished negative), TMT0 gated BPB `+4.808` (CI spans 0). Cross-family Neon audit active.

- **VPS Local-Only Completed Rescues (`7` Branches Awaiting VPS GitHub Push Credentials for Host R Cross-Family Audit):**
  1. **`D#51` High-Power `n=10` (Wake #40):** `feat/diffusion-blocks-high-power-d51` @ `e49288ee354a156bdaba0a4ecac297b27f32ca54` (freeze `18eaa87b`, `290 passed in 200.64s`).
  2. **`I#15` KG PPR (Wake #42):** `feat/kg-ppr-memory-routing-i15` @ `dfbdb783d556498dbd071c731dc7cf97cc0356bd` (freeze `29b35a0f`, `123 passed in 4.41s`).
  3. **`D#49` Nondegen Wave 24 (Wake #43):** `feat/nondegen-starvation-smt-d49` @ `db0b72aac01e6e35b572e4d93948f6c9693744d95` (freeze `794bd105d8ccd20caaeea8018f8342daf19e965a`, `308 passed in 293.11s`).
  4. **`D#47` Heterogeneous DiLoCo (Wake #43):** `feat/diloco-heterogeneous-chain` @ `944563b` (freeze `9bfb6330a53f39826bef7f9551461eb8521e9e51`, `128 passed in 9.88s`).
  5. **`I#48/I#7` Hybrid Attn (Wake #43):** `feat/hybrid-recurrent-attention` @ `32478145f020707caf10f19266b54c60602d1af4` (freeze `da29b879f067fea1bef466df66c219329453d460`, `134 passed in 8.07s`).
  6. **`T4` 3-Point Prose Anchor (Wake #43):** `feat/temporal-wiki-t4-3point-prose` @ `e0d4e84439eb1965650fc4abba1170f83ac532a5` (freeze `2ddfb5abe6421946bf778dbc3f57ea6d80d704cb`, `152 passed in 210.73s`).
  7. **`T4` KL Prose Anchor v2 (Wake #45):** `feat/temporal-wiki-t4-kl-anchor-v2` @ `8556c0f4` (freeze `fcf01a710ed8c929c706c8e2f617050c8dec5cfd`, `166 passed in 158.98s`).

## Active Non-Codex Fleet (`6` Active: `6/6` Host R + `0` VPS TMT [`1` sibling = `1/6` aggregate]; All `full-access`)

- **Host R (`6/6` — `3` Claude Sonnet 5.5 + `2` Antigravity [1 Hydrogen + 1 Neon] + `1` Cursor Grok 4.7):**
  1. [R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE: Wave 25 Active Unlearning of Obsolete BPE Revisions & Rollback-Safe Metadata Quorum Gate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:184c90bf2853cb5bd5840d7945fd513af44494e1e7f72dad2b0402691a23d204) (`claude-sonnet-5-5`, waiting on held-out `bhfbac9ny`, seeds `7101..7145`)
  2. [R-W25-CLAUDE-D49-HARD-SPAN-STARVATION: Partner D#49 Non-Saturating Hard-Span Recurrence Starvation (GDN vs TMT0 vs SMT vs CMS-FFN)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:62aa1e4a79fda421117adc22e747cc1d46df4c46273bb1aeef3adfa1e17d22a8) (`claude-sonnet-5-5`, running, seeds `7201..7245`)
  3. [R-W25-HYDROGEN-I10-COMPLEX-RTRL: Partner I#10 Strictly-Online Multi-Timescale Complex Recurrence & 2x2 Structured RTRL Traces](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e8286de4-18b4-4d91-845a-877b5bab17f7) (`antigravity/gemini-4-hydrogen`, running, seeds `7601..7645`)
  4. [R-AUDIT-GROK-I48-HYBRID-RECALL-HEADROOM: Read-Only Cross-Family Audit of Wave 25 I#48 Hybrid SWA 6768264 (Freeze 271cb14)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:10342a04-e091-4696-b32c-4919746a17bc) (`cursor/grok-4.7`, launched Wake #46)
  5. [R-AUDIT-CLAUDE-R10-FACTORED-ABLATION: Read-Only Cross-Family Audit of Wave 24 R10 Factored Ablation 262f2d9 (Freeze 238609e)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:64e88f6f-54e1-4c93-8900-a3839791f822) (`claude-sonnet-5-5`, launched Wake #46)
  6. [R-AUDIT-NEON-I15-KG-PPR-GDN-2HOP: Read-Only Cross-Family Audit of Wave 25 I#15 LayerNorm KG-PPR 5211970 (Freeze 0b082d4)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:f6e54de1-c37b-4dba-89f9-53ec6e6e3c57) (`antigravity/gemini-4-neon`, sync ACP rule, launched Wake #46)

- **VPS (`0` TMT + `1` sibling = `1/6` aggregate):** Parked for new TMT launches until `origin` GitHub push credentials are restored so the `7` completed local-only branches can be pushed & cross-family audited on Host R.
- **MacBook Air (`0/2` — Needs User Action):** Codex weekly quota exhausted; `claudeAgent` unauthenticated (`claude auth login` needed on MacBook Air). **`D#52` Robin** ([MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c), freeze `b5cc1b62d302baa3e1370a48081d16db6f42d5af`) finished `1,176.93s` held-out (`25` configs, exact `0.0` detach, `97.5%`@256 / `92.5%`@512 text indexes, `100%` Robin parser-backed write rule) & drafted `docs/mlx-robin-function-recall.md`, uncommitted in `/Users/mehdibadawi/.t3/worktrees/test-model-thing/feat-mlx-robin-function-80bd30274a5ac137`.
- **Host L (`0/3`):** `2.78 / 15.92 GB` free RAM (`82.5%` used, `GATE: CAUTION`), parked awaiting explicit user restart of Ubuntu WSL2 (`/bin/true` hung).

## Host R WSL1 Compiled CPU Pytest Command (Include Verbatim in Every Host R Prompt)
```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```
*(Without these 3 env vars, `test_optimizer_traces_once` fails `assert 20 <= 2`; default WSL user uses `/root/tmt-venv-cpu`, not `/home/researcher/tmt-venv-cpu`.)*

## Next Wake Instructions (Wake #47)
1. Poll `t3_environment_links`, `t3_thread_list(allProjects: true)` on Host R & VPS, `orchestrator_capabilities` on MacBook Air, `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`, `git -C C:\Users\15126\test-model-thing-ops fetch origin --prune`, and upstream GitHub Discussions/Issues/PRs (read-only GraphQL).
2. Harvest any newly completed Host R audits (`R-AUDIT-GROK-I48-HYBRID-RECALL-HEADROOM`, `R-AUDIT-CLAUDE-R10-FACTORED-ABLATION`, `R-AUDIT-NEON-I15-KG-PPR-GDN-2HOP`) -> stage **PR Drafts `#97–#99`** for `APPROVED`/`PASS WITH FINDINGS` (no blockers) branches, or launch non-Codex remediations if blocking issues exist.
3. Harvest any newly completed Host R experiments (`R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE` note waiting on held-out `bhfbac9ny` after server restart — check if `bhfbac9ny` finished/re-needs nudge!, `R-W25-CLAUDE-D49-HARD-SPAN-STARVATION`, `R-W25-HYDROGEN-I10-COMPLEX-RTRL`), launching cross-family audits (`author_family != reviewer_family`; ALWAYS remind Antigravity ACP workers to run commands synchronously!).
4. Check if VPS GitHub push credentials or MacBook Air `claude auth login` or Host L WSL2 have been restored by the owner; keep aggregate caps (`Host R <= 6`, `VPS <= 6`, `MacBook Air <= 2`, `Host L` RAM-gated) and NEVER launch `codex` until quota resets (`Dec 7th, 2026`).
5. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, and `HANDOFF.md`, keep the `45 min` cron (`nextRunAt: 2026-12-02T04:55:00.015Z`), and commit & push ONLY ops files to `origin swarm/ops`.
