# TMT Swarm Coordinator Handoff — Wake #44

- **Timestamp:** `2026-12-01 ~20:45 CST` (`2026-12-02 ~02:45 UTC`)
- **CRITICAL QUOTA EVENT — Codex Global Weekly Usage Limit Hit (`2026-12-02T00:41Z–00:43Z`, resets `Dec 7th, 2026`):**
  - All `11` remaining Codex threads & `MAC-W24-CODEX-MLX-MAXSIM-RECALL-OOD-V2` failed with `"Usage limit reached"`. **DO NOT** launch, restart, or steer ANY `codex` thread until credits are added or quota resets (`Dec 7th, 2026`).
- **CRITICAL OPERATIONAL RULE — Antigravity ACP Synchronous Execution:** T3 Code does NOT wake Antigravity ACP threads when a backgrounded shell command finishes (`7220ad29` & `149b1308` stopped after backgrounding pytest in Wake #43 and were revived at `ordinal: 2`). ALWAYS instruct `antigravity` workers (`gemini-4-hydrogen`, `gemini-4-neon`) to run commands synchronously to completion and **NEVER** end their turn while any background shell task is still active.
- **Watchdog Cron (`scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7`):** **`45 min` (`2700000 ms`)** — healthy (`enabled=True`, `nextRunAt: 2026-12-02T03:24:49.815Z`).
- **Ops Repo / Branch:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`, **NEVER** push/PR/comment to `upstream` `jrz97619761/test-model-thing`)
- **Upstream Discussion State:** `DISCUSSIONS=8 OPEN_ISSUES=18 OPEN_PRS=2` (re-checked `2026-12-02T02:40Z` / `20:40 CST`; `0` new discussion/PR updates since `2026-12-01T23:18Z`; tracked in [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md))

## Staged PR Drafts (`95` Total — `#01–#95`) & Wake #44 Harvest
- **[PR Draft #95 — Revision-Aware R8 Control & Metadata Integrity Stress](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/95-jack-bpe-rev-aware-r8-control.md):** **`APPROVED`** (`R-AUDIT-GROK-BPE-REV-AWARE-R8`, `cursor/grok-4.7`, **`0/0/0/0`**, **`152 passed in 652.46s (0:10:52)`** Host R WSL1 CPU on `83d78608779934d65c4825b7ea23bae30d6aac1a` preserving freeze `d0d4a6a19c981c6bb016b82d628a02d158106839`, `0` `.local` ancestors, `9/9` frozen LF SHA-256 digests matched, Student-t `df=4` & `162`-test Holm family verified).
- **Previous Recent Drafts (Wake #43):** [PR Draft #92](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/92-jack-bpe-prose-general-conflict.md) (`APPROVED 0/0/0/0`), [PR Draft #93](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/93-integrated-cl-suite-v4-selective-lwf.md) (`APPROVED`, `0` blocking), [PR Draft #94](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/94-jack-r10-stability-multitoken.md) (`PASS WITH FINDINGS`, `0` blockers).
- **VPS Local-Only Completed Rescues (`6` Branches Awaiting VPS GitHub Push Credentials for Host R Cross-Family Audit):**
  1. **`D#51` High-Power `n=10` (Wake #40):** `feat/diffusion-blocks-high-power-d51` @ `e49288ee354a156bdaba0a4ecac297b27f32ca54` (freeze `18eaa87b`, `290 passed in 200.64s`).
  2. **`I#15` KG PPR (Wake #42):** `feat/kg-ppr-memory-routing-i15` @ `dfbdb783d556498dbd071c731dc7cf97cc0356bd` (freeze `29b35a0f`, `123 passed in 4.41s`; Wave 25 Grok `GDN`/2-hop continuation launched on Host R).
  3. **`D#49` Nondegen Wave 24 (Wake #43):** `feat/nondegen-starvation-smt-d49` @ `db0b72aac01e6e35b572e4d3948f6c9693744d95` (freeze `794bd105d8ccd20caaeea8018f8342daf19e965a`, `308 passed in 293.11s`; Wave 25 hard-span active on Host R).
  4. **`D#47` Heterogeneous DiLoCo (Wake #43):** `feat/diloco-heterogeneous-chain` @ `944563b` (freeze `9bfb6330a53f39826bef7f9551461eb8521e9e51`, `128 passed in 9.88s`).
  5. **`I#48/I#7` Hybrid Attn (Wake #43):** `feat/hybrid-recurrent-attention` @ `32478145f020707caf10f19266b54c60602d1af4` (freeze `da29b879f067fea1bef466df66c219329453d460`, `134 passed in 8.07s`; Wave 25 Neon active on Host R).
  6. **`T4` 3-Point Prose Anchor (Wake #43):** `feat/temporal-wiki-t4-3point-prose` @ `e0d4e84439eb1965650fc4abba1170f83ac532a5` (freeze `2ddfb5abe6421946bf778dbc3f57ea6d80d704cb`, `152 passed in 210.73s`; Wave 25 KL anchor active on VPS).

## Active Non-Codex Fleet (`7` Running/Waiting: `6/6` Host R + `1` VPS; All `full-access`)

- **Host R (`6/6` — `2` Claude Sonnet 5.5 + `2` Cursor Grok 4.7 + `1` Gemini 4 Hydrogen + `1` Gemini 4 Neon):**
  1. [R-W24-RESCUE-GROK-R10-FACTORED-ABLATION: Rescue Wave 24 Single-Factor R10-Stable Ablation & Cadence-Matched Chatter Control](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b18af22ed4821c7345f0b1dad0e2fe26b2e8d06fe93e10aa5d4d2e7faa9862c) (`cursor/grok-4.7`)
  2. [R-AUDIT-HYDROGEN-ADAPTER-OOD-V2: Read-Only Cross-Family Audit of Wave 24 Negative-Margin OOD & Adapter Recall 5fd388b (Freeze d44391d)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7220ad290a7165b7808d60b4c016513d9d7e2421e1def57e9a4d828e131625ac) (`antigravity/gemini-4-hydrogen`, `ordinal: 2` synchronous pytest revival)
  3. [R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE: Wave 25 Active Unlearning of Obsolete BPE Revisions & Rollback-Safe Metadata Quorum Gate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:184c90bf2853cb5bd5840d7945fd513af44494e1e7f72dad2b0402691a23d204) (`claude-sonnet-5-5`, seeds `7101..7145`)
  4. [R-W25-CLAUDE-D49-HARD-SPAN-STARVATION: Partner D#49 Non-Saturating Hard-Span Recurrence Starvation (GDN vs TMT0 vs SMT vs CMS-FFN)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:62aa1e4a79fda421117adc22e747cc1d46df4c46273bb1aeef3adfa1e17d22a8) (`claude-sonnet-5-5`, seeds `7201..7245`)
  5. [R-W25-NEON-I48-HYBRID-RECALL-HEADROOM: Partner I#48/I#7 Non-Chance Hybrid Recurrent-Attention vs Pure Recurrent & CMS Stack](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:149b130897c6bd1a5cf7e4778e7f7a3e3b65ddb29b32846645dc6ee589d5c501) (`antigravity/gemini-4-neon`, `ordinal: 2` synchronous completion revival, seeds `7301..7345`)
  6. [R-W25-GROK-I15-KG-PPR-GDN-2HOP: Partner I#15 LayerNorm-Scaled Gated KG-PPR Reinjection Fixing GDN Failure & 2-Hop Multi-Hop Recall](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:02aabd9cc965dbb6a1a1b55471be465c9b093345d283c3f532dee3ed38395bd8) (`cursor/grok-4.7`, seeds `7501..7545`, launched Wake #44)

- **VPS (`1` TMT + `1` sibling = `2/6` aggregate, `claude-sonnet-5-5`, `full-access`):**
  7. [VPS-W25-CLAUDE-T4-KL-ANCHOR-V2: Wave 25 Upper-Interior Rate Grid & T0-Logit KL Prose Anchor T0->T4](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:aa42e3fcac01373975979b5ddf4c85822035fae077a0eb5793b6e421d85e7de4) (`claude-sonnet-5-5`, stacked on `e0d4e844`, seeds `7401..7445`, running `dev` grid)

- **MacBook Air (`0/2` — Needs User Action):** Codex weekly quota exhausted; `claudeAgent` unauthenticated (`claude auth login` needed on MacBook Air). **`D#52` Robin** ([MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c), freeze `b5cc1b62d302baa3e1370a48081d16db6f42d5af`) finished `1,176.93s` held-out (`25` configs, exact `0.0` detach, `97.5%`@256 / `92.5%`@512 text indexes, `100%` Robin parser-backed write rule) & drafted `docs/mlx-robin-function-recall.md`, uncommitted in `/Users/mehdibadawi/.t3/worktrees/test-model-thing/feat-mlx-robin-function-80bd30274a5ac137`.
- **Host L (`0/3`):** `3.53 / 15.92 GB` free RAM (`77.8%` used, `GATE: OK`), parked awaiting explicit user restart of Ubuntu WSL2 (`/bin/true` hung).

## Host R WSL1 Compiled CPU Pytest Command (Include Verbatim in Every Host R Prompt)
```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```
*(Without these 3 env vars, `test_optimizer_traces_once` fails `assert 20 <= 2`; default WSL user uses `/root/tmt-venv-cpu`, not `/home/researcher/tmt-venv-cpu`.)*

## Next Wake Instructions (Wake #45)
1. Poll `t3_environment_links`, `t3_thread_list(allProjects: true)` on Host R & VPS, `git -C C:\Users\15126\test-model-thing-ops fetch origin --prune`, `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`, and upstream GitHub Discussions/Issues/PRs (read-only GraphQL).
2. Harvest any newly completed Host R & VPS threads:
   - Harvest `R-AUDIT-HYDROGEN-ADAPTER-OOD-V2` (`5fd388b`): stage **PR Draft `#96`** if `APPROVED`/`PASS WITH FINDINGS`, or dispatch compatible non-Codex remediation if blocking issues exist.
   - Harvest Wave 24/25 experiments (`R-W24-RESCUE-GROK-R10-FACTORED-ABLATION`, `R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE`, `R-W25-CLAUDE-D49-HARD-SPAN-STARVATION`, `R-W25-NEON-I48-HYBRID-RECALL-HEADROOM`, `R-W25-GROK-I15-KG-PPR-GDN-2HOP`, `VPS-W25-CLAUDE-T4-KL-ANCHOR-V2`), dispatching cross-family audits (`author_family != reviewer_family`: Grok -> Claude/Hydrogen/Neon, Claude -> Grok/Hydrogen/Neon, Neon -> Claude/Grok; remind Antigravity ACP workers to run commands synchronously!).
   - Monitor MacBook Air `claude auth login` readiness & VPS `origin` push credentials for the `6` local-only completed branches (`D#51`, `I#15`, `D#49`, `D#47`, `I#48`, `T4-3POINT`, plus `T4-KL` upon finish).
3. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, and `HANDOFF.md`, keep the `45 min` cron (`nextRunAt: 2026-12-02T03:24:49.815Z`), and DO NOT launch any `codex` thread until credits are added or weekly quota resets (`Dec 7th, 2026`).
