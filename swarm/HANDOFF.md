# TMT Swarm Coordinator Handoff — Wake #45

- **Timestamp:** `2026-12-01 ~21:35 CST` (`2026-12-02 ~03:35 UTC`)
- **CRITICAL QUOTA EVENT — Codex Global Weekly Usage Limit Hit (`2026-12-02T00:41Z–00:43Z`, resets `Dec 7th, 2026`):**
  - All `11` remaining Codex threads & `MAC-W24-CODEX-MLX-MAXSIM-RECALL-OOD-V2` failed with `"Usage limit reached"`. **DO NOT** launch, restart, or steer ANY `codex` thread until credits are added or quota resets (`Dec 7th, 2026`).
- **CRITICAL OPERATIONAL RULE — Antigravity ACP Synchronous Execution:** T3 Code does NOT wake Antigravity ACP threads when a backgrounded shell command finishes (`7220ad29` completed cleanly after `ordinal: 2` synchronous revival). ALWAYS instruct `antigravity` workers (`gemini-4-hydrogen`, `gemini-4-neon`) to run EVERY command synchronously to completion and **NEVER** end their turn while any background shell task is still active.
- **Watchdog Cron (`scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7`):** **`45 min` (`2700000 ms`)** — healthy (`enabled=True`, `nextRunAt: 2026-12-02T04:09:54.743Z`).
- **Ops Repo / Branch:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`, **NEVER** push/PR/comment to `upstream` `jrz97619761/test-model-thing`)
- **Upstream Discussion State:** `DISCUSSIONS=8 OPEN_ISSUES=18 OPEN_PRS=2` (re-checked `2026-12-02T03:25Z` / `21:25 CST`; `0` new discussion/PR updates since `2026-12-01T23:18Z`; tracked in [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md))

## Staged PR Drafts (`96` Total — `#01–#96`) & Wake #45 Harvest
- **[PR Draft #96 — IDF Two-Stage OOD Rejection & Fact-Weighted Adapter Recall v2](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/96-adapter-ood-negative-margin-v2.md):** **`APPROVED`** (`R-AUDIT-HYDROGEN-ADAPTER-OOD-V2`, `antigravity/gemini-4-hydrogen`, **`0/0/0/0`**, **`326 passed, 19 skipped in 368.35s (0:06:08)`** Host R WSL1 CPU on `5fd388b0f3a7755863962a6981c02dcfb98b44c8` preserving `0`-byte `src/ test/` diff vs freeze `d44391dc5079f8bafcdcae5b14af9ac6ec0f461d`, `3/3` LF SHA-256 digests matched, exact `0.0` detach over `448` probes/seed, Student-t `df=2` verified). **Owner action required before opening on `upstream`:** squash `5` inherited `.local` ancestors (`30b1762`, `7519f31`, `e50a855`, `f9e217d`, `84cfb17`).
- **VPS Wave 25 `T4` KL Prose Anchor Harvest (`VPS-W25-CLAUDE-T4-KL-ANCHOR-V2`):** Completed cleanly local-only (`feat/temporal-wiki-t4-kl-anchor-v2`, `8556c0f4` over freeze `fcf01a710ed8c929c706c8e2f617050c8dec5cfd`, `0B` `src/ test/` diff, **`166 passed in 158.98s (0:02:38)`** VPS CPU). Dev `(11..33)` grid `(0.006..0.024)` froze `0.006` for all `4` arms; `KL` cached `108 × 65 B` top-8 frozen `T0` log-probs (`24,975 B <= 25,000 B`), cutting T4 unseen BPB damage `+1.76 -> +0.16` (`4.755` vs CE `6.351` `Holm p=0.10`) and beating CE on learned BPB (`2.927` vs `4.064`, **`Holm p=0.0089`**), while macro accuracy stayed `57.76%` vs `58.02%` orig (`Holm p=1`).
- **VPS Local-Only Completed Rescues (`7` Branches Awaiting VPS GitHub Push Credentials for Host R Cross-Family Audit):**
  1. **`D#51` High-Power `n=10` (Wake #40):** `feat/diffusion-blocks-high-power-d51` @ `e49288ee354a156bdaba0a4ecac297b27f32ca54` (freeze `18eaa87b`, `290 passed in 200.64s`).
  2. **`I#15` KG PPR (Wake #42):** `feat/kg-ppr-memory-routing-i15` @ `dfbdb783d556498dbd071c731dc7cf97cc0356bd` (freeze `29b35a0f`, `123 passed in 4.41s`; Wave 25 Grok `GDN`/2-hop continuation active on Host R).
  3. **`D#49` Nondegen Wave 24 (Wake #43):** `feat/nondegen-starvation-smt-d49` @ `db0b72aac01e6e35b572e4d93948f6c9693744d95` (freeze `794bd105d8ccd20caaeea8018f8342daf19e965a`, `308 passed in 293.11s`; Wave 25 hard-span active on Host R).
  4. **`D#47` Heterogeneous DiLoCo (Wake #43):** `feat/diloco-heterogeneous-chain` @ `944563b` (freeze `9bfb6330a53f39826bef7f9551461eb8521e9e51`, `128 passed in 9.88s`).
  5. **`I#48/I#7` Hybrid Attn (Wake #43):** `feat/hybrid-recurrent-attention` @ `32478145f020707caf10f19266b54c60602d1af4` (freeze `da29b879f067fea1bef466df66c219329453d460`, `134 passed in 8.07s`; Wave 25 Neon active on Host R).
  6. **`T4` 3-Point Prose Anchor (Wake #43):** `feat/temporal-wiki-t4-3point-prose` @ `e0d4e84439eb1965650fc4abba1170f83ac532a5` (freeze `2ddfb5abe6421946bf778dbc3f57ea6d80d704cb`, `152 passed in 210.73s`).
  7. **`T4` KL Prose Anchor v2 (Wake #45):** `feat/temporal-wiki-t4-kl-anchor-v2` @ `8556c0f4` (freeze `fcf01a710ed8c929c706c8e2f617050c8dec5cfd`, `166 passed in 158.98s`).

## Active Non-Codex Fleet (`6` Running: `6/6` Host R + `0` VPS; All `full-access`)

- **Host R (`6/6` — `2` Claude Sonnet 5.5 + `2` Cursor Grok 4.7 + `1` Gemini 4 Hydrogen + `1` Gemini 4 Neon):**
  1. [R-W24-RESCUE-GROK-R10-FACTORED-ABLATION: Rescue Wave 24 Single-Factor R10-Stable Ablation & Cadence-Matched Chatter Control](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b18af22ed4821c7345f0b1dad0e2fe26b2e8d06fe93e10aa5d4d2e7faa9862c) (`cursor/grok-4.7`)
  2. [R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE: Wave 25 Active Unlearning of Obsolete BPE Revisions & Rollback-Safe Metadata Quorum Gate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:184c90bf2853cb5bd5840d7945fd513af44494e1e7f72dad2b0402691a23d204) (`claude-sonnet-5-5`, seeds `7101..7145`)
  3. [R-W25-CLAUDE-D49-HARD-SPAN-STARVATION: Partner D#49 Non-Saturating Hard-Span Recurrence Starvation (GDN vs TMT0 vs SMT vs CMS-FFN)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:62aa1e4a79fda421117adc22e747cc1d46df4c46273bb1aeef3adfa1e17d22a8) (`claude-sonnet-5-5`, seeds `7201..7245`)
  4. [R-W25-NEON-I48-HYBRID-RECALL-HEADROOM: Partner I#48/I#7 Non-Chance Hybrid Recurrent-Attention vs Pure Recurrent & CMS Stack](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:149b130897c6bd1a5cf7e4778e7f7a3e3b65ddb29b32846645dc6ee589d5c501) (`antigravity/gemini-4-neon`, `ordinal: 2` sync completion revival, seeds `7301..7345`)
  5. [R-W25-GROK-I15-KG-PPR-GDN-2HOP: Partner I#15 LayerNorm-Scaled Gated KG-PPR Reinjection Fixing GDN Failure & 2-Hop Multi-Hop Recall](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:02aabd9cc965dbb6a1a1b55471be465c9b093345d283c3f532dee3ed38395bd8) (`cursor/grok-4.7`, seeds `7501..7545`)
  6. [R-W25-HYDROGEN-I10-COMPLEX-RTRL: Partner I#10 Strictly-Online Multi-Timescale Complex Recurrence & 2x2 Structured RTRL Traces](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e8286de4-18b4-4d91-845a-877b5bab17f7) (`antigravity/gemini-4-hydrogen`, `ordinal: 2` sync launch on `origin/feat/gdn-cms-block`, seeds `7601..7645`, launched Wake #45)

- **VPS (`0` TMT + `0` sibling = `0/6` aggregate):** Parked for new TMT launches until `origin` GitHub push credentials are restored so the `7` completed local-only branches can be pushed & cross-family audited on Host R.
- **MacBook Air (`0/2` — Needs User Action):** Codex weekly quota exhausted; `claudeAgent` unauthenticated (`claude auth login` needed on MacBook Air). **`D#52` Robin** ([MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c), freeze `b5cc1b62d302baa3e1370a48081d16db6f42d5af`) finished `1,176.93s` held-out (`25` configs, exact `0.0` detach, `97.5%`@256 / `92.5%`@512 text indexes, `100%` Robin parser-backed write rule) & drafted `docs/mlx-robin-function-recall.md`, uncommitted in `/Users/mehdibadawi/.t3/worktrees/test-model-thing/feat-mlx-robin-function-80bd30274a5ac137`.
- **Host L (`0/3`):** `3.71 / 15.92 GB` free RAM (`76.7%` used, `GATE: OK`), parked awaiting explicit user restart of Ubuntu WSL2 (`/bin/true` hung).

## Host R WSL1 Compiled CPU Pytest Command (Include Verbatim in Every Host R Prompt)
```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```
*(Without these 3 env vars, `test_optimizer_traces_once` fails `assert 20 <= 2`; default WSL user uses `/root/tmt-venv-cpu`, not `/home/researcher/tmt-venv-cpu`.)*

## Next Wake Instructions (Wake #46)
1. Poll `t3_environment_links`, `t3_thread_list(allProjects: true)` on Host R & VPS (and MacBook Air `orchestrator_capabilities` / Host L `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`), `git -C C:\Users\15126\test-model-thing-ops fetch origin --prune`, and upstream GitHub Discussions/Issues/PRs (read-only GraphQL).
2. Harvest any newly completed Host R experiments (`R-W24-RESCUE-GROK-R10-FACTORED-ABLATION`, `R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE`, `R-W25-CLAUDE-D49-HARD-SPAN-STARVATION`, `R-W25-NEON-I48-HYBRID-RECALL-HEADROOM`, `R-W25-GROK-I15-KG-PPR-GDN-2HOP`, `R-W25-HYDROGEN-I10-COMPLEX-RTRL`), dispatching cross-family audits (`author_family != reviewer_family`: Grok -> Claude/Hydrogen/Neon, Claude -> Grok/Hydrogen/Neon, Neon/Hydrogen -> Claude/Grok; ALWAYS remind Antigravity ACP workers to run commands synchronously!).
3. Check if VPS GitHub push credentials or MacBook Air `claude auth login` or Host L WSL2 have been restored by the owner; keep aggregate caps (`Host R <= 6`, `VPS <= 6`, `MacBook Air <= 2`, `Host L` RAM-gated `<= 3`) and NEVER launch `codex` until quota resets (`Dec 7th, 2026`).
4. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, and `HANDOFF.md`, keep the `45 min` cron (`nextRunAt: 2026-12-02T04:09:54.743Z`), and commit & push ONLY ops files to `origin swarm/ops`.
