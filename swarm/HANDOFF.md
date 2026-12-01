# TMT Continuous Swarm — Operator Handoff (Wake #34b)

> **Updated:** 2026-12-01 ~17:28 CST (`23:28 UTC`) | **Ops Branch:** `swarm/ops` (`Mehdi-Badawi/test-model-thing-ops`, never touch `upstream`)
> **Codex Sprint Deadline:** **`2026-12-01 17:00 PST / 20:00 EST / 19:00 CST`** (`7:00 PM CST`; watchdog stays at `15 min`, then raise to `45-60 min`)
> **Fleet Capacity (`14/14` Active, ALL `runtimeMode: "full-access"`, ALL `9/9` active `gpt-6.2-sol` verified on `serviceTier: "ultrafast"`):** **Host R `6/6`** | **VPS `6/6`** | **MacBook Air `2/2` (Metal GPU `gpt-6.1-terra`)** | **Host L `0/3`** (`3.76 / 15.92 GB` free RAM, `76.4%` used; Ubuntu WSL2 hung on `/bin/true` — parked awaiting user restart)
> **Total Staged PR Drafts:** **`78`** (`#78` staged in Wake #34b; all local-draft ONLY — never open on `jrz97619761/test-model-thing` without explicit owner approval)
> **Upstream Discussions Tracking:** [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md) (`jrz97619761/test-model-thing`, strictly read-only monitoring every wake; 4 Wave 23 partner-idea experiments active from `D#51`, `D#49`, `D#52`, `D#41`)

---

## Newly Cleared PR Draft in Wake #34b (`#78`)
1. **[78-mlx-metal-trained-ood-8night.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/78-mlx-metal-trained-ood-8night.md)** — `feat/mlx-metal-trained-ood-8night` (`1455bc19`, empty `src/` freeze `91759de6`, pushed on `origin`): **`APPROVED`** (`R-REAUDIT-CLAUDE-MLX-TRAINED-OOD-8NIGHT`, `0` Crit/High/Med/Low, `6/6` closed; **`290 passed, 19 skipped [Metal], 0 failed in 714.06s (0:11:54)`** Host R WSL1 CPU standalone; `+7` CPU unit tests, `.local` ancestor squash & Metal reproduction disclosed).

## Newly Completed Wave 20–22 Frontier Runs Harvested
1. **`VPS-W21-CODEX-RECURRENT-TITANS-SELF-LOCALIZE` (BREAKTHROUGH)** — `feat/self-localized-recurrent-titans` (`b22e23c1`, freeze `f15ce92f`, VPS local; `159 passed in 371.52s`): Softsign router (`0.267792` NLL) broke one-hot DF tie (`-0.864 [-1.227, -0.502]` logits drift, `100/100/100%` P/R/F1 & `0.000` drift vs DF `33.33/100/50.00%` & `0.864`) -> **audit active**.
2. **`VPS-W22-CODEX-ENTITY-FREE-SURPRISAL-GATE` (BREAKTHROUGH)** — `feat/titans-entity-free-surprisal-gate` (`0551a085`, freeze `bc46a8d9`, VPS local; `218 passed in 259.54s`): **`81.36%` / `74.78%` F1** (`+19.83` / `+18.03 pp` vs tuned gate-off, novel false flags `134->0` / `309->4`, active `beta=1.0` on `56/56`, `0.0` drift across `224` arm-nights) -> **audit active**.
3. **`MAC-W21-CODEX-MLX-MAXSIM-PROSE-ROUTER`** — `feat/mlx-metal-maxsim-prose-router` (`479e2766`, freeze `a97cfc40`, pushed on `origin`; `313 passed` Metal): `91/96` & `93/96` paraphrase routing, `48/48` `0.0` detach parity, `32.81/35.94%` vs `24.74–25.26%`, honest `8/48` & `12/48` OOD limitation -> **audit active**.
4. **`VPS-W21-CODEX-THREE-TIER-HARD-UNSATURATED`** — `feat/three-tier-hard-unsaturated` (`3fbfb4f1`, freeze `279903ff`, VPS local; `206 passed in 356.56s`): non-saturated `8/16`-night range, `79.90–79.99%` unseen chatter rejection, Mask-Only vs No-Titans **`+18.12 / +21.25 pp`** (`0.0` drift across `600` arm-nights), active erasure unresolved -> **queued for audit**.
5. **`VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB`** — `feat/temporal-wiki-permuted-bpb` (`2008cfc0`, freeze `5057e4bd`, VPS local; `146 passed in 434.60s`): `52.50/47.50%`, `5.106` unseen BPB, `11,473 B` (`18.201%` compact CE), missed `75/65/3.5` targets -> **queued for audit**.
6. **`MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI`** — `feat/mlx-metal-strong-t0-temporal-wiki` (`045fb026`, freeze `32467c13`, pushed on `origin`; `294 passed in 66.44s` Metal): honest negative (`25–53.125%` held-out T1) -> **queued for Host R audit**.

---

## Active 14-Thread Fleet (`full-access`)

### Host R (`6/6`, Windows Host R + WSL1 CPU)
1. [R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER: Read-Only Cross-Family Audit of Token-Level MaxSim Prose Router 479e276 (Freeze a97cfc4)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:80b4b902-d111-46c1-9062-351b45859768)
2. [R-W21-CODEX-R10-STABILITY-MULTITOKEN: Seed-Stable R10 Content Gate, Mixed-Chatter Fix & Multi-Token Wrapper Generalization](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9df42a6e56c6e9850718bcc9afe448e2b3da0f172cf05abb3ff6a5f2c2b6e504)
3. [R-W21-CODEX-UNIFIED-CL-SUITE-V4: Unified CL Suite v4 Integrating Selective Rolling LwF, Salience Micro-Replay & Tracked Merge CLI](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:6bb9ae2636d8a4015c735217b0f860e2b4f32e2cfa954c33fe3ca53cc24e791c)
4. [R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT: General BPE Prose R11 Conflict Gate (Single-Occurrence Wrong & Contested Legitimate Edits, 6 Fresh Seeds)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b3d60603051446314314d82332ab710bc6c26f6b8c50849c6197d919e432f2e8)
5. [R-W22-CODEX-TITANS-WAKE-TO-SLEEP-TRANSFER: Closing the Direct-Read Wake-to-Sleep Consolidation Transfer Gap (70% Wake -> Morning Weights)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:30671fa6c7292aea2fe3effaadfc43b6a698d415f6b2397787aaa2beaf05c4e1)
6. [R-W22-CODEX-ADAPTER-OOD-NEAR-COLLISION: Cosine-Margin Distributions, AUROC & Near-Collision Trained-Embedding OOD Calibration](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:4822e67c045f3397015314ea5c2babcea9cccd30f805612a4ed4349bc456fd51)

### VPS (`6/6`, Linux CPU)
7. [VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE: Read-Only Cross-Family Audit of Self-Localized Recurrent Titans Breakthrough b22e23c (Freeze f15ce92)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:ef10a4c1-4df3-4b23-a09e-10ac060864d8)
8. [VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE: Read-Only Cross-Family Audit of Dual-Signal Entity-Free Titans Conflict Detector 0551a08 (Freeze bc46a8d)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:f6e1bc50-1a68-4906-b573-b1bf76ac03e1)
9. [VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF: 32-Night Triple-Revision & Multi-Arch (tmt0/gdn/cms) Selective Rolling LwF Separation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4855e094a8a8b4b3b1cd244efdf128b8ed9ae3519fc277c64fa3a2c2537ccabc)
10. [VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4: 4-Shift (T0->T4) Continual TemporalWiki Salience Micro-Replay with Row-Matched Controls <=25 kB](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:5de26fb5f49315398ef194c2abed4f976d594603a2b7a47b8485d6fb1c077fab)
11. [VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER: Partner D#51 Decoupled DiffusionBlocks vs End-to-End Backprop Across Non-Transformer TMT Blocks (tmt0/tmt1/gdn/cms)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:84917a43-b97f-4b0e-a1e4-ce5cc19ef8da)
12. [VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS: Partner D#49 Local-Recurrence Titans Starvation Test, CMS-FFN Augmentation & Self-Modifying Titans (SMT)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:6e693828-8a62-4a06-9a74-b496a306d8de)

### MacBook Air (`2/2`, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
13. [MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL: Partner D#52 Function-Definition Long-Range Recall Benchmark (Base vs Raw-Text Index vs Summary Tree vs Internal Robin Module) on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c)
14. [MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE: Partner D#41 Sparse MoE-for-Traces Scaling, Output Coherence & Code-Completion Benchmark on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:5cd0e06e-3c46-4128-a8f8-60c0fa81cae1)

### Host L (`0/3` Parked)
- RAM: `3.76 / 15.92 GB` free (`76.4%` used). Ubuntu WSL2 hung on `/bin/true`; keep `0` active workers until explicit user restart/unblock.

---

## Wake #35 Priority Checklist & Standing Constraints
1. **Immediate Audit Queue (remaining 3 unaudited completed branches):**
   - `VPS-W21-CODEX-THREE-TIER-HARD-UNSATURATED` (`feat/three-tier-hard-unsaturated`, `3fbfb4f1`, freeze `279903ff`, VPS local `/home/clresearch/.t3/worktrees/test-model-thing/feat-three-tier-hard-un-10022606969cc68d`)
   - `VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB` (`feat/temporal-wiki-permuted-bpb`, `2008cfc0`, freeze `5057e4bd`, VPS local `/home/clresearch/.t3/worktrees/test-model-thing/feat-temporal-wiki-perm-833734b8d2676771`)
   - `MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI` (`origin/feat/mlx-metal-strong-t0-temporal-wiki`, `045fb026`, freeze `32467c13`, audit on Host R)
   - Note local VPS branches pending push/sync to `origin`: `feat/self-localized-recurrent-titans`, `feat/titans-entity-free-surprisal-gate`, `feat/three-tier-hard-unsaturated`, `feat/temporal-wiki-permuted-bpb`, `feat/three-tier-unified-cl`, `feat/titans-entity-free-precision`, `feat/selective-lwf-16night-fresh10`, `feat/temporal-wiki-format-agnostic`, `feat/self-localized-order-sensitive`.
2. **Upstream Discussions Monitoring (Every Wake, Strictly Read-Only):**
   - Query `jrz97619761/test-model-thing` Discussions via PowerShell `gh api graphql` with GraphQL variables (`owner`, `name` — zero embedded quotes in `$q`), diff against [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md), log new partner ideas, and schedule/launch follow-up experiments (`D#47` heterogeneous activation-compressed DiLoCo next when slots open!). NEVER post/PR/comment on `upstream` without explicit user approval.
3. **Watchdog Schedule:** Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until **after `2026-12-01 17:00 PST / 20:00 EST / 19:00 CST`**, then raise interval to `45-60 min` and resume balanced 5-provider continual iteration.
4. **Never Touch Upstream:** NEVER push, PR, or comment on `jrz97619761/test-model-thing`; ops pushes ONLY to `origin swarm/ops`.
5. **Full-Access Policy:** Always verify `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` on every launch; never spawn `claude-fable-5-2`, `opencode`, or custom Antigravity subagents.
6. **Sol Codex Ultrafast Mode:** Always set `options.serviceTier = "ultrafast"` (alongside `reasoningEffort`) on all `codex` `gpt-6.2-sol` launches and active threads across Host R, VPS, and Host L, and verify via `t3_thread_configure`.
