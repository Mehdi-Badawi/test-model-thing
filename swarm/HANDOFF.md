# TMT Continuous Swarm — Operator Handoff (Wake #35)

> **Updated:** 2026-12-01 ~17:38 CST (`23:38 UTC`) | **Ops Branch:** `swarm/ops` (`Mehdi-Badawi/test-model-thing-ops`, never touch `upstream`)
> **Codex Sprint Deadline:** **`2026-12-01 17:00 PST / 20:00 EST / 19:00 CST`** (`7:00 PM CST`; watchdog stays at `15 min`, then raise to `45-60 min`)
> **Fleet Capacity (`14/14` Active, ALL `runtimeMode: "full-access"`, ALL active `gpt-6.2-sol` verified on `serviceTier: "ultrafast"`):** **Host R `6/6`** | **VPS `6/6`** | **MacBook Air `2/2` (Metal GPU `gpt-6.1-terra`)** | **Host L `0/3`** (`3.66 / 15.92 GB` free RAM, `77.0%` used; Ubuntu WSL2 hung on `/bin/true` — parked awaiting user restart)
> **Total Staged PR Drafts:** **`79`** (`#79` staged in Wake #35; all local-draft ONLY — never open on `jrz97619761/test-model-thing` without explicit owner approval)
> **Upstream Discussions Tracking:** [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md) (`jrz97619761/test-model-thing`, last checked `2026-12-01T23:32Z` with `0` new updates; strictly read-only monitoring every wake; 4 Wave 23 partner-idea experiments active from `D#51`, `D#49`, `D#52`, `D#41`)

---

## Newly Cleared PR Draft in Wake #35 (`#79`)
1. **[79-titans-entity-free-surprisal-gate.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/79-titans-entity-free-surprisal-gate.md)** — `feat/titans-entity-free-surprisal-gate` (`0551a085`, freeze `bc46a8d9`, VPS local pending push/sync): **`APPROVED`** (`VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE`, `0` Crit / `0` High / `0` Med / `3` non-blocking Low; **`218 passed, 0 failed, 0 skipped in 77.63s`** VPS CPU; pure-Python independent recomputation of `8,448`-point dev grid, `+19.83 pp` / `+18.03 pp` F1 vs gate-off, `134->0` / `309->4` novel false flags, `beta=1.0` active erasure, `0.0` drift across `224+84` arm-nights, and `dev.json` `3d22be79...fb74` / `held-out.json` `4e62fe11...2306` SHA-256 digests).

## Audit Findings & Newly Completed Runs Harvested in Wake #35
1. **`VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE` -> `APPROVED WITH RESERVATIONS` (`0` Crit/High, `1` Med, `3` Low; `159 passed in 167.27s`):** Independently recomputed all `8` SHA-256 digests and `7` Student-t CIs (`-0.8642 [-1.2268, -0.5016]` Salience − DF drift); flagged `M1` (seed-11 hard-argmax diagnostic not backed by persisted artifact) -> docs-only remediation **`VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE`** running now.
2. **`VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4` (BREAKTHROUGH)** — `feat/temporal-wiki-multi-shift-t4` (`e62cc352`, freeze `ac4e840a`, VPS local; `147 passed in 436.68s`): `17,955 B` peak (`13.846%` CE / `0.457%` Full KL) beat row-matched `Joint CE Online` on all 3 T4 metrics (`61.67%` unch `+36.46 pp`, `57.36%` rev `+9.72 pp`, `58.75%` re-rev `+14.79 pp`, unseen BPB `5.425`) -> **Claude audit active**.
3. **`R-W21-CODEX-UNIFIED-CL-SUITE-V4`** — `origin/feat/integrated-cl-suite-v4-selective-lwf` (`6edf1684`, freeze `61527b1a`; `269 passed in 657.85s` Host R WSL1 CPU): reverse-merge byte-identical, `320/320` `0.0` detach deltas, honest 2-epoch separation favoring `CE Replay` -> **Claude audit active**.
4. **`R-W22-CODEX-TITANS-WAKE-TO-SLEEP-TRANSFER`** — `origin/feat/titans-wake-to-sleep-transfer` (`ac86e618`, freeze `18c2efca`; `205 passed in 177.74s` Host R WSL1 CPU): `98.75%` / `98.78%` morning latest (narrowed gap `6.64`/`3.91 pp` vs Wave 16, `+15.63 pp` 4N rev, `224/224` `0.0` drift; trails scoped `Online` `100%`/`99.83%`) -> **Claude audit active**.
5. **`MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL` & `MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE`** stopped after scaffolding generators/primitives (`8` focused / `321` Metal tests; `303` Metal & CPU tests); **both resumed in-place (`ordinal: 2`)** to complete full benchmarks, freeze commits, held-out runs, and `origin` pushes.

---

## Active 14-Thread Fleet (`full-access`)

### Host R (`6/6`, Windows Host R + WSL1 CPU)
1. [R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER: Read-Only Cross-Family Audit of Token-Level MaxSim Prose Router 479e276 (Freeze a97cfc4)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:80b4b902-d111-46c1-9062-351b45859768)
2. [R-AUDIT-CLAUDE-UNIFIED-CL-SUITE-V4: Read-Only Cross-Family Audit of Unified CL Suite v4 6edf168 (Freeze 61527b1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:91bef09e-c9f5-488e-9b89-d0ca0b417dec)
3. [R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER: Read-Only Cross-Family Audit of Calibrated Wake-to-Sleep Consolidation ac86e61 (Freeze 18c2efc)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a7ebcbc3-521a-4d9d-bfc7-f53b585320b3)
4. [R-W21-CODEX-R10-STABILITY-MULTITOKEN: Seed-Stable R10 Content Gate, Mixed-Chatter Fix & Multi-Token Wrapper Generalization](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9df42a6e56c6e9850718bcc9afe448e2b3da0f172cf05abb3ff6a5f2c2b6e504)
5. [R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT: General BPE Prose R11 Conflict Gate (Single-Occurrence Wrong & Contested Legitimate Edits, 6 Fresh Seeds)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b3d60603051446314314d82332ab710bc6c26f6b8c50849c6197d919e432f2e8)
6. [R-W22-CODEX-ADAPTER-OOD-NEAR-COLLISION: Cosine-Margin Distributions, AUROC & Near-Collision Trained-Embedding OOD Calibration](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:4822e67c045f3397015314ea5c2babcea9cccd30f805612a4ed4349bc456fd51)

### VPS (`6/6`, Linux CPU)
7. [VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4: Read-Only Cross-Family Audit of 4-Shift TemporalWiki Breakthrough e62cc35 (Freeze ac4e840)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d90294eb-79db-4da7-85c2-f87801298a22)
8. [VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED: Read-Only Cross-Family Audit of Non-Saturated 8/16-Night 3-Tier Unified CL 3fbfb4f (Freeze 279903f)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:9bf25bb0-d4e0-43b2-8895-d806eaea3ee6)
9. [VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE: Docs-Only Remediation of Claude M1 & Audit Provenance Preserving Freeze f15ce92](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:1c2f5182-0058-4bec-a5b0-da8ec22c0054)
10. [VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF: 32-Night Triple-Revision & Multi-Arch (tmt0/gdn/cms) Selective Rolling LwF Separation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4855e094a8a8b4b3b1cd244efdf128b8ed9ae3519fc277c64fa3a2c2537ccabc)
11. [VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER: Partner D#51 Decoupled DiffusionBlocks vs End-to-End Backprop Across Non-Transformer TMT Blocks (tmt0/tmt1/gdn/cms)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:84917a43-b97f-4b0e-a1e4-ce5cc19ef8da)
12. [VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS: Partner D#49 Local-Recurrence Titans Starvation Test, CMS-FFN Augmentation & Self-Modifying Titans (SMT)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:6e693828-8a62-4a06-9a74-b496a306d8de)

### MacBook Air (`2/2`, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
13. [MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL: Partner D#52 Function-Definition Long-Range Recall Benchmark (Base vs Raw-Text Index vs Summary Tree vs Internal Robin Module) on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c)
14. [MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE: Partner D#41 Sparse MoE-for-Traces Scaling, Output Coherence & Code-Completion Benchmark on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:5cd0e06e-3c46-4128-a8f8-60c0fa81cae1)

### Host L (`0/3` Parked)
- RAM: `3.66 / 15.92 GB` free (`77.0%` used). Ubuntu WSL2 hung on `/bin/true`; keep `0` active workers until explicit user restart/unblock.

---

## Wake #36 Priority Checklist & Standing Constraints
1. **Immediate Audit Queue (remaining 2 unaudited completed branches):**
   - `VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB` (`feat/temporal-wiki-permuted-bpb`, `2008cfc0`, freeze `5057e4bd`, VPS local `/home/clresearch/.t3/worktrees/test-model-thing/feat-temporal-wiki-perm-833734b8d2676771`)
   - `MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI` (`origin/feat/mlx-metal-strong-t0-temporal-wiki`, `045fb026`, freeze `32467c13`, audit on Host R)
   - Also check `VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE` -> Claude final re-audit -> PR Draft `#80`!
   - Note local VPS branches pending push/sync to `origin`: `feat/temporal-wiki-multi-shift-t4`, `feat/self-localized-recurrent-titans`, `feat/titans-entity-free-surprisal-gate`, `feat/three-tier-hard-unsaturated`, `feat/temporal-wiki-permuted-bpb`, `feat/three-tier-unified-cl`, `feat/titans-entity-free-precision`, `feat/selective-lwf-16night-fresh10`, `feat/temporal-wiki-format-agnostic`, `feat/self-localized-order-sensitive`.
2. **Upstream Discussions Monitoring (Every Wake, Strictly Read-Only):**
   - Query `jrz97619761/test-model-thing` Discussions via PowerShell `gh api graphql` with GraphQL variables (`owner`, `name` — zero embedded quotes in `$q`), diff against [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md), log new partner ideas, and schedule/launch follow-up experiments (`D#47` heterogeneous activation-compressed DiLoCo next when slots open!). NEVER post/PR/comment on `upstream` without explicit user approval.
3. **Watchdog Schedule:** Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until **after `2026-12-01 17:00 PST / 20:00 EST / 19:00 CST`**, then raise interval to `45-60 min` and resume balanced 5-provider continual iteration.
4. **Never Touch Upstream:** NEVER push, PR, or comment on `jrz97619761/test-model-thing`; ops pushes ONLY to `origin swarm/ops`.
5. **Full-Access Policy:** Always verify `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` on every launch; never spawn `claude-fable-5-2`, `opencode`, or custom Antigravity subagents.
6. **Sol Codex Ultrafast Mode:** Always set `options.serviceTier = "ultrafast"` (alongside `reasoningEffort`) on all `codex` `gpt-6.2-sol` launches and active threads across Host R, VPS, and Host L, and verify via `t3_thread_configure`.
