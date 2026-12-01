# TMT Continuous Swarm — Operator Handoff (Wake #34)

> **Updated:** 2026-12-01 ~17:02 CST (`23:02 UTC`) | **Ops Branch:** `swarm/ops` (`Mehdi-Badawi/test-model-thing-ops`, never touch `upstream`)
> **Fleet Capacity (`14/14` Active, ALL `runtimeMode: "full-access"`):** **Host R `6/6`** | **VPS `6/6`** | **MacBook Air `2/2` (Metal GPU `gpt-6.1-terra`)** | **Host L `0/3`** (`3.76 / 15.92 GB` free RAM, `76.4%` used; Ubuntu WSL2 hung on `/bin/true` — parked awaiting user restart)
> **Total Staged PR Drafts:** **`77`** (`#73–#77` staged in Wake #34; all local-draft ONLY — never open on `jrz97619761/test-model-thing` without explicit owner approval)

---

## Newly Cleared PR Drafts in Wake #34 (`#73–#77`)
1. **[73-jack-r10-content-gate.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/73-jack-r10-content-gate.md)** — `feat/jack-r10-content-gate` (`3ec32ce2`, freeze `35533a8`, pushed on `origin`): **`APPROVED`** (`R-REAUDIT-CLAUDE-R10-CONTENT-GATE`, `0` Crit/High/Med/Low, `7/7` closed; `110 passed, 0 failed in 326.86s (5:26)` Host R WSL1 CPU).
2. **[74-jack-bpe-prose-strong-base.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/74-jack-bpe-prose-strong-base.md)** — `feat/jack-bpe-prose-strong-base` (`eb253021`, freeze `d15fa59`, pushed on `origin`): **`APPROVED`** (`R-REAUDIT-CLAUDE-BPE-PROSE-STRONG`, `0` Crit/High/Med/Low, `7/7` closed; `110 passed, 0 failed in 339.22s (5:39)` Host R WSL1 CPU).
3. **[75-mlx-metal-temporal-wiki-dim512.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/75-mlx-metal-temporal-wiki-dim512.md)** — `feat/mlx-metal-temporal-wiki-dim512` (`e9d595d9`, freeze `0b074750`, pushed on `origin`, pre-freeze `.local` history squash note): **`APPROVED`** (`R-REAUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512`, `0` Crit/High/Med/Low, `4/4` closed; `277 passed, 0 failed, 0 skipped in 189.52s (0:03:09)` Host R WSL1 CPU; clean ref `221.86s`).
4. **[76-temporal-wiki-format-agnostic.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/76-temporal-wiki-format-agnostic.md)** — `feat/temporal-wiki-format-agnostic` (`49d9cd31`, freeze `1fa8e1f9`, VPS local pending push/sync): **`APPROVED`** (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC`, `0` Crit/High/Med/Low, `6/6` closed; `139 passed, 0 failed, 0 skipped in 220.43s (0:03:40)` VPS CPU).
5. **[77-self-localized-order-sensitive.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/77-self-localized-order-sensitive.md)** — `feat/self-localized-order-sensitive` (`704508ba`, freeze `0de11857`, VPS local pending push/sync): **`APPROVED`** (`VPS-REAUDIT-CLAUDE-ORDER-SENSITIVE-SELF-LOCALIZE`, `0` Crit/High/Med/Low, `5/5` closed; `154 passed, 0 failed, 0 skipped in 184.87s (0:03:04)` VPS CPU).

---

## Active 14-Thread Fleet (`full-access`)

### Host R (`6/6`, Windows Host R + WSL1 CPU)
1. [R-REAUDIT-CLAUDE-MLX-TRAINED-OOD-8NIGHT: Final Re-Audit of Docs & Test Remediation 1455bc1 (src/ Freeze 91759de)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:efed60b75e3bc87620ef5b669f283b73e95e83e8094b7153c0aeeb910df0ab38)
2. [R-W21-CODEX-R10-STABILITY-MULTITOKEN: Seed-Stable R10 Content Gate, Mixed-Chatter Fix & Multi-Token Wrapper Generalization](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9df42a6e56c6e9850718bcc9afe448e2b3da0f172cf05abb3ff6a5f2c2b6e504)
3. [R-W21-CODEX-UNIFIED-CL-SUITE-V4: Unified CL Suite v4 Integrating Selective Rolling LwF, Salience Micro-Replay & Tracked Merge CLI](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:6bb9ae2636d8a4015c735217b0f860e2b4f32e2cfa954c33fe3ca53cc24e791c)
4. [R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT: General BPE Prose R11 Conflict Gate (Single-Occurrence Wrong & Contested Legitimate Edits, 6 Fresh Seeds)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b3d60603051446314314d82332ab710bc6c26f6b8c50849c6197d919e432f2e8)
5. [R-W22-CODEX-TITANS-WAKE-TO-SLEEP-TRANSFER: Closing the Direct-Read Wake-to-Sleep Consolidation Transfer Gap (70% Wake -> Morning Weights)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:30671fa6c7292aea2fe3effaadfc43b6a698d415f6b2397787aaa2beaf05c4e1)
6. [R-W22-CODEX-ADAPTER-OOD-NEAR-COLLISION: Cosine-Margin Distributions, AUROC & Near-Collision Trained-Embedding OOD Calibration](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:4822e67c045f3397015314ea5c2babcea9cccd30f805612a4ed4349bc456fd51)

### VPS (`6/6`, Linux CPU)
7. [VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB: Permuted-Template Layout Stress & Prose-BPB-Preserving Salience Micro-Replay](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:85cc715fac963f826391ab788171a35ae8175754945fa68b0c280c1a19cf356c)
8. [VPS-W21-CODEX-THREE-TIER-HARD-UNSATURATED: Non-Saturated 8/16-Night 3-Tier Unified CL with OOD Chatter & Active Titans Separation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:83dd93b6f95892842e8edc2a20200f9d2839a967df0a0eb2b17455c88fbda3e3)
9. [VPS-W21-CODEX-RECURRENT-TITANS-SELF-LOCALIZE: Soft-Attention / Recurrent Titans Self-Localized Sleep Breaking the One-Hot DF Tie](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:26a6ac6cb3f8b5d83219fb778de94e40a3c2f1300947af8c4a0de770f8b4b448)
10. [VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF: 32-Night Triple-Revision & Multi-Arch (tmt0/gdn/cms) Selective Rolling LwF Separation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4855e094a8a8b4b3b1cd244efdf128b8ed9ae3519fc277c64fa3a2c2537ccabc)
11. [VPS-W22-CODEX-ENTITY-FREE-SURPRISAL-GATE: Dual-Signal Entity-Free Titans Conflict Detector Beating Gate-Off F1 & Exercising Active Beta>0 Erasure](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:6770e389e5511b9bd991d6e9d3e8865491f37489110720114d12ec5da8506344)
12. [VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4: 4-Shift (T0->T4) Continual TemporalWiki Salience Micro-Replay with Row-Matched Controls <=25 kB](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:5de26fb5f49315398ef194c2abed4f976d594603a2b7a47b8485d6fb1c077fab)

### MacBook Air (`2/2`, `darwin/arm64` Metal GPU, `gpt-6.1-terra`)
13. [MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI: Strong-T0 (>=75%) Disjoint-Template Metal BPE TemporalWiki dim=256/512 + Salience Micro-Replay](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:24e574b9323ef29daf99769260a43abceee757e08e3ed0bafe04b3e53e5a92ae)
14. [MAC-W21-CODEX-MLX-MAXSIM-PROSE-ROUTER: Background-Suppressed Token-Level MaxSim Contrastive Adapter Router for Multi-Token BPE Prose on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:23b85f4e364a4315fe142cb0475946c91a848dba0a986b5e58ca53bbaefd932b)

### Host L (`0/3` Parked)
- RAM: `3.76 / 15.92 GB` free (`76.4%` used). Ubuntu WSL2 hung on `/bin/true`; keep `0` active workers until explicit user restart/unblock.

---

## Wake #35 Priority Checklist & Standing Constraints
1. **Immediate Harvest Queue:**
   - Check `R-REAUDIT-CLAUDE-MLX-TRAINED-OOD-8NIGHT` -> PR Draft `#78` (`feat/mlx-metal-trained-ood-8night` at `1455bc19`).
   - Check Wave 20/21 Codex branches (`VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB`, `MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI`, `MAC-W21-CODEX-MLX-MAXSIM-PROSE-ROUTER`, `R-W21-CODEX-*`, `VPS-W21-CODEX-*`) -> launch cross-family Claude audits whenever frozen & passing!
   - Note local VPS branches pending push/sync to `origin`: `feat/three-tier-unified-cl`, `feat/titans-entity-free-precision`, `feat/selective-lwf-16night-fresh10`, `feat/temporal-wiki-format-agnostic`, `feat/self-localized-order-sensitive`.
2. **Watchdog Schedule:** Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until **after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`**, then raise interval to `45-60 min` and resume balanced 5-provider continual iteration.
3. **Never Touch Upstream:** NEVER push, PR, or comment on `jrz97619761/test-model-thing`; ops pushes ONLY to `origin swarm/ops`.
4. **Full-Access Policy:** Always verify `runtimeMode: "full-access"` via `t3_thread_list(includeSubagents=true)` on every launch; never spawn `claude-fable-5-2`, `opencode`, or custom Antigravity subagents.
5. **Sol Codex Ultrafast Mode:** Always set `options.serviceTier = "ultrafast"` (alongside `reasoningEffort`) on all `codex` `gpt-6.2-sol` launches and active threads across Host R, VPS, and Host L.
