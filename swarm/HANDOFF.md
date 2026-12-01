# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T16:30:00Z
- **Wake Count:** 8 *(note: consider clean context rotation at Wake 8–10; state serialized below)*
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, every **15 min** during Codex Sprint; raise to 45–60 min after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`

## Key Scientific Insights Driving Wave 5
1. **3-Tier Memory Validated Mechanistically, Caught "Noisy-TV":** `feat/three-tier-memory-bridge` (`bf0060e`) proved `live - reset M` drops wake recall **`+64.58 pp`** (0 slow updates) and Tier-3 sleep transfers **`+66.67 pp`** into slow weights (`M=0`), but raw surprise wrote `100%` rare chatter and `29.9%` routine chatter -> Wave 5 `feat/three-tier-learnability-gate` tests Learnability/Predictability-Gain + Recurrence gating & prior-balanced sleep.
2. **4-Night Consolidation Drift:** `feat/multisession-sleep-cl` (`ab5e16b`) dropped `S1` from `91.67% -> 45.83%` over 4 nights under sliding reservoir KL (below CE Replay `62.50%`) -> Wave 5 `feat/multisession-origin-anchor` tests frozen origin-night anchors + session-stratified eviction.
3. **Dreaming Sleep Needs Diversity + 25%-Buffer Controls:** `feat/sleep-dreaming-v3` (`197c40a`) showed pure dreaming collapsed to `3–8` unique contexts (`12.5%` prior), while `Hybrid + 25% Buffer` reached `66.67%/68.75%` -> Wave 5 `feat/sleep-dreaming-diverse` adds missing `25%-buffer-only` controls + deduplicated diverse dreaming.
4. **Scaled Benchmark:** `feat/scaled-arch-cl-bench` integrates `tmt0`, `tmt1`, `gdn` (`ccc6c33`), `cms` (`ccc6c33`), and `titans` (`290d3fb`) at matched `dim=128` scale with `>= 16` facts per partition.

## Linked Environments, Provider Circuit-Breakers & Runtime Notes
| Host | Environment ID | Project ID | Root Path | Status |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `4.39 GB` free (`GATE: OK`, `0/3` heavy WSL active — keeping clear of wedged `wsl -e` launcher) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `opencode-go` **CIRCUIT-BROKEN** (monthly limit); `~/tmt-venv-cpu` + `/var/tmp/tmt-gated-gxx-74c392b3/bin` (`g++`) + `/var/tmp/tmt-mlx-cache` verified working; NEVER `pip install` inside WSL1 |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `codex` & `claudeAgent`; `/home/clresearch/tmt-venv-cpu` passes natively; GitHub HTTPS push unavailable (local commits audited via `existing_worktree` or pushed via mirror) |
| **MacBook** | Pending owner approval card (not yet in `t3_environment_links`; do NOT re-call `t3_environment_link`) | TBD upon link | TBD | Apple Silicon native MLX target |

## Approved Upstream PR Drafts Staged (14 Staged — DO NOT Open Upstream Without Owner Approval)
1. [swarm/pr-drafts/01-batched-training.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md) — `feat/batched-training` (`da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 97 CPU / 63 GPU, 131.6x GPU speedup).
2. [swarm/pr-drafts/02-sleep-consolidation.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/02-sleep-consolidation.md) — `feat/sleep-consolidation` (`53e7c53`) — **`APPROVE`** (`gemini-4-hydrogen`, 82/82 tests).
3. [swarm/pr-drafts/03-parallel-sweep-runtime.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/03-parallel-sweep-runtime.md) — `feat/parallel-sweep-runtime` (`add8f3b`, Issue `#9`) — **`APPROVE`** (`gemini-4-hydrogen`, 0 Crit/High/Med/Low, 80/80 tests).
4. [swarm/pr-drafts/04-cl-forgetting-benchmark.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/04-cl-forgetting-benchmark.md) — `feat/cl-forgetting-benchmark` (`a16a474`) — **`APPROVE`** (`claude-sonnet-5-5`, 94/94 CPU + 6 GPU, 6 Med caveats).
5. [swarm/pr-drafts/05-tbptt-and-recall-probes.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/05-tbptt-and-recall-probes.md) — `feat/tbptt-and-recall-probes` (`3f8ada6`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 85/85 tests).
6. [swarm/pr-drafts/06-diloco-p2p-proto.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/06-diloco-p2p-proto.md) — `feat/diloco-p2p-proto` (`ead8e60`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 0 open findings, 106/106 tests).
7. [swarm/pr-drafts/07-modular-adapter-cl.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/07-modular-adapter-cl.md) — `feat/modular-adapter-cl` (`ee9a6f5`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 0 open findings, 84/84 tests).
8. [swarm/pr-drafts/08-bpe-merge-perf.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/08-bpe-merge-perf.md) — `feat/bpe-merge-perf` (`795b2d2`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 86/86 tests, 3 fuzz seeds, 2 Med caveats).
9. [swarm/pr-drafts/09-gated-trace-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/09-gated-trace-block.md) — `feat/gated-trace-block` (`b2ec8ad`) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 84/84 tests).
10. [swarm/pr-drafts/10-sleep-consolidation-v2.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/10-sleep-consolidation-v2.md) — `feat/sleep-consolidation-v2` (`02bc35c`, extends/supersedes #2) — **`APPROVE`** (`gemini-4-hydrogen`, 0 Crit/High/Med/Low, 93/93 tests).
11. [swarm/pr-drafts/11-linux-cuda-install.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/11-linux-cuda-install.md) — `feat/linux-cuda-install` (`b6daf29`) — **`APPROVE`** (`cursor/grok-4.7`, 0 Crit/High/Med/Low, 95/95 tests).
12. [swarm/pr-drafts/12-titans-ttt-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/12-titans-ttt-block.md) — `feat/titans-ttt-block` (`290d3fb`) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 87/87 tests, full reset-`M` attributions).
13. [swarm/pr-drafts/13-streaming-bytefiles.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/13-streaming-bytefiles.md) — `feat/streaming-bytefiles` (`eba00bf`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 97/97 tests, 1 Med portable-sig note).
14. [swarm/pr-drafts/14-cl-integrated-matrix.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/14-cl-integrated-matrix.md) — `feat/cl-integrated-matrix` (`fb04d6b`) — **`APPROVE`** (`claude-sonnet-5-5`, 146/146 tests, 3 Med caveats).

## Live Parallel Workers & Audits (12 Active Across R + VPS; 0 Heavy on Host L)
### Host R (6 Active)
- [R-W4-CODEX-JACK-DISTRACTION-BENCH: Jack's Focus-Distraction Forgetting Curve & Importance-Filtering Benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:77c8811f-90c2-4097-b455-b450b57610db) (`feat/jack-distraction-benchmark`, `codex/gpt-6.2-sol xhigh`)
- [R-W4-CODEX-TITANS-EPISODIC: Meta-Unrolled Titans Fast-Weight Episodic Memory (Frozen Slow Weights)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d867d035-d008-4724-b46f-667f8be7c23d) (`feat/titans-episodic-meta`, `codex/gpt-6.2-sol xhigh`)
- [R-AUDIT-GEMINI-MULTISESSION: Cross-Family Audit of feat/multisession-sleep-cl](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:f1ace98f-6090-4660-a975-d3d7ef3f6b0b) (`antigravity/gemini-4-hydrogen`, auditing `ab5e16b`)
- [R-W5-CODEX-3TIER-LEARNABILITY: 3-Tier Memory v2 — Learnability/Recurrence Gating (Noisy-TV Fix) + Prior-Balanced Sleep](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:73068720-af2b-47fd-8cd1-b90fd83a9ef6) (`feat/three-tier-learnability-gate`, `codex/gpt-6.2-sol xhigh`)
- [R-W5-CODEX-MULTISESSION-V2: 4-Night Origin-Anchored & Stratified Multi-Session Sleep Consolidation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:4c83e8e0-e7ef-4ff9-8c4e-2bc74b30553c) (`feat/multisession-origin-anchor`, `codex/gpt-6.2-sol xhigh`)
- [R-W5-CODEX-SCALED-ARCH-BENCH: Scaled (dim=128) Matched-Param Architecture & CL Comparison (tmt0/tmt1/gdn/cms/titans)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:6559438b-9e6a-4047-ad03-fe2dd7fcb59b) (`feat/scaled-arch-cl-bench`, `codex/gpt-6.2-sol xhigh`)

### VPS (6 Active)
- [VPS-W4-CODEX-EWC-LWF-BASELINES: Online EWC (Diagonal Fisher) & Buffer-Free LwF Baselines on CL Matrix](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c54f183b-77c0-4b2e-a983-310ffb5365cf) (`feat/cl-regularization-baselines`, `codex/gpt-6.2-sol xhigh`)
- [VPS-REAUDIT-CODEX-GDN-CMS: Re-Audit of feat/gdn-cms-block](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:293e207a-254b-421d-b93b-cfd6fe6cb17a) (`codex/gpt-6.2-sol high`, re-auditing `ccc6c33`)
- [VPS-AUDIT-CLAUDE-BATCH-VEC: Cross-Family Audit of feat/batched-vectorized-trace](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4a8043ae-a35d-4f24-9a9f-c04b5fa01a9f) (`claude-sonnet-5-5 high`, `existing_worktree` @ `5ab99a2`)
- [VPS-AUDIT-CLAUDE-3TIER: Cross-Family Audit of feat/three-tier-memory-bridge](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:408237b3-ff92-4ad6-9671-978218bb1d38) (`claude-sonnet-5-5 medium`, auditing `bf0060e`)
- [VPS-W5-CODEX-DREAMING-V2: Diverse Generative Dreaming + Missing 25%-Buffer Control Ablation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:48cea37c-83ce-42dc-8e67-a9ed53ae11a4) (`feat/sleep-dreaming-diverse`, `codex/gpt-6.2-sol xhigh`)
- [VPS-W5-CODEX-STREAMING-PORTABILITY: Portable Corpus Signatures & Forged-Header Hardening](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:7cbf52b6-116c-4c4c-be08-7833372aff0f) (`feat/streaming-portable-sig`, `codex/gpt-6.2-sol high`)
