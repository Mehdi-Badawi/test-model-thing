# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T16:12:00Z
- **Wake Count:** 7
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, every **15 min** during Codex Sprint; raise to 45–60 min after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`

## Research Direction Alignment (Jack Zhang Reply)
- **Zero-API-Cost Standalone Scripts:** All benchmarks, models, and training workflows remain plain MLX/Python scripts runnable via `tmt` without LLM subscriptions.
- **Google Sleep Paper & 3-Tier Memory Hierarchy:** Working memory (recurrent trunk) -> Medium-term Titans memory with surprise gate -> Sleep consolidation (dreaming / replay KL) into slow weights.
- **Focus -> Distraction & Importance Filtering:** Wave 4 benchmarks directly measure forgetting curves over escalating distraction streams (`1x..10x`), meta-unrolled episodic `M` retention, 4-night multi-session sleep, and buffer-free EWC/LwF comparisons.

## Linked Environments, Provider Circuit-Breakers & Runtime Notes
| Host | Environment ID | Project ID | Root Path | Status |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `4.10 GB` free (`GATE: OK`, `0/3` heavy WSL active — keeping clear of wedged `wsl -e` launcher) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `opencode-go` **CIRCUIT-BROKEN** (monthly limit); `~/tmt-venv-cpu` + `/var/tmp/tmt-gated-gxx-74c392b3/bin` (`g++`) + `/var/tmp/tmt-mlx-cache` verified working; NEVER `pip install` inside WSL1 |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `codex` & `claudeAgent`; `/home/clresearch/tmt-venv-cpu` passes natively; GitHub HTTPS push unavailable (keep local commits audited via `existing_worktree`) |
| **MacBook** | Pending owner approval card (not yet in `t3_environment_links`; do NOT re-call `t3_environment_link`) | TBD upon link | TBD | Apple Silicon native MLX target |

## Approved Upstream PR Drafts Staged (10 Staged — DO NOT Open Upstream Without Owner Approval)
1. [swarm/pr-drafts/01-batched-training.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md) — `feat/batched-training` (`da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 97 CPU / 63 GPU, 131.6x GPU speedup).
2. [swarm/pr-drafts/02-sleep-consolidation.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/02-sleep-consolidation.md) — `feat/sleep-consolidation` (`53e7c53`) — **`APPROVE`** (`gemini-4-hydrogen`, 82/82 tests).
3. [swarm/pr-drafts/03-parallel-sweep-runtime.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/03-parallel-sweep-runtime.md) — `feat/parallel-sweep-runtime` (`add8f3b`, Issue `#9`) — **`APPROVE`** (`gemini-4-hydrogen`, 0 Crit/High/Med/Low, 80/80 tests).
4. [swarm/pr-drafts/04-cl-forgetting-benchmark.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/04-cl-forgetting-benchmark.md) — `feat/cl-forgetting-benchmark` (`a16a474`) — **`APPROVE`** (`claude-sonnet-5-5`, 94/94 CPU + 6 GPU, 6 non-blocking Med scientific caveats).
5. [swarm/pr-drafts/05-tbptt-and-recall-probes.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/05-tbptt-and-recall-probes.md) — `feat/tbptt-and-recall-probes` (`3f8ada6`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 85/85 tests, transparent negative smoke gains).
6. [swarm/pr-drafts/06-diloco-p2p-proto.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/06-diloco-p2p-proto.md) — `feat/diloco-p2p-proto` (`ead8e60`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 0 open findings, 106/106 tests).
7. [swarm/pr-drafts/07-modular-adapter-cl.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/07-modular-adapter-cl.md) — `feat/modular-adapter-cl` (`ee9a6f5`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 0 open findings, 84/84 tests).
8. [swarm/pr-drafts/08-bpe-merge-perf.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/08-bpe-merge-perf.md) — `feat/bpe-merge-perf` (`795b2d2`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 86/86 tests, 3 fuzz seeds 0 mismatches, 2 Med real-vocab caveats).
9. [swarm/pr-drafts/09-gated-trace-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/09-gated-trace-block.md) — `feat/gated-trace-block` (`b2ec8ad`) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 84/84 tests).
10. [swarm/pr-drafts/10-sleep-consolidation-v2.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/10-sleep-consolidation-v2.md) — `feat/sleep-consolidation-v2` (`02bc35c`, extends/supersedes #2) — **`APPROVE`** (`gemini-4-hydrogen`, 0 Crit/High/Med/Low, 93/93 tests, Pareto-dominates CE replay on `scoped_overlap`).

## Live Parallel Workers, Audits & Remediations (12 Active Across R + VPS; 0 Heavy on Host L)
### Host R (6 Active)
- [R-W2-GROK-MODERN-BLOCK: Gated DeltaNet & CMS Recurrent Blocks](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b105290e48897fbe632bd0a6eb6a664722d05262b559693591f6c2b6e939261) (`feat/gdn-cms-block`, remediating Codex 2 High + 3 Med findings)
- [R-REAUDIT-GROK-LINUX-CI: Re-Audit of feat/linux-cuda-install](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:cb564bcd-186e-457f-96a5-614b4d4b2728) (`cursor/grok-4.7 medium`, re-auditing `b6daf29`)
- [R-W4-CODEX-JACK-DISTRACTION-BENCH: Jack's Focus-Distraction Forgetting Curve & Importance-Filtering Benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:77c8811f-90c2-4097-b455-b450b57610db) (`feat/jack-distraction-benchmark`, `codex/gpt-6.2-sol xhigh`)
- [R-W4-CODEX-3TIER-BRIDGE: Jack's 3-Tier Memory Hierarchy (Working + Fast-Weight Titans + Sleep Consolidation)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:80457956-0be0-4f8d-a1c1-35543e1099af) (`feat/three-tier-memory-bridge`, `codex/gpt-6.2-sol xhigh`)
- [R-W4-CODEX-TITANS-EPISODIC: Meta-Unrolled Titans Fast-Weight Episodic Memory (Frozen Slow Weights)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d867d035-d008-4724-b46f-667f8be7c23d) (`feat/titans-episodic-meta`, `codex/gpt-6.2-sol xhigh`)
- [R-W4-CODEX-MULTISESSION-SLEEP: Multi-Session (4-Night) Sequential Continual Learning Benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:757c3c22-64fc-409a-87d9-d7bc58772f38) (`feat/multisession-sleep-cl`, `codex/gpt-6.2-sol xhigh`)

### VPS (6 Active)
- [VPS-AUDIT-CLAUDE-STREAMING-DATA: Cross-Family Audit of feat/streaming-bytefiles](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:9f85fbc8-0dc3-4e55-95e4-b4a8f5fb27e4) (`claude-sonnet-5-5 high`, `existing_worktree` @ `eba00bf`)
- [VPS-AUDIT-CLAUDE-MATRIX: Cross-Family Audit of feat/cl-integrated-matrix](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:adf1e1c0-8353-42ac-ba6f-982ac17bc950) (`claude-sonnet-5-5 high`, auditing `fb04d6b`)
- [VPS-REAUDIT-CLAUDE-TITANS: Re-Audit of feat/titans-ttt-block](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:5961165e-4312-4a23-9f61-c60b4a0258b4) (`claude-sonnet-5-5 medium`, re-auditing `290d3fb`)
- [VPS-W4-CODEX-DREAMING-SLEEP: Generative Dreaming vs Replay-Buffer Sleep Consolidation (Google Sleep Paper Prototype)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4b72cded-0dc0-403b-8f4f-d1c8159e2315) (`feat/sleep-dreaming-v3`, `codex/gpt-6.2-sol xhigh`)
- [VPS-W4-CODEX-BATCH-VECTORIZE: Vectorize Batched (B, T) Per-Token Trace Loop](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:db209aec-63ce-4b3a-9118-4be40bc58853) (`feat/batched-vectorized-trace`, `codex/gpt-6.2-sol high`)
- [VPS-W4-CODEX-EWC-LWF-BASELINES: Online EWC (Diagonal Fisher) & Buffer-Free LwF Baselines on CL Matrix](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c54f183b-77c0-4b2e-a983-310ffb5365cf) (`feat/cl-regularization-baselines`, `codex/gpt-6.2-sol xhigh`)
