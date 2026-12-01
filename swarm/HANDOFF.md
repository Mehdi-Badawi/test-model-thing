# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T16:04:00Z
- **Wake Count:** 6 *(reached 6-wake context-rotation window; state cleanly serialized here for immediate resumption)*
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, every **15 min** during Codex Sprint; raise to 45–60 min after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`

## Research Direction Alignment (Jack Zhang Reply)
- **Zero-API-Cost Standalone Scripts:** All benchmarks, models, and training workflows remain plain MLX/Python scripts runnable via `tmt` without LLM subscriptions.
- **Google Sleep Paper & 3-Tier Memory Hierarchy:** Working memory (recurrent trunk) -> Medium-term Titans memory with surprise gate -> Sleep consolidation (dreaming / replay KL) into slow weights.
- **Focus -> Distraction & Importance Filtering:** Wave 4 benchmarks directly measure forgetting curves over escalating distraction streams (`1x..10x`) plus chatter rejection.

## Linked Environments, Provider Circuit-Breakers & Runtime Notes
| Host | Environment ID | Project ID | Root Path | Status |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `4.34 GB` free (`GATE: OK`, `0/3` heavy WSL active — keeping clear of wedged `wsl -e` launcher) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `opencode-go` **CIRCUIT-BROKEN** (monthly limit); `~/tmt-venv-cpu` + `/var/tmp/tmt-gated-gxx-74c392b3/bin` (`g++`) + `/var/tmp/tmt-mlx-cache` verified working; NEVER `pip install` inside WSL1 |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `codex` & `claudeAgent`; `/home/clresearch/tmt-venv-cpu` passes natively (`88/88`, `106/106`); GitHub HTTPS push unavailable (keep local commits audited via `existing_worktree`) |
| **MacBook** | Pending owner approval card (not yet in `t3_environment_links`; do NOT re-call `t3_environment_link`) | TBD upon link | TBD | Apple Silicon native MLX target |

## Approved Upstream PR Drafts Staged (7 Staged, 2 Newly Approved Queued for Staging — DO NOT Open Upstream Without Owner Approval)
1. [swarm/pr-drafts/01-batched-training.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md) — `feat/batched-training` (`da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 97 CPU / 63 GPU, 131.6x GPU speedup).
2. [swarm/pr-drafts/02-sleep-consolidation.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/02-sleep-consolidation.md) — `feat/sleep-consolidation` (`53e7c53`) — **`APPROVE`** (`gemini-4-hydrogen`, 82/82 tests).
3. [swarm/pr-drafts/03-parallel-sweep-runtime.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/03-parallel-sweep-runtime.md) — `feat/parallel-sweep-runtime` (`add8f3b`, Issue `#9`) — **`APPROVE`** (`gemini-4-hydrogen`, 0 Crit/High/Med/Low, 80/80 tests).
4. [swarm/pr-drafts/04-cl-forgetting-benchmark.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/04-cl-forgetting-benchmark.md) — `feat/cl-forgetting-benchmark` (`a16a474`) — **`APPROVE`** (`claude-sonnet-5-5`, 94/94 CPU + 6 GPU, 6 non-blocking Med scientific caveats).
5. [swarm/pr-drafts/05-tbptt-and-recall-probes.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/05-tbptt-and-recall-probes.md) — `feat/tbptt-and-recall-probes` (`3f8ada6`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 85/85 tests, transparent negative smoke gains included).
6. [swarm/pr-drafts/06-diloco-p2p-proto.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/06-diloco-p2p-proto.md) — `feat/diloco-p2p-proto` (`ead8e60`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 0 open findings, 106/106 tests).
7. [swarm/pr-drafts/07-modular-adapter-cl.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/07-modular-adapter-cl.md) — `feat/modular-adapter-cl` (`ee9a6f5`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 0 open findings, 84/84 tests).

**Newly Approved During Wake #6 (Queue PR Drafts #8 and #9 on Wake #7):**
- `feat/bpe-merge-perf` (`795b2d2`, VPS local pending sync) — **`APPROVE`** (`claude-sonnet-5-5`, 86 passed in 2.81s, 3 fuzz seeds 0 mismatches, 2 non-blocking Med caveats: 17.8x sparse prose / 8.7x-9.9x real `.py` BPE / dense-random-50k regression).
- `feat/gated-trace-block` (`b2ec8ad`, `origin`) — **`APPROVE`** (`claude-sonnet-5-5` re-audit, 84 passed in 25.52s, 0 Crit/High/Med, 3 Low).

## Live Parallel Workers, Audits & Remediations (10 Active Across R + VPS; 0 Heavy on Host L)
### Host R (6 Active)
- [R-W1-GEMINI-LINUX-CI: Linux/WSL MLX CUDA+CPU Install Script & Docs](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:e71dd6505c5e991a89faec8a9a2c9b15489c975b2b1695fb126b840f60e888c2) (`feat/linux-cuda-install`, remediating Grok High `--benchmark` glob + `.gitattributes` LF + `# TMT_CUDA_HOME` / CLI validation)
- [R-W2-CODEX-TITANS: Titans / Test-Time Training Neural Memory Block](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:2d0ebf36-88f7-44a1-be13-e61b626fdac9) (`feat/titans-ttt-block`, remediating Claude High slow-weight vs `M` reset ablation + `checkpoint.save` validation)
- [R-W2-GROK-MODERN-BLOCK: Gated DeltaNet & CMS Recurrent Blocks](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b105290e48897fbe632bd0a6eb6a664722d05262b559693591f6c2b6e939261) (`feat/gdn-cms-block`, remediating Codex 2 High + 3 Med findings)
- [R-AUDIT-GEMINI-SLEEP-V2: Cross-Family Audit of feat/sleep-consolidation-v2](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:bfd52119-b455-4571-8b77-d266ab57cf6b) (`antigravity/gemini-4-hydrogen`, auditing `02bc35c`)
- [R-W4-CODEX-JACK-DISTRACTION-BENCH: Jack's Focus-Distraction Forgetting Curve & Importance-Filtering Benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:77c8811f-90c2-4097-b455-b450b57610db) (`feat/jack-distraction-benchmark`, `codex/gpt-6.2-sol xhigh`)
- [R-W4-CODEX-3TIER-BRIDGE: Jack's 3-Tier Memory Hierarchy (Working + Fast-Weight Titans + Sleep Consolidation)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:80457956-0be0-4f8d-a1c1-35543e1099af) (`feat/three-tier-memory-bridge`, `codex/gpt-6.2-sol xhigh`)

### VPS (4 Active)
- [VPS-AUDIT-CLAUDE-STREAMING-DATA: Cross-Family Audit of feat/streaming-bytefiles](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:9f85fbc8-0dc3-4e55-95e4-b4a8f5fb27e4) (`claude-sonnet-5-5 high`, `existing_worktree` @ `eba00bf`)
- [VPS-AUDIT-CLAUDE-MATRIX: Cross-Family Audit of feat/cl-integrated-matrix](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:adf1e1c0-8353-42ac-ba6f-982ac17bc950) (`claude-sonnet-5-5 high`, auditing `fb04d6b`)
- [VPS-W4-CODEX-DREAMING-SLEEP: Generative Dreaming vs Replay-Buffer Sleep Consolidation (Google Sleep Paper Prototype)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4b72cded-0dc0-403b-8f4f-d1c8159e2315) (`feat/sleep-dreaming-v3`, `codex/gpt-6.2-sol xhigh`)
- [VPS-W4-CODEX-BATCH-VECTORIZE: Vectorize Batched (B, T) Per-Token Trace Loop](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:db209aec-63ce-4b3a-9118-4be40bc58853) (`feat/batched-vectorized-trace`, `codex/gpt-6.2-sol high`)
