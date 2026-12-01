# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T15:42:30Z
- **Wake Count:** 5 (rotate orchestrator context every 6–10 wakes)
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, every **15 min** during Codex Sprint; raise to 45–60 min after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`

## Linked Environments, Provider Circuit-Breakers & Runtime Notes
| Host | Environment ID | Project ID | Root Path | Status |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `4.41 GB` free (`GATE: OK`, `0/3` heavy WSL active — keeping clear of wedged `wsl -e` launcher) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `opencode-go` **CIRCUIT-BROKEN** (monthly limit); `~/tmt-venv-cpu` + `/var/tmp/tmt-gated-gxx-74c392b3/bin` (`g++`) verified working (`82/82`, `83/83`, `80/80` tests pass!) |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `codex` & `claudeAgent`; `/home/clresearch/tmt-venv-cpu` verified; GitHub HTTPS push unavailable (keep local commits audited via `existing_worktree`) |
| **MacBook** | Pending owner approval card (`t3_environment_link`) | TBD upon link | TBD | Apple Silicon native MLX target |

## Approved Upstream PR Drafts Staged (DO NOT Open Upstream Without Owner Approval)
1. [swarm/pr-drafts/01-batched-training.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md) — `feat/batched-training` (`da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 97 CPU / 63 GPU, 131.6x GPU speedup).
2. [swarm/pr-drafts/02-sleep-consolidation.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/02-sleep-consolidation.md) — `feat/sleep-consolidation` (`53e7c53`) — **`APPROVE`** (`gemini-4-hydrogen`, 82/82 tests).

## Live Parallel Workers, Audits & Remediations (14 Active Across R + VPS; 0 Heavy on Host L)
### Host R (6 Active)
- [R-W3-CODEX-INTEGRATED-CL-MATRIX: Unified Multi-Seed CL & Block Comparison Matrix](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:52a75da4-0c11-4d0f-81ac-31d9bc07a25b) (`feat/cl-integrated-matrix`, `codex/gpt-6.2-sol xhigh`)
- [R-W3-CODEX-TITANS-V2: Titans Conflict-Triggered Erase & Obsolete Reversal Ablation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:75f9da55-de22-4199-bebe-2c481c5f5f3f) (`feat/titans-conflict-erase`, `codex/gpt-6.2-sol xhigh`)
- [R-W3-CODEX-SLEEP-V2: Surprise-Gated Anchor KL for Wake-to-Sleep Consolidation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:2c065057-5567-4f62-a972-86836a619e22) (`feat/sleep-consolidation-v2`, `codex/gpt-6.2-sol xhigh`)
- [R-W2-CODEX-GATED-TRACE: Input-Gated Online Trace Block (tmt1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:8e1c798ed94e50aa2e9a4eb855d93711ac5ab44398e357fe5ef5bd9c7c03fe9c) (`feat/gated-trace-block`, remediating High `validate_runtime` NaN/Inf + docs)
- [R-AUDIT-GROK-LINUX-CI: Cross-Family Audit of feat/linux-cuda-install](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:03cf067e-c859-481e-8fce-c5851216ca13) (`cursor/grok-4.7 medium`)
- [R-AUDIT-GEMINI-PARALLEL-SWEEP: Cross-Family Audit of feat/parallel-sweep-runtime](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:5795489a-07a0-4651-a1af-9e23370698da) (`antigravity/gemini-4-hydrogen medium`)

### VPS (8 Active)
- [VPS-AUDIT-CLAUDE-CLBENCH: Cross-Family Audit of feat/cl-forgetting-benchmark](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:3c8a512e-b48a-4702-a60a-0158e390a068) (`claude-sonnet-5-5 high`)
- [VPS-AUDIT-CLAUDE-BPE-PERF: Cross-Family Audit of feat/bpe-merge-perf](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:92818f02-f8f3-4246-919f-c9c37a831711) (`claude-sonnet-5-5 high`, `existing_worktree`)
- [VPS-AUDIT-CLAUDE-TITANS: Cross-Family Audit of feat/titans-ttt-block](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d9e6ae87-fab4-4d3e-9904-75e9308ac804) (`claude-sonnet-5-5 high`)
- [VPS-AUDIT-CLAUDE-TBPTT: Cross-Family Audit of feat/tbptt-and-recall-probes](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:31c67e57-e033-4831-a04c-d9de1ef94d10) (`claude-sonnet-5-5 medium`, `existing_worktree`)
- [VPS-REAUDIT-CLAUDE-MODULAR-CL: Re-Audit of feat/modular-adapter-cl](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:3242f16e-48e1-4b4e-acd5-0cbc03d977c2) (`claude-sonnet-5-5 medium`, `existing_worktree`)
- [VPS-REAUDIT-CLAUDE-DILOCO: Re-Audit of feat/diloco-p2p-proto](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:36bb583f-1fdb-46e9-9469-273423f41516) (`claude-sonnet-5-5 medium`, `existing_worktree`)
- [VPS-AUDIT-CODEX-GDN-CMS: Cross-Family Audit of feat/gdn-cms-block](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:52837a4c-cf5f-41aa-9268-eca29c9c5f55) (`codex/gpt-6.2-sol high`)
- [VPS-W3-CODEX-STREAMING-DATA: Streaming ByteFiles & Resumable Corpus Iteration](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:2053c7a8-a047-46e9-87df-711bc5113d4e) (`codex/gpt-6.2-sol high`)
