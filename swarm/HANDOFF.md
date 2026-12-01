# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T15:05:30Z
- **Wake Count:** 2 (rotate orchestrator context every 6–10 wakes)
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, every **15 min** during Codex Sprint; next run `2026-12-01T15:07:14.471Z`)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`

## Linked Environments & TMT Projects
| Host | Environment ID | Project ID | Root Path | Enabled T3 Providers |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `codex`, `claudeAgent`, `cursor`, `opencode`, `antigravity` (cap <= 2 workers if free RAM 1.8–2.8 GB) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `codex`, `claudeAgent`, `cursor`, `opencode`, `antigravity` |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `codex`, `claudeAgent` (`cursor`/`opencode`/`antigravity` disabled) |
| **MacBook** | Pending owner card (`t3_environment_link`) | TBD upon link | TBD | Apple Silicon native MLX target |

## Verified WSL2 Test Environments (Host L)
- **Guaranteed CPU Baseline:** `/home/researcher/tmt-venv-cpu/bin/python` (`mlx[cpu] 0.32.5`, Python 3.12.3, `TMPDIR=/var/tmp`) -> **72 passed in 6.60s** on clean `experiments` (`7f6c319`).
- **CUDA 12 GPU Environment:** `/home/researcher/tmt-venv/bin/python` (`mlx 0.32.5` + `mlx-cuda-12 0.32.5`, `Device(gpu, 0)` RTX 2060 SUPER) using `CUDA_HOME=/home/researcher/tmt-cuda-home` (`nvidia-cuda-runtime-cu12` + `nvidia-cuda-cccl-cu12` headers) -> **5 passed in 33.77s** on `test/model/test_model.py`.

## Live Parallel Workers (9 Active Across L + R + VPS)
### Host L (2 Codex)
- [W1-CODEX-BATCH: Batched (B, T) Training & Block Contract](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:71429dbeab084dc20637554f309ae036e863c2ad853ab93c0cc1468cc7986fde) (`feat/batched-training`)
- [W1-CODEX-CLBENCH: Continual Learning Forgetting Benchmark & Multi-Seed Baselines](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:4ad13a8e6d766e0d08e38910cc3d8941d8df0ddbcfed233a6c0257fab1228ea0) (`feat/cl-forgetting-benchmark`)

### Host R (2 Codex + 1 Gemini + 1 Cursor/Grok)
- [R-W2-CODEX-GATED-TRACE: Input-Gated Online Trace Block (tmt1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:8e1c798ed94e50aa2e9a4eb855d93711ac5ab44398e357fe5ef5bd9c7c03fe9c) (`feat/gated-trace-block`, `gpt-6.2-sol xhigh`)
- [R-W2-CODEX-SLEEP-CONSOL: Wake-to-Sleep Consolidation & FormatControl](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d7ba2ca29162a5d9f5c3825870e708fc2f1517b7bb45db250a9b46bc24c6c075) (`feat/sleep-consolidation`, `gpt-6.2-sol high`)
- [R-W1-GEMINI-LINUX-CI: Linux/WSL MLX CUDA+CPU Install Script & Docs](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:e71dd6505c5e991a89faec8a9a2c9b15489c975b2b1695fb126b840f60e888c2) (`feat/linux-cuda-install`, `gemini-4-hydrogen medium`)
- [R-W2-GROK-MODERN-BLOCK: Gated DeltaNet & CMS Recurrent Blocks](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b105290e48897fbe632bd0a6eb6a664722d05262b559693591f6c2b6e939261) (`feat/gdn-cms-block`, `cursor/grok-4.7 high`)

### VPS (3 Codex)
- [VPS-W2-CODEX-MODULAR-CL: Revocable Modular Adapter Block](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:7262fb546607419c99af9e6df56f73e96fa7ace706a29e04537ef8a918de9cef) (`feat/modular-adapter-cl`, `gpt-6.2-sol xhigh`)
- [VPS-W2-CODEX-TBPTT-PROBES: TBPTT Mode & Recall/Tracking Probes](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4caab65b51fd36c7d8da382abde831551f8269cb6c65b08af0ff31b148c7a8a1) (`feat/tbptt-and-recall-probes`, `gpt-6.1-terra high`)
- [VPS-W2-CODEX-DILOCO-P2P: DiLoCo Multi-Peer & Robust Aggregation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:3ad950f5297376496d989f752574f9f4a42c720fbcfb3b34bb409302cd823148) (`feat/diloco-p2p-proto`, `gpt-6.2-sol high`)
