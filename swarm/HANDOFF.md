# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T14:52:30Z
- **Wake Count:** 1 (rotate orchestrator context every 6–10 wakes)
- **TMT Project ID:** `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`
- **Root Checkout (Keep Clean on `experiments`):** `C:\Users\15126\test-model-thing`
- **Ops Checkout (`swarm/ops`):** `C:\Users\15126\test-model-thing-ops`
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Dispatch Pattern (`t3_thread_launch`):** Always spawn workers via `t3_thread_launch` in `projectId="mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e"` with `workspaceStrategy={"type":"worktree","baseRef":"origin/experiments","startFromOrigin":true,"branch":"<branch>"}` and `delegatedFrom` pointing to this thread (`delegate_task` cannot cross projects from `"No project"`). Workers MUST pass `PYTHONPATH=./src` when running WSL pytest so imports resolve to their worktree instead of the root editable install.
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, every **15 min** during Codex Sprint; next run `2026-12-01T15:07:14.471Z`)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST` — keep 2 active slots saturated on Codex (`gpt-6.2-sol` `high`/`xhigh`, `gpt-6.1-terra` `high`) through reset, then raise watchdog to 45–60 min and continue balanced 5-provider continual iteration.

## Verified WSL2 Test Environments (Host L)
- **Guaranteed CPU Baseline:** `/home/researcher/tmt-venv-cpu/bin/python` (`mlx[cpu] 0.32.5`, Python 3.12.3, `TMPDIR=/var/tmp`) -> **72 passed in 6.60s** on clean `experiments` (`7f6c319`).
- **CUDA 12 GPU Environment:** `/home/researcher/tmt-venv/bin/python` (`mlx 0.32.5` + `mlx-cuda-12 0.32.5`, `Device(gpu, 0)` RTX 2060 SUPER) using `CUDA_HOME=/home/researcher/tmt-cuda-home` (`nvidia-cuda-runtime-cu12` + `nvidia-cuda-cccl-cu12` headers) -> **5 passed in 33.77s** on `test/model/test_model.py`.

## Live Wave 1 Threads (`TMT (test-model-thing)`)
- [W1-CODEX-BATCH: Batched (B, T) Training & Block Contract](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:71429dbeab084dc20637554f309ae036e863c2ad853ab93c0cc1468cc7986fde) (`feat/batched-training`, `codex/gpt-6.2-sol` high)
- [W1-CODEX-CLBENCH: Continual Learning Forgetting Benchmark & Multi-Seed Baselines](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:launch:4ad13a8e6d766e0d08e38910cc3d8941d8df0ddbcfed233a6c0257fab1228ea0) (`feat/cl-forgetting-benchmark`, `codex/gpt-6.2-sol` high)

## Queued Queue (Next Open Slot / Wave 2)
- `W1-GEMINI-LINUX-CI` (`antigravity/gemini-4-hydrogen` `medium`, `feat/linux-cuda-install`) — queued for next slot / Host L RAM >= 2.5 GB
- Non-author cross-family audits for Wave 1 branches (`claudeAgent/claude-sonnet-5-5`, `opencode/opencode-go/glm-5.3-flash` variant `high`, `cursor/grok-4.7`)
- `W2-CODEX-GATED-TRACE` (`codex/gpt-6.2-sol` `xhigh`, `feat/gated-trace-block`)
- `W2-CODEX-SLEEP-CONSOL` (`codex/gpt-6.2-sol` `high`, `feat/sleep-consolidation`)
- `W2-GROK-MODERN-BLOCK` (`cursor/grok-4.7` `high`, `feat/gdn-cms-block`) / `W2-OPENCODE-GDN-CMS`
- `W2-CODEX-MODULAR-CL` (`codex/gpt-6.1-terra` `high`, `feat/modular-adapter-cl`)
