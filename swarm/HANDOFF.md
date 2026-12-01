# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T15:18:50Z
- **Wake Count:** 3 (rotate orchestrator context every 6–10 wakes)
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, every **15 min** during Codex Sprint)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`

## Linked Environments & TMT Projects
| Host | Environment ID | Project ID | Root Path | Enabled T3 Providers & Notes |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `codex`, `claudeAgent`, `cursor`, `opencode`, `antigravity`; free RAM `2.74 GB` (`GATE: CAUTION`, cap `<=2`); **normal `wsl -e` currently wedged** (avoid heavy Host L WSL/GPU launches until checked/recovered) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `codex`, `claudeAgent`, `cursor`, `opencode`, `antigravity`; NOTE: Host R WSL is **WSL1** with IPv6-only DNS in `/etc/resolv.conf` so PyPI DNS fails inside WSL1 (check whether Windows Python or WSL1 DNS needs handling if workers lack `mlx`) |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `codex`, `claudeAgent` (`cursor`/`opencode`/`antigravity` disabled); `/home/clresearch/tmt-venv-cpu` verified working; **GitHub HTTPS push unavailable on VPS** (workers keep clean local commits for VPS-local audit & later sync) |
| **MacBook** | Pending owner card (`t3_environment_link`) | TBD upon link | TBD | Apple Silicon native MLX target |

## Completed Branches (Pending Cross-Family Audit / Next Action)
1. **`feat/batched-training`** (Host L `W1-CODEX-BATCH`, pushed `origin` @ `da6a211cbc5a7a52b2cb21a5573f3be2b72eb4ee`): 97 CPU + 63 GPU tests pass; **131.6x GPU throughput** at `(32, 16)`. Audit active: `[VPS-AUDIT-CLAUDE-BATCH: Cross-Family Audit of feat/batched-training](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:fe7b9067-a20b-4adc-a92d-5cf3423e70cb)`.
2. **`feat/cl-forgetting-benchmark`** (Host L `W1-CODEX-CLBENCH`, pushed `origin` @ `a16a47406bfe815c15771cbcaa1c6451b69b7635`): 94 CPU + 6 GPU tests pass; 3-seed R0-R3 + FormatControl completed (`104.95s`). Audit active: `[R-AUDIT-OPENCODE-CLBENCH: Cross-Family Audit of feat/cl-forgetting-benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:22de1af5-ca8c-45ba-835c-b76f78e59816)`.
3. **`feat/modular-adapter-cl`** (VPS `VPS-W2-CODEX-MODULAR-CL`, local commit `852a83e29211a590edfdb117cebeccee78527da5` in `/home/clresearch/.t3/worktrees/test-model-thing/feat-modular-adapter-cl-4b0b6f9d400c7c38`): 81 CPU tests pass; `0.000` vs `8.297` nats unrelated-B NLL forgetting. Audit active in `existing_worktree`: `[VPS-AUDIT-CLAUDE-MODULAR-CL: Cross-Family Audit of feat/modular-adapter-cl](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:85b779ab-966d-40dc-a9b9-630d8fb93f47)`.
4. **`feat/diloco-p2p-proto`** (VPS `VPS-W2-CODEX-DILOCO-P2P`, local commit `bd8e7a4d8a6dd2d81d3eaf7e1c30346c026d25e3` in `/home/clresearch/.t3/worktrees/test-model-thing/feat-diloco-p2p-proto-a4cb2b851f111c29`): 81 CPU tests pass; `3.98x` int8 compression + Byzantine robustness. Audit active in `existing_worktree`: `[VPS-AUDIT-CLAUDE-DILOCO: Cross-Family Audit of feat/diloco-p2p-proto](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:ee8160a9-5151-493c-b7f6-a7f4ef932001)`.
5. **`feat/linux-cuda-install`** (Host R `R-W1-GEMINI-LINUX-CI`, pushed `origin` @ `769aedf57effece609fe629fa75fe1da743aa031`): `bash -n`, `--dry-run`, wheel `commands.md`, and 9/9 `test_linux_scripts.py` checks passed in WSL1; full 72-test pytest + cross-family audit (`cursor/grok-4.7` or `codex` on VPS/Host L) still needed on a host with working DNS + `mlx`.

## Live Parallel Workers & Audits (10 Active Across R + VPS; 0 Active on Host L)
### Host R (5 Active)
- [R-W2-CODEX-GATED-TRACE: Input-Gated Online Trace Block (tmt1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:8e1c798ed94e50aa2e9a4eb855d93711ac5ab44398e357fe5bd9c7c03fe9c) (`feat/gated-trace-block`, `codex/gpt-6.2-sol xhigh`; note `origin/feat/gated-trace-block` pushed `abe1bda`, inspect completion next wake)
- [R-W2-CODEX-SLEEP-CONSOL: Wake-to-Sleep Consolidation & FormatControl](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d7ba2ca29162a5d9f5c3825870e708fc2f1517b7bb45db250a9b46bc24c6c075) (`feat/sleep-consolidation`, `codex/gpt-6.2-sol high`)
- [R-W2-GROK-MODERN-BLOCK: Gated DeltaNet & CMS Recurrent Blocks](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b105290e48897fbe632bd0a6eb6a664722d05262b559693591f6c2b6e939261) (`feat/gdn-cms-block`, `cursor/grok-4.7 high`)
- [R-AUDIT-OPENCODE-CLBENCH: Cross-Family Audit of feat/cl-forgetting-benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:22de1af5-ca8c-45ba-835c-b76f78e59816) (`opencode/opencode-go/glm-5.3-flash high`)
- [R-W2-CODEX-TITANS: Titans / Test-Time Training Neural Memory Block](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:2d0ebf36-88f7-44a1-be13-e61b626fdac9) (`feat/titans-ttt-block`, `codex/gpt-6.2-sol xhigh`)

### VPS (5 Active)
- [VPS-W2-CODEX-TBPTT-PROBES: TBPTT Mode & Recall/Tracking Probes](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4caab65b51fd36c7d8da382abde831551f8269cb6c65b08af0ff31b148c7a8a1) (`feat/tbptt-and-recall-probes`, upgraded to `codex/gpt-6.2-sol high`)
- [VPS-W2-CODEX-BPE-PERF: Fix BPE Merge Lag & Tokenizer Throughput](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:92cc33d5-57a9-4f95-b7f3-6348b2d1e2d8) (`feat/bpe-merge-perf`, `codex/gpt-6.2-sol high`)
- [VPS-AUDIT-CLAUDE-BATCH: Cross-Family Audit of feat/batched-training](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:fe7b9067-a20b-4adc-a92d-5cf3423e70cb) (`claudeAgent/claude-sonnet-5-5 high`)
- [VPS-AUDIT-CLAUDE-MODULAR-CL: Cross-Family Audit of feat/modular-adapter-cl](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:85b779ab-966d-40dc-a9b9-630d8fb93f47) (`claudeAgent/claude-sonnet-5-5 high`, `existing_worktree`)
- [VPS-AUDIT-CLAUDE-DILOCO: Cross-Family Audit of feat/diloco-p2p-proto](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:ee8160a9-5151-493c-b7f6-a7f4ef932001) (`claudeAgent/claude-sonnet-5-5 medium`, `existing_worktree`)
