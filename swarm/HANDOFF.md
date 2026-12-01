# TMT Swarm Handoff (Wake #19 — `2026-12-01T19:13:00Z`)

## 1. Repository & Operational Rules
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin` branch `swarm/ops`)
- **Code Repo:** `C:\Users\15126\test-model-thing` (`origin`: `Mehdi-Badawi/test-model-thing`)
- **HARD SAFETY RULE:** **NEVER** push, open PRs, or comment on `upstream` (`jrz97619761/test-model-thing`). Push ONLY to fork `origin` (`Mehdi-Badawi/test-model-thing`). All PR drafts in `swarm/pr-drafts/` stay local for owner review.
- **Watchdog Cron (`scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7`):** Leave untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
- **Host Safety & Provider Options:**
  - Host L headroom check: `powershell -NoProfile -File C:\Users\15126\test-model-thing-ops\swarm\check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3` (currently `3.65 GB` free, `1/3` active for lightweight remediation; sequential WSL2 pytest: `wsl -d Ubuntu -- env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/researcher/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider`).
  - Host L PowerShell 5.1: ALWAYS use `;` (never `&&`), never bare `python`, never `wsl -e`, and read/write `SWARM-BOARD.jsonl` exclusively with .NET `UTF8` / `UTF8Encoding($false)` (never `Set-Content` or `Out-File`).
  - Host R WSL1 recipe: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (never `pip install`).
  - VPS recipe: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (never `python -I`, never `pip install`, never `git push`).
  - MacBook Air (`darwin/arm64` Metal GPU MLX): NEVER create venv inside repo (use shared `~/tmt-venv-mlx` outside repo if `mlx`/`pytest` not in default `python3`); verify `Device(gpu, 0)`; currently `codex` is authenticated (`claudeAgent` unauthenticated, others disabled); cap fanless laptop at `<=2` concurrent workers.
  - **Standing Codex Model Rule:** ALWAYS use `gpt-6.2-sol` / `gpt-6.2-astra` for Codex `sol`/`astra` models (NEVER `6.1` `sol`/`astra`). Note: MacBook Air's `orchestrator_capabilities` lists `gpt-6.1-terra`, `gpt-6.1-sol`, and `gpt-6-astra` in its short list, yet `t3_thread_configure` accepts `gpt-6.2-sol` (`{"reasoningEffort":"xhigh"}`) directly on MacBook Air as well — pass `gpt-6.2-sol` / `gpt-6.2-astra` explicitly on all hosts!
  - `modelSelection.options`: `codex/gpt-6.2-sol` / `codex/gpt-6.2-astra` -> `{"reasoningEffort":"xhigh"|"high"}`; `claudeAgent/claude-sonnet-5-5` -> `{"effort":"high"|"medium"}`; `antigravity/gemini-4-hydrogen` -> `{"thought_level":"medium"}`; `cursor/grok-4.7` -> `{"reasoning_effort":"medium"}`. (`opencode-go` circuit-broken.)

## 2. Linked Environments (`t3_environment_links`) — All 4 Hosts Active (`15` Workers)
- **Host L (`DESKTOP-RQ4U46R` fallback local):** `f15dd948-e46f-4ee0-9913-2ea337974780` | project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `1/3` active (`3.65 GB` free RAM)
- **Host R (`DESKTOP-RQ4U46R`):** `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6/6` active
- **VPS (`srv1910071`):** `f0a6662e-c1c4-40e0-a011-9cfe95483785` | project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6/6` active
- **MacBook Air (`Mehdi’s MacBook Air`, `darwin/arm64`):** `96b0305f-4135-48fe-b9c5-766041200d08` | project `mcp:9809a8a2-e205-4373-863d-709b05d46c44` (`/Users/mehdibadawi/test-model-thing`) | **`2/2` active native Metal GPU MLX Codex workers!** (`claudeAgent` still needs `claude auth login` if cross-family audits are later desired on Mac, otherwise cross-family Claude audits run on VPS/Host R once branches push to `origin`.)

## 3. What Changed in Wake #19
- **MacBook Air Went Live with 2 Apple Silicon Metal GPU MLX Codex Workers (`gpt-6.1-terra` & `gpt-6.2-sol`, upgraded live via `t3_thread_configure`)** (`MAC-W13-CODEX-MLX-SCALED-DIM256` + `MAC-W13-CODEX-MLX-TITANS-METAL`).
- **2 New Approved PR Drafts Staged (`#44` & `#45` -> `45` Total):**
  - **[PR Draft #44](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/44-selective-lwf-8night-revisions.md)** (`origin/feat/selective-lwf-8night-revisions` @ `d71bcd5`, freeze `57c6534`): **`APPROVE`** via `VPS-AUDIT-CLAUDE-SELECTIVE-LWF` (`176 passed in 313.81s`, `0` Crit/High, `2` Med `M1` comparator / `M2` Hybrid tradeoff, `4` Low).
  - **[PR Draft #45](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/45-jack-adversarial-importance-gate.md)** (`origin/feat/jack-adversarial-importance-gate` @ `14bfdaa`, freeze `466f89f`): **`APPROVE`** via `VPS-AUDIT-CLAUDE-JACK-HARD-GATE` (`98 passed in 328s`, `0` Crit/High, `3` Med `M1–M3`, `4` Low; Hard `10x` `96.67/66.67/100/98.98/98.58%` + upfront Std `10x`/`5x` regressions).
- **1 Re-Audit Remediation Launched on Host L (`1/3`):**
  - `VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE` returned **`CHANGES_REQUESTED`** on `b7a36ea` (`95 passed in 328.76s`, `0` Crit/High, `1` Med `M1` cross-platform variance wording `"vary slightly"` understates up to `15 pp` single-seed / `7 pp` cohort mean / `0.044` IFR + `4` Low `L1–L4`; `H1`/state isolation/`25,920` steps & `1,386/1,494` counts exact) -> launched `L-W14-FIX-JACK-WAKE-GATE-M1` to patch & fast-forward push to `origin/feat/jack-distraction-wake-gate`.
- **3 Wave 14 Codex `xhigh` Sprints Launched on VPS (`6/6` slots):**
  - `VPS-W14-CODEX-16NIGHT-LWF-DRIFT`, `VPS-W14-CODEX-TITANS-CONFLICT-MULTISESSION`, `VPS-W14-CODEX-DISTRACTION-REAL-BPE`.
- **Branch Note:** `origin/feat/temporal-wiki-arch-dim128` pushed `6de07565e301e0c35bee9db627f56d78b71ee98a` while `R-W12-CODEX-TEMPORAL-WIKI-ARCH-128` is still finishing its turn — harvest & audit once `completed`.

## 4. Staged PR Drafts (`45` Total — DO NOT Open on `upstream` Without Owner Approval)
1. `01-batched-training.md` (`feat/batched-training`)
2. `02-sleep-consolidation.md` (`feat/sleep-consolidation`)
3. `03-parallel-sweep-runtime.md` (`feat/parallel-sweep-runtime`)
4. `04-cl-forgetting-benchmark.md` (`feat/cl-forgetting-benchmark`)
5. `05-tbptt-and-recall-probes.md` (`feat/tbptt-and-recall-probes`, local commit pending push/sync)
6. `06-diloco-p2p-proto.md` (`feat/diloco-p2p-proto`, local commit pending push/sync)
7. `07-modular-adapter-cl.md` (`feat/modular-adapter-cl`, local commit pending push/sync)
8. `08-bpe-merge-perf.md` (`feat/bpe-merge-perf`, local commit pending push/sync)
9. `09-gated-trace-block.md` (`feat/gated-trace-block`)
10. `10-sleep-consolidation-v2.md` (`feat/sleep-consolidation-v2`)
11. `11-linux-cuda-install.md` (`feat/linux-cuda-install`)
12. `12-titans-ttt-block.md` (`feat/titans-ttt-block`)
13. `13-streaming-bytefiles.md` (`feat/streaming-bytefiles`, local commit pending push/sync)
14. `14-cl-integrated-matrix.md` (`feat/cl-integrated-matrix`)
15. `15-multisession-sleep-cl.md` (`feat/multisession-sleep-cl`)
16. `16-three-tier-memory-bridge.md` (`feat/three-tier-memory-bridge`)
17. `17-batched-vectorized-trace.md` (`feat/batched-vectorized-trace`, local commit pending push/sync)
18. `18-jack-distraction-benchmark.md` (`feat/jack-distraction-benchmark`)
19. `19-sleep-dreaming-diverse.md` (`feat/sleep-dreaming-diverse`, local commit pending push/sync)
20. `20-streaming-portable-sig.md` (`feat/streaming-portable-sig`, local commit pending push/sync)
21. `21-gdn-cms-block.md` (`feat/gdn-cms-block`)
22. `22-titans-episodic-meta.md` (`feat/titans-episodic-meta`)
23. `23-three-tier-learnability-gate.md` (`feat/three-tier-learnability-gate`)
24. `24-bpe-largevocab-opt.md` (`feat/bpe-largevocab-opt`, local commit pending push/sync)
25. `25-multisession-recency-balanced.md` (`feat/multisession-recency-balanced`)
26. `26-titans-chunked-compiled.md` (`feat/titans-chunked-compiled`)
27. `27-buffer-free-lwf-ewc-sleep.md` (`feat/buffer-free-lwf-ewc-sleep`)
28. `28-checkpoint-finite-all.md` (`feat/checkpoint-finite-all`, local commit pending push/sync)
29. `29-meta-titans-3tier-sleep.md` (`feat/meta-titans-3tier-sleep`)
30. `30-three-tier-heldout-validation.md` (`feat/three-tier-heldout-validation`)
31. `31-lwf-sleep-pareto.md` (`feat/lwf-sleep-pareto`)
32. `32-cl-regularization-baselines.md` (`feat/cl-regularization-baselines`, local commit pending push/sync)
33. `33-meta-titans-multisession.md` (`feat/meta-titans-multisession`)
34. `34-three-tier-pareto-recovery.md` (`feat/three-tier-pareto-recovery`)
35. `35-scaled-lwf-arch-matrix.md` (`feat/scaled-lwf-arch-matrix` @ `f324053`, VPS local pending push/sync)
36. `36-jack-distraction-sleep-eval.md` (`feat/jack-distraction-sleep-eval` @ `0050d2c`)
37. `37-scaled-arch-cl-bench.md` (`feat/scaled-arch-cl-bench` @ `06b71d1`)
38. `38-modular-tbptt-cl-matrix.md` (`feat/modular-tbptt-cl-matrix` @ `70fe692`)
39. `39-titans-compiled-3tier-multisession.md` (`feat/titans-compiled-3tier-multisession` @ `a8ed2f3`)
40. `40-self-localized-titans-sleep.md` (`feat/self-localized-titans-sleep` @ `47083fa`, VPS local pending push/sync)
41. `41-three-tier-joint-lwf-pareto.md` (`feat/three-tier-joint-lwf-pareto` @ `c4ace72`, VPS local pending push/sync)
42. `42-rolling-lwf-8night-stress.md` (`feat/rolling-lwf-8night-stress` @ `9a2334a`)
43. `43-temporal-wiki-bpe-bench.md` (`feat/temporal-wiki-bpe-bench` @ `3279c83`, VPS local pending push/sync)
44. [`44-selective-lwf-8night-revisions.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/44-selective-lwf-8night-revisions.md) (`feat/selective-lwf-8night-revisions` @ `d71bcd5`)
45. [`45-jack-adversarial-importance-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/45-jack-adversarial-importance-gate.md) (`feat/jack-adversarial-importance-gate` @ `14bfdaa`)

## 5. Active 15-Thread Cluster Roster (4 Hosts Live)
### Host R (`6/6` slots)
1. [R-W12-CODEX-R9-UNIFIED-GATE: Label-Free R9 Gate Unifying Standard, Hard Adversarial & Mixed Regimes](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:468a94d9-287b-4a92-98de-856f34c7cd11)
2. [R-W12-CODEX-TEMPORAL-WIKI-ARCH-128: Natural-Language BPE Mini-TemporalWiki 5-Arch + Modular Adapter Comparison](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:ecc3a5da-5282-45e4-b504-65921c0eff5e)
3. [R-W13-CODEX-SELECTIVE-LWF-ONLINE-BEAT: Adaptive Scale-Invariant Conflict-Masked LwF Beating Online Across 8 Nights](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:5dcfda74-cb16-40b4-a99d-e7dbdac9557f)
4. [R-W13-CODEX-MODULAR-ADAPTER-ROUTER: Label-Free Self-Routed Modular Adapter Eliminating Unchanged Recall Interference](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:f9c7c551-3e04-4dcb-8a4c-bcecc72dfd58)
5. [R-W13-CODEX-INTEGRATED-CL-MATRIX: Unified Reproducible Multi-Seed CLI Suite Across 5 Archs, TBPTT, Adapter & Sleep Arms](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:878f89ed-5c8b-43f1-8c70-994e5755f5b8)
6. [R-W13-CODEX-TITANS-COMPILATION-PERF: Fix Compiled Titans 0.66x CPU Slowdown via Bucketed Graphs & Batched Wake/Eval](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e8873978-ef51-4dad-86c2-dd39b9ab5aa5)

### VPS (`6/6` slots)
1. [VPS-W13-CODEX-HARD-SELF-LOCALIZED: Shared-Vocab Variable-Count Adaptive Self-Localized Sleep](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:3c2f47c1-153e-45fb-91fd-8a5878f008d9)
2. [VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED: Strong-T0 Diverse-Template TemporalWiki with Low-Peak Hybrid & Selective LwF](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:e560d190-518c-41ae-85f0-e97364a280fc)
3. [VPS-W13-CODEX-3TIER-LWF-SCALED: Attacking the 3-Tier Pareto Wall via Capacity (dim=128), Scoped Adapter & Conflict-Masked Sleep KL](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:040cf945-fd85-442a-9cfc-8755fa97dbdb)
4. [VPS-W14-CODEX-16NIGHT-LWF-DRIFT: 16-Night Double-Revision Horizon Stress of Selective LwF vs Online & Sleep KL](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:a5c987bd-b78d-4602-9d1f-e0d5d2884abd)
5. [VPS-W14-CODEX-TITANS-CONFLICT-MULTISESSION: Active Conflict-Erase Tier-2 M + Conflict-Masked Scoped Sleep (4N & 8N)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:dcec72ea-a57b-44a3-9cbd-f9ccdcbf3ef2)
6. [VPS-W14-CODEX-DISTRACTION-REAL-BPE: Bridging R5/R7/R8 Importance Gating to Natural-Language BPE Prose](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:b15e86c7-93a2-4224-aa15-adb83b1a200a)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU MLX)
1. [MAC-W13-CODEX-MLX-SCALED-DIM256: Native Apple Silicon Metal GPU dim=256 4L Multi-Arch Continual Learning Matrix](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:0a93ce49-47d5-4e58-adf7-af0a81a04530)
2. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6)

### Host L (`1/3` active, `3.65 GB` free RAM)
1. [L-W14-FIX-JACK-WAKE-GATE-M1: Remediate M1 & L1-L4 Cross-Platform Variance + Real-Model Pair Test on feat/jack-distraction-wake-gate](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:ef9b1b38-100a-4e06-bde0-920e31b8d33c)

## 6. Wake #20 Priorities
1. Harvest `L-W14-FIX-JACK-WAKE-GATE-M1` once pushed and launch final Claude cross-family re-audit on `origin/feat/jack-distraction-wake-gate`; harvest `R-W12-CODEX-TEMPORAL-WIKI-ARCH-128` (`origin/feat/temporal-wiki-arch-dim128` @ `6de0756+`) and dispatch cross-family audit.
2. Harvest any finished Wave 13/14 workers across Host R, VPS, and MacBook Air Metal GPU MLX (if MacBook Air branches couldn't push directly or pushed to `origin`, dispatch cross-family `claudeAgent` audits on pushed branches or check `claude auth login` availability on MacBook Air).
3. Record Apple Silicon Metal GPU MLX numbers & speedups prominently in `SCOREBOARD.md` once `MAC-W13-*` finish.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
