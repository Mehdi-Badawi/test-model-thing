# TMT Swarm Handoff (Wake #18 — `2026-12-01T19:00:00Z`)

## 1. Repository & Operational Rules
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin` branch `swarm/ops`)
- **Code Repo:** `C:\Users\15126\test-model-thing` (`origin`: `Mehdi-Badawi/test-model-thing`)
- **HARD SAFETY RULE:** **NEVER** push, open PRs, or comment on `upstream` (`jrz97619761/test-model-thing`). Push ONLY to fork `origin` (`Mehdi-Badawi/test-model-thing`). All PR drafts in `swarm/pr-drafts/` stay local for owner review.
- **Watchdog Cron (`scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7`):** Leave untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
- **Host Safety & Provider Options:**
  - Host L headroom check: `powershell -NoProfile -File C:\Users\15126\test-model-thing-ops\swarm\check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3` (keep `0` heavy workers on Host L unless needed; currently `3.73 GB` free, `0/3` active).
  - Host L PowerShell 5.1: ALWAYS use `;` (never `&&`), never bare `python`, never `wsl -e`, and read/write `SWARM-BOARD.jsonl` exclusively with .NET `UTF8` / `UTF8Encoding($false)` (never `Set-Content` or `Out-File`).
  - Host R WSL1 recipe: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (never `pip install`).
  - VPS recipe: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (never `python -I`, never `pip install`, never `git push`).
  - `modelSelection.options`: `codex/gpt-6.2-sol` -> `{"reasoningEffort":"xhigh"|"high"}`; `claudeAgent/claude-sonnet-5-5` -> `{"effort":"high"|"medium"}`; `antigravity/gemini-4-hydrogen` -> `{"thought_level":"medium"}`; `cursor/grok-4.7` -> `{"reasoning_effort":"medium"}`. (`opencode-go` circuit-broken.)

## 2. Linked Environments (`t3_environment_links`)
- **Host L (`DESKTOP-RQ4U46R` fallback local):** `f15dd948-e46f-4ee0-9913-2ea337974780` | project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `0/3` active (`3.73 GB` free RAM)
- **Host R (`DESKTOP-RQ4U46R`):** `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6/6` active
- **VPS (`srv1910071`):** `f0a6662e-c1c4-40e0-a011-9cfe95483785` | project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6/6` active
- **MacBook Air (`Mehdi's MacBook Air`, `darwin/arm64`):** `96b0305f-4135-48fe-b9c5-766041200d08` | **Cloned & registered in Wake #18:** project `mcp:9809a8a2-e205-4373-863d-709b05d46c44`, workspace `/Users/mehdibadawi/test-model-thing`. **Pending owner auth:** `codex` and `claudeAgent` currently report unauthenticated (`claude auth login` / `codex` login), and `cursor`/`antigravity`/`opencode` are disabled — check `orchestrator_capabilities(environmentId="96b0305f-4135-48fe-b9c5-766041200d08")` next wake to launch Apple Silicon MLX workers once authenticated!

## 3. What Changed in Wake #18
- **7/7 Audits Passed `APPROVE` (0 Critical / 0 High across all 7) -> Staged PR Drafts `#37`–`#43` (`43` Total Staged):**
  - **[PR Draft #37](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/37-scaled-arch-cl-bench.md)** (`origin/feat/scaled-arch-cl-bench` @ `06b71d1`): **`APPROVE`** via `R-REAUDIT3-CODEX-SCALED-ARCH` (`217 passed in 154.20s`, `0/0/0/0`, AST & byte-identical outside `sleep_arm` docstring).
  - **[PR Draft #38](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/38-modular-tbptt-cl-matrix.md)** (`origin/feat/modular-tbptt-cl-matrix` @ `70fe692`): **`APPROVE`** via `R-AUDIT-GEMINI-MODULAR-TBPTT` (`233 passed in 125.64s`, `0/0/0/0`, TBPTT finite-diff `0.000112–0.002614`, exact `0.0` detach `bpb_delta`).
  - **[PR Draft #39](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/39-titans-compiled-3tier-multisession.md)** (`origin/feat/titans-compiled-3tier-multisession` @ `a8ed2f3`): **`APPROVE`** via `R-AUDIT-GROK-TITANS-CHUNK-MULTI` (`182 passed in 81.00s`, `0/0/0/1 Low`, `<= 4.47e-8` parity, N2 `--resume` byte-identical, honest `0.66–0.69x` CPU slowdown & `45%` vs `55%` S3 rev).
  - **[PR Draft #40](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/40-self-localized-titans-sleep.md)** (`feat/self-localized-titans-sleep` @ `47083fa`, freeze `a635646`, VPS local pending push/sync): **`APPROVE`** via `VPS-AUDIT-CLAUDE-SELF-LOCALIZED` (`126 passed in 134.14s`, `0/0/3 Med/4 Low`, `120/120` held-out records `0` mismatches vs oracle).
  - **[PR Draft #41](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/41-three-tier-joint-lwf-pareto.md)** (`feat/three-tier-joint-lwf-pareto` @ `c4ace72`, freeze `6a16674`, VPS local pending push/sync): **`APPROVE`** via `VPS-AUDIT-CLAUDE-3TIER-JOINT` (`168 passed in 79s`, `0/0/0/4 Low`, `3,156/33,664 = 9.375%`).
  - **[PR Draft #42](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/42-rolling-lwf-8night-stress.md)** (`origin/feat/rolling-lwf-8night-stress` @ `9a2334a`): **`APPROVE`** via `VPS-AUDIT-CLAUDE-ROLLING-8NIGHT` (`153 passed in 164.08s`, `0/0/1 Med/0 Low`, `1,144` checks/seed, bit-equal `N4->N8` resume).
  - **[PR Draft #43](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/43-temporal-wiki-bpe-bench.md)** (`feat/temporal-wiki-bpe-bench` @ `3279c83`, freeze `2969700`, VPS local pending push/sync): **`APPROVE`** via `VPS-AUDIT-CLAUDE-TEMPORAL-WIKI` (`130 passed in 70.60s`, `0/0/2 Med/5 Low`, `270` BPE merges, `15,516/680/680` steps & 5-seed held-out exact).
- **1 Completed Sprint Submitted to Audit:**
  - `R-W12-CODEX-SELECTIVE-LWF-8NIGHT` pushed **`d71bcd5`** (freeze `57c6534`, `176 passed in 261.15s`) to `origin/feat/selective-lwf-8night-revisions`: `Selective Rolling` lifted `N6` `55.25 -> 63.75%`, `N8` `65.71 -> 76.79%`, `S3/S4` `61.25/63.75%` (`1.07 pp` behind `Online` `77.86%`), while `Selective Hybrid` cut obsolete answers `29/80 -> 6/80` (`7.50%`) -> audited by `VPS-AUDIT-CLAUDE-SELECTIVE-LWF`.
- **MacBook Air Cloned & Registered + 8 Wave 13/12 Slots Filled (`12/12` Active on Host R + VPS).**

## 4. Staged PR Drafts (`43` Total — DO NOT Open on `upstream` Without Owner Approval)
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
37. [`37-scaled-arch-cl-bench.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/37-scaled-arch-cl-bench.md) (`feat/scaled-arch-cl-bench` @ `06b71d1`)
38. [`38-modular-tbptt-cl-matrix.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/38-modular-tbptt-cl-matrix.md) (`feat/modular-tbptt-cl-matrix` @ `70fe692`)
39. [`39-titans-compiled-3tier-multisession.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/39-titans-compiled-3tier-multisession.md) (`feat/titans-compiled-3tier-multisession` @ `a8ed2f3`)
40. [`40-self-localized-titans-sleep.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/40-self-localized-titans-sleep.md) (`feat/self-localized-titans-sleep` @ `47083fa`, VPS local pending push/sync)
41. [`41-three-tier-joint-lwf-pareto.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/41-three-tier-joint-lwf-pareto.md) (`feat/three-tier-joint-lwf-pareto` @ `c4ace72`, VPS local pending push/sync)
42. [`42-rolling-lwf-8night-stress.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/42-rolling-lwf-8night-stress.md) (`feat/rolling-lwf-8night-stress` @ `9a2334a`)
43. [`43-temporal-wiki-bpe-bench.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/43-temporal-wiki-bpe-bench.md) (`feat/temporal-wiki-bpe-bench` @ `3279c83`, VPS local pending push/sync)

## 5. Active 12/12 Cluster Roster
### Host R (`6/6` slots)
1. [R-W12-CODEX-R9-UNIFIED-GATE: Label-Free R9 Gate Unifying Standard, Hard Adversarial & Mixed Regimes](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:468a94d9-287b-4a92-98de-856f34c7cd11)
2. [R-W12-CODEX-TEMPORAL-WIKI-ARCH-128: Natural-Language BPE Mini-TemporalWiki 5-Arch + Modular Adapter Comparison](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:ecc3a5da-5282-45e4-b504-65921c0eff5e)
3. [R-W13-CODEX-SELECTIVE-LWF-ONLINE-BEAT: Adaptive Scale-Invariant Conflict-Masked LwF Beating Online Across 8 Nights](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:5dcfda74-cb16-40b4-a99d-e7dbdac9557f)
4. [R-W13-CODEX-MODULAR-ADAPTER-ROUTER: Label-Free Self-Routed Modular Adapter Eliminating Unchanged Recall Interference](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:f9c7c551-3e04-4dcb-8a4c-bcecc72dfd58)
5. [R-W13-CODEX-INTEGRATED-CL-MATRIX: Unified Reproducible Multi-Seed CLI Suite Across 5 Archs, TBPTT, Adapter & Sleep Arms](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:878f89ed-5c8b-43f1-8c70-994e5755f5b8)
6. [R-W13-CODEX-TITANS-COMPILATION-PERF: Fix Compiled Titans 0.66x CPU Slowdown via Bucketed Graphs & Batched Wake/Eval](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e8873978-ef51-4dad-86c2-dd39b9ab5aa5)

### VPS (`6/6` slots)
1. [VPS-AUDIT-CLAUDE-JACK-HARD-GATE: Cross-Family Audit of origin/feat/jack-adversarial-importance-gate (14bfdaa)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:35687052-5037-45da-9cee-dcd34708331f)
2. [VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE: Re-Audit of origin/feat/jack-distraction-wake-gate (b7a36ea)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c0076b3e-bc26-4c25-8233-1390ac92fc72)
3. [VPS-AUDIT-CLAUDE-SELECTIVE-LWF: Cross-Family Audit of origin/feat/selective-lwf-8night-revisions (d71bcd5)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:2d6a81e9-dbf1-4a92-8e3f-9a1a4a40d1bd)
4. [VPS-W13-CODEX-HARD-SELF-LOCALIZED: Shared-Vocab Variable-Count Adaptive Self-Localized Sleep](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:3c2f47c1-153e-45fb-91fd-8a5878f008d9)
5. [VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED: Strong-T0 Diverse-Template TemporalWiki with Low-Peak Hybrid & Selective LwF](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:e560d190-518c-41ae-85f0-e97364a280fc)
6. [VPS-W13-CODEX-3TIER-LWF-SCALED: Attacking the 3-Tier Pareto Wall via Capacity (dim=128), Scoped Adapter & Conflict-Masked Sleep KL](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:040cf945-fd85-442a-9cfc-8755fa97dbdb)

### MacBook Air (`mcp:9809a8a2-e205-4373-863d-709b05d46c44`, `darwin/arm64`)
- Cloned at `/Users/mehdibadawi/test-model-thing`; waiting for owner provider authentication (`codex` / `claude auth login`) before launching native Apple Silicon MLX sweeps.

## 6. Wake #19 Priorities
1. Check `orchestrator_capabilities(environmentId="96b0305f-4135-48fe-b9c5-766041200d08")`; if `codex` or `claudeAgent` is authenticated on MacBook Air, dispatch Apple Silicon MLX sweeps (`cl-suite` / `titans` / `scaled_archs`).
2. Harvest completed audits (`JACK-HARD-GATE`, `JACK-WAKE-GATE`, `SELECTIVE-LWF`) — stage PR drafts on `APPROVE` and launch Codex remediation on any `CHANGES_REQUESTED`.
3. Cross-family audit completed Wave 12 & Wave 13 branches (`R9-UNIFIED-GATE`, `TEMPORAL-WIKI-ARCH-128`, `HARD-SELF-LOCALIZED`, `TEMPORAL-WIKI-TRAINED`, `3TIER-LWF-SCALED`, `SELECTIVE-LWF-ONLINE-BEAT`, `MODULAR-ADAPTER-ROUTER`, `INTEGRATED-CL-MATRIX`, `TITANS-COMPILATION-PERF`) as they finish.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
