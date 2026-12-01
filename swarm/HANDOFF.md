# TMT Multi-Machine Swarm Handoff (Wake #20)

- **Updated:** `2026-12-01` (Wake #20)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `1 / 3` (`3.75 / 15.92 GB` free, `76.4%` used) | Run `check_headroom.ps1 -ActiveWorkers <n> -MaxWorkers 3`; cap <=2 if free RAM `1.8-2.8 GB` |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I` or `pip install`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing` |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra` models) for Codex workers across all hosts.
- **`opencode` is circuit-broken** (failed on usage limit in `R-W12-CODEX-R9-UNIFIED-GATE`). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Gemini (`antigravity/gemini-4-hydrogen`)** audits MUST instruct **synchronous execution only** (no background commands) and bash-safe Python/`rg` commands.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, and write JSONL/Markdown via `.NET UTF8Encoding($false)` (no BOM).

## 3. Wake #20 Summary
- **Harvested `6` Completed Wave 12–13 Codex Sprints & Dispatched `6` Cross-Family Audits:**
  1. `R-W12-CODEX-TEMPORAL-WIKI-ARCH-128` (`origin/feat/temporal-wiki-arch-dim128` @ `6de0756`, freeze `d339dd8`, `239` passed, `126` held-out trials: Titans Plain LwF `8.3%` rev) -> `R-AUDIT-CLAUDE-TEMPORAL-WIKI-128` (`claude-sonnet-5-5`).
  2. `R-W12-CODEX-R9-UNIFIED-GATE` (`origin/feat/jack-r9-unified-gate` @ `c302f0e`, freeze `83958ae`, `103` passed; Mixed `100%`, Hard `10x` IFR `0.7610`, style-prefix fixture disclosure) -> `R-AUDIT-CLAUDE-R9-UNIFIED-GATE` (`claude-sonnet-5-5`).
  3. `R-W13-CODEX-SELECTIVE-LWF-ONLINE-BEAT` (`origin/feat/selective-lwf-beat-online` @ `9d0bbac`, freeze `7242998`, `190 passed in 237.81s`; `99.41%` disjoint & `100.00%` rev latest, honest `71.32%` N8 rev negative due to `S3/S4`) -> `R-AUDIT-GEMINI-SELECTIVE-BEAT-ONLINE` (`gemini-4-hydrogen`).
  4. `R-W13-CODEX-MODULAR-ADAPTER-ROUTER` (`origin/feat/modular-adapter-routing-cl` @ `b981292`, freeze `c20b1c2`, `239` passed; Self-Routed `100%` on `25/25`, `0.000` detach delta, observed-key equivalence disclosed) -> `R-AUDIT-GROK-MODULAR-ROUTER` (`grok-4.7`).
  5. `VPS-W13-CODEX-HARD-SELF-LOCALIZED` (local `feat/self-localized-shared-vocab` @ `35194ac`, freeze `76a6343`, `134 passed in 231.00s`; **M1–M3 closed**, `96.48%` F1 & `0.087` drift) -> `VPS-AUDIT-CLAUDE-HARD-SELF-LOCALIZED` (`claude-sonnet-5-5`).
  6. `VPS-W13-CODEX-3TIER-LWF-SCALED` (local `feat/three-tier-capacity-pareto` @ `572869b`, freeze `9724a11`, `173 passed in 96.54s`; honest 1N negative + 2N `(44,55,66)` stress) -> `VPS-AUDIT-CLAUDE-3TIER-CAPACITY` (`claude-sonnet-5-5`).
- **Mid-Turn Progress Note:** `R-W13-CODEX-INTEGRATED-CL-MATRIX` pushed `9cb60183f1a7c2cb4861b482e9f7def2cee71d12` on `origin/feat/integrated-cl-suite-v2` while still `running`; wait for `completed` next wake before auditing.

## 4. Staged PR Drafts (`45` total in `swarm/pr-drafts/`)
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

## 5. Active 15-Thread Cluster Roster (Wake #20: 4 Hosts Live)
### Host R (`6/6` slots)
1. [R-W13-CODEX-INTEGRATED-CL-MATRIX: Unified Reproducible Multi-Seed CLI Suite Across 5 Archs, TBPTT, Adapter & Sleep Arms](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:878f89ed-5c8b-43f1-8c70-994e5755f5b8) *(pushed `9cb6018` mid-turn; await `completed` before auditing)*
2. [R-W13-CODEX-TITANS-COMPILATION-PERF: Fix Compiled Titans 0.66x CPU Slowdown via Bucketed Graphs & Batched Wake/Eval](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e8873978-ef51-4dad-86c2-dd39b9ab5aa5)
3. [R-AUDIT-CLAUDE-TEMPORAL-WIKI-128: Cross-Family Audit of Dim-128 TemporalWiki 6de0756](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:49bc2c3dd08ecaad8683b9d54d871092b3e7e2997a52225039f8bd8b056ca970)
4. [R-AUDIT-CLAUDE-R9-UNIFIED-GATE: Cross-Family Audit of Jack R9 Unified Gate c302f0e](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:fca4fc4e644a8ce182bf3dd7c3d259f931f8049e8e05cb25e85ec06a71bdaf55)
5. [R-AUDIT-GEMINI-SELECTIVE-BEAT-ONLINE: Cross-Family Audit of Selective LwF vs Online 9d0bbac](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:2529a7a8fd8f76d8282dbdf7d605f886a3cf8384991f4f6254dc4617940f0880)
6. [R-AUDIT-GROK-MODULAR-ROUTER: Cross-Family Audit of Modular Adapter Router b981292](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:3b5fa9f333dfa2555d97858ed6f6bc7043d1ce73e447f881030c6dfeaaf4be6c)

### VPS (`6/6` slots)
1. [VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED: Strong-T0 Diverse-Template TemporalWiki with Low-Peak Hybrid & Selective LwF](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:e560d190-518c-41ae-85f0-e97364a280fc)
2. [VPS-W14-CODEX-16NIGHT-LWF-DRIFT: 16-Night Double-Revision Horizon Stress of Selective LwF vs Online & Sleep KL](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:a5c987bd-b78d-4602-9d1f-e0d5d2884abd)
3. [VPS-W14-CODEX-TITANS-CONFLICT-MULTISESSION: Active Conflict-Erase Tier-2 M + Conflict-Masked Scoped Sleep (4N & 8N)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:dcec72ea-a57b-44a3-9cbd-f9ccdcbf3ef2)
4. [VPS-W14-CODEX-DISTRACTION-REAL-BPE: Bridging R5/R7/R8 Importance Gating to Natural-Language BPE Prose](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:b15e86c7-93a2-4224-aa15-adb83b1a200a)
5. [VPS-AUDIT-CLAUDE-HARD-SELF-LOCALIZED: Cross-Family Audit of Self-Localized Hard Regime 35194ac](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:6651fefb930240be17e6d328bb645bdf9bff664e71efe99fd57fffac4b0309c2)
6. [VPS-AUDIT-CLAUDE-3TIER-CAPACITY: Cross-Family Audit of 3-Tier Scaled Pareto 572869b](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:c941be6064272d90cf54b5433b6655ada538edca33fa01dde0534ef25e1b8efd)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU MLX)
1. [MAC-W13-CODEX-MLX-SCALED-DIM256: Native Apple Silicon Metal GPU dim=256 4L Multi-Arch Continual Learning Matrix](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:0a93ce49-47d5-4e58-adf7-af0a81a04530) (`gpt-6.1-terra` pre-existing)
2. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6) (`gpt-6.2-sol`)

### Host L (`1/3` active, `3.75 GB` free RAM)
1. [L-W14-FIX-JACK-WAKE-GATE-M1: Remediate M1 & L1-L4 Cross-Platform Variance + Real-Model Pair Test on feat/jack-distraction-wake-gate](t3-thread://v2/f15dd948-e46f-4ee0-9913-2ea337974780/mcp:ef9b1b38-100a-4e06-bde0-920e31b8d33c)

## 6. Wake #21 Priorities
1. Harvest verdicts from the **6 newly launched cross-family audits** (`VPS-AUDIT-CLAUDE-HARD-SELF-LOCALIZED`, `VPS-AUDIT-CLAUDE-3TIER-CAPACITY`, `R-AUDIT-CLAUDE-TEMPORAL-WIKI-128`, `R-AUDIT-CLAUDE-R9-UNIFIED-GATE`, `R-AUDIT-GEMINI-SELECTIVE-BEAT-ONLINE`, `R-AUDIT-GROK-MODULAR-ROUTER`); stage PR drafts (`#46`+) for `APPROVED` branches or launch `gpt-6.2-sol` remediation sprints for any `NEEDS FIXES` findings.
2. Check completion of `R-W13-CODEX-INTEGRATED-CL-MATRIX` (already pushed `9cb6018` mid-turn; do NOT audit until `completed`), `R-W13-CODEX-TITANS-COMPILATION-PERF`, `L-W14-FIX-JACK-WAKE-GATE-M1`, `VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED`, `VPS-W14-*`, and `MAC-W13-*` Metal MLX workers; dispatch next cross-family audits and wave follow-ups using **`gpt-6.2-sol`** / **`gpt-6.2-astra`** (never `6.1` `sol`/`astra`, never `opencode`).
3. When harvesting `VPS-W13-CODEX-HARD-SELF-LOCALIZED` follow-ups, schedule randomized/non-final entity query positions (`S` anywhere vs last-token) on `feat/self-localized-shared-vocab` and fresh disjoint 2-night seed checks (`77, 88, 99`) if `3-TIER` remediation is warranted.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
