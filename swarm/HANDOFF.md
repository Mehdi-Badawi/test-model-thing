# TMT Multi-Machine Swarm Handoff (Wake #21)

- **Updated:** `2026-12-01` (Wake #21)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.78 / 15.92 GB` free, `76.3%` used) | **CRITICAL:** Ubuntu WSL2 hangs even on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! Check `check_headroom.ps1 -ActiveWorkers <n> -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, or `git push`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; advertises `gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`, `gpt-5.6-*`, `gpt-daybreak-blue-latest` (zero `6.2` advertised -> use **`gpt-6.1-terra`** on MacBook Air!) |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L. On **MacBook Air** (`96b0305f-4135-48fe-b9c5-766041200d08`), zero `6.2` models are advertised in `orchestrator_capabilities`, so use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`).
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits:** `R-AUDIT-GEMINI-SELECTIVE-BEAT-ONLINE` exited early waiting on 190-test pytest (`INCOMPLETE`); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7` for Host R pytest audits.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, and write JSONL via `.NET UTF8Encoding($false)` (no BOM).

## 3. Wake #21 Harvest Summary
### A. Audit Verdicts (`6` Resolved)
1. `VPS-AUDIT-CLAUDE-HARD-SELF-LOCALIZED`: **`APPROVED WITH RESERVATIONS`** on `35194ac` (freeze `76a6343`, `134 passed in 203.62s`, `0` Crit/High, `3` Med `M-1..M-3`, `8` Low) -> docs-only remediation launched (`VPS-W15-FIX-HARD-SELF-LOCALIZED`).
2. `VPS-AUDIT-CLAUDE-3TIER-CAPACITY`: **`APPROVED WITH RESERVATIONS`** on `572869b` (freeze `9724a11`, `173 passed in 75.27s`, `320` cells `0` diffs, `0` Crit/High, `1` Med `M1` scope-blind `50%` ceiling, `4` Low) -> queue docs follow-up in Wake #22.
3. `R-AUDIT-CLAUDE-TEMPORAL-WIKI-128`: **`APPROVED WITH RESERVATIONS`** on `6de0756` (freeze `d339dd8`, `239 passed in 153.57s`, `0` Crit/High, `5` Med `M1..M5`, `8` Low) -> docs/dev-JSONL remediation launched (`R-W15-FIX-TEMPORAL-WIKI-128`).
4. `R-AUDIT-CLAUDE-R9-UNIFIED-GATE`: **`APPROVED WITH RESERVATIONS`** on `c302f0e` (freeze `83958ae`, `103 passed in 253.45s`, `0` Crit, `1` High `H1` prefix gate = wrapper-token detector on fixtures, `3` Med `M1..M3`, `4` Low) -> full remediation launched (`R-W15-FIX-R9-UNIFIED-GATE`).
5. `R-AUDIT-GROK-MODULAR-ROUTER`: **`APPROVED WITH RESERVATIONS`** on `b981292` (freeze `c20b1c2`, `239 passed in 148.19s`, `0` Crit/High, `1` Med Self–Oracle `25/25` protocol identity at `full_support=1`, `2` Low) -> multi-slot stress launched in `MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT`.
6. `R-AUDIT-GEMINI-SELECTIVE-BEAT-ONLINE`: **`INCOMPLETE`** (exited early waiting on pytest) -> replaced with `R-AUDIT-GROK-SELECTIVE-BEAT-ONLINE`.

### B. Completed Sprints (`5` Dispatched for Audit/Verification)
1. `L-W14-FIX-JACK-WAKE-GATE-M1`: local commit `44f2c3ea8dc89669abf4461d9a500b6935a733a8` (pushed by orchestrator to `origin/fix/jack-wake-gate-m1` because Host L Ubuntu WSL2 hung on `/bin/true`) -> VPS final re-audit `VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE-FINAL`.
2. `R-W13-CODEX-INTEGRATED-CL-MATRIX`: pushed `9cb60183f1a7c2cb4861b482e9f7def2cee71d12` (`258 passed in 107.87s`, `135` trials / `27` configs, fixed MLX frozen-recurrent memory double-counting) -> `R-AUDIT-CLAUDE-INTEGRATED-CL-SUITE`.
3. `R-W13-CODEX-TITANS-COMPILATION-PERF`: pushed `f999b2c53209214db55fc697b37425083f970fc1` (`187 passed in 47.91s`, `2,048 -> 64` chunks, Wake `5.48 s -> 0.99 s`, `1.32x` vs eager, `1.07e-8 <= 1e-6` parity) -> `R-AUDIT-GROK-TITANS-FAST-KERNEL`.
4. `VPS-W14-CODEX-TITANS-CONFLICT-MULTISESSION`: VPS local `ec07144c201acf00bd5238c1be3ce43603488a8a` (freeze `0bfb06d5903eb2fd5611c95af598dd787281106a`, `194 passed in 203.11s`, `80.00%` S3 / `81.67%` N8 pooled rev / `0.0` drift across `210` checks) -> `VPS-AUDIT-CLAUDE-TITANS-CONFLICT-8N`.
5. `MAC-W13-CODEX-MLX-SCALED-DIM256`: pushed `e50a85592367d155801d10590e933fcbc5cf7e6f` (`249 passed` on Apple Silicon Metal `Device(gpu, 0)`, MLX `0.32.5`, `dim=256` & `dim=128` 5-seed matrices + `30/30` exact `0.0` detach) -> `R-AUDIT-CLAUDE-MLX-DIM256`.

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

## 5. Active 14-Thread Cluster Roster (Wake #21: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
### Host R (`6/6` slots)
1. [R-AUDIT-CLAUDE-INTEGRATED-CL-SUITE: Cross-Family Audit of Integrated CL Suite v2 9cb6018](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:36c0ee6259b4bc812802a476990daa321ea1317ecbcd316d3e7e3014578b8dd4)
2. [R-AUDIT-CLAUDE-MLX-DIM256: Cross-Family Audit of Apple Silicon Metal dim=256 Matrix e50a855](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:8843dd4d448c9515765696801288447fb791455ce10aadb31aba3f9fe1d850b1)
3. [R-AUDIT-GROK-TITANS-FAST-KERNEL: Cross-Family Audit of Bucketed Titans Kernel Bench f999b2c](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ae11ec70ec86bae3c29714dd78bea6cc2e702913ede34bc04927ec9d8f043ce0)
4. [R-AUDIT-GROK-SELECTIVE-BEAT-ONLINE: Cross-Family Audit of Selective LwF vs Online 9d0bbac](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d2651ff7a7916b924dcce26ec0dc1939fc2b84beeacf218f2bcf2468683d45b6)
5. [R-W15-FIX-R9-UNIFIED-GATE: Remediate Claude H1 Wrapper-Detector & M1-M3/L1-L4 on feat/jack-r9-unified-gate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c6e9f81b00b8cc4de3768848a282dae250fb152785d3d01f057894f5c8d76028)
6. [R-W15-FIX-TEMPORAL-WIKI-128: Docs-Only Remediation of Claude M1-M5 & L1-L8 Preserving Freeze d339dd8](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:8c70d67da9aa6710961f058baf838d04ae7514c8a700193050dd69af9afd9b3a)

### VPS (`6/6` slots)
1. [VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED: Strong-T0 Diverse-Template TemporalWiki with Low-Peak Hybrid & Selective LwF](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:e560d190-518c-41ae-85f0-e97364a280fc)
2. [VPS-W14-CODEX-16NIGHT-LWF-DRIFT: 16-Night Double-Revision Horizon Stress of Selective LwF vs Online & Sleep KL](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:a5c987bd-b78d-4602-9d1f-e0d5d2884abd)
3. [VPS-W14-CODEX-DISTRACTION-REAL-BPE: Bridging R5/R7/R8 Importance Gating to Natural-Language BPE Prose](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:b15e86c7-93a2-4224-aa15-adb83b1a200a)
4. [VPS-AUDIT-CLAUDE-TITANS-CONFLICT-8N: Cross-Family Audit of Active Conflict-Erase Titans 4N/8N ec07144](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:2b60d50bcd6dee2a4c3409681982a83146abc308dcfbe424bf59015f725406bc)
5. [VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE-FINAL: Final Cross-Family Re-Audit & Pytest of 44f2c3e](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:0774242de68473f475ae7c403af41d264f283ae122710fd141ad18598e3bd7e1)
6. [VPS-W15-FIX-HARD-SELF-LOCALIZED: Docs-Only Remediation of Claude M-1..M-3 & L-1..L-8 Preserving Freeze 76a6343](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:9d9f3a97e17f593acb00b53660b18802f312079b1a049fcd09c531fa5cac6f4e)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU)
1. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6)
2. [MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT: Apple Silicon Metal dim=256 4L 8-Night Revision Matrix & True Multi-Slot Adapter Router](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:6a2a60ff19954982e3c1e413aaf099d3d56712b1883052f6c3595fd22c2c4fd2) (`gpt-6.1-terra`)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #22 Priorities
1. Harvest `VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE-FINAL`: if `APPROVED`, fast-forward `origin/feat/jack-distraction-wake-gate` to `44f2c3e` and stage PR Draft `#46` in `swarm/pr-drafts/`.
2. Harvest verdicts from the 5 new audits (`VPS-AUDIT-CLAUDE-TITANS-CONFLICT-8N`, `R-AUDIT-CLAUDE-INTEGRATED-CL-SUITE`, `R-AUDIT-CLAUDE-MLX-DIM256`, `R-AUDIT-GROK-TITANS-FAST-KERNEL`, `R-AUDIT-GROK-SELECTIVE-BEAT-ONLINE`) and stage PR drafts (`#47+`) or remediation sprints.
3. Re-audit the 3 remediation branches once finished (`VPS-W15-FIX-HARD-SELF-LOCALIZED`, `R-W15-FIX-R9-UNIFIED-GATE`, `R-W15-FIX-TEMPORAL-WIKI-128`), and queue a docs-only remediation sprint `VPS-W15-FIX-3TIER-CAPACITY` for Claude `M1` (`50%` scope-blind ceiling) on `572869b`.
4. Harvest remaining running streams (`VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED`, `VPS-W14-CODEX-16NIGHT-LWF-DRIFT`, `VPS-W14-CODEX-DISTRACTION-REAL-BPE`, `MAC-W13-CODEX-MLX-TITANS-METAL`, `MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT`) and launch cross-family audits / next-wave non-final-query-position Hard Self-Localization follow-ups.
5. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
