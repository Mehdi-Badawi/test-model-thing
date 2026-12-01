# TMT Multi-Machine Swarm Handoff (Wake #22)

- **Updated:** `2026-12-01` (Wake #22)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.87 / 15.92 GB` free, `75.7%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, or `git push`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised in `orchestrator_capabilities` -> use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`) |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; use **`gpt-6.1-terra`** on MacBook Air.
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits** (`INCOMPLETE` on long pytest); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7`.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, and write JSONL via `.NET UTF8Encoding($false)` (no BOM).

## 3. Wake #22 Harvest Summary
### A. Audit Verdicts & Remediation Resolved (`3` VPS Threads)
1. `VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE-FINAL` on `44f2c3e`: **`APPROVED WITH RESERVATIONS`** (`96 passed in 282.99s`, `0` Crit/High, `L1–L4` closed incl. real-`Model` `test_paired_wake_gradients_match_independent_model_runs`, `M1` partly closed, docs-only reservations `R-1..R-3`). Fast-forwarded `origin/feat/jack-distraction-wake-gate` to `44f2c3e` and staged **PR Draft `#46`**.
2. `VPS-AUDIT-CLAUDE-TITANS-CONFLICT-8N` on `ec07144` (freeze `0bfb06d`): **`APPROVED WITH RESERVATIONS`** (`194 passed in 108.52s`, all held-out figures verified with `0` diffs, `0` Crit/High, `3` Med `M1..M3` [`seen_ids` proxy, title/erasure vs mask-only attribution, Seed 88 Wake failure], `4` Low) -> docs-only remediation launched (`VPS-W15-FIX-TITANS-CONFLICT-8N`).
3. `VPS-W15-FIX-HARD-SELF-LOCALIZED`: committed `e24bd33bef666e14c54c812254a725bb45e5b972` (docs-only diff vs freeze `76a6343`, closed all `3` Med + `8` Low, `134 passed in 242.83s`) -> final Claude re-audit launched (`VPS-REAUDIT-CLAUDE-HARD-SELF-LOCALIZED`).

### B. Completed VPS Research Sprints (`3` Sent for Mandatory Claude Audit)
1. `VPS-W13-CODEX-TEMPORAL-WIKI-TRAINED`: local `c4827ea8b31a2331f6a509319685a9b23edd2156` (freeze `4af70c49388743915ca7b13a92aaf3249ae9513b`, `132 passed in 254.05s`) — T0 `82.92% / 83.75%` on `24` disjoint templates, `2.629` unseen prose BPB; `Selective Rolling LwF` `66.25%` T2 rev (`15.62%` unch, `0 B` replay / `211,768 B` peak) and `Streaming Hybrid` `58.75%` T2 rev (`25.00%` unch, **`328,244 B` = `8.36%`** of `Full Sleep KL` `3,926,180 B` peak) -> `VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0`.
2. `VPS-W14-CODEX-16NIGHT-LWF-DRIFT`: local `4bab69a1419cd2eb1228b712e360e6f275c7848a` (freeze `2bfe831fd71f9150105364443d440455be9fc337`, `197 passed in 1869.00s`, `960` held-out rows, `64` slow updates, `N8->N16` resume parity across all 12 runs) — N16 double-revision `Selective Rolling` **`89.91% [85.33, 94.49]`** (`+26.07 pp` vs `Full Sleep KL` `63.84% [59.15, 68.53]`), `Selective Dual` `89.82%`, `Selective Hybrid` `85.71%`, `Online` `84.55%` -> `VPS-AUDIT-CLAUDE-16NIGHT-LWF`.
3. `VPS-W14-CODEX-DISTRACTION-REAL-BPE`: local `7e2a7e76bac69003c9faa56231a86cea5497f942` (freeze `2fbb76420600bb8223009d209ee1815d204aaa19`, `102 passed in 834.57s`) — honest negative: `R8` `10x` adversarial routing carried over (`81.67%` novel writes, `>99%` chatter rej) while recall fell `25.00% (5x) -> 8.33% (10x)`; Standard BPE `~50%` consistent chatter rej; `R7` `0%` novel & `100%` familiar adversarial chatter writes -> `VPS-AUDIT-CLAUDE-DISTRACTION-BPE`.

## 4. Staged PR Drafts (`46` total in `swarm/pr-drafts/`)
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
46. [`46-jack-distraction-wake-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/46-jack-distraction-wake-gate.md) (`feat/jack-distraction-wake-gate` @ `44f2c3e`)

## 5. Active 14-Thread Cluster Roster (Wake #22: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
### Host R (`6/6` slots)
1. [R-AUDIT-CLAUDE-INTEGRATED-CL-SUITE: Cross-Family Audit of Integrated CL Suite v2 9cb6018](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:36c0ee6259b4bc812802a476990daa321ea1317ecbcd316d3e7e3014578b8dd4)
2. [R-AUDIT-CLAUDE-MLX-DIM256: Cross-Family Audit of Apple Silicon Metal dim=256 Matrix e50a855](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:8843dd4d448c9515765696801288447fb791455ce10aadb31aba3f9fe1d850b1)
3. [R-AUDIT-GROK-TITANS-FAST-KERNEL: Cross-Family Audit of Bucketed Titans Kernel Bench f999b2c](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ae11ec70ec86bae3c29714dd78bea6cc2e702913ede34bc04927ec9d8f043ce0)
4. [R-AUDIT-GROK-SELECTIVE-BEAT-ONLINE: Cross-Family Audit of Selective LwF vs Online 9d0bbac](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d2651ff7a7916b924dcce26ec0dc1939fc2b84beeacf218f2bcf2468683d45b6)
5. [R-W15-FIX-R9-UNIFIED-GATE: Remediate Claude H1 Wrapper-Detector & M1-M3/L1-L4 on feat/jack-r9-unified-gate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c6e9f81b00b8cc4de3768848a282dae250fb152785d3d01f057894f5c8d76028)
6. [R-W15-FIX-TEMPORAL-WIKI-128: Docs-Only Remediation of Claude M1-M5 & L1-L8 Preserving Freeze d339dd8](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:8c70d67da9aa6710961f058baf838d04ae7514c8a700193050dd69af9afd9b3a)

### VPS (`6/6` slots)
1. [VPS-REAUDIT-CLAUDE-HARD-SELF-LOCALIZED: Final Re-Audit of Docs Remediation e24bd33 (Freeze 76a6343)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:bc829a0dd781977077f6947ef4e43548cd5480bc1c857970287969c4bff4da6d)
2. [VPS-W15-FIX-TITANS-CONFLICT-8N: Docs-Only Remediation of Claude M1-M3 & L1-L4 Preserving Freeze 0bfb06d](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:7e6dd7e7d909d8db81d25642f8b590c3bb497db12d3546c1782b79dce7b9b182)
3. [VPS-W15-FIX-3TIER-CAPACITY: Docs-Only Remediation of Claude M1 Scope-Blind Ceiling & L1-L4 Preserving Freeze 9724a11](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:bc09aade7caa3f25dd2be5880d62f924f6670b0c7d5911d1ded4d6f28f1f032b)
4. [VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0: Cross-Family Audit of Strong-T0 TemporalWiki c4827ea](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:1f7d6a132b2fb2787bd2c3ea2221ca194df40e9ea76fc0c10a24e3d51595dbca)
5. [VPS-AUDIT-CLAUDE-16NIGHT-LWF: Cross-Family Audit of 16-Night Double-Revision LwF 4bab69a](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:c27df6254a2fb9c1a5f5957d01922c596d93d0714b70fe3b27c0c18a256fd132)
6. [VPS-AUDIT-CLAUDE-DISTRACTION-BPE: Cross-Family Audit of BPE Prose Distraction Gating 7e2a7e7](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:ac028431d75554730a5f5a45c732cf47d5fbb30e71d6fabcca98a6ee4e53e21f)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU)
1. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6)
2. [MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT: Apple Silicon Metal dim=256 4L 8-Night Revision Matrix & True Multi-Slot Adapter Router](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:6a2a60ff19954982e3c1e413aaf099d3d56712b1883052f6c3595fd22c2c4fd2) (`gpt-6.1-terra`)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #23 Priorities
1. Harvest all completed VPS audits/re-audits/docs-fixes + any finished Host R & MacBook Air threads; stage PR drafts (`#47`+) for clean `APPROVED` / docs-fixed branches (`feat/self-localized-shared-vocab`, `feat/integrated-cl-suite-v2`, `feat/mlx-metal-dim256-cl-matrix`, `feat/titans-fast-kernel-bench`, `feat/selective-lwf-beat-online`, etc.).
2. Launch re-audits for `VPS-W15-FIX-TITANS-CONFLICT-8N`, `VPS-W15-FIX-3TIER-CAPACITY`, `R-W15-FIX-R9-UNIFIED-GATE`, `R-W15-FIX-TEMPORAL-WIKI-128`.
3. Dispatch Wave 15–16 next-frontier Codex sprints (`gpt-6.2-sol` on Host R/VPS, `gpt-6.1-terra` on MacBook Air): non-final entity-query position Self-Localization (`S` anywhere), `R8` BPE prose recall recovery at `10x`, and scaled `dim=256` Meta-Titans / Conflict-Masked LwF synthesis.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
