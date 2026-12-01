# TMT Multi-Machine Swarm Handoff (Wake #23)

- **Updated:** `2026-12-01` (Wake #23)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`3.48 / 15.92 GB` free, `78.1%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, or `git push`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised in `orchestrator_capabilities` -> use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** (avoid `.local` commit metadata flagged in `L4`) |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; use **`gpt-6.1-terra`** on MacBook Air.
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits** (`INCOMPLETE` on long pytest); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7`.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, and write JSONL via `.NET UTF8Encoding($false)` (no BOM).

## 3. Wake #23 Harvest Summary (`10` Completed Host R & VPS Threads)
### A. Four Clean Approvals -> Staged PR Drafts `#47`–`#50` (`50` Total Staged)
1. **`VPS-REAUDIT-CLAUDE-HARD-SELF-LOCALIZED` -> PR Draft `#47`:** **`APPROVED`** (`e24bd33bef666e14c54c812254a725bb45e5b972`, freeze `76a63430efc4dedbc86f8e816df20af5b89043e8`, docs-only `+152` lines in `docs/self-localized-shared-vocab.md`, `134 passed in 193.20s` VPS CPU, ALL `M-1..M-3` & `L-1..L-8` closed; local VPS branch `feat/self-localized-shared-vocab` pending push/sync) + Wave 16 frontier follow-up launched (`VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS`).
2. **`R-AUDIT-GROK-TITANS-FAST-KERNEL` -> PR Draft `#48`:** **`APPROVED`** (`f999b2c53209214db55fc697b37425083f970fc1`, **`0` Crit / `0` High / `0` Med / `0` Low**, `187 passed in 98.88s` Host R WSL1, `{8,16,32,64}` bucketing `2048 -> 64` calls, `5.53x` Wake, `1.32x` vs eager, `1.07e-8` parity; pushed on `origin`).
3. **`R-AUDIT-GROK-SELECTIVE-BEAT-ONLINE` -> PR Draft `#49`:** **`APPROVED`** (`9d0bbac4fbb794f97bc88f3c965ccbcdfbbb75d1`, freeze `7242998`, **`0` Crit / `0` High / `0` Med / `0` Low** affecting results, `190 passed in 242.35s` Host R WSL1, `99.41%` disjoint & `100.00%` latest, honest `71.32%` vs `Online` `77.57%`; pushed on `origin`).
4. **`R-AUDIT-CLAUDE-INTEGRATED-CL-SUITE` -> PR Draft `#50`:** **`APPROVED WITH RESERVATIONS`** (`9cb60183f1a7c2cb4861b482e9f7def2cee71d12`, `0` Crit / `0` High / `1` non-blocking Med / `7` Low, `258 passed in 147.83s` Host R WSL1, independent full default CLI run matched all `26` non-wall columns of all `27` rows identically, upfront `2`-epoch shift vs `1+1` disclosure; pushed on `origin`).

### B. Four Remediations -> Final Re-Audits Launched
1. **`R-W15-FIX-R9-UNIFIED-GATE`:** Pushed fast-forward `d94786310c766c6c8ae4639e9a54583ce634604a` (freeze `2860880`, `105 passed in 289.79s`, `31` JSON hashes). Proved `first-token equality + pair recurrence` matched `R9` (`prefix_threshold_nats`) identically on every held-out run and dropped to `38.77%` rejection on `Consistent Same-Wrapper Stress (10x)` while Hard `10x` IFR fell to `0.7610` despite `91.67% / 100.00%` rev recall -> `R-REAUDIT-CLAUDE-R9-UNIFIED-GATE` & Wave 16 frontier `R-W16-CODEX-R10-CONTENT-GATE`.
2. **`R-W15-FIX-TEMPORAL-WIKI-128`:** Pushed fast-forward `dd56c458209382cb86309dab34e79682c9d2f5b4` (zero `src/` diff vs freeze `d339dd8`, committed `36`-row dev JSONL, `239 passed in 173.58s`, uniform prose `8.4` bits/tok = `6.4` bits/byte, `M1–M5` & `L1–L8` closed) -> `R-REAUDIT-CLAUDE-TEMPORAL-WIKI-128`.
3. **`VPS-W15-FIX-TITANS-CONFLICT-8N`:** Local docs-only `f6d952cee227d4d0f17400a2aceaa8d48f70dc2c` (preserving freeze `0bfb06d`, `194 passed in 140.02s`, `M1–M3` & `L1–L4` closed: conflict-masked Sleep framing, `seen_ids` proxy cross-ref, dev tie-break, per-seed Wake teacher table tracing Seed 88 `25.0%`) -> `VPS-REAUDIT-CLAUDE-TITANS-CONFLICT-8N` & Wave 16 ablation `R-W16-CODEX-TITANS-ERASE-ABLATION`.
4. **`VPS-W15-FIX-3TIER-CAPACITY`:** Local docs-only `865b518691679771a000cc4096d5ad0d55e040cc` (preserving freeze `9724a11`, `173 passed in 87.60s`, closed `M1` scope-blind `50%` ceiling & `L1–L4`) -> `VPS-REAUDIT-CLAUDE-3TIER-CAPACITY`.

### C. Two Audits Requiring Remediation (`M1–M3`) -> Remediations + Wave 16 Sprints Launched
1. **`R-AUDIT-CLAUDE-MLX-DIM256`:** **`APPROVED WITH RESERVATIONS`** on `e50a855` (`249 passed, 0 skipped, 0 failed in 135.69s` Host R WSL1 CPU, `0` Crit/High, `3` Med `M1–M3`, `6` Low `L1–L6` incl. `L4` MacBook Air commit author PII `Mehdi Badawi <...@Mehdis-MacBook-Air.local>` to squash before public push) -> `R-W16-FIX-MLX-DIM256`.
2. **`VPS-AUDIT-CLAUDE-DISTRACTION-BPE`:** **`APPROVED WITH RESERVATIONS`** on `7e2a7e7` (`102 passed in 389s` VPS CPU, `0` Crit/High, `3` Med `M1` 24-probe power & R8=R7=8.33% control / `M2` missing persistent-answer same-prompt cell / `M3` audit script/hashes, `5` Low `L4–L8`) -> `VPS-W16-FIX-DISTRACTION-BPE` & Wave 16 strong-base sprint `R-W16-CODEX-BPE-PROSE-STRONG-RECALL`.

## 4. Staged PR Drafts (`50` total in `swarm/pr-drafts/`)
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
47. [`47-self-localized-shared-vocab.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/47-self-localized-shared-vocab.md) (`feat/self-localized-shared-vocab` @ `e24bd33`, VPS local pending push/sync)
48. [`48-titans-fast-kernel-bench.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/48-titans-fast-kernel-bench.md) (`feat/titans-fast-kernel-bench` @ `f999b2c`)
49. [`49-selective-lwf-beat-online.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/49-selective-lwf-beat-online.md) (`feat/selective-lwf-beat-online` @ `9d0bbac`)
50. [`50-integrated-cl-suite-v2.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/50-integrated-cl-suite-v2.md) (`feat/integrated-cl-suite-v2` @ `9cb6018`)

## 5. Active 14-Thread Cluster Roster (Wake #23: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
### Host R (`6/6` slots)
1. [R-REAUDIT-CLAUDE-R9-UNIFIED-GATE: Final Re-Audit of Remediated R9 Unified Gate d947863 (Freeze 2860880)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:138fc9ce-e1b8-4d32-befc-51040a7b1cc8)
2. [R-REAUDIT-CLAUDE-TEMPORAL-WIKI-128: Final Re-Audit of Docs & Dev-JSONL Remediation dd56c45 (Freeze d339dd8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e93b7bad-b5e4-4c32-936c-1530c85de14a)
3. [R-W16-FIX-MLX-DIM256: Remediate Claude M1-M3 & L1-L6 on feat/mlx-metal-dim256-cl-matrix](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:af9a0310-8ac0-4062-a843-1023d5a3acf3)
4. [R-W16-CODEX-TITANS-ERASE-ABLATION: Unchanged-Repeat Stress & Active Beta>0 vs Mask-Only Titans Sleep Ablation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:af253135-3c23-43e4-9a97-f15f37009078)
5. [R-W16-CODEX-R10-CONTENT-GATE: Wrapper-Agnostic R10 Content/Consistency Gate Under Same-Wrapper Consistent Chatter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d160776c-2bb0-4592-af46-b1e05015ef8f)
6. [R-W16-CODEX-BPE-PROSE-STRONG-RECALL: High-Power Strong-Base BPE Prose Distraction Gating with Persistent-Answer Adversarial Cell](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:00b23dea-622e-4f40-bd99-eef9172648ac)

### VPS (`6/6` slots)
1. [VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0: Cross-Family Audit of Strong-T0 TemporalWiki c4827ea](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:1f7d6a132b2fb2787bd2c3ea2221ca194df40e9ea76fc0c10a24e3d51595dbca)
2. [VPS-AUDIT-CLAUDE-16NIGHT-LWF: Cross-Family Audit of 16-Night Double-Revision LwF 4bab69a](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:c27df6254a2fb9c1a5f5957d01922c596d93d0714b70fe3b27c0c18a256fd132)
3. [VPS-REAUDIT-CLAUDE-TITANS-CONFLICT-8N: Final Re-Audit of Docs Remediation f6d952c (Freeze 0bfb06d)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c94728f9-cc91-4990-96bf-a9f5d399ad5a)
4. [VPS-REAUDIT-CLAUDE-3TIER-CAPACITY: Final Re-Audit of Docs Remediation 865b518 (Freeze 9724a11)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:81c55358-eaaf-4af6-b964-f918abe22111)
5. [VPS-W16-FIX-DISTRACTION-BPE: Docs & Audit-Script Remediation Preserving Freeze 2fbb764](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:51699c60-96e6-430d-8f5c-83d06a8c60ac)
6. [VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS: Arbitrary-Position Entity Self-Localization with Context-Matched DF & Strong N4 Accuracy](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:610eeb88-ae92-4c73-91f6-326ec6e9f4e7)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU)
1. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6)
2. [MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT: Apple Silicon Metal dim=256 4L 8-Night Revision Matrix & True Multi-Slot Adapter Router](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:6a2a60ff19954982e3c1e413aaf099d3d56712b1883052f6c3595fd22c2c4fd2) (`gpt-6.1-terra`)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #24 Priorities
1. Harvest all completed Host R / VPS re-audits (`#51` `feat/titans-conflict-erase-multisession`, `#52` `feat/three-tier-capacity-pareto`, `#53` `feat/jack-r9-unified-gate`, `#54` `feat/temporal-wiki-arch-dim128`) plus Strong-T0 TemporalWiki, 16-Night LwF, and `MLX-DIM256` / `DISTRACTION-BPE` remediations (`->` final re-audits).
2. Harvest any finished MacBook Air Metal GPU runs (`MAC-W13-CODEX-MLX-TITANS-METAL`, `MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT`) and launch Host R CPU cross-family audits; before future MacBook Air runs, ensure local noreply git config (`Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`).
3. Monitor Wave 16 frontier sprints (`VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS`, `R-W16-CODEX-TITANS-ERASE-ABLATION`, `R-W16-CODEX-R10-CONTENT-GATE`, `R-W16-CODEX-BPE-PROSE-STRONG-RECALL`) and dispatch cross-family audits as they finish.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
