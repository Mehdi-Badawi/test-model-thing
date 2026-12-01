# TMT Swarm Handoff (Wake #17 — `2026-12-01T18:45:00Z`)

## 1. Repository & Operational Rules
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin` branch `swarm/ops`)
- **Code Repo:** `C:\Users\15126\test-model-thing` (`origin`: `Mehdi-Badawi/test-model-thing`)
- **HARD SAFETY RULE:** **NEVER** push, open PRs, or comment on `upstream` (`jrz97619761/test-model-thing`). Push ONLY to fork `origin` (`Mehdi-Badawi/test-model-thing`). All PR drafts in `swarm/pr-drafts/` stay local for owner review.
- **Watchdog Cron (`scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7`):** Leave untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
- **Host Safety & Provider Options:**
  - Host L headroom check: `powershell -NoProfile -File C:\Users\15126\test-model-thing-ops\swarm\check_headroom.ps1 -ActiveWorkers <L_active> -MaxWorkers 3` (keep `0` heavy workers on Host L unless needed; currently `4.08 GB` free, `0/3` active).
  - Host L PowerShell 5.1: ALWAYS use `;` (never `&&`), never bare `python`, never `wsl -e`, and read/write `SWARM-BOARD.jsonl` exclusively with .NET `UTF8` / `UTF8Encoding($false)` (never `Set-Content` or `Out-File`).
  - Host R WSL1 recipe: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (never `pip install`).
  - VPS recipe: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (never `python -I`, never `pip install`, never `git push`).
  - `modelSelection.options`: `codex/gpt-6.2-sol` -> `{"reasoningEffort":"xhigh"|"high"}`; `claudeAgent/claude-sonnet-5-5` -> `{"effort":"high"|"medium"}`; `antigravity/gemini-4-hydrogen` -> `{"thought_level":"medium"}`; `cursor/grok-4.7` -> `{"reasoning_effort":"medium"}`. (`opencode-go` circuit-broken.)

## 2. Linked Environments (`t3_environment_links`)
- **Host L:** `f15dd948-e46f-4ee0-9913-2ea337974780` | project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `0/3` active (`4.08 GB` free RAM)
- **Host R:** `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6/6` active
- **VPS:** `f0a6662e-c1c4-40e0-a011-9cfe95483785` | project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6/6` active
- **MacBook:** Still not listed in `t3_environment_links` (never re-call `t3_environment_link`).

## 3. What Changed in Wake #17
- **2 New Approved PR Drafts Staged (`#35` & `#36`):**
  - **[PR Draft #35](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/35-scaled-lwf-arch-matrix.md)** (`feat/scaled-lwf-arch-matrix` @ `f3240537eeaf27be435511833585cc40a00f3dbd`, VPS local pending push/sync): **`APPROVE`** via `VPS-AUDIT-CLAUDE-SCALED-LWF` (`223 passed in 263.89s`, `0` Crit/High, `2` Med `M1`/`M2` + `5` Low). Includes explicit disclosures that Titans `Plain LwF` (`66.25%`) trailed `Titans Online` (`72.50%`, `100%` unchanged) and that `56,100 B` Hybrid (`9.9609%` of Sleep KL payload) is `~55x` raw `CE Replay` (`1,024 B`, `~450x` with `398–405 kB` anchor weights).
  - **[PR Draft #36](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/36-jack-distraction-sleep-eval.md)** (`origin/feat/jack-distraction-sleep-eval` @ `0050d2c4ac9c440080891998e0ef59f02a502bbc`): **`APPROVE`** via `VPS-REAUDIT-CLAUDE-JACK-SLEEP` (`89 passed in 312.22s`, **`0` Crit / `0` High / `0` Med** / `5` Low). Closed `H1` familiar-prompt scope + stress (`6,071/6,071` familiar chatter, `0/409` novel fact), `M2` cross-build variance, `M3` `R5-Matched` (`521/525/547` rev records, `+8.33 / -14.58 pp`), and `L5` CLI docs.
- **2 Remediations Pushed & Queued for Re-Audit:**
  - `R-W12-FIX-SCALED-ARCH-DOCSTRING` pushed **`06b71d1`** to `origin/feat/scaled-arch-cl-bench` (`217 passed in 117.39s`, `0` control bytes, AST identical outside `sleep_arm` docstring) -> `R-REAUDIT3-CODEX-SCALED-ARCH` running on Host R.
  - `R-W11-FIX-JACK-WAKE-GATE` pushed **`b7a36ea`** to `origin/feat/jack-distraction-wake-gate` (`95 passed in 397.45s`, `0` forbidden strings, `R7_ungated_backfill` `25,920` steps & `1,386/1,494` counts closing `H1`, `H2`, `M3–M5`) -> `VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE` running on VPS.
- **3 Completed Sprints Audited in Wake #17:**
  - `R-W10-CODEX-JACK-HARD-GATE` pushed **`14bfdaa`** (freeze `466f89f`, `98 passed`): Hard held-out `10x` `(44, 55, 66)` **`R8` `96.67%` unch / `66.67%` fam rev / `100.00%` novel fact / `98.98%` fam chatter rej / `98.58%` novel chatter rej / `0.9689` IFR** vs `R7` `64.17 / 54.17 / 0.00 / 0.00 / 100.00 / 0.7271`; honest regressions on Standard Held-Out `10x` (`41.60%` chatter rej vs `R7` `100%`), Hard Held-Out `5x` fam rev (`29.17%`), and Hard Dev `10x` novel (`91.67%`). Audited by `VPS-AUDIT-CLAUDE-JACK-HARD-GATE` while `R-W12-CODEX-R9-UNIFIED-GATE` builds unified `R9`.
  - `VPS-W11-CODEX-SELF-LOCALIZED-SLEEP` (`47083fa`, freeze `a635646`, `126 passed`, VPS local): all `3` label-free arms hit `100%` localization prec/rec & `0.0` drift across `120` held-out records `(44..88)`, matching oracle (`80.31 / 73.21%` N4, `S3` rev `5 -> 42.5%`). Audited by `VPS-AUDIT-CLAUDE-SELF-LOCALIZED`.
  - `VPS-W11-CODEX-3TIER-JOINT-LWF` (`c4ace72`, freeze `6a16674`, `168 passed`, VPS local): honest 1-night 7-seed negative (`Joint zero 57.14/85.71`, `hybrid 41.96/92.86`, `staged 41.07/91.07`) + 2-night held-out `(44..66)` win (`Joint hybrid 0/48` Night-2 rare writes & `4.17 -> 100%` rev vs `8/48`). Audited by `VPS-AUDIT-CLAUDE-3TIER-JOINT`.
- **1 Resumed Audit & 2 Wave 12 Sprints Launched:**
  - Resumed `R-AUDIT-GEMINI-MODULAR-TBPTT` (`70fe692`) on Host R.
  - Launched `R-W12-CODEX-R9-UNIFIED-GATE` (`feat/jack-r9-unified-gate`) and `R-W12-CODEX-TEMPORAL-WIKI-ARCH-128` (`feat/temporal-wiki-arch-dim128`) on Host R.

## 4. Staged PR Drafts (`36` Total — DO NOT Open on `upstream` Without Owner Approval)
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
35. [`35-scaled-lwf-arch-matrix.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/35-scaled-lwf-arch-matrix.md) (`feat/scaled-lwf-arch-matrix` @ `f324053`, VPS local pending push/sync)
36. [`36-jack-distraction-sleep-eval.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/36-jack-distraction-sleep-eval.md) (`feat/jack-distraction-sleep-eval` @ `0050d2c`)

## 5. Active 12/12 Cluster Roster
### Host R (`6/6` slots)
1. [R-AUDIT-GEMINI-MODULAR-TBPTT: Cross-Family Audit of origin/feat/modular-tbptt-cl-matrix (70fe692)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:0860f558-d99a-4541-98dd-bcbce6f35162) *(resumed)*
2. [R-AUDIT-GROK-TITANS-CHUNK-MULTI: Cross-Family Audit of origin/feat/titans-compiled-3tier-multisession (a8ed2f3)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:82526d3a-eb76-4a57-99c1-4ca59cfb3de1)
3. [R-W12-CODEX-SELECTIVE-LWF-8NIGHT: Conflict-Masked Selective Buffer-Free LwF to Fix N5-N6 Revision Collapse Over 8 Nights](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:65d6ba16-54b8-432b-bafd-c9b8caa8c57b)
4. [R-REAUDIT3-CODEX-SCALED-ARCH: Final Re-Audit of origin/feat/scaled-arch-cl-bench (06b71d1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:401614d1-533e-452b-8ad5-5323f174ef78)
5. [R-W12-CODEX-R9-UNIFIED-GATE: Label-Free R9 Gate Unifying Standard, Hard Adversarial & Mixed Regimes](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:468a94d9-287b-4a92-98de-856f34c7cd11)
6. [R-W12-CODEX-TEMPORAL-WIKI-ARCH-128: Natural-Language BPE Mini-TemporalWiki 5-Arch + Modular Adapter Comparison](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:ecc3a5da-5282-45e4-b504-65921c0eff5e)

### VPS (`6/6` slots)
1. [VPS-AUDIT-CLAUDE-TEMPORAL-WIKI: Cross-Family Audit of feat/temporal-wiki-bpe-bench (3279c83)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:5918a5a4-1bf6-48b9-b0b7-8a7891f1757b)
2. [VPS-AUDIT-CLAUDE-ROLLING-8NIGHT: Cross-Family Audit of origin/feat/rolling-lwf-8night-stress (9a2334a)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:fdf8a1cf-1e61-4e6a-84ff-1517ce655d1b)
3. [VPS-AUDIT-CLAUDE-SELF-LOCALIZED: Cross-Family Audit of feat/self-localized-titans-sleep (47083fa)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:b2573c31-55bb-402d-b9d6-69e11abd1342)
4. [VPS-AUDIT-CLAUDE-3TIER-JOINT: Cross-Family Audit of feat/three-tier-joint-lwf-pareto (c4ace72)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:43c9b621-a79f-45ef-9b12-a27de803988a)
5. [VPS-AUDIT-CLAUDE-JACK-HARD-GATE: Cross-Family Audit of origin/feat/jack-adversarial-importance-gate (14bfdaa)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:35687052-5037-45da-9cee-dcd34708331f)
6. [VPS-REAUDIT-CLAUDE-JACK-WAKE-GATE: Re-Audit of origin/feat/jack-distraction-wake-gate (b7a36ea)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:c0076b3e-bc26-4c25-8233-1390ac92fc72)

## 6. Wake #18 Priorities
1. Harvest all completed audits/re-audits from Host R (`R-AUDIT-GEMINI-MODULAR-TBPTT`, `R-AUDIT-GROK-TITANS-CHUNK-MULTI`, `R-REAUDIT3-CODEX-SCALED-ARCH`) and VPS (`TEMPORAL-WIKI`, `ROLLING-8NIGHT`, `SELF-LOCALIZED`, `3TIER-JOINT`, `JACK-HARD-GATE`, `JACK-WAKE-GATE`); stage PR drafts for any `APPROVE`s and immediately remediate any `CHANGES_REQUESTED`.
2. When `R-W12-CODEX-SELECTIVE-LWF-8NIGHT`, `R-W12-CODEX-R9-UNIFIED-GATE`, or `R-W12-CODEX-TEMPORAL-WIKI-ARCH-128` finishes on Host R, dispatch cross-family `claudeAgent/claude-sonnet-5-5` audits on VPS.
3. For VPS-local `APPROVE`d branches (`feat/scaled-lwf-arch-matrix`, plus any newly approved VPS-local branches), note push-sync readiness if an owner/push-capable worker should mirror them to fork `origin` (keeping `upstream` strictly untouched).
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
