# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T17:13:00Z
- **Wake Count:** 11 *(Clean serialization preserved; consider context rotation if context grows heavy)*
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, keep at **15 min** during Codex Sprint; raise to 45–60 min after **`2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`**)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST` (~6h 47m remaining)

## Key Wake #11 Breakthroughs & Audit Resolutions
1. **THREE New `APPROVE`s -> 23 Total Staged PR Drafts!**
   - `feat/gdn-cms-block` (`62e0a46`): **`APPROVED` (`0 Crit / 0 High / 0 Med / 0 Low`)** (`VPS-REAUDIT2-CODEX-GDN-CMS`, 107 passed in 2.44s, 18/18 atomic `Block.restore`/`Model.restore`/`checkpoint.load` rejections on `gdn` & `cms`) -> PR Draft #21.
   - `feat/titans-episodic-meta` (`9ca1ced`): **`APPROVED`** (`VPS-AUDIT-CLAUDE-TITANS-META`, 106 passed in 29.92s, 3,000-ep zero leakage, `77.41%` / `+53.71 pp` 32-tok `live - reset M`; 2 Med variance/slow-param finiteness caveats addressed via `a21212e` & `VPS-W8-CODEX-CHECKPOINT-FINITE-ALL`) -> PR Draft #22.
   - `feat/three-tier-learnability-gate` (`1f253ad`): **`APPROVED`** (`VPS-AUDIT-CLAUDE-3TIER-V2`, 128 passed in 25.71s, 0 rare chatter & `91.1%/95.5%` fact precision reproduced across 6 independent held-out seeds `44–99`) -> PR Draft #23.
2. **Wave 6 Deliveries Completed & Sent to Cross-Family Audits / Wave 8 Extensions:**
   - **`R5` Beat `R2` on Revised Acquisition & IFR (`feat/jack-distraction-sleep-eval` @ `187e001`, 87 passed):** At `10x` distraction, `R5 Salience-Gated Sleep KL` hit **`97.92%` unchanged / `83.33%` revised (`+14.58 pp` over R2) / `0.3213` IFR (`+30.8%` over R2)** admitting `720/720` revisions and `0/2,160` chatter -> `VPS-AUDIT-CLAUDE-JACK-SLEEP` + Wave 8 `R7` Dual-Gated Wake+Sleep (`R-W8-CODEX-JACK-SLEEP-GATED-WAKE`).
   - **Clipped Meta-Titans `85.16%` + Tier-3 `M -> slow` Sleep (`feat/meta-titans-3tier-sleep` @ `a21212e`, 115 passed):** Global grad clip `1.0` lifted 32-tok recall `77.41 ± 26.33% -> 85.16 ± 15.34%` (`94.9%, 93.1%, 67.5%`), diagnosed Seed 33 init sensitivity, and scoped `M -> slow` Sleep transferred **`+38.54 pp`** (`62.50%`) with **`0.0` prior-logit drift** -> `VPS-AUDIT-CLAUDE-META-3TIER` + 4-night `R-W8-CODEX-META-TITANS-MULTISESSION`.
   - **Recency-Balanced 50/50 Multi-Session (`feat/multisession-recency-balanced` @ `98217f2`, 127 passed):** `sleep_origin_kl_recency_50_50` recovered `S4` to `70.83%` (`+25.00 pp`), `1,044` Night-2 resume tensors identical -> `VPS-AUDIT-CLAUDE-MULTISESSION-V3`.
   - **BPE Large-Vocab Fix (`feat/bpe-largevocab-opt` @ `16363cd`, 94 passed in 4.03s):** `1.72–3.93x` faster than `795b2d2` on `5k–50k` dense random bytes, `10.45–13.32x` vs pre-index on Python indent, mutation-safe `ranks` -> `VPS-AUDIT-CLAUDE-BPE-V2`.
   - **2 Surgical Audit Remediations Dispatched:** `R-W8-FIX-SCALED-ARCH` (M1 Sleep token parity + M2 `/var/tmp` in `WAVE3-MATRIX.md`) and `VPS-W8-FIX-EWC-LWF` (H1 `/home/...` scrub + M1 high-λ EWC `1e4/1e5` sweep).

## Linked Environments, Provider Circuit-Breakers & Runtime Notes
| Host | Environment ID | Project ID | Root Path | Status |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `4.23 GB` free (`GATE: OK`, `0/3` heavy active; keep clear of `wsl -e` and bare `python` on Host L) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `opencode-go` **CIRCUIT-BROKEN**; `6/6` active; WSL1 uses `~/tmt-venv-cpu` + `/var/tmp/tmt-gated-gxx-74c392b3/bin` (`g++`) + `/var/tmp/tmt-mlx-cache`; NEVER `pip install` inside WSL1 |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `6/6` active; `codex` & `claudeAgent`; `/home/clresearch/tmt-venv-cpu` with `PYTHONPATH=./src`; local branches audited via `existing_worktree` or branched with `startFromOrigin: false` |
| **MacBook** | Pending owner approval card (NOT yet in `t3_environment_links`; do NOT re-call `t3_environment_link`) | TBD upon link | TBD | Native Apple Silicon MLX target when linked |

## Approved Upstream PR Drafts Staged (23 Staged — DO NOT Open Upstream Without Owner Approval)
1. [swarm/pr-drafts/01-batched-training.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md) — `feat/batched-training` (`da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 97 CPU / 63 GPU).
2. [swarm/pr-drafts/02-sleep-consolidation.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/02-sleep-consolidation.md) — `feat/sleep-consolidation` (`53e7c53`) — **`APPROVE`** (`gemini-4-hydrogen`, 82/82).
3. [swarm/pr-drafts/03-parallel-sweep-runtime.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/03-parallel-sweep-runtime.md) — `feat/parallel-sweep-runtime` (`add8f3b`, Issue `#9`) — **`APPROVE`** (`gemini-4-hydrogen`, 0 findings, 80/80).
4. [swarm/pr-drafts/04-cl-forgetting-benchmark.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/04-cl-forgetting-benchmark.md) — `feat/cl-forgetting-benchmark` (`a16a474`) — **`APPROVE`** (`claude-sonnet-5-5`, 94 CPU + 6 GPU).
5. [swarm/pr-drafts/05-tbptt-and-recall-probes.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/05-tbptt-and-recall-probes.md) — `feat/tbptt-and-recall-probes` (`3f8ada6`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 85/85).
6. [swarm/pr-drafts/06-diloco-p2p-proto.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/06-diloco-p2p-proto.md) — `feat/diloco-p2p-proto` (`ead8e60`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 0 findings, 106/106).
7. [swarm/pr-drafts/07-modular-adapter-cl.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/07-modular-adapter-cl.md) — `feat/modular-adapter-cl` (`ee9a6f5`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 0 findings, 84/84).
8. [swarm/pr-drafts/08-bpe-merge-perf.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/08-bpe-merge-perf.md) — `feat/bpe-merge-perf` (`795b2d2`, local commit; v2 `feat/bpe-largevocab-opt` in audit) — **`APPROVE`** (`claude-sonnet-5-5`, 86/86).
9. [swarm/pr-drafts/09-gated-trace-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/09-gated-trace-block.md) — `feat/gated-trace-block` (`b2ec8ad`) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 84/84).
10. [swarm/pr-drafts/10-sleep-consolidation-v2.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/10-sleep-consolidation-v2.md) — `feat/sleep-consolidation-v2` (`02bc35c`, supersedes #2) — **`APPROVE`** (`gemini-4-hydrogen`, 0 findings, 93/93).
11. [swarm/pr-drafts/11-linux-cuda-install.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/11-linux-cuda-install.md) — `feat/linux-cuda-install` (`b6daf29`) — **`APPROVE`** (`cursor/grok-4.7`, 0 findings, 95/95).
12. [swarm/pr-drafts/12-titans-ttt-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/12-titans-ttt-block.md) — `feat/titans-ttt-block` (`290d3fb`) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 87/87).
13. [swarm/pr-drafts/13-streaming-bytefiles.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/13-streaming-bytefiles.md) — `feat/streaming-bytefiles` (`eba00bf`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 97/97).
14. [swarm/pr-drafts/14-cl-integrated-matrix.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/14-cl-integrated-matrix.md) — `feat/cl-integrated-matrix` (`fb04d6b`) — **`APPROVE`** (`claude-sonnet-5-5`, 146/146).
15. [swarm/pr-drafts/15-multisession-sleep-cl.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/15-multisession-sleep-cl.md) — `feat/multisession-sleep-cl` (`ab5e16b`) — **`APPROVE`** (`gemini-4-hydrogen`, 106/106).
16. [swarm/pr-drafts/16-three-tier-memory-bridge.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/16-three-tier-memory-bridge.md) — `feat/three-tier-memory-bridge` (`bf0060e`) — **`APPROVE`** (`claude-sonnet-5-5`, 115/115).
17. [swarm/pr-drafts/17-batched-vectorized-trace.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/17-batched-vectorized-trace.md) — `feat/batched-vectorized-trace` (`5ab99a2`, local commit stacked on `da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 119/119, 32/32 bit-exact).
18. [swarm/pr-drafts/18-jack-distraction-benchmark.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/18-jack-distraction-benchmark.md) — `feat/jack-distraction-benchmark` (`5930b57`) — **`APPROVE`** (`claude-sonnet-5-5`, 84/84).
19. [swarm/pr-drafts/19-sleep-dreaming-diverse.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/19-sleep-dreaming-diverse.md) — `feat/sleep-dreaming-diverse` (`fb91c27`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 114/114).
20. [swarm/pr-drafts/20-streaming-portable-sig.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/20-streaming-portable-sig.md) — `feat/streaming-portable-sig` (`bb2ebb5`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 113/113).
21. [swarm/pr-drafts/21-gdn-cms-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/21-gdn-cms-block.md) — `feat/gdn-cms-block` (`62e0a46`) — **`APPROVE`** (`codex/gpt-6.2-sol`, **0 Crit/High/Med/Low**, 107/107).
22. [swarm/pr-drafts/22-titans-episodic-meta.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/22-titans-episodic-meta.md) — `feat/titans-episodic-meta` (`9ca1ced`) — **`APPROVE`** (`claude-sonnet-5-5`, 106/106, `77.41%` / `+53.71 pp` 32-tok recall).
23. [swarm/pr-drafts/23-three-tier-learnability-gate.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/23-three-tier-learnability-gate.md) — `feat/three-tier-learnability-gate` (`1f253ad`, extends #16) — **`APPROVE`** (`claude-sonnet-5-5`, 128/128, 6-seed held-out confirmed).

## Live Parallel Workers & Audits (12 Active Across Host R + VPS; 0 Heavy on Host L)
### Host R (`6/6` Active)
- [R-W7-CODEX-3TIER-HELD-OUT-SEEDS: Out-of-Sample 5-Seed Validation & Fact-Recall Recovery for 3-Tier Learnability Gating](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ca456eeb0d89f179885b22134f052fee5a7debd6f0df00a59fde5c8f3255b33b) (`feat/three-tier-heldout-validation`, `codex/gpt-6.2-sol xhigh`)
- [R-W7-CODEX-DECOUPLED-EWC-LWF-SLEEP: Decoupled EWC (Fixing AdamW Collapse) + Buffer-Free LwF-Anchored Sleep Consolidation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:0af64d3e105fd74f1f4c4839db13403c6f9c563252b581543b7e11a788f894d7) (`feat/buffer-free-lwf-ewc-sleep`, `codex/gpt-6.2-sol xhigh`)
- [R-W7-CODEX-TITANS-CHUNK-OPT: Compiled Chunked Fast-Weight Updates for Titans (Closing the 7.5x CPU Speed Gap)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:6d03f33f8e68d91c2c70ccdaa49180bc79c5b7d2e5620d5321f66d43200061da) (`feat/titans-chunked-compiled`, `codex/gpt-6.2-sol xhigh`)
- [R-W8-FIX-SCALED-ARCH: Remediate Claude Audit Findings (M1, M2, L1–L3) on feat/scaled-arch-cl-bench](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:e8ad1fa9e2d9611287cbdd74cf0ff2a569e84a472580809bdf3356d89f42140e) (`fix/scaled-arch-audit` -> `origin/feat/scaled-arch-cl-bench`, `claude-sonnet-5-5 medium`)
- [R-W8-CODEX-JACK-SLEEP-GATED-WAKE: Dual-Gated Wake + Sleep KL (R7) on tmt distraction-benchmark (0x..10x)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:c63a440202d751e33776b17eadcf4f566c9957ba6d1406ccb8c1f73746274249) (`feat/jack-distraction-wake-gate`, `codex/gpt-6.2-sol xhigh`)
- [R-W8-CODEX-META-TITANS-MULTISESSION: 4-Night Multi-Session Continual Learning with Clipped Meta-Titans Tier-2 M -> Tier-3 Sleep](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:25cb1372292274d9b82ad4301e6fbf4e5e1fea9d4c9872e01e7488e7440add62) (`feat/meta-titans-multisession`, `codex/gpt-6.2-sol xhigh`)

### VPS (`6/6` Active)
- [VPS-AUDIT-CLAUDE-JACK-SLEEP: Cross-Family Audit of origin/feat/jack-distraction-sleep-eval (187e001)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:bc265651fbc91741daa90400b1129f11b8f11ce2f21c5a2bfd20963ebd9a1771) (`claude-sonnet-5-5 high`)
- [VPS-AUDIT-CLAUDE-META-3TIER: Cross-Family Audit of origin/feat/meta-titans-3tier-sleep (a21212e)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:25306070527ba6738c4b47788d335ea9580b0548fa6c6651354cb1677d0370ea) (`claude-sonnet-5-5 high`)
- [VPS-AUDIT-CLAUDE-MULTISESSION-V3: Cross-Family Audit of origin/feat/multisession-recency-balanced (98217f2)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:e218bff4c07f2d15370e147841f6a5d249b483eb61516afb9b233f54dc642227) (`claude-sonnet-5-5 medium`)
- [VPS-AUDIT-CLAUDE-BPE-V2: Cross-Family Audit of feat/bpe-largevocab-opt (16363cd)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:281478eababbf9131c8d9f1b822ac0d83e42bd225c42ed7c1106c3f61ce071b7) (`claude-sonnet-5-5 high`, `existing_worktree`)
- [VPS-W8-FIX-EWC-LWF: Remediate Claude Audit H1 & M1 on feat/cl-regularization-baselines](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:6668a7086d26be330d9f9eddf4210cd8d169c6463a8c3990ec0b1423fa402819) (`codex/gpt-6.2-sol high`, `existing_worktree`)
- [VPS-W8-CODEX-CHECKPOINT-FINITE-ALL: Harden Checkpoint Save/Load Finiteness Across All Model, Optimizer & Runtime Tensors](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:6bc64907387300ac1ef9014dff311f49c9b922be5fa87defc592c0e60b021cfa) (`codex/gpt-6.2-sol xhigh`)

## Immediate Wake #12 Priorities
1. Collect verdicts from the 4 VPS Wave 6 Claude audits (`JACK-SLEEP`, `META-3TIER`, `MULTISESSION-V3`, `BPE-V2`) -> stage PR drafts #24+ or launch fixes.
2. Launch fresh non-author re-audits for `R-W8-FIX-SCALED-ARCH` (`feat/scaled-arch-cl-bench`) and `VPS-W8-FIX-EWC-LWF` (`feat/cl-regularization-baselines`), plus audits for completed Wave 7/8 Codex threads (`TITANS-CHUNK-OPT`, `DECOUPLED-EWC-LWF-SLEEP`, `3TIER-HELD-OUT-SEEDS`, `CHECKPOINT-FINITE-ALL`, `JACK-SLEEP-GATED-WAKE`, `META-TITANS-MULTISESSION`).
3. Check `t3_environment_links` for MacBook connectivity; once linked, clone `Mehdi-Badawi/test-model-thing` and dispatch native Apple Silicon MLX workers.
4. Keep 15-min watchdog unchanged until after **`2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`**, then raise to 45–60 min.
