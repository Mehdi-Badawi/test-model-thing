# TMT Swarm Orchestrator Handoff State

- **Updated:** 2026-12-01T16:58:00Z
- **Wake Count:** 10 *(Recommend context rotation on next wake if context grows long; full cluster state serialized below)*
- **GitHub Fork (`origin`):** `https://github.com/Mehdi-Badawi/test-model-thing.git`
- **GitHub Upstream (`upstream`, read-only, DO NOT push/PR):** `https://github.com/jrz97619761/test-model-thing.git`
- **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`TMT Swarm Continuous Iteration & Codex Sprint Loop`, keep at **15 min** during Codex Sprint; raise to 45–60 min after **`2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`**)
- **Codex Quota Sprint Deadline:** `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST` (~7h 00m remaining)

## Key Wake #10 Findings Driving Wave 7
1. **3-Tier Learnability Gating Eliminated Rare Chatter (`0/48`) & Recovered Prior Retention (`87.5–93.8%`), Leaving Fact Write-Rate Trade-Off:** `feat/three-tier-learnability-gate` (`1f253ad`, **128 passed**) rejected all 48 rare-chatter items cleanly, raised fact promotion precision from `35.64% -> 80.95%`, and raised raw-surprise prior retention from `54.17% -> 93.75%` via the `80/48` prior-balanced sleep split. Fact write rate dropped (`53.1% -> 32.3–35.4%`) and `80/48` was tuned on seeds `11, 22, 33` -> `R-W7-CODEX-3TIER-HELD-OUT-SEEDS` validates frozen `1f253ad` on 5 unseen seeds (`44–88`) and tests soft promotion recovery!
2. **Scaled (`dim=128`, 2L) 5-Architecture Comparison (`<= 1.554%` Param Spread):** `feat/scaled-arch-cl-bench` (`308e5ba`, **208 passed**, `169.28s`) confirmed **Titans achieved the lowest Eval BPB (`4.521` vs `tmt0 4.619`)**, but ran **`7.5x` slower on CPU (`827` vs `6,182 tok/s`)** -> `R-W7-CODEX-TITANS-CHUNK-OPT` implements compiled fixed-length chunks to close Titans' CPU speed gap!
3. **Buffer-Free LwF (`66.7%` prior) vs Online EWC AdamW Collapse (`25.0%` prior):** `feat/cl-regularization-baselines` (`e6492d7`, **162 passed in 85.09s**) revealed that coupled AdamW-EWC fails on `scoped_overlap` while buffer-free `LwF (α=1.0)` beats `CE Replay` (`62.5%`) with **0 replay buffer** -> `R-W7-CODEX-DECOUPLED-EWC-LWF-SLEEP` tests `Decoupled EWC` + `Buffer-Free LwF-Anchored Sleep` across 5 seeds (`11–55`)!
4. **`feat/gdn-cms-block` Fast-Forwarded to `62e0a46`:** `R-W6-FIX-GDN-CMS` fixed High #2 (`Block.restore` validates finite runtime fields before mutation, `107 passed in 4.01s`) -> fresh Codex re-audit (`VPS-REAUDIT2-CODEX-GDN-CMS`) running now!
5. **Wake #10 Completed Audits (3 New `APPROVE`s -> 20 Total Staged PR Drafts!):** `feat/jack-distraction-benchmark` (`5930b57` -> #18), `feat/sleep-dreaming-diverse` (`fb91c27` -> #19), and `feat/streaming-portable-sig` (`bb2ebb5` -> #20, resolving #13's portable-signature caveat).

## Linked Environments, Provider Circuit-Breakers & Runtime Notes
| Host | Environment ID | Project ID | Root Path | Status |
|---|---|---|---|---|
| **Host L (`DESKTOP-L0RSDJV`)** | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | `C:\Users\15126\test-model-thing` (`swarm/ops` in `C:\Users\15126\test-model-thing-ops`) | `4.07 GB` free (`GATE: OK`, `0/3` heavy active; keep clear of `wsl -e` and bare `python` on Host L) |
| **Host R (`DESKTOP-RQ4U46R`)** | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `D:\cl-work\test-model-thing` | `opencode-go` **CIRCUIT-BROKEN**; `6/6` active; WSL1 uses `~/tmt-venv-cpu` + `/var/tmp/tmt-gated-gxx-74c392b3/bin` (`g++`) + `/var/tmp/tmt-mlx-cache`; NEVER `pip install` inside WSL1 |
| **VPS (`srv1910071`)** | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `/home/clresearch/test-model-thing` | `6/6` active; `codex` & `claudeAgent`; `/home/clresearch/tmt-venv-cpu` with `PYTHONPATH=./src`; local branches audited via `existing_worktree` or branched with `startFromOrigin: false` |
| **MacBook** | Pending owner approval card (NOT yet in `t3_environment_links`; do NOT re-call `t3_environment_link`) | TBD upon link | TBD | Native Apple Silicon MLX target when linked |

## Approved Upstream PR Drafts Staged (20 Staged — DO NOT Open Upstream Without Owner Approval)
1. [swarm/pr-drafts/01-batched-training.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/01-batched-training.md) — `feat/batched-training` (`da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 97 CPU / 63 GPU).
2. [swarm/pr-drafts/02-sleep-consolidation.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/02-sleep-consolidation.md) — `feat/sleep-consolidation` (`53e7c53`) — **`APPROVE`** (`gemini-4-hydrogen`, 82/82 tests).
3. [swarm/pr-drafts/03-parallel-sweep-runtime.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/03-parallel-sweep-runtime.md) — `feat/parallel-sweep-runtime` (`add8f3b`, Issue `#9`) — **`APPROVE`** (`gemini-4-hydrogen`, 0 findings, 80/80).
4. [swarm/pr-drafts/04-cl-forgetting-benchmark.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/04-cl-forgetting-benchmark.md) — `feat/cl-forgetting-benchmark` (`a16a474`) — **`APPROVE`** (`claude-sonnet-5-5`, 94 CPU + 6 GPU).
5. [swarm/pr-drafts/05-tbptt-and-recall-probes.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/05-tbptt-and-recall-probes.md) — `feat/tbptt-and-recall-probes` (`3f8ada6`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 85/85).
6. [swarm/pr-drafts/06-diloco-p2p-proto.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/06-diloco-p2p-proto.md) — `feat/diloco-p2p-proto` (`ead8e60`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 0 findings, 106/106).
7. [swarm/pr-drafts/07-modular-adapter-cl.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/07-modular-adapter-cl.md) — `feat/modular-adapter-cl` (`ee9a6f5`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 0 findings, 84/84).
8. [swarm/pr-drafts/08-bpe-merge-perf.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/08-bpe-merge-perf.md) — `feat/bpe-merge-perf` (`795b2d2`, local commit; follow-up `feat/bpe-largevocab-opt` active) — **`APPROVE`** (`claude-sonnet-5-5`, 86/86).
9. [swarm/pr-drafts/09-gated-trace-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/09-gated-trace-block.md) — `feat/gated-trace-block` (`b2ec8ad`) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 84/84).
10. [swarm/pr-drafts/10-sleep-consolidation-v2.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/10-sleep-consolidation-v2.md) — `feat/sleep-consolidation-v2` (`02bc35c`, supersedes #2) — **`APPROVE`** (`gemini-4-hydrogen`, 0 findings, 93/93).
11. [swarm/pr-drafts/11-linux-cuda-install.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/11-linux-cuda-install.md) — `feat/linux-cuda-install` (`b6daf29`) — **`APPROVE`** (`cursor/grok-4.7`, 0 findings, 95/95).
12. [swarm/pr-drafts/12-titans-ttt-block.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/12-titans-ttt-block.md) — `feat/titans-ttt-block` (`290d3fb`) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 87/87).
13. [swarm/pr-drafts/13-streaming-bytefiles.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/13-streaming-bytefiles.md) — `feat/streaming-bytefiles` (`eba00bf`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 97/97).
14. [swarm/pr-drafts/14-cl-integrated-matrix.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/14-cl-integrated-matrix.md) — `feat/cl-integrated-matrix` (`fb04d6b`) — **`APPROVE`** (`claude-sonnet-5-5`, 146/146).
15. [swarm/pr-drafts/15-multisession-sleep-cl.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/15-multisession-sleep-cl.md) — `feat/multisession-sleep-cl` (`ab5e16b`) — **`APPROVE`** (`gemini-4-hydrogen`, 106/106).
16. [swarm/pr-drafts/16-three-tier-memory-bridge.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/16-three-tier-memory-bridge.md) — `feat/three-tier-memory-bridge` (`bf0060e`) — **`APPROVE`** (`claude-sonnet-5-5`, 115/115).
17. [swarm/pr-drafts/17-batched-vectorized-trace.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/17-batched-vectorized-trace.md) — `feat/batched-vectorized-trace` (`5ab99a2`, local commit stacked on `da6a211`) — **`APPROVE`** (`claude-sonnet-5-5`, 119/119, 32/32 bit-exact).
18. [swarm/pr-drafts/18-jack-distraction-benchmark.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/18-jack-distraction-benchmark.md) — `feat/jack-distraction-benchmark` (`5930b57`) — **`APPROVE`** (`claude-sonnet-5-5`, 84/84, 2 Med notes).
19. [swarm/pr-drafts/19-sleep-dreaming-diverse.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/19-sleep-dreaming-diverse.md) — `feat/sleep-dreaming-diverse` (`fb91c27`, local commit) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 114/114).
20. [swarm/pr-drafts/20-streaming-portable-sig.md](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/20-streaming-portable-sig.md) — `feat/streaming-portable-sig` (`bb2ebb5`, local commit resolving #13's portable-signature caveat) — **`APPROVE`** (`claude-sonnet-5-5`, 0 Crit/High/Med, 113/113).

## Live Parallel Workers & Audits (12 Active Across Host R + VPS; 0 Heavy on Host L)
### Host R (`6/6` Active — All Codex `gpt-6.2-sol xhigh`)
- [R-W6-CODEX-JACK-SLEEP-BENCH: Evaluate Sleep KL & Salience-Gated Consolidation on tmt distraction-benchmark (0x..10x)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:daa686ffc53f6b1dc4c74d88c0085298bd320805ab57777fda7bc62c0f1e8844) (`feat/jack-distraction-sleep-eval`)
- [R-W6-CODEX-META-3TIER-SLEEP: Meta-Unrolled Titans Tier-2 M + Wake-to-Sleep Tier-3 Consolidation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:23eb520e535c6a153d14f75c10a509f35888b6d084c2c7ebd8a89364be752e99) (`feat/meta-titans-3tier-sleep`)
- [R-W6-CODEX-MULTISESSION-V3: Recency-Balanced 50/50 Stratified Sleep Consolidation Across 4 Nights](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:0e3e96fa38940c369a142b931cb0277e4b0b09130946526c842e099f41630197) (`feat/multisession-recency-balanced`)
- [R-W7-CODEX-3TIER-HELD-OUT-SEEDS: Out-of-Sample 5-Seed Validation & Fact-Recall Recovery for 3-Tier Learnability Gating](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ca456eeb0d89f179885b22134f052fee5a7debd6f0df00a59fde5c8f3255b33b) (`feat/three-tier-heldout-validation`)
- [R-W7-CODEX-DECOUPLED-EWC-LWF-SLEEP: Decoupled EWC (Fixing AdamW Collapse) + Buffer-Free LwF-Anchored Sleep Consolidation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:0af64d3e105fd74f1f4c4839db13403c6f9c563252b581543b7e11a788f894d7) (`feat/buffer-free-lwf-ewc-sleep`)
- [R-W7-CODEX-TITANS-CHUNK-OPT: Compiled Chunked Fast-Weight Updates for Titans (Closing the 7.5x CPU Speed Gap)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:6d03f33f8e68d91c2c70ccdaa49180bc79c5b7d2e5620d5321f66d43200061da) (`feat/titans-chunked-compiled`)

### VPS (`6/6` Active)
- [VPS-AUDIT-CLAUDE-TITANS-META: Cross-Family Audit of origin/feat/titans-episodic-meta (9ca1ced)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:c61855c0da439c84e39a53863c85d86bedfce98dbe5fb04239d8051ea57f38a3) (`claude-sonnet-5-5 high`)
- [VPS-W6-CODEX-BPE-LARGEVOCAB: Fix Large-Vocab BPE Regression & Mutation-Safe Merge Index](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4bab875725c381d49b6e059cdf3f3a31dbdb2a1af33f640a7f35aedea8f212d5) (`codex/gpt-6.2-sol xhigh`)
- [VPS-REAUDIT2-CODEX-GDN-CMS: Fresh Re-Audit of feat/gdn-cms-block (62e0a46)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:77b4c8fc602451fa93582575349f4533fa2f80bdcf68b77b413b7d9396df92ae) (`codex/gpt-6.2-sol high`)
- [VPS-AUDIT-CLAUDE-3TIER-V2: Cross-Family Audit of origin/feat/three-tier-learnability-gate (1f253ad)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:63819ea74d645f3b02204b670f930555efa1f7a9d88113786ba17977dc56bd71) (`claude-sonnet-5-5 high`)
- [VPS-AUDIT-CLAUDE-SCALED-ARCH: Cross-Family Audit of origin/feat/scaled-arch-cl-bench (308e5ba)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:5660f9028f4adb8a789775fecb01191dcff1fbf983befc4c7c5f21e5508e0e9c) (`claude-sonnet-5-5 high`)
- [VPS-AUDIT-CLAUDE-EWC-LWF: Cross-Family Audit of feat/cl-regularization-baselines (e6492d7)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:366c024a089085e3ff328f7d78ba0e2913a201aec51b37580749dfa2c28af65d) (`claude-sonnet-5-5 high`, `existing_worktree`)

## Immediate Wake #11 Priorities
1. Collect audit verdicts (`VPS-REAUDIT2-CODEX-GDN-CMS`, `VPS-AUDIT-CLAUDE-TITANS-META`, `VPS-AUDIT-CLAUDE-3TIER-V2`, `VPS-AUDIT-CLAUDE-SCALED-ARCH`, `VPS-AUDIT-CLAUDE-EWC-LWF`) -> stage approved PR drafts #21+ (if `62e0a46` GDN/CMS approves, stage PR draft immediately!) or launch remediations.
2. Read completed Wave 6/7 Codex workers (`VPS-W6-CODEX-BPE-LARGEVOCAB`, `R-W6-CODEX-JACK-SLEEP-BENCH`, `R-W6-CODEX-META-3TIER-SLEEP`, `R-W6-CODEX-MULTISESSION-V3`, Wave 7) -> launch non-author cross-family audits and keep Codex `gpt-6.2-sol xhigh` slots filled!
3. Check `t3_environment_links` for MacBook connectivity; once linked, clone `Mehdi-Badawi/test-model-thing` and dispatch native Apple Silicon MLX benchmarks.
4. Keep the 15-min watchdog active until after **`2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`**, then raise to 45–60 min.
