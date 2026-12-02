# TMT Swarm Coordinator Handoff — Wake #47

- **Timestamp:** `2026-12-01 ~23:05 CST` (`2026-12-02 ~05:05 UTC`)
- **CRITICAL QUOTA EVENT — Codex Global Weekly Usage Limit Hit (`2026-12-02T00:41Z–00:43Z`, resets `Dec 7th, 2026`):**
  - All `11` remaining Codex threads & `MAC-W24-CODEX-MLX-MAXSIM-RECALL-OOD-V2` failed with `"Usage limit reached"`. **DO NOT** launch, restart, or steer ANY `codex` thread until credits are added or quota resets (`Dec 7th, 2026`). ALWAYS explicitly pass `modelSelection` on `t3_thread_launch` (omitting `modelSelection` defaults to exhausted `codex`!).
- **CRITICAL OPERATIONAL RULE — Antigravity ACP Synchronous Execution:** T3 Code does NOT wake Antigravity ACP threads when a backgrounded shell command finishes. ALWAYS instruct `antigravity` workers (`gemini-4-hydrogen`, `gemini-4-neon`) to run EVERY command synchronously to completion and **NEVER** end their turn while any background shell task is still active.
- **Watchdog Cron (`scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7`):** **`45 min` (`2700000 ms`)** — healthy (`enabled=True`, `nextRunAt: 2026-12-02T05:40:02.483Z`, `lastRunStatus: succeeded`).
- **Ops Repo / Branch:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`, **NEVER** push/PR/comment to `upstream` `jrz97619761/test-model-thing`)
- **Upstream Discussion State:** `DISCUSSIONS=8 OPEN_ISSUES=18 OPEN_PRS=2` (re-checked `2026-12-02T04:55Z` / `22:55 CST`; `0` new discussion/PR updates since `2026-12-01T23:18Z`; tracked in [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md))

## Staged PR Drafts (`98` Total — `#01–#98`) & Wake #47 Harvests
1. **[PR Draft #97 — Wave 24 Single-Factor R10-Stable Ablation & Cadence-Matched Chatter Control](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/97-jack-r10-factored-ablation-cadence.md):** **`PASS WITH FINDINGS` (`0/0/0/3`, `0` blockers)** via [R-AUDIT-CLAUDE-R10-FACTORED-ABLATION](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:64e88f6f-54e1-4c93-8900-a3839791f822) (`127 passed in 499.01s (0:08:19)` on `262f2d95`, freeze `238609e7`, `0B` diff, `0` `.local`, `57/57` artifact hashes & `1,334` paired/Holm tests `<= 1e-14` verified).
2. **[PR Draft #98 — Partner I#15 LayerNorm-Scaled Gated KG-PPR Reinjection on TMT0 & GDN](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/98-kg-ppr-gdn-2hop-i15.md):** **`PASS WITH FINDINGS` (`0/0/0/2`, `0` blockers)** via [R-AUDIT-NEON-I15-KG-PPR-GDN-2HOP](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:f6e54de1-c37b-4dba-89f9-53ec6e6e3c57) (`117 passed in 9.82s` on `52119700`, freeze `0b082d41`, `0B` diff, `0` `.local`, `24` Holm tests `0/24` wins verified `<= 4.16e-16`).
3. **Partner `I#48/I#7` Audit (`feat/i48-hybrid-recall-headroom`):** [R-AUDIT-GROK-I48-HYBRID-RECALL-HEADROOM](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:10342a04-e091-4696-b32c-4919746a17bc) returned **`PASS WITH FINDINGS` (`0/0/1/0`, `135 passed in 18.60s`)** — verified `0.0` causality, `1.74%` param spread & all Holm CIs; sole `M1` is 3 CRLF->LF SHA-256 table entries (`blocks.py`, `model.py`, `checkpoint.py`), now under fast docs-only remediation `R-W25-FIX-NEON-I48-DIGESTS` -> stage **PR Draft `#99`** after clean verification!
4. **BREAKTHROUGH — Wave 25 `R12` Active Unlearning & Quorum Trust Gate (`feat/bpe-unlearning-trust-gate`):** [R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:184c90bf2853cb5bd5840d7945fd513af44494e1e7f72dad2b0402691a23d204) pushed `2cd7c4ba452caa9dd575b81019e60971fee413aa` over freeze `9fd73ab6c0bb77fa6d329a7979e3dd01d012d7e8` (`171 passed in 330.22s (0:05:30)`, `0B` `src/ test/` diff, `0` `.local`, post-freeze `scripts/report_distraction_trust_gate.py` disclosed). Cut obsolete answers `-33..52 pp` (`5x`) & `-38..71 pp` (`10x`, `0.00–2.19%` clean, `6/8` Holm-sig), wrote `100%` jump (`518/518`, `1,052/1,052`), spoof (`190/190`, `380/380`) & stripped (`160/160`, `320/320`) edits w/ `0` wrong/stale writes; honest `5x` unchanged dip `-5.9..-14.4 pp` (non-sig), dev `suppression_weight=0.0`. Grok audit active.
5. **BREAKTHROUGH — Partner `I#10` Strictly-Online Complex Recurrence & `2x2` Structured RTRL (`feat/i10-complex-rtrl-traces`):** [R-W25-HYDROGEN-I10-COMPLEX-RTRL](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e8286de4-18b4-4d91-845a-877b5bab17f7) pushed `bdf4a837489cb4636d8a414a33d7e651c875cb16` over freeze `9ef62c80a5fcfcb61499573b83c317e52086e2c0` (`118 passed in 18.42s`, `0B` `src/ test/` diff, `0` `.local`). `0` BPTT `complex_rtrl_2x2` matched unrolled BPTT to `5.96e-8` (`cos=1.00000003` vs diag `0.4035`), hit `100%/89%/75%` (`88.0%` mean) on `(7601..7645)` beating `tmt0` (`+56.33 pp p_holm=0.0022`), `gdn` (`+59.00 pp p_holm=0.0023`), & `complex_diag_trace` (`+44.67 pp p_holm=0.0103`), and beat `tmt0_multiscale` on BPB (`-0.829 p_holm=0.0202`) & `FormatCtrl` (`1.00` vs `0.40`); honest `~7.9x` CPU slowdown (`157.9` vs `1,242.9 tok/s`) & CL null (`p_holm=1.0`). Claude audit active.

- **VPS Local-Only Completed Rescues (`7` Branches Awaiting VPS GitHub Push Credentials for Host R Cross-Family Audit):**
  1. **`D#51` High-Power `n=10`:** `feat/diffusion-blocks-high-power-d51` @ `e49288e` (freeze `18eaa87b`, `290 passed in 200.64s`).
  2. **`I#15` KG PPR:** `feat/kg-ppr-memory-routing-i15` @ `dfbdb783` (freeze `29b35a0f`, `123 passed in 4.41s`).
  3. **`D#49` Nondegen Wave 24:** `feat/nondegen-starvation-smt-d49` @ `db0b72aa` (freeze `794bd105`, `308 passed in 293.11s`).
  4. **`D#47` Heterogeneous DiLoCo:** `feat/diloco-heterogeneous-chain` @ `944563b` (freeze `9bfb6330`, `128 passed in 9.88s`).
  5. **`I#48/I#7` Hybrid Attn:** `feat/hybrid-recurrent-attention` @ `32478145` (freeze `da29b879`, `134 passed in 8.07s`).
  6. **`T4` 3-Point Prose Anchor:** `feat/temporal-wiki-t4-3point-prose` @ `e0d4e844` (freeze `2ddfb5ab`, `152 passed in 210.73s`).
  7. **`T4` KL Prose Anchor v2:** `feat/temporal-wiki-t4-kl-anchor-v2` @ `8556c0f4` (freeze `fcf01a71`, `166 passed in 158.98s`).

## Active Non-Codex Fleet (`5` TMT Active + `1` Sibling TremOR = `6/6` Host R Aggregate; All `full-access`)

- **Host R (`5` TMT + `1` Sibling = `6/6` — `2` Claude + `2` Antigravity + `1` Grok TMT):**
  1. [R-W25-CLAUDE-D49-HARD-SPAN-STARVATION: Partner D#49 Non-Saturating Hard-Span Recurrence Starvation (GDN vs TMT0 vs SMT vs CMS-FFN)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:62aa1e4a79fda421117adc22e747cc1d46df4c46273bb1aeef3adfa1e17d22a8) (`claude-sonnet-5-5`, running, seeds `7201..7245`)
  2. [R-W25-FIX-NEON-I48-DIGESTS: Docs-Only Remediation of Grok M1 LF SHA-256 Digests on I#48 Hybrid SWA (Freeze 271cb14)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:3db9f6a4-9b9f-413e-be41-176af8826fdc) (`antigravity/gemini-4-neon`, running, sync ACP rule, launched Wake #47)
  3. [R-AUDIT-GROK-BPE-UNLEARNING-TRUST-GATE: Read-Only Cross-Family Audit of Wave 25 R12 BPE Unlearning 2cd7c4b (Freeze 9fd73ab)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:65592d90-c1a0-41e3-8021-59356ab5733a) (`cursor/grok-4.7`, running, launched Wake #47)
  4. [R-AUDIT-CLAUDE-I10-COMPLEX-RTRL: Read-Only Cross-Family Audit of Wave 25 Partner I#10 Complex RTRL bdf4a83 (Freeze 9ef62c8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:e540e52c-33ab-495a-ae6f-9f98a9f52978) (`claude-sonnet-5-5`, running, launched Wake #47)
  5. [R-W26-HYDROGEN-HYBRID-SWA-CL-CONSOLIDATION: Wave 26 Hybrid tmt0x3+swa Continual Learning Consolidation (<=25KB Salience, Selective LwF & T0-KL Anchor)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:5a8b1f7f-172e-4199-ba0b-9c76c7efb56a) (`antigravity/gemini-4-hydrogen`, running, sync ACP rule, seeds `7701..7745`, launched Wake #47)

- **VPS (`0` TMT + `3` sibling = `3/6` aggregate):** Parked for new TMT launches until `origin` GitHub push credentials are restored so the `7` completed local-only branches can be pushed & cross-family audited on Host R.
- **MacBook Air (`0/2` — Needs User Action):** Codex weekly quota exhausted; `claudeAgent` unauthenticated (`claude auth login` needed on MacBook Air). **`D#52` Robin** ([MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c), freeze `b5cc1b62d302baa3e1370a48081d16db6f42d5af`) finished `1,176.93s` held-out (`25` configs, exact `0.0` detach, `97.5%`@256 / `92.5%`@512 text indexes, `100%` Robin parser-backed write rule) & drafted `docs/mlx-robin-function-recall.md`, uncommitted in `/Users/mehdibadawi/.t3/worktrees/test-model-thing/feat-mlx-robin-function-80bd30274a5ac137`.
- **Host L (`0/3`):** `3.54 / 15.92 GB` free RAM (`77.8%` used, `GATE: OK`), parked awaiting explicit user restart of Ubuntu WSL2 (`/bin/true` hung).

## Host R WSL1 Compiled CPU Pytest Command (Include Verbatim in Every Host R Prompt)
```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```
*(Without these 3 env vars, `test_optimizer_traces_once` fails `assert 20 <= 2`; default WSL user uses `/root/tmt-venv-cpu`, not `/home/researcher/tmt-venv-cpu`.)*

## Next Wake Instructions (Wake #48)
1. Poll `t3_environment_links`, `t3_thread_list(allProjects: true)` on Host R & VPS, `orchestrator_capabilities` on MacBook Air, `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`, `git -C C:\Users\15126\test-model-thing-ops fetch origin --prune`, and upstream GitHub Discussions/Issues/PRs (read-only GraphQL).
2. Harvest any newly completed Host R threads:
   - `R-W25-FIX-NEON-I48-DIGESTS`: launch fast Grok/Claude re-audit on updated `origin/feat/i48-hybrid-recall-headroom` (`0`-byte diff vs `271cb14c`, `3` LF digests fixed) -> stage **PR Draft `#99`** cleanly at `0/0/0/0` `APPROVED`!
   - `R-AUDIT-GROK-BPE-UNLEARNING-TRUST-GATE` & `R-AUDIT-CLAUDE-I10-COMPLEX-RTRL`: stage PR Drafts **`#100+`** if `APPROVED`/`PASS WITH FINDINGS` (`0` blockers), or dispatch non-Codex remediation for any blockers.
   - `R-W25-CLAUDE-D49-HARD-SPAN-STARVATION` & `R-W26-HYDROGEN-HYBRID-SWA-CL-CONSOLIDATION`: dispatch non-author cross-family audits upon completion.
3. Check if VPS GitHub push credentials or MacBook Air `claude auth login` or Host L WSL2 have been restored by the owner; keep aggregate caps (`Host R <= 6`, `VPS <= 6`, `MacBook Air <= 2`, `Host L` RAM-gated) and NEVER launch `codex` until quota resets (`Dec 7th, 2026`).
4. Update `SWARM-BOARD.jsonl`, `SCOREBOARD.md`, `DISCUSSIONS.md`, and `HANDOFF.md`, keep the `45 min` cron (`nextRunAt: 2026-12-02T05:40:02.483Z`), and commit & push ONLY ops files to `origin swarm/ops`.
