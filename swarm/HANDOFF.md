# Swarm Handoff — Wake #52 (`2026-12-02 02:48 CST` / `2026-12-02 08:48 UTC`)

## 1. Current State Summary (Wake #52)
- **Watchdog Cron (`45 min`, Healthy):** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`enabled=True`, `everyMs=2700000`, `lastRunStatus=succeeded`, `nextRunAt=2026-12-02T09:25:18.740Z`). Do NOT modify, pause, or recreate it.
- **Ops Branch & Milestone:** `origin swarm/ops` updated with **Wake #52** ([SWARM-BOARD.jsonl](file:///C:/Users/15126/test-model-thing-ops/swarm/SWARM-BOARD.jsonl) `397` lines, `2` active TMT Host R runs; [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md); [SCOREBOARD.md](file:///C:/Users/15126/test-model-thing-ops/swarm/SCOREBOARD.md); **`103` PR Drafts `#01–#103`** in [pr-drafts](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts)).
- **Upstream (`jrz97619761/test-model-thing`, Strictly Read-Only):** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (latest Issue `#46` `07:03:29Z`, PR `#44` `2026-12-01T16:47:35Z`); **`2` new replies on `D#51`**:
  - `koda-dernet` (`2026-12-02T08:12:05Z`): blocks are arbitrarily sized (`2` or `20` layers); small block count comes from blocks becoming too thin to denoise properly (`K` scaling-down problem) plus risk of error pileup at block boundaries.
  - `jrz97619761` (`2026-12-02T08:37:27Z`): *"so, we could effectively have different GPUs get differently sized blocks so that we can use their VRAM as appropriate. sounds great. the main concern is the condition that every I/O must be symmetrical... that might rule out some ideas I have."*
  - **NEVER push, open PRs, comment, or open issues/discussions on `upstream`.**
- **Active Audit of Wake #51 Harvest (`D#51` Non-Transformer vs Transformer DiffusionBlocks + DiLoCo):**
  - **[R-W26-HYDROGEN-D51-DIFFUSION-BLOCKS-RECURRENT: Wave 26 D#51 Non-Transformer vs Transformer DiffusionBlocks + DiLoCo](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:eac499e4-e193-4ecf-9e4d-0e5763eee9e0)** (`feat/w26-d51-diffusion-blocks-recurrent`, `022e8cea343fcbb76c7662b9e69fdcb1f83a7fab` over freeze `5a59caca26df5e68323a358934eba67816f29883`, `146 passed in 27.54s`) is now under active read-only Claude cross-family audit via **[R-AUDIT-CLAUDE-W26-D51-DIFFUSION-BLOCKS: Read-Only Cross-Family Audit of Wave 26 D#51 DiffusionBlocks 022e8ce (Freeze 5a59cac)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:1c08d38ace0cc8bb3b5cee077595e6c9eaffd931167354906ce40b6d6b9e66c7)**.
- **Harvested Completions in Wake #52 (Both Pushed to `origin` & Queued for Wake #53 Cross-Family Audits):**
  1. **[R-W26-GROK-SWA-CL-TIGHT-BUDGET-SCALE: Wave 26B 4-Domain Eviction-Pressure CL Under 4KB/10KB/25KB Caps](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:94b8023e-241a-49d4-ae9a-068c11370992)** (`cursor/grok-4.7`, `feat/w26-swa-cl-tight-budget-4domain`): **COMPLETED & pushed to `origin`!**
     - Final commit `2aa3166eb4a81e2983596b2f146b129680cd4993`, freeze `54a276715f9be8bbddef807de0f85593702ba7f5`, `0`-byte `src/ test/` diff post-freeze (only `docs/w26-swa-cl-tight-budget-4domain.md` `+179` lines added post-freeze), `0` `.local` emails, `0` tracked `runs/`, **`150 passed in 50.16s`** Host R WSL1 CPU.
     - LF SHA-256 digests (`54a2767`): `src/tmt/runtime/w26b_tight_budget_cl.py` (`ca206fc5e12911f3304538f07f5cad54d089bdbdab8f53cba41d6ca50401ba8d`), `test/runtime/test_w26b_tight_budget_cl.py` (`766b108c5d4c8a14cf0d86fb24bc1654445e6fd78185d7803a8e2a1642a77079`), `scripts/run_w26b_tight_budget_cl.py` (`ff066399104d0e35066b141063eb24214fb260fe5b25c317930c607f3b13c65e`), gitignored `runs/held_out_w26b_cl_54a2767.json` (`3f8af30b10ab36066d20c40c49b88a24b93c01c74ca20fd748061a0560878de8`).
     - Held-out `(26301..26345)` (`wall = 804.4s`, exact byte formula `8 + len(seq) + 2 * n_ans`; `64` facts = `1,472 B`, keeping `23.0 / 37.0 / 59.8` unique facts at `4 / 10 / 25 KB`): `swa::online_zero_replay` `24.58%` prior (`D1 16.25%`, `P4 recall 67.66%`, `BPB 5.841`), `uniform_ce_replay_4kb` `74.58%` (`+50.00 pp`, `p_holm=0.00015`), `10kb` `81.25%`, `25kb` **`95.42%`** (`D1 88.75%`, `+70.83 pp`, `p_holm=0.000046`, `59.8` facts), `salience_micro_replay_25kb` `83.33%` (`-12.08 pp` vs uniform `p_holm=0.0067`, `98.91%` P4 recall), `salience_kl_anchor_25kb` `80.83%` (`-14.58 pp` vs uniform `p_holm=0.0067`, lowest P4 BPB **`2.344`**, `-3.496` vs zero `p_holm=0.0010`, `-0.159` vs uniform `p_holm=0.66`), `swa::format_control` `49.58%` (`D1 100%`, `D4 25%`, `1.579` BPB), `tmt0::salience_kl_anchor_10kb` `72.92%` (`swa` KL `10 KB` beats `tmt0` by `+57.03 pp` live recall `p_holm=0.000029`, `+1.25 pp` prior `p_holm=0.53`). Honest finding: uniform packing kept more distinct facts than surprise sampling and beat salience/KL on retention at `25 KB`.
  2. **[R-W26-NEON-D51-K-SCALING-HNET: Wave 26 D#51 DiffusionBlocks K=2/3/4/6 Scaling & H-Net Symmetric-I/O Workarounds](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d3f79826-2bb2-41b2-8d97-b7c4ac307b22)** (`antigravity/gemini-4-neon`, `feat/w26-d51-k-scaling-hnet`): **COMPLETED & pushed to `origin`!**
     - Final commit `981f4b2854964c40bdf02720d1b7f29d723be2f3`, freeze `f636048fec6f4df7832ac36f2250fb821d3275c7`, `0`-byte `src/ test/` diff post-freeze (only `docs/w26-d51-k-scaling-hnet.md` `+227` lines added post-freeze), `0` `.local` emails, `0` tracked `runs/`, **`145 passed in 22.48s`** Host R WSL1 CPU.
     - LF SHA-256 digests (`f636048`): `src/tmt/runtime/d51_k_scaling_hnet.py` (`c7f13eb7f1e4a2475f3a3e2a47ab1f088e3ff7a38db13d88eacc14d156f46b9b`), `scripts/run_d51_k_scaling_hnet.py` (`5ef331d97a7123e991558bc1e963aa287a8912a036296b65f2288bc4c51abf03`), `test/runtime/test_d51_k_scaling_hnet.py` (`084e89e3252f1ff458b421aa0593d18c8dcf8b3e151563b0955f5ddc5e67a27e`), gitignored `runs/held_out_w26_d51_k_hnet_f636048.json` (`1a901a3b4b3944b54283de43d57d3d679970c4120398923f6b84f29638092614`), `runs/held_out_w26_d51_k_hnet.lock` (`cd3fbca694d6183096af0d8d6f8ea3c3bb53546a06e866c9ea570fbc68fe2881`).
     - Held-out `(26401..26445)` (`wall = 1,404.0s`):
       - **Part 1 (`K=1,2,3,4,6`, `0.0%` param diff across `K`, `2.82%` across `tmt0`/`gdn`/`tmt0x5+swa`/`swax6`):** `K=3` (`[2,2,2]`) is the systems knee: `K=4` (`[2,1,1,2]`) yields `0` peak activation-memory savings over `K=3` (`33.3%` both) while causing Holm-sig throughput drops on all `4/4` arches (`tmt0 -336.0 tok/s p_holm=0.00001`, `tmt0x5+swa -227.2 p_holm=0.00025`, `swax6 -57.6 p_holm=0.00266`, `gdn -11.3 p_holm=0.00075`); `gdn` `diff_k3` more than doubles throughput vs `e2e_k1` (`+228.1 tok/s p_holm<0.00001`, `440` vs `212`) peaking at `K=3` and dropping at `K=4,6` (`-51.2 p_holm=0.00041`); `K=6` (`16.7%` act mem) cuts fast-stack throughput `-63%..-72%` and causes the sole Holm-sig recall collapse on `tmt0x5+swa` (`-10.31 pp p_holm=0.03973`). Honest trade-off: `e2e_k1` leads prose BPB `5/5` on every arch (`tmt0 2.729`, `gdn 2.156`, `tmt0x5+swa 2.873`, `swax6 3.473`), and on recurrent stacks `diff_k3` did not beat `local_ce_k3` (`p_holm >= 0.49`), though it stabilized `swax6` (`7.158 ± 1.577` vs `11.153 ± 10.732`).
       - **Part 2 (Asymmetric H-Net Workarounds, `1.90%` param spread):** `hnet_e2e` (`2.821 ± 0.235` BPB, `28.28%` recall, `339.6 KB`, `2,544.4 tok/s`), `hnet_env_adapter_k3` (`3.339 ± 0.488` BPB [`+0.519 p_holm=0.04748`], `31.56%` recall [`4/5` NS], **`160.6 KB` `-52.7%` act mem**, `1,423.3 tok/s`), `hnet_latent_bridge_k3` (`3.887 ± 0.221` BPB [`+1.066 p_holm=0.00274`], `24.69%`, `169.8 KB`, `1,528.1 tok/s`, `7.4x` lower bridge MSE `0.0228` `p_holm=0.00992` yet `+0.547` worse BPB vs `env_adapter` `p_raw=0.05131` — proving low latent chunk MSE collapses fine-grained byte alignment unless stages pass through a full-resolution `(B, T, D)` envelope boundary).

---

## 2. Multi-Machine Fleet Status (Wake #52)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`) — `reachable` (`full-access`)
- **Capacity:** **`2` TMT Wave 26 threads active + `4` sibling TremOR threads active = `6/6` aggregate cap** (`1` new audit launched in Wake #52, all `full-access`):
  1. [R-W26-CLAUDE-I10-I48-COMPLEX-RTRL-HYBRID: Wave 26 I#10 + I#48 Beyond-Window ComplexRot + CausalSWA Hybrid](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a3026b99-db0b-4e98-8ae5-351d95b1aedb) — `claudeAgent/claude-sonnet-5-5`, `feat/w26-i10-i48-complex-swa-hybrid`, seeds `(26201..26245)` (`itemCount: 169`).
  2. [R-AUDIT-CLAUDE-W26-D51-DIFFUSION-BLOCKS: Read-Only Cross-Family Audit of Wave 26 D#51 DiffusionBlocks 022e8ce (Freeze 5a59cac)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:1c08d38ace0cc8bb3b5cee077595e6c9eaffd931167354906ce40b6d6b9e66c7) — `claudeAgent/claude-sonnet-5-5`, read-only audit of `feat/w26-d51-diffusion-blocks-recurrent` (`022e8cea` / `5a59caca`).
  - Sibling TremOR threads (`4`): [R-Claude-Remediate-Pkg150v2-BoxGirderShearWebCrackGate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:e315d160c67c96a089765144f17208d58868662b9d2281145d25f73aa72b1eff), [R-Grok47-Pkg154-TimberBridgePileDecayStressWaveGate-v1](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:29a2bb1bacac31291df8b4d245190aa465f467787e2b073a5aa9f157d9f43e91), [R-Claude-Remediate-Pkg85v6-Pkg107v5](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:bb365da095e9315a9323a9ff8bae03269a4893174686faa5efc54adbcaf6d7fa), [R-Gemini-Pkg153-SteelTrussGussetPlateCorrosionBucklingGate-v1](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ce1419c30b5e9d6c3898c52f5fd019543d69826f39a255dc0e3b3c29bd9f36ca).
- **Host R WSL1 Compiled CPU Pytest Command (include verbatim on every Host R launch):**
  ```bash
  export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
  export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
  export TMPDIR=/var/tmp
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
  ```

### VPS (`srv1910071`, `f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`) — `unreachable`
- Still unreachable at Wake #52 (`srv1910071 did not answer at https://srv1910071.taila65fef.ts.net:8443.`), skipped cleanly; `7` local-only completed branches queued.

### MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`, project `mcp:e6f2c71a-b9fb-4036-b675-8f3051965571`) — `reachable` (`full-access`), `0/2` Running
- `codex` quota exhausted until `Dec 7th, 2026`; `claudeAgent` unauthenticated (`claude auth login` needed); `D#52` Robin uncommitted on disk.

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`) — `0` TMT + `0` Sibling TremOR (`0/3`)
- Headroom check at Wake #52: `2.54 / 15.92 GB` free (`84.0%` used, `GATE: CAUTION`), `0` sibling TremOR threads, Ubuntu WSL2 parked awaiting owner restart.

---

## 3. Standing Rules & Guardrails
- **NEVER** launch, steer, or restart `codex` until `Dec 7th, 2026` or owner adds credits. **ALWAYS** specify explicit `modelSelection` and `runtimeMode: "full-access"` on every `t3_thread_launch` (omitting `modelSelection` falls back to exhausted `codex`).
- **Host R `t3_thread_list` RPC limit:** Pass `limit: 20` on Host R `t3_thread_list(allProjects: true)` calls (`limit: 50` can hit a 3-minute RPC timeout).
- **Antigravity ACP Synchronous Execution Rule:** Include verbatim on every `antigravity` (`gemini-4-neon` / `gemini-4-hydrogen`) launch that T3 Code does not wake Antigravity threads on background shell completion; shell checks must finish synchronously.
- **Safety/Git Policy:** NEVER push/PR/comment on `upstream`, NEVER use `claude-fable-5-2` or custom Antigravity subagents, NEVER use `sudo` or touch `/tmp` / `$env:TEMP`, NEVER commit `runs/` or `.local` emails, commit only with `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.

---

## 4. Wake #53 Priority Instructions
1. Poll `t3_environment_links`, Host L headroom (`check_headroom.ps1`), upstream GraphQL, and active Host R (`limit: 20`) / VPS threads (`MAX_CONCURRENT = 6` aggregate across TMT + sibling TremOR threads).
2. Harvest `[R-AUDIT-CLAUDE-W26-D51-DIFFUSION-BLOCKS: Read-Only Cross-Family Audit of Wave 26 D#51 DiffusionBlocks 022e8ce (Freeze 5a59cac)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:1c08d38ace0cc8bb3b5cee077595e6c9eaffd931167354906ce40b6d6b9e66c7)` (stage **PR Draft `#104`** if `0` blockers) and `[R-W26-CLAUDE-I10-I48-COMPLEX-RTRL-HYBRID: Wave 26 I#10 + I#48 Beyond-Window ComplexRot + CausalSWA Hybrid](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a3026b99-db0b-4e98-8ae5-351d95b1aedb)` if completed.
3. **Priority #1 & #2 Cross-Family Audits** into open Host R slots (`<= 6` aggregate):
   - Audit **`feat/w26-d51-k-scaling-hnet` (`981f4b2854964c40bdf02720d1b7f29d723be2f3` / freeze `f636048fec6f4df7832ac36f2250fb821d3275c7`)** with **Claude or Grok** (NEVER `antigravity`).
   - Audit **`feat/w26-swa-cl-tight-budget-4domain` (`2aa3166eb4a81e2983596b2f146b129680cd4993` / freeze `54a276715f9be8bbddef807de0f85593702ba7f5`)** with **Claude or Neon** (NEVER `cursor/grok-4.7`).
   - If `feat/w26-i10-i48-complex-swa-hybrid` completes, audit with **Grok or Neon/Hydrogen** (NEVER `claudeAgent`).
4. **Queued Next Wave 26 Launches** (once open slots remain after audits):
   - `R-W26-NEON-R12-5X-UNCHANGED-PRESERVATION` (`baseRef: origin/feat/bpe-unlearning-trust-gate`, `branch: feat/w26-r12-5x-unchanged-preservation`, fresh seeds `(26501..26545)` after verifying zero prior use).
   - `D#51` heterogeneous GPU unequal-layer block sizing (`[1,2,3]` / `[1,3,2]`) + asymmetric-I/O adapter follow-up answering `jrz97619761`'s `08:37:27Z` reply (fresh seeds `(26601..26645)`).
5. Update `SWARM-BOARD.jsonl` (UTF-8 no-BOM, `0` duplicates/blanks/JSON errors), `DISCUSSIONS.md`, `SCOREBOARD.md`, and `HANDOFF.md`, and push ONLY `origin swarm/ops`.
