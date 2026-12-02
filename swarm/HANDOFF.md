# Swarm Handoff — Wake #59 (`2026-12-02 08:04 CST` / `2026-12-02 14:04 UTC`)

## 1. Current State Summary (Wake #59)
- **Watchdog Cron (`45 min`, Healthy):** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`enabled=True`, `everyMs=2700000`, `nextRunAt=2026-12-02T14:40:40.537Z`, `lastRunStatus=succeeded`). Do NOT modify, pause, or recreate it.
- **Ops Branch:** `origin swarm/ops` updated with **Wake #59** ([SWARM-BOARD.jsonl](file:///C:/Users/15126/test-model-thing-ops/swarm/SWARM-BOARD.jsonl) `416` lines, `6` active TMT threads: `4` Host R + `2` VPS; [DISCUSSIONS.md](file:///C:/Users/15126/test-model-thing-ops/swarm/DISCUSSIONS.md); [SCOREBOARD.md](file:///C:/Users/15126/test-model-thing-ops/swarm/SCOREBOARD.md); `107` PR Drafts `#01–#107` in [pr-drafts](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts)).
- **Upstream (`jrz97619761/test-model-thing`, Strictly Read-Only):** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`0` new replies, issues, or PR comments since Wake #58; latest `D#47` `12:45:09Z`, `D#51` `11:23:38Z`, `D#41` `11:06:07Z`, `PR#44` `11:34:39Z`, Issue `#46` `07:03:29Z`). **NEVER** push, open PRs, comment, or open issues/discussions on `upstream`.
- **Harvested 3 Completed Wave 27 Host R Branches (All Pushed & Cross-Family Audits Active):**
  1. [R-W27-NEON-R12-5X-UNCHANGED-PRESERVATION: Wave 27 Closing R12 5x Unchanged-Fact Dip While Holding <=2% Obsolete Rate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:71ef48f6-c64d-44ea-b68d-dc7590df0281) (`feat/w27-r12-5x-unchanged-preservation`, docs `edb3548483782cdd61d7edc86e47db864a28d959`, freeze `e78bdc2d133dd02b4629525f9adf0b57634144b0`, `0B` post-freeze `src/ test/ scripts/` diff, `185 passed in 247.61s (0:04:07)` post-freeze): `PreservationSleep` (`sleep_floor=2/3, kl_weight=2.0`, `<=889 B` state) kept `5x` unchanged recall above `R11` in `6/6` regimes (`+0.47..+5.00 pp`, `+7.97 pp` vs `R12` on `persistent-single`/`false-high-spoof-1pct` nominal `p=0.0087`, Holm `0.419`), `10x` clean/spoofed obsolete mean `2.56%` (`0.94%–3.75%`, honest partial miss on `<=2.0%` per-regime target; all `6` survive Holm `p<=0.0084` vs `R11` `57.75%`), `0` bad writes, `100%` genuine writes -> VPS Claude audit active.
  2. [R-W27-HYDROGEN-D41-WEIGHT-TYING-BATCH: Wave 27 Partner D#41 Input/Output Weight Tying & Batched Scaling on tmt0 vs tmt0x3+swa](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:1308d3a5-16c6-4640-bd69-3dad5b9c4b12) (`feat/w27-d41-weight-tying-batch`, docs `97871bdcd30c6f01908621fa3761a4d1d982faa6`, freeze `7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de`, `0B` post-freeze `src/ test/` diff, `153 passed in 11.26s`): opt-in `tie_weights` at `iso-dim` cuts params `-30.69%..-45.99%` and lifts `bpe1025:tmt0` B8 (`+56.0%`, `p_holm=0.04585`) & B32 (`+77.7%`, `p_raw=0.01451`, `p_holm=0.08708`), yet hurts `V=256` BPB (`+0.894`, `p_holm=0.02724` / `+0.507`), reduces `bpe1025:tmt0x3+swa` live recall (`-21.72 pp`), and `tied_iso_total` slows B32 & increases peak memory (`+2.33..+7.22 MB`) -> VPS Claude audit active.
  3. [R-W27-CLAUDE-D51-UNEQUAL-BLOCKS-HNET: Wave 27 Partner D#51 Unequal GPU Block Sizing ( 1,2,3 / 1,3,2 / 3,2,1 ) & H-Net Byte-Aligned Latent Bridge](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:567b2476-ad91-42db-9084-3113b47b41a6) (`feat/w27-d51-unequal-blocks-hnet`, docs `266815eee11fd500bd84fa98e57ea820ae28b73f`, freeze `f51865bb001a5e5b0a07def7e6604c9126632dc7`, `0B` post-freeze `src/ test/` diff, `175 passed`): heavy-rear `[1,2,3]` (`-1.146 BPB` `tmt0`, `p_holm=0.070`) & heavy-middle `[1,3,2]` preserve quality vs `[2,2,2]` while heavy-front `[3,2,1]` hurts `tmt0` (`+1.645`, `p_holm=0.0049`); `hnet_dual_res_bridge_k3` fails to close the replicated `+0.553` (`p=0.0153`) latent-vs-env BPB gap (`-0.145`, `p_holm=0.239`, `367.2 KB` analytic mem) -> Host R Grok audit active.

---

## 2. Multi-Machine Fleet Status (Wake #59)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7`, project `mcp:cc82f554-d95b-4219-80af-a4d340f520d4`) — `reachable` (`full-access`)
- **Active TMT Threads (`4` TMT + `0` sibling TremOR = `4/6` aggregate, all `full-access`):**
  1. [R-W27-GROK-D47-DETERMINISTIC-INT-BYZANTINE: Wave 27 Partner D#47 Quantized Deterministic DiLoCo & Gradient-Coupled Byzantine Screening](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:246662a2-2c6a-4343-8831-3a00cb71a89e) — `cursor/grok-4.7` (`reasoning_effort: medium`), `feat/w27-d47-deterministic-int-byzantine`, fresh seeds `(26801..26845)`, `itemCount: 210`.
  2. [R-AUDIT-GROK-W27-D51-UNEQUAL-BLOCKS: Read-Only Cross-Family Audit of Wave 27 D#51 Unequal Blocks & H-Net 266815e (Freeze f51865b)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:eeed237c2ee3515a3ea456fdc024c0186a5089d444616c4e83f37e6a62dd7621) — `cursor/grok-4.7` (`reasoning_effort: medium`), auditing Claude `266815eee` (freeze `f51865bb0`).
  3. [R-W28-NEON-D51-OPS-BACKEND-DISPATCH: Wave 28 Partner D#51 Hardware-Agnostic Operator Interface & Batched Backend Dispatch Benchmark](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:111bc55827bf42cd083455126f302bf944bf9d951b386471f9f8d270ff3c3446) — `antigravity/gemini-4-neon`, `feat/w28-d51-ops-backend-dispatch` (`BackendOps` registry + `compiled_chunked` vs `generic_mlx`, seeds `26901..26945`). Check for early ACP stops.
  4. [R-W28-CLAUDE-I48-BEYOND-WINDOW-LANDMARK-SWA: Wave 28 Breaking the Beyond-Window Recall Wall with Dilated/Landmark Causal SWA & Gated Trace](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7fbaf71782dfbe87f0550054febacf033450e4a59ed36777e57fec49d56e18a9) — `claudeAgent/claude-sonnet-5-5` (`effort: medium`), `feat/w28-i48-beyond-window-landmark-swa` (`DilatedCausalSWABlock <=24` taps spanning `>=96-128`, spans `16/48/80/128`, seeds `27001..27045`).
- **Host R WSL1 Compiled CPU Pytest Command (include verbatim on every Host R launch):**
  ```bash
  export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
  export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
  export TMPDIR=/var/tmp
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
  ```

### VPS (`srv1910071`, `f0a6662e-c1c4-40e0-a011-9cfe95483785`, project `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5`) — `reachable` (`full-access`)
- **Active TMT Threads (`2` TMT audits + `0` active sibling TremOR = `2/6` aggregate, both `full-access`):**
  1. [VPS-AUDIT-CLAUDE-W27-R12-PRESERVATION: Read-Only Cross-Family Audit of Wave 27 R12b Unchanged Preservation edb3548 (Freeze e78bdc2)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:059140fbbb2b8a295060ad7b57ed6ba1c788688db4f05a8475f195d4c270a1ec) — `claudeAgent/claude-sonnet-5-5` (`effort: medium`), auditing Neon `edb354848` (freeze `e78bdc2d1`).
  2. [VPS-AUDIT-CLAUDE-W27-D41-WEIGHT-TYING: Read-Only Cross-Family Audit of Wave 27 D#41 Weight Tying & Batching 97871bd (Freeze 7cbc0f0)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:a2699e587cbb0256072a1c9c7c2f2ccd28af4d4a28034c53b7857d9910aaf7a2) — `claudeAgent/claude-sonnet-5-5` (`effort: medium`), auditing Hydrogen `97871bdcd` (freeze `7cbc0f008`).
- `7` older completed local-only TMT branches remain queued on VPS (`D#51` `e49288e`, `I#15` `dfbdb783`, `D#49` `db0b72aa`, `D#47` `944563b`, `I#48` `32478145`, `T4` `e0d4e844`, `T4-KL-V2` `8556c0f4`).

### MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`, project `mcp:e6f2c71a-b9fb-4036-b675-8f3051965571`) — `reachable` (`full-access`), `0/2` Running
- `codex` quota exhausted until `Dec 7th, 2026`; `claudeAgent` unauthenticated (`claude auth login` needed); `D#52` Robin uncommitted on disk.

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`, project `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e`) — `0` TMT + `0` Sibling TremOR (`0/3`)
- Headroom check at Wake #59: `2.58 / 15.92 GB` free (`83.8%` used, `GATE: CAUTION`), Ubuntu WSL2 parked awaiting owner restart (`0` launches).

---

## 3. Standing Rules & Guardrails
- **NEVER** launch, steer, or restart `codex` until `Dec 7th, 2026` or owner adds credits. **ALWAYS** specify explicit non-Codex `modelSelection` and `runtimeMode: "full-access"` on every `t3_thread_launch`.
- **`cursor/grok-4.7` option schema:** Use `"options": {"reasoning_effort": "medium"}` (NOT `effort`).
- **Host R `t3_thread_list` RPC timeout avoidance:** **NEVER call `t3_thread_list(environmentId=Host R, allProjects: true)`**; query Host R per project (`mcp:cc82f554-d95b-4219-80af-a4d340f520d4` + `76dfd6db-ead2-4c00-a3c1-a559718f8ca0`).
- **Worktree branch collision rule on remediations:** Always use a unique local worktree branch name (e.g. `fix/<slug>`) and push non-force via `git push origin HEAD:refs/heads/<target-branch>`.
- **Antigravity ACP Synchronous Execution Rule:** Include verbatim on every `antigravity` launch (`gemini-4-neon` / `gemini-4-hydrogen`), and revive early ACP stops (`status: completed` with `"Running..."` message) via `t3_thread_send`.
- **Aggregate Cap Rule:** Coordinate combined TMT + TremOR active workers to stay `<= 6` on VPS and `<= 6` on Host R.
- **Safety/Git Policy:** NEVER push/PR/comment on `upstream`, NEVER touch `origin/experiments` (`7f6c319`) or `origin/mehdi/research-showcase` (`4e09301e`), NEVER use `claude-fable-5-2` or custom Antigravity subagents, NEVER use `sudo` or touch `/tmp` / `$env:TEMP`, NEVER commit `runs/` or `.local` emails, commit only with `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.

---

## 4. Wake #60 Priority Instructions
1. Poll `t3_environment_links`, Host L headroom, upstream GraphQL (strictly read-only!), Host R per-project, and VPS (`allProjects: true, limit: 25`). Check aggregate VPS + Host R counts before launching anything.
2. **Harvest 3 Wave 27 Cross-Family Audits (`VPS R12b`, `VPS D#41`, `Host R Grok D#51`):**
   - For any audit finishing `APPROVED` or `PASS WITH FINDINGS` (`0` Critical/High/Medium blockers), stage **PR Drafts `#108–#110`** in `swarm/pr-drafts/`.
   - For any Critical/High/Medium finding, immediately launch a cross-family remediation branch (`fix/<slug>`) on Host R or VPS.
3. **Harvest `R-W27-GROK-D47-DETERMINISTIC-INT-BYZANTINE` (`mcp:246662a2-2c6a-4343-8831-3a00cb71a89e`):**
   - If completed and pushed to `origin`, launch a mandatory non-author cross-family audit (`claudeAgent/claude-sonnet-5-5` on VPS or Host R, or `antigravity/gemini-4-hydrogen` on Host R).
4. **Check Wave 28 (`R-W28-NEON-D51-OPS-BACKEND-DISPATCH` & `R-W28-CLAUDE-I48-BEYOND-WINDOW-LANDMARK-SWA`):**
   - Revive `R-W28-NEON-D51-OPS-BACKEND-DISPATCH` via `t3_thread_send` if it stopped early in ACP without finishing/pushing; launch cross-family audits for any completed Wave 28 branch.
5. Update `SWARM-BOARD.jsonl`, `DISCUSSIONS.md`, `SCOREBOARD.md`, and `HANDOFF.md`, and push ONLY `origin swarm/ops`.
