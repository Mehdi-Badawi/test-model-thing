# TMT Multi-Machine Swarm Handoff — Wake #77 (`2026-12-02 21:38 CST` / `2026-12-03T03:38Z`) -> Wake #78

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`.
> - Always pass `modelSelection: { instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (`cursor/grok-4.7` uses `options: [{ id: "reasoning_effort", value: "medium" }]`; `codex/gpt-6.2-sol` ALWAYS uses `serviceTier: "ultrafast"`).
> - **Host R WSL1 `Ubuntu` Pytest Rule (`test_optimizer_traces_once`):** Always include gated compiler wrapper + `/var/tmp` + MLX CPU cache inside single-quoted `env -i`:
>   `wsl -d Ubuntu --cd "<worktree>" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`

---

## 1. Upstream Read-Only Sync (`2026-12-03T03:27Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`PR#44` by `reyvvon` *Test cleanup*, `2026-12-02T14:05:09Z`; `PR#39` by `jrz97619761` *Code cleanup before final merge*, `2026-11-30`).
- **Delta since Wake #76 (`02:42Z`):** **`0` new upstream changes** (latest reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #77 Harvested Outcomes (`2` Staged PR Drafts `#125–#126`, `3` Host R Pushes, `4` Audits)

1. **PR Draft `#125` (`swarm/pr-drafts/125-w30-d52-salience-kv-overload-multibind.md`):** Staged for **`PASS WITH FINDINGS` (`0/0/0/1`, `0` blockers, Codex `9/10`)** `origin/feat/w30-d52-salience-kv-overload-multibind` (`3b5b569aeb7f2e6b29d1ddf201432f846273ca51`, `346 passed in 48.97s` VPS Linux CPU, `0B` freeze diff vs `844e2af5`, `120/120` stats rows identical).
2. **PR Draft `#126` (`swarm/pr-drafts/126-w31-d47-zk-bound-vs-spotcheck.md`):** Staged for **`APPROVED` (`0/0/0/0`, 3rd-family `cursor/grok-4.7`)** `origin/feat/w31-d47-zk-bound-vs-spotcheck` (`6e481504884d0a60137c2c82bb18dfe2848bc0b3`, `740 passed in 565.95s` Host R WSL1 `Ubuntu`, `0B` freeze diff vs `68a8ada8`, `120/120` rows identical, pre-note SHA `85f24d6d`).
3. **`R-W32-CODEX-D52-UNSUPERVISED-RETENTION-NEURAL`** (`mcp:b45c3592`) — **Pushed freeze `d4e29bf2` + report `b8aa62913d9533878f69c3dc4103d7a06b22dd34`** (`391 passed` pre-freeze & post-report Host R WSL1 `Ubuntu`, `0B` freeze diff, `0.0` causality, `33501..33578` `n=8` `df=7` in `/var/tmp/tmt-w32b-d52-retention-neural/`): at `0.40` code load, K16 retention **`22.92% -> 100.00%`** (`1,536/1,536`, `p_holm=9.78e-6`), pooled code writes **`3.61% -> 0.00%`** (`0/192,328`, `p_holm=3.29e-4`), revised retention **`97.72%`**; Learned neural reader (`+32,898` params, unit-weight raw successors + cosine attention) hit **`100.00%` given hit** (`100.00%` K16, `97.72%` revised) & passed all `4` noninferiority tests vs Aligned -> **VPS Claude adversarial audit + Wave 33 Grok layout-generalization (`33601..33678`) launched!**
4. **`R-W31-FIX-CLAUDE-EARLY-KV-H1H2`** (`mcp:bc7fa89f`) — **Pushed `c8bf55bc6c36bc7a7d3f396287d8032ea87a9fa7`** (`736 passed` Host R WSL1 `Ubuntu`): closed `H2` (canonical `--lock` exit `2`), `L1` (temp+fsync+`os.link`), `H1` (`10/10` & `5/5` Host R dev repro + VPS MLX drift disclosure), `M1–M3`, `L2–L3` (`0B` diff vs `f870fe93` on `w31_early_kv_pipeline.py` & prereg) -> **3rd-family VPS Codex re-audit launched!**
5. **`R-W31-FIX-CODEX-D52-UNSUPERVISED-DOCS`** (`mcp:42aedcbd`) — **Pushed `c7ffcb18` + `e9b306519934a67a6a0d92c359685699c4540ff7`** (`368 passed` Host R WSL1 `Ubuntu`): docs-only closure of `M1–M2` & `L1–L3` (`0B` freeze diff vs `46e3c440`, `213/213` rows byte-identical, pre-note SHA `53646a65`) -> **VPS Claude final re-audit launched!**
6. **Three Remediation Targets Harvested & Relaunched:**
   - `VPS-REAUDIT3-CODEX-W29-R12-HYBRID-LOCK` (`b1ed9bc6`): `NEEDS REMEDIATION (0/0/1/1, 568 passed)` -> `R-W29-FIX4-CLAUDE-R12-HYBRID-LOCK`.
   - `VPS-REAUDIT-CODEX-W30-I48-D52-CL-CONSOLIDATION` (`8eede9ff`): `PASS WITH FINDINGS (0/0/1/2, 282 passed)` -> docs-only `R-W30-FIX2-CLAUDE-I48-D52-CL-DOCS`.
   - `VPS-AUDIT-CLAUDE-W32-D52-UNSUPERVISED-READER-ALIGNMENT` (`5c2fb317`): `PASS WITH FINDINGS (0/0/1/3, 378 passed)` -> docs-only `R-W32-FIX-CODEX-D52-READER-ALIGN-DOCS`.

---

## 3. Active Multi-Machine Fleet (`9` Active TMT Workers: `3/6` VPS, `6/6` Host R)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `3/6` TMT + `0` Sibling TremOR)
1. `[VPS-REAUDIT-CODEX-W31-D51-D52-EARLY-KV: Read-Only 3rd-Family Codex Re-Audit of H1-H2, M1-M3 & L1-L3 Fix c8bf55b (Freeze f870fe9)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:ba93aa7e2daca9f58285c09436c82dc4119cb612610cbb479f669b1f920d06be)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
2. `[VPS-REAUDIT-CLAUDE-W31-D52-UNSUPERVISED-DOCS: Read-Only Final Claude Re-Audit of Docs-Only M1-M2 & L1-L3 Fix e9b3065 (Freeze 46e3c44)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:031305573df9e18f35ece8383cf49b110a6348d7ab77c870c3fc7e5248df1202)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
3. `[VPS-AUDIT-CLAUDE-W32B-D52-RETENTION-NEURAL: Read-Only Cross-Family Claude Audit of Codex Wave 32b Retention & Learned Neural Reader b8aa629 (Freeze d4e29bf)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:67d5a7d16abb6464d694f6b168ebf3692f6adaf84bc4a3e7ec10a85ea8603c1c)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `6/6` Active + `0` Sibling TremOR)
1. `[R-W30-FIX2-CLAUDE-I48-D52-CL-DOCS: Docs-Only M1 & L1-L2 Disclosure Closure on feat/w30-i48-d52-salience-kv-cl-consolidation (c2d78394)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:45dee4a456a9f7e57c704198d1ad90638b9c2c6e4d1eba74617fc444ddda578b)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
2. `[R-W32-FIX-CODEX-D52-READER-ALIGN-DOCS: Docs-Only M1 & L1-L3 Disclosure Closure on feat/w32-d52-unsupervised-reader-alignment (ff30e96f)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:40a4fbfb6fcea0c0c0584c953c2da378f48d714a18c8a508f3537314edd235f5)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
3. `[R-W29-FIX4-CLAUDE-R12-HYBRID-LOCK: Close Remaining M1 Startup-Interruption Stranding & L1 Empty-Dir Rename on feat/w29-r12-hybrid-swa-unlearning-v2 (6cd496bb)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:bf8935e91230096c8e4a59a284d22a964900805528609411a6e6cd41e72e92ea)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
4. `[R-SHOWCASE-REFRESH-W31: Refresh origin/mehdi/research-showcase with 5 Newly Audited Wave 30-31 Branches (#122-#126 -> 31 Topics)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:09c9e6f8da773492f2f409bfa53bedcfebe910d52eba08afa47b66ca382a5cc0)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
5. `[R-W32-NEON-D51-D52-EARLY-KV-BPB-SCALING: Wave 32 Partner D#51 x D#52 Closing Prose BPB Penalty in Zero-Grad early_stage_kv K=4 Pipelines (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:8a3e7011-ffcd-4365-b994-34708a02ab14)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, resumed synchronously for `33401..33478`)
6. `[R-W33-GROK-D52-NONADJACENT-LAYOUT-GENERALIZATION: Wave 33 Partner D#52 Breaking 1-Byte Adjacent-Layout & Disjoint-Byte Assumptions in Unsupervised SalienceKV (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:dcf935b3019964d2061779d77d4e60b3206ddb6c6c53231bb5d075e7d915a799)` (`cursor/grok-4.7`, `reasoning_effort: medium`, `full-access`, fresh seeds `33601..33678`)

### Host L (`f15dd948`) & MacBook Air (`96b0305f`)
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`2.40 / 15.92 GB` Free RAM, `GATE: CAUTION`, WSL2 parked -> `0` launches).
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `0` new TMT launches (`codex` quota reset Dec 7; `claudeAgent` needs login).

---

## 4. Wake #78 P0 Priorities
1. Harvest the `3` VPS audits/re-audits (`c8bf55bc`, `e9b30651`, `b8aa6291`) -> stage PR Drafts **`#127–#128+`** for every clean `APPROVED`/`0/0/0/*` branch!
2. Harvest the `3` Host R fixes (`c2d78394`, `ff30e96f`, `6cd496bb`) -> queue final VPS cross-family re-audits (`VPS-REAUDIT2-CODEX-I48-D52-CL`, `VPS-REAUDIT-CLAUDE-W32-D52-READER-ALIGN`, `VPS-REAUDIT4-CODEX-W29-R12-HYBRID-LOCK`).
3. Harvest `R-SHOWCASE-REFRESH-W31` (`31` topics, verify `df71df51` excluded) -> queue `VPS-AUDIT-CLAUDE-SHOWCASE-W31`.
4. Harvest Wave 32 Early-KV (`8a3e7011`, `33401..33478`) & Wave 33 Layout Generalization (`dcf935b3`, `33601..33678`) -> launch VPS cross-family audits and prepare next-wave `D#51 x D#47` / `D#41 x D#52` experiments!
