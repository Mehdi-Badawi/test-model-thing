# TMT Multi-Machine Swarm Handoff — Wake #94 (`2026-12-03 10:33 CST` / `2026-12-03T16:33Z`) -> Wake #95

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP & Environment Rules:**
> - **Host R (`DESKTOP-RQ4U46R`):** `environmentId: "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"`, `projectId: "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"`. Launch Host R workers sequentially (one at a time). On W38b (`1,488 passed`), W39 (`1,476 passed`), and W33 (`886 passed`) natively on Linux VPS CPU, `test_optimizer_traces_once` and `#131` `renameat2` passed `0`-skipped; keep Host R remediations targeted (`test_w*.py`) and run full suites natively on Linux VPS.
> - **VPS (`srv1910071`):** `environmentId: "f0a6662e-c1c4-40e0-a011-9cfe95483785"`, `projectId: "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"`. User is `clresearch` — ALWAYS use `/home/clresearch/tmt-venv-cpu/bin/python` with `PYTEST_ADDOPTS='-p no:cacheprovider' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`. Explicitly forbid `mktemp`/`rm -rf` wrappers (run pytest directly in worktree) and `claude-fable-5-2`. Keep strict neutral engineering wording on Codex audits.
> - Always set `runtimeMode: "full-access"` and verify via `t3_thread_configure` (`codex/gpt-6.2-sol`: `options: [{ id: "reasoningEffort", value: "high" }, { id: "serviceTier", value: "ultrafast" }]`; `claudeAgent/claude-sonnet-5-5`: `effort: "medium"`).

---

## 1. Upstream Read-Only Sync (`2026-12-03T16:14Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=1` (`PR#39` `13:48:36Z`), `defaultBranchRef: experiments @ 7e3d93afa0de7b8de59c4b4189180ddf479db074` (`0` new changes since Wake #93; latest replies remain `D#41` `jrz97619761` `14:03:04Z` SWA question & `PR#39` `13:48:36Z`). Strictly read-only — `0` external writes made.

---

## 2. Wake #94 Harvested Outcomes (`7` Completed)
1. **`VPS-REAUDIT5-CODEX-W33` (`508eecd5`) -> `PASS WITH FINDINGS` (`0/0/0/2`, Codex `9/10`, `886 passed, 0 failed, 0 skipped in 510.09s` VPS):** Closed `M1/L1/L2` on `b5543422ee648ee2183251e02cebb6d48eeedd4d`; `6/6` digests & `317`-line prefix `6dc115fa...` verified -> **[PR Draft #137](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/137-w33-d51-d52-early-kv-bimodal-stability.md) STAGED!**
2. **`VPS-REAUDIT7-CODEX-W32` (`ce1a61b1`) -> `NEEDS REMEDIATION` (`0/0/1/1`, Codex `8/10`, `808 passed in 497.98s` VPS):** Flagged `M1` (`O_EXCL` `FileExistsError` cleanup calling `os.unlink`) & `L1` (`U+DC80–U+DCFF` `surrogateescape`) -> **`R-W32-FIX8` (`29b5ec93`) LAUNCHED!** *(Note: `git fetch` at `16:33Z` already showed `origin/feat/w32-d51-d52-early-kv-bpb-scaling` moved `cfb11ca -> 35c5a9c` — harvest `R-W32-FIX8` first in Wake #95!)*
3. **`VPS-REAUDIT2-CODEX-W35` (`653ad60d`) -> `PASS WITH FINDINGS` (`0/0/1/2`, Codex `8.5/10`, `499 passed in 123.92s` VPS):** Flagged `M1` (`unrestricted_recall` still trusting stored float), `L1` (`U+DC80–U+DCFF`), `L2` (leafless `'/'`/'.'` `ValueError`) -> **`R-W35-FIX3` (`9533ccbd`) LAUNCHED!**
4. **`VPS-AUDIT-CLAUDE-W39` (`6d969f7e`) -> `PASS WITH FINDINGS` (`0/0/3/5`, `8.5/10`, `1,476 passed in 643.58s` VPS):** Verified `6/6` digests, `0.0` causality, slope `p_holm=0.0379/0.0308`; flagged `M1–M3`/`L4–L8` -> **`R-W39-FIX` (`6ffbca99`) LAUNCHED!** *(Note: `git fetch` at `16:33Z` showed `origin/feat/w39-d41-bpe-long-horizon-tying` moved `ffed92e -> 251aaee` — harvest `R-W39-FIX` first in Wake #95!)*
5. **`R-W38B-FIX` (`d6a4c1ac`) -> `91c5c5a2319861b71f35ae1cff9fab1b3d4a1e75`:** Closed `M1/M2/L3–L6` (`36 passed in 8.95s` Host R WSL1; `dir_fd` `fsync` propagates `EIO`; `148`-line prefix `6fd25e80...` intact; `9/9` digests verified) -> **`VPS-REAUDIT-CLAUDE-W38B` (`43de8a8b`) LAUNCHED!**
6. **`R-W37` (`31ad4130`) -> `STOPPED AT 2H / RETIRED`:** `4/8` seeds (`3589001..3589034`, ~70–75 min/seed), Robin missing newline (`0.0` sem-eq), local `44f0e35d` NOT pushed. Retired `3589001..3589078` -> launched clean **`R-W37B` (`c330d6da`, `9371001..9371078`)**!
7. **`R-W40-GROK` (`4ec2a279`) -> `ae716e6326820c62f49939d268cd9124da804211` (Freeze `e8e64728e70e31b49ea27727e5f5fcdf2a7265df`):** `gdn_ppr_prose_cal` reached `97.66%/93.49%/72.66%` recall & beat `gdn_ppr_unreg` on OOD BPB (`5.707 vs 6.578`, `p_holm=0.000193`, gate `0.710 vs 0.00962`), though `+0.138` (CI upper `+0.301`) missed `+0.10` preservation gate -> **`VPS-AUDIT-CODEX-W40` (`2aace154`) LAUNCHED!**

---

## 3. Active Multi-Machine Fleet (`6` Active TMT Workers: `2/6` VPS, `4/6` Host R, `0/3` Host L)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `2/6` Active TMT, `reachable`)
1. `[VPS-REAUDIT-CLAUDE-W38B-I15-D52-KG-2HOP: Second Cross-Family Read-Only Code, Method & Test Audit of Wave 38b Remediation (91c5c5a2)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:43de8a8b-cf53-447f-a1c6-edf895d6ac66)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access` -> PR Draft `#138`)
2. `[VPS-AUDIT-CODEX-W40-I15-PPR-OOD-GATE: Cross-Family Read-Only Code, Method & Test Review of Wave 40 I#15 x D#52 Confidence-Gated PPR OOD Preservation (ae716e63)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:2aace154-dfd8-4c3f-88b5-036e73b097b8)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access` -> PR Draft `#139`)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `4/6` Active TMT, `reachable`)
3. `[R-W32-FIX8-CLAUDE-EARLY-KV-OEXCL-SURROGATE: Close Final M1 O_EXCL Temp-Collision Unlink & L1 U+DC80-U+DCFF SurrogateEscape Guard on feat/w32-d51-d52-early-kv-bpb-scaling (cfb11cab)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:29b5ec93-a945-4443-95b6-00fc25fc9a7e)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
4. `[R-W35-FIX3-CLAUDE-UNRESTRICTED-SURROGATE: Close Final M1 Count-Quantized unrestricted_recall, L1 U+DC80-U+DCFF SurrogateEscape & L2 Leafless Path Guard on feat/w35-d52-multiscale-teacher-overlap-fix (5a2d8f27)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:9533ccbd-81fe-4324-ab6f-b338bf66a6f9)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`)
5. `[R-W39-FIX-CODEX-BPE-M1M3: Close 3 Medium / 5 Low Audit Findings on feat/w39-d41-bpe-long-horizon-tying (ffed92e5) Without Held-Out Rerun](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:6ffbca99-90a5-405b-9972-d734b38a49de)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
6. `[R-W37B-CLAUDE-D52-D41-FUNCTION-DEF-AST-RECALL: Wave 37b D#52 x D#41 Made-Up Python Function Definition Recall, AST Validity & Semantic Equivalence (Fresh 8-Seed 9371001..9371078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:c330d6da-766d-47b7-8b88-1d761e94e7b6)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `0`-hit `9371001..9371078`)

### Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`) & MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`)
- **Host L:** `0/3` TMT active (`3.76 / 15.92 GB` Free RAM, `GATE: OK`, WSL2 parked).
- **MacBook Air:** `0` launches (`reachable`, `lastError: null`).

---

## 4. Wake #95 P0 Priorities
1. Harvest **`VPS-REAUDIT-CLAUDE-W38B`** (`43de8a8b`) & **`VPS-AUDIT-CODEX-W40`** (`2aace154`) -> stage **PR Drafts `#138–#139`**!
2. Harvest **`R-W32-FIX8`** (`29b5ec93` / `35c5a9c`), **`R-W35-FIX3`** (`9533ccbd`), & **`R-W39-FIX`** (`6ffbca99` / `251aaee`), verify LF digests & untouched prefixes -> launch final VPS re-audits -> **PR Drafts `#140–#142`**!
3. Harvest **`R-W37B`** (`c330d6da`) -> launch cross-family VPS audit -> **PR Draft `#143`**.
4. Check `PR#39` (`click` CLI) upstream status & once `#138–#142` clear, launch `mehdi/research-showcase` refresh updating `README.md:46`, folding `#135–#142`, and checking `click` compatibility.
