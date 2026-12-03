# TMT Multi-Machine Swarm Handoff — Wake #74 (`2026-12-02 19:12 CST` / `2026-12-03T01:12Z`) -> Wake #75

> **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`swarm/ops` branch; read-only vs `upstream` `jrz97619761/test-model-thing`).
> **Author / Committer on `swarm/ops`:** `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
> **Watchdog Schedule:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`ENABLED=True`, `2700000 ms` / `45 min`) — leave untouched.
> **MCP Launch Note (`t3_thread_launch` / `t3_thread_configure`):** Always pass `modelSelection: { instanceId: "...", model: "...", options: [{ id: "...", value: "..." }] }` (NOT `provider` + object), or `t3_thread_launch` rejects on VPS / falls back to project default (`codex/gpt-6.1-sol`) on Host R.

---

## 1. Upstream Read-Only Sync (`2026-12-03T01:12Z`)
- **State:** `DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2` (`PR#44` by `reyvvon` *Test cleanup*, `2026-12-02T14:05:09Z`; `PR#39` by `jrz97619761` *Code cleanup before final merge*, `2026-11-30`).
- **Delta since Wake #73 (`00:27Z`):** **`0` new upstream changes** (latest reply remains `doctor112-1` at `2026-12-02T22:50:19Z` on `D#47`).

---

## 2. Wake #74 Harvested Outcomes (`7` Reads: `4` VPS Audits + `2` Host R Pushes + `1` Host R Pause)

1. **`VPS-REAUDIT2-CODEX-W29-R12-HYBRID-LOCK`** (`mcp:launch:708e7a181d1610d0fa4ef366f61e693bc149d44fd1435c98010265d15a80f031`) — **`NEEDS REMEDIATION (0 Critical / 0 High / 1 Medium / 0 Low`, `566 passed in 423.70s` VPS Linux CPU)**:
   - `HEAD == 4e81d08dca2ac5aa8b168ecc46ca92ca3c4484bd`, `0B` freeze diff vs `3980e538`, `0B` report diff vs `65c3ef13`, `3/3` LF digests, `448` table rows intact, `0` `.local`, `0` `runs/`, `L1` (`96.09%` vs `96.25%` line 23/25) closed, `3` new regression tests pass.
   - **`M1` Startup Race Still Open:** Concurrent `--resume-incomplete` can acquire `.resume.lock` after fresh `mkdir` creates `out_dir` and before fresh takes `.resume.lock`, write `complete.json`, and leave fresh entering `run_matrix` and colliding with `complete.json`. *(Queue Wake #75 **`R-W29-FIX3-CLAUDE-R12-HYBRID-RACE`**.)*

2. **`VPS-REAUDIT-CODEX-W30-D52-OVERLOAD`** (`mcp:launch:88d29450374267939d2505f34607cb8ccc483bd44f5c3dcdf26c7507343fe19e`) — **`NEEDS REMEDIATION (0 Critical / 0 High / 1 Medium / 1 Low`, Codex `6/10`, `332 passed in 58.56s` VPS Linux CPU)**:
   - `HEAD == 9b991119da2fec77838c964c96e6377b0a075ab1`, `0B` diff vs `844e2af5`, `6/6` LF digests, `120` Holm rows intact, `M2` & `L2` closed, `0` `.local`, `0` `runs/`.
   - **Open (`M1`, `L1`):** `M1`: Two `K=4` `stride-KV` zero-hit rows still print `0.0%` accuracy and summary says `"nearly bank-only"` based on `99.8%` bank availability rather than retrieval route; `L1`: `--workers 3 --work=9` abbreviated CLI flag still overrides cap of `4`. *(Queue Wake #75 **`R-W30-FIX2-CLAUDE-D52-OVERLOAD-M1L1`**.)*

3. **`VPS-AUDIT-CODEX-W31-D47-ZK-BOUND`** (`mcp:launch:ce947a7c85e56425fe771fb4c0771bcaaa36122dfb6b3ebe27791511bb88bb31`) — **`PASS WITH FINDINGS (0 Critical / 0 High / 3 Medium / 3 Low`, Codex `7/10`, `740 passed in 449.39s` VPS Linux CPU)**:
   - Verified `HEAD == 31bf44ba8701e2261f9ec32924a7630056ed838c`, freeze `68a8ada8baa8b2b57db429ba83afc1be905d1142`, `0B` freeze diff, `6/6` LF digests, `0/351` dev replica drift, reproduced `9.7%/24.0%/48.1%` spot-check & all `7` overheads (`1.06x`, `2.07x`, `4.0x`, `10.9x`, `1.16x`, `1.31x`, `1.57x`).
   - **Action Taken:** Launched **`R-W31-FIX-CLAUDE-D47-ZK-DOCS`** on Host R for docs-only `M1–M3` + `L1–L3` disclosure closure. *(Executing on Host R project default `codex/gpt-6.1-sol`, so queue 3rd-family **`cursor/grok-4.7`** re-audit **`R-REAUDIT-GROK-W31-D47-ZK-BOUND`** in Wake #75.)*

4. **`VPS-AUDIT-CLAUDE-W31-D52-CODE-DISTRACTORS`** (`mcp:launch:5983d704bc4dacd25ca3fbb7b2b93c34de5d8baf3c411307f9c07ab94e984d97`) — **`PASS WITH FINDINGS (0 Critical / 0 High / 2 Medium / 3 Low`, `341 passed in 59.75s` VPS Linux CPU)**:
   - Verified `HEAD == 24327c8572963970a019a8aea725ba7c1a8ef83d`, freeze `427c5ffa34f8d3641e1fc73fbb4c1967543a4f3d`, `0B` freeze diff, `5/5` LF digests, `0.0` causality, `<=1.2e-6` parity, `0.237%` param spread, **`0` eval-time label leakage**, `0` new `.local`, `0` `runs/`. Flagged docs-only `M1` (oracle training-time layout supervision caveat), `M2` (no baseline code-load degradation, Holm `p >= 0.44`), `L1–L3`.
   - **Action Taken:** Launched **`R-W31-FIX-CODEX-D52-CODE-DOCS`** on Host R for docs-only `M1–M2` + `L1–L3` disclosure closure.

5. **`R-W30-FIX-CLAUDE-PIPELINE-M1M2`** (`mcp:launch:4bce4a990e7c5034a158c1984344ff66d50ebca7147c4ee0998aa511dd494093`) — **Completed (`cf7cbb501b45cdc4bebe36128eb85361a62a848b`, `735 passed in 720.09s (0:12:00)` Host R WSL1 `Ubuntu`)**:
   - Closed `M1`, `M2`, `L1`, `L2` in `docs/w30-d51-d52-salience-kv-pipeline-recall.md` (`0B` freeze diff vs `bf3b4e11`, `0` altered table rows, pre-note LF SHA-256 `670f1978a3547bff31ef198c1878d7eac61ac32351fa7a10307006628920137d`).
   - **Action Taken:** Launched **`VPS-REAUDIT-CODEX-W30-D51-D52-PIPELINE-RECALL`** on VPS.

6. **`R-SHOWCASE-REFRESH-W30`** (`mcp:launch:9b27557fd6f77614e73e7bcf7e906c6504aa9b6f15c44b82a5e9206ea7ea6489`) — **Completed (`c607b165560fdfb51ff3d44de3eed34c027a6148`, `796 passed, 0 failed, 0 skipped in 760.64s` Host R WSL1 `Ubuntu`)**:
   - Fast-forwarded `origin/mehdi/research-showcase` (`35c8e37e -> c607b165`) integrating `#117` (`bce56a1e` via `#121`), `#118` (`d24544a5`), `#119` (`c3665517`), `#120` (`2f2eb77f`), `#121` (`c75d7122`) -> **`26` audited topics** (`D#47` `df71df51` excluded exit `1`, `0` `.local` in `35c8e37e..HEAD`, `0` tracked `runs/`/`swarm/`).
   - **Action Taken:** Launched **`VPS-AUDIT-CLAUDE-SHOWCASE-W30`** on VPS.

7. **`R-W31-NEON-D51-D52-EARLY-STAGE-SALIENCE-KV-PIPELINE`** (`mcp:launch:20215bea9dd89498720e3970a9283d128f9f516e07c2a4b1cc3da9f6db0fb4a9`) — **Resumed (`t3_thread_send`)**:
   - Turn 1 had exited after backgrounding `task-74` (`dev_sweep` on `11, 22, 33`); resumed cleanly in Wake #74 to collect dev results, freeze, run `O_EXCL` held-out (`33201..33245`), report, run WSL1 `Ubuntu` pytest synchronously, and push.

---

## 3. Active Multi-Machine Fleet (`8` Active TMT Workers: `6/6` Host R, `2/6` VPS)

### Host R (`b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` — `6/6` Active)
1. `[R-W30-CLAUDE-I48-D52-SALIENCE-KV-CL-CONSOLIDATION](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:94de5955-ebe5-4b1d-9ba9-45afe1afdd8e)` (`claudeAgent/claude-sonnet-5-5`, `running`, `itemCount: 188`)
2. `[R-W31-GROK-D41-PARTIAL-VOCAB-HIGH-POWER](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:14cbaf503c1f35491ae9c033c2966bc4b0c651bf18ba92b5b283a66f0cde9050)` (`cursor/grok-4.7`, `running`, `itemCount: 161`)
3. `[R-W31-CODEX-D52-UNSUPERVISED-CODE-DISTRACTORS: Wave 31 Partner D#52 Label-Free Anti-Flooding Regularization for SalienceKV Under Code-Snippet Distractors (n=8)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:11470ec01c3e347fa4ca9fa13244087b4602858bb18a3da6d00d54607e789da8)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`, `itemCount: 375`)
4. `[R-W31-NEON-D51-D52-EARLY-STAGE-SALIENCE-KV-PIPELINE: Wave 31 Partner D#51 x D#52 Early-Stage SalienceKV & Sparse Periodic Retrieval Feedback in Decoupled Pipelines](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:20215bea9dd89498720e3970a9283d128f9f516e07c2a4b1cc3da9f6db0fb4a9)` (`antigravity/gemini-4-neon`, `thought_level: medium`, `full-access`, resumed)
5. `[R-W31-FIX-CODEX-D52-CODE-DOCS: Docs-Only M1-M2 & L1-L3 Disclosure Closure on feat/w31-d52-salience-kv-code-distractors (24327c85)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:f7fe2c1862c342e9b9fdfe115a32ef3346a162f4dd6065066f7d780c3b57e1db)` (`codex/gpt-6.2-sol`, `high`, `ultrafast` configured after turn 1 started on `gpt-6.1-sol`; `full-access`)
6. `[R-W31-FIX-CLAUDE-D47-ZK-DOCS: Docs-Only M1-M3 & L1-L3 Disclosure Closure on feat/w31-d47-zk-bound-vs-spotcheck (31bf44ba)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7ccd1beb3e57b2333aa5f66ff0dc7dde2a5e816a37e838540a9756cf09ac295d)` (executing on `codex/gpt-6.1-sol`, `full-access`)

### VPS (`f0a6662e-c1c4-40e0-a011-9cfe95483785` — `2/6` Active Read-Only Cross-Family Audits)
1. `[VPS-REAUDIT-CODEX-W30-D51-D52-PIPELINE-RECALL: Read-Only Final Codex Re-Audit of Docs-Only M1-M2 & L1-L2 Fix cf7cbb5 (Freeze bf3b4e1)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:3e860c4c0004e0f15b3332c54b720001a33bdeea1f99be80d5120bfcb2cc6d52)` (`codex/gpt-6.2-sol`, `high`, `ultrafast`, `full-access`)
2. `[VPS-AUDIT-CLAUDE-SHOWCASE-W30: Read-Only Cross-Family Linux CPU Audit of origin/mehdi/research-showcase W30 Refresh c607b16 (26 Topics, 796 Tests)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:fda600b16895ac4eaf22f5b35d0ce28eb42d0ecb20d729427ab38e75eb44fa16)` (`claudeAgent/claude-sonnet-5-5`, `medium`, `full-access`)

### Host L & MacBook Air
- **Host L (`f15dd948-e46f-4ee0-9913-2ea337974780`):** `0/3` TMT active (`4.67 / 15.92 GB` Free RAM, `70.7%` used, `GATE: OK`), `0` sibling TremOR; WSL2 Ubuntu parked until user restart.
- **MacBook Air (`96b0305f-4135-48fe-b9c5-766041200d08`):** `0/2` active (`codex` weekly quota exhausted until `Dec 7th, 2026`; `claudeAgent` needs `claude auth login`; `b5cc1b62` uncommitted locally).

---

## 4. Wake #75 P0 Priorities
1. Harvest `VPS-REAUDIT-CODEX-W30-D51-D52-PIPELINE-RECALL` -> stage **PR Draft #122** on `0/0/0/*` approval.
2. Harvest `VPS-AUDIT-CLAUDE-SHOWCASE-W30` -> confirm Linux CPU `796 passed` on `origin/mehdi/research-showcase` @ `c607b165`.
3. Harvest `R-W31-FIX-CODEX-D52-CODE-DOCS` -> launch `VPS-REAUDIT-CLAUDE-W31-D52-CODE-DISTRACTORS` (`claudeAgent/claude-sonnet-5-5`) for **PR Draft #123**.
4. Harvest `R-W31-FIX-CLAUDE-D47-ZK-DOCS` (executed by `codex/gpt-6.1-sol`) -> launch **3rd-family `cursor/grok-4.7`** re-audit **`R-REAUDIT-GROK-W31-D47-ZK-BOUND`** on Host R so neither Claude nor Codex audits its own commit (for **PR Draft #124**).
5. Fill freed Host R slots with **`R-W30-FIX2-CLAUDE-D52-OVERLOAD-M1L1`** (`9b991119`: fix `2` `K=4` `stride-KV` zero-hit `0.0%` rows + `"nearly bank-only"` phrasing + `allow_abbrev=False` `--work=9` test) and **`R-W29-FIX3-CLAUDE-R12-HYBRID-RACE`** (`4e81d08d`: verify `out_dir` clean after fresh takes `.resume.lock` + `--resume-incomplete` refuses empty dir without `started.json` + startup-race unit test).
6. Harvest `R-W30-CLAUDE-I48-D52-SALIENCE-KV-CL-CONSOLIDATION`, `R-W31-GROK-D41-PARTIAL-VOCAB-HIGH-POWER`, `R-W31-CODEX-D52-UNSUPERVISED-CODE-DISTRACTORS`, and `R-W31-NEON-D51-D52-EARLY-STAGE-SALIENCE-KV-PIPELINE`.
