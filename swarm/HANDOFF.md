# TMT Multi-Machine Swarm Handoff (Wake #25)

- **Updated:** `2026-12-01` (Wake #25)
- **Target Repo:** `Mehdi-Badawi/test-model-thing` (`origin` ONLY — **NEVER** push/PR/comment on `upstream` `jrz97619761/test-model-thing`)
- **Ops Repo:** `C:\Users\15126\test-model-thing-ops` (`origin swarm/ops`)
- **Watchdog Cron:** `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` (`15 min` interval; keep untouched until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`)

## 1. Environments, Capacity & Recipes
| Host | `environmentId` | `projectId` | Active / Cap | Environment Notes & Test Recipe |
|---|---|---|---|---|
| **Host L** (Windows) | `f15dd948-e46f-4ee0-9913-2ea337974780` | `mcp:f05ca3ce-542f-4774-ba10-6ae362852b6e` | **`0 / 3` (WSL2 Hung)** (`4.09 / 15.92 GB` free, `74.3%` used) | **CRITICAL:** Ubuntu WSL2 hangs on `/bin/true` — do **NOT** dispatch WSL jobs or restart WSL2 without user authorization! `check_headroom.ps1 -ActiveWorkers 0 -MaxWorkers 3`. |
| **Host R** (WSL1) | `b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7` | `mcp:cc82f554-d95b-4219-80af-a4d340f520d4` | `6 / 6` | Run `git` commands in Windows/PowerShell (NOT chained with `&&` inside WSL); run pytest standalone via: `export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH; export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache; export TMPDIR=/var/tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` |
| **VPS** (Linux) | `f0a6662e-c1c4-40e0-a011-9cfe95483785` | `mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5` | `6 / 6` | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /home/clresearch/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` (`opencode`, `cursor`, `antigravity` disabled on VPS; NEVER `python -I`, `pip install`, or `git push`) |
| **MacBook Air** (`darwin/arm64` Metal MLX) | `96b0305f-4135-48fe-b9c5-766041200d08` | `mcp:9809a8a2-e205-4373-863d-709b05d46c44` | `2 / 2` | `/Users/mehdibadawi/test-model-thing`; zero `6.2` models advertised -> use **`gpt-6.1-terra`** (compliant with no `6.1` `sol`/`astra`); **ALWAYS configure `git config user.name "Mehdi-Badawi"` & `git config user.email "313264730+Mehdi-Badawi@users.noreply.github.com"`** before committing |

## 2. Standing Operating Rules
- **NEVER** touch `upstream` (`jrz97619761/test-model-thing`). Push/branch only on `origin`.
- **ALWAYS** use **`gpt-6.2-sol`** or **`gpt-6.2-astra`** (NEVER `6.1` `sol`/`astra`) on Host R / VPS / Host L; use **`gpt-6.1-terra`** on MacBook Air.
- **`opencode` is circuit-broken** (failed on usage limit). Do NOT spawn `opencode`, `claude-fable-5-2`, or custom Antigravity agents.
- **Avoid `antigravity/gemini-4-hydrogen` for Host R pytest audits** (`INCOMPLETE` on long pytest); use `claudeAgent/claude-sonnet-5-5` or `cursor/grok-4.7`.
- **PowerShell 5.1 on Host L:** Use `;` (never `&&`), avoid bare `python`, load `Add-Type -AssemblyName System.Web.Extensions` BEFORE `JavaScriptSerializer`, write JSONL via `.NET UTF8Encoding($false)` (zero BOM).

## 3. Wake #25 Harvest Summary (`4` Completed Host R & VPS Threads)
1. **`R-W16-FIX-MLX-DIM256` (`mcp:af9a0310-8ac0-4062-a843-1023d5a3acf3`):** Fast-forward pushed **`3080d8bd8aaaccb3bfbba7a6ec57e25916432cd6`** to `origin/feat/mlx-metal-dim256-cl-matrix` with noreply identity (`+89/-21` across 4 files, adding `check_detach_parity` + CPU tests, `test_wake_to_sleep_requires_ceonly_loss`, `test_run_one_cpu_smoke`, Wake-to-Sleep `16x`/Save-only caveats, `M1–M3` & `L1–L6` closures; `84` table lines preserved intact; **`253 passed in 275.65s`** Host R WSL1 CPU) -> final Claude re-audit `R-REAUDIT-CLAUDE-MLX-DIM256` (PR Draft `#55` pending).
2. **`R-AUDIT-CLAUDE-MLX-DIM256-8NIGHT` (`mcp:2cde48e7-a92e-4589-ad08-78471dc7b9dd`):** Cross-family audit of `MAC-W15-CODEX-MLX-DIM256-MULTI-NIGHT` (`30b1762`, freeze `7519f31`) returned **`APPROVED WITH RESERVATIONS`** (**`254 passed in 383.64s (0:06:23)`** Host R WSL1 CPU; `0` Crit, **`2` High `H1` branched before `3080d8b` silently reverting `3080d8b` fixes / `H2` `.local` author metadata on `84cfb17..30b1762`**, `3` Med `M1–M3`, `5` Low `L1–L5`) -> remediating onto `3080d8b` in `R-W16-FIX-MLX-DIM256-8NIGHT` on clean branch `feat/mlx-metal-dim256-8night-rebased` (without force-pushing `30b1762` so `MAC-W16` is untouched).
3. **`VPS-W16-FIX-DISTRACTION-BPE` (`mcp:51699c60-96e6-430d-8f5c-83d06a8c60ac`):** Committed local **`f990f078800e6bf907395289ec50abf8c0177a11`** on `feat/jack-distraction-bpe-prose` (`/home/clresearch/.t3/worktrees/test-model-thing/feat-jack-distraction-b-258ad68850369660`, noreply author, `2`-file diff vs freeze `2fbb764`: `docs/distraction-bpe-prose.md` + `scripts/audit_distraction_bpe_prose.py`, `src/tmt/` byte-identical, `12` corpora / `0` leaks / `12` SHA-256 / `8` `3+2+3` chatter qualifications verified in `6.54s`, **`102 passed in 356.06s`** VPS CPU) -> final Claude re-audit `VPS-REAUDIT-CLAUDE-DISTRACTION-BPE` (PR Draft `#56` pending).
4. **`VPS-W16-FIX-TEMPORAL-WIKI-STRONG-T0` (`mcp:d31d6332-48e6-46ce-81f0-6e9cc139ee24`):** Committed local **`8955da19ac3fd6cb198f95a37f1b52d9e517fa68`** on `feat/temporal-wiki-strong-t0` (`/home/clresearch/.t3/worktrees/test-model-thing/feat-temporal-wiki-stro-07cd3384d04a8885`, docs-only `docs/temporal-wiki-strong-t0.md` vs freeze `4af70c4`, closed `M-a`, `M-b`, `L-a..L-d`, zero PII/runs, **`132 passed in 200.00s (0:03:20)`** VPS CPU) -> final Claude re-audit `VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0` (PR Draft `#57` pending).

## 4. Staged PR Drafts (`54` total in `swarm/pr-drafts/`)
44. [`44-selective-lwf-8night-revisions.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/44-selective-lwf-8night-revisions.md) (`feat/selective-lwf-8night-revisions` @ `d71bcd5`)
45. [`45-jack-adversarial-importance-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/45-jack-adversarial-importance-gate.md) (`feat/jack-adversarial-importance-gate` @ `14bfdaa`)
46. [`46-jack-distraction-wake-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/46-jack-distraction-wake-gate.md) (`feat/jack-distraction-wake-gate` @ `44f2c3e`)
47. [`47-self-localized-shared-vocab.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/47-self-localized-shared-vocab.md) (`feat/self-localized-shared-vocab` @ `e24bd33`, VPS local pending push/sync)
48. [`48-titans-fast-kernel-bench.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/48-titans-fast-kernel-bench.md) (`feat/titans-fast-kernel-bench` @ `f999b2c`)
49. [`49-selective-lwf-beat-online.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/49-selective-lwf-beat-online.md) (`feat/selective-lwf-beat-online` @ `9d0bbac`)
50. [`50-integrated-cl-suite-v2.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/50-integrated-cl-suite-v2.md) (`feat/integrated-cl-suite-v2` @ `9cb6018`)
51. [`51-titans-conflict-erase-multisession.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/51-titans-conflict-erase-multisession.md) (`feat/titans-conflict-erase-multisession` @ `f6d952c`, VPS local pending push/sync)
52. [`52-three-tier-capacity-pareto.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/52-three-tier-capacity-pareto.md) (`feat/three-tier-capacity-pareto` @ `865b518`, VPS local pending push/sync)
53. [`53-jack-r9-unified-gate.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/53-jack-r9-unified-gate.md) (`feat/jack-r9-unified-gate` @ `d947863`)
54. [`54-temporal-wiki-arch-dim128.md`](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/54-temporal-wiki-arch-dim128.md) (`feat/temporal-wiki-arch-dim128` @ `dd56c45`)
*(Drafts `01`–`43` remain listed in Wake #22 / `swarm/pr-drafts/`; pending `#55`–`#57` final re-audits in Wake #26.)*

## 5. Active 14-Thread Cluster Roster (Wake #25: 6 Host R + 6 VPS + 2 MacBook Air + 0 Host L)
### Host R (`6/6` slots)
1. [R-REAUDIT-CLAUDE-MLX-DIM256: Final Re-Audit of Remediated Metal dim=256 Matrix 3080d8b](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:392526f9432f7135ba9025b1dd8a3affd08257fe9868367d2a50bee6c8a62f74)
2. [R-W16-FIX-MLX-DIM256-8NIGHT: Rebase onto 3080d8b & Remediate Claude H1/H2/M1-M2/L1-L5](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:a09c89c27d29bde07c2cde61298f2300330de2a3930241ce3d8293629b95786d)
3. [R-W16-CODEX-TITANS-ERASE-ABLATION: Unchanged-Repeat Stress & Active Beta>0 vs Mask-Only Titans Sleep Ablation](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:af253135-3c23-43e4-9a97-f15f37009078)
4. [R-W16-CODEX-R10-CONTENT-GATE: Wrapper-Agnostic R10 Content/Consistency Gate Under Same-Wrapper Consistent Chatter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:d160776c-2bb0-4592-af46-b1e05015ef8f)
5. [R-W16-CODEX-BPE-PROSE-STRONG-RECALL: High-Power Strong-Base BPE Prose Distraction Gating with Persistent-Answer Adversarial Cell](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:00b23dea-622e-4f40-bd99-eef9172648ac)
6. [R-W16-CODEX-UNIFIED-PAPER-BENCH: Multi-Night Epoch-Matched Unified CL Suite v3 Across 5 Archs, TBPTT & Modular Adapter](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:47e31277-1aa4-4645-a42f-e420632d108c)

### VPS (`6/6` slots)
1. [VPS-REAUDIT-CLAUDE-DISTRACTION-BPE: Final Re-Audit of Docs & Script Remediation f990f07 (Freeze 2fbb764)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:004be81d0d4907f17076d3fc13e035695d0c0082cabe5d82e716fdf533a46c98)
2. [VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0: Final Re-Audit of Docs Remediation 8955da1 (Freeze 4af70c4)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:2b763fb30fe4de9930e1c226979fe8cc9404ffdb21405be5cc1ec706d95ab928)
3. [VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS: Arbitrary-Position Entity Self-Localization with Context-Matched DF & Strong N4 Accuracy](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:610eeb88-ae92-4c73-91f6-326ec6e9f4e7)
4. [VPS-W16-FIX-16NIGHT-LWF: Docs-Only Remediation of Claude M1/M2 & L1-L6 Preserving Freeze 2bfe831](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4b6c4a44-086c-4b2b-8f86-87915e6ae4be)
5. [VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS: Low-Peak TemporalWiki Breaking the 25% Unchanged Floor on Fresh Seeds (99..143)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d59db392-09c3-4ce9-b3a0-a8a2bd0b0b94)
6. [VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER: Pin Seed-88 Nondeterminism & 10-Seed High-Power 16-Night Selective LwF Evaluation](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:bd1babbf-e9f4-4ef1-8982-32aa1b643931)

### MacBook Air (`2/2` slots, `darwin/arm64` Metal GPU)
1. [MAC-W13-CODEX-MLX-TITANS-METAL: Metal GPU Bucketed Compiled Titans & 8-Night dim=128/256 Meta-Titans Sleep](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:854322fb-5c52-48f7-9827-6877264791d6)
2. [MAC-W16-CODEX-MLX-DIM512-SCALE: Apple Silicon Metal dim=512 (3.5M) Scaling Curve & Fuzzy Learned Multi-Slot Router](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:f98624e9-963e-4227-8268-0689d323ad74) (`gpt-6.1-terra`)

### Host L (`0/3` active)
- Ubuntu WSL2 hung on `/bin/true`; keep `0/3` WSL jobs until user authorizes restart.

## 6. Wake #26 Priorities
1. Harvest completed final re-audits (`R-REAUDIT-CLAUDE-MLX-DIM256`, `VPS-REAUDIT-CLAUDE-DISTRACTION-BPE`, `VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0`) -> stage PR Drafts `#55`–`#57`.
2. Harvest `VPS-W16-FIX-16NIGHT-LWF` -> dispatch final Claude re-audit (`#58`), and harvest `R-W16-FIX-MLX-DIM256-8NIGHT` -> dispatch final Claude re-audit on `feat/mlx-metal-dim256-8night-rebased` (`#59`).
3. Harvest Wave 16 frontier sprints (`VPS-W16-CODEX-SELF-LOCALIZED-ANYPOS`, `R-W16-CODEX-TITANS-ERASE-ABLATION`, `R-W16-CODEX-R10-CONTENT-GATE`, `R-W16-CODEX-BPE-PROSE-STRONG-RECALL`, `R-W16-CODEX-UNIFIED-PAPER-BENCH`, `VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS`, `VPS-W16-CODEX-16NIGHT-LWF-HIGHPOWER`, `MAC-W13-CODEX-MLX-TITANS-METAL`, `MAC-W16-CODEX-MLX-DIM512-SCALE`) -> dispatch mandatory non-author cross-family audits.
4. Keep `scheduled-task:1a87a24d-dbb9-4719-8699-a7184298a6f7` untouched at `15 min` until after `2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`.
