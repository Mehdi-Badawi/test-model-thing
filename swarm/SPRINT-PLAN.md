# TMT Cross-Provider Continual Learning Swarm — Sprint Plan

## Mission & Collaboration Context
- **Target repo:** `Mehdi-Badawi/test-model-thing` (MIT fork of `jrz97619761/test-model-thing`).
- **Upstream boundary:** All development, experiments, and coordination live strictly on `Mehdi-Badawi/test-model-thing`. Upstream PR drafts are staged under `swarm/pr-drafts/` on `swarm/ops` for owner review before anything is opened on `jrz97619761/test-model-thing`.
- **No cross-machine T3 linking from Host L:** Host L does not directly link to Host R or VPS. Git (`origin/swarm/ops` + feature branches) serves as the coordination bus.
- **Privacy & Hygiene:** Never commit credentials, tokens, emails, personal/university details, internal hostnames/IPs, or sealed/held-out private data. Continual Learning methods, benchmarks, and architectural insights are contributed cleanly under MIT.

## Codex Quota Sprint & Provider Roster
- **Active T3 Providers (5):** `codex`, `antigravity`, `claudeAgent`, `opencode`, `cursor`.
- **Host L Concurrency & RAM Guard:** Max `<= 3` active concurrent workers; check `swarm/check_headroom.ps1` before every dispatch (defer if free RAM < `3.0 GB`, caution < `3.5 GB`).
- **Codex Priority Allocation:** Through the Codex reset window (`2026-12-01 16:00 PST / 19:00 EST / 18:00 CST`), keep **2 of 3 worker slots** continuously occupied with high-value `codex` (`gpt-6.2-sol` at `high`/`xhigh`, `gpt-6.1-terra` at `high`) tasks, while rotating the 3rd slot across `antigravity`, `claudeAgent`, `opencode`, and `cursor` for parallel build/infra tasks and mandatory non-author cross-family audits.
- **Provider Safeguards:**
  - `antigravity`: Never create or invoke custom agents/subagents (`define_subagent`, `agy --agent`).
  - `claudeAgent`: Never spawn `claude-fable-5-2` children; prefer `claude-sonnet-5-5` / `claude-haiku-5-5` for audits & verification.
  - `opencode`: Circuit-break immediately on `429`/`rc=75` or weekly limit; avoid `deepseek-v4.1-flash`.
  - `cursor`: Use `grok-4.7` for audits and architecture/baseline tasks cleanly in isolated worktrees.

## Anti-Drift & Scientific Discipline Rules
1. **Baselines First:** Every new continual-learning block or training recipe must be compared on `swarm/SCOREBOARD.md` against matched-compute baselines (`R0` frozen, `R1` plain continued training, `R2` mixed replay, `R3` adapter/LoRA) with **3+ seeds**.
2. **Mandatory `FormatControl`:** Any continual-learning update claiming knowledge acquisition or retention must run the matched-schedule `FormatControl` arm (unchanged/old-stream clauses) to separate format/calibration shifts from genuine factual/skill learning.
3. **Equal Wall-Clock & Parameter Accounting:** Report parameter count, tokens/sec, wall-clock seconds, BPB, target-span NLL, and obsolete-fact reversal alongside accuracy/MCC.
4. **Diagnose Before Dropping:** An idea is killed only after up to 3 *diagnosed* iterations fail to beat the best baseline on matched compute or its gain disappears under `FormatControl`. Record negative results honestly in `swarm/SCOREBOARD.md`.
5. **Cross-Family Adversarial Audit Gate:** Every implementation branch must pass a read-only audit by a *different* provider family (checking tests, determinism, zero leakage, numerical/gradient parity, and MIT/privacy hygiene) before staging as an upstream PR draft.
6. **Small, Focused PRs:** Upstream contributions must be split into small, self-contained, reviewable PR drafts (matching maintainer feedback in `#10`, `#39`, `#44`, `#50`).
