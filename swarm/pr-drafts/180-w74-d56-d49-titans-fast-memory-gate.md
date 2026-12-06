> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w74-d56-d49-titans-fast-memory-gate-v2` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `9e9dc0dac93d505496aa8c1d0a320e72a0acc42b` *(1-file report-only child directly over immutable freeze `3abcfaef1a9db2f5a3846b58f6e020f9efe0bc16`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0`-byte diff on BOTH `src/tmt/model/w74_titans_fast_memory_gate.py` and `scripts/run_w74_titans_fast_memory_gate.py` vs v1 freeze `07167a9b7351fbb03c75a4451996b807497d843e`; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 2 Minor / 0 Info`)** (`VPS-REAUDIT-CODEX-W74`, `mcp:95275081-172c-46f7-ae64-8bfd16187c16`, `codex/gpt-6.2-sol medium serviceTier=default`, **`4,806 passed, 0 failed, 0 skipped` in `21:18`** under `nice -n 15`; `M1` & `m1–m4` closed for the registered two-worker CLI run; live portable `--mode audit` on `audit/w74-v2-9e9dc0da` `exit 0` `max_error = 2.7755575615628914e-16`; `--mode audit --out ''` `exit 2`; pure-stdlib Simpson quadrature 19-test replay max error `2.2759572004815709e-15` [CI max `1.4654943925052066e-14`]; `46/46` W74 pytest under `umask 0077` & `0022`; `test_optimizer_traces_once` passed)

# PR Title: `D#56 × D#49`: Non-Degenerate Titans MAC/MAG/MAL Fast-Memory Gate & Hybrid Benchmark (`v2` Audit Closure, `n = 8`)

## Summary & Honest Held-Out Results (`(10016001..10016078)`, `n = 8`, `df = 7`, `1,201.29 s <= 2,400 s`)
Wave 74 v2 (`feat/w74-d56-d49-titans-fast-memory-gate-v2`) closes all v1 audit findings (`M1` branch-agnostic `lineage()`, `m1–m4` exact NLMS denominators `0.1 + ||W_2||^2_F` and `0.1 + ||SiLU(W_1 k)||^2`, MAL cached-reads and hybrid GDN+CMS reset scope, `3.6409` attempt-3 calibration max / `0.01` initial LR, and pooled wall-time deadline coverage) with zero changes to model math, seeds, optimizer schedule, or data (`451.46 s` dev calibration attempt 5 / `1,203.90 s` proj; `54/54` controls exact `0.0`; `48/48` held-out in `1,201.29 s`; `8/19` Holm tests significant):

| Arm | Prose BPB | Live Recall | Reset Recall | Live Minus Reset | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gdn_baseline` | `3.523516` | `0.9980` | — | — | — |
| `titans_mac_no_momentum` | `3.401896` | `0.5983` | `0.2513` | `+34.70 pp` | `0.245834` |
| `titans_mac_momentum` | `3.410221` | `0.8828` | `0.2360` | `+64.68 pp` | `0.0028036` |
| `titans_mag_gated` | `3.401065` | `0.9867` | `0.2409` | `+74.58 pp` | `3.6e-10` |
| `titans_mal_layer` | `3.391167` | `0.3379` | `0.2673` | `+7.06 pp` | `1` |
| `gdn_titans_cms_hybrid` | `3.521508` | `0.9600` | `0.7142` | `+24.58 pp` | `0.15173` |

1. **Genuine Beyond-Window Fast-Weight Reliance (`MAG +74.58 pp`, `MAC+mom +64.68 pp`):** Resolving Wave 72's `Holm p = 1` memory ablation, live-vs-reset recall proves genuine fast-weight contribution for `titans_mag_gated` (`+74.58 pp`, `Holm p = 3.6e-10`) and `titans_mac_momentum` (`+64.68 pp`, `Holm p = 0.0028036`), while all four standalone Titans arms also improve prose BPB by `0.11–0.13 BPB` over `gdn_baseline` (`Holm p = 0.003–0.026`).
2. **Closed Portability & Scoped Follow-Ups:** `M1` is verified closed by live `--mode audit` on `audit/w74-v2-9e9dc0da` and real git tests covering secondary branches, detached `HEAD`, and detached worktrees. Follow-up **Wave 78** directly addresses seed bimodality/clipped-gradient vs NLMS updates and isolates the hybrid's `GDN`/`Titans`/`CMS` pathways.

## Audit Findings (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m2 / I0`)
- **All v1 Findings (`M1`, `m1–m4`) Verified Closed; 2 Non-Blocking Minors Logged (`VPS-REAUDIT-CODEX-W74`):**
  - `m1`: The optional serial fallback branch in `run_controls` ignores an already-expired deadline; both timed CLI runs use the pooled worker branch where deadline enforcement passed (`TimeoutError`).
  - `m2`: The unchanged 200-update LR schedule holds `0.01` for 101 updates and finishes at `0.00109` on the last update (vs `0.001` endpoint wording in prereg/report).

## Verified LF SHA-256 Manifest (`9e9dc0dac93d505496aa8c1d0a320e72a0acc42b`)
- **Freeze Commit:** `3abcfaef1a9db2f5a3846b58f6e020f9efe0bc16` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w74-v2-titans-fast-memory-gate/*`, `0700` dir, `0400` files, `--mode audit` `exit 0` `max_error = 2.7755575615628914e-16`):**
  - `lock.json`: `fac08d45105d7ca61b71a7618f6cfe5f6424b7906684b91d3251321fcb348401`
  - `journal.jsonl`: `3d8b87ea10b20827a38fdaf069a0a8f7ad8e6f7e7824c16ad792a46166fae07d`
  - `controls.json`: `b8428772a4d904a9e30f8cf98101607015a555efab86aba0c013409b2eb8650b`
  - `payload.json`: `d219b7f86bb75a6ef558967752024c94b45327500a3a3609dbe6a5a9cf7ee922`
  - `calibration.json`: `0f3a9d7863d6d08f71380dfcc431fbb23d7b5974c1de09018ecd16913abd6b06`
- **Tracked HEAD Files (`9e9dc0dac93d505496aa8c1d0a320e72a0acc42b`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w74-d56-d49-titans-fast-memory-gate-prereg.md`: `e419a4f491ce7a928303f09dd022137da422990f8b819979f4bd8417e953588f`
  - `docs/w74-d56-d49-titans-fast-memory-gate.md`: `cf27c63469c7d61d741cb63d3ca6466be46e706e0eac758df12a95f236e85d32`
  - `scripts/run_w74_titans_fast_memory_gate.py`: `9adf0196280eeef8cba36a1d320d086478f535d69651fcf02e48ff5ea4493eba`
  - `src/tmt/model/w74_titans_fast_memory_gate.py`: `6a7f77882aec05dc0576cc5c9bdf69a6e2489ead3a2ba25d7beebd50c30cdbd4`
  - `src/tmt/runtime/w74_titans_fast_memory_gate.py`: `69b03bf08e42b6efb3c7bbe220593f5c1818a615cf04d2fb93a4e2a0d5d1c733`
  - `test/runtime/test_w74_titans_fast_memory_gate.py`: `b7a7ce3a4dd1fd259789102cceb61d1137a8293fca06116f38bde5aed88d4db7`
