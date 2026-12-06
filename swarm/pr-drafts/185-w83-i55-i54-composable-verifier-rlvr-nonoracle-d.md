# PR Draft #185 — Wave 83 (`I#55` x `I#54`): Shared Semantic-Cue Compositional Transfer & Iso-Compute Verifier-Filtered 3-Way Specialist MoE Beating 50% `D` Baseline Without Oracle Labels

> **Status:** LOCAL STAGING DRAFT ONLY — **NOT** opened as an upstream PR or pushed to `upstream` (`jrz97619761/test-model-thing`).
> **Staged by:** Wake #180 (`2026-12-06T22:27Z` / `2026-12-06 16:27 CST`).

---

## 1. Lineage & Audit Sign-Off

- **Issues / Threads Targeted:** `I#55` (Compositional Task Transfer — MoE specialists vs mixed RLVR), `I#54` (RLVR / Verifier-Filtered Specialist Composition)
- **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`):**
  `[VPS-W83-CODEX-I55-I54-COMPOSABLE-VERIFIER-RLVR-NONORACLE-D: Wave 83 I#55 x I#54 Shared Semantic-Cue Compositional Transfer & Iso-Compute Verifier-Filtered 3-Way Specialist MoE Beating 50pct D Baseline Without Oracle Labels (n=8, 10025001..10025078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:4f89ca7d-0323-445b-bfeb-99f5d073da8e)`
- **Independent Cross-Family Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-06T21:49:26.005Z`):**
  `[VPS-AUDIT-CLAUDE-W83: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 83 I#55 x I#54 Composable Verifier RLVR Non-Oracle D (166e9ec5, freeze c2f9c3f6, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:090d0c926abe5d35740e49e7033fed1b680bd83cc74b4fc0e6b47920b418b1f6)`
- **Audit Verdict:** **`APPROVED`** (`9/10` — `0 Blocker / 0 Major / 2 Minor / 4 Info`)
- **Git Lineage (VPS branch / commits):**
  - Branch: `feat/w83-i55-i54-composable-verifier-rlvr-nonoracle-d`
  - Base commit: `e58ef9e9729b2bb5854ba57b4555a02e0a243709`
  - 5-file freeze commit: `c2f9c3f614c8a93a2658a93c556cee53a964457d` (`0 B` diff on frozen files to report-only final commit)
  - Report-only final commit: `166e9ec5dad273c55c4ee58d02a69c22222e688c`
  - Dev seeds: `8904001..8904023`
  - Held-out seeds (`n = 8`): `10025001..10025078`

---

## 2. Summary of Experimental Result (Held-Out `n = 8`)

Wave 83 tests non-oracle compositional task transfer (`D`) via an iso-compute verifier-filtered 3-way specialist MoE (`specialist_rlvr_verifier_3way`) against mixed SFT/RLVR baselines and single-expert specialist routing variants (`bpb_aux_lm`, `learned_conv`). Without oracle task labels at test time, `specialist_rlvr_verifier_3way` achieves **`94.06%`** on held-out `D_all` (`+44.0625 pp` over the `50%` fixed-order `"l first"` baseline) at **`145,411,776` Eval MACs** (`-191,808` vs `mixed_rlvr` at `145,603,584` Eval MACs), while reversed-order checker rejection passes `320/320` (`40/40` per seed). Paired contrasts against `mixed_rlvr` (`+7.8125 pp`, `Holm p = 0.7126`) and `mixed_rlvr_verifier_best3` (`+5.3125 pp`, `Holm p = 0.7126`) are non-significant on `n = 8` and are explicitly disclosed as null in the audit (`m2`).

| Arm | Seen Acc | `D_all` Acc | `D_order1` | `D_order2` | Seen Routing Acc | Params (Stored / Active) | Train MACs | Eval MACs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mixed_sft` | `73.38%` | `67.19%` | `80.62%` | `53.75%` | `—` | `15,642 / 15,642` | `659,232,000` | `145,603,584` |
| `mixed_rlvr` | `92.71%` | `86.25%` | `87.50%` | `85.00%` | `—` | `15,642 / 15,642` | `21,044,378,880` | `145,603,584` |
| `mixed_rlvr_verifier_best3` | `93.98%` | `88.75%` | `88.12%` | `89.38%` | `—` | `15,642 / 15,642` | `21,044,378,880` | `436,810,752` |
| `specialist_rlvr_bpb_aux_lm` | `71.30%` | `49.06%` | `59.38%` | `38.75%` | `99.42%` | `15,642 / 4,693` | `21,044,378,880` | `92,426,592` |
| `specialist_rlvr_learned_conv` | `70.37%` | `48.75%` | `57.50%` | `40.00%` | `100.00%` | `15,642 / 4,693` | `21,052,154,880` | `48,537,192` |
| `specialist_rlvr_verifier_3way` | `93.98%` | **`94.06%`** | `93.12%` | `95.00%` | `41.44%` | `15,642 / 14,079` (`4,693`/expert, `1,563` router) | `21,044,378,880` | **`145,411,776`** |

### Preregistered `D_all` Contrasts (`df = 7`)

| Contrast (`specialist_rlvr_verifier_3way` vs) | Delta | `\|t\|` | Raw `p` | Holm `p` | Notes |
|---|---:|---:|---:|---:|---|
| Fixed order baseline (`50%`, `160/320` `"l first"`) | `+44.0625 pp` | `25.9288` (`25.92883` replay) | `3.2456e-8` | `9.7369e-8` | Reversed-order checker rejection `320/320` (`40/40`/seed) |
| `mixed_rlvr` | `+7.8125 pp` | `0.9874` | `0.3563` | `0.7126` (`0.71264` replay) | Non-significant null contrast on `n = 8` |
| `mixed_rlvr_verifier_best3` | `+5.3125 pp` | `0.7423` | `0.4820` | `0.7126` (`0.71264` replay) | Non-significant null contrast on `n = 8` |

### Compute Budget & Wall Timing
- Controls: `203.06 s` + 48-cell 2-worker sweep `717.50 s` = `920.57 s <= 2,400 s` cap.

---

## 3. Audit Checks & Findings (`VPS-AUDIT-CLAUDE-W83`)

- **Stdlib Replay & CLI Audit:**
  - Regional rate replay max error: `1.1e-16`; contrast replay max error: `7.8e-16`.
  - Live + detached `--mode audit` exited `0` (`max_error=3.6637359812630166e-15`).
  - Negative CLI validation: `--out ''` and `--out /tmp` both exited `2`.
- **Pytest Verification (with `PYTHONPATH=<worktree>/src`):**
  - W83 focused suite: `36/36` passed (`9 s` under `umask 0077`, `12 s` under `umask 0022`).
  - `test_optimizer_traces_once` + deadline check: `3/3` passed (`0.5 s`).
  - Full repository suite (`nice -n 15`, 1 thread, `PYTHONPATH=<worktree>/src`, `-p no:cacheprovider`, `PYTHONDONTWRITEBYTECODE=1`): **`4,796 passed, 0 failed, 0 skipped` in `1,080 s (18:00)`**.
- **Findings (`0 Blocker / 0 Major / 2 Minor / 4 Info`):**
  - `m1`: `tmt-venv-cpu`'s editable install currently resolves `tmt` to an older worktree unless `PYTHONPATH="$PWD/src"` is exported explicitly. *(All future VPS launch prompts now mandate `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1` and verification of `tmt.__file__`.)*
  - `m2`: The `50%` fixed-order null is weak given the net-change sign byte in the prompt, and paired contrasts vs `mixed_rlvr` / `mixed_rlvr_verifier_best3` are null (`Holm p = 0.71264`; `3/8` seeds improved) — already explicitly disclosed.
  - `I1–I4`: Informational notes only; zero documentation/code mismatches.

---

## 4. Verified SHA-256 Manifest (`0` BOM, `0` CRLF)

### Tracked HEAD Files (`166e9ec5dad273c55c4ee58d02a69c22222e688c`)
| Path | SHA-256 |
|---|---|
| `docs/w83-i55-i54-composable-verifier-rlvr-nonoracle-d-prereg.md` | `233c385a8e85c85262e15cb38711292c2151c66ac4818193e3e0f4534e14223e` |
| `docs/w83-i55-i54-composable-verifier-rlvr-nonoracle-d.md` | `d51845598fc7a9b9cbfbbd4f65394c432bf9fb048cb0c350fd38f9775520e8fd` |
| `scripts/run_w83_composable_verifier_rlvr.py` | `6cfe9dd997a943fe8a2a5a8ad96b40901e89d3b75b4a2d6362d0e19d47389b76` |
| `src/tmt/model/w83_composable_verifier_rlvr.py` | `667855a86910bacd338f1289bc8aea853d523c2ff94447720e9a4ccfbcba4fa3` |
| `src/tmt/runtime/w83_composable_verifier_rlvr.py` | `f0a13724590bfd00dc46b6fbbcbcfe302a64197f92ee3d7935fce4dc8cb8cb9c` |
| `test/runtime/test_w83_composable_verifier_rlvr.py` | `a14fba2abcf8155a3d0a1f2c76fe747a9dedee776baafe69ce0fc03d060c22d1` |

### Private `/var/tmp/tmt-w83-composable-verifier-rlvr` Artifacts (`0700` dir, `0600` files)
| Path | SHA-256 |
|---|---|
| `calibration.json` | `f5e4382de3c3687e9d51f10181883ea81d845d17ef1a3c85d8cfec50b1fc465e` |
| `controls.json` | `ba76e2644820a16a176791c63c3e871ea17119bb9480e47272d3d032d8e3194` |
| `journal.json` | `8175df5ff0159d6f563a8a3f9ec3d61a79a88c27b01db4120f5aa121a06603ba` |
| `lock` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e649b934ca495991b7852b855` |
| `payload.json` | `4c97dac8aef52b0e42c050a9d3c692df1932890cde0ec5b63a7f61c74f5b463e` |
