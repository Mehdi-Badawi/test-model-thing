> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w79-i55-i54-order-reversal-rlvr-contrastive-routing` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `b436d78f02b1e4727f0807ff0f2c14db8a178d14` *(1-file report-only child directly over immutable freeze `b9fc4aa02018b323afc7782196df9342195d06c3`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked seed collisions `8900001..8900023` & `10021001..10021078` on base)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 2 Minor / 2 Info`)** (`VPS-AUDIT-CODEX-W79`, `mcp:a919ce69-c91f-42db-8886-0cc560608c8d`, `codex/gpt-6.2-sol medium serviceTier=default`, **`4,792 passed, 0 failed, 0 skipped` in `29:42`** under `nice -n 15` directly on `HEAD` `b436d78f`; `32/32` W79 pytest under BOTH `umask 0077` & `0022`; `test_optimizer_traces_once` `1 passed`; portable live `--mode audit` on `audit/w79-b436d78f` `exit 0` `max_error = 3.1086244689504383e-15`; `--mode audit --out ''` `exit 2`; pure-stdlib replay of 48 cells, 21 Student-t/Holm contrasts & 60 arm-by-region summaries `max_error = 1.78e-15`)

# PR Title: `I#55 × I#54`: Order-Reversal Compositional RLVR, Aux Prompt-LM BPB Routing & Converged Learned Router (`n = 8`)

## Summary & Held-Out Results (`10021001..10021078`, `n = 8`, `df = 7`, `843.26 s <= 2,400 s`)
Wave 79 (`feat/w79-i55-i54-order-reversal-rlvr-contrastive-routing`) replaces hex-colliding subfield glyphs `{a..d}` with `{x, y, z, w}`, calibrates an auxiliary prompt-LM objective for BPB routing, converges a learned non-oracle router (`8/8` seeds), and tests seen order-reversal RLVR (ascending vs descending two-step tactic order cued by first start-register parity) against unseen compositional subfield `D` (`168.6 s` controls + `674.6 s` sweep = `843.26 s` on 2 workers; `5/5` causal & label-suffix checks `0.0`):

| Arm | Seen | `D_all` | `D_order1` | `D_order2` | Routing Acc | Stored / Active | Train Fwd MACs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_sft` | `60.76%` | `43.12%` | `40.62%` | `45.62%` | — | `15,642 / 15,642` | `659,232,000` |
| `mixed_rlvr` | `83.10%` | `49.69%` | `44.38%` | `55.00%` | — | `15,642 / 15,642` | `21,044,378,880` |
| `specialist_rlvr_bpb_plain` | `48.96%` | `31.56%` | `41.25%` | `21.88%` | `53.24%` | `15,642 / 4,693` | `21,044,378,880` |
| `specialist_rlvr_bpb_aux_lm` | `48.26%` | `36.25%` | `43.75%` | `28.75%` | `90.97%` | `15,642 / 4,693` | `21,044,378,880` |
| `specialist_rlvr_learned_conv` | `53.82%` | `40.62%` | `55.00%` | `26.25%` | `100.00%` | `15,642 / 4,693` | `21,052,154,880` |
| `specialist_rlvr_oracle` | `53.82%` | `73.44%` | `78.75%` | `68.12%` | — | `15,642 / 4,693` | `21,044,378,880` |

1. **Both Routing Gaps Solved (`100.00%` Learned Router, `90.97%` Aux Prompt-LM BPB):** Switching subfield glyphs to `{x, y, z, w}` and converging the router raised seen routing accuracy to **`100.00%` (`8/8` seeds)** (`+46.76 pp` over `53.24%` plain BPB, `Holm p = 9.20773e-5`), while the auxiliary prompt-LM objective boosted BPB routing to **`90.97%`** (`+37.73 pp`, `Holm p = 0.00940749`). Bank and mixed dense forward MACs matched independent tensor-shape derivations (`4,693` / tower, `1,563` / gate or router, `21,044,378,880` MACs, plus `540` router updates -> `21,052,154,880`).
2. **Honest Negative Result on Unseen `D` Transfer vs `50%` Baseline:** Playing fixed order-1 solves `160/320` (`50.00%`) of unseen `D`, and applying the seen register-parity cue to `D` solves `157/320` (`49.06%`). Consequently, non-oracle `mixed_rlvr` scored **`49.69%`** on `D_all` (`-0.3125 pp` vs `50%`, `Holm p = 1`) despite `+22.3 pp` on seen claims (`83.10%` vs `60.76%`, `Holm p = 0.037`). Meanwhile, the `specialist_rlvr_oracle` best-of-three ceiling hit **`73.44%`** (`235/320` union = `120` 1-expert + `97` 2-expert + `18` all-3, `+41.9 pp` vs plain `Holm p = 0.0032`), motivating follow-up **Wave 83** (shared semantic ordering + non-oracle verifier-filtered 3-specialist composition).

## Audit Findings (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m2 / I2`)
- **Non-Blocking Minors (`m1–m2`) & Info Notes (`I1–I2`) (`VPS-AUDIT-CODEX-W79`):**
  - `m1`: Deadline elapsed check finishes before final summary/journal/payload writeout; short probes confirmed both 1-worker controls and 2-worker sweeps raise `TimeoutError` cleanly with `0` leaked workers.
  - `m2`: Preregistration "identical action streams" phrasing is slightly ambiguous because plain/aux banks share claim batches and RNG seeds while sampling from their respective logits.
  - `I1–I2`: Reference route lookup applies to seen fields with explicit glyphs (`D` lacks reference route labels, and routing improvements alone did not raise `D_all` Holm-significantly); exact sign-flip floor `0.0078125` at `n = 8` cannot reject at `0.05` across a `21`-test Holm family alongside the preregistered Student-t analysis.

## Verified LF SHA-256 Manifest (`b436d78f02b1e4727f0807ff0f2c14db8a178d14`)
- **Freeze Commit:** `b9fc4aa02018b323afc7782196df9342195d06c3` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w79-order-reversal-rlvr/*`, `0700` dir, `0400` files, `--mode audit` `exit 0` `max_error = 3.1086244689504383e-15`):**
  - `/var/tmp/tmt-w79-order-reversal-rlvr/calibration.json`: `1de0e3ffa2587431ee1401ad726aec59e9d1d65bf3f03b8b4530c666b85cb487`
  - `/var/tmp/tmt-w79-order-reversal-rlvr/controls.json`: `8488bd1a46e233b781f6ed49d429b4392a8c5f4f928de339e52dab96ca9fe1bc`
  - `/var/tmp/tmt-w79-order-reversal-rlvr/journal.json`: `bf4e8f4f40b1139f20158d809ae71161e399dbaad78cc1eb86aaba01478e6478`
  - `/var/tmp/tmt-w79-order-reversal-rlvr/payload.json`: `c201305918bf49f7564d87c4f8db01592a473e6e1069b72ea8ffb161a4d3bd4f`
- **Tracked HEAD Files (`b436d78f02b1e4727f0807ff0f2c14db8a178d14`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w79-i55-i54-order-reversal-rlvr-contrastive-routing-prereg.md`: `1d5712e2261ca5a623add720b7c2988d9e137bc2e8436494665d354b5d49cfba`
  - `docs/w79-i55-i54-order-reversal-rlvr-contrastive-routing.md`: `d4276e4d1961d2f6ce96297ccd09fa3db90fae41b147feacf59f0b7e5a8ddb46`
  - `scripts/run_w79_order_reversal_rlvr.py`: `6f4867082004597f606c9c2d6f2069156cf05beede7d738c685f94a2acba7ede`
  - `src/tmt/model/w79_order_reversal_rlvr.py`: `0e820c200a74d5ffdaff9edeab2c263de117c5e9ade238057a2d477c1271091f`
  - `src/tmt/runtime/w79_order_reversal_rlvr.py`: `47da810e887d1200569fc20b1ad72145ff4d4af91068c77bf0a0b46c81c8b56b`
  - `test/runtime/test_w79_order_reversal_rlvr.py`: `58234c6bf37a44759feb959a12cb36e41159f5426f02efa0e639c1c02f702dbd`
