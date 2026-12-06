> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w77-i55-i54-multihorizon-compositional-moe-rlvr` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `6454117fb15e7ccef49cc5917a93d2e93307819f` *(1-file report-only child directly over immutable freeze `a3c6e7f90d1e11309d8a6ab2514959cb1f561386`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 3 Minor / 3 Info`)** (`VPS-AUDIT-CLAUDE-W77`, `mcp:092edcb5-a315-4096-918a-0367acbeddd6`, `claudeAgent/claude-sonnet-5-5 medium`, **`4,767 passed, 0 failed, 0 skipped` in `22m 28s`** under `nice -n 15`; pure-stdlib claim+verifier+Student-t+Holm replay max error `5e-16`; live portable `--mode audit` `exit 0` `2.3314683517128287e-15`; `--mode audit --out ''` `exit 2`; `7/7` W77 pytest under `umask 0077` & `0022`; `test_optimizer_traces_once` passed; all W73 audit closures verified)

# PR Title: `I#55 × I#54`: Mixed-Horizon (`1–2` Step) Homogeneous Subfield MoE RLVR & Compositional Transfer (`n = 8`)

## Summary & Honest Held-Out Results (`(10019001..10019078)`, `n = 8`, `df = 7`, `298.04 s <= 2,400 s`, `15,642` Stored / `4,693` Active Params)
Wave 77 (`feat/w77-i55-i54-multihorizon-compositional-moe-rlvr`) resolves Wave 73's `0%–1.41%` 2-tactic structural floor by training on mixed `1–2` step proofs across seen subfields `A, B, C` and removing theorem IDs from model inputs (eliminating prompt-order leakage; BLAKE2b non-overlapping RNG streams; `0.0` trained future-token/label-suffix deltas + reacting positive controls; `329,616,000` SFT / `14,439,479,040` RLVR forward MACs; `48/48` held-out in `298.04 s`):

| Arm | A | B | C | Seen | Seen 2-step | D | Routing Acc | Stored | Active | Scoring |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mixed SFT` | `33.85%` | `29.69%` | `34.38%` | `32.64%` | `32.99%` | `22.19%` | — | `15,642` | `15,642` | `0` |
| `Mixed RLVR` | `91.67%` | `90.62%` | `91.15%` | `91.15%` | `86.11%` | `43.44%` | — | `15,642` | `15,642` | `0` |
| `Specialist SFT BPB` | `26.56%` | `25.00%` | `21.35%` | `24.31%` | `27.78%` | `20.62%` | `45.14%` | `15,642` | `4,693` | `14,079` |
| `Specialist RLVR BPB` | `79.17%` | `68.75%` | `69.79%` | `72.57%` | `74.31%` | `34.38%` | `37.85%` | `15,642` | `4,693` | `14,079` |
| `Specialist RLVR learned` | `77.08%` | `73.44%` | `79.17%` | `76.56%` | `78.12%` | `42.50%` | `51.91%` | `15,642` | `4,693` | `1,563` |
| `Specialist RLVR oracle` | `77.60%` | `70.83%` | `78.65%` | `75.69%` | `78.47%` | `57.19%` | `100.00%` | `15,642` | `4,693` | `0` |

1. **Large Mixed-Horizon RLVR Gains Over SFT:** `Mixed RLVR` reached `91.15%` seen (`86.11%` 2-step, `+58.51 pp` vs `Mixed SFT`, `Holm p = 0.000568`), and `Specialist RLVR BPB` reached `72.57%` (`+48.26 pp` vs `Specialist SFT`, `Holm p = 0.000420`).
2. **BPB Routing Collapse After Removing Theorem IDs:** Without Wave 73's theorem IDs, `Specialist RLVR BPB` routing dropped to `37.85%` (`45.14%` SFT), while `Specialist RLVR learned` reached `51.91%` routing (`+3.99 pp` seen solve delta vs BPB, `Holm p = 1.0`).
3. **Unseen `D` Asymmetric Order Transfer (`43.44%`, Below `50%` Fixed-Order Baseline):** `Mixed RLVR` reached `86.88%` when `l` came first on `D` and `0.00%` when `l` came second (`43.44%` overall), remaining below the verified `50%` fixed-order baseline; only `oracle - BPB` cleared `Holm p = 0.025619` (`+22.81 pp`) on `D`. These findings directly motivate **Wave 79** (bidirectional tactic orderings + aux prompt-CE BPB routing + converged learned router).

## Audit Findings (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m3 / I3`)
- **Non-Blocking Findings (`VPS-AUDIT-CLAUDE-W77`):**
  - `m1`: Report does not explain BPB routing falling from `98.54%` (W73) to `37.85%` (W77) after theorem-ID removal and prompt-lossless RLVR (inferred by auditor; directly tested in **Wave 79**).
  - `m2`: `1,563`-param learned router is undertrained at `51.91%` under 30 steps despite fixed-position glyph cues (closed via converged router gate in **Wave 79**).
  - `m3`: Held-out sweep completed in `298.04 s` (below the prereg `600–1,200 s` target window, inside `2,400 s` cap).
  - `I1–I3`: `training_work` MAC parity uses a shared deterministic formula by construction; positive-control delta `~1.0` is by wrapper construction; `/var/tmp` files are `0600` (`0700` dir).

## Verified LF SHA-256 Manifest (`6454117fb15e7ccef49cc5917a93d2e93307819f`)
- **Freeze Commit:** `a3c6e7f90d1e11309d8a6ab2514959cb1f561386` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w77-multihorizon-moe-rlvr/*`, `0700` dir, `0600` files, `--mode audit` `exit 0` `max_error = 2.3314683517128287e-15`):**
  - `calibration.json`: `3f7a4a0bf1e6ec5f37f4c58c3a36d3d1109320e5885d3f0c1322083fbd510348`
  - `controls.json`: `97c90f0821bd9c4f8a8426f5fb4cac030ce5d79132b1d91163aa662ae6c8fcb1`
  - `journal.json`: `a9f83dd951c07cc96334bb711c47c4483b5218c583bf2c9753b9f4da1fb64e67`
  - `payload.json`: `82779736f04e5c63820db17ec2c14c9923c97bf7cb9719dfe565ba088823d781`
- **Tracked HEAD Files (`6454117fb15e7ccef49cc5917a93d2e93307819f`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w77-i55-i54-multihorizon-compositional-moe-rlvr-prereg.md`: `3bab7f3d7aaf08729974e9dd99c0dbe22d38f8951b27e0c8835fc53bf6d1d7f6`
  - `docs/w77-i55-i54-multihorizon-compositional-moe-rlvr.md`: `b44909d552a7113c7389110a35172ead8517add87f2792b24f2d1f3310c970e5`
  - `scripts/run_w77_multihorizon_moe_rlvr.py`: `cf813b18265f4d1ea67d46fd9bc5c6449aabdc69c7aa65acd4fc9f51c8b9373b`
  - `src/tmt/model/w77_multihorizon_moe_rlvr.py`: `f2055d0e997f58baa91398eb2a678e9c2bbec9100f49f784f60df6787966b912`
  - `src/tmt/runtime/w77_multihorizon_moe_rlvr.py`: `da48a241457e845e86b516b947f38a11073e381eaf490e50fa085529efc3ebd3`
  - `test/runtime/test_w77_multihorizon_moe_rlvr.py`: `8453dbc29a965ce36d45ba9803d8574f1a1af047d692797e683905094718f4f`
