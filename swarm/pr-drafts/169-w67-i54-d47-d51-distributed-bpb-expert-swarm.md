> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w67-i54-d47-d51-distributed-bpb-expert-swarm` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `03e8703ff84d618510d2737841d217be7cb46fad` *(1-file report-only child of freeze `f34c94fa45d7f100f718471203345e6139916523`, certified Showcase base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `6`-file Showcase diff; exact `1`-file added report diff vs freeze; `0`-byte diff on prereg/model/runtime/script/test vs freeze; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`9.4/10`, `0 Blocker / 0 Major / 2 Minor / 3 Info`)** (`VPS-AUDIT-CLAUDE-W67`, `mcp:launch:850844bbdcea4c13e5532ef6c441e31bbab33574e255b5bd37d52c9a647221bb`, `claudeAgent/claude-sonnet-5-5 medium`, live `--mode audit` `exit 0` reproducing payload SHA `2ddaad24...` byte-for-byte [max Student-t/Holm error `2.2204460492503131e-15`], independent pure-stdlib Python recomputation of all `31` comparisons across `48` cells [max p/Holm/t error `9.2e-16`], exact `controls.json` `a87fcd52...` [`18` controls `0.0` future-token influence, streaming/sequence/handoff parity], Day-1 `_terminate_pool`/lineage/CLI [`--mode audit --out ''` -> `SystemExit(2)`]/`type(verify_published) is bool`/`& 0o511 == 0o400` hygiene verified, `19 passed` under both `umask 0077` & `umask 0022`, `test/model/test_model.py::test_optimizer_traces_once 1 passed`, and **`4,779 passed, 0 failed, 0 skipped` in `1,246.04 s`** via `nice -n 15` natively on Linux VPS CPU [author suite: `4,779 passed, 0 skipped` in `1,077.56 s`])

# PR Title: `I#54 × D#47 × D#51`: Decentralized Heterogeneous GDN Expert Swarm with Verifier-Scored Rolling-BPB Weighting, Weak-Node Residual Specialist & Single-Node Fault Resilience vs Sequential Layer Chaining (`n = 8`)

## Summary & Held-Out Results (`(10009001..10009078)`, `n = 8`, `df = 7`, `1,252.02 s <= 2,400 s` [proj `1,382.57 s`], `W = 32`, `beta = 2.0`, `280` Updates on dev `8888001..8888023`)
Wave 67 (`feat/w67-i54-d47-d51-distributed-bpb-expert-swarm`) tests `opfromthestart` and `jrz97619761`'s `I#54` distributed peer-expert swarm proposal alongside `D#47`/`D#51` fault resilience across 6 strictly parameter-matched arms (**`12,304` parameters**, `35,840` training targets, `512` scoring targets across all 48 held-out cells) under Clean, Fault Mode A (inflated peer self-confidence / pipeline activation scale/zeroing), and Fault Mode B (delayed-onset peer/activation corruption):
1. **Verified Trimming Cuts Self-Report Fault A Penalty (`-2.946 BPB`, `p_holm = 3.37e-9`), While Uniform Swarm Leads Faulted Absolute BPB (`5.5751` / `4.8603`):** Under Fault A, verified rolling-BPB weighting reduced the fault-minus-clean penalty by **`2.946 BPB`** compared to `Self-reported BPB swarm` (`Holm p = 3.37e-9`). Under Fault B delayed-onset corruption, both BPB-weighted swarms started at mean faulty-peer weight `0.812` and halved it in **`7` tokens on average** across **`8/8`** seeds, whereas sequential `Pipeline GDN` suffered a **`+24.258 BPB`** penalty (`28.9263 BPB`). Between swarm aggregators, **`Uniform swarm`** achieved the lowest absolute BPB under both fault modes (`5.5751` Fault A, `4.8603` Fault B).
2. **Honest Mechanism Finding on `Verified trimmed swarm` (`6.4996` Clean BPB) & Residual LoRA Negative Result:** Independent cross-family code audit confirmed `verified_trimmed_swarm`'s higher clean BPB (`6.4996` vs `4.7133` `Uniform swarm`) is a genuine mechanism effect rather than an implementation bug: `RollingBPB.predict` drops both the highest and lowest peer log-probability across 4 regime-specialized experts before mixing the middle two, which systematically removes whichever specialist actually knows the current byte (`-1.786 BPB` clean cost vs uniform, `p_holm = 1.06e-5`). Furthermore, the weak-node residual LoRA specialist worsened routing BPB relative to its frozen base alone (`4.8173` vs `4.1830`, `+0.6343 BPB`, `Holm p = 0.00320`) and was inconclusive vs monolithic GDN (`5.0799`, `-0.2626 BPB`, `Holm p = 0.68243`).

### Held-Out Summary Table (`n = 8`, `df = 7`, `12,304` Params, Mean BPB across 8 Seeds, Lower Better; `p_holm` vs `Verified trimmed swarm`)
| Arm | Clean BPB (`p_holm`) | Fault A BPB (`p_holm`) | Fault B BPB (`p_holm`) |
|---|---:|---:|---:|
| `Monolithic GDN` | `4.6682` (`0.00176`) | `4.6682` (`0.00200`) | `4.6682` (`0.00134`) |
| `Pipeline GDN` | `4.6682` (`0.00176`) | `8.6544` (`0.02594`) | `28.9263` (`0.01315`) |
| `Uniform swarm` | `4.7133` (`1.06e-5`) | **`5.5751`** (`0.00365`) | **`4.8603`** (`2.88e-5`) |
| `Self-reported BPB swarm` | `4.8213` (`1.24e-5`) | `7.9590` (`0.000265`) | `5.0476` (`4.53e-5`) |
| **`Verified trimmed swarm`** | **`6.4996`** | **`6.6910`** | **`6.7101`** |
| `Base + residual LoRA` | `5.6326` (`0.10171`) | `5.6326` (`0.05076`) | `5.6326` (`0.03435`) |

### Weak-Node Residual Specialist Routing Comparison
| Comparison | Adapter BPB | Reference BPB | Adapter - Reference | `Holm p` |
|---|---:|---:|---:|---:|
| `Frozen base alone` | `4.8173` | **`4.1830`** | `+0.6343` | `0.00320` |
| `Monolithic GDN` | `4.8173` | `5.0799` | `-0.2626` | `0.68243` |

## Cross-Family Audit Verification & Notes (`APPROVED`, `9.4/10`, `0/0/2/3`)
- **Independent Verification (`VPS-AUDIT-CLAUDE-W67`):** `claudeAgent/claude-sonnet-5-5 medium` verified exact ancestry (`e58ef9e9 -> f34c94fa -> 03e8703f`), `0`-byte freeze diff across all 5 frozen files, author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, zero `Co-Authored-By` trailers or `.local` emails, BOM-free LF and mode `0600` (`& 0o511 == 0o400`) on all 6 files, `12,304` parameter parity across all 48 journal rows, `18` untrained controls with exact `0.0` future-token influence (`type == float`) and streaming/sequence/handoff parity, Day-1 `_terminate_pool` escalation / closure lineage / CLI (`--mode audit --out ''` -> `SystemExit(2)`) / `type(verify_published) is bool` hygiene, live `--mode audit` (`exit 0`, max error `2.2204460492503131e-15`), independent pure-stdlib recomputation of all `31` contrasts across `48` cells (max p/Holm/mean-diff/t error `9.2e-16`), `19 passed` under both `umask 0077` & `umask 0022`, `test_optimizer_traces_once 1 passed`, and **`4,779 passed, 0 failed, 0 skipped` in `1,246.04 s`** (`nice -n 15`) natively on Linux VPS CPU.
- **Non-Blocking Findings (`2` Minor / `3` Info, `0` Blocker / `0` Major):**
  1. `m1`: `(W=32, beta=2.0)` was tuned on the primary arm (`calibration.json` `PRIMARY`) and reused for `self_reported_bpb_swarm` (mild fairness caveat; `beta=2.0` sits at the bottom of the candidate grid `{2, 4, 8}`).
  2. `m2`: Trimming 1 highest + 1 lowest of 4 regime-specialized peers in `RollingBPB.predict` is structurally mismatched when domain specialists legitimately disagree, making the primary aggregator a narrow test of robust aggregation (disclosed in the report).
  3. `I1–I3`: Fault B recovery is identical between self-report and verified arms by construction because observed and honest distributions coincide under Fault B; verified trimming pays `-1.786 BPB` clean cost vs uniform mixing (`p_holm = 1.06e-5`); Fault A and Fault B severities differ across swarm vs pipeline interfaces by simulation design (all disclosed in the report).

## Verified LF SHA-256 Manifest (`03e8703ff84d618510d2737841d217be7cb46fad`)
- **Freeze Commit:** `f34c94fa45d7f100f718471203345e6139916523` (direct child of certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w67-distributed-bpb-expert-swarm*`, live `--mode audit` `exit 0`, stdlib max error `9.2e-16`):**
  - `journal.jsonl`: `c3b45d5773b3643a2d5c7bd44b7d6c66f405fe75e62e275f66ffc262c92264cf`
  - `payload.json`: `2ddaad24b580c14e16b28c743a317cac822be5c7cf4ca37320955d37ed1075dc`
  - `controls.json`: `a87fcd52d353fc47b2f294b91dc2bdc51434b8abf80f581d7f10e90bf06faa3e`
  - `calibration.json`: `5ae5d78eaadf2277ed3b144cbcacce9db8241c1c472f914af3af38013d09ba25`
- **Tracked HEAD Files (`03e8703ff84d618510d2737841d217be7cb46fad`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w67-i54-d47-d51-distributed-bpb-expert-swarm-prereg.md`: `e3f4caf533a3c66191e5cee6a816c3c03bdb0c1b3dbf35b910739f969a29657e`
  - `docs/w67-i54-d47-d51-distributed-bpb-expert-swarm.md`: `7bce29410ef5d69090a6366e22e9f5db6bf4a3039df2deff0ed2943004e488bb`
  - `scripts/run_w67_distributed_bpb_expert_swarm.py`: `a380707f010f089e1618e6c8f8398851df70cb8f63e5d3d6352a998983cecff8`
  - `src/tmt/model/w67_distributed_bpb_expert_swarm.py`: `71f3903571bca43374cd3d29c12c5739c9c2d71611f981f367a73322e6685206`
  - `src/tmt/runtime/w67_distributed_bpb_expert_swarm.py`: `726c1ae3e3ce8b1d564564b4b0562d81c3dc3c243154123b64c0b255d48d7d02`
  - `test/runtime/test_w67_distributed_bpb_expert_swarm.py`: `36454a93391eaef4b5649ad9c568941867265dedf4c00a8db07f0f56d9642e49`
