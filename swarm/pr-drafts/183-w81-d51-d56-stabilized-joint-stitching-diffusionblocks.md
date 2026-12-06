> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w81-d51-d56-stabilized-joint-stitching-diffusionblocks` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `69a0d6fcdfa412d755946f4e9b95220d73c205f3` *(1-file report-only child directly over immutable freeze `d54b2831e483156d411ef49e42ba7e8dbb5444ae`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions `8902001..8902023` & `10023001..10023078`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9.0/10`, `0 Blocker / 0 Major / 3 Minor / 4 Info`)** (`VPS-AUDIT-CLAUDE-W81`, `mcp:d4b112e0-44c7-4f1f-aad0-be7a4eb6e2ad`, `claudeAgent/claude-sonnet-5-5 medium`, **`4,788 passed, 0 failed, 0 skipped` in `22 min 51 s`** under `nice -n 15`; `28/28` W81 pytest under BOTH `umask 0077` & `0022`; `test_optimizer_traces_once` `1 passed`; live `--mode audit` on `audit/w81-69a0d6fc` `exit 0` `max_error = 1.7591e-13`; `--mode report` byte-identical; `--mode audit --out ''` `exit 2`; pure-stdlib replay `max_error = 1.75e-13`)

# PR Title: `D#51 × D#56`: Stabilized Joint-Stitching Causal Bridge in Strict Iso-FFN (`ffn = 20`) Unequal `1,2,3,6` 12L DiffusionBlocks (`n = 8`)

## Summary & Held-Out Results (`10023001..10023078`, `n = 8`, `df = 7`, `1,071.07 s <= 2,400 s`)
Wave 81 (`feat/w81-d51-d56-stabilized-joint-stitching-diffusionblocks`) canonically replaces diagnostic Wave 80 (`7445dd9d`), adding RMS-normalized capped Huber alignment (`cap = 4`, stopped RMS floor `1`, term range `[0, 3.5]`) and global gradient clipping across `48` held-out cells (`18/18` suffix controls exact `0.0`, `1,071.07 s <= 2,400 s`, canonical `payload.json` published, `d = 24`, `12` layers in `1,2,3,6` blocks, strict `ffn_inner = 20` across all 12 layers and 6 arms):

| Arm | `ffn_inner` | Parameters | Stitched BPB | Clean BPB | Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gdn_vanilla_1236` | `20` | `47,609` | `3.68316` | `3.67174` | `+0.01142` |
| `gdn_bridge_detached` | `20` | `48,221` | `3.68012` | `3.67174` | `+0.00838` |
| `gdn_bridge_joint_stabilized` | `20` | `48,221` | `3.66709` | `3.66977` | `-0.00267` |
| `mingru_vanilla_1236` | `20` | `54,209` | `3.60668` | `3.57437` | `+0.03231` |
| `mingru_bridge_detached` | `20` | `54,821` | `3.60462` | `3.57437` | `+0.03025` |
| `mingru_bridge_joint_stabilized` | `20` | `54,821` | `3.59563` | `3.56786` | `+0.02776` |

| Paired Contrast | Δ Stitched BPB | Holm p | Δ Gap | Holm p |
| --- | ---: | ---: | ---: | ---: |
| `minGRU - GDN` | `-0.07448` | `0.00084` | `+0.02439` | `0.07211` |
| `Detached - vanilla` | `-0.00255` | `0.81612` | `-0.00255` | `1.00000` |
| `Joint - vanilla` | `-0.01356` | `0.09012` | `-0.00932` | `1.00000` |
| `Joint - detached` | `-0.01101` | `0.14709` | `-0.00677` | `1.00000` |
| `Cell × detached vs vanilla` | `+0.00098` | `0.81612` | `+0.00098` | `1.00000` |
| `Cell × joint vs vanilla` | `+0.00502` | `0.45401` | `+0.00955` | `1.00000` |
| `GDN joint - detached` | `-0.01303` | `0.12701` | `-0.01106` | `1.00000` |
| `minGRU joint - detached` | `-0.00900` | `0.28587` | `-0.00249` | `1.00000` |

1. **`minGRU - GDN` Advantage Confirmed Under Strict Iso-FFN (`-0.07448 BPB`, `Holm p = 0.00084`):** With `ffn_inner = 20` held invariant across both cells and matched clean-path trunk initialization per cell/seed (`detached - vanilla` clean BPB exact `0` across all 16 pairs), `minGRU` outperformed `GDN` cleanly by `-0.07448` stitched BPB (`Holm p = 0.00084`).
2. **Honest Non-Replication Scope & Bounded MSE (`m1–m3`):** Although every joint contrast moved in the expected negative direction (`Joint - vanilla = -0.01356 Holm p = 0.09012`, `Joint - detached = -0.01101 Holm p = 0.14709`, `minGRU joint - detached = -0.00900 Holm p = 0.28587`, gap `Holm p = 1.0`), **none of the joint stitching effects reached Holm significance** — Wave 81 did NOT replicate Wave 80's diagnostic `p = 0.0373` `minGRU` joint-vs-detached significance, and part of the directional joint gain coincides with clean-path movement (`-0.00424` overall / `-0.0065` `minGRU`). Every arm stayed well below the `100.0` ceiling (`GDN joint` max per-token stage MSE `0.73656`, global max `2.07810` from `gdn_vanilla_1236`), certifying run completion rather than proving stabilization necessity without an unstabilized-joint control.

## Audit Findings (`PASS WITH FINDINGS`, `9.0/10`, `B0 / M0 / m3 / I4`)
- **Non-Blocking Minors (`m1–m3`) & Info Notes (`I1–I4`) (`VPS-AUDIT-CLAUDE-W81`):**
  - `m1`: Explicit non-replication verdict needed in prose for directional joint-vs-vanilla (`p = 0.090` / `0.0606` / `0.184`) and gap (`p = 1`) contrasts.
  - `m2`: `100.0` MSE threshold (~48× observed `2.07810` global max) is not a controlled proof that stabilization caused boundedness without an unstabilized-joint arm.
  - `m3`: Prose should explicitly separate clean-path improvement (`-0.0042` overall / `-0.0065` `minGRU`) from pure stitched-trajectory gain.
  - `I1–I4`: Seed reversals (`10023001` in both cells; `10023034`/`10023045` in `minGRU` by `0.0007 BPB`) consistent with null; `independent_error` calls shared `student_t_tail` (confirmed independently in stdlib replay); `0o511` check omits owner write bit; `signal.alarm(2400)` sits past external `2,396 s` termination (`4 s` actual control duration).

## Verified LF SHA-256 Manifest (`69a0d6fcdfa412d755946f4e9b95220d73c205f3`)
- **Freeze Commit:** `d54b2831e483156d411ef49e42ba7e8dbb5444ae` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w81-stabilized-joint-stitching/*`, `0700` dir, `0600` files, `--mode audit` `exit 0` `max_error = 1.7591e-13`):**
  - `/var/tmp/tmt-w81-stabilized-joint-stitching/calibration.json`: `de9c5d2eea76c7bff61f5fefbdf787eecf3ea6be1c79444bf36f4dd4265a2019`
  - `/var/tmp/tmt-w81-stabilized-joint-stitching/controls.json`: `8d8164702b616ed12d2769372c9e520eb223a3a4da5607fec3e7ca6767bdafc3`
  - `/var/tmp/tmt-w81-stabilized-joint-stitching/journal.jsonl`: `ee1d51861e0f3dd5b6e9e8d4acb560644f7d7309ac1910849c8b0450325d26ed`
  - `/var/tmp/tmt-w81-stabilized-joint-stitching/payload.json`: `9eb65a42e5901c83851e0f18203f6b255b1116ffccf00f096e392765173427e8`
- **Tracked HEAD Files (`69a0d6fcdfa412d755946f4e9b95220d73c205f3`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w81-d51-d56-stabilized-joint-stitching-diffusionblocks-prereg.md`: `af84e729571c5e236bcc77ba956dbd32730ed574b24f21548aa85e603b423062`
  - `docs/w81-d51-d56-stabilized-joint-stitching-diffusionblocks.md`: `10df718948458d4af238e7e67664f9a06eae4fe4622c9592c1daf30e8e64afbc`
  - `scripts/run_w81_stabilized_joint_stitching.py`: `b68430c16254fb305de58ef4ba2ed32833b3c0e778a29d5119ceda3143522a2e`
  - `src/tmt/model/w81_stabilized_joint_stitching.py`: `10d001dadc837a8d42000f52040687e28e8a987e5d6642f34a25e2ce863a183a`
  - `src/tmt/runtime/w81_stabilized_joint_stitching.py`: `2b45c79e2c1b0c171a468c5be81fa87bf03df135b28e734c22b2c8c381a2d94f`
  - `test/runtime/test_w81_stabilized_joint_stitching.py`: `3f9b7d519eaee469a8f0b98f123fb0a58274a4d248a91da9b8282e660ab77d6d`
