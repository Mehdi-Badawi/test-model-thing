> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w76-d51-d56-factorial-cell-x-adapter` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `7c032e5142a0f15ae069ddb4e0cdb83762ecb94a` *(1-file report-only child directly over immutable freeze `99fa6af4a34f5e0380621ceaa4fbb91792940b50`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 2 Minor / 2 Info`)** (`VPS-AUDIT-CODEX-W76`, `mcp:559dd59c-37e0-46c8-9597-f433f2d66ff9`, `codex/gpt-6.2-sol medium serviceTier=default`, **`4,778 passed, 0 failed, 0 skipped` in `23m 33s`** under `nice -n 15`; pure-stdlib 48-contrast replay max error `4.121147867408581e-13`; live portable `--mode audit` `exit 0` `4.1289194285809572e-13`; `--mode audit --out ''` `exit 2`; `18/18` live suffix controls exact `0.0`; `18/18` W76 pytest under `umask 0077` & `0022`; `test_optimizer_traces_once` passed)

# PR Title: `D#51 × D#56`: `2 × 3` Factorial Disentangling Cell (`GDN` vs `minGRU`) × Interface Adapter in Unequal `1,2,3,6` DiffusionBlocks (`n = 8`)

## Summary & Honest Held-Out Results (`(10018001..10018078)`, `n = 8`, `df = 7`, `970.15 s <= 2,400 s`, `49,889–49,925` Params)
Wave 76 (`feat/w76-d51-d56-factorial-cell-x-adapter`) tests the `2 × 3` crossed design `{gdn, mingru} × {vanilla_1236, causal_bridge, hnet_sym}` in 12-layer unequal `1,2,3,6` DiffusionBlocks (`d = 24`, `49,889–49,925` params, `0.072%` spread) on the training-only `V = 1,025` BPE prose pipeline (`354.3 s` dev calibration, `944.91 s` projected, `18/18` suffix controls exact `0.0`, `48/48` held-out cells in `970.15 s`):

| Arm | Mean FFN Width | Prose BPB (Stitched) | Stitched MSE | Blockwise MSE | Boundary MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gdn_vanilla_1236` | `24.00` | `3.6002` | `0.1665` | `0.0278` | `0.0540` |
| `gdn_causal_bridge` | `22.92` | `3.5819` | `0.1522` | `0.0240` | `0.0526` |
| `gdn_hnet_sym` | `23.50` | `3.6429` | `0.6244` | `0.0593` | `0.1931` |
| `mingru_vanilla_1236` | `12.50` | `3.4659` | `0.1602` | `0.0395` | `0.0660` |
| `mingru_causal_bridge` | `11.50` | `3.4811` | `0.1502` | `0.0349` | `0.0623` |
| `mingru_hnet_sym` | `12.00` | `3.4793` | `0.2103` | `0.0429` | `0.0817` |

| Holm-Significant Registered Contrast (`12` Contrasts / Endpoint) | Mean Difference | Holm p |
| --- | ---: | ---: |
| Prose BPB, `minGRU` minus `GDN` (Cell main effect) | `-0.13293459` | `0.00068819716` |
| Blockwise MSE, `mingru_causal_bridge` minus `mingru_hnet_sym` | `-0.00804767` | `0.01433952` |
| Boundary MSE, `mingru_causal_bridge` minus `mingru_hnet_sym` | `-0.01939604` | `0.01074722` |
| Boundary MSE, `mingru_hnet_sym` minus `mingru_vanilla_1236` | `+0.01569470` | `0.04842015` |

1. **Cell Effect Dominates Prose BPB (`-0.13293 BPB` Stitched / `-0.13075 BPB` Clean, `Holm p = 0.000688`):** `minGRU` minus `GDN` is the sole Holm-significant prose BPB effect; all adapter main effects and cell × adapter interactions were null on prose BPB. All `6/6` arm means and `46/48` held-out cells cleared the held-out BPE bigram (`3.6820`; both misses were in `gdn_hnet_sym`).
2. **Interface Adapters Act on Internal Consistency, Not Prose BPB:** `mingru_causal_bridge` beat `mingru_hnet_sym` on blockwise (`-0.008048`, `Holm p = 0.0143`) and boundary (`-0.019396`, `Holm p = 0.0107`) MSE, while stitched MSE bridge vs H-Net was NS (`Holm p = 0.05168`).
3. **Disclosed Parameter-Matched FFN Reallocation Scope:** Matching total parameters gave `minGRU` roughly half the FFN inner width (`11.50–12.50` vs `22.92–24.00`) and reduced FFN width on adapter arms, so both cell and adapter contrasts reflect those parameter-matched configurations (directly isolated in **Wave 80** iso-FFN follow-up).

## Audit Findings (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m2 / I2`)
- **Non-Blocking Findings (`VPS-AUDIT-CODEX-W76`):**
  - `m1`: Prereg names `stitched_mse`, `blockwise_mse`, and `boundary_mse` without detailing exact stage-masking/averaging formulas (`stitched`/`blockwise` over 4 stages; `boundary` over 3 internal stage outputs including stage 0 zero-by-construction — resolved explicitly in **Wave 80**).
  - `m2`: Report cites `1,500 s` when describing the rejected 240-update trial while prereg & gate specify `1,600 s` (registered `944.91 s` projection clears both).
  - `I1`: Corpus scope — eight paired seeds quantify run variability on the fixed two held-out source documents.
  - `I2`: Inherited base text hygiene — `8` pre-base files lack a trailing newline (`6/6` Wave 76 files end with LF, `0` BOM, `0` CR).

## Verified LF SHA-256 Manifest (`7c032e5142a0f15ae069ddb4e0cdb83762ecb94a`)
- **Freeze Commit:** `99fa6af4a34f5e0380621ceaa4fbb91792940b50` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w76-factorial-cell-x-adapter/*`, `0700` dir, `0600` files, `--mode audit` `exit 0` `max_error = 4.1289194285809572e-13`):**
  - `calibration.json`: `5147f5d47b3155acaaad5388488355d48f68a6f4ef3b2fdb2de5a5c650fda648`
  - `controls.json`: `d775618131dedbc7c0b02f5d2b73bed3b5b147033dd7a2ffb5eb78b65d45ed18`
  - `journal.jsonl`: `14bc823392d4c60415b3922d8c666b930ab1e5a9dfd5868af2de67cdac73f523`
  - `payload.json`: `c98af1fc184bf7c643437e42d48c2d3a3d8a9e14dd63c93eecbfa1d69102974c`
- **Tracked HEAD Files (`7c032e5142a0f15ae069ddb4e0cdb83762ecb94a`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w76-d51-d56-factorial-cell-x-adapter-prereg.md`: `89d02c151b2456f19dc75cb8000bab33edd74ea7fda989adbd3fd67140fe270d`
  - `docs/w76-d51-d56-factorial-cell-x-adapter.md`: `eb08f85b37797b60e47ae3070803d6e8beba834d74230142ec7a1f45cc514a82`
  - `scripts/run_w76_factorial_cell_x_adapter.py`: `5a2e4ab1eeaa70335f5a5ef641ebf901d7ec75eb7eb37bf7c173285236efb594`
  - `src/tmt/model/w76_factorial_cell_x_adapter.py`: `a309e888a1646e8310d9280910f86171b219f474748194f0b4d46ee671a0bef7`
  - `src/tmt/runtime/w76_factorial_cell_x_adapter.py`: `44796881284a070e55554e674451091130dd0d3f0095eac2ed8c58bf5b9608c7`
  - `test/runtime/test_w76_factorial_cell_x_adapter.py`: `06a2f0f08af83b70c57f46bd6ad71090aacae69569525a1479705f6d564182b0`
