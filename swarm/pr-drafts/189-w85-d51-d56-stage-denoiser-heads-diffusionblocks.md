> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w85-d51-d56-stage-denoiser-heads-diffusionblocks` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `146af3e02ed805546df9006f27e8d9b17c21651f` *(1-file report-only child directly over immutable 5-file freeze `ff7034082cbd9514a2430dc8fc313b2a3201fca4`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions on `e58ef9e9` and `44` distinct low-64 stream IDs / MLX keys across dev `8906001,8906012,8906023`, held-out `10027001..10027078`, & controls)*
> - **Experiment Worker (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`):**
>   `[VPS-W85-CLAUDE-D51-D56-STAGE-DENOISER-HEADS-DIFFUSIONBLOCKS: Wave 85 D#51 x D#56 Per-Stage vs Shared Denoiser Heads & Unstabilized-Joint Control in Strict Iso-FFN (ffn=20) 1,2,3,6 DiffusionBlocks Closing W81 m1-m3 (n=8, 10027001..10027078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:eb195c66-1704-4b15-913b-c138b98a3574)`
> - **Independent Cross-Family Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-07T13:56:18Z`):**
>   `[VPS-AUDIT-CODEX-W85: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 85 D#51 x D#56 Per-Stage vs Shared Denoiser Heads (146af3e, freeze ff70340, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:936ef926-c7a7-4908-96b7-df140abaa6c4)`
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`8.5/10` — `0 Blocker / 0 Major / 4 Minor / 0 Info`, `4,797 passed, 0 failed, 0 skipped` in `1,238.07 s` — PR Draft `#189` UNBLOCKED)**

# PR Title: `D#51 × D#56`: Per-Stage vs Shared Denoiser Heads & Unstabilized-Joint Control in Strict Iso-FFN (`ffn=20`) `1,2,3,6` DiffusionBlocks Closing W81 `m1–m3` (`n = 8`)

## 1. Summary & Held-Out Results (`10027001..10027078`, `n = 8`, `df = 7`, `1,137.85 s <= 2,400 s`)

Closing Wave 81 minor findings `m1–m3` (`69a0d6fc` / PR Draft `#183`: explicit non-replication verdict on `H4`, direct unstabilized-joint control, and `Δ stitched = Δ clean + Δ gap` BPB decomposition) in strict iso-FFN (`ffn=20`) `1,2,3,6` DiffusionBlocks across `gdn` and `mingru` (`2×3` factorial, `48/48` held-out cells `ok` in `1,137.85 s` vs `1,128.88 s` dev projection, `0` divergent cells, `0` high-MSE flags, `0` nonfinite evaluations, warmup+cosine optimizer LR verified at all `4,608/4,608` updates with max LR error `2.70318e-10`):

### A. 6-Arm Parameter, MACs & Held-Out Mean Metrics (`n = 8` Paired Seeds `10027001..10027078`)

| Backbone | Denoiser Head / Regime | Stored / Active Params | Deployed MACs / Token | Stitched BPB | Clean BPB | Gap (`Stitched − Clean`) |
|---|---|---:|---:|---:|---:|---:|
| `gdn` | `shared_unstabilized_joint` | `47,609` | `79,176` | `3.6852` | `3.6878` | `-0.0026` |
| `gdn` | `shared_huber_joint` | `47,609` | `79,176` | `3.6885` | `3.6881` | `+0.0003` |
| `gdn` | `per_stage_huber_joint` | `53,729` | `79,176` | `3.6849` | `3.6900` | `-0.0051` |
| `mingru` | `shared_unstabilized_joint` | `54,209` | `78,456` | `3.5779` | `3.5660` | `+0.0119` |
| `mingru` | `shared_huber_joint` | `54,209` | `78,456` | `3.6063` | `3.5792` | `+0.0271` |
| `mingru` | `per_stage_huber_joint` | `60,329` | `78,456` | `3.5999` | `3.5800` | `+0.0199` |

*(Capacity note disclosed in report & verified in audit: Stage 0 keeps the base head while Stages 1–3 add 3 incoming boundary heads (`+6,120` parameters: `47,609 -> 53,729` for GDN and `54,209 -> 60,329` for minGRU); deployed per-token analytical MACs remain identical within each backbone.)*

### B. Preregistered Primary Hypotheses (`df = 7`, Full `60`-Test Holm Step-Down Family)

| Hypothesis | Contrast | Mean Paired Effect | Holm `p` | Verdict |
|---|---|---:|---:|---|
| **`H1` (`Shared Huber stitched MSE`)** | Shared Huber minus unstabilized joint MSE | `+0.226424471758630` | `0.000346257705075769` | **Contradicted** *(opposite of registered direction)* |
| **`H2` (`Shared Huber stitched BPB`)** | Shared Huber minus unstabilized stitched BPB | `+0.015789310801389` | `0.0156056185706861` | **Contradicted** *(minGRU simple contrast `+0.0283`, Holm `p = 0.0065`)* |
| **`H3` (`Per-stage stitching gap`)** | Per-stage minus shared Huber (`Stitched − Clean`) | `-0.006293076320587` | `0.00766328145086539` | **Supported** *(clean BPB `+0.0013222481`, Holm `p = 0.55`)* |
| **`H4` (`Per-stage stitched BPB`)** | Per-stage minus shared Huber stitched BPB | `-0.004970828222800` | `0.132842457038198` | **Non-replication** *(no directional claim)* |

1. **Unstabilized Control (`H1`/`H2`):** In this calibrated strict `ffn=20` regime (`0` divergent cells and `0` high-MSE flags in dev or held-out), stabilization had no instability to rescue, and adding the shared Huber stitching objective worsened both stitched MSE (`+0.226`, Holm `p = 0.00035`) and stitched BPB (`+0.0158`, Holm `p = 0.0156`, led by `mingru +0.0283`, Holm `p = 0.0065`).
2. **Per-Stage Boundary Heads (`H3`/`H4`):** Giving Stages 1–3 separate boundary heads (`+6,120` parameters) reduced the stitched-minus-clean gap by `-0.00629` BPB (`Holm p = 0.0077`) relative to shared Huber (`H3`), while clean BPB drifted slightly higher (`+0.00132`, Holm `p = 0.55`), leaving net stitched BPB unchanged after Holm correction (`-0.00497`, Holm `p = 0.133`, explicit `H4` non-replication). All `12` BPB contrasts report `Δ stitched = Δ clean + Δ gap` with identity residuals `<= 6.245e-17`.

---

## 2. Cross-Family Audit Checks & Findings (`PASS WITH FINDINGS`, `8.5/10`, `B0 / M0 / m4 / I0`)

- **Verified Checks (`VPS-AUDIT-CODEX-W85`):**
  - Freeze lineage `e58ef9e9 -> ff703408 -> 146af3e0`: `1` report file added (`+226` lines), `0 B` diff across all `5` frozen files, `0` BOM/CRLF/`.local`/co-author across all `6` changed files, `0` tracked base seed collisions, `44` distinct low-64 stream IDs and MLX keys.
  - Design, data split & controls: BPE fit on `24,048` training bytes (`0` exact sentence overlaps in emitted splits), all `18/18` post-freeze controls matched calibration with `0.0` future-token influence, `4,608/4,608` optimizer step LR values verified (`max err = 2.70318e-10`), Wave 81 `m1–m3` cleanly closed, divergence-recording & reduced-pair code paths covered by synthetic unit tests.
  - `/var/tmp/tmt-w85-stage-denoiser-heads` (`0700` dir, `0600` files): all `11/11` `SHA256SUMS` entries matched on disk (`SHA256SUMS` SHA-256 `a80c5dad83dd98edc348da9eafd7e33d7afd81aacdf8372a37534388dcbe92ee`, `payload.json` `c1a4dac67811d2d6cf2e27354caa6fa6628ded96a6aed78c9e0a51672f4b9a94`).
  - Independent pure-stdlib replay matched all `48` cells and all `60` paired tests (`df=7`) to `max abs diff = 5.70765656959793e-13` (max decomposition residual `6.2450045135165055e-17`); live & detached CLI `--mode audit` both exited `0` (`5.7354121452135587e-13`).
  - `--out ''` & `--out /tmp` both exited `2`; focused tests + `test_optimizer_traces_once` passed `38/38` under both `umask 0077` & `umask 0022`; full Linux CPU suite passed **`4,797 passed, 0 failed, 0 skipped` in `1,238.07 s`** (`nice -n 15`, 1-thread BLAS, isolated PEP 420 Python 3.12.3).
- **Disclosed Non-Blocking Minor Findings (`0 Blocker / 0 Major / 4 Minor / 0 Info`):**
  - `m1`: Preregistered `max_stage_mse` formula (`docs/w85-...-prereg.md:45`) divides twice by target count while implementation (`src/tmt/runtime/w85_stage_denoiser_heads.py:544`) divides once (observed max `1.5276` vs `0.001038`; constant denominator across all `48` cells leaves all paired tests & Holm decisions invariant).
  - `m2`: Report (`docs/w85-...md:67`, referencing `src/tmt/model/w43_gdn_kv_prose.py:48`) describes the `3 × 24 = 72` scan MACs convention as exact execution, whereas the recursive scan issues `67` matrix products at length `24` (identical across head layouts).
  - `m3`: `"Pure stitched-trajectory effect"` (`docs/w85-...md:147`) overstates the decomposition because clean BPB rose slightly (`+0.0013222481`, `p = 0.55`) while the gap shrank (`-0.0062930763`); the supported conclusion is a smaller stitched-minus-clean gap for the `+6,120`-parameter per-stage layout.
  - `m4`: On synthetic divergence tests, partial rows still record full budget `train_tokens = 36,864` (`src/tmt/runtime/w85_stage_denoiser_heads.py:639,1056`); inapplicable to the published sweep (`0` divergent cells, all `4,608` updates completed).

---

## 3. Verified 11-Entry SHA-256 Manifest (`0` BOM, `0` CRLF)

Manifest file `/var/tmp/tmt-w85-stage-denoiser-heads/SHA256SUMS` SHA-256: `a80c5dad83dd98edc348da9eafd7e33d7afd81aacdf8372a37534388dcbe92ee` (`0700` dir, `0600` files; source/report hashes match HEAD `146af3e02ed805546df9006f27e8d9b17c21651f` bytes verbatim):

```text
2cdea515d3c8c4216ddf41bcb74cbd50018a14a9fd00e5e73fc6b5a90d9efaa3  docs/w85-d51-d56-stage-denoiser-heads-diffusionblocks-prereg.md
aa3b652397f6060f73e639b05b51983802684415ecadc3d3de2756ff060cd5d0  docs/w85-d51-d56-stage-denoiser-heads-diffusionblocks.md
29a93bf95abaee8050423c23f7d55373f4d0678b25fb86f29bc6915a664292fa  scripts/run_w85_stage_denoiser_heads.py
afddf461aac853017746b0c85b2801331361086daa116f47be9340a751ddc5fe  src/tmt/model/w85_stage_denoiser_heads.py
776725454b19152a74ecd24321446305bbdeed29e375da7c703c460247e024a7  src/tmt/runtime/w85_stage_denoiser_heads.py
ffcf91532dc730e7566c2b75219eee02a9e8749169b9bb3b059378973a059eaf  test/runtime/test_w85_stage_denoiser_heads.py
3146567982e824b606c9c275bf657c6336265ce9df8ffd128a0eb033ff976be6  /var/tmp/tmt-w85-stage-denoiser-heads/calibration.json
99869e3a8d67e5bdd0f78002e76e2c2dd16e05677a3b9352a0f243c45267b68e  /var/tmp/tmt-w85-stage-denoiser-heads/controls.json
c7e199c0f53e7461a03315bae051f3d400513bef91a96078aeac7719d4c5945d  /var/tmp/tmt-w85-stage-denoiser-heads/held-out.lock
c5f5088d350eb7d8f151735d34f13ceddbadda1003ca54d89aabc5df145045ac  /var/tmp/tmt-w85-stage-denoiser-heads/journal.jsonl
c1a4dac67811d2d6cf2e27354caa6fa6628ded96a6aed78c9e0a51672f4b9a94  /var/tmp/tmt-w85-stage-denoiser-heads/payload.json
```
