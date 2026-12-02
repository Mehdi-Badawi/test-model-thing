> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w29-i48-d52-content-addressed-kv-swa` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `3f988770403d08bf573ead82fb94fb9541da2b80` *(docs-only `+8/-5` M1/M2/L1–L3 closure over `31980a38aee794dae0ed74d20d2b41f1646c80ae` and freeze `ced434c91fbab879217247b1345f16ee3443c9de`; built without touching Wave 26 or Wave 28 files [`0B` diff vs `f8d34e12`]; preregistration `docs/w29-i48-d52-content-addressed-kv-swa-prereg.md` inside freeze; `git diff --binary ced434c91fbab879217247b1345f16ee3443c9de..HEAD -- src/ test/ scripts/ docs/w29-i48-d52-content-addressed-kv-swa-prereg.md` is `0` bytes; `0` `.local` emails across `origin/experiments..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Re-Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 4 Low`, `0` blockers)** (`VPS-REAUDIT-CODEX-W29-I48-D52-SALIENCE-KV-SWA`, `codex/gpt-6.2-sol`, **`254 passed, 0 failed, 0 skipped in 26.07s`** VPS Linux CPU with `PYTHONPATH=$PWD/src` & `/usr/bin/g++`; prior Codex audit `VPS-AUDIT-CODEX-W29-I48-D52-SALIENCE-KV-SWA` **`254 passed in 34.31s`**, independently verified `0.0` future-token causality, `7.75e-7` max step-vs-batch logit delta, `0.2374%` parameter spread, `8/8` LF freeze digests, and `77` recall contrast/chance rows; Claude author **`254 passed`** Host R WSL1 CPU)

# PR Title: `I#48` × `I#10` × `D#52`: Content-Addressed Salience-Gated KV Memory + Dense Causal SWA (`SalienceKVSWABlock`)

## Summary & Held-Out Results (`(27401, 27412, 27423, 27434, 27445)`, `wall = 2,824.6 s`, `workers = 3`, `4`-Choice Chance `25%`)
Wave 28 (`f8d34e12`, [PR Draft #112](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/112-w28-i48-beyond-window-landmark-swa.md)) established a beyond-window recall ceiling at `~50–54%` across fixed-lag dilated SWA arms while losing `-41.72 pp` in-window (`@16`) on `tmt0x3+dilated_swa`. Pairing **dense local causal SWA (`W = 24`)** with a **bounded causal write-gated KV memory bank (`M = 16` slots, `<= 40` keys per step, `O(T·(W + M))` attention)** (`SalienceKVSWABlock`) breaks the beyond-window wall on all preregistered clauses without in-window degradation:

| Arm (`dim = 48`, spread `0.24%`) | Params | `@16` | `@48` | `@80` | `@128` | `@51` | `@75` | `@99` | Beyond (`@48/80/128`) | Prose BPB | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0_multiscalex3+swa` | `42,545` | `53.12 ± 4.35%` | `52.66 ± 3.77%` | `51.88 ± 2.85%` | `50.94 ± 4.57%` | `50.94 ± 6.55%` | `55.16 ± 5.32%` | `52.81 ± 4.41%` | `51.82 ± 1.74%` | `0.485 ± 0.025` | `4,594 ± 138` | **`588 ± 11`** |
| `tmt0_multiscalex3+dilated_swa` | `42,545` | `53.75 ± 2.24%` | `49.22 ± 4.06%` | `51.72 ± 2.43%` | `57.19 ± 9.61%` | `57.34 ± 6.73%` | `59.53 ± 2.02%` | `50.78 ± 5.41%` | `52.71 ± 3.02%` | `0.435 ± 0.022` | **`5,232 ± 127`** | `465 ± 41` |
| `tmt0_multiscalex3+swa+stride_kv` | `42,609` | `66.72 ± 16.24%` | `51.56 ± 4.38%` | `51.72 ± 2.43%` | `54.06 ± 3.80%` | `51.41 ± 4.73%` | `56.72 ± 2.68%` | `55.31 ± 4.80%` | `52.45 ± 2.34%` | `0.412 ± 0.040` | `4,572 ± 71` | `413 ± 12` |
| **`tmt0_multiscalex3+swa+salience_kv`** | `42,646` | **`100.00 ± 0.00%`** | **`99.84 ± 0.35%`** | **`99.69 ± 0.70%`** | **`99.53 ± 0.70%`** | **`100.00 ± 0.00%`** | **`99.53 ± 1.05%`** | **`99.69 ± 0.43%`** | **`99.69 ± 0.56%`** | `0.454 ± 0.019` | `4,497 ± 125` | `351 ± 16` |
| `tmt0x3+swa+salience_kv` | `42,646` | **`100.00 ± 0.00%`** | `98.91 ± 2.45%` | `97.03 ± 6.64%` | `95.47 ± 8.44%` | `98.91 ± 2.45%` | `96.72 ± 6.50%` | `96.09 ± 7.89%` | `97.14 ± 5.83%` | **`0.407 ± 0.042`** | `4,291 ± 33` | `326 ± 15` |

### Key Verified Findings (`df = 4`, `m = 7` Holm)
- **Beyond-Window Wall Broken (`PASS` All Preregistered Clauses):** `tmt0_multiscalex3+swa+salience_kv` achieves **`99.69%` (`99.7%`)** beyond-window recall (`+47.86 pp` vs dense SWA `p_holm < 0.00001`; `+47.24 pp` vs stride control `p_holm = 0.00001`; `+46.98 pp` vs dilated SWA `p_holm = 0.00002`, `5/0/0` seeds) and `99.74%` off-lattice (`@51/75/99`). Narrow `tmt0x3+swa+salience_kv` reaches **`97.14%` (`97.1%`)** (`+45.31 pp` vs dense SWA `p_holm = 0.00049`; `+44.69 pp` vs stride `p_holm = 0.00049`).
- **Zero In-Window Penalty:** Both salience arms score **`100.00 ± 0.00%`** at `@16` (`+46.25 pp` vs dilated SWA, `p_holm < 0.00001`).
- **Prose BPB & Speed Tradeoffs:** `tmt0_multiscalex3+swa+salience_kv` improves prose BPB vs dense SWA (`0.454` vs `0.485`, `-0.031`, `p_holm = 0.011`; `+0.020` vs dilated SWA `p_holm = 0.040`). Training throughput is `-2%` (multiscale, n.s.) and `-6.6%` (`p_holm = 0.02197`, narrow); streaming step-by-step eval slows `-40%` (`-237.0 tok/s`, `p_holm < 0.00001`) and `-45%` (`-262.6 tok/s`, `p_holm = 0.00011`) because step mode maintains the bank token-by-token.
- **Explicit Caveats:** Near-ceiling synthetic 4-binding task (`M = 16` slots) with one weaker narrow seed (`27412`: `94.53 / 85.16 / 80.47%` at `@48/80/128`); `stride_kv` (`j % 8 == 0`) hits `0.0%` queried value positions because all `4,480` queried positions lie at `{1, 4, 7, 10}` while reads remain query-key dot-product scored; dev-only `salience` vs `slot` selection (`96.7%` vs `91.6%` on `(11, 22, 33)` with `11` seen early); discrete top-`M` selection coupling; beyond-window direct `bank hit` `84.7–93.6%` (`0.0%` `@16`).

## Non-Blocking Audit Disclosures (`0/0/0/4` Low in Final Re-Audit)
1. **`L1` (`M1` precision):** `stride_kv` and `salience_kv` both use query–key dot products on reads, while the learned arm also adds a salience gate to its read logits; scope the comparison to learned salience-gated writes/reads vs the misaligned stride-8 write lattice rather than strictly isolated write selection.
2. **`L2` (`Holm-Adjusted CI` note):** Remove `"or the reverse"` when explaining why rank-specific Bonferroni-step intervals differ from `p_holm`, and note rounded/thresholded table formatting separately from underlying adjusted p-values (`p_holm` and `Sig` are exact).
3. **`L3` (`bank hit` qualification):** Qualify `85–94%` (`84.7–93.6%`) direct `bank hit` as beyond-window (`@16` is `0.0%` for all bank arms because in-window queries use the dense local window).
4. **`L4` (`O_EXCL` vs cohort guard):** The disjoint held-out cohort guard applies to every held-out `run_benchmark` call (including direct API callers), whereas the atomic `O_EXCL` single-attempt file lock is path-scoped per resolved lock path.
*(Gitignored raw held-out JSON SHA-256: `a2d447af593cd3a42fe5ac5212424aa832ae40695c08811fb414b1ac07f84580` on Host R.)*

## LF-Normalized SHA-256 Digest Manifest (`ced434c91fbab879217247b1345f16ee3443c9de`, `8/8` Verified)
- `src/tmt/model/salience_kv.py`: `76972bec813554b40bbdef390ebe30936ad5af9bcb4ea8e632af55a7c891771f`
- `src/tmt/runtime/w29_kv_swa_benchmark.py`: `8d12a57e82ac7b01db58c4d83ef906e63c54c4adf3a91e7da251fb6300ef6934`
- `test/model/test_salience_kv.py`: `1f9b6a7721305d9c2537c32e8b1d630e5ed9074f9009405d05c2061f7b72a60b`
- `test/runtime/test_w29_kv_swa_benchmark.py`: `6a3f90527f9613a3c042ef0ea64a158c8efb952edf699ec64680202731a56f98`
- `scripts/w29_kv_swa_run.py`: `129c4e29437c5fe6c821d7e2faa63318e08f7af8cab7e47638ded3d7f00aad20`
- `scripts/w29_digests.sh`: `f18e79c042e90b03b2aa5e0cc71f06849f4b24341a4a8b485ea317e9604d0509`
- `scripts/w29_report.py`: `c604df6e7e179fb5888c4c3fb821ab2b174546baffe175e4dd75fdd0253146b2`
- `docs/w29-i48-d52-content-addressed-kv-swa-prereg.md`: `6a21e17aff52d920b0244012b248a0f372ae4ef9807ab7572ea64a0c60d023a3`
