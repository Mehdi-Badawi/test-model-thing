# Wave 27 / Partner D#47: Deterministic Integer DiLoCo and Byzantine Screens

**Follow-up (`R-W27-GROK-D47-DETERMINISTIC-INT-BYZANTINE`):** Test `doctor112-1` (`2026-12-02T06:38Z`) and `7Sovaren` (`2026-12-02T12:05Z`) on a 4-peer DiLoCo benchmark built on `origin/feat/w26-d51-diffusion-blocks-recurrent`.

**Freeze commit:** `dcb509c23d33140ce44fd72e3873a66ebc11fb3c` (`dcb509c`)  
**Held-out lock:** `runs/held_out_w27_d47_det_byz.lock` (`O_EXCL`, single attempt)  
**Parameter parity:** `42,257` (`tmt0`) and `42,511` (`gdn`), spread `0.601%` (`<= 3%`)

`doctor112-1` asked for fixed-scale integer rounding plus an index-derived PRNG, so honest heterogeneous GPUs match within a strict tolerance and thread order cannot move a tie. `7Sovaren` warned that an execution receipt which does not bind the gradient lets an attacker present a valid proof and still submit a poisoned delta.

---

## Executive Summary

On a 4-peer DiLoCo benchmark (`H=6` inner AdamW steps, `24` updates, matched `tmt0` and `gdn` stacks), held-out seeds `(26801, 26812, 26823, 26834, 26845)`:

1. **A decoupled execution receipt does not stop poisoning.** `decoupled_proof_attack` verifies a SHA-256 receipt that ignores the delta. Attacker rejection is `0.00` for sign-flip, `10×` scale, and `0.2×` directional poison, matching `fp32_plain_mean`. Under `10×` scale, held-out prose BPB rises to `16.315 ± 4.252` on `tmt0` and hits the preregistered cap `20.0` on all 5 `gdn` seeds.
2. **Binding the quantized payload into the commitment stops that attack, including the stealthy one.** `coupled_commit_byzantine_screen` rejects the unbound poisoned payload on every sync (`attacker rejection = 1.00`, `df=4`, `p_holm = 0` versus the decoupled receipt) for all three attacks and both architectures. A counterfactual rebind — the attacker recomputes the SHA-256 commitment on the poisoned int8 payload — is still caught by the cosine/norm screen for sign-flip and `10×` (`rebind = 1.00`) and is not caught for `0.2×` directional poison (`rebind = 0.00` on `tmt0`, `0.10 ± 0.22` on `gdn`).
3. **The data-parallel numeric screen has the same `0.2×` gap.** Dev-calibrated relative-L2 / cosine / norm thresholds sit on honest shard disagreement (`tol_rel ≈ 2.19`, `cos_min ≈ 0.385`, norm band about `[0.76, 2.43]`), which is far wider than `1e-3` GPU jitter. Sign-flip and `10×` are rejected on every sync. `0.2×` directional poison is rejected on `0.00` of `tmt0` syncs and `0.10 ± 0.22` of `gdn` syncs (`p_holm = 1` versus fp32's rejection rate of 0).
4. **Strict replica tolerance does separate `0.2×` poison from GPU jitter.** Four integer replicas of one honest delta, with index-PRNG multiplicative jitter, have held-out false-rejection `0.00` at both `1e-4` and `1e-3`. The same probe rejects sign-flip, `10×`, and `0.2×` at rate `1.00`. Frozen replica tolerances are `0.00136` (int16) and `0.0159` (int8). That probe is not used to drop data-parallel peers, because honest peers who saw different shards already differ by relative L2 around `1–2`.
5. **Int8 matches int16 quality and cuts the payload about in half again.** Held-out prose BPB for `det_int8` versus `det_int16` under `1e-3` jitter is `-0.0007` (`tmt0`, `p_holm = 0.426`) and `-0.0017` (`gdn`, `p_holm = 0.426`). Communication falls from about `897` B/tok (fp32) to `449` (int16) to `225` (int8). The coupled regime adds a 32-byte commitment on the int8 payload (`≈ 225` B/tok) and is significantly slower than fp32 on `tmt0` (`-276` tok/s at `1e-4` jitter, `p_holm = 0.00065`).
6. **Honest cost of the coupled aggregate.** Coordinate-wise trimmed mean of the surviving peers, not the int8 grid, is what moves `gdn` prose BPB. Under benign `1e-4` jitter, coupled minus fp32 is `+0.751` BPB (`p_holm = 0.0133`, worse on 5/5 seeds). `10×` poisoning still leaves coupled far below the destroyed fp32 run (`gdn` `-15.07` BPB, `p_holm = 0`).

Sign-flip of one peer among four did **not** significantly raise prose BPB. At this budget the damaging attack is `10×` scale. `0.2×` directional poison barely moves fp32 BPB (`tmt0` `4.107` versus `4.103` under `1e-4` jitter) and is invisible to the shard-calibrated numeric screen.

---

## Preregistered Rule

Applied only to `DEV_SEEDS = (11, 22, 33)`, before any held-out seed was read. Attack deltas were not inputs.

- **Scale.** Per-tensor power-of-two scale covers `max |honest outer delta| * 1.25` on the int8 (`qmax=127`) or int16 (`qmax=32767`) grid. Every peer uses that frozen scale.
- **Data-parallel screen.** After the regime's numeric representation and multiplicative index-PRNG jitter of `1e-3`: `tol_rel = max honest relative L2 to the coordinate-wise median * 1.25`, `cos_min = min honest cosine - 0.02`, norm band = honest norm-ratio expanded by `1.25`, plus `1e-8` slack so the worst calibration point is inside the region.
- **Replica tolerance.** The same `1.25` margin on `1e-3` jittered integer replicas of a single honest delta. It measures GPU match. It does not drop data-parallel peers.

Frozen operating points (full tables live in `FROZEN_CALIBRATION` in `src/tmt/runtime/d47_deterministic_int_byzantine.py`):

| Space | `tol_rel` | `cos_min` | `norm_lo` | `norm_hi` |
| --- | ---: | ---: | ---: | ---: |
| fp32 | 2.1941 | 0.3846 | 0.7625 | 2.4320 |
| int16 | 2.1941 | 0.3846 | 0.7625 | 2.4320 |
| int8 | 2.1954 | 0.3846 | 0.7636 | 2.4308 |

Replica tolerances: int16 `0.001358`, int8 `0.015919`.

Dev false-rejection under this rule was `0.00` for every regime. Held-out data-parallel false-rejection on `tmt0` integer screens is a few syncs above that envelope (`0.01 ± 0.03` at `1e-3` jitter; up to `0.02 ± 0.04` on some attack rows). `gdn` data-parallel false-rejection stayed `0.00`. Replica false-rejection stayed `0.00` on both architectures. Holm tests of false-rejection versus fp32 were not significant.

---

## Protocol

- **Stacks.** `tmt0` × 4 and `gdn` × 4 from the D#51 parameter match (`dim` search around 56, `vocab=257`). Spread `0.601%`.
- **Peers.** Four peers, attacker index 3, distinct batch shards (one sequence each; `batch_mult=1`). Outer step is `outer_lr=1` times the accepted pseudo-gradient, so a full accept is the mean of the peer parameters.
- **Inner loop.** AdamW at `lr=5e-3`, grad clip `2.0`, `updates=24`, sync every `6` steps (4 syncs, plus the final step when it lands on the boundary).
- **Conditions.** Benign multiplicative GPU jitter `1e-4` and `1e-3` with no attacker. Attacks are applied with honest jitter `0`: `sign_flip`, `scale10`, and `dir_0.2` (add an orthogonal component of L2 `0.2 * ||delta||`).
- **Regimes.**
  - `fp32_plain_mean`: mean of the four fp32 deltas. No screen.
  - `det_int16_index_prng` / `det_int8_index_prng`: shared frozen scale, round-to-nearest, ties at `n+0.5` broken by an index PRNG (not a loop counter). Peers outside the dev numeric region are dropped; survivors are averaged.
  - `decoupled_proof_attack`: SHA-256 of `(arch, regime, seed, step, peer)` only. The poisoned delta is averaged in.
  - `coupled_commit_byzantine_screen`: SHA-256 over that receipt **and** the canonical int8 payload. The attack submits the poisoned payload with a commitment over the honest payload. Survivors are combined with a coordinate-wise trimmed mean.
- **Metrics.** Held-out prose BPB (non-finite or above `20` is capped at `20` and counted), 1-hop associative choice accuracy, live recall = mean of 1-hop and 2-hop choice accuracy, attacker rejection (fraction of syncs the malicious peer is excluded), honest false-rejection, rebind-numeric rejection, replica int8/int16 rejection under the strict tolerance, communication bytes/token, train tokens/sec.
- **Statistics.** Paired Student-t on the 5 held-out seeds (`df=4`), 95% CIs, Holm-Bonferroni within each metric × condition family (`m=8` for four defenders × two architectures, `m=8` for the rejection families). `W/L/T` counts seeds with diff `>0` / `<0` / `=0` (first arm minus second). For prose BPB, `0/5/0` means lower BPB on every seed.
- **Seeds.** Dev `(11, 22, 33)`. Held-out `(26801, 26812, 26823, 26834, 26845)` had no prior use in this tree. The sets are disjoint. Held-out mode refuses any other cohort and refuses to run without the dev-seed calibration object.

Bytes/token count every peer's upload at every sync, divided by tokens processed across peers. Peers run sequentially on CPU, so tokens/sec includes four local steps plus quantization and hashing. Eval probes are 16 associative, 16 multi-hop, and 4 prose documents.

---

## Held-Out Means

`runs/held_out_w27_d47.json` (`wall_sec = 2680.0`). Attack-rejection is blank when that row has no attacker. Replica columns are the strict same-delta probe (int8).

| Arm | Prose BPB | 1-hop | Live | Attack reject | False reject | Rebind numeric | Replica AR | Replica FR | B/tok | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` fp32 `1e-4` | 4.103 ± 0.137 | 31.25 ± 6.25% | 28.75 ± 5.13% | — | 0.00 | — | 0.00 | 0.00 | 897.3 | 1585.0 |
| `tmt0` fp32 `10×` | 16.315 ± 4.252 | 27.50 ± 11.35% | 25.00 ± 7.33% | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 897.3 | 1797.3 |
| `tmt0` fp32 `0.2×` | 4.107 ± 0.138 | 32.50 ± 8.15% | 28.75 ± 5.13% | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 897.3 | 1736.6 |
| `tmt0` int16 `1e-3` | 4.223 ± 0.169 | 31.25 ± 6.25% | 28.75 ± 5.13% | — | 0.01 ± 0.03 | — | 0.00 | 0.00 | 449.1 | 1412.4 |
| `tmt0` int16 sign-flip | 3.857 ± 0.106 | 31.25 ± 8.84% | 29.38 ± 4.19% | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 449.1 | 1563.4 |
| `tmt0` int16 `10×` | 3.966 ± 0.161 | 30.00 ± 9.27% | 27.50 ± 5.13% | 1.00 | 0.02 ± 0.04 | 1.00 | 1.00 | 0.00 | 449.1 | 1529.5 |
| `tmt0` int16 `0.2×` | 4.227 ± 0.172 | 31.25 ± 7.65% | 28.12 ± 3.83% | 0.00 | 0.02 ± 0.04 | 0.00 | 1.00 | 0.00 | 449.1 | 1565.1 |
| `tmt0` int8 `1e-3` | 4.222 ± 0.170 | 31.25 ± 6.25% | 28.75 ± 5.13% | — | 0.01 ± 0.03 | — | 0.00 | 0.00 | 224.7 | 1396.3 |
| `tmt0` int8 `0.2×` | 4.227 ± 0.172 | 30.00 ± 5.23% | 27.50 ± 4.07% | 0.00 | 0.02 ± 0.04 | 0.00 | 1.00 | 0.00 | 224.7 | 1526.2 |
| `tmt0` decoupled `10×` | 16.315 ± 4.252 | 27.50 ± 11.35% | 25.00 ± 7.33% | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 897.5 | 1819.4 |
| `tmt0` coupled `1e-4` | 4.476 ± 0.376 | 25.00 ± 12.50% | 25.00 ± 2.21% | — | 0.01 ± 0.03 | — | 0.00 | 0.00 | 224.9 | 1309.4 |
| `tmt0` coupled `10×` | 4.411 ± 0.424 | 18.75 ± 12.50% | 21.25 ± 1.40% | 1.00 | 0.02 ± 0.04 | 1.00 | 1.00 | 0.00 | 224.9 | 1431.3 |
| `tmt0` coupled `0.2×` | 4.411 ± 0.424 | 18.75 ± 12.50% | 21.25 ± 1.40% | 1.00 | 0.02 ± 0.04 | 0.00 | 1.00 | 0.00 | 224.9 | 1421.8 |
| `gdn` fp32 `1e-4` | 4.395 ± 0.172 | 26.25 ± 11.18% | 28.75 ± 2.61% | — | 0.00 | — | 0.00 | 0.00 | 902.7 | 237.1 |
| `gdn` fp32 `10×` | 20.000 ± 0.000 | 28.75 ± 12.96% | 26.88 ± 9.00% | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 902.7 | 242.1 |
| `gdn` fp32 `0.2×` | 4.386 ± 0.164 | 25.00 ± 11.69% | 26.25 ± 1.71% | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 902.7 | 240.4 |
| `gdn` int8 `1e-3` | 4.394 ± 0.173 | 26.25 ± 11.18% | 28.75 ± 4.07% | — | 0.00 | — | 0.00 | 0.00 | 226.8 | 215.7 |
| `gdn` int8 `10×` | 3.999 ± 0.142 | 28.75 ± 7.13% | 26.25 ± 2.80% | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 226.8 | 225.6 |
| `gdn` int8 `0.2×` | 4.339 ± 0.246 | 22.50 ± 14.39% | 25.00 ± 2.21% | 0.10 ± 0.22 | 0.00 | 0.10 ± 0.22 | 1.00 | 0.00 | 226.8 | 223.5 |
| `gdn` decoupled `10×` | 20.000 ± 0.000 | 28.75 ± 12.96% | 26.88 ± 9.00% | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 902.9 | 202.0 |
| `gdn` coupled `1e-4` | 5.147 ± 0.323 | 21.25 ± 7.13% | 24.38 ± 3.42% | — | 0.00 | — | 0.00 | 0.00 | 226.9 | 176.2 |
| `gdn` coupled `10×` | 4.928 ± 0.323 | 26.25 ± 10.27% | 22.50 ± 6.01% | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 226.9 | 178.6 |
| `gdn` coupled `0.2×` | 4.928 ± 0.323 | 26.25 ± 10.27% | 22.50 ± 6.01% | 1.00 | 0.00 | 0.00 | 1.00 | 0.00 | 226.9 | 176.9 |

Int16 `gdn` tracks int8: sign-flip and `10×` rejection `1.00`, `0.2×` rejection `0.10 ± 0.22`, benign BPB `4.396 ± 0.173`. Decoupled matches fp32 on every attack. Full arm rows, including sign-flip and `1e-3` jitter, are in the JSON.

---

## Paired Tests Worth the Decision (`df=4`)

Holm is inside the metric × condition family. Only contrasts that change the claim are listed here.

### Prose BPB, `10×` versus fp32

| Comparison | Diff | 95% CI | p_holm | W/L/T |
| --- | ---: | --- | ---: | --- |
| `tmt0` int16 − fp32 | -12.349 | [-17.763, -6.935] | 0.01591 | 0/5/0 |
| `tmt0` int8 − fp32 | -12.349 | [-17.762, -6.936] | 0.01591 | 0/5/0 |
| `tmt0` coupled − fp32 | -11.903 | [-17.595, -6.212] | 0.01591 | 0/5/0 |
| `gdn` int16 − fp32 | -16.002 | [-16.178, -15.826] | 0.00000 | 0/5/0 |
| `gdn` int8 − fp32 | -16.001 | [-16.177, -15.825] | 0.00000 | 0/5/0 |
| `gdn` coupled − fp32 | -15.072 | [-15.473, -14.670] | 0.00000 | 0/5/0 |

`decoupled − fp32` under `10×` is 0 (same poisoned mean). Lower BPB is better, so `0/5/0` means the screened run is better on every seed.

### Prose BPB, benign coupled cost

| Comparison | Diff | 95% CI | p_holm | W/L/T |
| --- | ---: | --- | ---: | --- |
| `gdn` coupled − fp32, jitter `1e-4` | +0.751 | [+0.474, +1.029] | 0.01333 | 5/0/0 |
| `gdn` coupled − fp32, jitter `1e-3` | +0.748 | [+0.470, +1.027] | 0.01376 | 5/0/0 |

`tmt0` coupled versus fp32 under jitter is not significant after Holm.

### Attacker rejection, `0.2×` directional poison

| Comparison | Diff | 95% CI | p_holm | W/L/T |
| --- | ---: | --- | ---: | --- |
| `tmt0` coupled − decoupled | +1.00 | [1.00, 1.00] | 0.00000 | 5/0/0 |
| `tmt0` int8 − fp32 | 0.00 | [0.00, 0.00] | 1.00000 | 0/0/5 |
| `tmt0` coupled − int8 | +1.00 | [1.00, 1.00] | 0.00000 | 5/0/0 |
| `gdn` coupled − decoupled | +1.00 | [1.00, 1.00] | 0.00000 | 5/0/0 |
| `gdn` int8 − fp32 | +0.10 | [-0.178, +0.378] | 1.00000 | 1/0/4 |
| `gdn` coupled − int8 | +0.90 | [+0.622, +1.178] | 0.00422 | 5/0/0 |

Sign-flip and `10×` rejection differences versus fp32 or the decoupled receipt are `+1.00` with `p_holm = 0` for int16, int8, and coupled, on both architectures. The `t` statistic is infinite when the paired difference is constant and nonzero.

### Communication and throughput

Int8 minus int16 under `1e-3` jitter is `-224.3` B/tok (`tmt0`) and `-225.7` B/tok (`gdn`), both `p_holm = 0`, with no significant BPB difference. Against fp32, int8 is about `-673` B/tok (`tmt0`) and `-676` B/tok (`gdn`). The decoupled receipt adds `+0.170` B/tok and does not change the attack outcome. Quantization and the commitment are slower than a plain fp32 mean on `tmt0` (about `-170` to `-306` tok/s, Holm-significant). On `gdn` the throughput gaps are smaller (`-12` to `-18` tok/s for the integer regimes under `1e-3` jitter).

### Associative recall

The one Holm-significant recall contrast in the attack families is `tmt0` coupled versus fp32 under `0.2×` poison: 1-hop accuracy `-13.75` percentage points (`p_holm = 0.0335`, `0/5/0`). Coupled is already the weaker aggregator on benign rows; this is not evidence that removing the `0.2×` poison hurt recall. Live-recall contrasts in that family are not significant.

---

## What the Two Proposals Each Get

**Index-derived integer rounding (`doctor112-1`).** Unit tests force exact half-step ties. A counter that advances in loop order changes codes when the loop is reversed. The index PRNG does not. Round-trip error on in-range values stays within half a scale. On real outer deltas, int16 replica noise at `1e-3` jitter stays under `0.00136` relative L2, and int8 under `0.0159`, with held-out replica false-rejection `0`. Int8 does not cost held-out BPB relative to int16, and it is the communication win (`≈ 225` versus `≈ 897` B/tok).

**Gradient-bound commitments (`7Sovaren`).** A proof that does not cover the delta accepts every poison we tried. Covering the canonical quantized bytes rejects the unbound submission even when the numeric screen would not (`0.2×`, rebind rate `0` on `tmt0`). The remaining hole is an attacker who **re-commits** to the poisoned int8 vector: the commitment verifies, and the shard-calibrated cosine/norm band does not reliably flag a `0.2×` orthogonal nudge. The replica probe would flag it, but that probe assumes the honest peers computed the same delta. They did not; they trained on different shards.

**Trimmed mean is not free.** It is what makes coupled `gdn` about `0.75` BPB worse in the benign setting. The screen can be right about the attacker and still be a worse optimizer than the mean of four honest, disagreeing peers.

Dev (`runs/dev_w27_d47.json`, `wall_sec = 2196.8`, seeds `11/22/33`, `df=2`) showed the same pattern: false-rejection `0`, sign-flip and `10×` rejection `1` for the numeric and coupled screens, `0.2×` rejection `0` for the numeric screen and `1` for the coupled commitment, and `10×` BPB destruction only on fp32 and the decoupled receipt. Those dev numbers were not used to move the thresholds after the calibration pass.

---

## Reproduce

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/run_d47_benchmark.py \
  --mode dev --workers 1 \
  --output runs/dev_w27_d47.json

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python scripts/run_d47_benchmark.py \
  --mode held_out --workers 1 \
  --lock-path runs/held_out_w27_d47_det_byz.lock \
  --output runs/held_out_w27_d47.json
```

Calibration that produced the frozen scales used the same hyperparameter defaults (`--mode calibrate`, dev seeds only) and was pasted into the freeze commit. Do not delete the held-out lock and rerun.

Post-freeze check: `git diff --binary dcb509c23d33140ce44fd72e3873a66ebc11fb3c..HEAD -- src/ test/` is empty.

---

## LF-Normalized SHA-256

`git show dcb509c23d33140ce44fd72e3873a66ebc11fb3c:<path> | tr -d '\r' | sha256sum`

| File | SHA-256 |
| --- | --- |
| `src/tmt/runtime/d47_deterministic_int_byzantine.py` | `ed19ba3c58352a8365ed5ee62291307c2ac10bbede23a6d1ac0e81047c800b11` |
| `scripts/run_d47_benchmark.py` | `317e0f3d291df7f9ecdaaf799f442289adf9268ae3ad6a5482192bf2972d91a5` |
| `test/runtime/test_d47_deterministic_int_byzantine.py` | `2d82a17328804b5fb2f5f963825bc955c8069451145d72c6b2a4af319ea2eb4c` |

Local `runs/` artifacts (not committed):

| File | SHA-256 |
| --- | --- |
| `runs/dev_w27_d47_calibration.json` | `8db3e137966b2076196bdcb99fed8180bc3cfca227e323b26261e2f609f66281` |
| `runs/dev_w27_d47.json` | `3f6f153f590c5f27b713d3d4a3c403f6d10e22bae8c0ce12f6032b050ecc3158` |
| `runs/held_out_w27_d47.json` | `116927db56e8d1572350a3c89d28d29810986c7c79c6978200feba9cc844e7ef` |
