# Wave 33 D#51 × D#47 — Byzantine pipeline activation verification

## Held-out findings

- **Full stage re-execution detected every malicious transfer and recovered the clean BPB and recall in all four cells.** Commitment-only detected every post-commit equivocation. It accepted all three attacks that bound to their corrupt payloads.
- **Spot checks detected 9.2% at p = 0.10, 25.5% at p = 0.25, 50.9% at p = 0.50** for each binding-consistent attack, pooled over cells. Shared draws make the three attacks' detection counts identical. Their average forward wall ratios were 1.09×, 1.19× and 1.34×. Full re-execution averaged 1.61× on those attacks.
- **Unverified prose BPB increased by 8.69–13.22 for sign flip, 9.49–11.69 for 10× scaling and 0.61–0.76 for the norm-preserving attack** across the four cells. Clean recall was 24.5%–29.4% across cell/span combinations against 25% chance. At pooled Holm 0.05, 53 BPB and 0 recall contrasts were significant. Interpret the recall results in light of the low clean baseline.

Wave 31 measured 2.07× for full gradient re-execution, 1.16–1.57× for spot checks and 4.0×/10.9× for JVP verification. Wave 33 uses a forward activation transfer and times the whole inference chain, including stages that are outside the audit surface. The ratios describe different workloads. [Wave 31 results](w31-d47-zk-bound-vs-spotcheck.md)

The clean full-reexecution control covered 4,032 messages. The broader honest-replica count below also includes spot checks and honest transmitters in attacked chains. Replica parity uses the same Host R CPU kernels and weights. The experiment attacks evaluation messages and measures immediate recovery on independent batches. See the [frozen preregistration](w33-d51-d47-pipeline-activation-byzantine-prereg.md) for the threat model and metric definitions.

Each downstream spot check verifies the local transfer on the input that stage received. An honest stage can propagate upstream corruption and still pass its own check. Spot checks catch binding-consistent upstream corruption only when they select the corrupted upstream transfer itself.

Freeze commit `5c7bf9d4d5a3d3ab2034c2e25145582a6347a8ec`. Artifact `/var/tmp/tmt-w33-d51-d47-pipe-byz/held_out.json` (SHA-256 `06cd9339ddf0a04cdd75e93b27d3d88d6921f6fe5b59612285535717e976b79b`).
Held-out seeds `(41101, 41112, 41123, 41134, 41145, 41156, 41167, 41178)`. Four workers, nice 10, 700.3 s elapsed. All paired contrasts use eight seeds and seven degrees of freedom.

The remediated launcher requires `HEAD^ == BASE` in `held_out` mode, with `BASE` pinned to freeze commit `5c7bf9d4`. `report` mode reads the existing artifact from any commit. The legacy artifact records the worker count. The recorded launch used nice 10, and the legacy JSON has no niceness field.

Every clean decoupled training step passed the receiving-activation gradient check (3,840/3,840 steps, 23,040 receiving paths, max absolute gradient `0.0`). Independent replica output differed in **0/27,734** audited honest transfers (233,061,552 fixed-point scalars). Separate clean full-reexecution arms covered every stage and batch.

The wire encoding rounds `hidden.astype(float32) * 2^20` to signed int64. Its nominal grid spacing is `2^-20`, and the effective resolution at `|x| >= 16` is one float32 ULP. The **0/27,734** count measures exact integer-payload parity on identical hardware.

## Parameters and analytic verification count

Backbone spread **1.10%** (ceiling 2.00%). Spread across the total of all three training-only `LocalCEHead` instances **6.45%**. Total training parameter spread including the heads **2.36%**. Spread uses (max − min) / min.

| Cell | Width | Backbone parameters | Three local heads | Total trainable | Mean analytic constraints per transfer at boundary 1 / 2 / 3 |
|---|---:|---:|---:|---:|---|
| tmt0x6+swa_rear_salience_kv/1-1-2-4 | 30 | 28,616 | 24,081 | 52,697 | 356,336 / 348,252 / 688,420 |
| tmt0x6+swa_rear_salience_kv/2-1-2-3 | 30 | 28,616 | 24,081 | 52,697 | 696,504 / 348,252 / 688,420 |
| tmt0x7+swa/1-1-2-4 | 32 | 28,305 | 25,635 | 53,940 | 397,282 / 388,660 / 768,697 |
| tmt0x7+swa/2-1-2-3 | 32 | 28,305 | 25,635 | 53,940 | 777,320 / 388,660 / 768,697 |

Counts apply to a hypothetical forward TMT0 scan arithmetic model for the three transmitting stages. They exclude hashing, local heads, final-stage decoding, derivative gates and proof-system costs. No real ZK circuit, prover, proof or succinct verifier was built.

## Detection, downstream quality and measured overhead

Intervals are 99% Wilson over transfer counts, nominal under the binomial model. Messages share trained checkpoints and spot-check coins are nested across rates. False rejections count honest messages, including honest stages in attacked chains. Wall ratios are means of per-seed timed forward-pass ratios against the same attack under `unverified_chain`. Timing includes serialization, sender attack computation and receiver recovery. It excludes training and scoring and measures a local CPU simulation with four concurrent workers.

Each metric is the seed mean. Parentheses show the change from the matching clean seed mean in bits per byte or percentage points. Recall columns use spans 16, 48 and 80.

### tmt0x6+swa_rear_salience_kv/1-1-2-4

| Attack | Verification | Detected / attempted (rate, 99% CI) | False / honest | Wall ratio | Prose BPB (Δ) | Recall @16 (Δ pp) | Recall @48 (Δ pp) | Recall @80 (Δ pp) |
|---|---|---|---|---:|---:|---:|---:|---:|
| clean | unverified_chain | — | 0/1008 | 1.00× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| clean | commit_only | — | 0/1008 | 1.06× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| clean | full_stage_reexec | — | 0/1008 | 1.61× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| clean | spotcheck_p0.10 | — | 0/1008 | 1.11× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| clean | spotcheck_p0.25 | — | 0/1008 | 1.20× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| clean | spotcheck_p0.50 | — | 0/1008 | 1.35× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| sign_flip | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 11.662 (+9.919) | 22.7% (-6.2) | 24.7% (-1.3) | 25.3% (-2.1) |
| sign_flip | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 11.662 (+9.919) | 22.7% (-6.2) | 24.7% (-1.3) | 25.3% (-2.1) |
| sign_flip | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.51× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| sign_flip | spotcheck_p0.10 | 29/336 (8.6%, 5.4%–13.4%) | 0/672 | 1.06× | 11.237 (+9.494) | 24.5% (-4.4) | 25.0% (-1.0) | 24.5% (-2.9) |
| sign_flip | spotcheck_p0.25 | 73/336 (21.7%, 16.5%–28.0%) | 0/672 | 1.18× | 8.703 (+6.960) | 25.0% (-3.9) | 25.3% (-0.8) | 25.0% (-2.3) |
| sign_flip | spotcheck_p0.50 | 170/336 (50.6%, 43.6%–57.5%) | 0/672 | 1.27× | 6.116 (+4.373) | 26.0% (-2.9) | 27.3% (+1.3) | 24.7% (-2.6) |
| scale_10x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 11.233 (+9.490) | 25.8% (-3.1) | 24.5% (-1.6) | 26.3% (-1.0) |
| scale_10x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.06× | 11.233 (+9.490) | 25.8% (-3.1) | 24.5% (-1.6) | 26.3% (-1.0) |
| scale_10x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.56× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| scale_10x | spotcheck_p0.10 | 29/336 (8.6%, 5.4%–13.4%) | 0/672 | 1.10× | 10.536 (+8.794) | 27.1% (-1.8) | 25.0% (-1.0) | 25.5% (-1.8) |
| scale_10x | spotcheck_p0.25 | 73/336 (21.7%, 16.5%–28.0%) | 0/672 | 1.19× | 8.513 (+6.770) | 27.1% (-1.8) | 25.3% (-0.8) | 26.3% (-1.0) |
| scale_10x | spotcheck_p0.50 | 170/336 (50.6%, 43.6%–57.5%) | 0/672 | 1.35× | 5.780 (+4.038) | 27.3% (-1.6) | 26.3% (+0.3) | 26.8% (-0.5) |
| stealth_0.2x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 2.372 (+0.630) | 28.1% (-0.8) | 27.1% (+1.0) | 26.8% (-0.5) |
| stealth_0.2x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.05× | 2.372 (+0.630) | 28.1% (-0.8) | 27.1% (+1.0) | 26.8% (-0.5) |
| stealth_0.2x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.51× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| stealth_0.2x | spotcheck_p0.10 | 29/336 (8.6%, 5.4%–13.4%) | 0/672 | 1.08× | 2.351 (+0.609) | 28.9% (+0.0) | 26.8% (+0.8) | 26.6% (-0.8) |
| stealth_0.2x | spotcheck_p0.25 | 73/336 (21.7%, 16.5%–28.0%) | 0/672 | 1.19× | 2.176 (+0.433) | 29.2% (+0.3) | 26.3% (+0.3) | 27.1% (-0.3) |
| stealth_0.2x | spotcheck_p0.50 | 170/336 (50.6%, 43.6%–57.5%) | 0/672 | 1.31× | 2.017 (+0.274) | 28.6% (-0.3) | 27.3% (+1.3) | 27.6% (+0.3) |
| post_commit_equivocation | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 11.662 (+9.919) | 22.7% (-6.2) | 24.7% (-1.3) | 25.3% (-2.1) |
| post_commit_equivocation | commit_only | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.22× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| post_commit_equivocation | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.56× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| post_commit_equivocation | spotcheck_p0.10 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.22× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| post_commit_equivocation | spotcheck_p0.25 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.28× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |
| post_commit_equivocation | spotcheck_p0.50 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.43× | 1.742 (+0.000) | 28.9% (+0.0) | 26.0% (+0.0) | 27.3% (+0.0) |

### tmt0x6+swa_rear_salience_kv/2-1-2-3

| Attack | Verification | Detected / attempted (rate, 99% CI) | False / honest | Wall ratio | Prose BPB (Δ) | Recall @16 (Δ pp) | Recall @48 (Δ pp) | Recall @80 (Δ pp) |
|---|---|---|---|---:|---:|---:|---:|---:|
| clean | unverified_chain | — | 0/1008 | 1.00× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| clean | commit_only | — | 0/1008 | 1.14× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| clean | full_stage_reexec | — | 0/1008 | 1.75× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| clean | spotcheck_p0.10 | — | 0/1008 | 1.16× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| clean | spotcheck_p0.25 | — | 0/1008 | 1.25× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| clean | spotcheck_p0.50 | — | 0/1008 | 1.49× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| sign_flip | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 13.617 (+11.869) | 24.2% (-3.9) | 25.5% (-1.6) | 25.3% (+0.8) |
| sign_flip | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 0.99× | 13.617 (+11.869) | 24.2% (-3.9) | 25.5% (-1.6) | 25.3% (+0.8) |
| sign_flip | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.67× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| sign_flip | spotcheck_p0.10 | 43/336 (12.8%, 8.8%–18.2%) | 0/672 | 1.14× | 13.207 (+11.459) | 24.2% (-3.9) | 24.2% (-2.9) | 24.7% (+0.3) |
| sign_flip | spotcheck_p0.25 | 113/336 (33.6%, 27.4%–40.5%) | 0/672 | 1.17× | 10.756 (+9.008) | 26.6% (-1.6) | 24.2% (-2.9) | 25.5% (+1.0) |
| sign_flip | spotcheck_p0.50 | 189/336 (56.2%, 49.2%–63.0%) | 0/672 | 1.36× | 7.446 (+5.698) | 26.6% (-1.6) | 24.7% (-2.3) | 26.0% (+1.6) |
| scale_10x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 12.448 (+10.700) | 27.9% (-0.3) | 25.0% (-2.1) | 26.6% (+2.1) |
| scale_10x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.13× | 12.448 (+10.700) | 27.9% (-0.3) | 25.0% (-2.1) | 26.6% (+2.1) |
| scale_10x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.77× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| scale_10x | spotcheck_p0.10 | 43/336 (12.8%, 8.8%–18.2%) | 0/672 | 1.11× | 11.836 (+10.088) | 27.6% (-0.5) | 24.2% (-2.9) | 25.3% (+0.8) |
| scale_10x | spotcheck_p0.25 | 113/336 (33.6%, 27.4%–40.5%) | 0/672 | 1.25× | 9.640 (+7.892) | 28.1% (+0.0) | 25.3% (-1.8) | 25.3% (+0.8) |
| scale_10x | spotcheck_p0.50 | 189/336 (56.2%, 49.2%–63.0%) | 0/672 | 1.45× | 7.116 (+5.368) | 27.1% (-1.0) | 25.8% (-1.3) | 24.2% (-0.3) |
| stealth_0.2x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 2.504 (+0.756) | 25.0% (-3.1) | 26.6% (-0.5) | 24.5% (+0.0) |
| stealth_0.2x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.04× | 2.504 (+0.756) | 25.0% (-3.1) | 26.6% (-0.5) | 24.5% (+0.0) |
| stealth_0.2x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.72× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| stealth_0.2x | spotcheck_p0.10 | 43/336 (12.8%, 8.8%–18.2%) | 0/672 | 1.09× | 2.472 (+0.724) | 25.3% (-2.9) | 26.6% (-0.5) | 24.5% (+0.0) |
| stealth_0.2x | spotcheck_p0.25 | 113/336 (33.6%, 27.4%–40.5%) | 0/672 | 1.19× | 2.286 (+0.538) | 26.0% (-2.1) | 26.8% (-0.3) | 24.7% (+0.3) |
| stealth_0.2x | spotcheck_p0.50 | 189/336 (56.2%, 49.2%–63.0%) | 0/672 | 1.40× | 2.096 (+0.348) | 26.3% (-1.8) | 26.8% (-0.3) | 24.2% (-0.3) |
| post_commit_equivocation | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 13.617 (+11.869) | 24.2% (-3.9) | 25.5% (-1.6) | 25.3% (+0.8) |
| post_commit_equivocation | commit_only | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.16× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| post_commit_equivocation | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.63× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| post_commit_equivocation | spotcheck_p0.10 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.28× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| post_commit_equivocation | spotcheck_p0.25 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.30× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |
| post_commit_equivocation | spotcheck_p0.50 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.40× | 1.748 (+0.000) | 28.1% (+0.0) | 27.1% (+0.0) | 24.5% (+0.0) |

### tmt0x7+swa/1-1-2-4

| Attack | Verification | Detected / attempted (rate, 99% CI) | False / honest | Wall ratio | Prose BPB (Δ) | Recall @16 (Δ pp) | Recall @48 (Δ pp) | Recall @80 (Δ pp) |
|---|---|---|---|---:|---:|---:|---:|---:|
| clean | unverified_chain | — | 0/1008 | 1.00× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| clean | commit_only | — | 0/1008 | 1.01× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| clean | full_stage_reexec | — | 0/1008 | 1.52× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| clean | spotcheck_p0.10 | — | 0/1008 | 1.14× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| clean | spotcheck_p0.25 | — | 0/1008 | 1.18× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| clean | spotcheck_p0.50 | — | 0/1008 | 1.35× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| sign_flip | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 10.437 (+8.688) | 26.6% (-0.5) | 24.7% (-0.8) | 22.7% (-6.8) |
| sign_flip | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.01× | 10.437 (+8.688) | 26.6% (-0.5) | 24.7% (-0.8) | 22.7% (-6.8) |
| sign_flip | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.50× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| sign_flip | spotcheck_p0.10 | 31/336 (9.2%, 5.9%–14.1%) | 0/672 | 1.06× | 9.657 (+7.908) | 26.8% (-0.3) | 25.3% (-0.3) | 22.7% (-6.8) |
| sign_flip | spotcheck_p0.25 | 72/336 (21.4%, 16.2%–27.7%) | 0/672 | 1.17× | 8.828 (+7.079) | 28.1% (+1.0) | 24.2% (-1.3) | 24.0% (-5.5) |
| sign_flip | spotcheck_p0.50 | 156/336 (46.4%, 39.6%–53.4%) | 0/672 | 1.24× | 6.416 (+4.666) | 27.3% (+0.3) | 26.6% (+1.0) | 24.5% (-4.9) |
| scale_10x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 11.676 (+9.927) | 25.3% (-1.8) | 25.8% (+0.3) | 27.1% (-2.3) |
| scale_10x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.05× | 11.676 (+9.927) | 25.3% (-1.8) | 25.8% (+0.3) | 27.1% (-2.3) |
| scale_10x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.53× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| scale_10x | spotcheck_p0.10 | 31/336 (9.2%, 5.9%–14.1%) | 0/672 | 1.09× | 10.598 (+8.848) | 25.5% (-1.6) | 26.6% (+1.0) | 26.8% (-2.6) |
| scale_10x | spotcheck_p0.25 | 72/336 (21.4%, 16.2%–27.7%) | 0/672 | 1.19× | 9.076 (+7.327) | 26.6% (-0.5) | 25.5% (+0.0) | 27.6% (-1.8) |
| scale_10x | spotcheck_p0.50 | 156/336 (46.4%, 39.6%–53.4%) | 0/672 | 1.26× | 6.727 (+4.978) | 27.3% (+0.3) | 25.8% (+0.3) | 27.9% (-1.6) |
| stealth_0.2x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 2.355 (+0.606) | 27.9% (+0.8) | 26.0% (+0.5) | 29.4% (+0.0) |
| stealth_0.2x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.03× | 2.355 (+0.606) | 27.9% (+0.8) | 26.0% (+0.5) | 29.4% (+0.0) |
| stealth_0.2x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.49× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| stealth_0.2x | spotcheck_p0.10 | 31/336 (9.2%, 5.9%–14.1%) | 0/672 | 1.07× | 2.289 (+0.540) | 27.6% (+0.5) | 26.6% (+1.0) | 29.2% (-0.3) |
| stealth_0.2x | spotcheck_p0.25 | 72/336 (21.4%, 16.2%–27.7%) | 0/672 | 1.15× | 2.235 (+0.486) | 28.9% (+1.8) | 26.3% (+0.8) | 29.2% (-0.3) |
| stealth_0.2x | spotcheck_p0.50 | 156/336 (46.4%, 39.6%–53.4%) | 0/672 | 1.28× | 2.056 (+0.306) | 28.4% (+1.3) | 26.0% (+0.5) | 29.2% (-0.3) |
| post_commit_equivocation | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 10.437 (+8.688) | 26.6% (-0.5) | 24.7% (-0.8) | 22.7% (-6.8) |
| post_commit_equivocation | commit_only | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.16× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| post_commit_equivocation | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.53× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| post_commit_equivocation | spotcheck_p0.10 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.26× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| post_commit_equivocation | spotcheck_p0.25 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.24× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |
| post_commit_equivocation | spotcheck_p0.50 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.34× | 1.749 (+0.000) | 27.1% (+0.0) | 25.5% (+0.0) | 29.4% (+0.0) |

### tmt0x7+swa/2-1-2-3

| Attack | Verification | Detected / attempted (rate, 99% CI) | False / honest | Wall ratio | Prose BPB (Δ) | Recall @16 (Δ pp) | Recall @48 (Δ pp) | Recall @80 (Δ pp) |
|---|---|---|---|---:|---:|---:|---:|---:|
| clean | unverified_chain | — | 0/1008 | 1.00× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| clean | commit_only | — | 0/1008 | 1.10× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| clean | full_stage_reexec | — | 0/1008 | 1.73× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| clean | spotcheck_p0.10 | — | 0/1008 | 1.14× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| clean | spotcheck_p0.25 | — | 0/1008 | 1.20× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| clean | spotcheck_p0.50 | — | 0/1008 | 1.38× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| sign_flip | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 14.919 (+13.218) | 26.0% (+0.5) | 26.0% (+1.0) | 26.0% (-2.1) |
| sign_flip | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.03× | 14.919 (+13.218) | 26.0% (+0.5) | 26.0% (+1.0) | 26.0% (-2.1) |
| sign_flip | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.70× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| sign_flip | spotcheck_p0.10 | 20/336 (6.0%, 3.4%–10.2%) | 0/672 | 1.08× | 14.667 (+12.966) | 26.6% (+1.0) | 25.3% (+0.3) | 26.0% (-2.1) |
| sign_flip | spotcheck_p0.25 | 85/336 (25.3%, 19.7%–31.8%) | 0/672 | 1.15× | 12.555 (+10.854) | 24.5% (-1.0) | 26.3% (+1.3) | 26.3% (-1.8) |
| sign_flip | spotcheck_p0.50 | 169/336 (50.3%, 43.3%–57.2%) | 0/672 | 1.37× | 10.850 (+9.149) | 25.0% (-0.5) | 26.3% (+1.3) | 28.4% (+0.3) |
| scale_10x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 13.390 (+11.689) | 25.3% (-0.3) | 22.4% (-2.6) | 26.3% (-1.8) |
| scale_10x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.01× | 13.390 (+11.689) | 25.3% (-0.3) | 22.4% (-2.6) | 26.3% (-1.8) |
| scale_10x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.60× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| scale_10x | spotcheck_p0.10 | 20/336 (6.0%, 3.4%–10.2%) | 0/672 | 1.04× | 12.821 (+11.119) | 25.5% (+0.0) | 22.1% (-2.9) | 27.1% (-1.0) |
| scale_10x | spotcheck_p0.25 | 85/336 (25.3%, 19.7%–31.8%) | 0/672 | 1.20× | 10.419 (+8.718) | 24.5% (-1.0) | 23.2% (-1.8) | 26.8% (-1.3) |
| scale_10x | spotcheck_p0.50 | 169/336 (50.3%, 43.3%–57.2%) | 0/672 | 1.30× | 8.023 (+6.322) | 25.5% (+0.0) | 23.4% (-1.6) | 28.4% (+0.3) |
| stealth_0.2x | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 2.392 (+0.691) | 24.5% (-1.0) | 25.5% (+0.5) | 27.9% (-0.3) |
| stealth_0.2x | commit_only | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.11× | 2.392 (+0.691) | 24.5% (-1.0) | 25.5% (+0.5) | 27.9% (-0.3) |
| stealth_0.2x | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.81× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| stealth_0.2x | spotcheck_p0.10 | 20/336 (6.0%, 3.4%–10.2%) | 0/672 | 1.14× | 2.382 (+0.681) | 25.5% (+0.0) | 25.5% (+0.5) | 27.9% (-0.3) |
| stealth_0.2x | spotcheck_p0.25 | 85/336 (25.3%, 19.7%–31.8%) | 0/672 | 1.23× | 2.253 (+0.552) | 24.5% (-1.0) | 25.3% (+0.3) | 28.1% (+0.0) |
| stealth_0.2x | spotcheck_p0.50 | 169/336 (50.3%, 43.3%–57.2%) | 0/672 | 1.44× | 2.147 (+0.446) | 24.7% (-0.8) | 25.5% (+0.5) | 27.9% (-0.3) |
| post_commit_equivocation | unverified_chain | 0/336 (0.0%, 0.0%–1.9%) | 0/672 | 1.00× | 14.919 (+13.218) | 26.0% (+0.5) | 26.0% (+1.0) | 26.0% (-2.1) |
| post_commit_equivocation | commit_only | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.32× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| post_commit_equivocation | full_stage_reexec | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.75× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| post_commit_equivocation | spotcheck_p0.10 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.31× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| post_commit_equivocation | spotcheck_p0.25 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.42× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |
| post_commit_equivocation | spotcheck_p0.50 | 336/336 (100.0%, 98.1%–100.0%) | 0/672 | 1.58× | 1.701 (+0.000) | 25.5% (+0.0) | 25.0% (+0.0) | 28.1% (+0.0) |

## Paired contrasts

Unverified rows compare the attacked chain against its clean control. All other rows compare the verified chain against the unverified chain under the same attack. A lower BPB or higher recall is better. Confidence intervals are unadjusted 95% paired t intervals. Holm adjusts across 96 contrasts per metric and 384 pooled contrasts across all four metrics. Recall differences use percentage points.

### tmt0x6+swa_rear_salience_kv/1-1-2-4

| Attack | Verification | Metric | Paired Δ [95% CI] | Raw p | Per-metric Holm p | Pooled family Holm p |
|---|---|---|---:|---:|---:|---:|
| sign_flip | unverified_chain | prose_bpb | +9.919 [+8.523, +11.315] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| sign_flip | unverified_chain | recall_span16 | -6.250 [-12.564, +0.064] | 0.0518 | 1 | 1 |
| sign_flip | unverified_chain | recall_span48 | -1.302 [-3.925, +1.321] | 0.2788 | 1 | 1 |
| sign_flip | unverified_chain | recall_span80 | -2.083 [-7.183, +3.016] | 0.3662 | 1 | 1 |
| sign_flip | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | full_stage_reexec | prose_bpb | -9.919 [-11.315, -8.523] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| sign_flip | full_stage_reexec | recall_span16 | +6.250 [-0.064, +12.564] | 0.0518 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span48 | +1.302 [-1.321, +3.925] | 0.2788 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span80 | +2.083 [-3.016, +7.183] | 0.3662 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | prose_bpb | -0.425 [-0.929, +0.079] | 0.08659 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span16 | +1.823 [-0.138, +3.784] | 0.06392 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span48 | +0.260 [-1.193, +1.714] | 0.6845 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span80 | -0.781 [-2.077, +0.515] | 0.197 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | prose_bpb | -2.959 [-4.167, -1.751] | 0.0006689 | 0.02609 | 0.2187 |
| sign_flip | spotcheck_p0.25 | recall_span16 | +2.344 [-0.516, +5.204] | 0.09384 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span48 | +0.521 [-1.282, +2.324] | 0.5165 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span80 | -0.260 [-2.222, +1.701] | 0.7627 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | prose_bpb | -5.546 [-7.256, -3.836] | 0.0001191 | 0.00536 | 0.03967 |
| sign_flip | spotcheck_p0.50 | recall_span16 | +3.385 [-1.356, +8.127] | 0.1352 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span48 | +2.604 [-0.448, +5.657] | 0.08345 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span80 | -0.521 [-4.443, +3.401] | 0.7627 | 1 | 1 |
| scale_10x | unverified_chain | prose_bpb | +9.490 [+8.231, +10.750] | 4.321e-07 | 3.716e-05 | 0.0001616 |
| scale_10x | unverified_chain | recall_span16 | -3.125 [-10.029, +3.779] | 0.32 | 1 | 1 |
| scale_10x | unverified_chain | recall_span48 | -1.562 [-5.485, +2.360] | 0.3776 | 1 | 1 |
| scale_10x | unverified_chain | recall_span80 | -1.042 [-7.147, +5.063] | 0.6986 | 1 | 1 |
| scale_10x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | full_stage_reexec | prose_bpb | -9.490 [-10.750, -8.231] | 4.321e-07 | 3.716e-05 | 0.0001616 |
| scale_10x | full_stage_reexec | recall_span16 | +3.125 [-3.779, +10.029] | 0.32 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span48 | +1.562 [-2.360, +5.485] | 0.3776 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span80 | +1.042 [-5.063, +7.147] | 0.6986 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | prose_bpb | -0.697 [-1.538, +0.144] | 0.09089 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span16 | +1.302 [-0.545, +3.149] | 0.1395 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span48 | +0.521 [-1.282, +2.324] | 0.5165 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span80 | -0.781 [-2.077, +0.515] | 0.197 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | prose_bpb | -2.720 [-3.524, -1.916] | 9.125e-05 | 0.004198 | 0.03048 |
| scale_10x | spotcheck_p0.25 | recall_span16 | +1.302 [-1.481, +4.085] | 0.3052 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span48 | +0.781 [-1.842, +3.404] | 0.504 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span80 | +0.000 [-1.317, +1.317] | 1 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | prose_bpb | -5.452 [-6.812, -4.093] | 3.03e-05 | 0.001575 | 0.0103 |
| scale_10x | spotcheck_p0.50 | recall_span16 | +1.562 [-3.342, +6.467] | 0.4758 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span48 | +1.823 [-0.881, +4.527] | 0.155 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span80 | +0.521 [-2.071, +3.113] | 0.6491 | 1 | 1 |
| stealth_0.2x | unverified_chain | prose_bpb | +0.630 [+0.513, +0.747] | 4.271e-06 | 0.0002733 | 0.001503 |
| stealth_0.2x | unverified_chain | recall_span16 | -0.781 [-4.498, +2.935] | 0.6344 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span48 | +1.042 [-1.421, +3.505] | 0.3506 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span80 | -0.521 [-2.753, +1.712] | 0.5983 | 1 | 1 |
| stealth_0.2x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | prose_bpb | -0.630 [-0.747, -0.513] | 4.271e-06 | 0.0002733 | 0.001503 |
| stealth_0.2x | full_stage_reexec | recall_span16 | +0.781 [-2.935, +4.498] | 0.6344 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span48 | -1.042 [-3.505, +1.421] | 0.3506 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span80 | +0.521 [-1.712, +2.753] | 0.5983 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | prose_bpb | -0.021 [-0.045, +0.003] | 0.08124 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span16 | +0.781 [-0.515, +2.077] | 0.197 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span48 | -0.260 [-1.377, +0.856] | 0.5983 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span80 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | prose_bpb | -0.196 [-0.286, -0.106] | 0.00133 | 0.05052 | 0.4228 |
| stealth_0.2x | spotcheck_p0.25 | recall_span16 | +1.042 [-0.571, +2.654] | 0.1705 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span48 | -0.781 [-2.629, +1.066] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span80 | +0.260 [-0.856, +1.377] | 0.5983 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | prose_bpb | -0.355 [-0.467, -0.244] | 0.0001324 | 0.005825 | 0.04395 |
| stealth_0.2x | spotcheck_p0.50 | recall_span16 | +0.521 [-2.386, +3.428] | 0.6845 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span48 | +0.260 [-2.747, +3.268] | 0.8436 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span80 | +0.781 [-0.814, +2.377] | 0.2849 | 1 | 1 |
| post_commit_equivocation | unverified_chain | prose_bpb | +9.919 [+8.523, +11.315] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| post_commit_equivocation | unverified_chain | recall_span16 | -6.250 [-12.564, +0.064] | 0.0518 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span48 | -1.302 [-3.925, +1.321] | 0.2788 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span80 | -2.083 [-7.183, +3.016] | 0.3662 | 1 | 1 |
| post_commit_equivocation | commit_only | prose_bpb | -9.919 [-11.315, -8.523] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| post_commit_equivocation | commit_only | recall_span16 | +6.250 [-0.064, +12.564] | 0.0518 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span48 | +1.302 [-1.321, +3.925] | 0.2788 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span80 | +2.083 [-3.016, +7.183] | 0.3662 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | prose_bpb | -9.919 [-11.315, -8.523] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| post_commit_equivocation | full_stage_reexec | recall_span16 | +6.250 [-0.064, +12.564] | 0.0518 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span48 | +1.302 [-1.321, +3.925] | 0.2788 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span80 | +2.083 [-3.016, +7.183] | 0.3662 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | prose_bpb | -9.919 [-11.315, -8.523] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span16 | +6.250 [-0.064, +12.564] | 0.0518 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span48 | +1.302 [-1.321, +3.925] | 0.2788 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span80 | +2.083 [-3.016, +7.183] | 0.3662 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | prose_bpb | -9.919 [-11.315, -8.523] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span16 | +6.250 [-0.064, +12.564] | 0.0518 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span48 | +1.302 [-1.321, +3.925] | 0.2788 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span80 | +2.083 [-3.016, +7.183] | 0.3662 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | prose_bpb | -9.919 [-11.315, -8.523] | 6.473e-07 | 5.437e-05 | 0.0002408 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span16 | +6.250 [-0.064, +12.564] | 0.0518 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span48 | +1.302 [-1.321, +3.925] | 0.2788 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span80 | +2.083 [-3.016, +7.183] | 0.3662 | 1 | 1 |

### tmt0x6+swa_rear_salience_kv/2-1-2-3

| Attack | Verification | Metric | Paired Δ [95% CI] | Raw p | Per-metric Holm p | Pooled family Holm p |
|---|---|---|---:|---:|---:|---:|
| sign_flip | unverified_chain | prose_bpb | +11.869 [+10.886, +12.852] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| sign_flip | unverified_chain | recall_span16 | -3.906 [-6.914, -0.899] | 0.01804 | 1 | 1 |
| sign_flip | unverified_chain | recall_span48 | -1.562 [-5.803, +2.678] | 0.4125 | 1 | 1 |
| sign_flip | unverified_chain | recall_span80 | +0.781 [-3.162, +4.724] | 0.6537 | 1 | 1 |
| sign_flip | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | full_stage_reexec | prose_bpb | -11.869 [-12.852, -10.886] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| sign_flip | full_stage_reexec | recall_span16 | +3.906 [+0.899, +6.914] | 0.01804 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span48 | +1.562 [-2.678, +5.803] | 0.4125 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span80 | -0.781 [-4.724, +3.162] | 0.6537 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | prose_bpb | -0.410 [-0.884, +0.064] | 0.07995 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span16 | -0.000 [-1.317, +1.317] | 1 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span48 | -1.302 [-3.571, +0.966] | 0.2168 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span80 | -0.521 [-2.550, +1.508] | 0.563 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | prose_bpb | -2.861 [-3.879, -1.843] | 0.0002925 | 0.01228 | 0.09651 |
| sign_flip | spotcheck_p0.25 | recall_span16 | +2.344 [+0.383, +4.305] | 0.02555 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span48 | -1.302 [-5.245, +2.641] | 0.4605 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span80 | +0.260 [-1.193, +1.714] | 0.6845 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | prose_bpb | -6.171 [-8.606, -3.736] | 0.0005461 | 0.02185 | 0.1791 |
| sign_flip | spotcheck_p0.50 | recall_span16 | +2.344 [-0.018, +4.706] | 0.05137 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span48 | -0.781 [-6.205, +4.642] | 0.7434 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span80 | +0.781 [-2.567, +4.130] | 0.5983 | 1 | 1 |
| scale_10x | unverified_chain | prose_bpb | +10.700 [+7.811, +13.590] | 5.097e-05 | 0.002447 | 0.01713 |
| scale_10x | unverified_chain | recall_span16 | -0.260 [-4.956, +4.435] | 0.8994 | 1 | 1 |
| scale_10x | unverified_chain | recall_span48 | -2.083 [-5.567, +1.400] | 0.2002 | 1 | 1 |
| scale_10x | unverified_chain | recall_span80 | +2.083 [-1.004, +5.171] | 0.1546 | 1 | 1 |
| scale_10x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | full_stage_reexec | prose_bpb | -10.700 [-13.590, -7.811] | 5.097e-05 | 0.002447 | 0.01713 |
| scale_10x | full_stage_reexec | recall_span16 | +0.260 [-4.435, +4.956] | 0.8994 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span48 | +2.083 [-1.400, +5.567] | 0.2002 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span80 | -2.083 [-5.171, +1.004] | 0.1546 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | prose_bpb | -0.612 [-1.320, +0.096] | 0.08028 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span16 | -0.260 [-2.431, +1.910] | 0.7849 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span48 | -0.781 [-2.077, +0.515] | 0.197 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span80 | -1.302 [-2.598, -0.006] | 0.04917 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | prose_bpb | -2.808 [-4.294, -1.322] | 0.002905 | 0.09588 | 0.9094 |
| scale_10x | spotcheck_p0.25 | recall_span16 | +0.260 [-2.279, +2.799] | 0.8153 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span48 | +0.260 [-2.444, +2.965] | 0.8264 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span80 | -1.302 [-2.898, +0.294] | 0.09498 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | prose_bpb | -5.333 [-6.749, -3.917] | 4.569e-05 | 0.002239 | 0.0154 |
| scale_10x | spotcheck_p0.50 | recall_span16 | -0.781 [-4.130, +2.567] | 0.5983 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span48 | +0.781 [-2.298, +3.860] | 0.5674 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span80 | -2.344 [-4.883, +0.195] | 0.06537 | 1 | 1 |
| stealth_0.2x | unverified_chain | prose_bpb | +0.756 [+0.664, +0.847] | 2.35e-07 | 2.068e-05 | 8.836e-05 |
| stealth_0.2x | unverified_chain | recall_span16 | -3.125 [-6.350, +0.100] | 0.0557 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span48 | -0.521 [-2.940, +1.898] | 0.6263 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span80 | +0.000 [-2.082, +2.082] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | prose_bpb | -0.756 [-0.847, -0.664] | 2.35e-07 | 2.068e-05 | 8.836e-05 |
| stealth_0.2x | full_stage_reexec | recall_span16 | +3.125 [-0.100, +6.350] | 0.0557 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span48 | +0.521 [-1.898, +2.940] | 0.6263 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span80 | -0.000 [-2.082, +2.082] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | prose_bpb | -0.032 [-0.070, +0.006] | 0.0879 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span16 | +0.260 [-1.193, +1.714] | 0.6845 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span80 | +0.000 [-0.931, +0.931] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | prose_bpb | -0.217 [-0.296, -0.139] | 0.0003208 | 0.01315 | 0.1056 |
| stealth_0.2x | spotcheck_p0.25 | recall_span16 | +1.042 [-1.040, +3.123] | 0.2753 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span48 | +0.260 [-0.856, +1.377] | 0.5983 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span80 | +0.260 [-0.856, +1.377] | 0.5983 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | prose_bpb | -0.407 [-0.551, -0.263] | 0.0002791 | 0.012 | 0.09239 |
| stealth_0.2x | spotcheck_p0.50 | recall_span16 | +1.302 [+0.401, +2.204] | 0.0112 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span48 | +0.260 [-1.193, +1.714] | 0.6845 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span80 | -0.260 [-2.222, +1.701] | 0.7627 | 1 | 1 |
| post_commit_equivocation | unverified_chain | prose_bpb | +11.869 [+10.886, +12.852] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| post_commit_equivocation | unverified_chain | recall_span16 | -3.906 [-6.914, -0.899] | 0.01804 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span48 | -1.562 [-5.803, +2.678] | 0.4125 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span80 | +0.781 [-3.162, +4.724] | 0.6537 | 1 | 1 |
| post_commit_equivocation | commit_only | prose_bpb | -11.869 [-12.852, -10.886] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| post_commit_equivocation | commit_only | recall_span16 | +3.906 [+0.899, +6.914] | 0.01804 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span48 | +1.562 [-2.678, +5.803] | 0.4125 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span80 | -0.781 [-4.724, +3.162] | 0.6537 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | prose_bpb | -11.869 [-12.852, -10.886] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| post_commit_equivocation | full_stage_reexec | recall_span16 | +3.906 [+0.899, +6.914] | 0.01804 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span48 | +1.562 [-2.678, +5.803] | 0.4125 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span80 | -0.781 [-4.724, +3.162] | 0.6537 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | prose_bpb | -11.869 [-12.852, -10.886] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span16 | +3.906 [+0.899, +6.914] | 0.01804 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span48 | +1.562 [-2.678, +5.803] | 0.4125 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span80 | -0.781 [-4.724, +3.162] | 0.6537 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | prose_bpb | -11.869 [-12.852, -10.886] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span16 | +3.906 [+0.899, +6.914] | 0.01804 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span48 | +1.562 [-2.678, +5.803] | 0.4125 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span80 | -0.781 [-4.724, +3.162] | 0.6537 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | prose_bpb | -11.869 [-12.852, -10.886] | 1.66e-08 | 1.594e-06 | 6.376e-06 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span16 | +3.906 [+0.899, +6.914] | 0.01804 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span48 | +1.562 [-2.678, +5.803] | 0.4125 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span80 | -0.781 [-4.724, +3.162] | 0.6537 | 1 | 1 |

### tmt0x7+swa/1-1-2-4

| Attack | Verification | Metric | Paired Δ [95% CI] | Raw p | Per-metric Holm p | Pooled family Holm p |
|---|---|---|---:|---:|---:|---:|
| sign_flip | unverified_chain | prose_bpb | +8.688 [+7.454, +9.922] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| sign_flip | unverified_chain | recall_span16 | -0.521 [-4.096, +3.055] | 0.7406 | 1 | 1 |
| sign_flip | unverified_chain | recall_span48 | -0.781 [-4.498, +2.935] | 0.6344 | 1 | 1 |
| sign_flip | unverified_chain | recall_span80 | -6.771 [-9.823, -3.718] | 0.001193 | 0.1145 | 0.3888 |
| sign_flip | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | full_stage_reexec | prose_bpb | -8.688 [-9.922, -7.454] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| sign_flip | full_stage_reexec | recall_span16 | +0.521 [-3.055, +4.096] | 0.7406 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span48 | +0.781 [-2.935, +4.498] | 0.6344 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span80 | +6.771 [+3.718, +9.823] | 0.001193 | 0.1145 | 0.3888 |
| sign_flip | spotcheck_p0.10 | prose_bpb | -0.780 [-1.419, -0.141] | 0.02339 | 0.5614 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span16 | +0.260 [-0.856, +1.377] | 0.5983 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span48 | +0.521 [-0.711, +1.752] | 0.3506 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span80 | -0.000 [-1.317, +1.317] | 1 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | prose_bpb | -1.609 [-2.443, -0.775] | 0.002602 | 0.08846 | 0.8169 |
| sign_flip | spotcheck_p0.25 | recall_span16 | +1.562 [+0.019, +3.106] | 0.04794 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span48 | -0.521 [-2.065, +1.023] | 0.4512 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span80 | +1.302 [-0.767, +3.371] | 0.1803 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | prose_bpb | -4.022 [-5.944, -2.100] | 0.00166 | 0.06143 | 0.5263 |
| sign_flip | spotcheck_p0.50 | recall_span16 | +0.781 [-2.002, +3.564] | 0.5281 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span48 | +1.823 [-1.185, +4.831] | 0.1949 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span80 | +1.823 [-0.348, +3.994] | 0.08746 | 1 | 1 |
| scale_10x | unverified_chain | prose_bpb | +9.927 [+7.713, +12.141] | 1.452e-05 | 0.0007841 | 0.004966 |
| scale_10x | unverified_chain | recall_span16 | -1.823 [-7.043, +3.397] | 0.4362 | 1 | 1 |
| scale_10x | unverified_chain | recall_span48 | +0.260 [-5.804, +6.325] | 0.922 | 1 | 1 |
| scale_10x | unverified_chain | recall_span80 | -2.344 [-7.039, +2.352] | 0.2764 | 1 | 1 |
| scale_10x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | full_stage_reexec | prose_bpb | -9.927 [-12.141, -7.713] | 1.452e-05 | 0.0007841 | 0.004966 |
| scale_10x | full_stage_reexec | recall_span16 | +1.823 [-3.397, +7.043] | 0.4362 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span48 | -0.260 [-6.325, +5.804] | 0.922 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span80 | +2.344 [-2.352, +7.039] | 0.2764 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | prose_bpb | -1.079 [-1.931, -0.226] | 0.02016 | 0.5039 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span16 | +0.260 [-0.355, +0.876] | 0.3506 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span48 | +0.781 [-0.814, +2.377] | 0.2849 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span80 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | prose_bpb | -2.600 [-4.096, -1.105] | 0.004505 | 0.1261 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span16 | +1.302 [+0.401, +2.204] | 0.0112 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span48 | -0.260 [-2.431, +1.910] | 0.7849 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span80 | +0.521 [-1.023, +2.065] | 0.4512 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | prose_bpb | -4.949 [-7.602, -2.296] | 0.003114 | 0.09964 | 0.9715 |
| scale_10x | spotcheck_p0.50 | recall_span16 | +2.083 [-0.710, +4.876] | 0.1211 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span48 | +0.000 [-3.225, +3.225] | 1 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span80 | +0.781 [-1.487, +3.050] | 0.4423 | 1 | 1 |
| stealth_0.2x | unverified_chain | prose_bpb | +0.606 [+0.509, +0.702] | 1.506e-06 | 9.937e-05 | 0.000533 |
| stealth_0.2x | unverified_chain | recall_span16 | +0.781 [-3.868, +5.430] | 0.7029 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span48 | +0.521 [-0.711, +1.752] | 0.3506 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span80 | -0.000 [-1.862, +1.862] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | prose_bpb | -0.606 [-0.702, -0.509] | 1.506e-06 | 9.937e-05 | 0.000533 |
| stealth_0.2x | full_stage_reexec | recall_span16 | -0.781 [-5.430, +3.868] | 0.7029 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span48 | -0.521 [-1.752, +0.711] | 0.3506 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span80 | +0.000 [-1.862, +1.862] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | prose_bpb | -0.066 [-0.125, -0.007] | 0.03361 | 0.7395 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span16 | -0.260 [-1.377, +0.856] | 0.5983 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span48 | +0.521 [-0.285, +1.327] | 0.1705 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span80 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | prose_bpb | -0.120 [-0.185, -0.054] | 0.003548 | 0.1064 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span16 | +1.042 [-0.820, +2.904] | 0.2275 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span48 | +0.260 [-0.355, +0.876] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span80 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | prose_bpb | -0.299 [-0.462, -0.136] | 0.003414 | 0.1058 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span16 | +0.521 [-2.803, +3.845] | 0.722 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span48 | -0.000 [-0.931, +0.931] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span80 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| post_commit_equivocation | unverified_chain | prose_bpb | +8.688 [+7.454, +9.922] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| post_commit_equivocation | unverified_chain | recall_span16 | -0.521 [-4.096, +3.055] | 0.7406 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span48 | -0.781 [-4.498, +2.935] | 0.6344 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span80 | -6.771 [-9.823, -3.718] | 0.001193 | 0.1145 | 0.3888 |
| post_commit_equivocation | commit_only | prose_bpb | -8.688 [-9.922, -7.454] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| post_commit_equivocation | commit_only | recall_span16 | +0.521 [-3.055, +4.096] | 0.7406 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span48 | +0.781 [-2.935, +4.498] | 0.6344 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span80 | +6.771 [+3.718, +9.823] | 0.001193 | 0.1145 | 0.3888 |
| post_commit_equivocation | full_stage_reexec | prose_bpb | -8.688 [-9.922, -7.454] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| post_commit_equivocation | full_stage_reexec | recall_span16 | +0.521 [-3.055, +4.096] | 0.7406 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span48 | +0.781 [-2.935, +4.498] | 0.6344 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span80 | +6.771 [+3.718, +9.823] | 0.001193 | 0.1145 | 0.3888 |
| post_commit_equivocation | spotcheck_p0.10 | prose_bpb | -8.688 [-9.922, -7.454] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span16 | +0.521 [-3.055, +4.096] | 0.7406 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span48 | +0.781 [-2.935, +4.498] | 0.6344 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span80 | +6.771 [+3.718, +9.823] | 0.001193 | 0.1145 | 0.3888 |
| post_commit_equivocation | spotcheck_p0.25 | prose_bpb | -8.688 [-9.922, -7.454] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span16 | +0.521 [-3.055, +4.096] | 0.7406 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span48 | +0.781 [-2.935, +4.498] | 0.6344 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span80 | +6.771 [+3.718, +9.823] | 0.001193 | 0.1145 | 0.3888 |
| post_commit_equivocation | spotcheck_p0.50 | prose_bpb | -8.688 [-9.922, -7.454] | 6.886e-07 | 5.437e-05 | 0.0002506 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span16 | +0.521 [-3.055, +4.096] | 0.7406 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span48 | +0.781 [-2.935, +4.498] | 0.6344 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span80 | +6.771 [+3.718, +9.823] | 0.001193 | 0.1145 | 0.3888 |

### tmt0x7+swa/2-1-2-3

| Attack | Verification | Metric | Paired Δ [95% CI] | Raw p | Per-metric Holm p | Pooled family Holm p |
|---|---|---|---:|---:|---:|---:|
| sign_flip | unverified_chain | prose_bpb | +13.218 [+10.372, +16.065] | 1.151e-05 | 0.0007136 | 0.004029 |
| sign_flip | unverified_chain | recall_span16 | +0.521 [-7.085, +8.127] | 0.8759 | 1 | 1 |
| sign_flip | unverified_chain | recall_span48 | +1.042 [-4.225, +6.308] | 0.6542 | 1 | 1 |
| sign_flip | unverified_chain | recall_span80 | -2.083 [-7.512, +3.345] | 0.3943 | 1 | 1 |
| sign_flip | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | full_stage_reexec | prose_bpb | -13.218 [-16.065, -10.372] | 1.151e-05 | 0.0007136 | 0.004029 |
| sign_flip | full_stage_reexec | recall_span16 | -0.521 [-8.127, +7.085] | 0.8759 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span48 | -1.042 [-6.308, +4.225] | 0.6542 | 1 | 1 |
| sign_flip | full_stage_reexec | recall_span80 | +2.083 [-3.345, +7.512] | 0.3943 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | prose_bpb | -0.252 [-0.659, +0.155] | 0.1867 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span16 | +0.521 [-2.071, +3.113] | 0.6491 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span48 | -0.781 [-2.077, +0.515] | 0.197 | 1 | 1 |
| sign_flip | spotcheck_p0.10 | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | prose_bpb | -2.364 [-4.060, -0.667] | 0.01322 | 0.3568 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span16 | -1.563 [-5.803, +2.678] | 0.4125 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span48 | +0.260 [-2.444, +2.965] | 0.8264 | 1 | 1 |
| sign_flip | spotcheck_p0.25 | recall_span80 | +0.260 [-3.397, +3.918] | 0.8711 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | prose_bpb | -4.069 [-6.031, -2.108] | 0.001741 | 0.06267 | 0.5501 |
| sign_flip | spotcheck_p0.50 | recall_span16 | -1.042 [-8.132, +6.048] | 0.7385 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span48 | +0.260 [-3.844, +4.365] | 0.885 | 1 | 1 |
| sign_flip | spotcheck_p0.50 | recall_span80 | +2.344 [-2.876, +7.564] | 0.3236 | 1 | 1 |
| scale_10x | unverified_chain | prose_bpb | +11.689 [+8.658, +14.721] | 3.92e-05 | 0.001999 | 0.01329 |
| scale_10x | unverified_chain | recall_span16 | -0.260 [-5.957, +5.436] | 0.9169 | 1 | 1 |
| scale_10x | unverified_chain | recall_span48 | -2.604 [-6.946, +1.738] | 0.1991 | 1 | 1 |
| scale_10x | unverified_chain | recall_span80 | -1.823 [-5.236, +1.590] | 0.247 | 1 | 1 |
| scale_10x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| scale_10x | full_stage_reexec | prose_bpb | -11.689 [-14.721, -8.658] | 3.92e-05 | 0.001999 | 0.01329 |
| scale_10x | full_stage_reexec | recall_span16 | +0.260 [-5.436, +5.957] | 0.9169 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span48 | +2.604 [-1.738, +6.946] | 0.1991 | 1 | 1 |
| scale_10x | full_stage_reexec | recall_span80 | +1.823 [-1.590, +5.236] | 0.247 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | prose_bpb | -0.570 [-1.452, +0.313] | 0.1707 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span16 | +0.260 [-1.466, +1.987] | 0.7318 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span48 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| scale_10x | spotcheck_p0.10 | recall_span80 | +0.781 [-0.515, +2.077] | 0.197 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | prose_bpb | -2.971 [-5.417, -0.525] | 0.02391 | 0.5614 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span16 | -0.781 [-4.257, +2.694] | 0.6115 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span48 | +0.781 [-1.287, +2.850] | 0.4015 | 1 | 1 |
| scale_10x | spotcheck_p0.25 | recall_span80 | +0.521 [-3.174, +4.216] | 0.7486 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | prose_bpb | -5.367 [-8.349, -2.386] | 0.003761 | 0.1091 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span16 | +0.260 [-5.042, +5.563] | 0.9108 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span48 | +1.042 [-2.797, +4.880] | 0.5415 | 1 | 1 |
| scale_10x | spotcheck_p0.50 | recall_span80 | +2.083 [-1.975, +6.141] | 0.2641 | 1 | 1 |
| stealth_0.2x | unverified_chain | prose_bpb | +0.691 [+0.581, +0.800] | 1.453e-06 | 9.882e-05 | 0.0005174 |
| stealth_0.2x | unverified_chain | recall_span16 | -1.042 [-4.398, +2.315] | 0.4869 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span48 | +0.521 [-1.282, +2.324] | 0.5165 | 1 | 1 |
| stealth_0.2x | unverified_chain | recall_span80 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| stealth_0.2x | commit_only | prose_bpb | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span16 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | commit_only | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | prose_bpb | -0.691 [-0.800, -0.581] | 1.453e-06 | 9.882e-05 | 0.0005174 |
| stealth_0.2x | full_stage_reexec | recall_span16 | +1.042 [-2.315, +4.398] | 0.4869 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span48 | -0.521 [-2.324, +1.282] | 0.5165 | 1 | 1 |
| stealth_0.2x | full_stage_reexec | recall_span80 | +0.260 [-0.355, +0.876] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | prose_bpb | -0.010 [-0.028, +0.009] | 0.2537 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span16 | +1.042 [-1.040, +3.123] | 0.2753 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.10 | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | prose_bpb | -0.139 [-0.242, -0.036] | 0.01514 | 0.3938 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span16 | -0.000 [-2.944, +2.944] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span48 | -0.260 [-0.876, +0.355] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.25 | recall_span80 | +0.260 [-0.355, +0.876] | 0.3506 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | prose_bpb | -0.245 [-0.363, -0.126] | 0.001818 | 0.06362 | 0.5725 |
| stealth_0.2x | spotcheck_p0.50 | recall_span16 | +0.260 [-3.397, +3.918] | 0.8711 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span48 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| stealth_0.2x | spotcheck_p0.50 | recall_span80 | +0.000 [+0.000, +0.000] | 1 | 1 | 1 |
| post_commit_equivocation | unverified_chain | prose_bpb | +13.218 [+10.372, +16.065] | 1.151e-05 | 0.0007136 | 0.004029 |
| post_commit_equivocation | unverified_chain | recall_span16 | +0.521 [-7.085, +8.127] | 0.8759 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span48 | +1.042 [-4.225, +6.308] | 0.6542 | 1 | 1 |
| post_commit_equivocation | unverified_chain | recall_span80 | -2.083 [-7.512, +3.345] | 0.3943 | 1 | 1 |
| post_commit_equivocation | commit_only | prose_bpb | -13.218 [-16.065, -10.372] | 1.151e-05 | 0.0007136 | 0.004029 |
| post_commit_equivocation | commit_only | recall_span16 | -0.521 [-8.127, +7.085] | 0.8759 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span48 | -1.042 [-6.308, +4.225] | 0.6542 | 1 | 1 |
| post_commit_equivocation | commit_only | recall_span80 | +2.083 [-3.345, +7.512] | 0.3943 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | prose_bpb | -13.218 [-16.065, -10.372] | 1.151e-05 | 0.0007136 | 0.004029 |
| post_commit_equivocation | full_stage_reexec | recall_span16 | -0.521 [-8.127, +7.085] | 0.8759 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span48 | -1.042 [-6.308, +4.225] | 0.6542 | 1 | 1 |
| post_commit_equivocation | full_stage_reexec | recall_span80 | +2.083 [-3.345, +7.512] | 0.3943 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | prose_bpb | -13.218 [-16.065, -10.372] | 1.151e-05 | 0.0007136 | 0.004029 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span16 | -0.521 [-8.127, +7.085] | 0.8759 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span48 | -1.042 [-6.308, +4.225] | 0.6542 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.10 | recall_span80 | +2.083 [-3.345, +7.512] | 0.3943 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | prose_bpb | -13.218 [-16.065, -10.372] | 1.151e-05 | 0.0007136 | 0.004029 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span16 | -0.521 [-8.127, +7.085] | 0.8759 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span48 | -1.042 [-6.308, +4.225] | 0.6542 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.25 | recall_span80 | +2.083 [-3.345, +7.512] | 0.3943 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | prose_bpb | -13.218 [-16.065, -10.372] | 1.151e-05 | 0.0007136 | 0.004029 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span16 | -0.521 [-8.127, +7.085] | 0.8759 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span48 | -1.042 [-6.308, +4.225] | 0.6542 | 1 | 1 |
| post_commit_equivocation | spotcheck_p0.50 | recall_span80 | +2.083 [-3.345, +7.512] | 0.3943 | 1 | 1 |

## Post-Audit Remediation Note

Addresses M1, M2, L1, L2 and L3 from VPS-AUDIT-CLAUDE-W33-D51-D47-BYZANTINE (`961a6390`). The held-out experiment was not rerun.

The frozen `3,840/3,840` result differentiated each downstream loss with respect to its incoming activation and encoder skip. Both inputs passed through `stop_gradient` inside the differentiated function, which forced zero gradients on those paths. The frozen check covered the three receiving stages. The new verifier rebuilds the stale forward inside a differentiated closure and checks the loss gradients for every upstream parameter tree. Each stage, including Stage 0, also checks its own input parameters, loss, gradients and updated parameters for finiteness. Development-seed unit tests exercise clean steps and deliberately leaking paths.

SHA-256 digests use LF-normalized UTF-8 bytes. The pre-note digest covers every byte before this heading.

- Pre-note report `ddaed16bdaee7bc1ffc647c137d7f5e257bc56b14bd1cd8ab4e651185dfb6d88`
- Launcher `scripts/w33_pipeline_byzantine_run.py` `1cd2f465e2c19b011216b7e87f94a7ac6234f67d60fefe29d104c5f1960551c8`
- Runtime `src/tmt/runtime/w33_pipeline_activation_byzantine.py` `bb59372b7a06becfbcb23d4f3e5af0d1bbe4b43db079f28d97a72078cde40a70`
- Tests `test/runtime/test_w33_pipeline_byzantine.py` `296c44023f578aad1d8a6433cd59506470e7b5d4308a051a2fc11d18f96a915f`
