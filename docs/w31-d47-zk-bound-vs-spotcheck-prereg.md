# Wave 31 / D#47 preregistration: ZK-bound gradient verification vs committed Freivalds-style checks vs `p_audit` spot checks

Status: frozen before the held-out run. Code: `src/tmt/runtime/w31_d47_zk_bound_benchmark.py`; launcher `scripts/w31_d47_run.py`; report `scripts/w31_d47_report.py`.

## Question (D#47, `doctor112-1`, 2026-12-02)

A ZK proof must express the training step inside the proof system, bound to `(weights, inputs, submitted gradient)`. What is the arithmetic/constraint overhead and its scaling with width (`dim` 64/128/256) versus (a) hash commitments, (b) a Fiat-Shamir random-projection check, (c) `p_audit` deterministic replica spot checks?

## Honest scope

* **Executed and measured:** fixed-point (`2^-20`, `int64`) step reference of the real `tmt0` and `gdn` backbones (2 layers); SHA-256 commitments to `(weights_hash, batch_hash, grad_hash)`; exact replica re-execution (the relation a ZK circuit would assert); a forward-mode-JVP projection check with Fiat-Shamir directions; `p_audit` coin audits; verifier wall-clock via per-cell microbenchmarks.
* **Analytic only:** constraint counts (`step_arithmetic`, gate model documented in its docstring), witness bytes (8 B per wire), and the witness-based Freivalds MACs (`witness_freivalds_macs`, NOT executed; it assumes a trusted committed witness and per-layer chain checks).
* **Not built:** no proof system, prover, or succinct verifier. `full_backprop_zk_bound` is the exact relation check; its "constraints" are a count, not a prover time.
* The projection check runs in float32 with a tolerance, so its soundness is statistical, not a finite-field Schwartz-Zippel bound. Spot-check detection is probabilistic by construction (`1-(1-p)^r` over `r` poisoned rounds). Only `commit_only` equivocation detection and the exact relation check are deterministic.
* The data-availability assumption: batches are a public deterministic function of `(seed, round, client)`, so an auditor can re-execute. A real ZK setting would hide inputs; that is not modelled.

## Design

* Backbones `tmt0`, `gdn` (2 layers, `gdn` heads 2 rank 4) x `dim` in {64, 128, 256}; 30 cells = 5 seeds x 2 x 3.
* Federated simulation: 3 clients (2 honest, 1 attacker), 8 rounds, 3 prose sequences per client batch, mean of accepted gradients, global-norm clip 2.0, SGD lr 0.3. Eval: BPB on 8 held-out prose docs (2 sentences each) after the last round.
* Mechanisms: `unverified_mean`, `commit_only`, `full_backprop_zk_bound`, `freivalds_k4`, `freivalds_k16`, `spotcheck_p0.10/0.25/0.50` (audit coins independent per seed, cell, mechanism, attack, round, client).
* Attacks: `benign`, `sign_flip`, `scale_10x`, `stealth_poison_0.2x` (negate the largest coordinates until 20% of each leaf's energy is flipped: norm exactly preserved, cosine ~0.6, passes norm screens), `post_commit_equivocation` (commit the honest hash, submit the sign-flipped gradient).
* Freivalds rejection: any of the first `k` projections with `|<u,g> - JVP| / sqrt(sum (u g)^2) > 0.01`.
* Dev seeds (11, 22, 33); held-out seeds (28701, 28712, 28723, 28734, 28745), single attempt via `O_EXCL` lock, `--out` refusal guard, `df=4` paired Student-t with Holm over 10 comparisons per family (7 vs `unverified_mean` + `zk - freivalds_k16`, `freivalds_k16 - spotcheck_p0.50`, `spotcheck_p0.50 - spotcheck_p0.10`) for each of `detect_rate`, `bpb_under_attack`, `overhead_ratio`.

## Dev calibration (seeds 11, 22, 33; `runs/w31_d47_dev.json`)

* v1 exposed a design flaw: audit coins did not depend on backbone/dim, so pooled cells shared audits and the Wilson interval was too narrow (`p=0.25` failed K4). Coins now include the cell; v2 below. Nothing else was tuned (`lr`, rounds, tolerance kept at first values).
* Honest projection scores max 2.0e-4; poison minimum 0.26 (`scale_10x`, worst cell), so tolerance `0.01` (50x above honest noise, 26x below the weakest poison) is frozen.
* Dev v2: zk 100% detection, 0 false rejections, 0/3528 parity drift; freivalds k4/k16 100%; spot 8.6/22.0/53.0% at `p` = 0.10/0.25/0.50; constraint exponents 1.455 (`tmt0`), 1.386 (`gdn`); overhead vs bare step: commit 1.07x, zk 2.07x, freivalds k4 4.35x, k16 11.28x, spot 1.17/1.32/1.57x. All K clauses passed.

## Preregistered clauses

* **K1** `full_backprop_zk_bound` rejects 100% of every poison round and falsely rejects 0 honest submissions.
* **K2** honest replicas match the quantized step to 0 integer drift (every distinct honest step re-executed independently).
* **K3** `freivalds_k16` detects >= 99% of each commitment-consistent poison with 0 false rejections.
* **K4** realized spot-check detection of commitment-consistent poisons lies in the 99% Wilson interval of `p_audit` for each `p`.
* **K5** fitted log-log exponent of analytic constraints vs `dim` lies in [1.0, 2.0] for both backbones (prediction: ~1.4, between the `V*D` decoder term and the `D^2` block term).
* **K6** the end-to-end projection check is NOT cheaper than re-execution: measured (overhead-1) ratio vs `full_backprop_zk_bound` is > 1 for k=4 and k=16.
* Fail-closed: any parity drift, honest false rejection, or zk miss is recorded in `violations`, and the report script refuses to render.

## Predictions stated in advance

`commit_only` detects only equivocation (25% pooled); a norm-preserving stealth poison is invisible to commitments and to norm screens; spot checks trade detection against overhead roughly as `1 + p`; projection checks need ~k forward-mode passes so k=16 costs ~10x a step; the witness-based Freivalds variant would scale ~linearly in `dim` (exponent ~1.0) but needs a trusted witness.
