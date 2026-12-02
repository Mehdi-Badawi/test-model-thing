# Wave 29 (`I#48` × `I#10` × `D#52`) Preregistration: Content-Addressed KV Memory + Dense Causal SWA vs the Beyond-Window Recall Wall

Run id `R-W29-CLAUDE-I48-D52-CONTENT-ADDRESSED-KV-SWA`. Built on `f8d34e1` (Wave 28 report); no Wave 26/28 file is modified. This file is committed inside the freeze commit, before the single held-out execution.

## Question

Wave 28 showed fixed-lag dilated SWA still hits a `~50–54%` beyond-window recall wall (`@48/@80/@128`) and pays `−41.7 pp` in-window (`@16`) because fixed lag taps cannot hit arbitrary write positions. Does pairing **dense local causal SWA (`W = 24`)** with a **bounded, causal, write-gated KV memory bank (`M ≤ 16` slots)** break the wall while keeping `@16` near ceiling?

## Block (`SalienceKVSWABlock`, `src/tmt/model/salience_kv.py`)

Token `t` attends jointly over the `W = 24` local taps `t − lag` (`lag ∈ [0, 24)`) and `M = 16` bank slots: at most `40` keys per step, `O(T·(W+M))` attention. A token is offered to the bank only after it leaves the local window (usable from step `t + 1`, lag `≥ 24`), so the bank holds strictly past tokens disjoint from the window; the same 2-tap key (`x_j`, `x_{j−1}`), per-tap bias and residual FFN as `CausalSWABlock`. Three bank variants (`kv_mode`):

- `salience` — online exact top-`M` of offered tokens by a learned scalar salience `s_j = w₁·LN(x_j) + w₂·LN(x_{j−1}) + b` (ties: older wins); attention logit to a slot gets `+ log σ(s_j)` (differentiable gate weighting; the selection itself is discrete).
- `slot` — `M` soft-addressed recurrent slots, `slot_m ← (1−α_m) slot_m + α_m (k_j, v_j)`, `α = softmax(W_slot k_j) · σ(w_gate k_j)`; batched path uses the exact closed form of the recurrence.
- `stride` — non-content-addressed control: the latest `16` tokens at absolute positions `j % 8 == 0`.

Verified in unit tests: step-vs-batched parity `≤ 1e-5` (all variants, `W=24, M=16`), exactly `0.0` future-token leakage in the batched and step paths, exact top-`M` equality with a brute-force reference, `≤ 40` attended keys, gradients into the memory parameters, unfilled/corrupted slots contribute exactly `0.0`. The batched training path computes the top-`M` ranks with `O(T²)` *scalar* comparisons per sequence; attention itself gathers only `W + M` rows per step.

## Arms (5, parameter-matched, spread bound `≤ 2%`; default spread `0.24%`)

| Arm | Stack | TMT0 `spread` |
| --- | --- | ---: |
| `tmt0_multiscalex3+swa` | 3 × `tmt0` + dense `swa` (`W=24`) | 96 |
| `tmt0_multiscalex3+dilated_swa` | 3 × `tmt0` + `dilated_swa` (`geometric`, 24 taps) | 96 |
| `tmt0_multiscalex3+swa+stride_kv` | 3 × `tmt0` + `salience_kv` (stride control) | 96 |
| `tmt0_multiscalex3+swa+salience_kv` | 3 × `tmt0` + `salience_kv` (learned) | 96 |
| `tmt0x3+swa+salience_kv` | 3 × `tmt0` + `salience_kv` (learned) | 4 |

Training protocol, token/update budget (`800` updates), spans (`@16/@48/@80/@128`, off-lattice `@51/@75/@99`), prose BPB and train/eval tok/s are exactly Wave 28's (a unit test pins every shared hyperparameter to the Wave 28 default).

## Dev calibration (seeds `11, 22, 33` only; narrow-trunk arm `tmt0x3+swa+salience_kv`)

Rule (stated before the 3-seed comparison; note that seed 11 was run first and seen before the rule was evaluated over all three seeds): pick the bank variant with the highest dev mean recall over spans `{16, 48, 80, 128}`; the learned variant is shared by both `salience_kv` arms. Dev results, 800 updates, default hyperparameters (recall % at `16 / 48 / 80 / 128`):

| Variant | seed 11 | seed 22 | seed 33 | mean (3 seeds) | train tok/s |
| --- | --- | --- | --- | ---: | ---: |
| `salience` | 100 / 95.3 / 88.3 / 79.7 | 100 / 100 / 100 / 100 | 100 / 100 / 99.2 / 97.7 | **96.7** | ~2500–3200 |
| `slot` | 100 / 93.0 / 96.1 / 95.3 | 92.2 / 80.5 / 85.2 / 82.8 | 100 / 92.2 / 91.4 / 90.6 | 91.6 | ~780–1070 |
| `stride` (control, seed 11 only) | 93.0 / 67.2 / 57.8 / 62.5 | – | – | – | ~2700 |

(raw dev artifacts are gitignored under `runs/`.) **Frozen variant: `salience`** (best dev mean and ~3× faster than `slot`). No other hyperparameter was tuned. The dev stride control already reaches `~62%` beyond the window on seed 11, so the control is not weak and the criterion below is deliberately demanding.

## Held-out protocol

- Seeds `(27401, 27412, 27423, 27434, 27445)`: a search of all git history (`git log --all -G`), all refs and every worktree on disk found no prior use (the only hits are this session's own automatic T3 checkpoint refs of the Wave 29 files); disjointness from Wave 25/26/28 and dev seeds is unit-tested.
- Single execution behind an `O_EXCL` lock `runs/held_out_w29_i48_d52_kv_swa.lock`; exact-cohort and "all arms" guards in code; output artifact must not pre-exist; frozen defaults only; workers `≤ 3`.
- Statistics: paired Student-*t* (`df = 4`, 95% CI), Holm-Bonferroni within each metric over 7 comparisons: `salience_ms − swa_ms`, `salience_ms − stride`, `salience_narrow − swa_ms`, `salience_narrow − stride` (the four primary contrasts), `salience_ms − dilated`, `salience_narrow − salience_ms`, `stride − swa_ms`. Each arm is also tested against chance per span.

## Preregistered success criterion ("wall broken")

A `salience_kv` arm (evaluated separately for each of the two) passes iff **all** hold: (1) its mean beyond-window recall (`@48/@80/@128`) beats **both** `tmt0_multiscalex3+swa` and the `stride_kv` control with a positive difference and Holm-adjusted `p < 0.05` (`df = 4`); (2) that mean exceeds `60%`; (3) mean `@16` recall `≥ 90%`; (4) prose BPB is not collapsed: mean BPB `≤` that of `tmt0_multiscalex3+swa` `+ 0.10`. The wall is declared broken iff at least one `salience_kv` arm passes all four clauses (computed by `evaluate_criterion`, stored in the artifact). A failure is reported as a failure.
