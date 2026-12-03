# Wave 47 preregistration · D#41 × I#48 × D#52

Wave 47 starts from audited Showcase commit `431ee975883915220a5d00706916644236229444`. Wave 46's stabilized soft bank reached 68.44% beyond-window recall and 11.37% stale selection, versus 96.04% and 0.78% for supervised in-place KV. One stabilized seed reached 23.44%. Wave 47 tests whether label-free content-addressed overwrite can reduce stale reads, improve recall and reduce between-seed variance at the same 768 B persistent attention-state budget.

## Episodes and cohorts

Retain the Wave 46 177-byte generator, evaluation and training random streams. Each episode assigns four target roles uniformly across A–P, with twelve distractor keys, so each letter has target probability 0.25. Target bindings use `K:V` and distractors use `K;V`, with values W/X/Y/Z. Eighteen writes include two earlier versions with different values, and twelve unbound value bytes compete with the bindings for eight slots. The two stale bindings precede all current writes. Other current write positions are exchangeable given the queried binding's lag. The final `?K` queries a revised key on half the probes.

Each seed has 128 balanced probes per lag (16, 48, 80, 128). Beyond-window recall is the mean at 48, 80 and 128. Pool revised probes across all lags for Latest-of-4, Stale-4 and Latest-of-2. Ties favor the lower value index. Training uses lag jitter of ±4, ±8, ±8 and ±8 respectively. Four-choice chance is 25% and two-choice chance is 50%.

Dev seeds are 11, 22 and 33. Only seed 11 is trained during calibration. Held-out recall seeds are `9771001, 9771012, 9771023, 9771034, 9771045, 9771056, 9771067, 9771078, 9771089, 9771100`. Use a paired cohort of ten seeds across all arms.

## Arms

| Arm | Reader | Persistent attention state | Auxiliary teacher labels |
| --- | --- | ---: | --- |
| `pure_gdn` | Two GDN blocks without a reader | 0 B | 0 |
| `tmt0_global_attn` | Two TMT-0 blocks with causal global attention | 20,580 B | 0 |
| `gdn_soft_kv_e2e_ortho` | Wave 46 stabilized Hadamard-routing soft KV | 768 B | 0 |
| `gdn_soft_kv_e2e_ortho_erase` | Static Hadamard routing with a separate learned erase gate | 768 B | 0 |
| `gdn_soft_kv_e2e_keymatch` | Content-addressed overwrite with Hadamard routing for novel keys | 768 B | 0 |
| `gdn_salience_kv_sup_inplace` | Hard in-place top-eight KV | 888 B | Balanced salience BCE and address CE |

All bank arms use one GDN block. Parameter spreads in the backbone and full model must each be below 2.00%, measured as (maximum − minimum) / minimum. Global attention has a learned score scale initialized to one, in addition to Wave 46's output scale, to accommodate the added erase parameter in the parameter budget. Global and hard readers keep the Wave 46 age penalty of 0.004 per byte. The hard in-place reader admits an offer at least as strong as the weakest live slot by quantized salience and replaces a matching slot when cosine exceeds 0.80. Ties favor newer offers.

All three soft arms write weighted key and value sums and a mass per slot, with a one-embedding carry for the older input. They read the bank before the current offer, normalize keys and values by mass, and use a log-mass bias and a zero null slot. The key projection combines a quarter-strength current value contribution with the projected prior key and delimiter context. The orthogonal control uses the Wave 46 fixed H8 anchors, learned softplus temperature initialized to 4, and write gate offset −1.2. Its slot balance coefficient is zero as in frozen Wave 46.

The erase ablation and keymatch arm add an erase gate with its own learned offset initialized to −4.0. It receives the same lexical score as the add gate. For destination probability `d`, add gate `g` and erase gate `e`, the update is `S' = (1 − d*g)(1 − d*e)S + d*g*[k, v, 1]`. The extra erased fraction goes to zero, keeping occupancy in [0, 1]. Static arms route by the Hadamard softmax. Keymatch weights each live slot by `mass * exp(20 * (cosine − 0.82))` using the incoming and live stored unit keys. It computes a novel-key distribution by subtracting `4 * mass` from the Hadamard logits before softmax. It adds the live weights to that distribution and divides by one plus the summed live weights. The two erase arms use the same compiled CPU recurrence for streaming and sequence evaluation, with an explicit reverse pass checked against MLX autodiff. The orthogonal control keeps the Wave 46 affine scan.

All arms optimize terminal recall CE (weight 1) and prose next-byte CE (weight 2.5). Only supervised in-place KV adds the Wave 46 address CE and balanced salience BCE, each with weight 1. Use Adam at 0.003 with betas 0.9/0.999, epsilon 1e-8 and bias correction disabled. Every update uses eight recall episodes and twelve 48-input-byte prose excerpts. Start with Wave 46's 1,125 updates and use only seed 11 to calibrate duration if needed.

## Prose

Read train and dev source blobs from the pinned Showcase tree. Use the same eight train documents and `docs/w38b-i15-d52-kg-2hop-clean.md` dev document as Wave 46. The held-out documents are `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md`. Keep held-out prose sealed until the process owns the single-use lock. Filter normalized paragraphs and sentences for overlap against train and dev. Reset state for each paragraph and score through LF starting at the second byte. Fit add-0.5 byte unigram and contextual bigram on train only. The held-out corpus must contain 3,363 transitions with references of 4.849528671 and 4.084264981 BPB, respectively.

## Freeze and execution gates

Require exact zero future influence and strictly less than 1e-5 stream-versus-sequence logit error for all six arms at initialization and after additive Gaussian trainable-weight perturbation with σ = 0.5. Confirm both parameter spreads and require every untrained four-choice lag rate to remain below 45% across all 78 dev and held-out seed–arm cells. Run the full Wave 47 test module at umasks 0077 and 0022.

On seed 11, at least one label-free soft arm must reach at least 65% beyond-window recall. Every arm must beat the dev bigram and score at least 0.50 BPB below the dev unigram. Schedule the 60 cells in seed–arm order across three workers using measured dev cell times. The estimated wall time must be in [900, 1800] s with nice 10. Pin the controls and calibration artifact hashes in the freeze.

Commit the five preregistration, script, model, runtime and test files on top of the Showcase commit before execution. Run exactly once with three workers under nice 10 in Host R WSL1 with `/root/tmt-venv-cpu/bin/python`. Use `/var/tmp/tmt-w47-d41-i48-d52-keymatch-soft-e2e/held_out_w47.lock`, exclusively created with `O_EXCL|O_NOFOLLOW`, mode 0600, in a 0700 directory. Fsync the lock, journal and directory. Journal one entry per seed and arm and a terminal run metadata record. Audit the canonical journal and statistical summary independently.

## Paired contrasts

Use two-sided paired Student t with df = 9 and α = 0.05. Apply Holm across 40 recall tests (five contrasts by four lags, beyond-window recall and three overwrite metrics) and separately across five prose BPB tests. Compute first arm minus second arm.

| First arm | Second arm |
| --- | --- |
| Keymatch | Ortho |
| Keymatch | Ortho erase |
| Keymatch | Global attention |
| Keymatch | Supervised in-place |
| Ortho erase | Ortho |

Assess the primary mechanism with corrected contrasts for beyond-window recall, Latest-of-4 and Stale-4 versus both static soft arms. Report all registered outcomes regardless of direction or significance. Compare per-seed sample SD, ranges and keymatch-to-control variance ratios descriptively. Report the prose reference margins, persistent bytes, throughputs and parameter counts for all six arms.

## Frozen evidence

The final seed-11 calibration uses 1,125 updates. Ortho reached 73.44% beyond-window recall and reproduced Wave 46's calibration results. Ortho erase reached 80.47% and keymatch reached 25.26%. All arms beat the dev bigram and gained at least 1.0552 BPB over the dev unigram. The three-worker estimate was 1,600.60 s. The maximum across all 312 untrained lag counts was 36.72%.

Controls LF SHA-256 `9e248e6c7e03ef9d82bb3b134d30de4c70d1849a745921776d66fedf652b3d52`

Dev LF SHA-256 `d7488e5adf0f5472dda53700db9083ad2ef296aae7ccfe2aaa2b0d94b71d5b7b`
