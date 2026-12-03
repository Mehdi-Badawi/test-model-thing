# Wave 46 preregistration · D#41 × I#48 × D#52

Wave 46 starts at Showcase commit `431ee975883915220a5d00706916644236229444`. Wave 45 (`91313a92`) reported 67.06% beyond-window recall for soft end-to-end KV versus 27.31% for hard end-to-end KV, with Holm p = 0.0505166 across eight seeds. Soft recall ranged from 28.12% to 81.51%. Wave 46 tests soft KV on a unified key alphabet and measures whether stabilized soft KV clears that significance barrier and reduces seed variance.

## Episodes

Each seeded 177-byte episode samples a uniform permutation of A–P. The first four letters are targets and the remaining twelve are decoys. Each letter has probability 0.25 of being a target. A target binding is `K:V` and a decoy binding is `K;V`. All values use W/X/Y/Z. The query fixes one current target binding's distance to the final `?K`. Sample two stale write positions at least 24 bytes before that binding, leaving space after them for all 16 current bindings on the same nonoverlapping three-byte grid. The other 15 current positions are exchangeable across target and decoy roles. The repeated key is an intrinsic cue of the revision task. Each episode has two genuine revisions whose stale values differ and precede all current writes. Eighteen bound and twelve unbound W/X/Y/Z bytes compete for eight slots. On half the probes, the queried key was revised.

Score 128 balanced four-choice probes per seed and lag (16, 48, 80, 128). Beyond-window recall averages @48, @80 and @128. Pool revised-key probes across lags for latest-of-four, stale-of-four and latest-of-two. Ties favor the lower value index. Chance is 25% for four choices and 50% for two. Use independent training and evaluation PRNG streams and lag jitter of ±4, ±8, ±8 and ±8, respectively.

## Model arms and training

| Arm | Reader | Auxiliary teacher labels |
| --- | --- | --- |
| `pure_gdn` | Two GDN blocks without a reader | 0 |
| `tmt0_global_attn` | Two TMT-0 blocks plus causal global attention | 0 |
| `gdn_salience_kv_e2e` | One GDN block plus hard append top-eight KV | 0 |
| `gdn_soft_kv_e2e` | One GDN block plus Wave 45 soft eight-slot KV | 0 |
| `gdn_soft_kv_e2e_ortho_bal` | One GDN block plus stabilized soft eight-slot KV | 0 |
| `gdn_salience_kv_sup_inplace` | One GDN block plus hard in-place top-eight KV | Balanced salience BCE and address CE |

All arms optimize recall CE with weight 1 and prose next-byte CE with weight 2.5. The supervised arm adds address CE over the eighteen bound positions and balanced salience BCE with the four latest target writes positive. Each auxiliary loss has weight 1. Readers can observe the current byte and the previous two bytes to encode a three-byte binding. The key projection combines the current token with a projection of the normalized sum of the older embedding and half the previous embedding. The salience or gate projection sees the current and preceding byte. The encoder's existing previous embedding and the reader's existing 24-float carry store the two needed embeddings. Global attention has one learned output scale initialized to 1 to fit the parameter budget with the stabilized arm's additional scalar. Both total and backbone spreads must be at most 2%, calculated as (maximum − minimum) / minimum.

The hard readers compare quantized salience ranks (increments of 1/1024 after clipping to ±32), with ties favoring new offers. The in-place arm replaces the matching slot when cosine exceeds 0.80 after admission, or the weakest slot otherwise. Hard and global readers use a 0.004 per-byte age penalty. The two soft arms weight the current-token key contribution by 0.25. They use continuous erase/write updates and read from the prefix preceding the offer, with occupancy normalization, a log-occupancy read bias and a zero null slot.

The Wave 45 soft baseline uses temperature 10 and gate offset −3.5, with eight learned addresses shared with its query projection. The stabilized arm uses fixed unit-norm H8 rows padded into ten key dimensions, a learned softplus temperature initialized to 4 and a fixed gate offset of −1.2. Its optional regularizer averages KL to uniform separately over the aggregated write mass of the recall and prose batches. It can use coefficient 0 or 0.02. Calibration uses only seed 11. The first candidate uses zero weight. A 0.02 candidate is reserved for an initial stabilized result below 60% beyond-window recall and is eligible only if it improves stabilized recall and passes the same freeze gates. Evaluate the optional balance only on dev. The stabilized arm must backpropagate to the write projections from the two common CE terms alone.

Use Adam at 0.003, betas 0.9/0.999, epsilon 1e-8 and bias correction disabled. An update uses eight recall episodes and twelve 48-input-byte prose excerpts. Calibration starts at 1,200 updates and may adjust the update count to fit the runtime gate. The final settings and evidence are pinned below.

## Prose

Read source blobs pinned to the Showcase base. Train on the eight source documents enumerated by the runtime and calibrate on `docs/w38b-i15-d52-kg-2hop-clean.md`. The held-out documents are `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md`. Filter overlapping normalized paragraphs and sentences against train and dev and require zero remaining overlap. Wave 46 documents are excluded. Reset state at each paragraph and score from its second byte through LF. Fit byte-unigram and contextual byte-bigram references on train only with add-0.5 smoothing. The held-out corpus must contain 3,363 transitions, with references of 4.849528671 and 4.084264981 BPB respectively.

## Freeze gates and lock

Dev seeds are 11, 22 and 33. Check all 78 untrained cells (13 seeds by six arms) and require all 312 four-choice lag counts to have accuracy strictly below 45%. Use only seed 11 for trained calibration. Require at least one arm to reach 60% beyond-window recall and all arms to beat the dev unigram by 0.50 BPB or more and score strictly below the dev bigram. The four-worker schedule estimate at nice 10 must fall in 1,080–1,560 seconds. Test exact zero future influence and streaming-logit error below 1e-5 in every arm at default initialization and after additive Gaussian noise with σ = 0.5.

The fresh held-out seeds are `9661001, 9661012, 9661023, 9661034, 9661045, 9661056, 9661067, 9661078, 9661089, 9661100`. Freeze the code and evidence before acquiring `/var/tmp/tmt-w46-d41-i48-d52-soft-e2e-nolex/held_out_w46.lock`. Create it exclusively with `O_EXCL|O_NOFOLLOW`, mode 0600, under a 0700 directory, fsync the file and directory, and read the held-out prose only in the process that owns the lock. There is one execution with four workers at nice 10 and no restart after lock acquisition. Journal one row per seed and arm and a terminal run metadata record.

## Paired contrasts and decisions

Use paired, two-sided Student t with df = 9 and α = 0.05. One Holm family covers 72 tests (nine contrasts across eight recall outcomes). A second family covers nine prose BPB tests. Each difference is first arm minus second arm.

| First arm | Second arm |
| --- | --- |
| `gdn_soft_kv_e2e_ortho_bal` | `gdn_salience_kv_e2e` |
| `gdn_soft_kv_e2e_ortho_bal` | `gdn_soft_kv_e2e` |
| `gdn_soft_kv_e2e` | `gdn_salience_kv_e2e` |
| `gdn_salience_kv_e2e` | `pure_gdn` |
| `gdn_soft_kv_e2e` | `pure_gdn` |
| `tmt0_global_attn` | `pure_gdn` |
| `gdn_soft_kv_e2e_ortho_bal` | `tmt0_global_attn` |
| `gdn_salience_kv_sup_inplace` | `gdn_soft_kv_e2e_ortho_bal` |
| `gdn_salience_kv_sup_inplace` | `gdn_salience_kv_e2e` |

A decisive barrier break requires stabilized mean beyond-window recall of at least 60%, a positive difference versus hard E2E and Holm p < 0.05. Call stabilization a variance reduction if the beyond-window sample variance is at least 25% lower than that of the same-cohort Wave 46 soft baseline. Report both SDs and ranges, and compare the Wave 45 range descriptively across the changed generator and cohort. Report the held-out joint threshold for each arm, applying the same recall and reference margins as dev. The orthogonal anchors, temperature and gate are a bundled intervention, so the contrast estimates their combined effect. Report all registered contrasts regardless of outcome.

## Frozen evidence

The initial 1,200-update run reached 73.18% stabilized beyond-window recall and passed both quality gates. Its 1,580.31 s schedule estimate exceeded the cap. The frozen run uses 1,125 updates and balance 0.00 because the initial stabilized result cleared the optional-trial threshold. The follow-up reached 73.44% stabilized beyond-window recall, passed both quality gates and estimated 1,321.66 s.

Controls LF SHA-256 `c15ffba5dc5bac30ed5d229bc840c3bab62d5b99e37e705fb304afe67291a3bb`

Dev LF SHA-256 `e2ce46df5e722c7b91fc358f3e59540c5bf9296374d456f691deaee077b9abac`
