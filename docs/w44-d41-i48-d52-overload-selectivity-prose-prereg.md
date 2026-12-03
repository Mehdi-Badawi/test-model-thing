# Wave 44 preregistration · D#41 × I#48 × D#52

Base commit `431ee975883915220a5d00706916644236229444`. The freeze adds this preregistration, the model, runtime, launcher, and targeted tests. The held-out report is a separate additive commit. Freeze evidence is listed below.

## Arms and supervision

| Arm | Recurrent blocks | Reader | Recall training |
| --- | --- | --- | --- |
| `pure_gdn` | 2 GDN | None | Four-choice CE |
| `gdn_salience_kv_e2e` | 1 GDN | 8-slot SalienceKV | Four-choice CE |
| `gdn_salience_kv_sup` | 1 GDN | 8-slot SalienceKV | Four-choice CE, salience and address CE |
| `tmt0_swa` | 2 TMT-0 | Causal SWA, 32 positions | Four-choice CE |
| `tmt0_swa_salience_kv_sup` | 2 TMT-0 | SWA plus 8-slot SalienceKV | Four-choice CE, salience and address CE |
| `tmt0_global_attn` | 2 TMT-0 | Causal global attention | Four-choice CE |

All arms have the same byte embedding and 257-logit head. Backbone and total parameter spreads are each capped at 2%, computed as (max − min) / min. GDN plus bank trades one GDN block for the reader. The two GDN-bank arms share architecture, matched initialization, evaluation data, and end-to-end objective. The auxiliary arms receive the same labels and objective weights. Auxiliary address CE distinguishes the queried latest write from all 17 other assignments. Balanced binary salience CE marks four current target writes positive and all other positions negative. All arms use recall weight 1 and prose next-byte CE weight 2.5. Auxiliary weights are 1 each.

Each bank ranks every offered token by quantized learned salience and retains the eight highest scores, breaking rank ties toward the newer token. GDN offers the previous token and SWA offers each token as it expires. All attention readers use a fixed 0.004 logit penalty per token of age. Banks share the same learned projections and retention rule. There is no assignment oracle at inference. Discrete bank admission gives no gradient through ranks. The end-to-end arm receives recall and prose gradients through selected candidates and their read weights.

## Recall episodes

An episode contains 177 input bytes and ends in a marked key-only query. Four target keys A–D each have an independently sampled latest value. Two targets have an earlier write sampled from the three alternatives to their current value. Assignment syntax is identical for initial, latest and decoy writes. The current writes occupy shuffled nearby positions spaced three bytes apart. Stale writes precede that group and use variable offsets. Twelve distinct decoy keys E–P each receive one value at independently sampled legal positions. Twelve additional unassigned filler positions also receive values. Exactly 30 W/X/Y/Z occurrences compete with the 8-slot bank in each episode. The target and decoy key alphabets differ, so the task leaves a lexical cue for assignment class. The value alphabet alone cannot resolve admission or revisions.

The 128 probes at each lag (16, 48, 80, 128 bytes from the latest answer token to the query key) are balanced over 4 answers and both overwrite statuses. Chance four-choice accuracy is 25%. The beyond-window metric is the arithmetic mean of @48, @80 and @128. On revised-key probes pooled across lags, record the four-way latest hit rate, the four-way stale selection rate, and the rate of ranking latest ahead of stale in a two-choice read (50% chance). Break logit ties by the lower value index. Training jitters lag by ±4, ±8, ±8 and ±8, respectively.

## Prose and calibration

Corpus files are selected by registered filenames in the runtime and read from the pinned base. Every split uses distinct documents. Extract normalized UTF-8 narrative paragraphs of at least 64 bytes, retain punctuation, and filter overlapping paragraph bytes and exact sentence bytes across splits. Compare case-folded UTF-8 for overlap. Score every transition within each retained paragraph, including its terminating LF, with fresh state per paragraph. Held-out scoring must retain paragraphs from both `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md`. These files are opened only after acquiring `/var/tmp/tmt-w44-d41-i48-d52-overload-selectivity/held_out_w44.lock`. The training-only empirical references are add-0.5 smoothed byte unigram and contextual byte bigram over 256 raw byte outcomes.

Dev seeds are 11, 22, 33. Run untrained controls before any updates for all six arms and all eleven seeds. Every four-way lag accuracy must be strictly below 45%. Calibration trains seed 11 alone. The freeze requires at least one arm to average at least 60% beyond-window recall, and every arm to beat the dev unigram by at least 0.50 BPB and score below the dev bigram. The runtime target is 20–25 minutes on Host R WSL1 CPU at nice 10 with four workers. Ceiling and floor outcomes are reported rather than used as exclusions.

The frozen settings use 1,375 Adam updates, learning rate 0.003, betas 0.9/0.999, epsilon 1e-8 and bias correction off. Each update uses eight recall episodes and twelve 48-input-byte prose excerpts from the training corpus. Training and evaluation PRNG streams are separate. The first seed-11 calibration used 1,100 updates and a fixed age penalty of 0.018. Its strongest arms reached about 99% beyond-window recall and it projected under 20 minutes. The final settings reduce the age penalty to test closer latest–stale score separation and increase the update budget. Repeat all untrained checks before training under the final settings. The held-out seeds are 9443001, 9443012, 9443023, 9443034, 9443045, 9443056, 9443067 and 9443078. One locked execution writes one row per seed and arm, with no restarts after lock acquisition.

## Registered comparisons

Held-out threshold reporting uses the same 60%, 0.50 BPB and strict sub-bigram criteria as development. Report metrics for all arms, including cells that miss the thresholds. Two-sided paired Student-t across eight seeds at α = 0.05. The recall Holm family spans eight metrics (four lags, beyond-window, and three overwrite metrics) for each of the following 11 contrasts. The prose Holm family contains the same 11 contrasts on BPB.

1. Every other arm minus `tmt0_swa` (five contrasts).
2. `gdn_salience_kv_e2e` minus `pure_gdn`.
3. `gdn_salience_kv_sup` minus `gdn_salience_kv_e2e`.
4. `gdn_salience_kv_sup` minus `pure_gdn`.
5. `gdn_salience_kv_sup` minus `tmt0_swa_salience_kv_sup`.
6. `gdn_salience_kv_e2e` minus `tmt0_global_attn`.
7. `tmt0_swa_salience_kv_sup` minus `tmt0_global_attn`.

The paired estimates capture seed variation on shared fixed prose excerpts. Logical peak attention/KV and recurrent bytes count persistent state arrays separately over a 256-byte prose stream. Pooled throughput divides the sum of streamed bytes by the sum of per-cell elapsed seconds. Four-worker Host R contention makes throughput descriptive.

## Freeze evidence

Controls LF SHA-256 `b387e87687dad66435868fb54ba0effcf053ad3255ace5d92d68d0337036de93`

Dev LF SHA-256 `9eed2f57179a5fca19fb6de89f3aead38ca04d252f12bfe338eb7858131ee6fa`
