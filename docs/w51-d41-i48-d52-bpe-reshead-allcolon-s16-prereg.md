# Wave 51 preregistration · D#41 × I#48 × D#52

Wave 51 starts from the audited 52-topic Showcase `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. It combines two earlier results. Wave 48 showed that under a zero-role-cue all-colon task (twelve identical `K:V` bindings competing for eight slots, no semicolon cue anywhere) even label-free orthogonal soft KV fell to 44.71% beyond-window recall in raw bytes (Holm p = 0.489, barrier-break fail). Wave 49 showed that in a real V = 1025 BPE vocabulary a tied residual-adapter head (`gdn_soft_kv_tied_reshead`, 16,848 parameters there) kept 85.76% beyond-window recall with 0/10 collapses and 3.4373 BPB, and was non-inferior to plain tying on prose. Wave 51 asks whether a sixteen-slot bank restores recall in the all-colon BPE setting, and whether the residual-adapter tied head keeps it at about 55% of the untied parameter count. Wave 50 is not on the Showcase and was not read.

## Recall task

Every episode is 177 bytes and all symbols are single BPE tokens. Keys A–H each have one current binding. Four of the eight keys also carry an earlier binding with a different W/X/Y/Z value, so each episode holds twelve bindings: eight current and four revised. Every binding is exactly `K:V`. No semicolon appears in any episode or in the filler, the filler contains no colon, and twelve noise bytes drawn from W/X/Y/Z lie outside the binding spans. The stream ends in `?K` with K uniform over A–H. The colon marks a binding and nothing else: it carries no label for query relevance, staleness or decoy status. No arm receives an auxiliary address, salience or role loss, and no arm receives a teacher of any kind. Training uses answer cross-entropy (weight 3) and prose next-token cross-entropy (weight 2.5, label smoothing 0.1) only.

Evaluation uses 128 four-choice probes per seed per lag, balanced over key × answer × revised-status (two per cell). Lags are 16, 48, 80 and 128 bytes. Beyond-window recall is the mean of lags 48, 80 and 128. Latest-of-four, stale-of-four (Stale-4) and latest-of-two are pooled over the 256 revised probes. Chance is 25% for four choices and 50% for two. Training and evaluation use separate seed-derived PRNG streams. The validator enforces the exact revised-probe versus per-lag hit polytope: pooled revised hits lie between the sum over lags of max(0, hits − 64) and the sum of min(hits, 64).

## Prose and BPE

The tokenizer is a byte-level BPE with 768 merges and V = 1025 (256 bytes, stop token 256, merges 257–1024). It is fit on the eight training documents only, and the reserved bytes A–H, W–Z, `:` and `?` never join a merge. Held-out prose is the two documents `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md`, read from the pinned Showcase blobs, normalized, and filtered against the training and dev prose for paragraph and sentence overlap. Both documents must contribute. Records reset state at each paragraph and every raw byte through LF is scored from the boundary context. Reference scores are training-only add-0.5 byte-unigram and contextual byte-bigram models. The journal records per-document counts, bytes and SHA-256 digests, the corpus digests and the BPE vocabulary, merge count and tokenizer digest. The audit validates all of them.

## Arms

All six arms use the same embedding, GatedDeltaNet block family, losses, optimizer and token episodes.

| Arm | Slots × key dim | Head | Backbone params | Total params | Attention bytes | Auxiliary labels |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `pure_gdn_untied` | none | untied | 1334 | 31087 | 0 | 0 |
| `gdn_hard_kv_s8_untied` | 8 × 10, top-8 hard | untied | 1318 | 31071 | 848 | 0 |
| `gdn_soft_kv_s8_untied` | 8 × 10, Hadamard soft | untied | 1319 | 31072 | 728 | 0 |
| `gdn_soft_kv_s16_untied` | 16 × 16, Hadamard soft | untied | 1739 | 31492 | 2168 | 0 |
| `gdn_soft_kv_s16_tied_full` | 16 × 16, Hadamard soft | plain tied | 1739 | 16117 | 2168 | 0 |
| `gdn_soft_kv_s16_tied_reshead` | 16 × 16, Hadamard soft | tied + residual adapter | 1739 | 17268 | 2168 | 0 |

The pure arm uses two GDN blocks and every bank arm uses one block plus its bank. Hard KV is the Wave 48 chunked top-eight salience bank with 1/1024 rank quantization, later-offer tie breaks and a 0.004 per-byte age penalty. Soft KV writes with fixed unit-norm Sylvester-Hadamard anchors (zero-padded to the key dimension), a softplus temperature initialised at 4, a gate offset of −1.2, a 0.25 current-key weight, occupancy normalisation, log-mass read bias and a zero null slot. The anchors are parameter-free; only the scalar temperature is learned. The residual-adapter head is the Wave 49 head `embedding.as_linear(rms_norm(h) * g + (h U) V) + b` with rank 4 and `V` initialised to zero. Untied heads start as a copy of the embedding.

**Disclosed confound.** `S16` changes two things at once. Slot capacity rises from 8 to 16, and the parameter-free Hadamard anchors need a sixteen-dimensional key space, so the key dimension rises from 10 to 16. The q, k, k_prev, v and output projections grow by 420 parameters. The contrast `gdn_soft_kv_s16_untied` versus `gdn_soft_kv_s8_untied` therefore estimates the combined effect of capacity and anchor dimensionality, not capacity alone. Within the four untied arms the total spread is 1.35%, under the 2.00% budget. The S16 bank arms share one backbone count exactly. The S8 and S16 backbones differ by 31.8% (420 parameters out of about 1.3k). The residual-adapter arm has 45.17% fewer total parameters than the S16 untied arm. Tying saves 15,375 head parameters for plain tying and 14,224 for the adapter head.

## Training and calibration

Adam with learning rate 0.005, betas 0.9/0.999, epsilon 1e-8 and bias correction disabled. Each update uses eight recall episodes (lag jitter ±4, ±8, ±8, ±8, with all answer and revision combinations cycled) and twelve 24-byte prose excerpts. The frozen update count is 900.

**Calibration log (dev seeds 11, 22, 33 only; held-out seeds were never touched).**

| Run | Updates | Learning rate | Result |
| --- | ---: | ---: | --- |
| 0 smoke | 30 | 0.003 | Pipeline check only. All 18 cells finished in 42 s. |
| 1 | 300 | 0.003 | Fail. `gdn_soft_kv_s16_untied` collapsed on seed 11 (24.2%), the tied arms were at 50–67%, and the projected runtime was 504 s. |
| 2 | 900 | 0.003 | Fail. `gdn_soft_kv_s16_untied` collapsed on seed 11 (24.7%). Dev means were 71.0% (`gdn_soft_kv_s16_untied`) and 78.3% (`gdn_soft_kv_s16_tied_reshead`). The projected runtime was 1,366 s. |
| 3 | 900 | 0.005 | Pass. No gated collapse, dev means 85.6% and 79.3%, all prose and control gates passed, and the projected runtime was 1,366 s. |
| 4 final | 900 | 0.005 | Pass, with final code. All 66 controls were below 45% (maximum 32.03%, dev-gate maximum 30.47%). Recalls reproduced run 3 exactly (`gdn_soft_kv_s16_untied` 56.8%, 100%, 100%; `gdn_soft_kv_s16_tied_reshead` 57.3%, 80.7%, 100%). Every arm cleared 1.0 BPB over the dev unigram and 0.22 BPB over the dev bigram. The projected held-out runtime was 1,804.3 s under heavier concurrent host load, within the 2,400 s cap. |

Run 3 changed only the learning rate. No other setting, arm or gate was changed between runs.

## Gates before freeze

All gates must pass before any held-out text or seed is read.

1. Untrained controls: 66 cells (3 dev plus 8 held-out seeds, times 6 arms). Every one of the 264 lag rates must be strictly below 45%. The brief asked for 78 cells, but 78 = 13 seeds × 6 arms is the Wave 49 count with ten held-out seeds. With the registered eight held-out seeds the complete grid is 66, and the audit demands all 66.
2. Dev recall on seeds 11, 22 and 33 for both `gdn_soft_kv_s16_untied` and `gdn_soft_kv_s16_tied_reshead`: no seed below 40% beyond-window recall (0/3 collapses) and a dev mean of at least 65%.
3. Dev prose for every arm and seed: at least 0.50 BPB below the dev unigram and strictly below the dev bigram.
4. Projected held-out runtime: the greedy two-worker schedule over the 48 held-out cells in registered seed and arm order, from mean per-arm dev wall seconds measured under two-worker contention, must be at most 2,400 s.
5. Exact zero future-token influence at initialization and after Gaussian noise (σ = 0.5) for every arm in float32 and float64. Streaming-versus-sequence parity is exactly 0.0 in float64 at both noise levels (observed bit-identical on Host R WSL1 CPU). In float32 it must be below 1e-5 at initialization and below 1e-4 at σ = 0.5. The float32 and float64 boundary is reported beside the float64 gate because 0.995-retention recurrences amplify one-ulp float32 differences.
6. Targeted tests pass under `umask 0077` and `umask 0022` before the freeze and again after the report. The full Linux CPU suite is deferred to the VPS audit. Host R WSL1 has a known optimizer-trace quirk on the full suite, and this wave does not spend time re-running it.

## Freeze and execution

Dev seeds are 11, 22 and 33. The fresh held-out seeds are `9961001, 9961012, 9961023, 9961034, 9961045, 9961056, 9961067, 9961078`, so n = 8 and df = 7. A read-only `git log --all -S<seed>` pickaxe over the 1,450 reachable commits in the workspace found zero hits for each of the eight seeds before this wave's additions. Only Git history was searched. The Swarm board and ops state were not available to this run. Cohort provenance clean = true for Git.

The freeze commit adds exactly five files (runtime, model, runner, tests and this preregistration) as a direct child of the Showcase and leaves the Showcase tree byte-identical. Run on Host R WSL1 with `/root/tmt-venv-cpu/bin/python`, two workers and `nice -n 10`, with a 2,400 s wall budget so concurrent Host R jobs are not starved. Because WSL1 cannot read the Windows worktree's Git metadata, the held-out run uses a WSL-native clone checked out at the freeze commit. The venv's editable install points at another worktree, so every run sets `PYTHONPATH=src`. The run acquires a private lock with `O_EXCL` and `O_NOFOLLOW` under a mode-0700 root, syncs the lock and its directory before reading held-out prose, syncs each of 48 cell rows and a terminal metadata record to a bounded JSONL journal, and publishes the payload with an exclusive link. An independent audit rebuilds the payload byte for byte with separate aggregation, Student-t quadrature and Holm code and requires a maximum Student-t and Holm error below 1e-12. Operational artifacts stay outside Git.

## Contrasts and decisions

Paired two-sided Student t across eight seeds, df = 7 and α = 0.05. Holm families are m = 72 (nine contrasts × eight recall metrics) and m = 9 (nine prose BPB contrasts). Each contrast is left minus right. Raw and adjusted p-values are reported for every test.

| Left arm | Right arm |
| --- | --- |
| `gdn_soft_kv_s16_untied` | `gdn_hard_kv_s8_untied` |
| `gdn_soft_kv_s16_untied` | `gdn_soft_kv_s8_untied` |
| `gdn_soft_kv_s8_untied` | `gdn_hard_kv_s8_untied` |
| `gdn_soft_kv_s16_untied` | `pure_gdn_untied` |
| `gdn_soft_kv_s8_untied` | `pure_gdn_untied` |
| `gdn_soft_kv_s16_tied_reshead` | `gdn_soft_kv_s16_untied` |
| `gdn_soft_kv_s16_tied_reshead` | `gdn_soft_kv_s16_tied_full` |
| `gdn_soft_kv_s16_tied_full` | `gdn_soft_kv_s16_untied` |
| `gdn_soft_kv_s16_tied_reshead` | `gdn_hard_kv_s8_untied` |

**Q1 (capacity break).** Pass requires all of: `gdn_soft_kv_s16_untied` mean beyond-window recall of at least 60%; a positive beyond-window difference with Holm p < 0.05 against both `gdn_hard_kv_s8_untied` and `gdn_soft_kv_s8_untied`; Stale-4 (`overwrite_stale`) below both comparators (reported with Holm p); and prose at least 0.50 BPB below the held-out unigram and strictly below the held-out bigram. Because S16 changes capacity and anchor dimensionality together, a pass is attributed to the pair.

**Q2 (parameter efficiency).** `gdn_soft_kv_s16_tied_reshead` preserves recall if its mean beyond-window difference is at least −5 percentage points against both `gdn_soft_kv_s16_untied` and `gdn_soft_kv_s16_tied_full`, and improves it if the difference is positive with Holm p < 0.05. Prose is non-inferior to `gdn_soft_kv_s16_tied_full` if the upper limit of the two-sided 90% interval of the BPB difference is at most +0.05. Seed stability requires fewer than 40% of seeds below 40% beyond-window recall (at most 3 of 8).

A joint pass is reported for any arm with at least 60% mean beyond-window recall, at least 0.50 BPB gain over the held-out unigram and a strict bigram gain. Report SDs, ranges and collapse counts with the eight-seed sampling caveat. All inference is paired across the same eight seeds, and the dev seeds never enter it.

## Frozen evidence

Controls LF SHA-256 `17bffdce8aa2b881e30052ee2e7b2ed07a4d1c9f1fd0aa10687515ce8f474ade`

Dev LF SHA-256 `a8f4be5e88308ed3cda9113822238d44cb070681ccf04082888e7d89c9cde94f`
