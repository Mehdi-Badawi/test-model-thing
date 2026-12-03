# Wave 39 D#41 preregistration: BPE long-horizon tying

Partner hypothesis from `reyvvon` (`2026-12-03T13:25:59Z`): in BPE mode, tying moves the parameter majority from the embedding side to the block stack, and `tied_full` starts behind `untied` on bits per byte (the reported early gaps were `+0.105` then `+0.086`) before a later crossover. This freeze asks whether a decoupled low-rank output-scale head, or a partial vocabulary split, closes that early gap without giving up the late BPB or the coherence of greedy rollouts.

## Cohort

Dev calibration only:

`DEV_SEEDS = (11, 22, 33)`

Held-out, untouched until after this file and the implementation are frozen:

`HELDOUT_SEEDS = (7841001, 7841012, 7841023, 7841034, 7841045, 7841056, 7841067, 7841078)`

The two sets are disjoint. The held-out run is one `O_EXCL` invocation with 4 workers. `n = 8`, paired two-sided Student t, `df = 7`, 95% CIs, Holm-Bonferroni within each metric family.

## Arms

One BPE tokenizer, learned from corpus seed `2026041` only (`48` merges, vocab `305`, pieces at most 8 bytes). Benchmark seeds do not refit merges. Nonces in the BPE corpus, the training stream, and the eval documents occupy disjoint ranges.

All four arms are depth-8 width-48 `tmt0` stacks (`seq_len = 16`, `batch = 8`, loss `ceonly`):

| Arm | Head |
| --- | --- |
| `untied` | Separate output matrix |
| `tied_full` | `tied_head_mode='plain'` |
| `tied_decoupled_lowrank_scale` | `grad_decoupled`, `alpha = 0.25`, rank `4`, init scale `0.05` |
| `partial_vocab_tied` | `partial_vocab`, untied prefix `K = 128` |

`K = 128` is half the byte range. On this 48-merge vocabulary a prefix of 256 would leave only the short merge tail tied, so the partial arm would nearly copy `untied`.

Width and depth are chosen so the untied embedding side (input embedding plus output head) is the majority and the fully tied block stack is the majority. Exact counts are recorded from `Model.count` and must match `estimate_stack_params`. The embedding weight appears once in the trainable tree and once in the gradient tree. A full `(vocab, dim)` gradient matrix is counted once for `tied_full` and twice for `untied`.

## Schedule

Checkpoints, in optimizer updates: `20, 80, 320, 1280, 4000`.

The dev timing probe on seed `11` (20 and 80 updates, untied and `tied_full` only) ran at about 5,000 train tokens/s after the first compiled steps. Four arms to 4,000 updates, two waves of four workers, fits inside 35 minutes. The same probe put the BPB crossover between update 20 (`tied_full - untied = +0.279`) and update 80 (`-0.027`). A grid that starts at 250 would begin after that crossing, so the frozen early checkpoint is 20. The tail stays at 4,000 so the late comparison is the long horizon from the request.

Early, mid, and late are the first, middle, and last checkpoints (`20`, `320`, `4000`). Greedy continuations are 24 tokens, long enough for one grammar sentence.

## Metrics at every checkpoint

1. Held-out document BPB from the same batched causal forward used for training. Delta versus `untied` is `arm - untied` (positive means the arm is worse). Report `Δ_early`, `Δ_mid`, `Δ_late`, slope `Δ_late - Δ_early`, and the fraction of seeds whose delta moves from positive to non-positive.
2. Greedy rollout (`argmax`, stop at token 256, 24 new tokens, 4 fixed prompts). `distinct-1/2/3`, 4-gram repetition, bracket balance, and a syntactic-validity hit on the closed grammar. The prompt bytes are not scored; only the continuation is.
3. Parameter counts, embedding share, block share, embedding-side share, and train/eval token throughput.

Primary BPB family: 3 tied arms × 5 checkpoints (`m = 15`) against `untied`. The same shape is a separate Holm family for each coherence metric. The slope family is the 3 paired tests of late delta versus early delta. A negative slope with a crossover fraction of 0 is a shrinking gap that did not cross. That outcome is reported as such.

## Guards

`resolve_pinned_lock` and `reject_unsafe_out_path` `lstat` every raw prefix through the leaf and do not stop at the first `ENOENT`. They reject `..`, empty basenames, components longer than 255 bytes, symlink components (including dangling links), and non-`ENOENT` errors such as `ENOTDIR`, `ELOOP`, and `ENAMETOOLONG`. Lock and output paths must sit inside `/var/tmp/tmt-w39-d41-bpe-long-horizon-tying/` and must not overlap. A rejected path creates no lock, directory, or temp file.

Publication writes `json.dumps(..., allow_nan=False)` to a fixed-length sibling temp name and publishes with `os.link`. An existing destination is left untouched. `--publish-from-journal` recomputes the summary from the rows and exits 2 if any stored number disagrees by more than `1e-9`.

## Dev calibration

`DEV_SEEDS` only. Wall clock `544.3 s` with 3 workers. Held-out seeds were not run. Counts below are exact (`Model.count` equals `estimate_stack_params`).

| Arm | Params | Embed | Head | Block | Embedding-side share | Block share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `untied` | 49,169 | 14,640 | 14,945 | 19,584 | 60.17% | 39.83% |
| `tied_full` | 34,224 | 14,640 | 0 | 19,584 | 42.78% | 57.22% |
| `tied_decoupled_lowrank_scale` | 34,913 | 14,640 | 689 | 19,584 | 43.91% | 56.09% |
| `partial_vocab_tied` | 40,368 | 14,640 | 6,144 | 19,584 | 51.49% | 48.51% |

Full tying and the decoupled head move the majority into the blocks. The partial prefix does not: the embedding side stays a slim majority.

Mean eval BPB on the three dev seeds:

| Arm | 20 | 80 | 320 | 1280 | 4000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `untied` | 1.587 | 1.203 | 1.543 | 1.831 | 2.376 |
| `tied_full` | 1.698 | 1.215 | 1.423 | 2.058 | 2.686 |
| `tied_decoupled_lowrank_scale` | 1.775 | 1.195 | 1.532 | 1.855 | 2.166 |
| `partial_vocab_tied` | 1.875 | 1.235 | 1.431 | 1.588 | 2.167 |

Mean delta versus `untied` (`arm - untied`):

| Arm | Δ early (20) | Δ mid (320) | Δ late (4000) | Slope | Seeds that cross |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tied_full` | +0.111 | -0.120 | +0.310 | +0.198 | 1/3 |
| `tied_decoupled_lowrank_scale` | +0.188 | -0.011 | -0.210 | -0.398 | 2/3 |
| `partial_vocab_tied` | +0.288 | -0.112 | -0.209 | -0.497 | 2/3 |

On this dev pass every arm's BPB is best at update 80 and worse at 4,000, while the training-batch loss keeps falling (about `1.2` nats to about `0.8`). The late deltas are therefore comparisons among degraded models, not improvements on the step-80 BPB. `tied_full` is behind early, ahead at the midpoint, and behind again at 4,000. The decoupled and partial arms are also behind early, then ahead of `untied` at 4,000, and the decoupled arm is the only one whose mean syntactic-validity score is still `1.0` at the last checkpoint (`tied_full` `0.583`, `untied` and partial `0.333`). Train throughput on this machine was about `3,700–3,900` tokens/s. These numbers are calibration, not the held-out test.
