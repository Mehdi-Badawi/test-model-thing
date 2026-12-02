# D#49 Wave 25: non-saturating hard-span recurrence starvation benchmark

Partner D#49 (`Goshujinsama` / `jrz97619761`). Branch `feat/d49-hard-span-starvation`, stacked on
`origin/feat/gdn-cms-block` (`tmt0`, `gdn`, `cms` blocks and the runtime-state contracts).

## Result in one paragraph

Recurrence starvation is **not confirmed**, and it is not refuted either: the held-out run is a low-power null.
In the non-saturating regime (base `gdn@1.0` at 62.4% mean live recall, between the 12.5% chance floor and the ceiling),
**0 of 7** live-recall contrasts and **0 of 7** live − reset-M-gap contrasts survive Holm correction with 5 paired seeds,
and the Holm intervals are 27 to 60 pp either side of the estimate. Every point estimate points the *opposite* way from
starvation: more local recurrence did not hurt. Plain `gdn` recall rises with the mix ratio (28.0 → 52.3 → 62.4% at
0.125 → 0.5 → 1.0). Two of those contrasts are nominally significant before Holm correction (`tmt0` vs `gdn@1.0`, −42.6 pp,
raw p = 0.023; `gdn` mix 0.125 vs 1.0, −34.5 pp, raw p = 0.037), both in the "less local recurrence is worse" direction.
`gdn+SMT` is 28.1 → 47.9 → 43.0% at mix 0.125 → 0.5 → 1.0 (1.0 vs 0.125: +14.9 pp, Holm p = 0.49).
One Wave 24 telemetry observation does replicate (Holm-significant): raising the local mix raises the local residual norm
without lowering the Titans read norm. Wave 24's span degradation of `gdn/0.5+SMT` does not replicate: recall is flat
from span 32 to 96 for every variant. The dominant source of variance is not span or recurrence but whether a seed's
optimisation takes off at all: 8 of the 35 `gdn`-family runs finish at or near chance (mean recall ≤ 20%).

## What was built

| piece | where |
|---|---|
| `mix` option on `gdn` (scales the local read before the residual; default 1.0 keeps the old behaviour) | `src/tmt/model/modern_blocks.py` |
| `smt_step` and `gdn_smt`: `gdn` local recurrence plus a self-modifying Titans fast-weight memory | same |
| `gdn_cms`: `gdn` local recurrence plus a continuum-memory FFN (the starvation control) | same |
| task generator, matched-parameter variants, batched BPTT trainer, live / reset-M evaluation, Holm step-down paired t, seed / attempt / freeze guards, `run` / `report` / `digest` / `dims` commands | `src/tmt/runtime/span_starvation.py` |
| 84 new unit tests (191 in the suite) | `test/model/test_hybrid_blocks.py`, `test/runtime/test_span_starvation.py` |

**Provenance caveat.** The base branch has no Titans or SMT block, and the D#49 v1 and Wave 24 harnesses are not in this
repository (no ref contains them). The SMT here is therefore *this wave's own implementation* of a self-modifying Titans
memory (described below), not a re-run of the Wave 24 code. Comparisons with Wave 24 are against its reported numbers only.

### The task

One token carries one key-value binding, because a token-keyed memory cannot bind two consecutive tokens.

```
[ lead ... stale (k,v') ... target (k,v) ... span distractor tokens ... query ?k ]  ->  v
```

* pair token = `key * 8 + value` (8 keys, 8 values, so chance is 12.5%). Filler = neutral byte, query = `160 + key`, answer = `192 + value`.
* The latest binding of a key wins. A stale binding of the same key (different value) is forced in before the target.
* `span` (32, 64 or 96) tokens separate the target from the query. Each distractor is a pair token for a *different* key with
  probability 0.125 (the overwrite and interference load), otherwise a filler.
* Every run trains on a uniform mixture of the three spans (1000 steps × batch 32 × 106 tokens = 3,392,000 tokens, identical for
  every variant) and is evaluated on 192 fresh episodes per span, drawn from a seed-derived stream that training never touches.

### Blocks

* `gdn` at mix `m`: residual += `m · out_proj(M q)`. `m` scales the read, not the stored `M`.
* `gdn_smt`: residual += `m · gdn read + smt_out(M_T q)`. The Titans memory `M_T` and its momentum `S` (8×8) follow
  `S ← θS + η(v − M_T k)kᵀ` and `M_T ← keep·M_T + S`, with Frobenius caps. The memory's own prediction error (the surprise)
  sets `η` through a learned scale, which is the "self-modifying" part. θ ≤ 0.9, keep ≥ 0.99.
* `gdn_cms`: residual += `m · gdn read + a three-level continuum-memory FFN read`. It stores feature averages, not
  bindings, so it is the control for "any extra global path".

**`mix` caveat.** `mix` is a fixed scalar on a read that is followed by a trainable `out_proj`. It is a reparameterisation:
under AdamW it changes the effective step size and learning speed of the read path rather than the model's capacity, so its
effect here is largely an optimisation-speed effect. The local residual norm is also partly mechanically proportional to `mix`.

### Training and evaluation

* Training is full BPTT through the repo's own `Block.__call__`, batched with `mx.vmap`. The native one-token `train_step` was
  not used: its custom gradients (decay traces only) do not reach the write step of a binding, so it cannot assign credit
  across a span. This was judged from the code, not measured. A unit test checks that the batched forward equals the
  repo's block-by-block `Model.step` for every variant.
* AdamW, lr 3e-3 with a 40-step warm-up and cosine decay to 10%, gradient clip 1.0, loss only at the answer position.
* **live** = recall with the state as it is at the query. **reset M** = recall after zeroing the persistent memory state
  immediately before the query token (`gdn` M, Titans M and S, CMS states, `tmt0` states). `reset_local` and `reset_global`
  zero one part only. The primary gap is `live − reset M (all)`. Unit tests check that the reset zeroes exactly the memory
  fields and that reset logits equal those of a fresh model that saw only the query token.
* Telemetry at the query step: norm of the local residual (`mix · gdn read`; for `tmt0` its whole block contribution), norm
  of the Titans read (`smt_out(M_T q)`, zero when there is no SMT), and the rate of answering with the stale value.
* Parameter matching: the `gdn` anchor is dim 40 = 25,221 parameters. Every other variant gets the dim whose count is nearest
  (`tmt0` dim 44, `+smt` dim 38, `+cms` dim 38). The parameter spread across all variants is **1.2%** (limit 5%). The embedding
  and decoder dominate the count, so the dim differences are a mild but real confound.

## Calibration (dev seeds 11, 22, 33 only)

Only base `gdn@1.0` was calibrated, on the dev seeds, to land in the 50-82% interior band, away from both the 12.5% chance
floor and the 95% ceiling. Every configuration tried is listed (live recall, mean over the three spans):

| tag | configuration (changes from the default row above it where stated) | live recall per dev seed |
|---|---|---|
| a1 | 16 keys, density 0.5, spans 32/64/96, 600 steps | 13.7 / 12.0 / 13.5 (floor on all three seeds) |
| c1 | 4 keys, density 0.25, spans 8/16/32 | 100 (seed 11 only; ceiling) |
| c3 | 4 keys, density 0, spans 32/64/96 | 100 (seed 11 only; ceiling) |
| c2 | 8 keys, density 0.25, spans 16/32/64 | 14.1 (seed 11 only; floor) |
| e1 | c2 with 1500 steps | 84.0 (seed 11 only) |
| e2 | c2 with 1 head, rank 4, 1000 steps | 14.6 (seed 11 only; floor) |
| e4 | 16 keys, density 0.1, spans 32/64/96, 1000 steps | 14.4 (seed 11 only; floor) |
| e3 | 8 keys, density 0.1, spans 32/64/96, 1000 steps | 73.3 / 66.7 / 84.4 (seed 33 above the band) |
| e5 | e3 with 1500 steps | 91.8 (seed 11 only; more steps move the result a lot) |
| f1 | e3 with density 0.15 | 47.2 / 70.8 / 47.9 (seeds 11 and 33 below the band) |
| **g1** | **e3 with density 0.125 (frozen)** | **74.8 / 59.4 / 81.1, mean 71.8; per-span means across seeds 69.4 / 72.7 / 73.1** |

Outcomes are bimodal near the edges: a configuration is either at chance or it learns. The interior accuracy therefore comes
from the training budget being limiting (e5 shows more steps push it up), not from a stable capacity limit. One dev cell
(seed 33, span 96: 84.9%) sits just above 82%; the seed means and the per-span means are all inside the band.

A dev run of all eight variants on dev seed 11 at the final protocol was done as a sanity check before the freeze, and nothing was
re-tuned from it: `tmt0` 18.2, `gdn@0.125` 23.6, `gdn@0.5` 63.9, `gdn@1.0` 74.8 (identical to g1, so runs are deterministic),
`gdn@0.125+smt` 51.9, `gdn@0.5+smt` 54.5, `gdn@1.0+smt` 68.1, `gdn@0.5+cms` 69.8.

## Protocol integrity

**Freeze commit** `dd0d62ac7407d712504c406c8abd9f449f4fe2cb`: code and tests only, made before any held-out run.

* Overall digest of `src/` + `test/` (28 files, line-ending-normalised so it equals the committed blobs; every file was checked
  against `git show` blob hashes): `57bf70dcd6d7f988628c14d64ad82ee2b4138b92b8a7732db89cce15aa5f9633`
* Protocol digest (all task, training and evaluation knobs, stored in every result):
  `93fa2551f19bda0c300601dff1ec32d107e6dad4d8919c5dbcb5cfbf9fbbb5a5`
* `git diff dd0d62ac7407d712504c406c8abd9f449f4fe2cb..HEAD -- src/ test/` is 0 bytes, and `git ls-files runs` is empty.
* The held-out launcher refuses to start unless the on-disk `src/` + `test/` digest equals `--freeze-digest`. Dev mode refuses
  held-out seeds, held-out mode needs exactly the five seeds, workers refuse to overwrite a result, and one global attempt
  marker (`runs/wave25-heldout-attempt.json`, exclusive create, regardless of `--out`) allows a single claim. A resume is
  allowed only for an identical claim. No resume was needed: 40 of 40 jobs exited 0 on the first launch
  (2026-12-02 03:39Z to 05:15Z).
* Held-out seeds `7201, 7212, 7223, 7234, 7245` were checked for prior use with patterns that reject neighbouring digits,
  letters and a leading dot: (1) `git log --all -G` over every commit, (2) every blob in the object database including
  unreachable objects, (3) commit messages and ref names, (4) the working files of every readable sibling worktree and the
  main checkout. **Before the freeze** (708 commits, 1,408 blobs, 69 unreachable objects, 137 sibling worktrees of about
  130 MB): zero hits. **After the run**, re-scanned because other sessions kept adding refs and worktrees (742 commits,
  1,438 blobs, 145 sibling worktrees): the only hits are this wave's own `HELDOUT_SEEDS` constant and its guard test in the freeze commit.
  A looser first pattern matched one substring of a SHA-256 digest in `docs/distraction-bpe-rev-aware-r8-control.md`
  (commit `83d7860`), which is not a seed. Limits: binary files were skipped in the working-file scan, and other machines
  and the `upstream` remote were not reachable.

## Held-out results (5 seeds, one run on the frozen commit)

Mean ± sd across seeds, in percent. Chance is 12.5%. Paired tests use the seed as the pair (same episode stream for every variant).

| variant | dim | params | live @32 | live @64 | live @96 | live (mean) | reset M (mean) | live − reset M |
|---|---|---|---|---|---|---|---|---|
| `gdn@0.125` | 40 | 25221 | 26.8 ± 14.7 | 29.3 ± 13.4 | 27.8 ± 17.2 | 28.0 ± 14.8 | 12.6 ± 0.7 | 15.3 ± 14.3 |
| `gdn@0.125+smt` | 38 | 25231 | 28.4 ± 15.9 | 27.3 ± 12.4 | 28.6 ± 13.3 | 28.1 ± 13.7 | 12.2 ± 1.4 | 16.0 ± 14.6 |
| `gdn@0.5` | 40 | 25221 | 53.6 ± 24.9 | 51.4 ± 21.5 | 51.8 ± 22.9 | 52.3 ± 22.8 | 13.0 ± 1.0 | 39.2 ± 23.2 |
| `gdn@0.5+cms` | 38 | 24929 | 63.5 ± 7.2 | 65.5 ± 7.4 | 63.8 ± 6.2 | 64.3 ± 6.4 | 12.9 ± 0.6 | 51.4 ± 6.3 |
| `gdn@0.5+smt` | 38 | 25231 | 47.6 ± 17.8 | 48.8 ± 20.3 | 47.3 ± 14.5 | 47.9 ± 17.5 | 13.6 ± 1.7 | 34.3 ± 18.7 |
| `gdn@1.0` | 40 | 25221 | 62.4 ± 29.1 | 63.0 ± 25.5 | 61.9 ± 27.5 | 62.4 ± 27.2 | 13.5 ± 0.8 | 48.9 ± 27.1 |
| `gdn@1.0+smt` | 38 | 25231 | 43.0 ± 17.4 | 43.2 ± 19.5 | 42.7 ± 15.6 | 43.0 ± 17.3 | 14.0 ± 1.7 | 29.0 ± 17.4 |
| `tmt0` | 44 | 24941 | 21.3 ± 2.3 | 20.0 ± 4.5 | 18.2 ± 2.9 | 19.8 ± 2.1 | 10.6 ± 3.1 | 9.3 ± 5.1 |

Telemetry at the query step (mean ± sd across seeds):

| variant | stale-value rate | local residual norm | Titans read norm |
|---|---|---|---|
| `gdn@0.125` | 15.7 ± 3.5 | 1.70 ± 0.27 | 0.00 ± 0.00 |
| `gdn@0.125+smt` | 18.2 ± 4.1 | 0.97 ± 0.64 | 2.40 ± 0.44 |
| `gdn@0.5` | 15.1 ± 2.9 | 2.66 ± 0.94 | 0.00 ± 0.00 |
| `gdn@0.5+cms` | 14.1 ± 3.9 | 3.00 ± 0.59 | 1.68 ± 0.82 (CMS read) |
| `gdn@0.5+smt` | 19.1 ± 3.5 | 2.75 ± 1.07 | 2.61 ± 0.56 |
| `gdn@1.0` | 13.9 ± 5.0 | 3.96 ± 1.39 | 0.00 ± 0.00 |
| `gdn@1.0+smt` | 19.6 ± 4.6 | 3.60 ± 1.39 | 2.92 ± 0.32 |
| `tmt0` | 18.7 ± 1.6 | 7.02 ± 0.41 | 0.00 ± 0.00 |

Per seed (mean live recall over the spans, with the final training accuracy in brackets) and the per-seed live − reset-M gap in
points:

```
variant                   7201           7212           7223           7234           7245
gdn@0.125          26.6 [24.4]    53.1 [52.4]    15.6 [14.9]    25.3 [24.2]    19.1 [13.1]
gdn@0.125+smt      33.0 [29.6]    34.4 [32.5]    14.2 [13.1]    45.1 [45.9]    13.9 [12.6]
gdn@0.5            68.4 [63.5]    54.5 [52.7]    14.4 [13.1]    52.1 [52.9]    71.9 [72.3]
gdn@0.5+cms        57.6 [53.8]    59.5 [60.2]    68.1 [65.1]    73.3 [69.9]    62.8 [61.8]
gdn@0.5+smt        64.9 [61.6]    58.3 [58.6]    20.0 [20.1]    52.6 [53.1]    43.6 [40.9]
gdn@1.0            77.3 [76.7]    70.5 [70.1]    14.2 [13.2]    79.5 [77.6]    70.7 [70.0]
gdn@1.0+smt        54.3 [54.9]    45.7 [44.4]    52.3 [52.1]    50.2 [54.4]    12.5 [13.0]
tmt0               21.7 [20.5]    22.6 [20.0]    18.1 [19.4]    18.1 [19.2]    18.8 [22.2]

gap (live - reset M, pp) per seed
gdn@0.125                 14.4           39.6            3.8           13.0            5.9
gdn@0.125+smt             19.6           22.9            0.7           34.9            1.7
gdn@0.5                   55.4           43.2            0.3           38.7           58.5
gdn@0.5+cms               44.3           47.0           54.5           60.2           50.9
gdn@0.5+smt               54.2           45.0            5.2           37.8           29.3
gdn@1.0                   62.8           56.3            0.9           66.1           58.3
gdn@1.0+smt               38.2           33.7           37.5           37.7           -1.9
tmt0                      14.4           14.8            3.3            5.9            8.0
```

### Holm-corrected paired Student-t contrasts

Paired differences over the 5 seeds (df = 4). Holm step-down within each family; the interval for each contrast is the
two-sided t interval at the level that matches its Holm step (`1 − 0.05/(m − r + 1)` for the rank `r` at which Holm still
rejects, or at the first failing rank), so an interval excludes 0 exactly when Holm rejects. "pp" is percentage points.

**live recall**

| contrast | mean diff | Holm CI | raw p | Holm p | reject |
|---|---|---|---|---|---|
| tmt0 vs gdn@1.0 | -42.60 pp | [-102.49, +17.28] | 0.0227 | 0.1586 | no |
| mix 0.125 vs 1.0 (gdn) | -34.48 pp | [-91.38, +22.43] | 0.0373 | 0.2237 | no |
| +SMT mix 1.0 vs 0.125 | +14.86 pp | [-20.10, +49.82] | 0.0975 | 0.4877 | no |
| mix 0.5 vs 1.0 (gdn) | -10.17 pp | [-37.23, +16.88] | 0.1294 | 0.5175 | no |
| +SMT vs +CMS-FFN (mix 0.5) | -16.39 pp | [-64.76, +31.99] | 0.1611 | 0.5175 | no |
| +CMS-FFN vs gdn (mix 0.5) | +12.01 pp | [-48.24, +72.27] | 0.3695 | 0.7389 | no |
| +SMT vs gdn (mix 0.5) | -4.38 pp | [-35.67, +26.92] | 0.5178 | 0.7389 | no |

**live − reset M gap**

| contrast | mean diff | Holm CI | raw p | Holm p | reject |
|---|---|---|---|---|---|
| tmt0 vs gdn@1.0 | -39.62 pp | [-95.01, +15.78] | 0.0223 | 0.1559 | no |
| mix 0.125 vs 1.0 (gdn) | -33.54 pp | [-91.08, +24.00] | 0.0418 | 0.2508 | no |
| mix 0.5 vs 1.0 (gdn) | -9.65 pp | [-35.30, +15.99] | 0.1291 | 0.6455 | no |
| +SMT mix 1.0 vs 0.125 | +13.06 pp | [-22.50, +48.61] | 0.1363 | 0.6455 | no |
| +SMT vs +CMS-FFN (mix 0.5) | -17.08 pp | [-68.25, +34.09] | 0.1659 | 0.6455 | no |
| +CMS-FFN vs gdn (mix 0.5) | +12.15 pp | [-48.40, +72.70] | 0.3666 | 0.7333 | no |
| +SMT vs gdn (mix 0.5) | -4.93 pp | [-36.13, +26.27] | 0.4681 | 0.7333 | no |

**telemetry norms** (norm units, not points)

| contrast | mean diff | Holm CI | raw p | Holm p | reject |
|---|---|---|---|---|---|
| local residual norm, +SMT mix 0.5 vs 0.125 | +1.77 | [+0.54, +3.00] | 0.0027 | 0.0133 | yes |
| local residual norm, +SMT mix 1.0 vs 0.125 | +2.62 | [+0.32, +4.92] | 0.0079 | 0.0318 | yes |
| local residual norm, gdn mix 1.0 vs 0.125 | +2.26 | [-0.57, +5.08] | 0.0340 | 0.1021 | no |
| Titans read norm, +SMT mix 1.0 vs 0.125 | +0.52 | [-0.57, +1.61] | 0.1333 | 0.2666 | no |
| Titans read norm, +SMT mix 0.5 vs 0.125 | +0.22 | [-1.30, +1.74] | 0.6030 | 0.6030 | no |

## Findings

**Regime check.** The benchmark did leave the floor and the ceiling. Base `gdn@1.0` averages 62.4% (per span 62.4 / 63.0 / 61.9,
all inside 50-82%), and no cell anywhere exceeds 83.3%, so there is no ceiling saturation. It is not uniformly interior per
seed: four seeds sit at 70.5 to 79.5% and seed 7223 never took off (14.2%, chance 12.5%). So "squarely interior" holds for the
mean and for 4 of 5 seeds, and fails for one seed. Resetting M returns every variant to about chance (10.6 to 14.0%), so recall
is carried by the memory state, and the live − reset gap is essentially live recall minus chance.

**Starvation is not confirmed.** No Holm rejection in either the recall or the gap family (0/14). With five seeds and a
between-seed sd of 14 to 27 points for every variant except `tmt0` and `+cms`, the intervals cannot resolve effects below
roughly 30 pp, so this is "no evidence", not "evidence of absence". The point estimates run against starvation (more local recurrence, higher recall), and the two nominally
significant raw contrasts also run that way.

**Is more local recurrence worse for a global memory?** Not here. `gdn+SMT` at mix 1.0 vs 0.125 is +14.9 pp (Holm p = 0.49), and
`gdn+SMT` is not better than `gdn` at the same mix: −4.4 pp at 0.5 (Holm p = 0.74); at mix 1.0 the means are 43.0 vs 62.4%
(this comparison was not in the pre-set Holm families and was not tested). The SMT memory is used (Titans read norm 2.4 to 2.9,
and zeroing it matters), but it did not buy recall at matched parameters.

**Telemetry replicates in part.** Raising the local mix raises the local residual norm (+1.77 and +2.62, both Holm-significant)
and does not lower the Titans read norm (+0.22 and +0.52, not significant, and not negative). That matches the Wave 24
observation (+0.74, +0.69 residual norm without a drop in Titans read norm). Part of the local-norm rise is mechanical, because `mix`
multiplies the read.

**Span degradation does not replicate.** For `gdn@0.5+smt` the per-span means are 47.6 / 48.8 / 47.3, and no variant moves
more than 3 points from span 32 to 96 on average. Per seed there is no consistent decline either (for example `gdn@0.5+smt`:
7201 64.1 / 69.3 / 61.5, 7234 54.7 / 53.1 / 50.0, 7245 40.6 / 43.8 / 46.4). In this task the limiting factor is binding and
optimisation, not holding the memory across 32 to 96 tokens, so span starvation is not isolated by it.

**Nuance (post hoc, not tested).** Seed 7223 failed for all three plain `gdn` mixes, yet `gdn@0.5+cms` took off on it (68.1%) and
`gdn@1.0+smt` took off on it (52.3%), while `gdn@1.0+smt` failed on seed 7245 where `gdn@1.0` reached 70.7%. `gdn@0.5+cms` is the
only variant that learned on all five seeds (64.3 ± 6.4, vs 52.3 ± 22.8 for `gdn@0.5`). The extra global path may help optimisation
onset, not memory capacity; a design with more seeds would be needed to say.

## Limitations

* Five seeds, with run-to-run onset variance larger than the effects of interest (see the intervals). The held-out run cannot
  confirm effects below about 30 pp.
* The SMT is this wave's own implementation, and the Wave 24 harness and numbers could not be re-run.
* `mix` is a reparameterisation, so mix effects mix optimisation speed with recurrence strength. Training is a fixed 1000-step
  budget (matched tokens), not trained to convergence; e5 showed more steps change recall a lot.
* Variants are parameter-matched by `dim`, so embedding and decoder width differ slightly across variants.
* The dev seeds were used to calibrate difficulty for base `gdn@1.0` only. The held-out contrasts were fixed in code before the run.
* Each cell is 192 episodes, so a single cell has a binomial standard error up to 3.6 pp.

## Reproduce

The environment is the Host R WSL1 CPU Python (`PYTHONPATH=./src`, a venv with `mlx`). From the repository root:

```bash
export MLX_CPU_CACHE_DIR=<mlx cache dir> TMPDIR=<scratch dir> PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src
python -m tmt.runtime.span_starvation dims                                    # dims, counts and the parameter spread
python -m tmt.runtime.span_starvation run --mode dev --out runs/dev --seeds 11 22 33 --workers 4
python -m tmt.runtime.span_starvation digest                                  # digest of src/ and test/ at the freeze
python -m tmt.runtime.span_starvation run --mode heldout --out runs/heldout \
    --seeds 7201 7212 7223 7234 7245 --workers 4 \
    --freeze-sha dd0d62ac7407d712504c406c8abd9f449f4fe2cb \
    --freeze-digest 57bf70dcd6d7f988628c14d64ad82ee2b4138b92b8a7732db89cce15aa5f9633
python -m tmt.runtime.span_starvation report --out runs/heldout               # tables and the Holm contrasts
python -m tmt.runtime.span_starvation digest --artifacts runs/heldout         # artifact digests
python -m pytest -q -p no:cacheprovider
```

## SHA-256 digests

The held-out artifacts live in the git-ignored `runs/heldout/` (they are not tracked), so these digests are how a copy is checked.
Attempt marker `runs/wave25-heldout-attempt.json`: `c5ed3b69a67d06213de397d0ed006b0fb09055cf4877a9b6fdcd6c351611e519`.

| artifact (`runs/heldout/`) | sha256 |
|---|---|
| `gdn_0.125__7201.json` | `2b65b5167bddea170ff214ee27674b41f0c328b1637bd9743ba1fca777eae103` |
| `gdn_0.125__7212.json` | `54ec31fe1471407bcb09caffefc40856b9322efc895c9711272524556c83babd` |
| `gdn_0.125__7223.json` | `f09e44d535a6124781d6a8ab588ed9ea947f4916fbe64b33bd687a37ab2a12fd` |
| `gdn_0.125__7234.json` | `19bc901b231af04e01db2624a669deaba1c0c2673a6e668573734a1d7f04a3f2` |
| `gdn_0.125__7245.json` | `d9ff2eccb3b526288294f6947077c7281e5e8d52a6d9695e3e6aafb1c2a9f849` |
| `gdn_0.125_smt__7201.json` | `43018a72225f6a852dce51bc26b346085fe8c40f3097e0cb291cd932fbcad2da` |
| `gdn_0.125_smt__7212.json` | `ae597fcc984137c252598b70cd72d9513a17cecb058a3a475903093d2a47cb69` |
| `gdn_0.125_smt__7223.json` | `6761e0b5f522290f95d7490524ba1fc46cad4d824c37b4eaa44cd7aed6084e1e` |
| `gdn_0.125_smt__7234.json` | `cb1425005bf7945694002c1d9b0b5109a3abaf41746053c4338f7bbaf3530210` |
| `gdn_0.125_smt__7245.json` | `5f3715e059f45047a17d6226831b4d944cf008d7ac3b92fb439eefaac93e90f4` |
| `gdn_0.5__7201.json` | `c3a5e79a1551cbb4a1a7667051cbfe47f2dc7e8dcaee28dc649d0946447f7cc9` |
| `gdn_0.5__7212.json` | `70f496d1b917a2533208943341c06b75cc34ac03bd37fe1b29e85205d1e9990c` |
| `gdn_0.5__7223.json` | `32f903064445cd911cfd5d6ab7c47ef7b7366074bec0ca096eca301d0c085dd8` |
| `gdn_0.5__7234.json` | `a1b26d55f30a9fafde554491bb47b363144c95227a937ab74085be0334368cdf` |
| `gdn_0.5__7245.json` | `1b984d574593b213d11ace4fc2290c91d7e1cf6464f6692806ce581219311fe7` |
| `gdn_0.5_cms__7201.json` | `d00ee78047977443c4ed34a1816ed39977acced647211f48d5a687350081d644` |
| `gdn_0.5_cms__7212.json` | `7eb2a5641a44aeb8ffd3254a4f1a5e870e23da649da67c0cae6bfe7d86adac21` |
| `gdn_0.5_cms__7223.json` | `479c2467bd011be71c678f3086a625a8fe70a168f91f2d636418dab925e43e4d` |
| `gdn_0.5_cms__7234.json` | `380199738b974240642087dda57b04ba65e2eed8d518d13dfb09be429e38d2bd` |
| `gdn_0.5_cms__7245.json` | `1fe8ec69638da6e9a06df38c276e17ba7ec5de69685fb8a6832b094726c4e075` |
| `gdn_0.5_smt__7201.json` | `b622a5ef581652fba0b42aac87e78aff153eeb291ab53e1be8bbd925f91fc3bb` |
| `gdn_0.5_smt__7212.json` | `45ca513456d99d80b724fadcf378a1473ec2b5a37676af6dc43468434ec56fd5` |
| `gdn_0.5_smt__7223.json` | `98995fe2875846dae92b6acc04950b411629e155e5c40b8a63ac72f193790668` |
| `gdn_0.5_smt__7234.json` | `f08adebbb44e17883bc876ae9bd4f463daec6b8f0d1df92794871cd3c7bed3e5` |
| `gdn_0.5_smt__7245.json` | `091e532773ef9623e9693c8a702675444b0db7a7a78ebae67a4d6ae70ac79dfd` |
| `gdn_1.0__7201.json` | `8da022889375462eff13b22ac88f27917ad8e79d45d31dcb7efc6148d08aa996` |
| `gdn_1.0__7212.json` | `dd13b9e4546d027cb6d5cde941283fc1f1c34663d6670bfe650d245667cf2d39` |
| `gdn_1.0__7223.json` | `dd7fde3d1826c90fb94f08d17caefb0c8a957eca89acba637a357f7147950b32` |
| `gdn_1.0__7234.json` | `c46327225c41502414a07986ba013c36853d8fc196c01726b28e3e498659fc60` |
| `gdn_1.0__7245.json` | `0a1f69d8dd44c23bcadcad9854aa6a488db67e8106808615203c682e51dc6ff2` |
| `gdn_1.0_smt__7201.json` | `2f9116f249c3314cdc03a1fb58c5331a25e53880c2932cab9d4b9e86e2adecca` |
| `gdn_1.0_smt__7212.json` | `f8a65ea7499bc74636bc7983a1cbd0448221f27f589ff3bee4a8747ee915cecf` |
| `gdn_1.0_smt__7223.json` | `87c596d4385d4831d97ff2b9e28e173d206664b7ef6c764af3a445aab6729e4c` |
| `gdn_1.0_smt__7234.json` | `09f1059b56084f065ba70cef0c7c755cbfd402e511e037033d341a4b197400bb` |
| `gdn_1.0_smt__7245.json` | `b51b2d4fb02135cbc0afb38612d9b80a40a61bc662e50a888fc79a650ecc192f` |
| `tmt0__7201.json` | `b2d0383fa3c10bcb8f818fab996e5bbe4b883390461f2062c7d0d2706b90be44` |
| `tmt0__7212.json` | `2ff11ad01b82fd7d54925d57ec3f3def8cc14662dbd674f247027f0d0f73bbf4` |
| `tmt0__7223.json` | `b0b489edf41b2fff47de599b7b033ac3ddf1ba48b29a79ced6f38ac636b2acd5` |
| `tmt0__7234.json` | `e86a590d7783c6ed6b0a54f9027cc4b86d7e78997e4b71e5dc1afe0da7fa0538` |
| `tmt0__7245.json` | `dfb2ef530bc75939e640620655e5c0fa07ffd0af40525092c3300f716fa092f8` |
| `summary.json` | `57346e1415e0d08f7df4c2f8aa6fa89fd368e7fb9d3a725c1587e98700d8156e` |
| `summary.md` | `50dcefc614205a8757f0c5850a1af3854511679dac31f9dc1a7c7b54e840308f` |

Frozen code and tests at `dd0d62ac7407d712504c406c8abd9f449f4fe2cb` (the four files added or changed by the freeze are
`modern_blocks.py`, `span_starvation.py`, `test_hybrid_blocks.py` and `test_span_starvation.py`; the rest are the base branch):

| file | sha256 |
|---|---|
| `src/tmt/__main__.py` | `53f9d60088f9c352b1de4e378f0ccdcb1074651f653d7ae62e57f3f4cb3a5778` |
| `src/tmt/cli/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/tmt/cli/cli.py` | `b60132e2128cc4dac2d3b295bf5d65f28086cdc5a1b6cdb5fb9ba90caf85474b` |
| `src/tmt/cli/commands.py` | `002ef47c6b82f937f84c3b9172e447a87ea4fb54a37849edb4dd5c45850beaa3` |
| `src/tmt/cli/handlers.py` | `a79e993150bc37c0239191887a0169a85570b429349686baaceac16e9b705bd6` |
| `src/tmt/commands.md` | `05766bcc892d5244fe42a84f759c9a1548d4352afe54d339c03dd529379cd18d` |
| `src/tmt/model/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/tmt/model/blocks.py` | `79e24cdb4bef2aa3e9e6b5502555b5ef66c55881213f0e82f4001fb1eea0a0b5` |
| `src/tmt/model/model.py` | `a463b5229a5ae210df69e8f086af6e3701231bcd863ce965f96353a09db9d5b4` |
| `src/tmt/model/modern_blocks.py` | `4a12d2fb6301ba8518880a60b879497b87f8615869017ed7fa342ea73d424869` |
| `src/tmt/model/tokenizers.py` | `2afc4310683af804c876d229a6224ef55c656e7e782b86dc5bfc0b66788204b0` |
| `src/tmt/runtime/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/tmt/runtime/benchmark.py` | `e011fe06e82cb8553c679ceeca5c6e8c8d84383cdb15d4476dd04fffa138f221` |
| `src/tmt/runtime/checkpoint.py` | `d71e4b8c927b88f7b8ac3e8eee1e00dc9b5e64665fb5071a1c35404509aa5098` |
| `src/tmt/runtime/runtime.py` | `731ab83cabc8e4c05689714c6ea680d56831de4cd061c8dff35233d2fa025597` |
| `src/tmt/runtime/span_starvation.py` | `63c5d05e2fa99e4695066e1aa7de8dbf5d45aa82947feb139b7670fbcdac0427` |
| `src/tmt/util/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/tmt/util/validation.py` | `ffc95aa6a21e26cefc73d3226dfc4b922ae1bcecdbda607eae2b7e42d62f01b4` |
| `test/conftest.py` | `170db1ba844a9989b2d5f831dd6cf90da9801618eb42c02b1a287aa77599403c` |
| `test/model/test_blocks.py` | `acf42094e2d5709e5dd0567059c439587486b79607cf98a119d2c5e4a230b9c2` |
| `test/model/test_hybrid_blocks.py` | `e18bbe18481c5d47a0a97ecdf7662dcb4d10ca57966373304ea74cef560c13a1` |
| `test/model/test_model.py` | `6c30eef8ba7f70778ed7d574bb6d5f6768845ddb9af9ea96e7a58eee53bc1bac` |
| `test/model/test_modern_blocks.py` | `6ac026e4db4dbb5c1c54f03454030882b2af54ec4fe0edac2be78a9ad39a21d1` |
| `test/model/test_tokenizer.py` | `7ac30d9e29dada28fda3535d0e4f012cf8e224a6b66137e29ff9daedacd703eb` |
| `test/runtime/test_checkpoint.py` | `3702a96272d86324b6f24013c264405c06613b5e32fe80eea924254bcc14c8fa` |
| `test/runtime/test_runtime.py` | `5e2b7c768a65be34b9d6a8413d43a010a61eebf9f018317fbf45eab56cae9617` |
| `test/runtime/test_span_starvation.py` | `5b98e05fe689f468d583389e7853b26a8c8ac917f2d39d7551e7f7c43ca235a0` |
| `test/runtime/test_training_report.py` | `cbac7f6ae4c940d60de00fbe02bd60dc17e09ccb03b9698f4cd3749af39df3a9` |
