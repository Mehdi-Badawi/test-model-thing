# Vectorized Metal MoE traces: v2 evaluation

All 108 planned arm–seed rows completed in one held-out attempt, with zero skipped rows. The synthetic code task remained difficult; see the exact and AST rates below. These results are not a general language-model benchmark.

## Protocol and provenance

- Frozen code/test commit: `7fcaf4c510b7a9f2e769d879bf7809fec7e8ef33`. The held-out runner checked exact HEAD and a clean worktree both before and after the attempt. The marker prevents a second attempt for these seeds.
- Development used only seeds 11, 22, 33. Held-out seeds were 2201, 2212, 2223. All four MoE variants and their iso-active and iso-total dense matches were run for each seed. Each dense comparison shares the seed, not weights.
- One layer, dimension 256, batch 16, windows of eight, and 128 updates. There are 8 experts with top-2 routing. Router temperature 1.3 and auxiliary coefficient 0.001 were selected on v1 development data and retained. Training data and held-out prose/code prompts are distinct synthetic text. Byte BPE uses 32 merges trained only on training text.
- Inference throughput is the mean of per-seed synchronized measurements, each over three eight-token windows after warmup; B=1/16/64 are tokens/second. Parameter matches use the nearest dense FFN width. Active counts include shared weights and two of eight experts. Sparse selected matrix multiplications use compiled MLX gather operations.
- Code exact and AST validity rates cover three completions per seed and decoding mode; AST parses prompt plus generated suffix. Sampled decoding uses temperature 0.8, generation is capped at 24 tokens. Prose BPB uses held-out bytes. The coherence statistics are described below; they are simple surface measures, not semantic correctness.
- Intervals are paired 95% Student-t intervals on three seedwise differences (MoE minus its matched baseline, df=2). With only three seeds the intervals are highly uncertain; they do not establish causation.

| Artifact | SHA-256 |
|---|---|
| Dev budget calibration | `3a4cae37ac7750532a33f3fd701737646fcfedd871e2c425ae783845bf348a4a` |
| Full dev rehearsal | `543a5a97375dac14c3f3c593b99eceb9ede059738a659cfbc1cd091c27664c84` |
| Held-out results and contention samples | `69eaef8c17c1bc651c737b8d1d7175316e98788b54497f8b3ab0df3cbd974a0b` |
| Pre-freeze Metal pytest | `e4914e008d1793e3e9465445f744a24ee7b7d1a1837e0458b63d8b963b1c8528` |
| Pre-freeze forced-CPU pytest | `0fd450e1608bfb9e575f5bd32066a44c8a61f036b016b23b8d09f086282a26f3` |
| Post-freeze Metal pytest | `9bdea7b5bbf51ff0bf9e1b6fff09c841b56d7abbb1445213b1edfbac05946b15` |
| Post-freeze forced-CPU pytest | `6345f431a27ec42edfedd43f46187c07019f59440abae1025b66475ad3bbe53a` |

Both full suites passed with zero failures on Metal `Device(gpu, 0)` and forced `Device(cpu, 0)` before and after the freeze. The source and test diff against the freeze was zero bytes after the held-out run and final tests.

## Development budget calibration

Only the TMT-style MoE was calibrated; budget selection used mean development greedy exact and AST rates, then prose BPB as a tie-break among budgets of at least 128 updates. Eight updates are shown for reference and were ineligible. This is not a sweep of all architectures.

| Updates | BPB (11 / 22 / 33) | Mean BPB | Greedy exact | Greedy AST |
|---:|---|---:|---:|---:|
| 8 | 5.299 / 5.254 / 5.660 | 5.404 | 0.000 | 0.000 |
| 128 | 6.190 / 6.410 / 6.130 | 6.243 | 0.000 | 0.000 |
| 256 | 7.834 / 7.752 / 7.672 | 7.752 | 0.000 | 0.000 |
| 512 | 11.246 / 11.036 / 10.472 | 10.918 | 0.000 | 0.000 |

All candidate budgets remained at zero for both greedy code measures. The 128-update candidate had the lowest mean BPB among eligible budgets; even it had worse BPB than the eight-update reference. This is evidence of failure to achieve useful generalization in this setup, not evidence that more training improves coherence.

## Held-out quality, size, and throughput

Every row has n=3. Quality rates are means across seeds; times and memory can be affected by concurrent work.

| Arm | Active | Total | BPB | B=1 tok/s | B=16 tok/s | B=64 tok/s | Greedy exact | Greedy AST | Sampled exact | Sampled AST |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| moe_trace:tmt0 | 412451 | 1198889 | 5.690 | 3447 | 44605 | 105351 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:active:tmt0 | 412705 | 412705 | 8.149 | 9166 | 118918 | 246899 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:active:tmt1 | 412449 | 412449 | 8.477 | 7852 | 109916 | 271858 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:active:gdn | 412195 | 412195 | 7.546 | 4178 | 58935 | 180628 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:active:cms | 412199 | 412199 | 9.752 | 4316 | 57303 | 158240 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:total:tmt0 | 1199137 | 1199137 | 8.110 | 8546 | 92702 | 175563 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:total:tmt1 | 1198881 | 1198881 | 7.711 | 7056 | 86093 | 144807 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:total:gdn | 1199139 | 1199139 | 7.216 | 3932 | 51778 | 129623 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:tmt0:total:cms | 1199143 | 1199143 | 10.534 | 3757 | 51403 | 125531 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0 | 419881 | 1206319 | 7.715 | 2311 | 32461 | 70707 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:active:tmt0 | 419873 | 419873 | 8.306 | 8574 | 122242 | 300948 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:active:tmt1 | 420129 | 420129 | 8.578 | 7368 | 87763 | 263404 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:active:gdn | 419875 | 419875 | 7.291 | 4045 | 57657 | 174763 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:active:cms | 419879 | 419879 | 9.006 | 4263 | 55522 | 159232 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:total:tmt0 | 1206305 | 1206305 | 8.111 | 7520 | 89549 | 199994 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:total:tmt1 | 1206561 | 1206561 | 8.009 | 6916 | 78799 | 142187 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:total:gdn | 1206307 | 1206307 | 7.117 | 3775 | 50588 | 120859 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:tmt0:total:cms | 1206311 | 1206311 | 10.868 | 3810 | 48310 | 128667 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn | 158501 | 183089 | 4.963 | 1990 | 30491 | 98565 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:active:tmt0 | 158753 | 158753 | 9.176 | 8237 | 131923 | 399919 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:active:tmt1 | 158497 | 158497 | 8.887 | 9034 | 128675 | 344799 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:active:gdn | 158755 | 158755 | 5.840 | 4237 | 65160 | 212958 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:active:cms | 158247 | 158247 | 6.200 | 4830 | 60264 | 195867 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:total:tmt0 | 183329 | 183329 | 9.402 | 8864 | 134398 | 371997 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:total:tmt1 | 183073 | 183073 | 9.912 | 8979 | 128244 | 315477 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:total:gdn | 183331 | 183331 | 6.991 | 3921 | 55026 | 210502 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace:gdn:total:cms | 183335 | 183335 | 8.023 | 4233 | 62769 | 224323 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn | 165931 | 190519 | 7.962 | 1502 | 22186 | 75647 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:active:tmt0 | 165921 | 165921 | 9.779 | 8640 | 121046 | 346874 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:active:tmt1 | 166177 | 166177 | 10.871 | 8387 | 104246 | 371504 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:active:gdn | 165923 | 165923 | 6.791 | 4350 | 59020 | 215867 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:active:cms | 165927 | 165927 | 7.274 | 4386 | 55312 | 200693 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:total:tmt0 | 190497 | 190497 | 8.865 | 8511 | 133277 | 352160 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:total:tmt1 | 190753 | 190753 | 9.260 | 6858 | 115197 | 295307 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:total:gdn | 190499 | 190499 | 6.657 | 4723 | 67826 | 213520 | 0.000 | 0.000 | 0.000 | 0.000 |
| moe_trace_cms:gdn:total:cms | 190503 | 190503 | 8.437 | 4561 | 63224 | 227905 | 0.000 | 0.000 | 0.000 | 0.000 |

## Surface coherence and routing

Prose balanced delimiters, indentation validity, and repetition are fractions of seeds; distinct-1/2 are means of whitespace word n-gram uniqueness. Code indentation and balance are fractions of completions. Routing entropy is normalized, and dead experts are counted on the first held-out prose sentence. Dashes mark dense arms.

| Arm | Greedy code indent | Greedy code balanced | Prose balanced | Prose indent | Repetition | Distinct-1 | Distinct-2 | Routing entropy | Dead experts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| moe_trace:tmt0 | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.944 | 1.000 | 0.882 | 0.000 |
| moe_trace:tmt0:active:tmt0 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.333 | — | — |
| moe_trace:tmt0:active:tmt1 | 0.000 | 0.889 | 0.667 | 1.000 | 0.000 | 0.875 | 0.905 | — | — |
| moe_trace:tmt0:active:gdn | 0.000 | 0.778 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace:tmt0:active:cms | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.867 | 0.333 | — | — |
| moe_trace:tmt0:total:tmt0 | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.907 | 1.000 | — | — |
| moe_trace:tmt0:total:tmt1 | 0.000 | 1.000 | 0.333 | 1.000 | 0.000 | 0.754 | 0.889 | — | — |
| moe_trace:tmt0:total:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace:tmt0:total:cms | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.944 | 1.000 | — | — |
| moe_trace_cms:tmt0 | 0.000 | 1.000 | 0.333 | 0.333 | 0.000 | 1.000 | 1.000 | 0.975 | 0.000 |
| moe_trace_cms:tmt0:active:tmt0 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.952 | 0.667 | — | — |
| moe_trace_cms:tmt0:active:tmt1 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.667 | — | — |
| moe_trace_cms:tmt0:active:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.933 | 1.000 | — | — |
| moe_trace_cms:tmt0:active:cms | 0.111 | 0.889 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:tmt0:total:tmt0 | 0.000 | 1.000 | 0.333 | 0.667 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:tmt0:total:tmt1 | 0.000 | 1.000 | 0.333 | 0.333 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:tmt0:total:gdn | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:tmt0:total:cms | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.944 | 1.000 | — | — |
| moe_trace:gdn | 0.000 | 1.000 | 0.667 | 1.000 | 0.000 | 0.750 | 0.762 | 0.807 | 1.000 |
| moe_trace:gdn:active:tmt0 | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 1.000 | 0.667 | — | — |
| moe_trace:gdn:active:tmt1 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.667 | 0.667 | — | — |
| moe_trace:gdn:active:gdn | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.880 | 1.000 | — | — |
| moe_trace:gdn:active:cms | 0.000 | 1.000 | 0.667 | 0.667 | 0.333 | 0.681 | 0.681 | — | — |
| moe_trace:gdn:total:tmt0 | 0.111 | 0.889 | 1.000 | 1.000 | 0.000 | 0.958 | 0.667 | — | — |
| moe_trace:gdn:total:tmt1 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.907 | 0.667 | — | — |
| moe_trace:gdn:total:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace:gdn:total:cms | 0.111 | 0.889 | 1.000 | 1.000 | 0.000 | 0.905 | 1.000 | — | — |
| moe_trace_cms:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.667 | 0.832 | 0.000 |
| moe_trace_cms:gdn:active:tmt0 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:gdn:active:tmt1 | 0.000 | 1.000 | 0.667 | 1.000 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:gdn:active:gdn | 0.000 | 1.000 | 0.333 | 0.667 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:gdn:active:cms | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | — | — |
| moe_trace_cms:gdn:total:tmt0 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.667 | — | — |
| moe_trace_cms:gdn:total:tmt1 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.933 | 1.000 | — | — |
| moe_trace_cms:gdn:total:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | — | — |
| moe_trace_cms:gdn:total:cms | 0.111 | 1.000 | 0.667 | 1.000 | 0.000 | 1.000 | 0.667 | — | — |

## Sampled surface coherence

| Arm | Sampled code indent | Sampled code balanced | Prose balanced | Prose indent | Repetition | Distinct-1 | Distinct-2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe_trace:tmt0 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace:tmt0:active:tmt0 | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 1.000 | 0.667 |
| moe_trace:tmt0:active:tmt1 | 0.000 | 0.889 | 0.333 | 0.333 | 0.000 | 1.000 | 1.000 |
| moe_trace:tmt0:active:gdn | 0.111 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace:tmt0:active:cms | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.863 | 1.000 |
| moe_trace:tmt0:total:tmt0 | 0.111 | 0.889 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 |
| moe_trace:tmt0:total:tmt1 | 0.000 | 1.000 | 0.333 | 0.333 | 0.000 | 1.000 | 1.000 |
| moe_trace:tmt0:total:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace:tmt0:total:cms | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.889 | 0.933 |
| moe_trace_cms:tmt0 | 0.111 | 1.000 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 |
| moe_trace_cms:tmt0:active:tmt0 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace_cms:tmt0:active:tmt1 | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.917 | 1.000 |
| moe_trace_cms:tmt0:active:gdn | 0.000 | 0.889 | 0.667 | 0.667 | 0.000 | 0.944 | 0.667 |
| moe_trace_cms:tmt0:active:cms | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.867 | 0.967 |
| moe_trace_cms:tmt0:total:tmt0 | 0.000 | 1.000 | 0.333 | 0.333 | 0.000 | 0.963 | 1.000 |
| moe_trace_cms:tmt0:total:tmt1 | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 1.000 | 0.667 |
| moe_trace_cms:tmt0:total:gdn | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 |
| moe_trace_cms:tmt0:total:cms | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.933 | 1.000 |
| moe_trace:gdn | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 |
| moe_trace:gdn:active:tmt0 | 0.111 | 0.889 | 0.667 | 0.667 | 0.000 | 1.000 | 1.000 |
| moe_trace:gdn:active:tmt1 | 0.000 | 1.000 | 0.667 | 1.000 | 0.000 | 0.970 | 1.000 |
| moe_trace:gdn:active:gdn | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.952 | 1.000 |
| moe_trace:gdn:active:cms | 0.000 | 0.889 | 1.000 | 1.000 | 0.000 | 1.000 | 0.667 |
| moe_trace:gdn:total:tmt0 | 0.111 | 0.889 | 1.000 | 1.000 | 0.000 | 1.000 | 0.333 |
| moe_trace:gdn:total:tmt1 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace:gdn:total:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace:gdn:total:cms | 0.111 | 0.889 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace_cms:gdn | 0.000 | 0.889 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace_cms:gdn:active:tmt0 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.963 | 1.000 |
| moe_trace_cms:gdn:active:tmt1 | 0.000 | 1.000 | 0.667 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace_cms:gdn:active:gdn | 0.000 | 1.000 | 0.667 | 0.667 | 0.000 | 0.933 | 1.000 |
| moe_trace_cms:gdn:active:cms | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.667 |
| moe_trace_cms:gdn:total:tmt0 | 0.000 | 1.000 | 0.667 | 1.000 | 0.000 | 1.000 | 1.000 |
| moe_trace_cms:gdn:total:tmt1 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.958 | 1.000 |
| moe_trace_cms:gdn:total:gdn | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.944 | 0.667 |
| moe_trace_cms:gdn:total:cms | 0.111 | 1.000 | 0.667 | 1.000 | 0.000 | 1.000 | 1.000 |

## Paired 95% intervals

Each cell is mean difference [lower, upper], MoE minus baseline. Throughput differences are in tokens/second; code differences are fractions.

| Comparison | BPB | B=1 | B=16 | B=64 |
|---|---:|---:|---:|---:|
| moe_trace:tmt0:active:tmt0 | -2.459 [-2.883, -2.035] | -5719.167 [-7327.408, -4110.926] | -74312.994 [-108661.422, -39964.565] | -141548.054 [-235839.317, -47256.792] |
| moe_trace:tmt0:active:tmt1 | -2.786 [-3.492, -2.080] | -4404.715 [-6768.398, -2041.032] | -65311.458 [-117029.269, -13593.646] | -166506.639 [-267245.426, -65767.852] |
| moe_trace:tmt0:active:gdn | -1.855 [-3.187, -0.524] | -731.100 [-1570.570, +108.369] | -14330.046 [-19955.064, -8705.027] | -75276.625 [-97278.303, -53274.948] |
| moe_trace:tmt0:active:cms | -4.062 [-4.322, -3.801] | -869.453 [-1422.791, -316.116] | -12697.683 [-34213.551, +8818.184] | -52888.639 [-135230.977, +29453.699] |
| moe_trace:tmt0:total:tmt0 | -2.419 [-3.253, -1.585] | -5099.017 [-5709.517, -4488.518] | -48097.374 [-98359.230, +2164.482] | -70212.006 [-219330.215, +78906.203] |
| moe_trace:tmt0:total:tmt1 | -2.021 [-3.223, -0.819] | -3609.085 [-4632.569, -2585.601] | -41488.361 [-104632.367, +21655.646] | -39455.464 [-59341.222, -19569.706] |
| moe_trace:tmt0:total:gdn | -1.525 [-3.453, +0.402] | -485.335 [-1561.548, +590.878] | -7173.195 [-27188.442, +12842.052] | -24272.039 [-113089.971, +64545.893] |
| moe_trace:tmt0:total:cms | -4.844 [-11.298, +1.611] | -310.143 [-1598.088, +977.802] | -6798.160 [-24511.284, +10914.964] | -20179.868 [-93801.403, +53441.668] |
| moe_trace_cms:tmt0:active:tmt0 | -0.592 [-3.078, +1.895] | -6263.620 [-7574.849, -4952.391] | -89781.087 [-111508.577, -68053.597] | -230240.833 [-330319.491, -130162.174] |
| moe_trace_cms:tmt0:active:tmt1 | -0.863 [-4.005, +2.279] | -5057.131 [-6719.016, -3395.246] | -55302.081 [-80396.770, -30207.391] | -192696.952 [-251204.345, -134189.560] |
| moe_trace_cms:tmt0:active:gdn | +0.424 [-2.638, +3.485] | -1734.721 [-2313.155, -1156.287] | -25195.322 [-37208.715, -13181.930] | -104056.006 [-169149.131, -38962.881] |
| moe_trace_cms:tmt0:active:cms | -1.291 [-3.290, +0.708] | -1952.281 [-2728.849, -1175.714] | -23061.202 [-46921.505, +799.101] | -88524.790 [-193165.912, +16116.332] |
| moe_trace_cms:tmt0:total:tmt0 | -0.396 [-4.468, +3.675] | -5209.511 [-7233.815, -3185.207] | -57087.274 [-67235.003, -46939.544] | -129286.916 [-212769.531, -45804.301] |
| moe_trace_cms:tmt0:total:tmt1 | -0.295 [-2.261, +1.672] | -4605.478 [-6028.748, -3182.207] | -46337.929 [-49561.731, -43114.128] | -71479.920 [-182797.936, +39838.096] |
| moe_trace_cms:tmt0:total:gdn | +0.598 [-1.583, +2.778] | -1464.250 [-2780.401, -148.099] | -18126.505 [-38663.022, +2410.013] | -50151.610 [-97792.219, -2511.002] |
| moe_trace_cms:tmt0:total:cms | -3.153 [-8.003, +1.697] | -1499.075 [-4122.584, +1124.433] | -15848.896 [-33466.783, +1768.991] | -57960.377 [-111064.332, -4856.422] |
| moe_trace:gdn:active:tmt0 | -4.213 [-4.978, -3.447] | -6246.686 [-9494.366, -2999.006] | -101431.782 [-119238.507, -83625.058] | -301353.405 [-480640.257, -122066.553] |
| moe_trace:gdn:active:tmt1 | -3.923 [-4.593, -3.253] | -7043.291 [-8611.414, -5475.167] | -98183.666 [-138287.669, -58079.663] | -246233.393 [-421252.042, -71214.744] |
| moe_trace:gdn:active:gdn | -0.877 [-2.187, +0.434] | -2246.523 [-3041.810, -1451.235] | -34668.344 [-40877.516, -28459.171] | -114393.135 [-140239.318, -88546.952] |
| moe_trace:gdn:active:cms | -1.237 [-1.940, -0.533] | -2839.140 [-3074.507, -2603.773] | -29772.035 [-58029.597, -1514.473] | -97302.166 [-167458.843, -27145.490] |
| moe_trace:gdn:total:tmt0 | -4.438 [-4.696, -4.181] | -6873.623 [-8785.405, -4961.841] | -103906.755 [-168214.028, -39599.483] | -273431.616 [-529681.111, -17182.122] |
| moe_trace:gdn:total:tmt1 | -4.949 [-5.243, -4.655] | -6988.455 [-9077.911, -4898.999] | -97752.376 [-138709.967, -56794.785] | -216911.411 [-461255.813, +27432.991] |
| moe_trace:gdn:total:gdn | -2.027 [-3.173, -0.881] | -1931.057 [-4683.623, +821.510] | -24534.814 [-56128.928, +7059.301] | -111936.866 [-167108.975, -56764.756] |
| moe_trace:gdn:total:cms | -3.060 [-3.516, -2.604] | -2242.815 [-4407.416, -78.214] | -32277.954 [-47457.181, -17098.727] | -125757.930 [-208335.334, -43180.525] |
| moe_trace_cms:gdn:active:tmt0 | -1.817 [-2.778, -0.856] | -7138.385 [-10280.652, -3996.118] | -98859.414 [-186740.711, -10978.117] | -271227.190 [-337746.576, -204707.803] |
| moe_trace_cms:gdn:active:tmt1 | -2.909 [-3.538, -2.280] | -6885.413 [-11297.102, -2473.725] | -82059.481 [-165997.938, +1878.976] | -295856.951 [-442864.215, -148849.686] |
| moe_trace_cms:gdn:active:gdn | +1.171 [+0.771, +1.570] | -2847.709 [-3761.501, -1933.916] | -36833.798 [-55862.547, -17805.049] | -140220.717 [-199691.109, -80750.325] |
| moe_trace_cms:gdn:active:cms | +0.688 [-0.105, +1.481] | -2883.999 [-5231.050, -536.948] | -33126.168 [-37017.048, -29235.289] | -125045.881 [-169194.861, -80896.902] |
| moe_trace_cms:gdn:total:tmt0 | -0.903 [-2.365, +0.559] | -7008.679 [-10893.483, -3123.874] | -111091.072 [-142780.506, -79401.637] | -276513.765 [-440592.644, -112434.887] |
| moe_trace_cms:gdn:total:tmt1 | -1.298 [-2.694, +0.097] | -5355.803 [-10946.784, +235.179] | -93010.533 [-149033.031, -36988.036] | -219660.697 [-362050.945, -77270.449] |
| moe_trace_cms:gdn:total:gdn | +1.305 [+0.176, +2.435] | -3220.784 [-4770.746, -1670.822] | -45639.732 [-65533.716, -25745.748] | -137873.516 [-223973.943, -51773.089] |
| moe_trace_cms:gdn:total:cms | -0.475 [-1.711, +0.762] | -3058.585 [-5200.566, -916.605] | -41037.521 [-84627.934, +2552.892] | -152258.035 [-260768.269, -43747.800] |

| Comparison | Greedy exact | Greedy AST | Sampled exact | Sampled AST |
|---|---:|---:|---:|---:|
| moe_trace:tmt0:active:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:tmt0:active:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:tmt0:active:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:tmt0:active:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:tmt0:total:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:tmt0:total:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:tmt0:total:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:tmt0:total:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:active:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:active:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:active:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:active:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:total:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:total:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:total:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:tmt0:total:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:active:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:active:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:active:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:active:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:total:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:total:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:total:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace:gdn:total:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:active:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:active:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:active:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:active:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:total:tmt0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:total:tmt1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:total:gdn | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| moe_trace_cms:gdn:total:cms | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## Contention and limitations

The runner recorded 227 periodic and final process samples; 227 included another matching Python/Metal process with nonzero reported CPU use. The maximum combined competing reported CPU use was 121.8%. The samples are a process-level proxy, not GPU utilization or proof of exclusive access. A concurrent experiment was observed, so throughput comparisons should be interpreted as contended measurements.
The study uses a small synthetic corpus and three held-out prompts per task; greedy code validity can remain zero despite longer training. Routing loads reflect one prose sentence. The expert block uses truncated gradients, not the original eligibility-trace training contract. Inference throughput includes the full model and recurrent window path, not an isolated kernel microbenchmark.
