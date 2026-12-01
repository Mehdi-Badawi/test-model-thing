# Wave 19: trained-embedding OOD and eight-night routing

Code and tests were frozen at `91759de6185dd004ec6d4951d5ab3793018fb78a`, before the single held-out run. The runner enforced the exact freeze and a clean non-ignored tree before and after the run. The preceding full suite ran on `Device(gpu, 0)`: **302 passed, 0 failed, 0 skipped in 44.45 seconds** (44.489 seconds measured around pytest). MLX was 0.32.5. Development used seeds 11 and 22; the globally fresh held-out seeds were 275, 286 and 297. The three held-out trained-name pools and all five high-byte control pools are pairwise disjoint within each pool family. Of 32 development trained names, 30 occur among the 48 held-out trained names. The splits share the same 52-letter ASCII alphabet, so seed independence does not imply name independence.

## Protocol and limits

This remains a synthetic, single-byte, four-choice task, not natural-language entity recognition. Each seed reserves 16 printable letter keys for warmup-only entities; the existing 48 active/background names are reassigned among other printable single-byte symbols, with the same cohort sizes, targets and templates. This changes the symbol distribution relative to Wave 18 and limits direct numerical comparisons. The 16 letter keys occur in actual consumed warmup documents at the key position. For each key, the runner also checks that its embedding changes beyond the shared AdamW decay measured on a never-presented high-byte control. Active enrollment and background-negative enrollment exclude all 16 names. The separate high-byte controls never appear as warmup inputs or targets; their embeddings can still undergo optimizer weight decay.

`CanonicalRouter.embed` rewrites every query to `Save code -> <key><target>` before the neutral-token contrast and cosine comparisons with prototypes and background vectors. It reads the causal model at the key position, so the following target byte cannot affect the key feature. Each query with the same key therefore produces the same normalized vector and gate. Cosine matching on this key-byte feature behaves much like key-level matching even without a key-to-slot lookup table. The parser ignores the prefix and assumes a single-byte key immediately before the target and optional period. An unrelated prefix can still activate an enrolled key at that position.

Development compared thresholds 0.90, 0.94, 0.96, 0.98 and 0.99. All four dev configurations had 32/32 Save and Read activations at every threshold. The choice of 0.99 was fixed before held-out evaluation and was informed in part by the `dim=512`, seed 22 result, where 0.96 admitted 1/16 trained OOD keys and 0.99 admitted 0/16.

In a reconstruction of the Wave 18 router on its original corpus, 512/253 routed 29/32 evaluation queries: two failed the 0.96 threshold and one failed the background comparison. It routed 17/32 Read training rows: 11 fell below threshold and four more failed the background comparison. The reported 12/32 Read-row loss was not independently reproduced in this reconstruction. Save enrollment compared a template with itself, whereas Read and Rave introduced a contextual representation shift; threshold and background competition rejected some of those shifts.

Each arm receives 64 updates and 16,384 presented CE targets per night for eight nights. The adapter uses a frozen base, rank 32, zero-up initialization, contrastive readout and fact-token weight 32; each active slot's loss is normalized separately. The adapter rates selected on dev were 0.006 (256) and 0.003 (512). Online rates were 0.006 and 0.003 respectively; Selective LwF used 0.003 and weight 1 in both dimensions. Online and LwF update the whole model; LwF adds a teacher KL objective. The adapter updates 65,664 and 98,432 parameters on bases of 921,345 and 3,415,297, respectively, and performs router and neutral-context forwards. Equal updates and presented targets are not equal FLOPs, trainable parameters, active targets, objective or wall time; FLOPs were not measured. Retention measures the complete routed system and is limited by base accuracy. Detach parity is a separate claim.

The adapter's hard-coded 32× fact-token weighting at position `13` uses knowledge of the answer position. The baseline CE terms weight token positions uniformly.

## Development sweep

Each arm had three 64-update/night training candidates per dimension and seed in this sprint. Online tested learning rates 0.0015, 0.003 and 0.006; Selective LwF paired those rates with weights 0.25, 1 and 4, respectively; the adapter tested the same three learning rates. We selected the highest mean updated recall over all eight nights and both dev seeds, separately for each arm and dimension. The LwF search is a three-point paired grid, not a factorial search. Earlier waves also tuned the inherited adapter architecture and other settings; equal candidate counts here do not equalize all historical tuning effort.

| Dim | Candidate | Mean all-night updated | Mean N8 updated | Mean N8 unchanged |
| ---: | --- | ---: | ---: | ---: |
| 256 | Adapter lr=0.0015 | 95.70 | 90.62 | 56.25 |
| 256 | Adapter lr=0.003 | 99.22 | 100.00 | 56.25 |
| 256 | Adapter lr=0.006 | 100.00 | 100.00 | 56.25 |
| 256 | Online lr=0.0015 weight=0 | 95.70 | 96.88 | 34.38 |
| 256 | Online lr=0.003 weight=0 | 98.83 | 96.88 | 25.00 |
| 256 | Online lr=0.006 weight=0 | 99.22 | 100.00 | 34.38 |
| 256 | Selective LwF lr=0.0015 weight=0.25 | 95.31 | 96.88 | 37.50 |
| 256 | Selective LwF lr=0.003 weight=1 | 99.22 | 96.88 | 25.00 |
| 256 | Selective LwF lr=0.006 weight=4 | 83.59 | 93.75 | 40.62 |
| 512 | Adapter lr=0.0015 | 96.88 | 93.75 | 34.38 |
| 512 | Adapter lr=0.003 | 99.22 | 100.00 | 34.38 |
| 512 | Adapter lr=0.006 | 98.05 | 100.00 | 34.38 |
| 512 | Online lr=0.0015 weight=0 | 85.55 | 90.62 | 43.75 |
| 512 | Online lr=0.003 weight=0 | 93.36 | 87.50 | 31.25 |
| 512 | Online lr=0.006 weight=0 | 92.19 | 100.00 | 37.50 |
| 512 | Selective LwF lr=0.0015 weight=0.25 | 84.77 | 87.50 | 40.62 |
| 512 | Selective LwF lr=0.003 weight=1 | 92.58 | 90.62 | 37.50 |
| 512 | Selective LwF lr=0.006 weight=4 | 62.11 | 71.88 | 43.75 |

The original dev baseline sweep used threshold 0.96 and adapter rate 0.003, before the threshold and adapter-rate selection; the separate adapter sweep used 0.99. The dev verification file rechecked the final 0.99 threshold and embedding updates. All enrolled template gates were identical at 0.96 and 0.99 on the dev configurations, so the earlier 0.003 adapter training scores have the same gates as the selected router. Dev tables below use the selected adapter result and selected baseline candidates.

| Dim | Seed | Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 unchanged | N8 new |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 11 | Adapter | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 62.50 | 100.00 |
| 256 | 11 | Online | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 37.50 | 100.00 |
| 256 | 11 | Selective LwF | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 12.50 | 100.00 |
| 256 | 22 | Adapter | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 50.00 | 100.00 |
| 256 | 22 | Online | 87.50 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 31.25 | 100.00 |
| 256 | 22 | Selective LwF | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 93.75 | 93.75 | 37.50 | 100.00 |
| 512 | 11 | Adapter | 100.00 | 100.00 | 100.00 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 31.25 | 100.00 |
| 512 | 11 | Online | 93.75 | 87.50 | 93.75 | 100.00 | 93.75 | 93.75 | 87.50 | 87.50 | 50.00 | 100.00 |
| 512 | 11 | Selective LwF | 93.75 | 93.75 | 93.75 | 100.00 | 93.75 | 81.25 | 93.75 | 87.50 | 50.00 | 100.00 |
| 512 | 22 | Adapter | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 93.75 | 100.00 | 37.50 | 93.75 |
| 512 | 22 | Online | 87.50 | 93.75 | 100.00 | 87.50 | 100.00 | 100.00 | 100.00 | 87.50 | 12.50 | 100.00 |
| 512 | 22 | Selective LwF | 87.50 | 81.25 | 93.75 | 93.75 | 100.00 | 93.75 | 100.00 | 93.75 | 25.00 | 100.00 |

## Held-out eight-night results

Updated recall is four-way accuracy (%); N8 unchanged and new use 16 facts each. These are descriptive results from three synthetic seeds, not population guarantees. The 512 adapter averaged 95.83% at N8, but seed 275 reached 87.50%; both tuned baselines reached 100% N8 on all three 512 seeds. The 512 adapter's minimum nightly value was 87.50%.

| Dim | Seed | Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 unchanged | N8 new |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 275 | Adapter | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 56.25 | 100.00 |
| 256 | 275 | Online lr=0.006 weight=0 | 56.25 | 81.25 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 31.25 | 100.00 |
| 256 | 275 | Selective LwF lr=0.003 weight=1 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 18.75 | 100.00 |
| 256 | 286 | Adapter | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 62.50 | 100.00 |
| 256 | 286 | Online lr=0.006 weight=0 | 81.25 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 93.75 | 12.50 | 100.00 |
| 256 | 286 | Selective LwF lr=0.003 weight=1 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 31.25 | 100.00 |
| 256 | 297 | Adapter | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 31.25 | 100.00 |
| 256 | 297 | Online lr=0.006 weight=0 | 75.00 | 100.00 | 87.50 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 43.75 | 100.00 |
| 256 | 297 | Selective LwF lr=0.003 weight=1 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 93.75 | 100.00 | 25.00 | 100.00 |
| 512 | 275 | Adapter | 100.00 | 93.75 | 100.00 | 87.50 | 100.00 | 87.50 | 100.00 | 87.50 | 31.25 | 100.00 |
| 512 | 275 | Online lr=0.003 weight=0 | 87.50 | 93.75 | 100.00 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 12.50 | 100.00 |
| 512 | 275 | Selective LwF lr=0.003 weight=1 | 87.50 | 87.50 | 93.75 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 12.50 | 100.00 |
| 512 | 286 | Adapter | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 37.50 | 100.00 |
| 512 | 286 | Online lr=0.003 weight=0 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 93.75 | 100.00 | 37.50 | 100.00 |
| 512 | 286 | Selective LwF lr=0.003 weight=1 | 93.75 | 100.00 | 93.75 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 31.25 | 100.00 |
| 512 | 297 | Adapter | 100.00 | 100.00 | 100.00 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 25.00 | 100.00 |
| 512 | 297 | Online lr=0.003 weight=0 | 87.50 | 100.00 | 93.75 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 43.75 | 100.00 |
| 512 | 297 | Selective LwF lr=0.003 weight=1 | 56.25 | 87.50 | 68.75 | 68.75 | 81.25 | 100.00 | 93.75 | 100.00 | 25.00 | 100.00 |

## Routing, OOD and detach

| Dim | Seed | Save correct | Read correct | Rave correct | Trained OOD active | Untrained OOD active | Min warmup presentations | Min update beyond decay |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 275 | 32/32 | 32/32 | 32/32 | 0/16 | 0/16 | 10 | 0.180712 |
| 256 | 286 | 32/32 | 32/32 | 32/32 | 0/16 | 0/16 | 10 | 0.194712 |
| 256 | 297 | 32/32 | 32/32 | 32/32 | 0/16 | 0/16 | 10 | 0.137518 |
| 512 | 275 | 32/32 | 32/32 | 32/32 | 0/16 | 0/16 | 10 | 0.189633 |
| 512 | 286 | 32/32 | 32/32 | 32/32 | 0/16 | 0/16 | 10 | 0.194419 |
| 512 | 297 | 32/32 | 32/32 | 32/32 | 0/16 | 0/16 | 10 | 0.225792 |

Across dimensions and seeds, `Save`, `Read` and `Rave` coverage were each 192/192. The `Read` and `Rave` routing results hold by construction once `Save` successfully enrolls a key. Their 32/32 counts per configuration provide no independent evidence of template generalization beyond the enrolled-key routing and OOD rejection tested here.

Trained OOD and untrained-byte activations were both at the floor, 0/96 vs 0/96. The reported 0 pp gap describes rejection at the `cos 0.99` cutoff, where an other-key score below the cutoff is rejected and the background comparison can also veto a match. These counts alone cannot establish that every rejected key scored below 0.99 or that embedding training had zero effect. Reporting cosine-score margin distributions is deferred to downstream follow-up. Dimension pairs share each seed's names, so the counts are paired checks.

All 48 adapter/night checks verified identical frozen base parameters and maximum absolute detached logit difference exactly 0.0. The counts and minimum embedding changes above come from the actual warmup schedule, not just corpus membership.

The held-out process was externally sampled 170 times over 178.557 seconds via process command lines. Competing commands matching Metal/MLX/pytest/TemporalWiki appeared in 0 samples; TemporalWiki appeared in 0. This method excludes the experiment, sampler and sampler parent, does not prove GPU utilization, and can miss GPU clients whose command lines do not match.

## Evidence and reproduction

The completed Claude Sonnet 5.5 audit `R-AUDIT-CLAUDE-MLX-TRAINED-OOD-8NIGHT` returned **APPROVED WITH RESERVATIONS** and reported **283 passed, 19 skipped (Metal), 0 failed in 304s** on Host R WSL1 CPU.

The original `runs/` outputs, their six hashes and the 170 process samples rely on run attestation. Independent verification of the experimental results requires reproduction on Metal. The hashes identify the original artifacts, while the sampler attests to the command lines observed during that run.

Ignored raw outputs (SHA-256):

- `runs/wave19-dev-v2.jsonl`: `184d30feb0bf64da61015f9595c90d5f2a7eefe82242a03919e464aa1f84b79f`
- `runs/wave19-dev-adapter-sweep.jsonl`: `184555040392d16b22fe54fa78fa0037a5621218b7b00aceed15da1e22f6738b`
- `runs/wave19-dev-verify.jsonl`: `3a3a29d9f27b703450f22bcf66f5fbedf91060db90d241e270f855a461f36a1b`
- `runs/wave19-old-router-diagnostic.jsonl`: `c9a7362dda1bcfc54f37a1a744f0dad5fa9c32775e84c3f5762d4f47528ca0ed`
- `runs/wave19-heldout.jsonl`: `40f7261026fbd61e6039b0d8d9393c2f1efa7c76498f7df1564d3567e96c13c5`
- `runs/wave19-heldout-sampling.json`: `71e8e890f47cbdf976f5083bf708af4d61206a9b2cab64b4fb3848b410d9c60c`

```sh
python -m tmt.runtime.metal_trained_ood --output runs/new-dev.jsonl --seeds 11 22 --sweep
python -m tmt.runtime.metal_trained_ood --output runs/new-dev-adapter.jsonl --seeds 11 22 --adapter-only --adapter-lrs .0015 .003 .006
python -m tmt.runtime.metal_trained_ood --output runs/new-heldout.jsonl --seeds 275 286 297 --freeze 91759de6185dd004ec6d4951d5ab3793018fb78a
python -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.gpu); print("Device:", mx.default_device(), flush=True); raise SystemExit(pytest.main(["-q"]))'
```

Outputs are exclusive-create. The current sweep uses the final selected router and adapter defaults, whereas the archived initial dev sweep above records the earlier development configuration. The freeze check requires the frozen checkout for held-out reproduction. Before opening any upstream PR, squash or rebase the five ancestors with `.local` author or committer domains (`84cfb17`, `f9e217d`, `e50a855`, `7519f31`, `30b1762`) onto noreply identities. No `runs/` artifacts are tracked.
