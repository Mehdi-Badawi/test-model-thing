# Wave 17: frozen-trunk adapter recall

The code and tests were frozen at `f3a404816f16c1022505a4b5ad5b0083d9e10091` before any held-out run. Development used seeds 11 and 22; held-out seeds 132, 143 and 154 were run once from that commit. The runner used MLX 0.32.5 on native Apple Silicon `Device(gpu, 0)`. This is a synthetic, single-revision, one-byte-name task, not a test of natural names or general language. Each partition has 16 facts per seed. Percentages below are mean ± **sample** SD over the three seeds, followed by the individual values in seed order 132, 143, 154. Dimensions and slot counts are paired evaluations, not independent samples.

## What changed and what the development experiments show

The original rank-8 adapter used the full contextual final representation, zero-initialized its up projection, and initialized a fresh AdamW optimizer's step counter from the base model's 32 warmup steps despite having fresh moments. Its ordinary token loss spreads weight across all 16 positions, only one of which is the fact target. Increasing rank or changing placement alone did not reliably solve the gap in the tested 16-update setting. This is evidence about this benchmark, not a proof that any one mechanism is the universal cause.

The following development diagnostic used dimension 512, K=2, seeds 11 and 22, the then-current router threshold 0.94, 16 updates, learning rate 0.003, zero-up initialization, fresh optimizer step 0, and unweighted token CE. Each cell is `new / updated` recall, in seed order 11; 22. Readout is a low-rank decoder residual; final FFN adds a low-rank residual to the final layer's FFN input projection and the readout; all FFN adds one to each layer's FFN input projection and the readout. These are gated per-slot low-rank projections, not a sweep of every possible LoRA placement.

| Placement | Rank 16 | Rank 32 | Rank 64 |
|---|---|---|---|
| Readout | 25.00 / 43.75; 31.25 / 37.50 | 25.00 / 31.25; 25.00 / 12.50 | 31.25 / 31.25; 25.00 / 25.00 |
| Final FFN + readout | 25.00 / 43.75; 37.50 / 37.50 | 25.00 / 31.25; 37.50 / 25.00 | 18.75 / 18.75; 25.00 / 50.00 |
| All FFNs + readout | 37.50 / 31.25; 12.50 / 12.50 | 31.25 / 37.50; 43.75 / 12.50 | 25.00 / 31.25; 31.25 / 18.75 |

At rank 32 with the fact-position loss weighted 32:1, learning rates 0.003, 0.01 and 0.03 and the three placements still did not consistently reach the target at 16 updates. At readout/0.003, a four-step LR warmup gave new/updated recall of 31.25/50.00 and 37.50/56.25; small random up initialization gave 31.25/31.25 and 56.25/56.25; inheriting the base step with fresh moments gave 43.75/31.25 and 43.75/62.50. These are limited comparisons, not a comprehensive optimizer or initialization search.

The selected adapter instead applies its readout to the difference between the query's final representation and the same sequence with the symbol replaced by `?`, reusing the router's same-context contrast idea. It uses rank 32, zero-up initialization, AdamW from step 0 at constant LR 0.003, no LR warmup, and 64 updates. Its CE gives the fact-target position weight 32 and every other position weight 1, normalized to preserve total token weight; the loss sums the mean for each occupied slot. On the dimension-512/K=2 development comparison at 64 updates, otherwise identical non-contrast readout produced new recall 37.50%, 62.50% and updated recall 81.25%, 100.00%; contrast produced new 93.75%, 100.00% and updated 100.00%, 100.00%. The contrast and longer budget are therefore supported by this controlled comparison, though their interaction with the loss and task format limits the conclusion. The selected configuration achieved new recall 93.75–100% and updated recall 100% across both dimensions, both K values and both development seeds.

The router threshold was selected on development data. The original 0.94 threshold activated 4 of 45 distinct printable never-seen names at dimension 256/seed 22; 0.96 rejected all 45 in the development matrix. The router retains the background comparison and same-context neutral contrast; it has no name-to-slot lookup. The stricter threshold can reject legitimate inputs, as the held-out results below show.

## Held-out results

| Dim | K | Adapter new | Adapter updated | Online new | Online updated |
|---:|---:|---|---|---|---|
| 256 | 2 | 97.92 ± 3.61 (93.75, 100, 100) | 97.92 ± 3.61 (93.75, 100, 100) | 100 ± 0 (100, 100, 100) | 100 ± 0 (100, 100, 100) |
| 256 | 4 | 97.92 ± 3.61 (100, 93.75, 100) | 100 ± 0 (100, 100, 100) | 100 ± 0 (100, 100, 100) | 100 ± 0 (100, 100, 100) |
| 512 | 2 | 95.83 ± 3.61 (93.75, 93.75, 100) | 100 ± 0 (100, 100, 100) | 95.83 ± 3.61 (93.75, 93.75, 100) | 91.67 ± 9.55 (81.25, 93.75, 100) |
| 512 | 4 | 97.92 ± 3.61 (93.75, 100, 100) | 100 ± 0 (100, 100, 100) | 95.83 ± 3.61 (93.75, 93.75, 100) | 91.67 ± 9.55 (81.25, 93.75, 100) |

**Unchanged-fact recall remained low at roughly 42–54% in the frozen base with the adapter attached.** Unchanged-fact recall for the adapter was 54.17 ± 13.01 (50.00, 68.75, 43.75) at dimension 256 and 41.67 ± 9.55 (31.25, 50.00, 43.75) at dimension 512, for either K. Online was 45.83 ± 7.22 (37.50, 50.00, 50.00) and 41.67 ± 13.01 (37.50, 31.25, 56.25), respectively. These are separate from new/updated recall.

Every held-out configuration rejected all **16 distinct disjoint held-out byte-symbol names** (0/16 for each seed and each dimension/K), with detach maximum absolute logit difference exactly **0.0** in all 12 runs. Development's additional byte-symbol probes were 128–143; held-out probes were 144–159. The generated ASCII warmup documents contain neither range. In particular, bytes 144–159 never occur as warmup inputs, so their input vectors in `nn.Embedding(vocab, dim)` remain at untrained random initialization. Rejecting these probes therefore partly tests random vectors. Evaluation of downstream OOD routing with trained embeddings is deferred to follow-up work. The same 16 symbols are reused across seeds and configurations, so these evaluations do not constitute 192 independent names. The 45 printable never-seen names were also 0/45 per run, and 16 warmup-only off-keys were 0/16 per run, but the printable identities were already examined in development and are not independent held-out identities. Zero observed activations is not a population guarantee.

For the standard in-slot query, dimension 512/seed 132 routed 31/32 correctly at both K values; every other held-out configuration routed 32/32 correctly. Thus the stricter rejection threshold has a measurable false-negative cost. The 1/32 stress miss measures standard queries. In training at threshold 0.96, both dimension-512/seed-132 configurations routed 832/1,024 rows, or 13,312 active targets, and rejected 192 rows. Those rejections correspond to 12/32 (37.5%) of the non-prototype `Read`-label rows, repeated across updates. The 0.96 threshold lost 3,072 of 16,384 targets (18.75%). The earlier 0.94 run retained 3,712 of 4,096 targets, a loss of 384 (9.375%), so the rejection rate doubled across the two protocols. The other ten configurations routed all 16,384 targets. Online also scored 93.75% on new facts for seed 132 at dimension 512, so the link between routing losses and recall is inconclusive.

| Dim | K | Frozen base parameters | Adapter trainable parameters | Base + adapter parameters |
|---:|---:|---:|---:|---:|
| 256 | 2 | 921,345 | 32,832 | 954,177 |
| 256 | 4 | 921,345 | 65,664 | 987,009 |
| 512 | 2 | 3,415,297 | 49,216 | 3,464,513 |
| 512 | 4 | 3,415,297 | 98,432 | 3,513,729 |

Every adapter and Online arm made exactly 64 optimizer updates and processed 16,384 CE targets; both start from the same 32-update warmup. The adapter's optimizer starts at step 0 and Online continues at step 32. The original 16-update experiment processed 4,096 targets, so this result uses **4×** its update and target budget; it is not a same-budget improvement over that original experiment. The arms have different trainable parameter counts, CE weighting and compute: the adapter excludes off-gated rows and performs additional neutral and router forwards. Token and update parity do not imply equal FLOPs or equal objectives. Adapter rank, learning rate, fact weight (32), contrast, update count, and routing threshold were tuned on development seeds (11, 22). Online received no comparable search. At dimension 256, Online ties or beats the adapter in every new/updated recall comparison. Interpret the results as comparisons under matched update and processed-target budgets.

## Reproduction and validation

With Python 3.12–3.14 and the project test dependencies installed, run these commands from the repository root. The result files are append-only; use fresh output names for each run. The development sweep varied `--rank` over 16/32/64 and `--placement` over `readout`, `final-ffn`, and `all-ffn`; LR, warmup, initialization, inherited step, weighting and update variations are described above.

```sh
python -m tmt.runtime.metal_adapter_recall --output wave17-dev.jsonl --seeds 11 22 --dims 256 512 --slots 2 4 --rank 32 --placement readout --lr 0.003 --fact-weight 32 --contrast --updates 64
python -m tmt.runtime.metal_adapter_recall --output wave17-heldout.jsonl --seeds 132 143 154 --dims 256 512 --slots 2 4 --rank 32 --placement readout --lr 0.003 --fact-weight 32 --contrast --updates 64
python -m pytest test/runtime/test_metal_ood.py test/runtime/test_metal_router.py -q
python -c 'import mlx.core as mx, pytest; mx.set_default_device(mx.gpu); print("Device:", mx.default_device(), flush=True); raise SystemExit(pytest.main(["-q"]))'
```

The frozen runner uses threshold 0.96; the early development diagnostic table used 0.94 before the threshold change, so the first command reproduces the final selected development configuration, not every historical sweep row. The runner requires Metal and records its device, version, configuration, route counts, per-arm metrics, target counts, optimizer updates, parameter counts, and detach result as JSON lines. The focused CPU/Metal tests passed **26/26** before freeze, covering 12 distinct rejected keys, disjoint byte sets, both parameter and logit drift rejection (including non-finite logits), zero-gated adapter parity, and the `run_router` smoke. The complete pre-freeze Metal suite passed **283 tests in 48.54s**, and the post-run Metal suite passed **283 in 41.85s**.

During the held-out run, a concurrent one-second `ps` sampler examined Python/pytest commands matching the Metal, MLX, TMT benchmark and test patterns, excluding the sampler and the experiment process. It found another matching process in **0 of 34 samples**. This command-line sampling neither detects every Metal client nor proves exclusive GPU use; throughput was not used to establish the recall result. No raw process listings or generated run outputs are tracked.

The completed Claude audit `R-AUDIT-CLAUDE-MLX-ADAPTER-RECALL-FIX` recorded 272 passed and 11 skipped (Metal). The Metal benchmark results rely on run attestation and reproduction on a Metal GPU. This commit tracks no `runs/` JSONL files or run artifact hashes.

Five ancestor commits use `.local` author or committer identities and require a squash or rebase onto noreply identities before any public or upstream PR. The commits are `84cfb17`, `f9e217d`, `e50a855`, `7519f31`, and `30b1762`. The last two post-date `3080d8b`.
