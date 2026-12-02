# Wave 27 Partner D#41 (`R-W27-HYDROGEN-D41-WEIGHT-TYING-BATCH`): Input/Output Weight Tying & Batched Throughput Benchmark

## Executive Summary

Testing `reyvvon` and `jrz97619761`'s Wave 27 `D#41` proposal (`2026-12-02T11:02Z–11:06Z`), this benchmark evaluates opt-in input/output weight tying (`tie_weights: bool = False` on `Model`) and batched training (`B=1, 8, 32`) on BOTH **`tmt0`** (`tmt0 × 4`) and **`tmt0x3+swa`** (`tmt0 × 3 + swa`, `CausalSWABlock` hybrid on the `origin/feat/i48-hybrid-recall-headroom` base) across TWO vocabularies:
- **Byte (`V = 257`)**: 256 byte tokens + stop token `256` (`Tokenizer`).
- **BPE (`V = 1,025`)**: 257 base tokens + `768` boundary-safe merges (`BPE`), where untied `embed + head` reaches **85.3%–91.0%** of total trainable parameters.

For each `(vocab, arch)` pair, we compare three parameter regimes:
1. **`untied`**: baseline `dim` (`48` for `tmt0`; `40`/`45` for `tmt0x3+swa` parameter-matched to `tmt0`), separate `encoder.embed.weight` `(V, dim)` and `decoder.decode` linear `(dim, V)` with bias.
2. **`tied_iso_dim`**: identical trunk `dim` with `tie_weights=True`, sharing `encoder.embed` directly via `nn.Embedding.as_linear(x)` (`head = 0` trainable params, zero bias), cutting total parameters by **30.7%–46.0%**.
3. **`tied_iso_total`**: wider trunk (`dim` reinvested up to **`<= 3%`** total-parameter parity vs `untied`; actual spreads **`0.32%–0.97%`**).

**Key Held-Out Findings (`n = 5` fresh seeds `(26601, 26612, 26623, 26634, 26645)`, Holm-Bonferroni corrected paired Student-$t$, `df = 4`, `m = 16` tests per metric family):**
- **Parameters vs Peak Activation Memory:** At `iso-dim`, tying reduces total trainable parameters and persistent FP32 `param_opt_mb` by **36.3%** (`byte:tmt0`), **30.7%** (`byte:tmt0x3+swa`), **46.0%** (`bpe1025:tmt0`), and **43.1%** (`bpe1025:tmt0x3+swa`), while active MLX memory drops symmetrically (`0.25–0.73 MB` vs `0.40–1.27 MB`). Peak MLX activation memory at `B=32` falls by only **0.0%–2.4%** (`-0.58 MB` on `bpe1025:tmt0`, $p_{\text{Holm}} < 10^{-5}$; non-significant on the other three arms) because `(B, T, V)` logit tensors dominate peak activation memory.
- **Batched Throughput (`iso-dim`) Beats `untied` Best on Large-Vocab `tmt0`:** On `bpe1025:tmt0`, `tied_iso_dim` increases `B=8` throughput in all `5/5` seeds from `2,382 -> 3,716 tok/s` (`+56.0%`, $+1,333.6$ tok/s, $p_{\text{Holm}} = 0.04585$) and `B=32` throughput from `2,628 -> 4,670 tok/s` (`+77.7%`, $+2,042.5$ tok/s, $p_{\text{raw}} = 0.01451$, $p_{\text{Holm}} = 0.08708$). Smaller `iso-dim` gains on `byte:tmt0` (`+20.5%` at `B=8`) and `tmt0x3+swa` (`+1.3%` to `+9.6%`) do not reach Holm significance.
- **Vocab Split on Quality & Recall:** At **`byte` (`V = 257`)**, `tied_iso_dim` significantly hurts `tmt0` `prose_bpb` (`+0.894 BPB`, `2.356 -> 3.250`, $5/5$ losses, $p_{\text{Holm}} = 0.02724$) and trends worse on `tmt0x3+swa` (`+0.507 BPB`, $p_{\text{raw}} = 0.00379$, $p_{\text{Holm}} = 0.05679$), while `tmt0x3+swa` preserves `98.44%–99.53%` live recall when tied. At **`bpe1025` (`V = 1,025`)**, tying does not degrade `prose_bpb` (`1.052 -> 0.988` on `tmt0`, `1.080 -> 1.019` on `tmt0x3+swa`, both $p_{\text{Holm}} \ge 0.83$), **but** degrades `tmt0x3+swa` live recall in `5/5` seeds (`77.50% -> 55.78%`, $-21.72$ pp, $p_{\text{raw}} = 0.03678$, $p_{\text{Holm}} = 0.44132$).
- **Width Reinvestment (`iso-total`) Fails Strict Superiority:** Reinvesting saved head parameters into trunk `dim` neither beats `untied` on `prose_bpb` or recall under Holm ($p_{\text{Holm}} \ge 0.146$), nor avoids heavy compute/memory overhead: `tied_iso_total` raises `B=32` peak MLX memory by **+16.0% to +30.6%** (all $p_{\text{Holm}} \le 0.00002$) and slows `B=32` throughput by **−15.3% to −46.2%** (all $p_{\text{Holm}} \le 0.03156$ vs `untied`).

---

## Opt-In Weight Tying Implementation & Guarantees

1. **Backward-Compatible API (`src/tmt/model/model.py`):**
   - `Model.__init__(config, merges=None, tie_weights=False)` keeps `tie_weights = False` by default; `'tie_weights'` is omitted from `model.config` unless enabled, preserving 100% of existing checkpoints, APIs, and tests.
   - Conflicting `Model({..., 'tie_weights': False}, tie_weights=True)` or non-boolean `tie_weights` raises `ValidationError`.
2. **Exact Sharing Without Double Counting (`Decoder`, `Model.count`, `estimate_stack_params`):**
   - `Decoder` stores `(tied_embed,)` in `self._tied` (tuple rather than direct `nn.Module` child attribute so MLX's module parameter traversal neither double-counts nor double-applies AdamW updates to `encoder.embed.weight`).
   - Tied decoding executes `self._tied[0].as_linear(x)` (computing `x @ embed.weight.T` with zero independent decoder parameters and no decoder bias).
   - `Model.param_breakdown()` reports exact `total`, `embed`, `head` (`0` when tied), `enc_dec`, and `trunk`, and `estimate_stack_params` (`src/tmt/model/hybrid.py`) matches `model.count()` cleanly (`vocab * dim` tied vs `2 * vocab * dim + vocab` untied).
3. **Checkpoint Persistence (`src/tmt/runtime/checkpoint.py`):**
   - `save()` resolves `model.tie_weights` into the checkpoint header even when callers pass a raw config dict omitting `'tie_weights'`. Tied safetensors checkpoints contain zero `m.decoder.*` or `o.decoder.*` tensors; `load()` restores tied `self._tied[0] is model.encoder.embed` identity and produces bit-identical weights and subsequent training steps (`test/model/test_weight_tying.py`).
4. **Verified Unit Properties (`test/model/test_weight_tying.py`):**
   - Shared-weight identity (`model.decoder._tied[0] is model.encoder.embed`) and exact `x @ embed.weight.T` forward parity (`<= 1e-6`).
   - Exact gradient flow from tied output logits to `encoder.embed.weight` (verified even on an unused input token `200`) across both online `train_step` and batched BPTT updates.
   - `0.0` future-token causality violation across both byte and BPE sequences in step-by-step `Model.step(..., frozen=True)` and vectorized `forward_sequence_logits` (`<= 1e-5` step-vs-BPTT parity).

---

## Architecture & Parameter Parity Matrix

All runs use 4-layer stacks (`spread = 16`; `tmt0x3+swa` uses `swa_window = 48`, `swa_heads = 4`, `swa_head_dim = 8`):

| Arm | Vocab `V` | Trunk | `dim` | Total Params | Enc/Dec Params (`Share %`) | Embed / Head | Trunk Params | Delta vs `untied` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `byte:tmt0:untied` | 257 | `tmt0 × 4` | 48 | 34,721 | 24,929 (71.8%) | 12,336 / 12,593 | 9,792 | 0.00% |
| `byte:tmt0:tied_iso_dim` | 257 | `tmt0 × 4` | 48 | 22,128 | 12,336 (55.7%) | 12,336 / 0 | 9,792 | −36.27% |
| `byte:tmt0:tied_iso_total` | 257 | `tmt0 × 4` | 65 | 34,385 | 16,705 (48.6%) | 16,705 / 0 | 17,680 | −0.97% |
| `byte:tmt0x3+swa:untied` | 257 | `tmt0 × 3 + swa` | 40 | 34,329 | 20,817 (60.6%) | 10,280 / 10,537 | 13,512 | 0.00% |
| `byte:tmt0x3+swa:tied_iso_dim` | 257 | `tmt0 × 3 + swa` | 40 | 23,792 | 10,280 (43.2%) | 10,280 / 0 | 13,512 | −30.69% |
| `byte:tmt0x3+swa:tied_iso_total` | 257 | `tmt0 × 3 + swa` | 53 | 34,218 | 13,621 (39.8%) | 13,621 / 0 | 20,597 | −0.32% |
| `bpe1025:tmt0:untied` | 1,025 | `tmt0 × 4` | 48 | 109,217 | 99,425 (91.0%) | 49,200 / 50,225 | 9,792 | 0.00% |
| `bpe1025:tmt0:tied_iso_dim` | 1,025 | `tmt0 × 4` | 48 | 58,992 | 49,200 (83.4%) | 49,200 / 0 | 9,792 | −45.99% |
| `bpe1025:tmt0:tied_iso_total` | 1,025 | `tmt0 × 4` | 80 | 108,560 | 82,000 (75.5%) | 82,000 / 0 | 26,560 | −0.60% |
| `bpe1025:tmt0x3+swa:untied` | 1,025 | `tmt0 × 3 + swa` | 45 | 109,352 | 93,275 (85.3%) | 46,125 / 47,150 | 16,077 | 0.00% |
| `bpe1025:tmt0x3+swa:tied_iso_dim` | 1,025 | `tmt0 × 3 + swa` | 45 | 62,202 | 46,125 (74.2%) | 46,125 / 0 | 16,077 | −43.12% |
| `bpe1025:tmt0x3+swa:tied_iso_total` | 1,025 | `tmt0 × 3 + swa` | 73 | 108,962 | 74,825 (68.7%) | 74,825 / 0 | 34,137 | −0.36% |

All four `iso-total` parity checks fall well within the `<= 3.00%` limit (`0.97%`, `0.32%`, `0.60%`, `0.36%`). On BPE (`V = 1,025`), `tied_iso_total` expands `tmt0` trunk parameters `2.71×` (`9,792 -> 26,560`, `dim 48 -> 80`) and `tmt0x3+swa` trunk parameters `2.12×` (`16,077 -> 34,137`, `dim 45 -> 73`).

---

## Experimental Protocol, Dev Calibration & Preregistered Hypotheses

### Tasks, Tokenizers & Controls
- **Shared Raw Tasks per Seed, Byte-Comparable BPB:** Each seed builds identical raw 1-hop MQAR training/eval episodes (`4` keys, `10`-byte filler, `64` eval probes), 2-hop autoregressive MQAR episodes (`4` chains, `4`-byte filler, `64` eval probes with greedy zero-teacher-forcing bridge decode), and disjoint train/eval English prose (`30` subjects × `56` nouns × `30` verbs × `32` places, split by `(isub + inoun + iv + ip) % 4 == 0` for eval, `8` two-sentence eval docs). `bpe1025` learns `768` BPE merges (`max_piece_bytes = 16`) exclusively from deterministic train prose while prohibiting delimiter/recall bytes (`?1234;=:` and `ASSOC_KEYS × MULTIHOP_BRIDGES`), ensuring exact token-boundary alignment for recall answer positions and identical `scored_bytes` denominators in `benchmark.bpb_score` (total cross-entropy NLL divided by `ln(2) * scored_bytes`).
- **Shared Optimizer & Training Budget (`W27Hyperparams`):** Vectorized BPTT (`bptt_batch_update`) computes masked token cross-entropy with `0.0` weight on right-padding, clips the global L2 gradient norm at `grad_clip = 2.0`, and steps AdamW with peak `lr = 4e-3` (linear decay to `0.1×` over `lr = (224, 320, 4e-3)`, i.e. `0.70*updates..updates`), `updates = 320`, `batch_mult = 3` (`12` sequences/update = `3` 1-hop + `3` 2-hop + `6` prose), `context_loss_weight = 0.05`. Across held-out seeds `(26601, 26612, 26623, 26634, 26645)`, every arm executes exact `opt_step = 320` updates over `149,722–150,001` byte tokens vs `72,943–73,029` BPE tokens (`~2.05×` fewer tokens per update budget in BPE).
- **Batched Throughput & Memory Metrics:** `measure_batched_throughput` isolates fresh models at batch sizes `B ∈ {1, 8, 32}` (`seq_len = 32`, `3` warmup + `15` timed BPTT iterations after stabilizing from an initial `2/5` dev probe in `runs/dev_cal_w27_lr4e3_u320.json`) recording `tput_b{B}_tok_s`, `peak_mlx_mb_b{B}`, and `active_mlx_mb_b{B}`, alongside end-to-end training `train_tokens_per_sec`, `train_peak_mlx_mb`, theoretical FP32 parameter + AdamW state `param_opt_mb = 12 * params / 1024^2`, and worker `peak_rss_mb`.

### Dev Calibration Summary (`seeds = (11, 22, 33)`, `runs/dev_cal_w27_final.json`)
Dev runs used `lr = 4e-3`, `updates = 320`, `--workers 3` (`wall = 651.46s`):

| Arm | `dim` | Params (`Enc/Dec %`) | Dev Prose BPB | Dev Live (1-Hop / 2-Hop) | B1 / B8 / B32 tok/s | Train tok/s | Param+Opt MB | Train Peak / B32 Peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `byte:tmt0:untied` | 48 | 34,721 (71.8%) | 2.412 ± 0.515 | 46.4% (47.4% / 45.3%) | 1,794 / 5,295 / 7,920 | 5,847 | 0.397 | 13.07 / 15.15 |
| `byte:tmt0:tied_iso_dim` | 48 | 22,128 (55.7%) | 2.879 ± 0.550 | 40.6% (40.6% / 40.6%) | 2,008 / 6,149 / 8,239 | 6,140 | 0.253 | 12.84 / 15.14 |
| `byte:tmt0:tied_iso_total` | 65 | 34,385 (48.6%) | 2.423 ± 0.268 | 43.0% (44.8% / 41.1%) | 1,627 / 4,200 / 5,718 | 4,229 | 0.394 | 17.30 / 19.82 |
| `byte:tmt0x3+swa:untied` | 40 | 34,329 (60.6%) | 2.507 ± 0.318 | 99.7% (100.0% / 99.5%) | 1,990 / 5,618 / 7,377 | 5,514 | 0.393 | 11.09 / 14.63 |
| `byte:tmt0x3+swa:tied_iso_dim` | 40 | 23,792 (43.2%) | 2.941 ± 0.333 | 99.5% (100.0% / 99.0%) | 1,509 / 5,355 / 6,769 | 5,132 | 0.272 | 10.98 / 14.46 |
| `byte:tmt0x3+swa:tied_iso_total` | 53 | 34,218 (39.8%) | 2.677 ± 0.115 | 90.9% (97.9% / 83.9%) | 1,496 / 4,525 / 5,479 | 3,961 | 0.392 | 14.00 / 16.93 |
| `bpe1025:tmt0:untied` | 48 | 109,217 (91.0%) | 1.027 ± 0.051 | 49.0% (49.5% / 48.4%) | 1,259 / 2,074 / 2,286 | 1,525 | 1.250 | 13.38 / 23.65 |
| `bpe1025:tmt0:tied_iso_dim` | 48 | 58,992 (83.4%) | 0.987 ± 0.058 | 38.8% (40.6% / 37.0%) | 880 / 2,725 / 3,236 | 1,528 | 0.675 | 12.77 / 23.07 |
| `bpe1025:tmt0:tied_iso_total` | 80 | 108,560 (75.5%) | 0.984 ± 0.055 | 42.4% (38.0% / 46.9%) | 873 / 1,424 / 1,299 | 929 | 1.242 | 19.12 / 30.88 |
| `bpe1025:tmt0x3+swa:untied` | 45 | 109,352 (85.3%) | 1.083 ± 0.029 | 97.1% (100.0% / 94.3%) | 1,017 / 2,290 / 2,955 | 1,433 | 1.251 | 13.12 / 24.90 |
| `bpe1025:tmt0x3+swa:tied_iso_dim` | 45 | 62,202 (74.2%) | 1.081 ± 0.073 | 50.5% (53.6% / 47.4%) | 902 / 2,584 / 3,112 | 1,466 | 0.712 | 12.83 / 24.85 |
| `bpe1025:tmt0x3+swa:tied_iso_total` | 73 | 108,962 (68.7%) | 1.118 ± 0.069 | 58.9% (75.0% / 42.7%) | 845 / 1,694 / 1,934 | 950 | 1.247 | 17.53 / 29.96 |

*(Note: Dev exact-token recall matched 4-choice accuracy to two decimals on all 12 arms.)*

### Preregistered Hypotheses & Held-Out Audit Outcomes
- **H1 (Parameter & Memory Split) — SUPPORTED:** At `iso-dim`, tying reduces total parameters and `param_opt_mb` by **30.7%–46.0%**, whereas transient peak MLX activation memory drops only **0.0%–2.4%** at `B=32` (`-0.58 MB`, $p_{\text{Holm}} < 10^{-5}$ on `bpe1025:tmt0`; non-significant elsewhere) while `iso-total` raises `B=32` peak memory by **+16.0% to +30.6%** (all $p_{\text{Holm}} \le 0.00002$).
- **H2 (Prose BPB Divergence by Vocab) — PARTIALLY SUPPORTED:** On **`byte`**, `tied_iso_dim` significantly worsens `tmt0` `prose_bpb` (`+0.894 BPB`, $p_{\text{Holm}} = 0.02724$), and `tied_iso_total` recovers over half of the loss (`-0.518 BPB` vs `tied_iso_dim`, $p_{\text{raw}} = 0.02090$, $p_{\text{Holm}} = 0.251$). On **`bpe1025`**, tying improves mean `tmt0` `prose_bpb` cleanly in `4/5` seeds (`-0.064` iso-dim, `-0.072` iso-total), but neither reaches Holm significance ($p_{\text{raw}} \ge 0.075$, $p_{\text{Holm}} \ge 0.600$).
- **H3 (Recall Circuit Interaction) — SUPPORTED FOR `byte` SWA ADVANTAGE / NOMINAL ON BPE:** `byte:tmt0x3+swa:untied` beats `byte:tmt0:untied` cleanly (`99.69%` vs `50.16%`, $p_{\text{Holm}} = 0.00173$) and `bpe1025:tmt0x3+swa:untied` beats `bpe1025:tmt0:untied` on 1-hop recall (`89.1%` vs `52.8%`, $p_{\text{Holm}} = 0.02354$). At `byte`, `tmt0x3+swa` preserves `98.44%–99.53%` tied live recall; at `bpe1025`, `tmt0x3+swa:tied_iso_dim` loses `5/5` seeds (`-21.72 pp`, $p_{\text{raw}} = 0.03678$), but misses Holm correction ($p_{\text{Holm}} = 0.44132$).
- **H4 (Batched Throughput & Width Trade-Off) — PARTIALLY SUPPORTED / MIXED:** `bpe1025:tmt0:tied_iso_dim` beats `untied` significantly at `B=8` (`+56.0%`, $p_{\text{Holm}} = 0.04585$) and `5/5` seeds at `B=32` (`+77.7%`, $p_{\text{raw}} = 0.01451$, $p_{\text{Holm}} = 0.08708$), while `iso-total` significantly degrades `B=32` throughput across 7 of 8 comparisons (`-15.3%` to `-46.2%`, all $p_{\text{Holm}} \le 0.03156$ vs `untied`). Other `iso-dim` speedups do not reach Holm significance.

### Seed Freshness Audit
Before freeze commit `7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de`, a regex word-boundary audit across all `163` sibling worktrees (`docs/`, `src/`, `test/`) confirmed `0` prior experimental hits for held-out cohort `(26601, 26612, 26623, 26634, 26645)`.

---

## Held-Out Results (`seeds = (26601, 26612, 26623, 26634, 26645)`, `wall = 2,706.58s`, `--workers 1`)

### Summary Across All 12 Arms

*(Exact-token associative + multihop recall matched 4-choice recall across all `60` held-out runs: `0` mismatches.)*

| Arm | `dim` | Params (`Enc/Dec %`) | Prose BPB | Live Recall (`1h / 2h`, Hop-1) | Exact = Choice | B1 / B8 / B32 tok/s | Train tok/s | Param+Opt MB | Train Peak / B32 Peak / Act32 / RSS MB |
| --- | ---: | ---: | ---: | --- | :---: | --- | ---: | ---: | --- |
| `byte:tmt0:untied` | 48 | 34,721 (71.8%) | 2.356 ± 0.093 | 50.16% (50.0% / 50.3%, 18.1%) | Yes | 2,229 / 6,302 / 9,065 | 7,022 | 0.397 | 12.69 / 15.06 / 0.40 / 101.0 |
| `byte:tmt0:tied_iso_dim` | 48 | 22,128 (55.7%) | 3.250 ± 0.249 | 43.59% (39.7% / 47.5%, 17.8%) | Yes | 2,305 / 7,592 / 9,544 | 7,066 | 0.253 | 12.87 / 14.96 / 0.25 / 101.0 |
| `byte:tmt0:tied_iso_total` | 65 | 34,385 (48.6%) | 2.732 ± 0.257 | 47.97% (48.1% / 47.8%, 23.1%) | Yes | 1,743 / 4,855 / 6,695 | 5,052 | 0.394 | 17.08 / 19.68 / 0.40 / 102.4 |
| `byte:tmt0x3+swa:untied` | 40 | 34,329 (60.6%) | 2.367 ± 0.119 | 99.69% (100.0% / 99.4%, 99.7%) | Yes | 2,108 / 5,544 / 7,579 | 6,249 | 0.393 | 10.98 / 14.57 / 0.40 / 102.4 |
| `byte:tmt0x3+swa:tied_iso_dim` | 40 | 23,792 (43.2%) | 2.874 ± 0.089 | 98.44% (100.0% / 96.9%, 100.0%) | Yes | 2,017 / 6,078 / 7,801 | 5,907 | 0.272 | 10.87 / 14.58 / 0.29 / 102.4 |
| `byte:tmt0x3+swa:tied_iso_total` | 53 | 34,218 (39.8%) | 2.462 ± 0.112 | 99.53% (100.0% / 99.1%, 100.0%) | Yes | 1,828 / 5,057 / 6,420 | 4,713 | 0.392 | 13.97 / 16.91 / 0.43 / 102.4 |
| `bpe1025:tmt0:untied` | 48 | 109,217 (91.0%) | 1.052 ± 0.056 | 51.72% (52.8% / 50.6%, 20.0%) | Yes | 1,565 / 2,382 / 2,628 | 1,812 | 1.250 | 13.32 / 23.65 / 1.25 / 102.4 |
| `bpe1025:tmt0:tied_iso_dim` | 48 | 58,992 (83.4%) | 0.988 ± 0.109 | 46.72% (46.6% / 46.9%, 19.7%) | Yes | 1,914 / 3,716 / 4,670 | 2,153 | 0.675 | 12.71 / 23.07 / 0.68 / 102.4 |
| `bpe1025:tmt0:tied_iso_total` | 80 | 108,560 (75.5%) | 0.980 ± 0.084 | 46.56% (44.7% / 48.4%, 21.2%) | Yes | 1,188 / 1,635 / 1,414 | 1,242 | 1.242 | 18.94 / 30.87 / 1.24 / 105.0 |
| `bpe1025:tmt0x3+swa:untied` | 45 | 109,352 (85.3%) | 1.080 ± 0.093 | 77.50% (89.1% / 65.9%, 47.5%) | Yes | 1,393 / 3,168 / 3,704 | 1,748 | 1.251 | 13.17 / 25.00 / 1.27 / 105.0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim` | 45 | 62,202 (74.2%) | 1.019 ± 0.109 | 55.78% (62.2% / 49.4%, 21.2%) | Yes | 1,441 / 3,400 / 3,753 | 1,755 | 0.712 | 12.83 / 24.76 / 0.73 / 105.0 |
| `bpe1025:tmt0x3+swa:tied_iso_total` | 73 | 108,962 (68.7%) | 1.051 ± 0.059 | 59.38% (65.9% / 52.8%, 35.3%) | Yes | 1,237 / 2,239 / 2,382 | 1,208 | 1.247 | 17.51 / 30.04 / 1.28 / 105.0 |

### Memory Breakdown by Batch Size (`B = 1, 8, 32`) & Training

| Arm | Param+Opt MB | Active B1 / B8 / B32 MB | Peak B1 / B8 / B32 MB | Train Peak MB | Worker RSS MB |
| --- | ---: | --- | --- | ---: | ---: |
| `byte:tmt0:untied` | 0.397 | 0.40 / 0.40 / 0.40 | 3.78 / 6.07 / 15.06 | 12.69 | 101.0 |
| `byte:tmt0:tied_iso_dim` | 0.253 | 0.25 / 0.25 / 0.25 | 3.90 / 6.02 / 14.96 | 12.87 | 101.0 |
| `byte:tmt0:tied_iso_total` | 0.394 | 0.40 / 0.40 / 0.40 | 5.53 / 8.05 / 19.68 | 17.08 | 102.4 |
| `byte:tmt0x3+swa:untied` | 0.393 | 0.40 / 0.41 / 0.40 | 3.03 / 5.23 / 14.57 | 10.98 | 102.4 |
| `byte:tmt0x3+swa:tied_iso_dim` | 0.272 | 0.28 / 0.28 / 0.29 | 2.93 / 5.06 / 14.58 | 10.87 | 102.4 |
| `byte:tmt0x3+swa:tied_iso_total` | 0.392 | 0.42 / 0.41 / 0.43 | 4.02 / 6.56 / 16.91 | 13.97 | 102.4 |
| `bpe1025:tmt0:untied` | 1.250 | 1.26 / 1.25 / 1.25 | 5.46 / 8.96 / 23.65 | 13.32 | 102.4 |
| `bpe1025:tmt0:tied_iso_dim` | 0.675 | 0.68 / 0.68 / 0.68 | 4.76 / 8.37 / 23.07 | 12.71 | 102.4 |
| `bpe1025:tmt0:tied_iso_total` | 1.242 | 1.24 / 1.24 / 1.24 | 8.45 / 12.72 / 30.87 | 18.94 | 105.0 |
| `bpe1025:tmt0x3+swa:untied` | 1.251 | 1.27 / 1.27 / 1.27 | 5.11 / 8.62 / 25.00 | 13.17 | 105.0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim` | 0.712 | 0.72 / 0.73 / 0.73 | 4.35 / 7.91 / 24.76 | 12.83 | 105.0 |
| `bpe1025:tmt0x3+swa:tied_iso_total` | 1.247 | 1.26 / 1.27 / 1.28 | 7.09 / 11.50 / 30.04 | 17.51 | 105.0 |

---

## Paired Comparisons (`df = 4` Student-$t$ & Holm-Bonferroni per Metric Family)

### Prose BPB (`prose_bpb`, lower is better)

| Comparison | Mean Diff (BPB) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | +0.894 | [+0.563, +1.226] | [+0.134, +1.654] | +7.486 | 0.00170 | 0.02724 | Yes | 5/0/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | +0.376 | [+0.016, +0.736] | [-0.369, +1.121] | +2.902 | 0.04402 | 0.48427 | No | 4/1/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | -0.518 | [-0.907, -0.129] | [-1.343, +0.307] | -3.696 | 0.02090 | 0.25086 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | +0.507 | [+0.274, +0.740] | [-0.018, +1.032] | +6.041 | 0.00379 | 0.05679 | No | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | +0.095 | [+0.036, +0.154] | [-0.033, +0.223] | +4.453 | 0.01122 | 0.14585 | No | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | -0.412 | [-0.626, -0.199] | [-0.884, +0.060] | -5.359 | 0.00585 | 0.08193 | No | 0/5/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | +0.011 | [-0.125, +0.148] | [-0.125, +0.148] | +0.228 | 0.83049 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | -0.270 | [-0.548, +0.009] | [-0.831, +0.292] | -2.690 | 0.05463 | 0.54632 | No | 1/4/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | -0.064 | [-0.153, +0.026] | [-0.227, +0.100] | -1.977 | 0.11919 | 0.83435 | No | 1/4/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -0.072 | [-0.156, +0.012] | [-0.231, +0.087] | -2.392 | 0.07498 | 0.59987 | No | 1/4/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | -0.009 | [-0.063, +0.046] | [-0.077, +0.060] | -0.443 | 0.68038 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | -0.061 | [-0.164, +0.041] | [-0.240, +0.118] | -1.658 | 0.17270 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -0.030 | [-0.135, +0.075] | [-0.179, +0.120] | -0.788 | 0.47455 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | +0.031 | [-0.044, +0.107] | [-0.094, +0.157] | +1.152 | 0.31337 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | +0.028 | [-0.050, +0.106] | [-0.093, +0.149] | +1.004 | 0.37239 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | +0.071 | [-0.003, +0.144] | [-0.073, +0.214] | +2.681 | 0.05516 | 0.54632 | No | 4/1/0 |

### Live Associative Recall (`live_recall_choice` = `(1h + 2h)/2`, higher is better)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | -6.56 | [-14.72, +1.60] | [-23.02, +9.89] | -2.232 | 0.08938 | 0.89385 | No | 0/5/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | -2.19 | [-13.47, +9.09] | [-19.72, +15.34] | -0.538 | 0.61883 | 1.00000 | No | 2/2/1 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | +4.38 | [+0.77, +7.98] | [-3.43, +12.18] | +3.371 | 0.02802 | 0.36606 | No | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | -1.25 | [-3.59, +1.09] | [-5.51, +3.01] | -1.486 | 0.21158 | 1.00000 | No | 1/3/1 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | -0.16 | [-1.60, +1.28] | [-1.97, +1.66] | -0.302 | 0.77805 | 1.00000 | No | 1/2/2 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | +1.09 | [-1.34, +3.53] | [-2.94, +5.13] | +1.247 | 0.28036 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | +49.53 | [+40.36, +58.70] | [+28.88, +70.18] | +15.002 | 0.00012 | 0.00173 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | +51.56 | [+47.45, +55.68] | [+42.13, +61.00] | +34.785 | 0.00000 | 0.00007 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | -5.00 | [-11.31, +1.31] | [-17.35, +7.35] | -2.200 | 0.09261 | 0.89385 | No | 1/4/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -5.16 | [-10.36, +0.05] | [-15.93, +5.62] | -2.750 | 0.05137 | 0.56512 | No | 0/4/1 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | -0.16 | [-7.33, +7.02] | [-7.33, +7.02] | -0.060 | 0.95468 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | -21.72 | [-41.27, -2.17] | [-63.16, +19.72] | -3.084 | 0.03678 | 0.44132 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -18.12 | [-53.24, +16.99] | [-79.49, +43.24] | -1.433 | 0.22516 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | +3.59 | [-22.30, +29.48] | [-33.34, +40.53] | +0.385 | 0.71956 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | +25.78 | [+5.01, +46.55] | [-20.14, +71.70] | +3.446 | 0.02615 | 0.36606 | No | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | +12.81 | [-5.32, +30.94] | [-21.54, +47.17] | +1.962 | 0.12126 | 0.97006 | No | 4/1/0 |

### 1-Hop Associative Recall (`assoc_choice`, higher is better)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | -10.31 | [-16.23, -4.40] | [-23.13, +2.51] | -4.839 | 0.00840 | 0.10925 | No | 0/5/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | -1.88 | [-14.55, +10.80] | [-22.90, +19.15] | -0.411 | 0.70239 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | +8.44 | [+0.37, +16.51] | [-8.26, +25.14] | +2.903 | 0.04398 | 0.48381 | No | 4/1/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | +50.00 | [+42.12, +57.88] | [+32.25, +67.75] | +17.615 | 0.00006 | 0.00091 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | +51.88 | [+44.31, +59.44] | [+34.54, +69.21] | +19.042 | 0.00004 | 0.00072 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | -6.25 | [-12.83, +0.33] | [-19.13, +6.63] | -2.638 | 0.05773 | 0.51957 | No | 1/4/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -8.12 | [-14.32, -1.93] | [-21.26, +5.01] | -3.641 | 0.02195 | 0.26341 | No | 0/5/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | -1.88 | [-13.63, +9.88] | [-22.41, +18.66] | -0.443 | 0.68072 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | -26.88 | [-53.95, +0.20] | [-81.45, +27.70] | -2.756 | 0.05104 | 0.51042 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -23.12 | [-62.59, +16.34] | [-95.15, +48.90] | -1.627 | 0.17905 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | +3.75 | [-44.69, +52.19] | [-71.52, +79.02] | +0.215 | 0.84032 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | +36.25 | [+22.85, +49.65] | [+6.63, +65.87] | +7.511 | 0.00168 | 0.02354 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | +21.25 | [-4.73, +47.23] | [-27.98, +70.48] | +2.271 | 0.08562 | 0.68500 | No | 4/0/1 |

### 2-Hop Multihop Recall (`multihop_choice`, higher is better)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | -2.81 | [-14.24, +8.62] | [-21.76, +16.14] | -0.683 | 0.53196 | 1.00000 | No | 2/2/1 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | -2.50 | [-12.45, +7.45] | [-19.88, +14.88] | -0.698 | 0.52383 | 1.00000 | No | 2/3/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | +0.31 | [-4.52, +5.14] | [-4.52, +5.14] | +0.180 | 0.86619 | 1.00000 | No | 3/1/1 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | -2.50 | [-7.17, +2.17] | [-12.62, +7.62] | -1.486 | 0.21158 | 1.00000 | No | 1/3/1 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | -0.31 | [-3.19, +2.57] | [-3.94, +3.31] | -0.302 | 0.77805 | 1.00000 | No | 1/2/2 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | +2.19 | [-2.68, +7.06] | [-7.89, +12.27] | +1.247 | 0.28036 | 1.00000 | No | 4/1/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | +49.06 | [+38.04, +60.09] | [+24.23, +73.90] | +12.354 | 0.00025 | 0.00370 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | +51.25 | [+44.90, +57.60] | [+36.70, +65.80] | +22.422 | 0.00002 | 0.00037 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | -3.75 | [-12.91, +5.41] | [-21.11, +13.61] | -1.136 | 0.31924 | 1.00000 | No | 2/2/1 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -2.19 | [-12.51, +8.13] | [-16.91, +12.54] | -0.588 | 0.58784 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | +1.56 | [-5.02, +8.14] | [-8.66, +11.79] | +0.659 | 0.54568 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | -16.56 | [-44.23, +11.10] | [-77.72, +44.59] | -1.662 | 0.17178 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -13.12 | [-44.78, +18.53] | [-75.12, +48.87] | -1.151 | 0.31385 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | +3.44 | [-4.61, +11.48] | [-12.78, +19.66] | +1.186 | 0.30120 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | +15.31 | [-14.88, +45.51] | [-48.69, +79.31] | +1.408 | 0.23188 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | +4.38 | [-8.45, +17.20] | [-19.03, +27.78] | +0.947 | 0.39721 | 1.00000 | No | 3/1/1 |

### End-to-End Training Throughput (`train_tokens_per_sec`, higher is better)

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | +43.8 | [-570.3, +657.9] | [-570.3, +657.9] | +0.198 | 0.85272 | 1.00000 | No | 3/2/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | -1970.4 | [-2988.3, -952.4] | [-4128.2, +187.4] | -5.374 | 0.00579 | 0.06950 | No | 0/5/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | -2014.2 | [-2479.2, -1549.2] | [-3061.6, -966.8] | -12.027 | 0.00027 | 0.00411 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | -342.4 | [-1476.7, +791.9] | [-2324.3, +1639.5] | -0.838 | 0.44915 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | -1536.3 | [-2815.6, -257.0] | [-4041.3, +968.7] | -3.334 | 0.02899 | 0.26093 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | -1193.9 | [-1372.8, -1015.0] | [-1604.0, -783.8] | -18.529 | 0.00005 | 0.00080 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | -772.9 | [-1924.3, +378.5] | [-2874.4, +1328.6] | -1.864 | 0.13580 | 0.95062 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | -338.8 | [-1803.3, +1125.6] | [-2614.6, +1936.9] | -0.642 | 0.55557 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | +340.6 | [-111.1, +792.4] | [-515.4, +1196.6] | +2.093 | 0.10442 | 0.83536 | No | 5/0/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -570.0 | [-809.8, -330.2] | [-1089.6, -50.4] | -6.599 | 0.00273 | 0.03552 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | -910.6 | [-1143.6, -677.6] | [-1425.7, -395.5] | -10.852 | 0.00041 | 0.00573 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | +7.6 | [-47.5, +62.7] | [-61.8, +77.0] | +0.381 | 0.72249 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -539.6 | [-888.0, -191.1] | [-1242.1, +162.9] | -4.299 | 0.01265 | 0.12653 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | -547.1 | [-846.3, -248.0] | [-1166.3, +72.0] | -5.078 | 0.00709 | 0.07800 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | -64.3 | [-516.9, +388.4] | [-710.0, +581.5] | -0.394 | 0.71358 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | -33.8 | [-177.8, +110.1] | [-272.5, +204.9] | -0.653 | 0.54956 | 1.00000 | No | 3/2/0 |

### Batched Throughput `B = 1` (`tput_b1_tok_s`, higher is better)

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | +76.0 | [-168.6, +320.6] | [-329.6, +481.6] | +0.863 | 0.43693 | 1.00000 | No | 4/1/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | -485.7 | [-1053.4, +82.1] | [-1597.3, +626.0] | -2.375 | 0.07639 | 0.81267 | No | 1/4/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | -561.7 | [-1197.1, +73.8] | [-1842.8, +719.5] | -2.454 | 0.07015 | 0.81267 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | -90.5 | [-390.1, +209.0] | [-556.1, +375.0] | -0.839 | 0.44866 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | -280.2 | [-594.0, +33.5] | [-929.6, +369.2] | -2.480 | 0.06824 | 0.81267 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | -189.7 | [-332.6, -46.7] | [-505.7, +126.4] | -3.684 | 0.02113 | 0.29588 | No | 0/5/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | -120.8 | [-801.3, +559.7] | [-801.3, +559.7] | -0.493 | 0.64792 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | +84.6 | [-209.7, +379.0] | [-335.2, +504.5] | +0.798 | 0.46936 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | +348.7 | [-40.6, +738.1] | [-476.6, +1174.1] | +2.487 | 0.06772 | 0.81267 | No | 5/0/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -377.8 | [-619.4, -136.2] | [-922.1, +166.4] | -4.342 | 0.01224 | 0.18356 | No | 0/5/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | -726.6 | [-983.7, -469.4] | [-1316.0, -137.1] | -7.845 | 0.00143 | 0.02282 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | +48.3 | [-157.0, +253.6] | [-210.1, +306.7] | +0.653 | 0.54932 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -156.2 | [-482.3, +170.0] | [-751.4, +439.1] | -1.329 | 0.25451 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | -204.4 | [-497.9, +89.0] | [-760.5, +351.7] | -1.934 | 0.12523 | 1.00000 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | -172.4 | [-580.7, +235.8] | [-885.7, +540.9] | -1.173 | 0.30604 | 1.00000 | No | 2/3/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | +49.3 | [-2.3, +100.8] | [-62.5, +161.0] | +2.652 | 0.05684 | 0.73890 | No | 4/1/0 |

### Batched Throughput `B = 8` (`tput_b8_tok_s`, higher is better)

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | +1289.4 | [-305.0, +2883.9] | [-1496.3, +4075.2] | +2.245 | 0.08809 | 0.52855 | No | 5/0/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | -1447.1 | [-1999.1, -895.1] | [-2690.6, -203.6] | -7.278 | 0.00189 | 0.02840 | Yes | 0/5/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | -2736.6 | [-4408.5, -1064.6] | [-6107.4, +634.3] | -4.544 | 0.01046 | 0.10463 | No | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | +534.5 | [-1459.7, +2528.6] | [-2310.3, +3379.3] | +0.744 | 0.49814 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | -487.0 | [-2308.3, +1334.3] | [-2779.9, +1806.0] | -0.742 | 0.49909 | 1.00000 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | -1021.4 | [-1772.0, -270.9] | [-2443.7, +400.8] | -3.778 | 0.01946 | 0.15570 | No | 0/5/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | -758.8 | [-2882.8, +1365.2] | [-4059.6, +2541.9] | -0.992 | 0.37737 | 1.00000 | No | 2/3/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | +201.3 | [-660.2, +1062.8] | [-660.2, +1062.8] | +0.649 | 0.55188 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | +1333.6 | [+727.4, +1939.8] | [+48.5, +2618.6] | +6.108 | 0.00364 | 0.04585 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -746.6 | [-1231.0, -262.3] | [-1695.1, +201.8] | -4.280 | 0.01285 | 0.11563 | No | 0/5/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | -2080.2 | [-3018.0, -1142.5] | [-4112.0, -48.5] | -6.159 | 0.00353 | 0.04585 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | +232.5 | [-64.8, +529.8] | [-260.5, +725.6] | +2.171 | 0.09565 | 0.52855 | No | 4/1/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -929.1 | [-1371.5, -486.7] | [-1844.7, -13.5] | -5.831 | 0.00431 | 0.04741 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | -1161.6 | [-1626.9, -696.4] | [-2190.2, -133.0] | -6.932 | 0.00227 | 0.03184 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | +785.9 | [+542.4, +1029.4] | [+227.7, +1344.1] | +8.961 | 0.00086 | 0.01373 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | +603.4 | [-60.4, +1267.3] | [-608.2, +1815.1] | +2.524 | 0.06510 | 0.45567 | No | 5/0/0 |

### Batched Throughput `B = 32` (`tput_b32_tok_s`, higher is better)

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | +478.5 | [-542.8, +1499.9] | [-1108.6, +2065.7] | +1.301 | 0.26317 | 1.00000 | No | 4/1/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | -2369.9 | [-3073.7, -1666.2] | [-3894.7, -845.2] | -9.350 | 0.00073 | 0.00977 | Yes | 0/5/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | -2848.5 | [-3582.0, -2114.9] | [-4500.8, -1196.1] | -10.781 | 0.00042 | 0.00630 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | +222.5 | [-254.5, +699.5] | [-458.0, +903.0] | +1.295 | 0.26500 | 1.00000 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | -1158.6 | [-1665.4, -651.8] | [-2180.4, -136.8] | -6.347 | 0.00316 | 0.03156 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | -1381.1 | [-1808.0, -954.2] | [-2286.1, -476.1] | -8.982 | 0.00085 | 0.01021 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | -1486.5 | [-3764.0, +790.9] | [-5263.2, +2290.1] | -1.812 | 0.14417 | 0.72085 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | -275.2 | [-1668.9, +1118.5] | [-2029.8, +1479.4] | -0.548 | 0.61266 | 1.00000 | No | 4/1/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | +2042.5 | [+668.8, +3416.1] | [-357.5, +4442.5] | +4.128 | 0.01451 | 0.08708 | No | 5/0/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | -1213.6 | [-1639.6, -787.6] | [-2095.3, -331.9] | -7.909 | 0.00138 | 0.01521 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | -3256.1 | [-4689.0, -1823.2] | [-6061.8, -450.3] | -6.309 | 0.00323 | 0.03156 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | +48.7 | [-314.3, +411.7] | [-314.3, +411.7] | +0.372 | 0.72864 | 1.00000 | No | 3/2/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | -1321.8 | [-1709.9, -933.7] | [-2179.8, -463.7] | -9.456 | 0.00070 | 0.00977 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | -1370.4 | [-1542.3, -1198.6] | [-1764.4, -976.5] | -22.139 | 0.00002 | 0.00039 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | +1076.4 | [+569.6, +1583.2] | [+116.1, +2036.8] | +5.897 | 0.00414 | 0.03310 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | +968.3 | [+349.8, +1586.7] | [-160.5, +2097.1] | +4.347 | 0.01219 | 0.08531 | No | 5/0/0 |

### Peak Training MLX Memory (`train_peak_mlx_mb`, lower is better)

| Comparison | Mean Diff (MB) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | +0.19 | [+0.03, +0.34] | [-0.01, +0.38] | +3.300 | 0.02993 | 0.07157 | No | 5/0/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | +4.39 | [+4.23, +4.56] | [+4.07, +4.72] | +75.065 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | +4.21 | [+4.09, +4.32] | [+3.96, +4.45] | +99.897 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | -0.11 | [-0.31, +0.08] | [-0.31, +0.08] | -1.593 | 0.18638 | 0.18638 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | +2.99 | [+2.83, +3.14] | [+2.69, +3.29] | +53.566 | 0.00000 | 0.00001 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | +3.10 | [+3.04, +3.16] | [+2.97, +3.23] | +147.301 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | -1.70 | [-1.97, -1.44] | [-2.14, -1.27] | -18.177 | 0.00005 | 0.00027 | Yes | 0/5/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | -3.11 | [-3.32, -2.89] | [-3.52, -2.70] | -39.983 | 0.00000 | 0.00002 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | -0.61 | [-0.67, -0.55] | [-0.71, -0.51] | -28.797 | 0.00001 | 0.00005 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | +5.62 | [+5.50, +5.74] | [+5.36, +5.88] | +130.062 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | +6.23 | [+6.12, +6.34] | [+5.99, +6.48] | +158.684 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | -0.34 | [-0.47, -0.20] | [-0.55, -0.12] | -6.727 | 0.00254 | 0.01018 | Yes | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | +4.34 | [+4.21, +4.48] | [+4.06, +4.63] | +87.952 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | +4.68 | [+4.61, +4.75] | [+4.52, +4.84] | +186.271 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | -0.15 | [-0.27, -0.03] | [-0.32, +0.02] | -3.547 | 0.02386 | 0.07157 | No | 1/4/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | -1.43 | [-1.56, -1.30] | [-1.66, -1.19] | -30.474 | 0.00001 | 0.00005 | Yes | 0/5/0 |

### Peak `B = 32` MLX Memory (`peak_mlx_mb_b32`, lower is better)

| Comparison | Mean Diff (MB) | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `byte:tmt0:tied_iso_dim - byte:tmt0:untied` | -0.11 | [-0.30, +0.09] | [-0.36, +0.14] | -1.469 | 0.21578 | 0.43157 | No | 2/3/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:untied` | +4.62 | [+4.32, +4.91] | [+4.04, +5.19] | +43.400 | 0.00000 | 0.00002 | Yes | 5/0/0 |
| `byte:tmt0:tied_iso_total - byte:tmt0:tied_iso_dim` | +4.72 | [+4.44, +5.00] | [+4.16, +5.28] | +47.270 | 0.00000 | 0.00001 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_dim - byte:tmt0x3+swa:untied` | +0.00 | [-0.14, +0.15] | [-0.14, +0.15] | +0.083 | 0.93750 | 0.93750 | No | 3/2/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:untied` | +2.33 | [+2.22, +2.45] | [+2.10, +2.57] | +56.657 | 0.00000 | 0.00001 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0x3+swa:tied_iso_dim` | +2.33 | [+2.22, +2.44] | [+2.09, +2.57] | +57.928 | 0.00000 | 0.00001 | Yes | 5/0/0 |
| `byte:tmt0x3+swa:untied - byte:tmt0:untied` | -0.49 | [-0.95, -0.03] | [-1.21, +0.23] | -2.952 | 0.04190 | 0.16759 | No | 1/4/0 |
| `byte:tmt0x3+swa:tied_iso_total - byte:tmt0:tied_iso_total` | -2.77 | [-3.09, -2.45] | [-3.36, -2.18] | -23.864 | 0.00002 | 0.00013 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_iso_dim - bpe1025:tmt0:untied` | -0.58 | [-0.58, -0.58] | [-0.58, -0.58] | -inf | 0.00000 | 0.00000 | Yes | 0/5/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:untied` | +7.22 | [+6.92, +7.52] | [+6.57, +7.88] | +66.521 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `bpe1025:tmt0:tied_iso_total - bpe1025:tmt0:tied_iso_dim` | +7.80 | [+7.50, +8.10] | [+7.14, +8.47] | +71.850 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_dim - bpe1025:tmt0x3+swa:untied` | -0.24 | [-0.58, +0.10] | [-0.72, +0.24] | -1.972 | 0.11996 | 0.35988 | No | 0/5/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:untied` | +5.03 | [+4.69, +5.37] | [+4.38, +5.68] | +40.735 | 0.00000 | 0.00002 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0x3+swa:tied_iso_dim` | +5.27 | [+5.26, +5.28] | [+5.25, +5.29] | +1649.395 | 0.00000 | 0.00000 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:untied - bpe1025:tmt0:untied` | +1.35 | [+1.08, +1.63] | [+0.88, +1.83] | +13.707 | 0.00016 | 0.00098 | Yes | 5/0/0 |
| `bpe1025:tmt0x3+swa:tied_iso_total - bpe1025:tmt0:tied_iso_total` | -0.84 | [-1.38, -0.30] | [-1.73, +0.06] | -4.296 | 0.01269 | 0.06343 | No | 0/5/0 |

---

## Per-Seed Held-Out Records (All `60` Runs)

| Seed | Arm | Prose BPB | Live (1h / 2h, Hop-1) | Train tok/s | B1 / B8 / B32 tok/s | Train Peak / B32 Peak MB | RSS MB |
| ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| 26601 | `byte:tmt0:untied` | 2.255 | 43.0% (42.2% / 43.8%, 10.9%) | 10,551 | 3,373 / 8,522 / 12,500 | 12.44 / 14.64 | 85.1 |
| 26601 | `byte:tmt0:tied_iso_dim` | 3.072 | 40.6% (37.5% / 43.8%, 12.5%) | 10,101 | 3,593 / 11,707 / 13,018 | 12.65 / 14.69 | 85.1 |
| 26601 | `byte:tmt0:tied_iso_total` | 2.901 | 46.1% (45.3% / 46.9%, 18.8%) | 7,459 | 2,211 / 6,663 / 9,573 | 16.79 / 19.22 | 91.9 |
| 26601 | `byte:tmt0x3+swa:untied` | 2.311 | 100.0% (100.0% / 100.0%, 100.0%) | 8,386 | 2,545 / 6,911 / 8,208 | 10.86 / 14.69 | 91.9 |
| 26601 | `byte:tmt0x3+swa:tied_iso_dim` | 2.830 | 99.2% (100.0% / 98.4%, 100.0%) | 6,427 | 2,122 / 5,741 / 8,946 | 10.70 / 14.57 | 91.9 |
| 26601 | `byte:tmt0x3+swa:tied_iso_total` | 2.342 | 100.0% (100.0% / 100.0%, 100.0%) | 5,014 | 1,959 / 5,733 / 7,308 | 13.83 / 16.89 | 91.9 |
| 26601 | `bpe1025:tmt0:untied` | 1.137 | 46.9% (51.6% / 42.2%, 15.6%) | 1,857 | 1,587 / 2,114 / 2,210 | 13.26 / 23.65 | 92.1 |
| 26601 | `bpe1025:tmt0:tied_iso_dim` | 1.156 | 41.4% (39.1% / 43.8%, 18.8%) | 2,497 | 1,905 / 3,794 / 6,030 | 12.69 / 23.07 | 92.1 |
| 26601 | `bpe1025:tmt0:tied_iso_total` | 1.081 | 46.9% (46.9% / 46.9%, 21.9%) | 1,450 | 1,373 / 1,755 / 1,250 | 18.86 / 30.88 | 105.0 |
| 26601 | `bpe1025:tmt0x3+swa:untied` | 1.147 | 83.6% (90.6% / 76.6%, 64.1%) | 1,434 | 1,285 / 2,628 / 3,118 | 13.12 / 24.90 | 105.0 |
| 26601 | `bpe1025:tmt0x3+swa:tied_iso_dim` | 1.008 | 72.7% (96.9% / 48.4%, 53.1%) | 1,475 | 1,213 / 2,916 / 3,593 | 12.83 / 24.86 | 105.0 |
| 26601 | `bpe1025:tmt0x3+swa:tied_iso_total` | 1.059 | 50.0% (46.9% / 53.1%, 14.1%) | 1,246 | 1,402 / 2,265 / 2,146 | 17.54 / 30.13 | 105.0 |
| 26612 | `byte:tmt0:untied` | 2.383 | 45.3% (45.3% / 45.3%, 23.4%) | 6,821 | 2,081 / 6,165 / 9,050 | 12.59 / 15.03 | 105.0 |
| 26612 | `byte:tmt0:tied_iso_dim` | 3.012 | 44.5% (39.1% / 50.0%, 21.9%) | 6,402 | 1,821 / 6,299 / 8,795 | 12.74 / 15.07 | 105.0 |
| 26612 | `byte:tmt0:tied_iso_total` | 2.300 | 53.1% (54.7% / 51.6%, 31.2%) | 4,436 | 1,605 / 4,646 / 6,156 | 16.83 / 19.73 | 105.0 |
| 26612 | `byte:tmt0x3+swa:untied` | 2.229 | 100.0% (100.0% / 100.0%, 100.0%) | 5,713 | 1,988 / 3,069 / 6,810 | 10.90 / 14.49 | 105.0 |
| 26612 | `byte:tmt0x3+swa:tied_iso_dim` | 3.032 | 96.1% (100.0% / 92.2%, 100.0%) | 5,620 | 1,924 / 6,100 / 7,239 | 10.87 / 14.58 | 105.0 |
| 26612 | `byte:tmt0x3+swa:tied_iso_total` | 2.364 | 100.0% (100.0% / 100.0%, 100.0%) | 4,554 | 1,538 / 5,116 / 6,200 | 13.94 / 16.79 | 105.0 |
| 26612 | `bpe1025:tmt0:untied` | 1.008 | 48.4% (56.2% / 40.6%, 20.3%) | 1,705 | 1,406 / 1,924 / 2,224 | 13.35 / 23.65 | 105.0 |
| 26612 | `bpe1025:tmt0:tied_iso_dim` | 0.992 | 49.2% (57.8% / 40.6%, 28.1%) | 1,784 | 1,711 / 2,663 / 3,546 | 12.76 / 23.07 | 105.0 |
| 26612 | `bpe1025:tmt0:tied_iso_total` | 1.036 | 46.9% (45.3% / 48.4%, 21.9%) | 911 | 884 / 1,233 / 1,139 | 19.12 / 31.20 | 105.0 |
| 26612 | `bpe1025:tmt0x3+swa:untied` | 1.059 | 90.6% (100.0% / 81.2%, 75.0%) | 1,425 | 775 / 2,652 / 3,068 | 13.12 / 24.90 | 105.0 |
| 26612 | `bpe1025:tmt0x3+swa:tied_iso_dim` | 1.095 | 53.1% (64.1% / 42.2%, 12.5%) | 1,443 | 1,093 / 2,583 / 3,140 | 12.84 / 24.37 | 105.0 |
| 26612 | `bpe1025:tmt0x3+swa:tied_iso_total` | 1.090 | 43.8% (46.9% / 40.6%, 28.1%) | 981 | 874 / 1,712 / 1,964 | 17.54 / 29.64 | 105.0 |
| 26623 | `byte:tmt0:untied` | 2.314 | 56.2% (56.2% / 56.2%, 25.0%) | 5,289 | 1,426 / 4,997 / 7,338 | 12.45 / 15.41 | 105.0 |
| 26623 | `byte:tmt0:tied_iso_dim` | 3.264 | 46.1% (42.2% / 50.0%, 18.8%) | 6,027 | 1,617 / 6,959 / 9,194 | 12.85 / 15.07 | 105.0 |
| 26623 | `byte:tmt0:tied_iso_total` | 2.917 | 50.0% (50.0% / 50.0%, 31.2%) | 4,393 | 1,556 / 4,226 / 5,690 | 17.05 / 19.73 | 105.0 |
| 26623 | `byte:tmt0x3+swa:untied` | 2.462 | 100.0% (100.0% / 100.0%, 100.0%) | 5,604 | 2,103 / 6,294 / 7,705 | 10.84 / 14.50 | 105.0 |
| 26623 | `byte:tmt0x3+swa:tied_iso_dim` | 2.826 | 97.7% (100.0% / 95.3%, 100.0%) | 5,872 | 2,006 / 6,217 / 7,676 | 10.72 / 14.58 | 105.0 |
| 26623 | `byte:tmt0x3+swa:tied_iso_total` | 2.573 | 99.2% (100.0% / 98.4%, 100.0%) | 4,679 | 1,877 / 4,853 / 6,083 | 13.87 / 16.90 | 105.0 |
| 26623 | `bpe1025:tmt0:untied` | 1.034 | 50.0% (48.4% / 51.6%, 18.8%) | 1,725 | 1,508 / 2,197 / 2,474 | 13.36 / 23.65 | 105.0 |
| 26623 | `bpe1025:tmt0:tied_iso_dim` | 0.989 | 48.4% (43.8% / 53.1%, 18.8%) | 1,838 | 1,688 / 3,312 / 3,940 | 12.70 / 23.07 | 105.0 |
| 26623 | `bpe1025:tmt0:tied_iso_total` | 0.968 | 41.4% (34.4% / 48.4%, 31.2%) | 1,073 | 939 / 1,560 / 1,475 | 18.86 / 30.88 | 105.0 |
| 26623 | `bpe1025:tmt0x3+swa:untied` | 0.996 | 83.6% (96.9% / 70.3%, 56.2%) | 1,645 | 1,285 / 3,120 / 3,423 | 13.36 / 25.40 | 105.0 |
| 26623 | `bpe1025:tmt0x3+swa:tied_iso_dim` | 1.004 | 43.8% (43.8% / 43.8%, 10.9%) | 1,666 | 1,365 / 3,221 / 3,506 | 12.83 / 24.85 | 105.0 |
| 26623 | `bpe1025:tmt0x3+swa:tied_iso_total` | 1.077 | 55.5% (59.4% / 51.6%, 23.4%) | 1,101 | 990 / 1,821 / 1,999 | 17.53 / 30.12 | 105.0 |
| 26634 | `byte:tmt0:untied` | 2.501 | 46.1% (50.0% / 42.2%, 20.3%) | 6,223 | 2,113 / 5,994 / 8,432 | 12.95 / 15.03 | 105.0 |
| 26634 | `byte:tmt0:tied_iso_dim` | 3.251 | 43.0% (39.1% / 46.9%, 17.2%) | 6,362 | 2,282 / 6,247 / 8,434 | 13.07 / 14.88 | 105.0 |
| 26634 | `byte:tmt0:tied_iso_total` | 2.847 | 46.1% (51.6% / 40.6%, 25.0%) | 4,478 | 1,653 / 4,186 / 6,003 | 17.36 / 19.99 | 105.0 |
| 26634 | `byte:tmt0x3+swa:untied` | 2.519 | 98.4% (100.0% / 96.9%, 98.4%) | 5,781 | 2,104 / 6,371 / 7,550 | 11.38 / 14.69 | 105.0 |
| 26634 | `byte:tmt0x3+swa:tied_iso_dim` | 2.846 | 99.2% (100.0% / 98.4%, 100.0%) | 5,869 | 1,978 / 6,186 / 7,768 | 11.04 / 14.57 | 105.0 |
| 26634 | `byte:tmt0x3+swa:tied_iso_total` | 2.577 | 100.0% (100.0% / 100.0%, 100.0%) | 4,635 | 1,889 / 4,991 / 6,106 | 14.18 / 17.03 | 105.0 |
| 26634 | `bpe1025:tmt0:untied` | 1.079 | 56.2% (56.2% / 56.2%, 25.0%) | 1,718 | 1,437 / 2,279 / 2,591 | 13.34 / 23.65 | 105.0 |
| 26634 | `bpe1025:tmt0:tied_iso_dim` | 0.952 | 50.0% (50.0% / 50.0%, 21.9%) | 1,765 | 1,499 / 3,444 / 3,772 | 12.69 / 23.07 | 105.0 |
| 26634 | `bpe1025:tmt0:tied_iso_total` | 0.951 | 46.9% (46.9% / 46.9%, 15.6%) | 1,053 | 983 / 1,638 / 1,367 | 18.98 / 30.88 | 105.0 |
| 26634 | `bpe1025:tmt0x3+swa:untied` | 1.204 | 69.5% (81.2% / 57.8%, 26.6%) | 1,647 | 1,574 / 3,021 / 3,468 | 13.11 / 24.91 | 105.0 |
| 26634 | `bpe1025:tmt0x3+swa:tied_iso_dim` | 1.135 | 55.5% (59.4% / 51.6%, 21.9%) | 1,676 | 1,482 / 3,291 / 3,417 | 12.83 / 24.87 | 105.0 |
| 26634 | `bpe1025:tmt0x3+swa:tied_iso_total` | 1.080 | 61.7% (76.6% / 46.9%, 21.9%) | 1,093 | 1,080 / 1,871 / 2,139 | 17.53 / 30.14 | 105.0 |
| 26645 | `byte:tmt0:untied` | 2.325 | 60.2% (56.2% / 64.1%, 10.9%) | 6,227 | 2,151 / 5,834 / 8,005 | 13.00 / 15.21 | 105.0 |
| 26645 | `byte:tmt0:tied_iso_dim` | 3.650 | 43.8% (40.6% / 46.9%, 18.8%) | 6,438 | 2,211 / 6,748 / 8,277 | 13.07 / 15.07 | 105.0 |
| 26645 | `byte:tmt0:tied_iso_total` | 2.693 | 44.5% (39.1% / 50.0%, 9.4%) | 4,492 | 1,690 / 4,556 / 6,054 | 17.37 / 19.73 | 105.0 |
| 26645 | `byte:tmt0x3+swa:untied` | 2.314 | 100.0% (100.0% / 100.0%, 100.0%) | 5,762 | 1,800 / 5,073 / 7,621 | 10.93 / 14.49 | 105.0 |
| 26645 | `byte:tmt0x3+swa:tied_iso_dim` | 2.835 | 100.0% (100.0% / 100.0%, 100.0%) | 5,746 | 2,056 / 6,146 / 7,376 | 11.02 / 14.59 | 105.0 |
| 26645 | `byte:tmt0x3+swa:tied_iso_total` | 2.453 | 98.4% (100.0% / 96.9%, 100.0%) | 4,682 | 1,875 / 4,590 / 6,402 | 14.06 / 16.93 | 105.0 |
| 26645 | `bpe1025:tmt0:untied` | 1.003 | 57.0% (51.6% / 62.5%, 20.3%) | 2,055 | 1,890 / 3,396 / 3,641 | 13.26 / 23.65 | 105.0 |
| 26645 | `bpe1025:tmt0:tied_iso_dim` | 0.854 | 44.5% (42.2% / 46.9%, 10.9%) | 2,879 | 2,767 / 5,365 / 6,063 | 12.70 / 23.07 | 105.0 |
| 26645 | `bpe1025:tmt0:tied_iso_total` | 0.862 | 50.8% (50.0% / 51.6%, 15.6%) | 1,723 | 1,760 / 1,991 / 1,841 | 18.86 / 30.51 | 105.0 |
| 26645 | `bpe1025:tmt0x3+swa:untied` | 0.997 | 60.2% (76.6% / 43.8%, 15.6%) | 2,587 | 2,046 / 4,418 / 5,444 | 13.11 / 24.91 | 105.0 |
| 26645 | `bpe1025:tmt0x3+swa:tied_iso_dim` | 0.853 | 53.9% (46.9% / 60.9%, 7.8%) | 2,517 | 2,054 / 4,991 / 5,108 | 12.83 / 24.87 | 105.0 |
| 26645 | `bpe1025:tmt0x3+swa:tied_iso_total` | 0.947 | 85.9% (100.0% / 71.9%, 89.1%) | 1,620 | 1,838 / 3,525 / 3,664 | 17.41 / 30.15 | 105.0 |

---

## Honest Trade-Offs & Limitations

1. **Where Tying Helps vs Hurts:** Weight tying cleanly achieves `reyvvon` and `jrz97619761`'s `D#41` parameter compression target (`-30.7%` to `-46.0%` at `iso-dim`) and yields consistent batched speedups on `bpe1025:tmt0` (`+56.0%` at `B=8`, $p_{\text{Holm}} = 0.04585$; `+77.7%` at `B=32`, $p_{\text{raw}} = 0.01451$, $p_{\text{Holm}} = 0.08708$) with no prose BPB degradation at `V=1,025`. However, (a) peak MLX activation memory at `B=32` drops by at most `2.4%` (`-0.58 MB`) because logits dominate peak activations, (b) byte-level (`V=257`) `tmt0` loses `+0.894 BPB` ($p_{\text{Holm}} = 0.02724$), (c) `bpe1025:tmt0x3+swa` suffers directional recall degradation across `5/5` seeds (`77.50% -> 55.78%` at `iso-dim`, $p_{\text{raw}} = 0.03678$, $p_{\text{Holm}} = 0.44132$), and (d) `iso-total` width reinvestment fails to outperform `untied` on prose BPB or recall while significantly increasing `B=32` peak MLX memory (`+16.0%` to `+30.6%`) and slowing `B=32` throughput (`-15.3%` to `-46.2%`).
2. **Scale, Synthetic Data & Single-Worker CPU Timing:** Models are ~22K–109K parameters trained via vectorized BPTT over 320 updates on synthetic English prose and ~36-byte MQAR episodes on Host R WSL1 CPU (MLX). Held-out execution ran under `--workers 1` (sequential seeds in a single process) after multi-worker WSL1 `spawn` attempts crashed prior to completing any JSON output (aborted `--workers 5` crash at 24s / 0 bytes log; aborted `--workers 3` crash at 212s via `0xd00002fe Wsl/Service/STATUS_SHUTDOWN_IN_PROGRESS` with 0 serialized JSON). Relative arm comparisons within each seed are unconfounded because all 12 arms execute sequentially with shared per-seed datasets and warmup/timed iterations.
3. **Untied vs Tied Bias Asymmetry:** Untied `nn.Linear(dim, vocab)` includes a learned `vocab`-length bias (`+257` or `+1,025` parameters), whereas tied `nn.Embedding.as_linear(x)` uses zero output bias (`x @ embed.weight.T`).

---

## Frozen Artifacts & SHA-256 Digests

- **Freeze commit SHA:** `7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de`
- **Post-freeze code/test diff:** `git diff --binary 7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de..HEAD -- src/ test/` is `0` bytes.
- **Compiled CPU pytest (post-freeze/final):** `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` -> `153 passed in 11.26s`.
- **Digest convention:** Source/test digests below are LF-normalized git-blob SHA-256s (`git show 7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de:<path> | sha256sum`), all verified `crlf=False`.

| File / Artifact | SHA-256 Digest |
| --- | --- |
| `src/tmt/model/model.py` | `acf27292baf3eb3ef56976fbeb65257e7139027892cd8bcef2787e0de1dc8e58` |
| `src/tmt/model/hybrid.py` | `616eafaad119b5dfc1b76ba092b6eaa0c0059a7ecfda359272d33cd4b284a8e6` |
| `src/tmt/runtime/checkpoint.py` | `a253332e33d2d768686174b711801f6cebd18ea309e68e9bcb68598dcdbbb3d4` |
| `src/tmt/runtime/w27_weight_tying_benchmark.py` | `6c965286b70bb57c6df28cfd426ec89691c954f8b6df3b97800348a5c6c2e6f6` |
| `test/model/test_weight_tying.py` | `ceb0ca0cd8aa379c019dc2101359bc83acbb7ca63cba03b880ee556cb2d69e46` |
| `runs/held_out_w27_d41_weight_tying.json` *(gitignored)* | `3385ccbaa6fc540848740704185163341730273e6a88742040fe278bb45a1f3d` |
| `runs/dev_cal_w27_final.json` *(gitignored, canonical 3/15 throughput dev)* | `20795d1f758704029cb8c3bd7e0c73ee0497f16255af4664a1e5c14ed9b7f4c1` |
| `runs/dev_cal_w27_lr4e3_u320.json` *(gitignored, initial 2/5 throughput dev)* | `d0f3e5407392dcdb9d59c51a9e727dd211cf9279b1133caf4af2777b74dee8f0` |
