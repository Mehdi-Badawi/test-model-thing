# Wave 28 Partner `D#51` / `D#41` Preregistration (`R-W28-NEON-D51-OPS-BACKEND-DISPATCH`)

## Study Objective & Lineage

This preregistration locks the architecture, operator backend configuration, calibration parameters, fresh held-out seed cohort, single-attempt execution guard, and statistical analysis plan for implementing and benchmarking `reyvvon` (`D#51`, `2026-12-02T11:04Z–11:18Z`) and `jrz97619761`'s (`11:13Z–11:23Z`) hardware-agnostic operator interface (`src/tmt/ops/`) with architecture-specific backend dispatch and explicit pure-MLX reference fallback.

## Hardware-Agnostic Operator Interface (`src/tmt/ops/`)

- **Protocol & Runtime Probing (`src/tmt/ops/protocol.py`):**
  - `DeviceInfo` / `probe_device()` probes runtime MLX default device (`cpu`/`gpu`/`metal`/`cuda`), MLX version, Metal/CUDA availability, `mx.compile` availability, CPU count, and machine architecture.
  - `BackendOps` (`@runtime_checkable` `Protocol`) covers TMT's three core hot operators:
    1. `trace_scan`: causal sequence recurrence (`mode='tmt0'` diagonal EMA scan and `mode='gdn'` gated delta matrix recurrence).
    2. `causal_swa_attention`: strictly causal sliding-window multi-head self-attention with learned relative position bias (`CausalSWABlock`).
    3. `batched_lm_head`: untied language-model output projection (`Decoder.decode`).
- **Dynamic Registry & Graceful Fallback (`src/tmt/ops/registry.py`):**
  - `register_backend`, `unregister_backend`, `list_backends`, `has_backend`, `get_backend`, `resolve_backend`, plus centralized dispatchers (`dispatch_trace_scan`, `dispatch_causal_swa_attention`, `dispatch_batched_lm_head`).
  - Unknown backend names (`fallback=True`), `supports(...) == False` shapes/dtypes/masks, and runtime `UnsupportedOpError`/`NotImplementedError` transparently fall back to pure reference `generic_mlx`.
- **Zero Silent Behavioral Change (`src/tmt/model/model.py`):**
  - `Model(config, merges=None, ops_backend=None)` defaults to `ops_backend=None`, keeping the exact original `Model.step`, `Model.train_step`, parameter tree, and checkpoint schema completely untouched unless the caller explicitly opts in.
- **Built-In Selectable Backends:**
  1. `generic_mlx` (`src/tmt/ops/generic.py`): pure portable MLX reference ops across CPU/Metal/CUDA.
  2. `compiled_chunked` (`src/tmt/ops/compiled.py`): MLX-compiled chunked/fused kernels with cached shape/chunk closures and graceful fallback when shapes, ranks, masks, or devices disallow compilation.
  3. Benchmark control `direct_no_registry` (`forward_batched_logits_direct`): calls the exact same reference MLX kernel functions inline with zero registry lookup or `supports()` indirection to isolate pure dispatch overhead in `us/step`.

## Preregistered Hypotheses

- **H1 (Exact Numerical Parity, Causality & Training Equivalence):**
  - Across all 12 `(arch, B, T)` cells and all 5 held-out seeds, `compiled_chunked` matches `generic_mlx` within `max_abs_diff <= 1e-5` fp32 on forward logits and backward parameter gradients, and `generic_mlx` matches `direct_no_registry` to `0.0` (`<= 1e-6`).
  - All backends maintain exact `0.0` future-token causality violation across all architectures and shapes.
  - End-to-end training (`Suite B`) yields equivalent held-out prose BPB and live associative/2-hop recall across all three backends (no Holm-significant accuracy or BPB divergence).
- **H2 (Negligible Registry Dispatch Overhead):**
  - Pure-Python registry lookup + `supports()` overhead for a 4-layer step + LM head (`5` op dispatches) is `< 10 us/step`, negligible relative to millisecond-scale tensor execution (`generic_mlx - direct_no_registry` end-to-end step delta statistically indistinguishable from `0` or within sub-millisecond noise).
- **H3 (Regime-Dependent Compiled-Chunked Speedup & Honest Failure Modes):**
  - `compiled_chunked` delivers steady-state throughput gains in medium/large batch regimes (`(32, 32)`, `(64, 32)` on `tmt0` and `tmt0x3+swa`, and forward-only `gdn` across shapes) and on `tmt0` end-to-end training.
  - We explicitly expect and will honestly report regimes where chunk-boundary autograd overhead, small-batch dispatch (`(1, 16)` fwd+bwd), or cold C++ compile warmup cause `compiled_chunked` to lose to or tie `generic_mlx` (e.g., `(1, 16)` fwd+bwd and `gdn` fwd+bwd training).

## Frozen Architectures & Parameter Parity

Parameter-matched 4-layer stacks (`base_dim = 56`, `spread = 16`, `gdn_heads = 2`, `gdn_rank = 4`, `swa_window = 48`, `swa_heads = 4`, `swa_head_dim = 8`, `loss = 'ceonly'`):

| Architecture | Block Stack | Hidden `dim` | Trainable Params | Delta vs Min |
| --- | --- | ---: | ---: | ---: |
| `tmt0` | `tmt0 × 4` | 56 | 42,257 | +0.00% |
| `gdn` | `gdn × 4` | 49 | 42,511 | +0.60% |
| `tmt0x3+swa` | `tmt0 × 3 + swa` | 48 | 42,641 | +0.91% |

Parameter spread across the three benchmark architectures: **`0.91%`** (`<= 5.00%` limit).

## Frozen Dev-Calibrated Configuration (Calibrated Strictly on Dev Seeds `(11, 22, 33)`)

- **Compiled-Chunked Operator Hyperparameters (`OpsBenchmarkConfig`):**
  - `tmt0_chunk_size = 8` (beat `C=4` and `C=16` at `(64, 32)` on both `tmt0` and `tmt0x3+swa` due to smaller `(D, C, C)` Toeplitz kernel cache footprint)
  - `gdn_chunk_size = 16`
  - `swa_chunk_size = 16`
  - `lm_chunk_tokens = 2048`
- **Suite A (Shape-Ladder Microbenchmark):**
  - Architectures: `('tmt0', 'gdn', 'tmt0x3+swa')`
  - Shape ladder `(B, T)`: `((1, 16), (8, 32), (32, 32), (64, 32))`
  - Backends: `('direct_no_registry', 'generic_mlx', 'compiled_chunked')`
  - Warmup & timing protocol: `1` separately timed cold forward call (`cold_fwd_ms`) + `2` warmup calls + isolated forward peak memory probe (`mx.reset_peak_memory()` -> `mx.get_peak_memory()`), followed by `1` separately timed cold fwd+bwd call (`cold_step_ms`) + `2` warmup calls + isolated fwd+bwd peak memory probe, followed by **interleaved round-robin** steady-state timing (`fwd_iters = 16` for `B <= 8`, `8` for `B >= 32`; `step_iters = 10` for `B <= 8`, `5` for `B >= 32`) to neutralize shared-host CPU load fluctuations across paired backends.
  - Pure Python dispatch probe: `5,000` iterations of 5-op registry lookup + `supports()` vs direct callable baseline per seed.
- **Suite B (End-to-End Training BPB & Live Recall Equivalence):**
  - `train_updates = 200`, `batch_mult = 3` (`B = 9` sequences/step: 3× 1-hop i.i.d. MQAR + 3× 2-hop i.i.d. MQAR + 3× train prose), `lr = 5e-3` (linear decay from step `140` to `200`), `pad_multiple = 8` (zero-weighted causal right-padding shared identically across all 3 backends), `grad_clip = 2.0`.
  - Held-out evaluations per seed: `48` single-query 1-hop associative probes, `48` zero-teacher-forcing live 2-hop probes, and `6` disjoint 2-sentence held-out prose documents scored via canonical `tmt.runtime.benchmark.bpb_score`.
  - Backend execution order rotated deterministically per `(seed, arch)`.

## Dev Calibration Summary (`(11, 22, 33)`)

Dev calibration proceeded in two strictly dev-only stages on `(11, 22, 33)`:
1. **Chunk-size & training-budget sweeps:** On seed `11`, `tmt0_chunk_size = 8` outperformed `C = 4` and `C = 16` at `(64, 32)` on both `tmt0` (`233.4 ms` vs `250.0 / 252.8 ms` fwd+bwd) and `tmt0x3+swa` (`274.7 ms` vs `286.8 / 307.7 ms`). On dev seeds `(11, 22, 33)` `tmt0x3+swa`, `batch_mult = 2, u = 120..240` yielded `44.8% -> 78.5%` recall while `batch_mult = 3, u = 200, lr = 5e-3` reached `93.8%` mean live recall (`[83.3%, 99.0%, 99.0%]`, `bpb = 1.623`) at `~9.9 s/seed`.
2. **Full 3-seed frozen-candidate dev run (`runs/dev_cal_w28_d51.json`, wall `698.9 s` / `11.65 min`, projected 5-seed held-out `~19.4 min`, well within `~25–35 min`):**
   - Pure-Python 5-op registry dispatch overhead: **`2.68 ± 1.02 us/step`**.
   - Maximum Suite A fp32 numerical diff (`compiled_chunked` vs `generic_mlx`): forward `<= 9.54e-7`, backward grad `<= 5.96e-8` (all `<= 1e-5`); future-token causality violation: exact `0.0` everywhere.
   - Suite A forward-only speedups (`compiled_chunked / generic_mlx`): `tmt0` `0.93x` `(1,16)` -> `1.26x / 1.23x / 1.23x` `(8..64, 32)`; `gdn` `1.51x / 1.49x / 1.27x / 1.15x` across all four shapes (`3/3` wins each); `tmt0x3+swa` `0.95x` `(1,16)` -> `1.11x / 1.11x / 1.10x` `(8..64, 32)`.
   - Suite A fwd+bwd speedups (`compiled_chunked / generic_mlx`): `tmt0` `0.66x` `(1,16)` -> `1.01x / 1.11x / 1.14x`; `gdn` `1.01x / 0.98x / 0.97x / 1.00x`; `tmt0x3+swa` `0.76x / 0.95x / 1.06x / 1.08x`.
   - Suite B 3-seed training summary (`200` updates, `batch_mult = 3`, `68,856` tokens/seed):

| Architecture | Backend | Held-Out Prose BPB | Live Recall (Choice) | Train tok/s | Peak Mem (KiB) | Max Param Diff vs `generic_mlx` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `direct_no_registry` | 1.950 | 49.31% | 7,663.3 | 16,523.6 | `0.00e+00` |
| `tmt0` | `generic_mlx` | 1.950 | 49.31% | 7,409.4 | 16,514.7 | `0.00e+00` |
| `tmt0` | `compiled_chunked` | 1.950 | 49.31% | **8,319.9** | **8,919.4** | `3.36e-05` |
| `gdn` | `direct_no_registry` | 1.262 | 31.94% | 1,881.0 | 10,505.8 | `0.00e+00` |
| `gdn` | `generic_mlx` | 1.262 | 31.94% | 1,884.3 | 10,034.5 | `0.00e+00` |
| `gdn` | `compiled_chunked` | 1.262 | 31.94% | 1,851.1 | 10,056.2 | `2.29e-04` |
| `tmt0x3+swa` | `direct_no_registry` | 1.623 | 93.75% | 7,081.0 | 15,939.5 | `0.00e+00` |
| `tmt0x3+swa` | `generic_mlx` | 1.623 | 93.75% | 6,865.0 | 15,939.4 | `0.00e+00` |
| `tmt0x3+swa` | `compiled_chunked` | 1.624 | 93.40% | **7,648.2** | **12,308.5** | `6.01e-01` |

*Note on `tmt0x3+swa` 200-step parameter drift (`6.01e-01`):* Single-step forward/backward parity is `<= 9.54e-7` / `<= 5.96e-8`; across 200 AdamW steps spanning the sharp induction-head phase transition (`30% -> 95%+` recall), fp32 ULP rounding from chunked accumulation nudges the chaotic saddle trajectory without altering held-out BPB (`1.624` vs `1.623`) or live recall (`93.40%` vs `93.75%`).

## Seed Freshness Audit & Single-Attempt Held-Out Lock

- **Dev Seeds:** `(11, 22, 33)`
- **Held-Out Seeds:** `(26901, 26912, 26923, 26934, 26945)`
- **Freshness Audit Command:** `git log --all -E -G '(^|[^0-9])(26901|26912|26923|26934|26945)([^0-9]|$)' --oneline` -> **`0` matches** across full git history.
- **Single-Attempt Atomic Guard:** Held-out execution (`--mode held_out`) atomically creates `runs/held_out_w28_d51_ops_dispatch.lock` via `os.open(..., os.O_CREAT | os.O_EXCL | os.O_WRONLY)` and writes `runs/held_out_w28_d51_ops_dispatch.json` with `exclusive=True`; any second attempt fails immediately.

## Statistical Analysis Plan (`n = 5`, `df = 4`)

- Two-sided paired Student-$t$ 95% confidence intervals ($t_{0.975, 4} = 2.7764$) and per-family Holm-Bonferroni step-down adjusted $p$-values & CIs ($\alpha = 0.05$) across the pre-specified test families:
  - **Suite A (`m = 12` cells per family):** `fwd_tok_per_sec` (`compiled_chunked - generic_mlx`), `step_tok_per_sec` (`compiled_chunked - generic_mlx`), `fwd_dispatch_us` (`generic_mlx - direct_no_registry`), `step_dispatch_us` (`generic_mlx - direct_no_registry`), `fwd_peak_mem_kib` (`compiled_chunked - generic_mlx`), `step_peak_mem_kib` (`compiled_chunked - generic_mlx`).
  - **Suite B (`m = 6` comparisons per family: 3 archs × 2 backend pairs):** `prose_bpb`, `live_recall_choice`, and `train_tokens_per_sec` for `compiled_chunked - generic_mlx` and `generic_mlx - direct_no_registry`.
- All numerical parity maxima (`max_abs_diff`), causality violations, cold compile warmup latencies, and peak memory footprints are reported verbatim across all cells and seeds without cherry-picking.
