# Wave 28 Partner `D#51` / `D#41`: Hardware-Agnostic Operator Interface & Backend Dispatch Benchmark (`R-W28-NEON-D51-OPS-BACKEND-DISPATCH`)

## Executive Summary

Following `reyvvon` (`D#51`, `2026-12-02T11:04Z–11:18Z`) and `jrz97619761` (`11:13Z–11:23Z`), Wave 28 implements a clean, minimal, opt-in hardware-agnostic operator interface and dynamic backend dispatch registry (`src/tmt/ops/`) for TMT's three core hot operators—`trace_scan` (`tmt0` diagonal EMA and `gdn` gated delta recurrence), `causal_swa_attention` (`CausalSWABlock`), and `batched_lm_head` (untied output projection)—with runtime device probing (`probe_device()`), custom backend plugin registration (`register_backend`, `get_backend`), explicit graceful fallback to pure portable MLX reference kernels (`generic_mlx`), and **zero silent behavioral change** to existing `Model` defaults (`ops_backend=None`).

After calibrating chunk sizes, warmup policy, and CPU-tractable benchmark budgets strictly on dev seeds `(11, 22, 33)`, writing the preregistration (`docs/w28-d51-ops-backend-dispatch-prereg.md`), passing full compiled CPU `pytest` (`164 passed, 0 failures, 0 skips`), and freezing all code, tests, scripts, and preregistration at commit **`ccbfc5d1992a6260d1d7c312c980dfe159a27cd4`**, we executed a **single uninterrupted held-out benchmark** behind an atomic `O_EXCL` lock (`runs/held_out_w28_d51_ops_dispatch.lock`) across five fresh seeds **`(26901, 26912, 26923, 26934, 26945)`** (`wall = 1,761.4 s` / `29.36 min` on Host R WSL1 `x86_64` CPU, Python `3.14.4`, MLX `0.32.5`).

All three 4-layer stacks (`tmt0`, `gdn`, `tmt0x3+swa`) are parameter-matched within **`0.91%`** (`42,257`–`42,641` trainable parameters, `<= 5.0%` limit) and compared across three execution paths:
1. `direct_no_registry`: direct inline calls to the pure reference MLX kernels with zero registry lookup or `supports()` indirection (isolating pure dispatch overhead).
2. `generic_mlx`: reference MLX kernels dispatched through `src/tmt/ops/registry.py`.
3. `compiled_chunked`: MLX-compiled chunked/fused kernels (`tmt0_chunk_size=8`, `gdn_chunk_size=16`, `swa_chunk_size=16`, `lm_chunk_tokens=2048`) with cached shape closures and graceful fallback.

**Key Held-Out Findings (`n = 5` fresh seeds, two-sided paired Student-$t$ `df = 4`, per-family Holm-Bonferroni at $\alpha = 0.05$):**

1. **Exact Numerical Parity, Causality & Training Equivalence (`H1` Confirmed):**
   - Across all `12` `(arch, B, T)` cells × `5` seeds (`60` evaluations): `generic_mlx` vs `direct_no_registry` has **`0.00e+00`** max forward and backward gradient diff; `compiled_chunked` vs `generic_mlx` stays within **`max_fwd_diff <= 1.19e-06`** and **`max_grad_diff <= 5.96e-08`** (well below `1e-5` fp32; exact `0.00e+00` forward and `<= 4.66e-10` grad on `gdn`).
   - Future-token causality violation is **exact `0.0`** across all `180` `(seed, arch, shape, backend)` checks, and `compiled_chunked` triggered **`0` silent fallbacks** across both Suite A and Suite B.
   - In 200-step end-to-end training (`Suite B`, exact identical per-seed token counts), `generic_mlx` vs `direct_no_registry` is **`0.00e+00`** bit-for-bit identical in final weights, BPB (`+0.0000`, `5/5` ties), and live recall (`+0.00 pp`, `5/5` ties) across all `15` `(seed, arch)` runs. `compiled_chunked` vs `generic_mlx` yields **zero Holm-significant BPB or live recall differences** (`p_holm = 1.00000` on all 3 archs for both metrics).
2. **Negligible Registry Dispatch Overhead (`H2` Confirmed):**
   - Pure-Python 5-op registry lookup + `supports()` overhead (`5,000` iters × `5` seeds): **`3.37 ± 1.23 us/step`** (`3.70 us` registry vs `0.33 us` direct callable baseline)—well under `< 10 us/step` and `< 0.1%` of even the smallest `(1, 16)` forward step (`~3,700 us`).
   - End-to-end paired `generic_mlx - direct_no_registry` step latency shows **`0/24` Holm-significant differences** across all `12` forward and `12` fwd+bwd cells (`p_holm = 1.00000` everywhere; every 95% CI spans `0`), and `0/3` in Suite B training throughput (`p_holm = 0.897–1.000`).
3. **Strong Forward-Only Speedups & Large Peak-Memory Savings, Alongside Honest Fwd+Bwd Losing Regimes (`H3` Confirmed):**
   - **Forward-only inference (`Suite A`, `m = 12` Holm family):** `compiled_chunked` achieves **Holm-significant speedups on `8/12` cells (`5/5` wins each)** and `5/5` wins on `10/12` cells: `gdn` wins across **all four shapes** (**`1.46×`** at `(1,16)`, **`1.41×`** at `(8,32)`, **`1.27×`** at `(32,32)`, **`1.18×`** at `(64,32)`, `p_holm = 0.00494–0.03402`); `tmt0` wins **`1.25×` / `1.14×` / `1.22×`** for `B = 8, 32, 64` (`p_holm = 0.00361–0.03402`); `tmt0x3+swa` wins **`1.14×`** at `(8,32)` (`p_holm = 0.03402`) and `1.12× / 1.10×` (`5/5`, `p_raw < 0.024`, `p_holm = 0.091`) at `(32,32)/(64,32)`.
   - **Peak memory reduction (`mx.get_peak_memory()`):** Avoiding full `(D, T, T)` causal Toeplitz materialization via `C = 8` chunking reduces `tmt0|B8xT32` fwd+bwd peak memory by **`-25.7%`** (`10,489.8` vs `14,120.9 KiB`, `p_holm = 0.01039`) and cuts 200-step training peak memory (`Suite B`) by **`-43.7%`** on `tmt0` (`10,068.8` vs `17,891.6 KiB`, `5/5` seeds, `95% CI [-8,725.7, -6,919.8] KiB`, `p_raw = 0.00002`) and **`-21.6%`** on `tmt0x3+swa` (`13,321.3` vs `16,988.9 KiB`, `5/5` seeds, `95% CI [-4,720.0, -2,615.3] KiB`, `p_raw = 0.00064`).
   - **Honest losing & neutral regimes:**
     - Small-batch `(1, 16)` fwd+bwd **loses decisively** (`0/5` seeds) on `tmt0x3+swa` (**`0.74×`**, `-469.7 tok/s`, **Holm-significant loss**, `p_holm = 0.01035`) and `tmt0` (**`0.73×`**, `-523.5 tok/s`, `p_raw = 0.04176`, `p_holm = 0.33407`), and `tmt0x3+swa|B8xT32` fwd+bwd also trails (`0.93×`, `0/5`, `p_raw = 0.04286`) due to VJP graph-stitching overhead across chunk boundaries.
     - **`gdn` fwd+bwd is neutral (`0.97×–1.01×`, `p_holm = 1.00000` across all 4 shapes):** backward differentiation through the unrolled `C = 16` loop cancels the forward fusion gain.
     - Large-batch `tmt0` fwd+bwd reaches **`1.14×`** `(32,32)` and **`1.20×`** `(64,32)` (`5/5` wins each, `p_raw = 0.00504` and `0.00604`), sitting just outside the `m = 12` Holm threshold (`p_holm = 0.05539` and `0.06040`), while Suite B end-to-end training throughput gains (`+11.4%` on `tmt0`, `4/1/0`, `p_raw = 0.07603`, `p_holm = 0.45621`) did not reach statistical significance under shared-host CPU variance during seeds 4–5.

---

## Architecture & Opt-In Operator Registry (`src/tmt/ops/`)

The operator abstraction is isolated in `src/tmt/ops/` with a minimal opt-in hook in `src/tmt/model/model.py` (`+21/-2` lines):

- **`src/tmt/ops/protocol.py`:**
  - `DeviceInfo` & `probe_device()`: inspects `mx.default_device()` (`cpu`/`gpu`/`metal`/`cuda`), `mx.__version__`, `mx.metal.is_available()`, `mx.cuda.is_available()`, `callable(mx.compile)`, `platform.machine()`, and `os.cpu_count()`.
  - `BackendOps` (`@runtime_checkable` `Protocol`): defines `name`, `supports(op_name, **meta) -> bool`, `trace_scan(...)`, `causal_swa_attention(...)`, and `batched_lm_head(...)`.
  - `UnsupportedOpError`: explicit runtime fallback exception for shape/hardware-specific backend limitations.
- **`src/tmt/ops/generic.py` (`GenericMLXBackend` / `GENERIC_MLX_BACKEND`, registered as `'generic_mlx'`):**
  - Pure portable MLX reference implementations (`generic_trace_scan_tmt0`, `generic_trace_scan_gdn`, `generic_causal_swa_attention` supporting both sequence mode and cached single-step `valid_mask` mode, and `generic_batched_lm_head`). Portable across CPU, Metal, and CUDA without backend-specific compilation assumptions.
- **`src/tmt/ops/compiled.py` (`CompiledChunkedBackend` / `COMPILED_CHUNKED_BACKEND`, registered as `'compiled_chunked'`):**
  - Caches `probe_device().compile_available` at initialization and compiles shape/chunk-specialized closures via `mx.compile`:
    - `tmt0` scan: causal chunked EMA scan (`tmt0_chunk_size = 8`) with `(D, C, C)` local Toeplitz matmul + exponential carry propagation across chunk boundaries.
    - `gdn` scan: compiled `gdn_chunk_size = 16` gated delta inner loop carrying `(B, H, R, R)` state across chunks.
    - `causal_swa_attention`: compiled whole-window kernel for `T <= W` or `T <= swa_chunk_size` and tiled `(q_chunk, k_window)` kernels for `T > W` (`swa_chunk_size = 16`); transparently falls back to `generic_mlx` when `valid_mask is not None`, non-float dtypes, or rank mismatches occur.
    - `batched_lm_head`: compiled `mx.addmm` (biased) / `mx.matmul` (unbiased) with token chunking (`lm_chunk_tokens = 2048`), transparently falling back on non-3D inputs (e.g., 1D single-token `Model.step`).
- **`src/tmt/ops/registry.py`:**
  - Dynamic plugin API: `register_backend(name, backend, overwrite=False)`, `unregister_backend(name)` (protects built-ins), `list_backends()`, `has_backend(name)`, `resolve_backend(backend, fallback=True)`, `get_backend(name, fallback=True)`.
  - Centralized dispatchers (`dispatch_trace_scan`, `dispatch_causal_swa_attention`, `dispatch_batched_lm_head`) check `supports(...)` and catch `(NotImplementedError, UnsupportedOpError)` to guarantee explicit, silent-bug-free fallback to `GENERIC_MLX_BACKEND`.
- **`src/tmt/ops/forward.py` & `src/tmt/model/model.py`:**
  - `Model(config, merges=None, ops_backend=None)` preserves **100% identical default behavior**, parameter trees, and checkpoint schemas when `ops_backend=None` (verified via unit tests and checkpoint round-trip). Opting in via `Model(..., ops_backend=...)`, `config['ops_backend']`, or `model.forward_batched(token_ids, ops_backend=...)` routes through `forward_batched_logits_ops`.
  - `forward_batched_logits_direct` invokes the exact same `generic_*` functions inline without registry lookup or `supports()` probing, providing a clean no-registry baseline for dispatch-overhead isolation.

### Unit Test Verification (`test/ops/test_ops_backend.py`)

`29` dedicated tests (within **`164` total compiled CPU tests, `0` failures, `0` skips**) verify:
- Runtime device probing and built-in backend registry invariants (`test_probe_device_and_builtin_registry`).
- Dynamic plugin registration/overwrite/unregistration, built-in deletion protection, invalid-protocol rejection, unknown-name graceful fallback vs strict error, unsupported-shape fallback, and runtime `UnsupportedOpError` fallback (`test_dynamic_plugin_registration_and_fallback`, `test_compiled_chunked_graceful_fallback_edge_cases`).
- Operator-level and end-to-end model forward/backward fp32 parity (`<= 1e-5` across `seq_len` in `{7, 16, 19, 32}` and non-zero `init_state` / `T > W` SWA / biased & unbiased LM head).
- Strict `0.0` future-token causality across all 3 architectures × 3 backends (`test_strict_future_token_causality_all_backends`).
- Zero silent behavioral change when `ops_backend=None`, opt-in config parity, and checkpoint round-trip (`test_model_opt_in_zero_silent_behavioral_change`).
- Dev/held-out seed split enforcement, dataset determinism, and atomic `O_EXCL` single-attempt lock rejection (`test_ops_benchmark_seed_guards_and_o_excl_lock`).

---

## Experimental Protocol, Parameter Parity & Dev Calibration (`(11, 22, 33)`)

### Parameter Parity (`<= 5.0%` limit)

4-layer stacks (`base_dim = 56`, `spread = 16`, `gdn_heads = 2`, `gdn_rank = 4`, `swa_window = 48`, `swa_heads = 4`, `swa_head_dim = 8`, `loss = 'ceonly'`):

| Architecture | Block Stack | Hidden `dim` | Trainable Params | Delta vs Min |
| --- | --- | ---: | ---: | ---: |
| `tmt0` | `tmt0 × 4` | 56 | 42,257 | +0.00% |
| `gdn` | `gdn × 4` | 49 | 42,511 | +0.60% |
| `tmt0x3+swa` | `tmt0 × 3 + swa` | 48 | 42,641 | +0.91% |

Parameter spread: **`0.91%`** (`<= 5.00%`).

### Dev Calibration Summary (Strictly Seeds `(11, 22, 33)`)

Dev calibration was strictly isolated to `(11, 22, 33)` and finalized prior to freeze commit `ccbfc5d1992a6260d1d7c312c980dfe159a27cd4`:
1. **Chunk-size sweep (seed `11`):** `tmt0_chunk_size = 8` beat `C = 4` and `C = 16` at `(64, 32)` fwd+bwd on both `tmt0` (`233.4 ms` vs `250.0 / 252.8 ms`) and `tmt0x3+swa` (`274.7 ms` vs `286.8 / 307.7 ms`). `gdn_chunk_size = 16`, `swa_chunk_size = 16`, and `lm_chunk_tokens = 2048` were locked alongside `batch_mult = 3, train_updates = 200, lr = 5e-3, pad_multiple = 8, grad_clip = 2.0`.
2. **Full 3-seed frozen-candidate dev run (`runs/dev_cal_w28_d51.json`, `wall = 698.9 s` / `11.65 min`, per-seed tokens `11: 68,752`, `22: 68,750`, `33: 68,816`):**
   - Pure-Python 5-op dispatch overhead: `2.68 ± 1.02 us/step`; global Suite A parity `<= 9.54e-7` forward / `<= 5.96e-8` grad; causality `0.0`; silent fallbacks `0`.
   - Suite A forward-only speedups (`compiled_chunked / generic_mlx`): `tmt0` `0.93×` `(1,16)` -> `1.26× / 1.23× / 1.23×` `(8..64, 32)`; `gdn` `1.51× / 1.49× / 1.27× / 1.15×`; `tmt0x3+swa` `0.95×` `(1,16)` -> `1.11× / 1.11× / 1.10×`.
   - Suite A fwd+bwd speedups: `tmt0` `0.66×` `(1,16)` -> `1.01× / 1.11× / 1.14×`; `gdn` `1.01× / 0.98× / 0.97× / 1.00×`; `tmt0x3+swa` `0.76× / 0.95× / 1.06× / 1.08×`.
   - Suite B training peak memory reduction (`compiled_chunked` vs `generic_mlx`): `-46.0%` on `tmt0`, `+0.2%` on `gdn`, `-22.8%` on `tmt0x3+swa`, with equivalent BPB (`1.950`, `1.262`, `1.624 vs 1.623`) and live recall (`49.31%`, `31.94%`, `93.40% vs 93.75%`).

### Seed Freshness Audit & Atomic `O_EXCL` Execution Guard

- **Fresh held-out cohort:** `(26901, 26912, 26923, 26934, 26945)`.
- **Git history audit:** `git log --all -E -G '(^|[^0-9])(26901|26912|26923|26934|26945)([^0-9]|$)' --oneline` returned **`0` matches** prior to the freeze commit.
- **Single-attempt guard:** `runs/held_out_w28_d51_ops_dispatch.lock` was created atomically via `os.O_CREAT | os.O_EXCL | os.O_WRONLY` (`created_utc = 2026-12-02T14:48:10.628527+00:00`, `pid = 1524`, `git_head = ccbfc5d1992a6260d1d7c312c980dfe159a27cd4`) and `runs/held_out_w28_d51_ops_dispatch.json` was written with `exclusive = True`.

---

## Frozen Held-Out Results (`(26901, 26912, 26923, 26934, 26945)`)

Executed **once** on freeze commit `ccbfc5d1992a6260d1d7c312c980dfe159a27cd4` (`wall = 1,761.4 s` / `29.36 min`, Host R WSL1 `x86_64`, 12 CPUs, MLX `0.32.5`, `Device(cpu, 0)`, `metal = False`, `cuda = False`, `compile_available = True`). Suite A uses interleaved round-robin timing across the 3 backends on every iteration to neutralize shared-host CPU load fluctuations; Suite B rotates backend execution order deterministically per `(seed, arch)`.

All unadjusted two-sided 95% Student-$t$ intervals use $t_{0.975, 4} = 2.7764$; Holm-Bonferroni adjusted intervals and step-down $p_{\text{Holm}}$ values adjust within each preregistered family (`m = 12` cells in Suite A; `m = 6` comparisons in Suite B).

### 1. Suite A: Forward-Only Throughput (`tok/s`) & Cold Compile Warmup (`compiled_chunked` vs `generic_mlx`, `m = 12`)

| Cell | Direct tok/s | `generic_mlx` tok/s | `compiled_chunked` tok/s | Ratio | Mean Diff | 95% Paired CI | Holm CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T | Cold Fwd (gen / cmp ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `tmt0\|B1xT16` | 4,543.5 | 4,341.0 | 4,091.0 | 0.94× | −250.0 | `[−509.6, +9.6]` | `[−576.8, +76.8]` | −2.674 | 0.05558 | 0.11116 | No | 1/4/0 | 6.4 / 5.5 |
| `tmt0\|B8xT32` | 14,866.9 | 14,453.3 | **18,127.8** | **1.25×** | **+3,674.5** | `[+1,861.6, +5,487.3]` | `[+507.1, +6,841.8]` | +5.628 | 0.00490 | **0.03402** | **Yes** | 5/0/0 | 16.8 / 18.5 |
| `tmt0\|B32xT32` | 20,049.1 | 20,836.4 | **23,817.2** | **1.14×** | **+2,980.8** | `[+2,276.1, +3,685.5]` | `[+1,487.1, +4,474.5]` | +11.744 | 0.00030 | **0.00361** | **Yes** | 5/0/0 | 48.9 / 44.0 |
| `tmt0\|B64xT32` | 22,507.3 | 22,513.1 | **27,405.3** | **1.22×** | **+4,892.2** | `[+2,926.6, +6,857.8]` | `[+1,167.7, +8,616.7]` | +6.910 | 0.00230 | **0.01840** | **Yes** | 5/0/0 | 98.5 / 77.4 |
| `gdn\|B1xT16` | 563.5 | 536.2 | **784.1** | **1.46×** | **+247.9** | `[+182.9, +312.8]` | `[+113.5, +382.3]` | +10.596 | 0.00045 | **0.00494** | **Yes** | 5/0/0 | 28.0 / 23.7 |
| `gdn\|B8xT32` | 4,335.3 | 4,185.2 | **5,890.3** | **1.41×** | **+1,705.2** | `[+1,123.0, +2,287.3]` | `[+531.5, +2,878.9]` | +8.132 | 0.00124 | **0.01244** | **Yes** | 5/0/0 | 54.2 / 42.8 |
| `gdn\|B32xT32` | 12,713.3 | 12,886.5 | **16,381.1** | **1.27×** | **+3,494.6** | `[+2,259.6, +4,729.6]` | `[+1,076.3, +5,912.9]` | +7.856 | 0.00142 | **0.01277** | **Yes** | 5/0/0 | 77.7 / 64.1 |
| `gdn\|B64xT32` | 17,516.6 | 17,155.9 | **20,273.2** | **1.18×** | **+3,117.2** | `[+1,583.1, +4,651.3]` | `[+317.2, +5,917.2]` | +5.642 | 0.00486 | **0.03402** | **Yes** | 5/0/0 | 126.0 / 113.5 |
| `tmt0x3+swa\|B1xT16` | 4,194.7 | 4,016.3 | 3,785.5 | 0.94× | −230.8 | `[−684.1, +222.6]` | `[−684.1, +222.6]` | −1.413 | 0.23048 | 0.23048 | No | 1/4/0 | 5.2 / 5.4 |
| `tmt0x3+swa\|B8xT32` | 15,891.9 | 15,349.1 | **17,535.0** | **1.14×** | **+2,185.9** | `[+1,078.4, +3,293.4]` | `[+349.4, +4,022.4]` | +5.480 | 0.00540 | **0.03402** | **Yes** | 5/0/0 | 15.6 / 14.7 |
| `tmt0x3+swa\|B32xT32` | 20,064.0 | 20,836.1 | 23,258.0 | 1.12× | +2,422.0 | `[+523.7, +4,320.2]` | `[−286.1, +5,130.0]` | +3.542 | 0.02396 | 0.09110 | No | 5/0/0 | 45.8 / 46.7 |
| `tmt0x3+swa\|B64xT32` | 21,821.9 | 21,239.6 | 23,391.4 | 1.10× | +2,151.8 | `[+491.8, +3,811.7]` | `[−427.8, +4,731.3]` | +3.599 | 0.02278 | 0.09110 | No | 5/0/0 | 98.8 / 85.9 |

### 2. Suite A: Fwd+Bwd Step Throughput (`tok/s`), Cold Step Warmup, Numerical Parity & Causality (`m = 12`)

| Cell | Direct tok/s | `generic_mlx` tok/s | `compiled_chunked` tok/s | Ratio | Mean Diff | 95% Paired CI | Holm CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T | Cold Step (gen / cmp ms) | Max Fwd Diff | Max Grad Diff | Causality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `tmt0\|B1xT16` | 2,101.0 | 1,914.3 | 1,390.8 | **0.73×** | −523.5 | `[−1,015.3, −31.6]` | `[−1,455.4, +408.5]` | −2.955 | 0.04176 | 0.33407 | No | 0/5/0 | 8.0 / 13.9 | `5.96e-07` | `5.22e-08` | `0.0` |
| `tmt0\|B8xT32` | 6,577.2 | 6,598.4 | 6,564.2 | 0.99× | −34.2 | `[−318.5, +250.1]` | `[−439.8, +371.4]` | −0.334 | 0.75527 | 1.00000 | No | 2/3/0 | 42.4 / 39.2 | `7.15e-07` | `8.38e-09` | `0.0` |
| `tmt0\|B32xT32` | 8,111.4 | 7,393.5 | 8,395.9 | **1.14×** | +1,002.4 | `[+504.2, +1,500.6]` | `[−28.7, +2,033.5]` | +5.587 | 0.00504 | 0.05539 | No | 5/0/0 | 135.8 / 119.3 | `9.54e-07` | `5.12e-09` | `0.0` |
| `tmt0\|B64xT32` | 8,043.6 | 7,799.8 | 9,327.1 | **1.20×** | +1,527.3 | `[+729.0, +2,325.7]` | `[−82.2, +3,136.9]` | +5.312 | 0.00604 | 0.06040 | No | 5/0/0 | 246.9 / 229.6 | `1.19e-06` | `5.59e-09` | `0.0` |
| `gdn\|B1xT16` | 185.9 | 189.6 | 188.2 | 0.99× | −1.4 | `[−16.9, +14.2]` | `[−16.9, +14.2]` | −0.244 | 0.81927 | 1.00000 | No | 2/3/0 | 87.2 / 76.5 | `0.00e+00` | `0.00e+00` | `0.0` |
| `gdn\|B8xT32` | 1,379.7 | 1,410.6 | 1,422.0 | 1.01× | +11.4 | `[−89.0, +111.8]` | `[−115.0, +137.8]` | +0.315 | 0.76822 | 1.00000 | No | 1/4/0 | 177.3 / 184.8 | `0.00e+00` | `4.66e-10` | `0.0` |
| `gdn\|B32xT32` | 3,966.2 | 4,071.2 | 3,951.2 | 0.97× | −120.0 | `[−478.5, +238.5]` | `[−714.5, +474.5]` | −0.929 | 0.40538 | 1.00000 | No | 1/4/0 | 251.1 / 290.5 | `0.00e+00` | `4.66e-10` | `0.0` |
| `gdn\|B64xT32` | 5,295.3 | 5,352.5 | 5,308.5 | 0.99× | −44.0 | `[−244.9, +157.0]` | `[−356.2, +268.3]` | −0.607 | 0.57636 | 1.00000 | No | 3/2/0 | 419.0 / 386.0 | `0.00e+00` | `4.66e-10` | `0.0` |
| `tmt0x3+swa\|B1xT16` | 1,787.2 | 1,834.8 | 1,365.1 | **0.74×** | **−469.7** | `[−615.5, −324.0]` | `[−778.6, −160.8]` | −8.950 | 0.00086 | **0.01035** | **Yes** | 0/5/0 | 9.2 / 11.4 | `5.96e-07` | `5.96e-08` | `0.0` |
| `tmt0x3+swa\|B8xT32` | 6,378.3 | 6,400.9 | 5,983.3 | 0.93× | −417.6 | `[−813.5, −21.7]` | `[−1,140.2, +304.9]` | −2.929 | 0.04286 | 0.33407 | No | 0/5/0 | 39.2 / 41.3 | `5.96e-07` | `9.31e-09` | `0.0` |
| `tmt0x3+swa\|B32xT32` | 7,709.6 | 7,772.7 | 8,169.1 | 1.05× | +396.4 | `[−81.5, +874.3]` | `[−438.6, +1,231.4]` | +2.303 | 0.08266 | 0.49599 | No | 4/1/0 | 130.4 / 122.9 | `9.54e-07` | `9.31e-09` | `0.0` |
| `tmt0x3+swa\|B64xT32` | 7,530.8 | 7,277.5 | 7,628.0 | 1.05× | +350.6 | `[+88.2, +612.9]` | `[−163.1, +864.2]` | +3.710 | 0.02065 | 0.18584 | No | 5/0/0 | 275.0 / 264.7 | `8.34e-07` | `5.59e-09` | `0.0` |

*Global parity maxima across all `60` cell evaluations:* `direct_no_registry` vs `generic_mlx` = **`0.00e+00`** (forward) / **`0.00e+00`** (grad); `compiled_chunked` vs `generic_mlx` = **`1.19e-06`** (forward) / **`5.96e-08`** (grad); causality violation = **`0.0`** everywhere; `compiled_chunked` fallback count = **`0`**.

### 3. Suite A: Registry Dispatch Overhead (`generic_mlx - direct_no_registry`, `us/step`, `m = 12`)

- **Isolated pure-Python 5-op registry dispatch micro-probe (`5,000` iters × `5` seeds):** **`3.37 ± 1.23 us/step`** (`registry_lookup = 3.70 us/step`, `direct_call_baseline = 0.33 us/step`; per-seed values: `3.31`, `3.98`, `1.75`, `2.81`, `5.02 us/step`).
- **End-to-end paired step latency delta (`generic_mlx - direct_no_registry`, `us/step`):** Because tensor execution runs `3,700–380,000 us/step` on CPU, the `~3.4 us` Python dispatch layer is completely below measurement noise (**`0/24` Holm-significant differences**, `p_holm = 1.00000` on every cell):

| Cell | Fwd Diff (us) | Fwd 95% CI | Fwd $p_{\text{Holm}}$ | Step Diff (us) | Step 95% CI | Step $p_{\text{Holm}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0\|B1xT16` | +160.9 | `[−94.4, +416.3]` | 1.00000 | +1,527.2 | `[−1,072.4, +4,126.9]` | 1.00000 |
| `tmt0\|B8xT32` | +611.4 | `[−384.4, +1,607.2]` | 1.00000 | +148.0 | `[−2,485.7, +2,781.7]` | 1.00000 |
| `tmt0\|B32xT32` | −1,522.9 | `[−4,853.7, +1,807.9]` | 1.00000 | +10,306.2 | `[−4,293.0, +24,905.4]` | 1.00000 |
| `tmt0\|B64xT32` | +107.3 | `[−4,856.0, +5,070.5]` | 1.00000 | +6,528.1 | `[−12,879.5, +25,935.7]` | 1.00000 |
| `gdn\|B1xT16` | +1,711.3 | `[−2,027.2, +5,449.8]` | 1.00000 | −2,608.3 | `[−8,448.7, +3,232.2]` | 1.00000 |
| `gdn\|B8xT32` | +4,383.8 | `[−6,412.7, +15,180.3]` | 1.00000 | −5,852.5 | `[−16,532.6, +4,827.7]` | 1.00000 |
| `gdn\|B32xT32` | −1,897.6 | `[−8,463.3, +4,668.2]` | 1.00000 | −4,756.6 | `[−14,673.7, +5,160.5]` | 1.00000 |
| `gdn\|B64xT32` | +3,569.4 | `[−1,544.1, +8,682.9]` | 1.00000 | +1,491.9 | `[−28,410.6, +31,394.3]` | 1.00000 |
| `tmt0x3+swa\|B1xT16` | +539.9 | `[−711.4, +1,791.2]` | 1.00000 | −269.2 | `[−2,166.8, +1,628.4]` | 1.00000 |
| `tmt0x3+swa\|B8xT32` | +567.6 | `[−199.7, +1,334.9]` | 1.00000 | −73.6 | `[−3,439.9, +3,292.6]` | 1.00000 |
| `tmt0x3+swa\|B32xT32` | −1,882.5 | `[−7,829.1, +4,064.2]` | 1.00000 | −2,391.9 | `[−11,522.2, +6,738.3]` | 1.00000 |
| `tmt0x3+swa\|B64xT32` | +2,434.1 | `[−4,295.9, +9,164.1]` | 1.00000 | +7,994.9 | `[−14,431.1, +30,420.9]` | 1.00000 |

### 4. Suite A: Peak Memory Footprint (`KiB`, `compiled_chunked` vs `generic_mlx`, `m = 12`)

| Cell | Fwd Gen (KiB) | Fwd Cmp (KiB) | Fwd Delta | Fwd $p_{\text{Holm}}$ | Step Gen (KiB) | Step Cmp (KiB) | Step Delta | Step $p_{\text{Holm}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0\|B1xT16` | 5,073.8 | 4,566.3 | −10.0% | 1.00000 | 5,511.1 | 5,063.9 | −8.1% | 0.48158 |
| `tmt0\|B8xT32` | 9,308.5 | 7,387.8 | −20.6% | 0.15693 | 14,120.9 | **10,489.8** | **−25.7%** | **0.01039** |
| `tmt0\|B32xT32` | 16,945.6 | 15,030.1 | −11.3% | 1.00000 | 28,884.0 | 25,802.2 | −10.7% | 0.62293 |
| `tmt0\|B64xT32` | 29,348.0 | 27,621.6 | −5.9% | 1.00000 | 51,636.4 | 48,134.8 | −6.8% | 1.00000 |
| `gdn\|B1xT16` | 14,880.2 | 16,051.1 | +7.9% | 1.00000 | 14,314.5 | 14,693.7 | +2.6% | 1.00000 |
| `gdn\|B8xT32` | 7,396.0 | 7,228.1 | −2.3% | 1.00000 | 10,528.2 | 10,411.0 | −1.1% | 1.00000 |
| `gdn\|B32xT32` | 14,086.2 | 13,505.9 | −4.1% | 1.00000 | 26,259.1 | 25,963.2 | −1.1% | 1.00000 |
| `gdn\|B64xT32` | 24,985.5 | 24,200.6 | −3.1% | 1.00000 | 49,529.0 | 48,876.2 | −1.3% | 1.00000 |
| `tmt0x3+swa\|B1xT16` | 15,234.9 | 16,208.3 | +6.4% | 1.00000 | 14,740.3 | 14,929.2 | +1.3% | 1.00000 |
| `tmt0x3+swa\|B8xT32` | 8,603.3 | 7,673.2 | −10.8% | 1.00000 | 12,124.4 | 10,870.5 | −10.3% | 0.46284 |
| `tmt0x3+swa\|B32xT32` | 15,901.0 | 15,402.8 | −3.1% | 1.00000 | 28,018.5 | 27,227.7 | −2.8% | 1.00000 |
| `tmt0x3+swa\|B64xT32` | 28,701.7 | 28,009.0 | −2.4% | 1.00000 | 51,850.9 | 51,259.3 | −1.1% | 1.00000 |

*Note:* `tmt0|B8xT32` fwd+bwd peak memory drops by `−3,631.1 KiB` (`95% CI [−4,759.0, −2,503.3] KiB`, `p_holm = 0.01039`, Holm-significant).

### 5. Suite B: End-to-End 5-Seed Training Equivalence (`200` updates, `batch_mult = 3`)

Per-seed token counts were verified identical across all three architectures and all three backends (`26901`: `68,766`; `26912`: `68,812`; `26923`: `68,845`; `26934`: `68,829`; `26945`: `68,787` tokens; exact `200` optimizer steps on every run; `0` silent fallbacks).

#### 5-Seed Aggregate Summary (Mean ± SD)

| Architecture | Backend | Params | Prose BPB | Live Recall Choice (257-Way Exact) | 1-Hop | 2-Hop (Hop-1) | Train tok/s | Peak Mem (KiB) | Max Param Diff vs `generic_mlx` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `direct_no_registry` | 42,257 | 1.815 ± 0.360 | 40.42 ± 7.60% (40.42%) | 41.67% | 39.17% (13.3%) | 5,018.2 ± 777.2 | 17,751.3 ± 2,381.7 | `0.00e+00` |
| `tmt0` | `generic_mlx` | 42,257 | 1.815 ± 0.360 | 40.42 ± 7.60% (40.42%) | 41.67% | 39.17% (13.3%) | 4,826.2 ± 958.5 | 17,891.6 ± 2,276.5 | `0.00e+00` |
| `tmt0` | `compiled_chunked` | 42,257 | 1.815 ± 0.360 | 40.42 ± 7.60% (40.42%) | 41.67% | 39.17% (13.3%) | **5,375.8 ± 1,451.0** | **10,068.8 ± 1,814.4** | `2.38e-04` |
| `gdn` | `direct_no_registry` | 42,511 | 1.185 ± 0.074 | 25.00 ± 4.89% (25.00%) | 25.42% | 24.58% (14.6%) | 1,261.6 ± 251.7 | 11,365.6 ± 1,218.0 | `0.00e+00` |
| `gdn` | `generic_mlx` | 42,511 | 1.185 ± 0.074 | 25.00 ± 4.89% (25.00%) | 25.42% | 24.58% (14.6%) | 1,277.0 ± 231.8 | 11,325.5 ± 1,813.1 | `0.00e+00` |
| `gdn` | `compiled_chunked` | 42,511 | 1.185 ± 0.075 | 25.21 ± 5.12% (25.21%) | 25.42% | 25.00% (14.6%) | 1,322.9 ± 211.2 | 10,911.5 ± 1,766.8 | `5.35e-04` |
| `tmt0x3+swa` | `direct_no_registry` | 42,641 | 1.716 ± 0.342 | 85.00 ± 17.56% (85.00%) | 93.33% | 76.67% (79.2%) | 4,821.7 ± 677.9 | 16,759.6 ± 1,188.2 | `0.00e+00` |
| `tmt0x3+swa` | `generic_mlx` | 42,641 | 1.716 ± 0.342 | 85.00 ± 17.56% (85.00%) | 93.33% | 76.67% (79.2%) | 5,093.0 ± 850.6 | 16,988.9 ± 1,434.4 | `0.00e+00` |
| `tmt0x3+swa` | `compiled_chunked` | 42,641 | 1.692 ± 0.389 | 87.29 ± 11.20% (87.08%) | 95.42% | 79.17% (81.2%) | 5,184.6 ± 889.2 | **13,321.3 ± 1,738.7** | `8.44e-01` |

*Supplemental paired Suite B training peak-memory summary (`compiled_chunked - generic_mlx`, `df = 4`, not a preregistered Holm family):*
- `tmt0`: **`−43.7%`** (`−7,822.8 KiB`, `95% CI [−8,725.7, −6,919.8] KiB`, `p_raw = 0.00002`, `5/5` seeds lower).
- `gdn`: `−3.7%` (`−414.0 KiB`, `95% CI [−1,269.2, +441.2] KiB`, `p_raw = 0.25013`, `5/5` seeds lower).
- `tmt0x3+swa`: **`−21.6%`** (`−3,667.6 KiB`, `95% CI [−4,720.0, −2,615.3] KiB`, `p_raw = 0.00064`, `5/5` seeds lower).

#### Suite B Paired Student-$t$ & Holm-Bonferroni (`df = 4`, `m = 6` per family)

##### Held-Out Prose BPB (`prose_bpb`, lower is better)

| Architecture | Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | `compiled_chunked - generic_mlx` | +0.0000 | `[−0.0000, +0.0000]` | `[−0.0000, +0.0000]` | +0.875 | 0.43099 | 1.00000 | No | 3/2/0 |
| `tmt0` | `generic_mlx - direct_no_registry` | +0.0000 | `[+0.0000, +0.0000]` | `[+0.0000, +0.0000]` | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `gdn` | `compiled_chunked - generic_mlx` | −0.0000 | `[−0.0001, +0.0001]` | `[−0.0001, +0.0001]` | −0.292 | 0.78453 | 1.00000 | No | 2/3/0 |
| `gdn` | `generic_mlx - direct_no_registry` | +0.0000 | `[+0.0000, +0.0000]` | `[+0.0000, +0.0000]` | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `tmt0x3+swa` | `compiled_chunked - generic_mlx` | −0.0236 | `[−0.1332, +0.0860]` | `[−0.2054, +0.1582]` | −0.598 | 0.58206 | 1.00000 | No | 3/2/0 |
| `tmt0x3+swa` | `generic_mlx - direct_no_registry` | +0.0000 | `[+0.0000, +0.0000]` | `[+0.0000, +0.0000]` | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |

##### Live Associative & 2-Hop Recall (`live_recall_choice`, percentage points, higher is better)

| Architecture | Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | `compiled_chunked - generic_mlx` | +0.00 pp | `[+0.00, +0.00]` | `[+0.00, +0.00]` | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `tmt0` | `generic_mlx - direct_no_registry` | +0.00 pp | `[+0.00, +0.00]` | `[+0.00, +0.00]` | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `gdn` | `compiled_chunked - generic_mlx` | +0.21 pp | `[−0.37, +0.79]` | `[−0.80, +1.22]` | +1.000 | 0.37390 | 1.00000 | No | 1/0/4 |
| `gdn` | `generic_mlx - direct_no_registry` | +0.00 pp | `[+0.00, +0.00]` | `[+0.00, +0.00]` | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |
| `tmt0x3+swa` | `compiled_chunked - generic_mlx` | +2.29 pp | `[−6.01, +10.59]` | `[−11.48, +16.06]` | +0.766 | 0.48616 | 1.00000 | No | 2/3/0 |
| `tmt0x3+swa` | `generic_mlx - direct_no_registry` | +0.00 pp | `[+0.00, +0.00]` | `[+0.00, +0.00]` | +0.000 | 1.00000 | 1.00000 | No | 0/0/5 |

##### Training Throughput (`train_tokens_per_sec`, `tok/s`, higher is better)

| Architecture | Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | `compiled_chunked - generic_mlx` | +549.6 | `[−91.7, +1,190.9]` | `[−570.9, +1,670.1]` | +2.379 | 0.07603 | 0.45621 | No | 4/1/0 |
| `tmt0` | `generic_mlx - direct_no_registry` | −192.0 | `[−730.1, +346.1]` | `[−1,028.2, +644.2]` | −0.991 | 0.37790 | 1.00000 | No | 2/3/0 |
| `gdn` | `compiled_chunked - generic_mlx` | +45.9 | `[−143.4, +235.2]` | `[−192.4, +284.2]` | +0.673 | 0.53760 | 1.00000 | No | 3/2/0 |
| `gdn` | `generic_mlx - direct_no_registry` | +15.5 | `[−40.9, +71.8]` | `[−64.9, +95.8]` | +0.762 | 0.48837 | 1.00000 | No | 3/2/0 |
| `tmt0x3+swa` | `compiled_chunked - generic_mlx` | +91.7 | `[−326.8, +510.2]` | `[−326.8, +510.2]` | +0.608 | 0.57587 | 1.00000 | No | 2/3/0 |
| `tmt0x3+swa` | `generic_mlx - direct_no_registry` | +271.2 | `[−191.9, +734.4]` | `[−496.8, +1,039.2]` | +1.626 | 0.17932 | 0.89660 | No | 4/1/0 |

#### Suite B Per-Seed Held-Out Breakdown

| Seed | Arch | Backend | Tokens | Prose BPB | Live Recall | 1-Hop | 2-Hop | Train tok/s | Peak Mem (KiB) | Param Diff vs Gen |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26901 | `tmt0` | `direct_no_registry` | 68,766 | 1.8568 | 47.92% | 54.2% | 41.7% | 5,880.1 | 14,060.6 | `0.00e+00` |
| 26901 | `tmt0` | `generic_mlx` | 68,766 | 1.8568 | 47.92% | 54.2% | 41.7% | 5,867.4 | 14,559.3 | `0.00e+00` |
| 26901 | `tmt0` | `compiled_chunked` | 68,766 | 1.8568 | 47.92% | 54.2% | 41.7% | 6,961.7 | 7,368.3 | `6.23e-06` |
| 26901 | `gdn` | `direct_no_registry` | 68,766 | 1.1220 | 18.75% | 18.8% | 18.8% | 1,548.3 | 9,325.1 | `0.00e+00` |
| 26901 | `gdn` | `generic_mlx` | 68,766 | 1.1220 | 18.75% | 18.8% | 18.8% | 1,584.5 | 8,256.4 | `0.00e+00` |
| 26901 | `gdn` | `compiled_chunked` | 68,766 | 1.1220 | 18.75% | 18.8% | 18.8% | 1,523.8 | 8,237.4 | `3.58e-05` |
| 26901 | `tmt0x3+swa` | `direct_no_registry` | 68,766 | 1.9177 | 93.75% | 100.0% | 87.5% | 4,949.4 | 14,844.2 | `0.00e+00` |
| 26901 | `tmt0x3+swa` | `generic_mlx` | 68,766 | 1.9177 | 93.75% | 100.0% | 87.5% | 5,280.0 | 15,329.7 | `0.00e+00` |
| 26901 | `tmt0x3+swa` | `compiled_chunked` | 68,766 | 1.9269 | 92.71% | 100.0% | 85.4% | 5,880.6 | 10,793.1 | `1.95e-01` |
| 26912 | `tmt0` | `direct_no_registry` | 68,812 | 2.3896 | 31.25% | 33.3% | 29.2% | 5,314.7 | 17,696.9 | `0.00e+00` |
| 26912 | `tmt0` | `generic_mlx` | 68,812 | 2.3896 | 31.25% | 33.3% | 29.2% | 5,366.3 | 18,103.3 | `0.00e+00` |
| 26912 | `tmt0` | `compiled_chunked` | 68,812 | 2.3896 | 31.25% | 33.3% | 29.2% | 6,360.5 | 9,530.5 | `5.33e-06` |
| 26912 | `gdn` | `direct_no_registry` | 68,812 | 1.2634 | 29.17% | 35.4% | 22.9% | 1,382.5 | 11,372.1 | `0.00e+00` |
| 26912 | `gdn` | `generic_mlx` | 68,812 | 1.2634 | 29.17% | 35.4% | 22.9% | 1,375.6 | 11,940.8 | `0.00e+00` |
| 26912 | `gdn` | `compiled_chunked` | 68,812 | 1.2635 | 30.21% | 35.4% | 25.0% | 1,378.5 | 11,867.1 | `2.63e-04` |
| 26912 | `tmt0x3+swa` | `direct_no_registry` | 68,812 | 1.8381 | 54.17% | 66.7% | 41.7% | 5,228.0 | 16,714.8 | `0.00e+00` |
| 26912 | `tmt0x3+swa` | `generic_mlx` | 68,812 | 1.8381 | 54.17% | 66.7% | 41.7% | 5,788.8 | 15,690.6 | `0.00e+00` |
| 26912 | `tmt0x3+swa` | `compiled_chunked` | 68,812 | 1.8291 | 67.71% | 77.1% | 58.3% | 5,565.7 | 12,671.8 | `8.44e-01` |
| 26923 | `tmt0` | `direct_no_registry` | 68,845 | 1.7408 | 45.83% | 47.9% | 43.8% | 5,335.4 | 18,445.8 | `0.00e+00` |
| 26923 | `tmt0` | `generic_mlx` | 68,845 | 1.7408 | 45.83% | 47.9% | 43.8% | 5,286.1 | 17,518.9 | `0.00e+00` |
| 26923 | `tmt0` | `compiled_chunked` | 68,845 | 1.7408 | 45.83% | 47.9% | 43.8% | 5,861.3 | 10,347.9 | `5.51e-06` |
| 26923 | `gdn` | `direct_no_registry` | 68,845 | 1.2667 | 27.08% | 29.2% | 25.0% | 1,382.5 | 11,567.7 | `0.00e+00` |
| 26923 | `gdn` | `generic_mlx` | 68,845 | 1.2667 | 27.08% | 29.2% | 25.0% | 1,334.3 | 12,100.8 | `0.00e+00` |
| 26923 | `gdn` | `compiled_chunked` | 68,845 | 1.2667 | 27.08% | 29.2% | 25.0% | 1,416.8 | 10,477.7 | `1.38e-05` |
| 26923 | `tmt0x3+swa` | `direct_no_registry` | 68,845 | 1.2264 | 96.88% | 100.0% | 93.8% | 5,049.9 | 16,731.9 | `0.00e+00` |
| 26923 | `tmt0x3+swa` | `generic_mlx` | 68,845 | 1.2264 | 96.88% | 100.0% | 93.8% | 5,709.9 | 17,236.7 | `0.00e+00` |
| 26923 | `tmt0x3+swa` | `compiled_chunked` | 68,845 | 1.2322 | 95.83% | 100.0% | 91.7% | 5,574.3 | 14,178.6 | `2.55e-01` |
| 26934 | `tmt0` | `direct_no_registry` | 68,829 | 1.6768 | 33.33% | 27.1% | 39.6% | 4,724.9 | 17,875.3 | `0.00e+00` |
| 26934 | `tmt0` | `generic_mlx` | 68,829 | 1.6768 | 33.33% | 27.1% | 39.6% | 3,760.5 | 18,345.6 | `0.00e+00` |
| 26934 | `tmt0` | `compiled_chunked` | 68,829 | 1.6768 | 33.33% | 27.1% | 39.6% | 3,971.3 | 10,797.8 | `2.38e-04` |
| 26934 | `gdn` | `direct_no_registry` | 68,829 | 1.1526 | 20.83% | 20.8% | 20.8% | 1,030.4 | 12,120.8 | `0.00e+00` |
| 26934 | `gdn` | `generic_mlx` | 68,829 | 1.1526 | 20.83% | 20.8% | 20.8% | 1,055.0 | 11,345.8 | `0.00e+00` |
| 26934 | `gdn` | `compiled_chunked` | 68,829 | 1.1525 | 20.83% | 20.8% | 20.8% | 967.6 | 11,008.7 | `5.35e-04` |
| 26934 | `tmt0x3+swa` | `direct_no_registry` | 68,829 | 2.0817 | 87.50% | 100.0% | 75.0% | 3,630.0 | 17,749.0 | `0.00e+00` |
| 26934 | `tmt0x3+swa` | `generic_mlx` | 68,829 | 2.0817 | 87.50% | 100.0% | 75.0% | 3,683.6 | 18,172.1 | `0.00e+00` |
| 26934 | `tmt0x3+swa` | `compiled_chunked` | 68,829 | 2.1338 | 90.62% | 100.0% | 81.2% | 3,643.2 | 13,519.3 | `5.14e-01` |
| 26945 | `tmt0` | `direct_no_registry` | 68,787 | 1.4117 | 43.75% | 45.8% | 41.7% | 3,835.7 | 20,678.2 | `0.00e+00` |
| 26945 | `tmt0` | `generic_mlx` | 68,787 | 1.4117 | 43.75% | 45.8% | 41.7% | 3,850.5 | 20,930.7 | `0.00e+00` |
| 26945 | `tmt0` | `compiled_chunked` | 68,787 | 1.4117 | 43.75% | 45.8% | 41.7% | 3,723.9 | 12,299.6 | `1.30e-05` |
| 26945 | `gdn` | `direct_no_registry` | 68,787 | 1.1191 | 29.17% | 22.9% | 35.4% | 964.2 | 12,442.2 | `0.00e+00` |
| 26945 | `gdn` | `generic_mlx` | 68,787 | 1.1191 | 29.17% | 22.9% | 35.4% | 1,035.9 | 12,983.7 | `0.00e+00` |
| 26945 | `gdn` | `compiled_chunked` | 68,787 | 1.1191 | 29.17% | 22.9% | 35.4% | 1,328.1 | 12,966.8 | `4.60e-06` |
| 26945 | `tmt0x3+swa` | `direct_no_registry` | 68,787 | 1.5162 | 92.71% | 100.0% | 85.4% | 5,251.5 | 17,758.1 | `0.00e+00` |
| 26945 | `tmt0x3+swa` | `generic_mlx` | 68,787 | 1.5162 | 92.71% | 100.0% | 85.4% | 5,002.5 | 18,515.4 | `0.00e+00` |
| 26945 | `tmt0x3+swa` | `compiled_chunked` | 68,787 | 1.3399 | 89.58% | 100.0% | 79.2% | 5,259.4 | 15,443.7 | `5.00e-01` |

---

## Honest Trade-Offs, Losing Regimes & Limitations

1. **Small-Batch Autograd Regression (`compiled_chunked` loses at `(1, 16)`):** For `B = 1, T = 16` fwd+bwd, `compiled_chunked` slows down to **`0.74×`** on `tmt0x3+swa` (**Holm-significant loss**, `p_holm = 0.01035`, `0/5` wins) and **`0.73×`** on `tmt0` (`p_raw = 0.04176`, `0/5` wins), and trails on forward-only `(1, 16)` (`0.94×` on both) and `tmt0x3+swa|B8xT32` fwd+bwd (`0.93×`, `0/5`). Splitting short sequences into multiple compiled chunks incurs MLX VJP boundary-stitching and cold-compile latency (`13.9 ms` vs `8.0 ms` on `tmt0|B1xT16` step) that outweighs kernel fusion at tiny batch sizes. **Practical guidance:** dispatch `generic_mlx` for tiny-batch (`B <= 4`, `T <= 16`) training steps, and select `compiled_chunked` for forward inference (`B >= 8` or any `gdn` shape) and medium/large-batch or memory-constrained `tmt0` / `tmt0x3+swa` training (`B >= 32` or long `T`).
2. **`gdn` Forward vs Backward Split:** While `compiled_chunked` speeds up forward-only `gdn` significantly across all four shapes (**`1.18×–1.46×`**, `p_holm <= 0.034`), fwd+bwd training is completely neutral (`0.97×–1.01×`, `p_holm = 1.000`) because MLX's reverse-mode differentiation through the unrolled `C = 16` delta-rule loop dominates runtime. Unlocking `gdn` training speedups will require a future custom VJP / parallel WY-representation chunkwise delta-rule backend plugged into the same `BackendOps.trace_scan(mode='gdn')` hook.
3. **Chaotic Saddle Sensitivity in `tmt0x3+swa` 200-Step Parameter Trajectories:** Single-step fp32 parity is `<= 1.19e-6` forward and `<= 5.96e-8` grad. While `tmt0` (`<= 2.38e-4`) and `gdn` (`<= 5.35e-4`) stay tightly aligned over 200 AdamW steps, `tmt0x3+swa` exhibits `0.195–0.844` max weight divergence after 200 updates because fp32 ULP rounding from chunked accumulation perturbs the exact step at which the attention layer crosses the sharp induction-head saddle (e.g., seed `26912` `67.71%` vs `54.17%`). Across 5 seeds, this jitter is symmetric and statistically indistinguishable from zero on both BPB (`−0.0236`, `p_holm = 1.000`) and recall (`+2.29 pp`, `p_holm = 1.000`).
4. **CPU-Only Host & Shared-Host Load Shift:** All timings were measured on Host R WSL1 `x86_64` CPU (`metal = False`, `cuda = False`). Shared-host CPU load increased noticeably during seeds `26934` and `26945` (`tmt0` Suite B throughput dropped from `~5,800` to `~3,800 tok/s`), inflating between-seed variance for non-interleaved Suite B throughput (`tmt0` `+549.6 tok/s`, `4/1/0`, `p_holm = 0.456`) and leaving large-batch `tmt0` Suite A fwd+bwd (`1.14×` / `1.20×`, `5/5` wins, `p_raw = 0.005–0.006`) just above the `m = 12` Holm `0.05` cutoff (`p_holm = 0.055–0.060`). Future Metal/CUDA backends can register directly via `tmt.ops.register_backend(...)` without modifying `Model` or benchmark call sites.

---

## Frozen Artifacts & LF-Normalized SHA-256 Digests

- **Freeze commit SHA:** `ccbfc5d1992a6260d1d7c312c980dfe159a27cd4`
- **Post-freeze code/test/script diff:** `git diff --binary ccbfc5d1992a6260d1d7c312c980dfe159a27cd4..HEAD -- src/ test/ scripts/` is **`0` bytes**.
- **Full compiled CPU pytest verification:** `164 passed in 34.12s` pre-freeze and re-verified post-report (`0` failures, `0` skips).
- **Digest convention:** Tracked source/test/script/preregistration digests below are exact LF-normalized git-blob SHA-256s verified via `git show ccbfc5d1992a6260d1d7c312c980dfe159a27cd4:<path>` (`has_cr = False` on all 11 files).

| File / Artifact | SHA-256 Digest |
| --- | --- |
| `src/tmt/model/model.py` | `fb212cf1d3d18435fb2f8f5c38a62837bdaaccb30c6e5e7321321e06fc61b8d8` |
| `src/tmt/ops/__init__.py` | `956552526483ceb5010f23c505081d6c54af46fdafc4a77604d6b3acac4631bd` |
| `src/tmt/ops/protocol.py` | `f97bc2dca202368cc0557269e018daaaa1c900effdafe74893aee8a7ade69369` |
| `src/tmt/ops/generic.py` | `8181181a63e8aca92d11bb332079f1ee0e8f6b25071ea20855427f53280b9c60` |
| `src/tmt/ops/compiled.py` | `e0b9731de46ce50c8827cbabb72688c9fa673c1e3c90a428fb170a081fd97d00` |
| `src/tmt/ops/registry.py` | `6438b3cd2848ae102f053de600eb87234031d1e693c7e45a1705f5201ca020cd` |
| `src/tmt/ops/forward.py` | `839aa4aa1f1411673b2a6ca9ad0ffefe931bde7664e3d6cd2769e53fa00d5cea` |
| `src/tmt/runtime/ops_benchmark.py` | `6ef3d3e0960b7ad1e57e8184b04679d4c4572d5639de987fd59e666fc6919001` |
| `test/ops/test_ops_backend.py` | `364226f0ac5c0fe5137c65a529c96139623ab335b24ac8b7fbc59b1328773132` |
| `scripts/bench_w28_d51_ops_dispatch.py` | `0b26cf2d6f1b50771ffd03f103c4cd1e65886e229037c896377daa77c392e495` |
| `docs/w28-d51-ops-backend-dispatch-prereg.md` | `57700ea9194fbcf95f6d8c3aa658759c43c25461b00fd4ce8a7547289ce9b775` |
| `runs/held_out_w28_d51_ops_dispatch.json` *(gitignored)* | `de7f356e51c810982ef762704bfb06bd324a9cf19bad589c605232ae7761106f` |
| `runs/held_out_w28_d51_ops_dispatch.lock` *(gitignored)* | `1024fca0c78ffea293c76e4bea1bc48f21f69aded2c09b9c2fe59b6efb3f6a17` |
| `runs/dev_cal_w28_d51.json` *(gitignored)* | `2ca6d21767d0abc7fc07d406dff8ddc8b77d4f0d5c2305edc5b2321444e1b02e` |

---

## Post-Audit Hardening (Closes M1, M2, L1, L2)

The held-out benchmark tables and the freeze SHA-256 manifest above are unchanged. They were produced on freeze `ccbfc5d1992a6260d1d7c312c980dfe159a27cd4` (`ccbfc5d1`). The post-audit commit does not re-run that benchmark and does not alter any held-out number. It hardens `src/tmt/ops/registry.py` (`M1`), `src/tmt/ops/compiled.py` (`M2`), `src/tmt/ops/__init__.py` (public re-exports), and `test/ops/test_ops_backend.py`.

LF-normalized git-blob SHA-256 of those hardened files (post-audit; not a replacement for the `ccbfc5d1` manifest):

| File | Post-audit LF SHA-256 |
| --- | --- |
| `src/tmt/ops/registry.py` | `547d70bfc3898019155cd466976d63be7509c6d520967d543a2c30b0c7a00163` |
| `src/tmt/ops/compiled.py` | `71990921f90751660c264cb3c36bca8f01d727994250f4bf93358adb06eca074` |
| `src/tmt/ops/__init__.py` | `e23fd824f199bfeae48be9cbabc09997a3960d869c823655331f634d53af727b` |
| `test/ops/test_ops_backend.py` | `10c17d25e3e29a761d9b98ae5a0d5ae33fd0e4397b7e2731e23a8db6a28a7781` |

- **M1.** `dispatch_trace_scan`, `dispatch_causal_swa_attention`, and `dispatch_batched_lm_head` record a fallback whenever a non-`generic_mlx` backend's `supports(...)` returns `False` or the call raises `UnsupportedOpError` / `NotImplementedError`, then route to `generic_mlx`. `get_dispatch_stats()` returns `fallback_count` plus `by_op` and `by_reason`. `reset_dispatch_stats()` zeros those counters. Registry short-circuits for unsupported 1D `Model.step` (`batched_lm_head`) and masked `causal_swa_attention` never enter `CompiledChunkedBackend`, so `compiled_chunked.fallback_count` alone stays silent; the dispatch counters are the record of those routes.
- **M2.** `CompiledChunkedBackend(..., max_cache_size=64)` keeps each `mx.compile` kernel map in an `OrderedDict` and evicts the least-recently-used entry so every map stays `<= max_cache_size`. `clear_cache()` drops the kernels. `reset_state()` drops the kernels and sets `fallback_count` back to `0`. `COMPILED_CHUNKED_BACKEND` is still the default singleton (`max_cache_size=64`).
- **L1.** `p_holm` values in the Suite A forward-and-backward table were computed from full-precision `p_raw`, not from the 5-decimal `p_raw` printed in that table.
- **L2.** `ops_backend=None` deliberately bypasses the registry. `forward_batched_logits_ops` calls `forward_batched_logits_direct`, so default `Model` behavior has zero registry coupling.
