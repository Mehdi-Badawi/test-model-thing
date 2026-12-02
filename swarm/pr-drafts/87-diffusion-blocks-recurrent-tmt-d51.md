> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/diffusion-blocks-recurrent-tmt` *(VPS local branch pending push/sync — Partner Discussion **`D#51`** `koda-dernet`, `jrz97619761`, `reyvvon`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `7bad91330e0f9698e570b0b21507462d551b9ceb` *(strict docs-only diff in `docs/diffusion-blocks-recurrent-tmt.md` over replacement code/test freeze `c9d626b07e252d4addc594d4d45f4849df810140`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`PASS (ACCEPT)`, `VPS-AUDIT-CLAUDE-DIFFUSION-BLOCKS-D51`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `1` doc Low**, **`287 passed, 0 failed, 0 skipped in 195.00s (0:03:14)`** VPS CPU; independent stdlib recomputation of all `240` runs & `60` paired Holm contrasts to `<=1.3e-14`, replacement seed derivation, `0` cross-stage gradient leakage, and `8/8` SHA-256 digests on disk)

# PR Title: Benchmark decoupled DiffusionBlocks vs end-to-end backprop across non-transformer TMT stacks (`docs/diffusion-blocks-recurrent-tmt.md`, D#51)

## Summary & Held-Out (`240` Runs, `60` Paired Contrasts) VPS CPU Results
- **Partner Question (`D#51`):** Tests `jrz97619761`'s question on whether decoupled `SakanaAI/DiffusionBlocks` (`mx.stop_gradient` between blocks across residual and shared encoder streams) works on non-transformer architectures (`tmt0`, `tmt1`, `gdn`, `cms`; `K=2, 3`; exact `69,540` trainable parameters verified across stacks).
- **Single-Peer Decoupled Blocks vs E2E & Greedy Local-CE (`n=5` Replacement Held-Out Cohort):**
  - On descriptive sample means, DiffusionBlocks achieved lower BPB than E2E on **`7/8`** (`architecture x K`) configurations and lower BPB than same-`K` Greedy Local-CE on **`7/8`** configurations.
  - Across all **`24`** single-peer paired contrasts, **none reached Holm-adjusted significance (`min Holm p = 0.116`)**, leaving single-peer superiority statistically unresolved at `n=5` (with Wave 24 `n=10` continuation `feat/diffusion-blocks-high-power-d51` running to resolve power).
- **Throughput, Memory & `2`-Peer DiLoCo (`fp32` vs `int8`):**
  - Throughput penalty: **`39.4–51.2%`** slower than E2E (measured with four workers sharing the VPS, disclosed in doc).
  - Peak `K=3` memory savings vs E2E: **`1.5–5.4%`** process RSS reduction and **`3.0–15.1%`** MLX allocator peak reduction.
  - `2`-peer `int8` DiLoCo reduced pseudo-gradient payload **`3.98–3.99x`** vs `fp32`; **`11/12`** `int8 − fp32` paired intervals spanned `0` (largest change `0.0490 BPB`), with `TMT1 K=2 int8` at **`+0.0047 BPB [+0.0035, +0.0060]`** (Holm `p = 0.0286`). Multi-peer `2`-peer lagged single-peer by **`0.7240–1.6903 BPB`** (`GDN K=2` Holm `p = 0.0092` `fp32`, `p = 0.00288` `int8`).

## Independent Audit Verification & Low Note (`0` Crit / `0` High / `0` Med / `1` Low)
- **Independent Recompute (`VPS-AUDIT-CLAUDE-DIFFUSION-BLOCKS-D51`):** Closed-form Student-t CDF cross-checked by Simpson integration reproduced all `240` unique rows (`69,540` params each) and all `60` contrasts to **`<= 1.3e-14`**, verified replacement held-out seed non-overlap against dev/`1001..1045`, confirmed zero cross-stage gradient leakage via `mx.stop_gradient`, and matched all `8/8` SHA-256 digests in `runs/wave23/verification.json`.
- **Single Low Doc Note:** The verdict paragraph notes pointwise zero-exclusion for `TMT1 K=3 vs E2E` and `CMS K=2 vs same-K Local-CE` while omitting the layerwise (`K=6`) comparator where `7/8` pointwise intervals also exclude `0` favoring DiffusionBlocks (all already reported in the table; `min Holm p = 0.116`). Doc also discloses post-launch Holm addition and unavailable Grok/Hydrogen review.

## Diff Scope & Hygiene
- **Post-Freeze Diff (`c9d626b..7bad913`):** Touches ONLY `docs/diffusion-blocks-recurrent-tmt.md` (`0`-byte `src/ test/` diff).
- **Full Pytest Suite (VPS CPU):** **`287 passed, 0 failed, 0 skipped in 195.00s (0:03:14)`**, clean working tree, zero tracked `runs/`, zero PII/local paths, noreply commit identity verified.
