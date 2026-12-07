> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w87-i36-i61-parallel-scan-iso-flops-bench` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `50ac4dcca0e41e67f120fb859d1ce796d50f7f1b` *(1-file report-only child directly over immutable 5-file freeze `e452002175ae3bd3cbfa9f8b8c1884a89ffb39ad`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions on `e58ef9e9` and `66` distinct low-64 stream IDs / `33` distinct folded MLX keys across dev `8908001,8908012,8908023` & held-out `10029001..10029078`)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`):**
>   `[VPS-W87-CODEX-I36-I61-PARALLEL-SCAN-ISO-FLOPS-BENCH: Wave 87 I#36 x I#61 Chunkwise Parallel Scan vs Sequential Diagonal Recurrence Exactness, Matmul-Calibrated Speed & Iso-Pass vs Iso-MACs/Wall-Time Learning Curves (n=8, 10029001..10029078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:87865c01-3052-432c-9339-2a04dc014977)`
> - **Independent Cross-Family Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-07T13:15:41Z`):**
>   `[VPS-AUDIT-CLAUDE-W87: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 87 I#36 x I#61 Parallel Scan & Iso-FLOPs Bench (50ac4dc, freeze e452002, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:f214b2bd-7159-4bfd-8cbd-2f8785c4a334)`
> - **Audit Verdict:** **`APPROVED` (`9/10` — `0 Blocker / 0 Major / 1 Minor / 3 Info`, `4,777 passed, 0 failed, 0 skipped` in `1,181.63 s` — PR Draft `#188` UNBLOCKED)**

# PR Title: `I#36 × I#61`: Chunkwise Blelloch Parallel Scan vs Sequential Diagonal Recurrence Exactness, Matmul-Calibrated Speed & Iso-Pass vs Iso-MACs / Wall-Time Learning Curves (`n = 8`)

## 1. Summary & Held-Out Results (`10029001..10029078`, `n = 8`, `df = 7`, `36.95 s <= 2,400 s`)

Translating `willowwf`'s `I#36` parallel-scan proposal and `willowwf` + `opfromthestart`'s `I#61` matmul-calibrated speed and FLOPs/wall-time benchmarking proposals onto TMT's MLX CPU stack (`8` held-out seeds `10029001..10029078`, `32` held-out training/benchmark cells in `36.95 s` vs `45.13 s` dev projection, following dev calibration `8908001,8908012,8908023` with max dev FP32 discrepancy `4.77e-07`, worst TMT0 curve gap `7.83e-07` BPB, and `min gain >= 0.903` BPB):

### A. Chunkwise Blelloch Parallel Scan Exactness (Max Abs Discrepancy vs Sequential Reference, `8` Held-Out Seeds)

| Chunk | Raw states | Raw final | LM logits | LM final | Parameter gradients |
|---:|---:|---:|---:|---:|---:|
| `16` | `2.38e-07` | `5.96e-08` | `1.19e-07` | `2.98e-08` | `9.31e-10` |
| `32` | `2.38e-07` | `5.96e-08` | `1.19e-07` | `2.98e-08` | `9.31e-10` |
| `64` | `2.38e-07` | `5.96e-08` | `1.19e-07` | `2.98e-08` | `9.31e-10` |

All held-out discrepancies sit more than two orders of magnitude below the preregistered `1e-4` ceiling (and match FP32 ULP quantization: `2^-22 = 2.38e-07`, `2^-30 = 9.31e-10`). Worst held-out sequential-vs-scan BPB curve gap on TMT0 is `8.0e-07` BPB.

### B. Interleaved Matmul-Calibrated Inference Throughput (Median of Seed Medians `[Q1, Q3]`)

| Chunk | Arm | Bytes/s | Tokens/s | Tokens per reference loop |
|---:|---|---:|---:|---:|
| `16` | `tmt0_seq` | `48,911.8 [43,587.5, 50,579.9]` | `35,271.6 [31,432.1, 36,474.5]` | `866.5 [823.1, 985.4]` |
| `16` | `tmt0_pscan` | `84,181.5 [75,262.8, 89,421.7]` | `60,294.9 [54,274.0, 64,484.4]` | `1,461.0 [1,382.7, 1,571.2]` |
| `32` | `tmt0_seq` | `48,173.4 [45,404.8, 53,111.2]` | `34,540.2 [32,786.8, 38,193.3]` | `961.8 [832.3, 1,068.9]` |
| `32` | `tmt0_pscan` | `72,369.7 [67,891.2, 80,770.7]` | `52,187.8 [48,958.1, 58,327.2]` | `1,460.9 [1,313.3, 1,710.8]` |
| `64` | `tmt0_seq` | `50,166.6 [46,306.5, 54,492.0]` | `35,858.7 [33,160.5, 39,240.5]` | `937.2 [845.9, 1,028.3]` |
| `64` | `tmt0_pscan` | `79,855.4 [74,534.2, 89,446.6]` | `56,402.7 [53,545.9, 63,281.4]` | `1,525.6 [1,412.2, 1,641.7]` |

Chunk-32 matmul-calibrated geometric mean speedup of `tmt0_pscan` over `tmt0_seq` is **`1.631x`** (`tmt0_log_speed` effect `+0.489487`, `t = 14.57`, raw `p = 8.566e-07`, Holm `p = 8.566e-06`). Note host-specific execution details disclosed by both report and audit: timings reflect Linux CPU `srv1910071` under lazy MLX evaluation and concurrent `VPS-W85` execution.

### C. Four-Architecture Iso-Pass vs Iso-MACs & Wall-Time Learning Curves (Means Over `8` Paired Seeds)

| Arm | Stored / active params | Iso-pass BPB | Iso-MAC BPB | Iso-MAC updates / 48 | Iso-MAC GMAC | Mean cell wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `tmt0_seq` | `37,289` | `3.65075` | `3.65075` | `48` | `0.79479` | `1.546` |
| `tmt0_pscan` | `37,289` | `3.65075` | `3.65075` | `48` | `0.79479` | `1.134` |
| `mamba_diag_pscan` | `35,841` | `4.38289` | `4.24458` | `46` | `0.78852` | `1.245` |
| `gdn_gated` | `40,545` | `4.58606` | `3.87460` | `34` | `0.79339` | `3.786` |

Analytical MAC accounting verified (`64,680` / `64,680` / `66,960` / `91,152` per target, `794,787,840` MACs ceiling): switching `gdn_gated` from iso-pass (`48` updates) to iso-MAC (`34` updates) changed BPB by `-0.711459` (`t = -9.5111`, Holm `p = 0.00026768`), removing the fixed-pass significance against `tmt0_pscan` (`+0.935316` at iso-pass Holm `p = 0.0011721` vs `+0.223857` at iso-MAC Holm `p = 0.11541`), directly demonstrating `opfromthestart`'s `I#61` thesis that compute-normalized evaluation materially changes cross-architecture conclusions.

**Empirical Wall-Time Curve (Descriptive Seed-Level Linear Interpolation at Common Absolute Update Time):**

| Update time (s) | `tmt0_seq` | `tmt0_pscan` | `mamba_diag_pscan` | `gdn_gated` |
|---:|---:|---:|---:|---:|
| `0.000000` | `6.20565` | `6.20565` | `6.21198` | `6.21374` |
| `0.199873` | `4.75588` | `3.93575` | `4.23215` | `5.78769` |
| `0.399746` | `3.64675` | `3.64996` | `3.64127` | `5.03133` |
| `0.599620` | `3.64025` | `3.53474` | `3.64205` | `4.17513` |
| `0.799493` | `3.54972` | `3.60268` | `3.93783` | `3.76896` |

### D. Full 12-Test Preregistered Paired Family (`df = 7`, One Holm Family at `alpha = 0.05`)

| Test | Mean paired effect | `t` | Raw `p` | Holm `p` |
|---|---:|---:|---:|---:|
| `gdn_gated-mamba_diag_pscan/budget_change` | `-0.573145` | `-6.3916` | `0.00037023` | `0.0020151` |
| `gdn_gated-mamba_diag_pscan/iso_mac` | `-0.369973` | `-2.4274` | `0.045596` | `0.11541` |
| `gdn_gated-mamba_diag_pscan/iso_pass` | `0.203172` | `1.0832` | `0.31461` | `0.31461` |
| `gdn_gated-tmt0_pscan/budget_change` | `-0.711459` | `-9.5111` | `2.9742e-05` | `0.00026768` |
| `gdn_gated-tmt0_pscan/iso_mac` | `0.223857` | `2.5434` | `0.03847` | `0.11541` |
| `gdn_gated-tmt0_pscan/iso_pass` | `0.935316` | `7.2671` | `0.00016744` | `0.0011721` |
| `mamba_diag_pscan-tmt0_pscan/budget_change` | `-0.138314` | `-4.5009` | `0.0027954` | `0.011182` |
| `mamba_diag_pscan-tmt0_pscan/iso_mac` | `0.59383` | `6.4945` | `0.00033586` | `0.0020151` |
| `mamba_diag_pscan-tmt0_pscan/iso_pass` | `0.732144` | `7.6972` | `0.00011651` | `0.0009321` |
| `tmt0_bpb_lower` | `-7.93294e-08` | `1.4536e+05` | `9.6304e-35` | `1.1555e-33` |
| `tmt0_bpb_upper` | `-7.93294e-08` | `-1.4536e+05` | `9.6293e-35` | `1.1555e-33` |
| `tmt0_log_speed` | `0.489487` | `14.57` | `8.566e-07` | `8.566e-06` |

---

## 2. Cross-Family Audit Checks & Findings (`APPROVED`, `9/10`, `B0 / M0 / m1 / I3`)

- **Verified Checks (`VPS-AUDIT-CLAUDE-W87`):**
  - Freeze lineage `e58ef9e9 -> e4520021 -> 50ac4dcc` (`0 B` diff across all 5 frozen files; `HEAD~1..HEAD` touches only `docs/w87-i36-i61-parallel-scan-iso-flops-bench.md` `+81` lines; `0` BOM, `0` CRLF across all 6 touched files; `W87-Calibration-SHA256: 563554ba...` matches `calibration.json`; `66` distinct low-64 stream IDs and `33` distinct folded keys; `0` tracked seed hits).
  - Re-verified Blelloch upsweep/downsweep affine map composition, analytical MACs (`64,680 / 64,680 / 66,960 / 91,152`, `794,787,840` ceiling), `37,289` `TMT0` param count, disjoint val/train templates, train-only BPE fitting, and interleaved seeded ABBA/BAAB reference calibration with zero silent fallbacks.
  - `/var/tmp/tmt-w87-parallel-scan-iso-flops` (`0700` dir, `0600` files): all `22` `SHA256SUMS` entries verified on disk (6 HEAD paths hashed identically in `audit/w87-50ac4dc`), manifest SHA-256 `9b4c63ddfb0cab01d09791e87a56cb7878aade73391426f10aea97ffec590f53`.
  - Independent pure-stdlib (`python3 -I`, continued-fraction incomplete beta Student-t) replay matched all means, medians, quartiles, iso-pass/iso-MAC BPB, 12 raw/Holm p-values, and wall curves to `max abs diff = 3.5e-16` (worst relative p-value diff `2.2e-14`); runner's own live & detached `--mode audit` both printed `max_error=2.4980018054066022e-16` and exited `0`.
  - `--out ''` & `--out /tmp` both exited `2`; focused `test_w87_parallel_scan_iso_flops.py` + `test/model/test_model.py::test_optimizer_traces_once` passed `18/18` under both `umask 0077` & `umask 0022`; full CPU suite passed **`4,777 passed, 0 failed, 0 skipped` in `1,181.63 s`** (`nice -n 15`, isolated PEP 420 startup).
- **Disclosed Non-Blocking Findings (`0 Blocker / 0 Major / 1 Minor / 3 Info`):**
  - `m1`: Stale venv editable install (`feat-modular-adapter-cl-.../src`) on VPS causes bare `pytest` without `PYTHONPATH="$PWD/src"` to fail collection; registered runners avoid this via `-S` + `PYTHONPATH` (external to repo).
  - `I1`: `TOLERANCE = 1e-13` in `scripts/run_w87_parallel_scan_iso_flops.py:47,434-446` is absolute-only (cannot flag relative error at `~1e-35`), though independent relative check verified accuracy to `~1e-14`.
  - `I2`: TOST equivalence bounds (`±0.01 BPB`) on `tmt0_pscan` vs `tmt0_seq` reflect deterministic/numerical identity (mean diff `-7.9e-8`, SD `1.9e-7`, `t ≈ 1.45e5`) rather than independent stochastic variation.
  - `I3`: Model-level exactness check (`src/tmt/runtime/w87_parallel_scan_iso_flops.py:139`) covers `TMT0` only (consistent with prereg; `mamba_diag_pscan` shares the unit-tested `parallel_scan` kernel).

---

## 3. Verified 22-Entry SHA-256 Manifest (`0` BOM, `0` CRLF)

Manifest file `/var/tmp/tmt-w87-parallel-scan-iso-flops/SHA256SUMS` SHA-256: `9b4c63ddfb0cab01d09791e87a56cb7878aade73391426f10aea97ffec590f53` (`0700` dir, `0600` files; source/report hashes match HEAD `50ac4dcca0e41e67f120fb859d1ce796d50f7f1b` bytes verbatim):

```text
fa1c02f9cbd04ca1489c7728b298d7926691655992b386af10a935de5683502e  /home/clresearch/.t3/worktrees/test-model-thing/feat-w87-i36-i61-parall-c32b025b68951989/docs/w87-i36-i61-parallel-scan-iso-flops-bench.md
33d0f88d630f3f33da50594eb4913c0343595b5c7253fb4873af8cd8d22396b5  /home/clresearch/.t3/worktrees/test-model-thing/feat-w87-i36-i61-parall-c32b025b68951989/docs/w87-i36-i61-parallel-scan-iso-flops-prereg.md
9332bb341b32f6456487129f9d29bdda141d1eaf267f3fdfcf3e65acf9df9124  /home/clresearch/.t3/worktrees/test-model-thing/feat-w87-i36-i61-parall-c32b025b68951989/scripts/run_w87_parallel_scan_iso_flops.py
8fa08777cc09c5ca96795304c979651a1c50fe0377bf05d2f14c878ebe62199a  /home/clresearch/.t3/worktrees/test-model-thing/feat-w87-i36-i61-parall-c32b025b68951989/src/tmt/model/w87_parallel_scan_iso_flops.py
3417e84cff42c380695706a1e54119ebdf13a650a1f1c3e1aa36e0a5d9e7d4b4  /home/clresearch/.t3/worktrees/test-model-thing/feat-w87-i36-i61-parall-c32b025b68951989/src/tmt/runtime/w87_parallel_scan_iso_flops.py
520a657d5f189c7cf530b95fde507c839a43272514d1c4fd0ae5de81820becaf  /home/clresearch/.t3/worktrees/test-model-thing/feat-w87-i36-i61-parall-c32b025b68951989/test/runtime/test_w87_parallel_scan_iso_flops.py
2a6073b6e356bcb2b91e4bd8c50251013374b64357ebfc90e7c995172e048718  /var/tmp/tmt-w87-parallel-scan-iso-flops/audit-detached.log
9e29ae5034d4a6a2861c32956c0688553d6c581b9b5d0f1e0577a7169e56175e  /var/tmp/tmt-w87-parallel-scan-iso-flops/audit-live.log
563554ba668d35a09b68a41f7a9e325bc571c187e9db4046b875a391b1417b25  /var/tmp/tmt-w87-parallel-scan-iso-flops/calibration.json
fb0350b9cc0f4698b5f68ee00f2db3e752b9821c2c9a37ab2dd5f9a520adbc8f  /var/tmp/tmt-w87-parallel-scan-iso-flops/commit-verification.log
5ddad098a7fd59197b0ab04393541dd7c445146b15f389f1395526912f7e6ea2  /var/tmp/tmt-w87-parallel-scan-iso-flops/dev-negative-out.log
e7d1ecde58bd02bb9ac0a0adfc83dce65e32ce426e1262fdce5eafc1c056441c  /var/tmp/tmt-w87-parallel-scan-iso-flops/dev.log
5b2fc1aa4313741d865b4f507321473891841133835d491be607f3ff429f2c96  /var/tmp/tmt-w87-parallel-scan-iso-flops/heldout-observations.json
bc2c34295a9f0b3cfcfb306cd0207e184c2feed989081b10e97aaeb15ac9e78a  /var/tmp/tmt-w87-parallel-scan-iso-flops/heldout-summary.json
56343b7d232b5a1f45f1f661aa1ef8ca7eed6d1a6f514cb307b39799a34e8a3a  /var/tmp/tmt-w87-parallel-scan-iso-flops/heldout.log
945fe7f459f09574f96e4691b6dac0e766f2a55ffafa61e89f7319800df72dfe  /var/tmp/tmt-w87-parallel-scan-iso-flops/learning-curves.html
818ec1cb57019fb7b0f6692a8e6a179a1fb00fbee9892153423f0b2a439938f2  /var/tmp/tmt-w87-parallel-scan-iso-flops/pre-report-audit.log
65b8c9cb95b36b565fb1855dc0370e20447ab60e12de6aefc6dfbeb161a087fa  /var/tmp/tmt-w87-parallel-scan-iso-flops/pytest-0022.log
65b8c9cb95b36b565fb1855dc0370e20447ab60e12de6aefc6dfbeb161a087fa  /var/tmp/tmt-w87-parallel-scan-iso-flops/pytest-0077.log
42b016b6e195a834a01d95e8b760cbc39411696810d38055450acf7118daa34d  /var/tmp/tmt-w87-parallel-scan-iso-flops/pytest-full.log
3cbc547dbadb2b1922c4b6a64b114c73c9f0c30e4d458d49f58a56c51f7d9780  /var/tmp/tmt-w87-parallel-scan-iso-flops/python-isolated
6685887d38cece9bed27b7d418d2c3ceb4330b199d9666ef92414b98c3820a08  /var/tmp/tmt-w87-parallel-scan-iso-flops/tmt-init-smoke.log
```
