> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w89-i61-i36-d49-flops-to-target-val-loss` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `e698c19e899fbaa822a0d0e4500247f72fddc912` *(1-file report-only remediation directly over `332253be5050c90ba34f012d410c2cb908843c12`, directly over immutable 5-file freeze `f3142a059b44cae05131fc8ea18b517e823197b5`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions on `e58ef9e9`, `77` distinct stream IDs & `33` distinct folded MLX keys across dev `8910001,8910012,8910023` & held-out `10031001..10031078`)*
> - **Experiment Worker (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`):**
>   `[VPS-W89-CLAUDE-I61-I36-D49-FLOPS-TO-TARGET-VAL-LOSS: Wave 89 I#61 x I#36 x D#49 FLOPs-to-Target & Matmul-Calibrated Wall-Time-to-Target Validation Loss Benchmark Across 5 TMT Architectures (n=8, 10031001..10031078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:70b5eb9a57a01ce45856d6f2838b3f57c5776f3e4042e21062f8a014a7284beb)`
> - **Initial Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-07T22:52:28Z`):**
>   `[VPS-AUDIT-CODEX-W89: Independent Cross-Family Code, Method, Statistical, MACs/FLOPs & Full Pytest Audit of Wave 89 I#61 x I#36 x D#49 FLOPs-to-Target & Wall-Time-to-Target Val Loss Benchmark (332253be, freeze f3142a05, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:bc7508d84574d8968ec76fe0b5cd603aaa1cb2f09546a08d2c68a8cb2edb8a0c)` (`NEEDS REMEDIATION`, `7/10`, `B0/M2/m4/I1`)
> - **1-File Remediation (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-07T23:36:22Z`):**
>   `[VPS-W89-FIX-CLAUDE: Wave 89 1-File Report-Only Remediation Closing VPS-AUDIT-CODEX-W89 M1/M2/m1-m4/I1 (0 B Freeze Diff over f3142a05)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:02f2ab211155f807334f2494f603321fb0d5b64d8245ee5d3ac68a58b058a01f)` (`e698c19e899fbaa822a0d0e4500247f72fddc912`)
> - **Independent Cross-Family Re-Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-08T03:17:00Z`):**
>   `[VPS-REAUDIT-CODEX-W89: Read-Only Independent Re-Audit of e698c19e & 332253be (Freeze f3142a05)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:6c7f5343127f14a8f73974b80c2e6d9610b291591cfa16b17a69e6fd643533ab)`
> - **Re-Audit Verdict:** **`PASS WITH FINDINGS` (`9/10` — `0 Blocker / 0 Major / 1 Minor / 1 Info`, `4,805 passed, 0 failed, 0 skipped` in `1,189.43 s` / `1,190.51 s` wall — PR Draft `#191` UNBLOCKED)**

# PR Title: `I#61 × I#36 × D#49`: FLOPs-to-Target & Matmul-Calibrated Wall-Time-to-Target Validation Loss Benchmark Across 5 Parameter-Matched Recurrences (`n = 8`)

## 1. Summary & Held-Out Results (`10031001..10031078`, `n = 8`, `df = 7`, `885.4 s <= 1,500 s`)

Directly implementing `opfromthestart`'s `I#61` benchmark criterion (*"FLOPs to reach a certain validation loss"*) alongside `willowwf`'s `I#36` parallel-scan Mamba vs `TMT0` suggestion and `D#49` memory comparisons on `Linux CPU` (`MLX 0.32.5`, one worker at `nice +15`, one BLAS thread; `40/40` held-out cells completed in `885.4 s` vs `1,093.3 s <= 1,500 s` dev projection). Dev calibration passed all gates on `8910001, 8910012, 8910023` (`tmt0_pscan` vs `tmt0_seq` max diff `4.59e-06 <= 1e-4`; `15/15` cells reached `T_prose` within `65%` of `C_max`; min `T_prose` gain `5.125 >= 0.50`; min `gdn_small_kv val_ref_bpb` gain `7.561 >= 0.50`; max param deviation `0.0292 <= 0.05`), setting `T_prose = 2.86 BPB` (primary, in Holm family) and `T_mixed = 4.63 BPB` (descriptive).

### A. 5-Architecture Parameter, MACs/FLOPs & Held-Out Summary (`n = 8` Paired Seeds `10031001..10031078`)

`C_max = 1.52352e+10` FLOPs (`2 × MACs`, cheapest arm's full `160`-update run).

| Arm | Params | MACs/token | FLOPs/update | Stop update | Passes at stop | Reached | FLOPs to `T_prose` | Passes | Update s | Ref units | AULC | `val_prose @C_max` | `val_mixed @C_max` | `val_ref @C_max` | FLOPs rank | Passes rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tmt0_seq` | 35,481 | 61,992 | 95,219,712 | 160 | 1.667 | 8/8 | 6.665e+09 | 0.729 | 5.827 | 181.9 | 3.0260 | 2.7633 | 4.6393 | 8.1566 | 5 | 5 |
| `tmt0_pscan` | 35,481 | 61,992 | 95,219,712 | 160 | 1.667 | 8/8 | 6.665e+09 | 0.729 | 4.198 | 130.1 | 3.0260 | 2.7633 | 4.6393 | 8.1566 | 4 | 4 |
| `mamba_diag_pscan` | 36,107 | 68,550 | 105,292,800 | 152 | 1.583 | 8/8 | 4.198e+09 | 0.415 | 2.517 | 80.2 | 3.0018 | 2.7043 | 4.7167 | 8.7943 | 1 | 2 |
| `gdn_gated` | 34,709 | 77,484 | 119,015,424 | 136 | 1.417 | 8/8 | 4.682e+09 | 0.410 | 6.860 | 217.9 | 2.9907 | 2.7221 | 4.0486 | 3.4471 | 2 | 1 |
| `gdn_small_kv` | 34,446 | 77,490 | 119,024,640 | 128 | 1.333 | 8/8 | 4.841e+09 | 0.424 | 11.040 | 350.7 | 2.9908 | 2.7168 | 3.9529 | 0.2364 | 3 | 3 |

Descriptive `T_mixed = 4.63 BPB` (not in Holm family): `tmt0_seq` `9.243e+08` (`0.101` passes), `tmt0_pscan` `9.243e+08` (`0.101`), `mamba_diag_pscan` `1.287e+09` (`0.127`), `gdn_gated` `1.165e+09` (`0.102`), `gdn_small_kv` `1.158e+09` (`0.101`); `40/40` cells reached both targets strictly before `C_max` (prose intervals updates `24–80`, mixed intervals `8–16`).

### B. Preregistered Paired Tests (`df = 7`, 12-Test Holm Step-Down Family, `alpha = 0.05`)

| Test | Mean paired effect | `t` | Raw `p` (stored) | Holm `p` (stored) | Reject |
|---|---:|---:|---:|---:|:---:|
| `log2_flops_to_target/gdn_gated-tmt0_pscan` | -0.509551 | -4.6446 | 0.0023568 | 0.0047136 | yes |
| `log2_flops_to_target/gdn_small_kv-gdn_gated` | 0.0481184 | 0.50565 | 0.62863 | 0.62863 | no |
| `log2_flops_to_target/gdn_small_kv-tmt0_pscan` | -0.461433 | -6.924 | 0.00022641 | 0.00090564 | yes |
| `log2_flops_to_target/mamba_diag_pscan-tmt0_pscan` | -0.666803 | -10.987 | 1.1465e-05 | 6.8788e-05 | yes |
| `log2_ref_units_to_target/gdn_gated-tmt0_pscan` | 0.744409 | 5.9926 | 0.00054626 | 0.0016388 | yes |
| `log2_ref_units_to_target/mamba_diag_pscan-tmt0_pscan` | -0.697336 | -11.949 | 6.5432e-06 | 4.5803e-05 | yes |
| `rank_shift/gdn_gated-tmt0_pscan` | 0.321816 | 2.8811e+14 | 0 | 0 | yes *(degenerate constant)* |
| `tmt0_log2_ref_units_speedup` | 0.484122 | 31.365 | 4.3254e-09 | 3.4603e-08 | yes |
| `tost_prose_bpb_lower` | -1.71983e-07 | 48379 | 0 | 0 | yes *(stdlib `2.1288e-31`, Holm `2.341e-30`)* |
| `tost_prose_bpb_upper` | -1.71983e-07 | -48381 | 0 | 0 | yes *(stdlib `2.1283e-31`, Holm `2.341e-30`)* |
| `val_ref_bpb_at_cmax/gdn_small_kv-gdn_gated` | -3.21074 | -94.469 | 3.9235e-12 | 3.5312e-11 | yes |
| `val_ref_bpb_at_cmax/gdn_small_kv-tmt0_pscan` | -7.92027 | -7.2948 | 0.00016349 | 0.00081746 | yes |

### C. Independent Stdlib TOST Recomputation (`VPS-REAUDIT-CODEX-W89`)

Evaluated independently from held-out JSON NLLs and byte counts (`df = 7` regularized incomplete beta series, cross-checked against direct quadrature; 12-test Holm step-down sorted `rank_shift`, `tost_upper` with factor `11`, `tost_lower` with factor `10`, running max `11 × p_upper`):

| Tail | `t` | Raw `p` | Holm `p` |
|---|---:|---:|---:|
| Lower | `48379.064995106266` | `2.1288394373775381e-31` | `2.3411596188771127e-30` |
| Upper | `-48380.729095694536` | `2.1283269262519206e-31` | `2.3411596188771127e-30` |

### D. Key Findings, Scope & Caveats (`M1/M2/m1–m3` Closed)

1. **`mamba_diag_pscan` Leads FLOPs & Calibrated Wall-Time (`4.20e+09` FLOPs, `80.2` Ref Units):** Beats `tmt0_pscan` on both FLOPs (`-0.666803` log2, `Holm p = 6.8788e-05`) and calibrated wall-time (`-0.697336` log2, `Holm p = 4.5803e-05`), while reversing rank against `gdn_gated` on passes vs FLOPs (`0.415` vs `0.410` passes; `gdn_gated` costs `1.190e+08` FLOPs/update vs `1.053e+08` and is slower in wall-time `+0.744409` log2 ref units vs `tmt0_pscan`, `Holm p = 1.6388e-3`).
2. **Parallel Scan Equivalence (`tmt0_pscan` vs `tmt0_seq`):** `tmt0_pscan` matches `tmt0_seq` BPB within `∓0.01` (mean `-1.71983e-07`, both stdlib TOST tails `~2.13e-31`, Holm `2.341e-30`, max dev discrepancy `4.59e-06`, held-out FP32 `3.58e-07`), delivering `1.388x` raw update speedup (`5.827 s` vs `4.198 s`) / `1.399x` ref-unit speedup (`181.9` vs `130.1`, paired `0.484122` log2, `Holm p = 3.4603e-08`).
3. **Lockstep-Round Calibration (`M1`):** Across `8` seeds, `5,888` arm updates share `1,280` ref brackets (`8 × 160` alternating-order rounds); timing inference is group-level under concurrent `W88` audit host contention.
4. **Width/Arch Confound & Dense `251`-Slot Accounting (`M2`, `m3`):** `val_ref` compares width-`42` `gdn_small_kv` (`0.2364 BPB`) against width-`44` `gdn_gated` (`3.4471 BPB`, near `log2(10) = 3.32193`) and non-slot recurrent arms (`8.1566–8.7943 BPB`) whose logits depend on earlier bytes (not memoryless). Width-`42` `gdn_small_kv` adds read/write projections (`w² + w`) while narrowing removes other terms, yielding exact net `+2` forward / `+6` train MACs/token (`77,490` vs `77,484`); MLX executes densely across `251` slots.
5. **Other Disclosures:** First dev attempt failed scan gate at `LR = 0.01` (`1.23e-4` on `8910023`), lowered to `0.005` before dev pass and kept in private evidence; `T_prose = 2.86` is near plateau (`0.41–0.73` passes, coarse 8-update intervals), while `AULC` & `val_prose @C_max` (`2.70–2.76`) are censoring-free; `_freeze()` locates the preregistration commit and checks the 5 frozen files without requiring `HEAD == freeze_commit`.

---

## 2. Cross-Family Audit & Re-Audit Verification (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m1 / I1`)

- **Verified Checks (`VPS-REAUDIT-CODEX-W89`):**
  - Commit lineage `e58ef9e9 -> f3142a05 -> 332253be -> e698c19e`: both `332253be..e698c19e` and `f3142a05..e698c19e` touch ONLY `docs/w89-i61-i36-d49-flops-to-target-val-loss.md` (**`0 B` diff across all 5 frozen files**), BOM-free UTF-8 with LF endings, `0` `.local` emails, `0` co-author trailers, author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
  - Manifest `/var/tmp/tmt-w89-flops-to-target-val-loss/SHA256SUMS` SHA-256 = `fe35406b03449c09b66f3821a601f0fd8be35d434b392561344799f4b90bf713`: **`27/27` entries passed** both before and after testing.
  - Live `--mode audit` at `e698c19e` (`1.65 s`) and detached snapshot at `332253be` (`1.47 s`) both exited `0` (`max_error = 7.62939453125e-05` on `~1e9 ns` wall-time coordinate, `~7e-15` relative); `--out ''` & `--out /tmp` both exited `2` (`0.07 s` each).
  - Focused suite (`test/runtime/test_w89_flops_to_target_val_loss.py` + `test/model/test_model.py::test_optimizer_traces_once`): **`46 passed`** under both `umask 0077` (`7.32 s`, `7.59 s` wall) and `umask 0022` (`5.32 s`, `5.61 s` wall).
  - Full Linux CPU pytest (`nice -n 15 /home/clresearch/tmt-venv-cpu/bin/python -m pytest` with checkout files kept read-only at normal paths and test output in a disposable mount after two preliminary runs caught sandbox path setup issues): **`4,805 passed, 0 skipped, 0 failed` in `1,189.43 s` (`1,190.51 s` wall)**; `git status -sb` clean throughout.
- **Remaining Non-Blocking Findings Disclosed (`B0 / M0 / m1 / I1`):**
  - `m4`: Evidence directory is `0700` and `20` data/log/manifest files are `0600`, while the `2` documented executable helper scripts (`launch.sh` and `python-isolated`) remain `0700` (owner-only access, documented exception).
  - `I1`: Arithmetic rank-shift effect equals `0.32181638362934917` (`0.321816384` reported); largest seed-level floating-point deviation in both stored data and frozen replay is `5.88418203051333e-15` vs `4.774e-15` cited in the report (`docs/w89-...md:101`); effect remains degenerate for inference.

---

## 3. Verified 27-Entry SHA-256 Manifest (`0` BOM, `0` CRLF)

Manifest `/var/tmp/tmt-w89-flops-to-target-val-loss/SHA256SUMS` SHA-256: `fe35406b03449c09b66f3821a601f0fd8be35d434b392561344799f4b90bf713` (`0700` dir/helpers, `0600` data/logs; `docs/w89-...md` digest `7e258dc7690bffe6f779e111837c25142af9fd8514a59739e2c5a17482371ee6` matches HEAD `e698c19e899fbaa822a0d0e4500247f72fddc912`):

```text
30af4bc0b1d8cb75ab4424a8664c0d85e51776a39e06ae54820c4a933286148e  /home/clresearch/.t3/worktrees/test-model-thing/feat-w89-i61-i36-d49-fl-1e8a42692dc3fa38/docs/w89-i61-i36-d49-flops-to-target-val-loss-prereg.md
7e258dc7690bffe6f779e111837c25142af9fd8514a59739e2c5a17482371ee6  /home/clresearch/.t3/worktrees/test-model-thing/feat-w89-i61-i36-d49-fl-1e8a42692dc3fa38/docs/w89-i61-i36-d49-flops-to-target-val-loss.md
463d8b25287e8732f996865e4f5577f5e044b04b429224f73fac020bb0200986  /home/clresearch/.t3/worktrees/test-model-thing/feat-w89-i61-i36-d49-fl-1e8a42692dc3fa38/scripts/run_w89_flops_to_target_val_loss.py
5e27824602ffa9786acbdad9164936a1372a5d5eb62edf02b041c820f2eedeaa  /home/clresearch/.t3/worktrees/test-model-thing/feat-w89-i61-i36-d49-fl-1e8a42692dc3fa38/src/tmt/model/w89_flops_to_target_val_loss.py
a28f74b5f45e5cbe2154896d4065c3f82f534e6d5b54c556204b2f5d30a1330b  /home/clresearch/.t3/worktrees/test-model-thing/feat-w89-i61-i36-d49-fl-1e8a42692dc3fa38/src/tmt/runtime/w89_flops_to_target_val_loss.py
e6c190f5dee65121df65fa2e21dbf5709374c655d34fa1d719c86b1ce094d395  /home/clresearch/.t3/worktrees/test-model-thing/feat-w89-i61-i36-d49-fl-1e8a42692dc3fa38/test/runtime/test_w89_flops_to_target_val_loss.py
435e01a1646c34c1756e621a4970afad37bffcb442faa3aa9e4f9f22fa0c2f8f  /var/tmp/tmt-w89-flops-to-target-val-loss/audit-detached.log
435e01a1646c34c1756e621a4970afad37bffcb442faa3aa9e4f9f22fa0c2f8f  /var/tmp/tmt-w89-flops-to-target-val-loss/audit-live-final.log
435e01a1646c34c1756e621a4970afad37bffcb442faa3aa9e4f9f22fa0c2f8f  /var/tmp/tmt-w89-flops-to-target-val-loss/audit-live.log
5dbba5661c2d7ca5b40cb69ad5f04611a92fb0c88192e972e164e2d3d06da617  /var/tmp/tmt-w89-flops-to-target-val-loss/commit-verification.log
45e0057df1df8ee32c16acd6a4c5f77efbd128c5262cf4f3e6c1653978477cdc  /var/tmp/tmt-w89-flops-to-target-val-loss/dev-attempt1-failed.json
ddb221f99b25533baa534aaf9998c36554c7e785fb1bc93e72ef449c2bc19f6d  /var/tmp/tmt-w89-flops-to-target-val-loss/dev-attempt1-failed.log
4730ad0874d5acde22730f84bbce747766fdb7cd6cb61824bd229a8aa7a3ffe1  /var/tmp/tmt-w89-flops-to-target-val-loss/dev.json
bbc29d8d1946489e2866d0d5c682e0283eea18815c15f4997c2d7bb94da4138a  /var/tmp/tmt-w89-flops-to-target-val-loss/dev.log
38cf19b1f028efbc554638b1ced6540b007bfc92a704488452f7ccd3e2b389ef  /var/tmp/tmt-w89-flops-to-target-val-loss/heldout-observations.json
f69493cfa40889beb1aabdc2c831709ff544da1cae717b0466805c54469d6914  /var/tmp/tmt-w89-flops-to-target-val-loss/heldout-summary.json
4d13ab02514ece41f036d3a7ec94d054f6514e65f38ea695c938bef9f968f107  /var/tmp/tmt-w89-flops-to-target-val-loss/heldout.log
cce5de974860e1cf09cc14b9b281fb76282e16dde56806ee42c07ee9934b94db  /var/tmp/tmt-w89-flops-to-target-val-loss/launch.sh
1c3f9c1dfddd8b6ac585c9ee57bc6119e3c2292db5d280dcfccca1b81ccb56bd  /var/tmp/tmt-w89-flops-to-target-val-loss/neg-out-empty.log
c841fed583757daa732eb2338107000c4cdcaa738f6a1cedb83751d359f5f04a  /var/tmp/tmt-w89-flops-to-target-val-loss/neg-out-tmp.log
9e58c61b6e96b8ae24158ca89ee0887524cd03b3608129f0d812f1a6c4d2fcaf  /var/tmp/tmt-w89-flops-to-target-val-loss/pytest-focused-0022.log
cbd114aa1daee996d6955e29d8bce0a255b514bf2a38409830345e77fd8084d1  /var/tmp/tmt-w89-flops-to-target-val-loss/pytest-focused-0077.log
0a00bc7c47f02d135b09f93f857badff15afc215411762c0c88e8253bf09cad8  /var/tmp/tmt-w89-flops-to-target-val-loss/pytest-full.log
8528084e283d95cc997b64ef20b8ea7cbc48cc62eb19d8f387a07c39684dc7ed  /var/tmp/tmt-w89-flops-to-target-val-loss/python-isolated
435e01a1646c34c1756e621a4970afad37bffcb442faa3aa9e4f9f22fa0c2f8f  /var/tmp/tmt-w89-flops-to-target-val-loss/report-gen.log
071a0874143aefb9d5740283b3443f10a9254980eea685224aaec591c5a24232  /var/tmp/tmt-w89-flops-to-target-val-loss/stdlib-replay.log
a7458b93e32b92cb9cd04ca65f9d53dbd9c1bd8019165df88ba6f7429eeea2e9  /var/tmp/tmt-w89-flops-to-target-val-loss/stdlib_replay.py
```
