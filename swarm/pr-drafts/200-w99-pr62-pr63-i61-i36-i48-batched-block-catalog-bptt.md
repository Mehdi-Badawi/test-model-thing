> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w99-pr62-pr63-i61-i36-i48-batched-block-catalog-bptt` *(local on VPS `srv1910071` `/home/clresearch/.t3/worktrees/test-model-thing/feat-w99-pr62-pr63-i61--3508f6bf8ed98157` pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `dd67b0fbe4a5155869d7d6725da8b924ff8a8cf7` *(report-only `58` insertions in `docs/w99-pr62-pr63-i61-i36-i48-batched-block-catalog-bptt.md` over immutable freeze `3d950fee2cafb426df1d1f33f4fc0b97f4dfd072` & certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte binary diff under `src/`, `test/`, `scripts/` since freeze; `13,937`-byte frozen report prefix byte-identical via `cmp`; `STATUS_LEN=0` before and after testing; `0` seed collisions across `8927001..8927023` & `10041001..10041078`; `0` held-out overlap in train/dev)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, Turn 3 completed `2026-12-13T19:52:12.924Z`, settled Wake #342 `seq 498810`):**
>   [VPS-W99-CODEX-PR62-PR63-I61-I36-I48-BATCHED-BLOCK-CATALOG-BPTT: Wave 99 PR#62 x PR#63 x I#61 x I#36 x I#48 Batched 2x5 Iso-MACs Factorial Testing Block Catalog (tmt0, mamba, gdn, swa+relpos, 3:1 mamba+swa) & Truncated BPTT Horizon (K=1 vs K=32) on Real Repo Prose & Python Bytes (n=8, 10041001..10041078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:467d2ed427a17a4fa49fe19598d8960e2d93c31fad5f6cd92c534d0ba793cda6)
> - **Independent Cross-Family Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-13T20:32:30.988Z`, settled Wake #343 `seq 499351`):**
>   [VPS-AUDIT-CLAUDE-W99: Independent Cross-Family Code, Method, Statistical, MACs & Full CPU Pytest Audit of Wave 99 Batched Block Catalog & BPTT Horizon (dd67b0fb, freeze 3d950fee, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:1da440a95b3101b906a5df7d11d55e3316da9f2ad9b628d50bf5fb6076fa108d)
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`9/10` — `0 Blocker / 0 Major / 2 Minor / 4 Info`; `4808 passed, 0 skipped, 0 failed, 0 errors` in `1196 s (19:55)` under `nice -n 15`, `99/99 SHA256SUMS OK` before & after — PR Draft `#200` UNBLOCKED)**

# PR Title: `PR#62 × PR#63 × I#61 × I#36 × I#48`: Wave 99 Batched `2 × 5` Iso-MACs Block Catalog & Truncated BPTT Horizon (`K = 1` vs `K = 32`) on Real Repo Prose & Python Bytes (`n = 8`)

## 1. Summary & Registered `2 × 5` Factorial Study (`10041001..10041078`, `n = 8`, `80` Held-Out Cells)

Tests `jrz97619761`'s `PR#62` block catalog stacking direction (`tmt0`, `mamba`, `gdn`, `swa+relpos`, and `3:1 mamba+swa`) crossed with truncated BPTT horizon (`K = 1` vs `K = 32`) using `PR#63` batched multi-stream training at matched trainable parameters (`27,425`–`28,281`, max deviation `1.8145%`) and clean forward MACs (`max dev 2.0832%`) on real tracked repository bytes (Prose `.md` splits `102/12/12` with `506` dev / `1,218` held-out windows; Python `.py` splits `243/30/30` with `1,819` dev / `1,468` held-out windows; `0` held-out overlap in train/dev). Pre-freeze development runs (`8927001, 8927012, 8927023`) beat bigram baselines in **`60/60`** comparisons (dev target `3.689271` BPB, `0.01256` min margin, slowest cell `13.013 s`, `836.704 s` projected held-out, `1.915 s` warm-up, `dev_sha256 d5d2ad2e...`), and all `80` held-out cells completed in **`773.668 s`** (seeded `OpenBLAS` Zen kernel).

**Headline empirical findings (`10/20` contrasts reject under step-down Holm correction, `df = 7`):**
- **Truncation Horizon `K = 32` Drives Consistent Large Gains Across All 5 Block Stacks (`C7`–`C11`, `C17`):** Extending BPTT from `K = 1` to `K = 32` lowered pooled BPB across every block architecture: `-0.140769` BPB for `tmt0` (`p_holm = 0.001173`), `-0.489041` for `mamba` (`p_holm = 4.14e-5`), `-0.333726` for `gdn` (`p_holm = 3.45e-7`), `-0.326700` for `swa` (`p_holm = 0.001135`), and `-0.405123` for `hybrid_mamba_swa` (`p_holm = 1.15e-4`), plus `-0.571166` recurring-4gram BPB for `mamba` (`p_holm = 8.99e-5`), with **`8/8`** seeds reaching the target threshold at `K = 32` across all five stacks vs `0/8`–`6/8` at `K = 1`.
- **Stronger BPTT Sensitivity on Recurrence & Hybrids (`C12`–`C14`):** Difference-in-differences contrasts vs `tmt0` (`K=32` minus `K=1`) rejected cleanly for `mamba` (`-0.348272`, `p_holm = 4.87e-4`), `gdn` (`-0.192957`, `p_holm = 4.87e-4`), and `hybrid_mamba_swa` (`-0.264354`, `p_holm = 0.001135`).
- **Matched-MAC Block Ranking (`C1`–`C6`, `C18`–`C20`):** At `K = 32`, `mamba_k32` achieved the lowest mean pooled BPB (`3.429240`), followed by `swa_k32` (`3.439518`), `hybrid_mamba_swa_k32` (`3.453848`), `tmt0_k32` (`3.458311`), and `gdn_k32` (`3.537221`, significantly worse than `tmt0_k32` by `+0.078910` BPB, `p_holm = 0.016260`). Differences among `mamba_k32`, `swa_k32`, `hybrid_mamba_swa_k32`, and `tmt0_k32` (`C1`, `C3`–`C6`) and MAC-to-target contrasts (`C18`–`C20`) did not survive Holm correction on the `2 KB`/seed (`4` windows/domain) held-out sample (`m1`, motivating `6x` held-out windows + `lstm`/`rwkv` in Wave 100).

### A. Held-Out `10`-Arm Results (`n = 8`, `10041001..10041078`, W99 Report Tables)

| Arm | Params | Prose BPB | Python BPB | Pooled BPB | Recurring-4gram BPB | Reached | Forward MACs | Forward and backward MACs | ms / 1K bytes | Cell seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0_k1` | `27777` | `3.478843` | `3.719315` | `3.599079` | `2.702628` | `6/8` | `4520921600.0` | `13187852800.0` | `19.031` | `7.777` |
| `tmt0_k32` | `27777` | `3.341300` | `3.575322` | `3.458311` | `2.565005` | `8/8` | `3500357120.0` | `10371947520.0` | `19.452` | `8.262` |
| `mamba_k1` | `28281` | `3.891689` | `3.944873` | `3.918281` | `3.122356` | `0/8` | `5259494400.0` | `15711667200.0` | `30.458` | `9.669` |
| `mamba_k32` | `28281` | `3.354621` | `3.503860` | `3.429240` | `2.551190` | `8/8` | `2761234560.0` | `8268099840.0` | `30.250` | `10.391` |
| `gdn_k1` | `27465` | `3.837349` | `3.904544` | `3.870947` | `2.993693` | `0/8` | `5288371200.0` | `15296947200.0` | `24.244` | `11.243` |
| `gdn_k32` | `27465` | `3.462255` | `3.612186` | `3.537221` | `2.640437` | `8/8` | `3613720320.0` | `10567687680.0` | `27.321` | `12.045` |
| `swa_k1` | `27425` | `3.707328` | `3.825109` | `3.766218` | `2.866638` | `2/8` | `5221228544.0` | `15221047296.0` | `22.216` | `8.908` |
| `swa_k32` | `27425` | `3.382506` | `3.496530` | `3.439518` | `2.552109` | `8/8` | `3343024128.0` | `10029072384.0` | `24.032` | `9.062` |
| `hybrid_mamba_swa_k1` | `28067` | `3.787154` | `3.930787` | `3.858971` | `3.034288` | `1/8` | `5292614400.0` | `15713452800.0` | `24.698` | `9.097` |
| `hybrid_mamba_swa_k32` | `28067` | `3.385695` | `3.522000` | `3.453848` | `2.610368` | `8/8` | `3449020384.0` | `10332534720.0` | `26.418` | `9.854` |

### B. Registered `20`-Contrast Holm Step-Down Family (`10/20` Rejections; `w99_recompute.py` `20/20` & Simpson `t(7)` `<= 2.8e-14`)

| Contrast | Endpoint | Signed terms | Mean | Paired 95% CI | Two-sided `p` | Holm `p` | Reject |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| `C1` | `pooled_bpb` | `+ mamba_k32 - tmt0_k32` | `-0.029070335` | `[-0.105720647, 0.047579977]` | `0.399613219` | `1` | `false` |
| `C2` | `pooled_bpb` | `+ gdn_k32 - tmt0_k32` | `0.0789098108` | `[0.0419682038, 0.115851418]` | `0.00147816175` | `0.0162597792` | **`true`** |
| `C3` | `pooled_bpb` | `+ swa_k32 - tmt0_k32` | `-0.0187927162` | `[-0.054774741, 0.0171893086]` | `0.256673049` | `1` | `false` |
| `C4` | `pooled_bpb` | `+ hybrid_mamba_swa_k32 - tmt0_k32` | `-0.00446318627` | `[-0.0595190061, 0.0505926336]` | `0.853425467` | `1` | `false` |
| `C5` | `pooled_bpb` | `+ hybrid_mamba_swa_k32 - mamba_k32` | `0.0246071487` | `[-0.0186589182, 0.0678732156]` | `0.220611962` | `1` | `false` |
| `C6` | `pooled_bpb` | `+ hybrid_mamba_swa_k32 - swa_k32` | `0.01432953` | `[-0.0168144557, 0.0454735157]` | `0.312639952` | `1` | `false` |
| `C7` | `pooled_bpb` | `+ tmt0_k32 - tmt0_k1` | `-0.140768638` | `[-0.182837977, -0.0986992996]` | `9.7789793e-05` | `0.00117347752` | **`true`** |
| `C8` | `pooled_bpb` | `+ mamba_k32 - mamba_k1` | `-0.489040579` | `[-0.571274485, -0.406806673]` | `2.17953822e-06` | `4.14112262e-05` | **`true`** |
| `C9` | `pooled_bpb` | `+ gdn_k32 - gdn_k1` | `-0.333725906` | `[-0.361508279, -0.305943533]` | `1.72354604e-08` | `3.44709207e-07` | **`true`** |
| `C10` | `pooled_bpb` | `+ swa_k32 - swa_k1` | `-0.326700243` | `[-0.421516047, -0.231884438]` | `8.10902621e-05` | `0.00113526367` | **`true`** |
| `C11` | `pooled_bpb` | `+ hybrid_mamba_swa_k32 - hybrid_mamba_swa_k1` | `-0.405123063` | `[-0.485704116, -0.324542011]` | `6.7703793e-06` | `0.000115096448` | **`true`** |
| `C12` | `pooled_bpb` | `+ mamba_k32 - mamba_k1 + tmt0_k1 - tmt0_k32` | `-0.348271941` | `[-0.435163799, -0.261380083]` | `3.04366133e-05` | `0.000486985813` | **`true`** |
| `C13` | `pooled_bpb` | `+ gdn_k32 - gdn_k1 + tmt0_k1 - tmt0_k32` | `-0.192957268` | `[-0.241295367, -0.144619169]` | `3.1258754e-05` | `0.000486985813` | **`true`** |
| `C14` | `pooled_bpb` | `+ hybrid_mamba_swa_k32 - hybrid_mamba_swa_k1 + tmt0_k1 - tmt0_k32` | `-0.264354425` | `[-0.341142171, -0.18756668]` | `8.1538824e-05` | `0.00113526367` | **`true`** |
| `C15` | `recurring_bpb` | `+ hybrid_mamba_swa_k32 - swa_k32` | `0.0582583579` | `[0.00479968129, 0.111717034]` | `0.0366360187` | `0.293088149` | `false` |
| `C16` | `recurring_bpb` | `+ hybrid_mamba_swa_k32 - mamba_k32` | `0.0591773207` | `[-0.0208701396, 0.139224781]` | `0.123933469` | `0.867534284` | `false` |
| `C17` | `recurring_bpb` | `+ mamba_k32 - mamba_k1` | `-0.571166087` | `[-0.679740746, -0.462591427]` | `4.99338336e-06` | `8.98809005e-05` | **`true`** |
| `C18` | `target_forward_macs` | `+ mamba_k32 - tmt0_k32` | `-739122560` | `[-1.33782132e+09, -140423801]` | `0.0223641171` | `0.223641171` | `false` |
| `C19` | `target_forward_macs` | `+ hybrid_mamba_swa_k32 - tmt0_k32` | `-51336736` | `[-650562961, 547889489]` | `0.845224476` | `1` | `false` |
| `C20` | `target_forward_macs` | `+ hybrid_mamba_swa_k32 - mamba_k32` | `687785824` | `[89543021.3, 1.28602863e+09]` | `0.0298278907` | `0.268451016` | `false` |

### C. Audit Findings (`B0 / M0 / m2 / I4`, `9/10`) & Scope Limitations

- **Minor (`m1` — `src/tmt/runtime/w99_batched_block_catalog_bptt.py:993`):** Held-out scoring uses `4` windows per domain (`2 KB`/seed), yielding wide confidence intervals on block-vs-block contrasts (e.g., `C1` `[-0.105720647, 0.047579977]`).
- **Minor (`m2` — `src/tmt/runtime/w99_batched_block_catalog_bptt.py:654`, `:1213`):** CPU timing comparisons are subject to minor shared-host noise (e.g., `tmt0_k1 19.031 ms` vs `tmt0_k32 19.452 ms`); speed/MAC interpretation should prioritize deterministic FLOPs/MACs and paired target metrics.
- **Informational (`I1`–`I4`):** (`I1`, `w99_batched_block_catalog_bptt.py:148`) `7` Python dev windows appear in held-out docs (held-out windows themselves are clean with `0` held-out overlap in train/dev); (`I2`, `assert_checkout:772`) a foreign worktree (`feat-modular-adapter-cl-4b0b6f9d400c7c38/src/tmt`) appeared on `tmt.__path__` after the local checkout, and `assert_checkout` checks `tmt.model` only (local checkout resolved first); (`I3`, `docs/w99-...md:142`) cites a pre-W99 W98 manifest string from the base tree (staged W99 BLAS hashes verified independently); (`I4`, `test/test_w99_batched_block_catalog_bptt.py:117-151`) checks affine-prefix length `7` omitting `d_initial`, and no dedicated SWA `K=1` oracle unit test shipped in the test file (verified exact `0.0` independently by the auditor).
- **Follow-Up Action:** Wave 100 (`VPS-W100`) directly resolves `m1` (`6x` held-out windows = `24` per domain), `I1` (all-pairs zero cross-split overlap), `I2` (multi-module checkout assertion), `I4` (SWA `K=1` oracle + affine prefix + `d_initial` tests), and `m2` timing framing while expanding the block catalog to `lstm` and `rwkv` at `K = 32`.

---

## 2. Independent Cross-Family Audit & Full Linux CPU Verification (`9/10`, `4,808 passed` in `1,196 s`)

- **Auditor:** `[VPS-AUDIT-CLAUDE-W99](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:1da440a95b3101b906a5df7d11d55e3316da9f2ad9b628d50bf5fb6076fa108d)` (`claudeAgent/claude-sonnet-5-5 medium`, `full-access`, completed `2026-12-13T20:32:30.988Z`, settled Wake #343 `seq 499351`).
- **Git, Freeze & Hygiene:** `HEAD = dd67b0fbe4a5155869d7d6725da8b924ff8a8cf7` over freeze `3d950fee2cafb426df1d1f33f4fc0b97f4dfd072` & base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`. Binary diff under `src/`, `test/`, `scripts/` since freeze is **`0` bytes**; `13,937`-byte frozen report prefix is byte-identical via `cmp`; `0` seed collisions (`8927001..8927023` & `10041001..10041078`); `STATUS_LEN=0` before and after testing.
- **Independent Replay, Causality, MACs & Pytest (`/home/clresearch/tmt-venv-cpu/bin/python`, `PYTHONPATH="$PWD/src"`, `PYTHONDONTWRITEBYTECODE=1`):**
  - Gradient causality `0.0` (`K = 1` & `K = 32`); SWA `K = 1` vjp `0.0` vs oracle; Mamba/GDN `K = 32` `<= 1.9e-6`; GDN paired adjoint `4.8e-7` (`162` rows/chunk).
  - Trainable parameter counts `(27777, 28281, 27465, 27425, 28067)` max deviation `1.8145%`; clean forward MACs max deviation `2.0832%`.
  - Both `--mode audit` profiles exited `0` replaying seed `10041001`: bundled BLAS (`15 s`, `max_error = 1.03e-6`, `max_bpb_diff = 1.03e-6`, max pooled diff `5.2e-7`); staged OpenBLAS (`19 s`, Zen kernel 1 thread via `taskset 0,3,4,7`, `0` bit-exact). Negative CLI checks exited `2`.
  - Staged BLAS SHA-256 in `/var/tmp/tmt-w99-batched-block-catalog-bptt/blas/` (`0700`/`0600`): `libgfortran-91cc3cb1.so.3.0.0` (`d7eecca3a959f01939e5b599463b52afc26bcd885457339f679991fd77b24a9b`), `libopenblasp-r0-37b5f859.3.3.so` (`079670a66e375bdf66d820c7cdc7deb8220e05ebdd4bfc5bd7d3b3529538c96d`), `libquadmath-96973f99.so.0.0.0` (`6becfd0580e5004d827160b366711d5a5bccc4bdfa551843eaa7aedc60f36773`).
  - `w99_recompute.py`: `20/20` contrasts matched (`10` Holm rejections); independent Simpson `t(7)` integration agreed within `<= 2.8e-14` (`0` reject mismatches).
  - Focused Wave 99 pytest: **`48 passed` under `umask 0077`** and **`48 passed` under `umask 0022`**.
  - Full Linux CPU pytest (`nice -n 15`): **`4,808 passed, 0 skipped, 0 failed, 0 errors` in `1196 s (19:55)`**.
- **Evidence Manifest:** `/var/tmp/tmt-w99-batched-block-catalog-bptt/SHA256SUMS` (`173d6ce961e5c3fa9fa52a01bf89e2f5821c3630b3b91bd2e181e1d94d92384b`) verified **`99/99 OK`** before and after all tests (`STATUS_LEN=0`).
