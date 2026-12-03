> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w31-d41-partial-vocab-high-power` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `d3cacb63aa74bb1933a15d549a0bf65ed45b2670` *(report commit over freeze `9867406ece34422e05ad31efe01070f08357404e`, base `origin/feat/w30-d41-partial-vocab-split-tying-v2` @ `c75d712272640ecdc3b907e73cc611adb598cb29`; `git diff --binary 9867406ece34422e05ad31efe01070f08357404e..HEAD -- src/ test/ scripts/ docs/w31-d41-partial-vocab-high-power-prereg.md` is `0` bytes; `c75d7122..HEAD` adds ONLY the 6 new Wave 31 files with `0` bytes diff on Wave 27–30 files; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 3 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W31-D41-PARTIAL-VOCAB-HIGH-POWER`, `claudeAgent/claude-sonnet-5-5`, **`230 passed, 0 failed, 0 skipped in 19.21s`** VPS Linux CPU; verified `4/4` LF freeze SHA-256 digests, `plan_sha256` `8b1e678e...66d9ec`, `34.74%`/`32.58%` param savings, `K_byte=0` full-vocab fallback parity, `O_EXCL` lock & CLI refusals, `df = 7` `m = 4` stats; Grok author `230 passed` Host R WSL1 `Ubuntu`)

# PR Title: `D#41`: High-Power (`n = 8, df = 7, m = 4`) Resolution of Partial-Vocabulary Split Tying & Tail Gradient Decoupling

## Summary & Held-Out Results (`(28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878)`, `wall = 2,484.58 s`, `--workers 2`, `nice -n 10`, `opt_step = 320`, `1/128` exact mismatch on `28856`)
Independent high-power (`n = 8, df = 7`) additive Wave 31 benchmark (`src/tmt/runtime/w31_d41_partial_vocab_high_power.py`, `scripts/w31_d41_run.py`, `scripts/w31_d41_report.py`, `test/model/test_w31_d41_partial_vocab_high_power.py`) testing the pre-registered `m = 4` joint confirmatory gate on `K_bpe = 256` (`75.02%` vocabulary tied) plus dev-only-selected `byte` configurations (`DEV_SEEDS = (11, 22, 33)` only): `tied_partial_vocab` (`K_byte = 32`) and `tied_partial_vocab_grad_decoupled` (`K_byte = 64, alpha = 0.15`):

- **Parameter Savings (`>= 30%` Gate Passed):** `34.74%` on `bpe1025:tmt0` (`71,280 vs 109,217`; `0.816` vs `1.250 MB` param+opt) and `32.58%` on `bpe1025:tmt0x3+swa` (`73,722 vs 109,352`; `0.844` vs `1.251 MB`).
- **3 of 4 Confirmatory Gates PASS; Honest Joint Criterion `FAIL` on `byte:tmt0` BPB:**
  1. **`tied_partial_vocab` (`K_bpe = 256 / K_byte = 32`) Live Recall (`PASS`):** **`90.62%`** on `bpe1025:tmt0x3+swa` vs `47.85%` plain tying and `77.83%` untied (**`+42.77 pp`**, **`142.67%` gap recovery**, **`8/8` seeds**, `t_7 = +5.987`, `p_raw = 0.00055`, **`p_holm = 0.00189`**, `95% Paired CI [+25.88, +59.67]`). `bpe1025:tmt0x3+swa` prose BPB is `1.030` vs `1.041` plain (`−0.011`, exploratory); `byte:tmt0` (`K_byte = 32`) matches plain tying identically (`0.00 pp`, `−0.000` BPB, `p_raw = 0.74560`); `byte:tmt0x3+swa` is `−0.011` BPB (`p_raw = 0.67753`).
  2. **`tied_partial_vocab_grad_decoupled` (`K_bpe = 256 / K_byte = 64, alpha = 0.15`) Live Recall (`PASS`):** **`78.22%`** on `bpe1025:tmt0x3+swa` (**`+30.37 pp`**, **`101.30%` gap recovery**, **`8/8` seeds**, `t_7 = +6.137`, `p_raw = 0.00047`, **`p_holm = 0.00189`**, `95% Paired CI [+18.67, +42.07]`).
  3. **`tied_partial_vocab_grad_decoupled` `byte:tmt0x3+swa` Prose BPB (`PASS`):** **`−0.245` BPB** (`2.716` vs `2.962` plain, `7/8` seeds lower, `t_7 = −3.289`, `p_raw = 0.01333`, **`p_holm = 0.02666`**, `95% Paired CI [−0.421, −0.069]`).
  4. **`tied_partial_vocab_grad_decoupled` `byte:tmt0` Prose BPB (`FAIL`):** **`+0.049` BPB** (`3.067` vs `3.019` plain, `5/8` seeds higher, `t_7 = +0.780`, `p_raw = 0.46113`, **`p_holm = 0.46113`**, `95% Paired CI [−0.099, +0.196]`). Because all `4` gates were required jointly, the composite criterion honestly **FAILS**.

## Non-Blocking Audit Disclosures (`0/0/0/3` Low)
1. **`L1` (Low-seed wording in report):** `docs/w31-d41-partial-vocab-high-power.md` states *"Seed `28834` is its [the gradient arm's] low point (`63.3%`...)"*, whereas on `bpe1025:tmt0x3+swa` the gradient arm's lowest seeds are `28823` (`57.8%`) and `28867` (`62.5%`). Seed `28834` (`63.3%` grad vs `55.5%` partial and `82.0%` untied) is only the partial arm's low point.
2. **`L2` (Selection & generalization caveats):** `K_byte = 32` beat `K_byte = 0` on dev by `-0.034` summed byte BPB (small noise margin; on held-out `byte:tmt0`, `K_byte = 32` matched plain identically to `0.00 pp` / `-0.000` BPB), and `tied_partial_vocab` shifted from `71.88%` dev recall to `90.62%` held-out with seed `28834` at `55.5%`.
3. **`L3` (Test coverage note):** Unit tests in `test/model/test_w31_d41_partial_vocab_high_power.py` verify gate booleans/recovery ratios and `O_EXCL`/CLI guards; end-to-end `scripts/w31_d41_report.py`, `write_json_excl`, `main()`, and numeric `p_holm` calculations were verified directly by the cross-family auditor (`df = 7, m = 4`, reproducing `0.0019` / `0.0019` / `0.0267` / `0.4611` to display precision).

## LF-Normalized SHA-256 Digest Manifest (`9867406ece34422e05ad31efe01070f08357404e`, `4/4` Verified)
- `src/tmt/runtime/w31_d41_partial_vocab_high_power.py`: `183a1cf743b5b8493822eac57a78c3f46dea2fa82677fdef9bb660ca81266a4c`
- `scripts/w31_d41_run.py`: `c403c912e8c0ffd8a8fe49d8a743dcc7391d347dd759e68e9be5d5d24b84a85a`
- `scripts/w31_d41_report.py`: `41c3a3dac3906e8f402ba06853989f195ee7528db1334f38df6ed2095647237c`
- `test/model/test_w31_d41_partial_vocab_high_power.py`: `37f6d65ae7763be277a6657d1a9ee4ebb364c2c6f93341a0b49651ea30c4c6de`
- `plan_sha256()` (freeze): `8b1e678ef9b810fd1c06f4aca56a017e5b304d045f98125be0321fb3aa66d9ec`
