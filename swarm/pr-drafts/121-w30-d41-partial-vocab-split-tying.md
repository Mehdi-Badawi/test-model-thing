> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w30-d41-partial-vocab-split-tying-v2` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `c75d712272640ecdc3b907e73cc611adb598cb29` *(report commit over freeze `776c8b6904295880eee913f9056c7f175ab74004`, base `origin/feat/w29-d41-partial-hybrid-tying` @ `bce56a1e50ef4521430f5a30b0f8720c952aee88`; `git diff --binary 776c8b6904295880eee913f9056c7f175ab74004..HEAD -- src/ test/ scripts/ docs/w30-d41-partial-vocab-split-tying-prereg.md` is `0` bytes; Wave 27–29 benchmark/prereg files untouched; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W30-D41-PARTIAL-VOCAB-SPLIT-TYING`, `claudeAgent/claude-sonnet-5-5`, **`223 passed, 0 failed, 0 skipped in 18.47s`** VPS Linux CPU; verified `8/8` LF digests, `0.0` init diff vs plain tying, `0.0` decode grad on `E[:K]`, exact `0.25x` tail gradient scaling, `count()` no double-counting, `34.74%`/`32.58%` param savings, `O_EXCL` lock, `df=4` `m=40` stats; Grok author `223 passed` Host R WSL1 `Ubuntu`)

# PR Title: `D#41`: Opt-In Partial-Vocabulary Split Weight Tying (`partial_vocab` + Tail `tied_head_alpha`)

## Summary & Held-Out Results (`(28301, 28312, 28323, 28334, 28345)`, `wall = 3,823.64 s`, `--workers 1`, `nice -n 10`, `opt_step = 320`, `df = 4`, `m = 40` Holm, `1/100` exact mismatch on `28301`)
Adds opt-in partial-vocabulary split tying (`tied_head_mode="partial_vocab"`, `untied_vocab_prefix=K`, optional `tied_head_alpha` on tail `[K..V-1]`), leaving `tie_weights=False`, plain tying, and Wave 28–29 modes strictly unchanged:

- **Parameter Savings (`>= 30%` Gate Passed):** Keeping `K = 256` on `bpe1025` leaves **`75.02%` of the vocabulary tied**, cutting parameters by **`34.74%`** (`tmt0`: `71,280 vs 109,217`; `0.816` vs `1.250 MB` param+opt) and **`32.58%`** (`tmt0x3+swa`: `73,722 vs 109,352`; `0.844` vs `1.251 MB`), at ~3 MB higher train peak than `tied_plain` (`K = 64` on `byte`, `75.10%` tied).
- **Honest Composite Primary Verdict — `FAIL` (Recall & Byte BPB Do Not Jointly Clear Holm in Either Arm):**
  - **`tied_partial_vocab` (`K = 256/64`):** Reaches **`86.41%`** `bpe1025:tmt0x3+swa` live recall vs `46.88%` plain tying and `93.12%` untied (**`85.47%` gap recovery, `+39.53 pp` on `5/5` seeds, `t_4 = +10.725`, `p_raw = 0.00043`, `p_holm = 0.01714`**, 95% Paired CI `[+29.30, +49.77]`), **but degrades mean `byte` prose BPB** (`+0.162` on `tmt0`, `4/5` higher; `+0.105` on `tmt0x3+swa`, `5/5` higher).
  - **`tied_partial_vocab_grad_decoupled` (`K = 256/64`, tail `alpha = 0.25`):** Keeps **mean `byte` prose BPB under plain tying (`−0.050` on `tmt0`, `−0.151` on `tmt0x3+swa`)** and reaches **`80.00%`** live recall (**`71.62%` gap recovery, `+33.12 pp` on `5/5` seeds, `t_4 = +4.121`, `p_raw = 0.01460`, `p_holm = 0.49643`** under `m = 40` at `n = 5`, 95% Paired CI `[+10.81, +55.44]`). Motivated the Wave 31 high-power (`n = 8, m = 4`) resolution follow-up.
  - **Wave 29 `tied_grad_decoupled` Baseline (`alpha = 0.25`):** `60.47%` (`+13.59 pp`, `29.39%` gap recovery, `4/5` seeds, `p_raw = 0.05579`, `p_holm = 1`).

## Non-Blocking Audit Disclosures (`0/0/0/2` Low)
1. **`L1`:** `write_json(..., exclusive=True)` writes directly under `'x'` mode rather than temp-file-and-rename (the `O_EXCL` lock still enforces the single-attempt guarantee against silent re-runs).
2. **`L2`:** The report wording *"Wave 27, 28, and 29 files were not edited"* refers to their benchmark/prereg/test files; shared `model.py`, `hybrid.py`, and `checkpoint.py` contain strictly additive opt-in support (`partial_vocab`, `untied_vocab_prefix`).

## LF-Normalized SHA-256 Digest Manifest (`776c8b6904295880eee913f9056c7f175ab74004`, `8/8` Verified)
- `src/tmt/model/model.py`: `aa4a370f25760adfc5a6f36a58f3c583c4898058ec5406190f0738f26fa9ed06`
- `src/tmt/model/hybrid.py`: `f81267939a22ef9fbd3af91fb6e57954887c9aa22c9f8c938b6e478c7dc27de0`
- `src/tmt/runtime/checkpoint.py`: `1a56a5ff158be089a47b2fc99e3fcb572f889a95bfd3036997f9e05927948db5`
- `src/tmt/runtime/w30_partial_vocab_split_tying_benchmark.py`: `cb020dab49308ceb911d04902f5e10e4caafaf1f753fb49a2da97f12fd3eeaa8`
- `test/model/test_w30_partial_vocab_split_tying.py`: `d176966d266db2f5472b0b37ddcc15379922a6e344307166d3359069351c16a7`
- `scripts/w30_d41_digests.py`: `2167a4e96d09865c95350db488b1cc9a57d4d2a9fcf021ce7a88be0a489a0359`
- `scripts/w30_d41_report.py`: `ee5910217202afbc7f03248fd0aeb22f04e159eb53eb8b80ddda4620ac3b08ae`
- `docs/w30-d41-partial-vocab-split-tying-prereg.md`: `b7921f9b5d00fdc057d7f332f2c14f025abad4b4f9d99ac8ff91becc84fae465`
