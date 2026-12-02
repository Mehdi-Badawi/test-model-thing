> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w27-d41-weight-tying-batch` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `97871bdcd30c6f01908621fa3761a4d1d982faa6` *(docs-only report over freeze `7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de`; built on audited [PR Draft #101](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/101-i48-hybrid-recall-headroom.md); `git diff --binary 7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de..HEAD -- src/ test/ scripts/` is `0` bytes; `0` `.local` emails across `8` commits ahead of `origin/experiments`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W27-D41-WEIGHT-TYING`, `claudeAgent/claude-sonnet-5-5`, **`153 passed in 13.65s`** VPS Linux CPU; author `R-W27-HYDROGEN-D41-WEIGHT-TYING-BATCH` `153 passed in 11.26s` Host R WSL1 CPU; `5/5` LF freeze SHA-256 digests verified)

# PR Title: Partner `D#41`: Opt-In Input/Output Weight Tying & Batched Scaling on `tmt0` vs `tmt0x3+swa` (`docs/w27-d41-weight-tying-batch.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `(26601, 26612, 26623, 26634, 26645)`, `60` Runs, `wall = 2,706.58s`)
Answering `D#41` (`reyvvon` & `jrz97619761`, `2026-12-02T11:02Z–11:06Z`), this branch adds opt-in **`tie_weights: bool = False`** on `Model` (preserving `100%` backward compatibility, zero parameter double-counting, checkpoint `save`/`load` round-trip fidelity, exact shared-weight gradient updates, and `0.0` future-token causality violation) and evaluates `untied`, `tied_iso_dim`, and width-reinvested `tied_iso_total` (`<= 3%` spread: `-0.97%` to `-0.32%`) at matched `opt_step = 320` across both byte (`V = 257`) and BPE (`V = 1,025`) on `tmt0` and `tmt0x3+swa`:

| Arm | `dim` | Params (`Enc/Dec %`) | Prose BPB | Live Recall (`1h / 2h`, Hop-1) | `B1 / B8 / B32` tok/s | `Param+Opt` MB | `B32` Peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `byte:tmt0:untied` | 48 | `34,721 (71.8%)` | `2.356 ± 0.093` | `50.16% (50.0 / 50.3, 18.1)` | `2,229 / 6,302 / 9,065` | `0.397` | `15.06` |
| `byte:tmt0:tied_iso_dim` | 48 | `22,128 (55.7%)` | `3.250 ± 0.249` | `43.59% (39.7 / 47.5, 17.8)` | `2,305 / 7,592 / 9,544` | `0.253` | `14.96` |
| `byte:tmt0:tied_iso_total` | 65 | `34,385 (48.6%)` | `2.732 ± 0.257` | `47.97% (48.1 / 47.8, 23.1)` | `1,743 / 4,855 / 6,695` | `0.394` | `19.68` |
| `byte:tmt0x3+swa:untied` | 40 | `34,329 (60.6%)` | `2.367 ± 0.119` | `99.69% (100.0 / 99.4, 99.7)` | `2,108 / 5,544 / 7,579` | `0.393` | `14.57` |
| `byte:tmt0x3+swa:tied_iso_dim` | 40 | `23,792 (43.2%)` | `2.874 ± 0.089` | `98.44% (100.0 / 96.9, 100.0)` | `2,017 / 6,078 / 7,801` | `0.272` | `14.58` |
| `byte:tmt0x3+swa:tied_iso_total` | 53 | `34,218 (39.8%)` | `2.462 ± 0.112` | `99.53% (100.0 / 99.1, 100.0)` | `1,828 / 5,057 / 6,420` | `0.392` | `16.91` |
| `bpe1025:tmt0:untied` | 48 | `109,217 (91.0%)` | `1.052 ± 0.056` | `51.72% (52.8 / 50.6, 20.0)` | `1,565 / 2,382 / 2,628` | `1.250` | `23.65` |
| `bpe1025:tmt0:tied_iso_dim` | 48 | `58,992 (83.4%)` | `0.988 ± 0.109` | `46.72% (46.6 / 46.9, 19.7)` | `1,914 / 3,716 / 4,670` | `0.675` | `23.07` |
| `bpe1025:tmt0:tied_iso_total` | 80 | `108,560 (75.5%)` | `0.980 ± 0.084` | `46.56% (44.7 / 48.4, 21.2)` | `1,188 / 1,635 / 1,414` | `1.242` | `30.87` |
| `bpe1025:tmt0x3+swa:untied` | 45 | `109,352 (85.3%)` | `1.080 ± 0.093` | `77.50% (89.1 / 65.9, 47.5)` | `1,393 / 3,168 / 3,704` | `1.251` | `25.00` |
| `bpe1025:tmt0x3+swa:tied_iso_dim` | 45 | `62,202 (74.2%)` | `1.019 ± 0.109` | `55.78% (62.2 / 49.4, 21.2)` | `1,441 / 3,400 / 3,753` | `0.712` | `24.76` |
| `bpe1025:tmt0x3+swa:tied_iso_total` | 73 | `108,962 (68.7%)` | `1.051 ± 0.059` | `59.38% (65.9 / 52.8, 35.3)` | `1,237 / 2,239 / 2,382` | `1.247` | `30.04` |

- **Parameter & Throughput Wins (`tied_iso_dim` vs `untied`):** Cuts parameters by `-30.69%` to `-45.99%` (`bpe1025:tmt0` `109,217 -> 58,992`, enc/dec share `91.0% -> 83.4%`), lifts `bpe1025:tmt0` `B8` throughput `+56.0%` (`2,382 -> 3,716 tok/s`, `p_holm = 0.04585`) & `B32` `+77.7%` (`2,628 -> 4,670`, `5/5`, `p_raw = 0.01451`, `p_holm = 0.08708`), cuts param+opt memory `1.250 -> 0.675 MB`, and reduces `B32` peak memory (`23.65 -> 23.07 MB`, `p_holm = 0.00000`).
- **Honest Tradeoffs & Negatives:**
  - Under byte vocab (`V = 257`), plain tying degrades `tmt0` prose BPB (`+0.894`, `p_holm = 0.02724`, `5/0/0`) and `tmt0x3+swa` (`+0.507`, `p_raw = 0.00379`, `p_holm = 0.05679`).
  - Under `bpe1025`, BPB is statistically neutral (`1.052 -> 0.988`, `1.080 -> 1.019`, NS), while `bpe1025:tmt0x3+swa` live recall drops `-21.72 pp` (`77.50% -> 55.78%`, `0/5/0`, `p_raw = 0.03678`, `p_holm = 0.44132`).
  - Reinvesting saved params into wider trunks (`tied_iso_total`) fails to beat `untied` on BPB or recall, significantly slows `B32` across all `4` panels (`p_holm <= 0.03156`), and raises peak memory (`+2.33` to `+7.22 MB`, `p_holm <= 0.00002`).
  - `tmt0x3+swa:untied` keeps a decisive recall lead over `tmt0:untied` (`+49.53 pp` byte live `p_holm = 0.00173`; `+36.25 pp` `bpe1025` 1-hop `p_holm = 0.02354`).

## Honest Limitations & Non-Blocking Audit Findings (`0 Critical / 0 High / 0 Medium / 2 Low`)
1. **Low (`L1` — Comparison count typo in H4):** `docs/w27-d41-weight-tying-batch.md` H4 says `iso-total` degrades throughput *"across 7 of 8 comparisons"*; tables show `4/4` at `B=32` and `2/4` at `B=8` (`6/8`), with `7/12` only if including end-to-end training throughput. The `-15.3%` to `-46.2%` (`p_holm <= 0.03156`) `B=32` range is exact.
2. **Low (`L2` — Cosmetic host pytest path):** Doc example prints Host R's `/root/tmt-venv-cpu/bin/pytest` path (VPS runs `/home/clresearch/tmt-venv-cpu/bin/pytest`, passing all `153` tests identically).

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de`)
- **Cross-Family Audit (`VPS-AUDIT-CLAUDE-W27-D41-WEIGHT-TYING`):** **`PASS WITH FINDINGS` (`0/0/0/2`, `0` blockers)**, **`153 passed in 13.65s`** VPS Linux CPU (`HEAD == 97871bdcd30c6f01908621fa3761a4d1d982faa6`, `0B` diff `7cbc0f00..HEAD` in `src/ test/ scripts/`, `0` `.local` emails, `0` tracked `runs/`).
- **LF Git-Blob & Disclosed SHA-256 Digests (`git show 7cbc0f008bfdd76a1c0b3959b72e3fdf15a5f3de:<path> | sha256sum`):**
  - `src/tmt/model/model.py`: `acf27292baf3eb3ef56976fbeb65257e7139027892cd8bcef2787e0de1dc8e58`
  - `src/tmt/model/hybrid.py`: `616eafaad119b5dfc1b76ba092b6eaa0c0059a7ecfda359272d33cd4b284a8e6`
  - `src/tmt/runtime/checkpoint.py`: `a253332e33d2d768686174b711801f6cebd18ea309e68e9bcb68598dcdbbb3d4`
  - `src/tmt/runtime/w27_weight_tying_benchmark.py`: `6c965286b70bb57c6df28cfd426ec89691c954f8b6df3b97800348a5c6c2e6f6`
  - `test/model/test_weight_tying.py`: `ceb0ca0cd8aa379c019dc2101359bc83acbb7ca63cba03b880ee556cb2d69e46`
  - Gitignored `runs/held_out_w27_d41_weight_tying.json` *(original host)*: `3385ccbaa6fc540848740704185163341730273e6a88742040fe278bb45a1f3d`
