> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/d49-hard-span-starvation` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `81fe887869e095e05f6f67d6503a01a266d9863c` *(report over freeze `dd0d62ac7407d712504c406c8abd9f449f4fe2cb`, stacked on `origin/feat/gdn-cms-block`; `git diff --binary dd0d62ac7407d712504c406c8abd9f449f4fe2cb..HEAD -- src/ test/` is `0` bytes; post-freeze adds ONLY `docs/d49-hard-span-starvation.md`; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`R-AUDIT-NEON-D49-HARD-SPAN-STARVATION`, `antigravity/gemini-4-neon`, **`0` Critical / `0` High / `0` Medium / `3` Low**, `0` blockers; **`191 passed in 6.61s`** Host R WSL1 CPU; author run `191 passed in 12.68s`; `28/28` frozen LF SHA-256 digests + combined `57bf70dc...` + protocol `93fa2551...` exact match; closed-form `df=4` Student-t + Holm math verified)

# PR Title: Partner `D#49` Non-Saturating Hard-Span Recurrence Starvation Benchmark (`GDN` mix, SMT & CMS-FFN, `docs/d49-hard-span-starvation.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `7201, 7212, 7223, 7234, 7245`, `0/14` Recall/Gap Holm Rejections — Low-Power Null)
Follow-up to `D#49` (`Goshujinsama`, `jrz97619761`) addressing Wave 24's ceiling saturation (`11/14 >= 99.5%`). Calibrated on dev `(11, 22, 33)` to an interior difficulty band (`8` keys, `8` values `12.5%` chance, forced stale overwrite before target, distractor density `0.125`, spans `32/64/96`, `1,000` steps × batch `32` × `106` tokens = `3,392,000` tokens), with `mix` on `GatedDeltaNetBlock`, `smt_step` / `GDNSMTBlock` (surprise-modulated fast-weight Titans memory, `theta <= 0.9`, `keep >= 0.99`), and `GDNCMSBlock` (`3`-level continuum-memory FFN control), parameter-matched within **`1.211%`** (`24,929–25,231` params):

| Variant | `dim` | Params | Live `@32` | Live `@64` | Live `@96` | Live (Mean) | Reset `M` (Mean) | Live − Reset `M` | Stale Rate | Local Res Norm | Global Read Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn@0.125` | 40 | 25,221 | 26.8 ± 14.7% | 29.3 ± 13.4% | 27.8 ± 17.2% | 28.0 ± 14.8% | 12.6 ± 0.7% | 15.3 ± 14.3% | 15.7 ± 3.5% | 1.70 ± 0.27 | 0.00 ± 0.00 |
| `gdn@0.125+smt` | 38 | 25,231 | 28.4 ± 15.9% | 27.3 ± 12.4% | 28.6 ± 13.3% | 28.1 ± 13.7% | 12.2 ± 1.4% | 16.0 ± 14.6% | 18.2 ± 4.1% | 0.97 ± 0.64 | 2.40 ± 0.44 |
| `gdn@0.5` | 40 | 25,221 | 53.6 ± 24.9% | 51.4 ± 21.5% | 51.8 ± 22.9% | 52.3 ± 22.8% | 13.0 ± 1.0% | 39.2 ± 23.2% | 15.1 ± 2.9% | 2.66 ± 0.94 | 0.00 ± 0.00 |
| `gdn@0.5+cms` | 38 | 24,929 | 63.5 ± 7.2% | 65.5 ± 7.4% | 63.8 ± 6.2% | **64.3 ± 6.4%** | 12.9 ± 0.6% | **51.4 ± 6.3%** | 14.1 ± 3.9% | 3.00 ± 0.59 | 1.68 ± 0.82 *(CMS)* |
| `gdn@0.5+smt` | 38 | 25,231 | 47.6 ± 17.8% | 48.8 ± 20.3% | 47.3 ± 14.5% | 47.9 ± 17.5% | 13.6 ± 1.7% | 34.3 ± 18.7% | 19.1 ± 3.5% | 2.75 ± 1.07 | 2.61 ± 0.56 |
| `gdn@1.0` | 40 | 25,221 | 62.4 ± 29.1% | 63.0 ± 25.5% | 61.9 ± 27.5% | 62.4 ± 27.2% | 13.5 ± 0.8% | 48.9 ± 27.1% | 13.9 ± 5.0% | 3.96 ± 1.39 | 0.00 ± 0.00 |
| `gdn@1.0+smt` | 38 | 25,231 | 43.0 ± 17.4% | 43.2 ± 19.5% | 42.7 ± 15.6% | 43.0 ± 17.3% | 14.0 ± 1.7% | 29.0 ± 17.4% | 19.6 ± 4.6% | 3.60 ± 1.39 | 2.92 ± 0.32 |
| `tmt0` | 44 | 24,941 | 21.3 ± 2.3% | 20.0 ± 4.5% | 18.2 ± 2.9% | 19.8 ± 2.1% | 10.6 ± 3.1% | 9.3 ± 5.1% | 18.7 ± 1.6% | 7.02 ± 0.41 | 0.00 ± 0.00 |

- **Recurrence Starvation Is Not Confirmed (Low-Power Null):** Base `gdn@1.0` averages `62.4 ± 27.2%` (`4/5` seeds `70.5%–79.5%`, seed `7223` stalled at `14.2%`, `8/35` `gdn`-family runs `<= 20%`). Across `5` paired seeds, **`0/7`** live-recall and **`0/7`** `live − reset M` gap contrasts survive Holm correction (`27–60 pp` intervals), and every point estimate points opposite starvation (`gdn` rises `28.0 -> 52.3 -> 62.4%`, `tmt0 vs gdn@1.0 = -42.60 pp` raw `p = 0.0227` / `p_holm = 0.1586`, `+SMT mix 1.0 vs 0.125 = +14.86 pp` `p_holm = 0.4877`).
- **Partial Telemetry Replication & Span Non-Replication:** Raising `mix` increased `+SMT` local residual norm (**`+1.77`** `p_holm = 0.0133` at `0.5 vs 0.125`, **`+2.62`** `p_holm = 0.0318` at `1.0 vs 0.125`) without reducing Titans read norm (`+0.22`, `+0.52`), matching Wave 24's telemetry. Wave 24's `32 -> 96` span decay did **not** replicate (recall is flat across `32/64/96` on every arm). `gdn@0.5+cms` was the only variant to learn on all `5/5` seeds (`68.1%` on seed `7223`, post-hoc observation).

## Honest Caveats & Non-Blocking Low Findings (`0/0/0/3`)
- **Author Caveats (All Disclosed in Report):** (1) Base branch lacks the D#49 v1 / Wave 24 harness (`smt_step` / `GDNSMTBlock` is this wave's own implementation; comparisons vs Wave 24 use reported numbers only); (2) `mix` precedes a trainable `out_proj` (effectively optimization-speed reparameterization under AdamW); (3) training uses `mx.vmap` BPTT rather than native `train_step`; (4) effects below `~30 pp` are underpowered at `n = 5`; (5) `runs/heldout/` JSONs are gitignored (`summary.json` `57346e14...`, `summary.md` `50dcefc6...`).
- **Audit Low Findings (`L1–L3`, `0` blockers):**
  - `L1`: Gitignored `runs/heldout/` & lock absent from clean checkout (per-seed recall/gap recomputed from report tables; telemetry norms checked algebraically against summary means).
  - `L2`: `GDNSMTBlock`/`GDNCMSBlock` inherit `GatedDeltaNetBlock.grads()` without custom traces for Titans/CMS fields (`span_starvation.py` uses `mx.vmap` BPTT).
  - `L3`: `render_markdown()` labels `global_norm` as `Titans read norm` (report clarifies `(CMS read)` manually).

## Verification, Hygiene & LF-Normalized SHA-256 Digests (`dd0d62ac7407d712504c406c8abd9f449f4fe2cb`)
- **Cross-Family Audit (`R-AUDIT-NEON-D49-HARD-SPAN-STARVATION`):** **`APPROVED` (`0/0/0/3`, `0` blockers)**, **`191 passed in 6.61s`** on Host R WSL1 CPU (author run `191 passed in 12.68s`), `0` `.local` emails, empty `git ls-files runs`, clean working tree, zero PII or local paths.
- **Frozen LF Digests (`28/28` exact match, combined `src/` + `test/` = `57bf70dcd6d7f988628c14d64ad82ee2b4138b92b8a7732db89cce15aa5f9633`, protocol = `93fa2551f19bda0c300601dff1ec32d107e6dad4d8919c5dbcb5cfbf9fbbb5a5`):**
  - `src/tmt/model/modern_blocks.py`: `4a12d2fb6301ba8518880a60b879497b87f8615869017ed7fa342ea73d424869`
  - `src/tmt/runtime/span_starvation.py`: `63c5d05e2fa99e4695066e1aa7de8dbf5d45aa82947feb139b7670fbcdac0427`
  - `test/model/test_hybrid_blocks.py`: `e18bbe18481c5d47a0a97ecdf7662dcb4d10ca57966373304ea74cef560c13a1`
  - `test/runtime/test_span_starvation.py`: `5b98e05fe689f468d583389e7853b26a8c8ac917f2d39d7551e7f7c43ca235a0`
