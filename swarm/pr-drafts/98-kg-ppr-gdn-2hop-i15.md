> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/kg-ppr-gdn-2hop-i15` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `521197003749426b39a71b37216b116c9c6ca592` *(report over freeze `0b082d41fe48641ac98d48c9d9df72057abeb5ed`, stacked on `origin/feat/gdn-cms-block` `62e0a46107b8bcadef1b71fd180e1927d38dae5e`; `git diff --binary 0b082d41fe48641ac98d48c9d9df72057abeb5ed..HEAD -- src/ test/` is `0` bytes; post-freeze adds ONLY `docs/kg-ppr-gdn-2hop-i15.md`; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0` blockers)** (`R-AUDIT-NEON-I15-KG-PPR-GDN-2HOP`, `antigravity/gemini-4-neon`, **`0` Critical / `0` High / `0` Medium / `2` Low**, **`117 passed in 9.82s`** Host R WSL1 CPU; author run **`117 passed in 5.39s`**; all `24` paired Student-t `df=4` + Holm-Bonferroni contrasts independently verified to `<= 4.16e-16` CDF parity)

# PR Title: Partner `I#15` LayerNorm-Scaled Gated KG-PPR Reinjection on `TMT0` & `GDN` (`docs/kg-ppr-gdn-2hop-i15.md`)

## Summary & Held-Out Results (`5` Fresh Seeds: `7501, 7512, 7523, 7534, 7545`, `0/24` Holm Wins — Honest Negative/Diagnostic)
Evaluating LayerNorm-scaled, zero-initialized residual gating (`layer_norm_kg`) for Personalized PageRank KG reinjection across `TMT0` and `GDN` on held-out seeds `(7501, 7512, 7523, 7534, 7545)` yields **zero Holm-significant improvements (`0/24` contrasts)**:

| Architecture | Mode | 1-Hop | 2-Hop | Revised | Prose BPB |
|---|---|---:|---:|---:|---:|
| `TMT0` | `weight_only` | `0.900` | `0.050` | `0.900` | `9.517` |
| `TMT0` | `flat_rag` | `1.000` | `0.000` | `1.000` | `17.285` |
| `TMT0` | `kg_ppr_naive_add` | `0.950` | `0.000` | `1.000` | `12.964` |
| `TMT0` | `kg_ppr_ln_gated` | `0.975` | `0.000` | `0.983` | `14.325` |
| `GDN` | `weight_only` | `0.875` | `0.050` | `0.833` | `9.944` |
| `GDN` | `flat_rag` | `1.000` | `0.000` | `1.000` | `11.489` |
| `GDN` | `kg_ppr_naive_add` | `0.900` | `0.000` | `1.000` | `9.379` |
| `GDN` | `kg_ppr_ln_gated` | `0.925` | `0.050` | `1.000` | `8.817` |

- **2-Hop Does Not Replicate:** Dev seeds `(11, 22, 33)` picked `alpha = 0.85, two_hop_weight = 2`, yet held-out `TMT0` gated 2-hop was `0.000` on all `5/5` seeds and `GDN` gated 2-hop paired difference vs `weight_only` was `0.000` (audit notes `MARKER_G` / 2-hop pairs are never trained in phases 1–2, leaving 2-hop at chance `1/12`).
- **GDN Stability & Negative Scalar Gates:** At `dim=32, 1L, 2-step`, `kg_ppr_naive_add` stayed finite on all `5/5` seeds (`1.000` revised), so LayerNorm cannot be credited with preventing a collapse that did not recur here. Unconstrained signed `scale` gates finished negative in `4/5` `GDN` and `2/5` `TMT0` runs. Two raw `p < 0.05` contrasts (`GDN` revised vs `weight_only` `+0.167`, `raw p = 0.047 -> Holm p = 1.000`; `GDN` BPB vs `flat_rag` `-2.672`, `raw p = 0.010 -> Holm p = 0.235`) did not survive Holm correction, while `TMT0` gated prose BPB sat `+4.808` above `weight_only` (CI spans `0`).

## Verification & Non-Blocking Low Findings (`0/0/0/2`)
- **Cross-Family Audit (`R-AUDIT-NEON-I15-KG-PPR-GDN-2HOP`):** **`PASS WITH FINDINGS` (`0/0/0/2`, `0` blockers)**, **`117 passed in 9.82s`** on Host R WSL1 CPU (author run **`117 passed in 5.39s`**). Verified exact `0`-byte `src/ test/` diff vs `0b082d41`, `0` `.local` emails, empty `git ls-files runs`, zero PII/local paths, bit-exact `gate = 0` parity, and `24`-test Holm math (`<= 4.16e-16` CDF match).
- **LF-Normalized / Git-Blob SHA-256 Digests (`0b082d41fe48641ac98d48c9d9df72057abeb5ed`):**
  - `src/tmt/model/kg_ppr.py`: `7c0e5b3f5641a90e74b2c25480ca0822bc38048ec492c1de1d6cef249837758a`
  - `src/tmt/model/blocks.py`: `fea37f67a488dce0815073d5324c4c3c7bd1018025eb5f872dbbf616b95a2417`
  - `src/tmt/model/model.py`: `08f7f71be6e459dfce23e6841260bfc018025a6da6ed9d15896770f4c1d71aa4`
  - `src/tmt/model/modern_blocks.py`: `ad1cd73bf0cfe3fb824d1dc15c159cc308b2881e40643268b3b545dad9b7b0b9`
  - `src/tmt/runtime/kg_ppr_protocol.py`: `ebafd64587f23911d1892f75d0e0d5ff69d9ce848dc1d90e42e120b9344960bd`
  - `test/model/test_kg_ppr.py`: `3f5fd22efb2088b5177ba895f353156d0056f0120ff5e2cb67e3fbac44547a8d`
- **Disclosed Non-Blocking Low Notes (`L1–L2`):**
  - `L1`: `docs/kg-ppr-gdn-2hop-i15.md` prints raw CRLF working-tree digests (`cd2952c1...`) rather than the LF git-blob digests listed above (`0B` code diff confirmed).
  - `L2`: `test_seed_and_attempt_guards` in `test/model/test_kg_ppr.py` creates gitignored directories under `runs/kg-ppr-gdn-2hop-i15/guard-unit/` rather than `tmp_path`, leaving empty gitignored directories behind.
