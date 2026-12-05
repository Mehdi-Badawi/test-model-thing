> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `d3534d4e663b200341e60137c9b6b14b284d58b9` *(1-file report-only child of freeze `af689758510c10375eb2aebeffb739212b059f72`, certified Showcase base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; exact `6`-file Showcase diff; exact `1`-file freeze diff; `0`-byte diff on prereg/model/runtime/script/test vs freeze; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`10/10`, `0 Blocker / 0 Major / 0 Minor / 0 Info`)** (`VPS-AUDIT-CODEX-W64`, `mcp:d0876575-3614-4cb3-82b1-8ab5bcfc48d4`, `codex/gpt-6.2-sol medium serviceTier=default`, live `--mode audit` `exit 0` against VPS `/var/tmp` evidence pins max error `1.11e-15`, independent stdlib recompute of all `48` cells + `96` recall + `12` prose Holm tests max error `6.11e-15` raw / `2.89e-15` Holm, exact `controls_sha256` two-worker replay, real CPython 3.14 SIGTERM-ignoring worker teardown `5/5`, frozen `qk_scale=4.0` `0.0` future-token influence & `1.19e-6` max streaming-vs-sequence diff, W63 `val_id` bitwise parity, `78 passed` under both `umask 0077` and `umask 0022`, `test/model/test_model.py::test_optimizer_traces_once 1 passed`, and **`4,838 passed, 0 failed, 0 skipped` in `20m 27s`** natively on Linux VPS CPU)

# PR Title: `D#41 × D#49 × I#48 × D#52`: 6-Coord Value-Identity Residual & Causal 1-Step Lagged Tied-Init QK Addressing in Real `V = 1,025` BPE + Tied `ResHead` (`1,000` Updates, `qk_scale = 4.0`, `n = 8`)

## Summary & Held-Out Results (`(10006001, 10006012, 10006023, 10006034, 10006045, 10006056, 10006067, 10006078)`, `n = 8`, `df = 7`, `1,947.4 s <= 2,400 s` [proj `1,875.7 s`], `1,000` Updates, `qk_scale = 4.0` selected on dev `8888001..8888023`)
Wave 64 (`feat/w64-d41-d49-i48-d52-val-id-lag-tied-qk`) tests a 2×2 factorial (`val_id × lag_tied_qk`) at strictly matched **`16,988` parameters** across all four Soft-KV arms (`val_id`: `h[..., :6] + self.v(h)` and `pad(read_vec, +8) + self.out(read_vec)` matching W63 `543221fc` bitwise; `lag_tied_qk`: writing the causal 1-step lagged key with the current value and gate, masking the `t=0` write, and initializing the query as the current key plus a zero-initialized trainable projection at dev-selected `qk_scale = 4.0` over `1,000` updates):
1. **Honest Negative Result Isolating Soft-Write Distractor Decay Over Key-Query Saddle Alignment:** Joint `reshead_soft_kv_s16_val_id_lag_tied_qk` averaged **`25.12%`** beyond-window recall (`-0.002 pp` vs `w60_ref`'s `25.12%`, `-0.193 pp` vs `pure_gdn_untied`'s `25.32%`, both `Holm p = 1`, `8/8 < 40%`), missing the recall clauses of the preregistered joint gate. `reshead_soft_kv_s16_val_id` alone averaged `27.24%` (`+2.1 pp`, `7/8 < 40%`, `Holm p = 1`) and `reshead_soft_kv_s16_lag_tied_qk` averaged `25.38%` (`8/8 < 40%`), while the supervised oracle `sup_inplace_s16_reshead` scored `100.00%` (`0/8 < 40%`). Together with Wave 63, this isolates soft-write distractor decay (`(1 - g/16)^L`) across 16 slots rather than key-query saddle alignment as the remaining dominant bottleneck.
2. **Prose BPB Preservation & Associative State Disclosure:** Joint `reshead_soft_kv_s16_val_id_lag_tied_qk` achieved the best prose BPB across all six arms at **`3.36124 BPB`** (passing both one-sided 90% prose upper bounds: **`-0.19740 BPB`** vs `pure_gdn_untied` and **`+0.02466 BPB`** vs `reshead_soft_kv_s16_w60_ref`). The report transparently discloses the **`1,593 B` vs `1,528 B` (`+65 B`)** associative streaming state delta required to carry the lagged previous key vector on `lag_tied_qk` arms (`16,988` matched params across all four Soft-KV arms; controls max untrained recall `34.34% <= 45%`).

### Held-Out Summary Table (`n = 8`, `df = 7`, `1,000` Updates, `qk_scale = 4.0`, `10006001..10006078`)
| Arm | Params | Assoc. Bytes | `25–156` Recall | Prose BPB | Seeds `< 40%` |
|---|---:|---:|---:|---:|---:|
| `pure_gdn_untied` | `31,087` | `0` | `25.32%` | `3.58838` | `8/8` |
| `reshead_soft_kv_s16_w60_ref` | `16,988` | `1,528` | `25.12%` | `3.38037` | `8/8` |
| `reshead_soft_kv_s16_val_id` | `16,988` | `1,528` | `27.24%` | `3.40502` | `7/8` |
| `reshead_soft_kv_s16_lag_tied_qk` | `16,988` | `1,593` | `25.38%` | `3.38374` | `8/8` |
| `reshead_soft_kv_s16_val_id_lag_tied_qk` *(primary)* | `16,988` | `1,593` | `25.12%` | **`3.36124`** | `8/8` |
| `sup_inplace_s16_reshead` *(oracle)* | `16,988` | `1,536` | **`100.00%`** | `3.43666` | **`0/8`** |

## Cross-Family Audit Verification (`APPROVED`, `10/10`, `0/0/0/0`)
- **Independent Verification (`VPS-AUDIT-CODEX-W64`):** `codex/gpt-6.2-sol medium serviceTier=default` verified exact ancestry (`e58ef9e9 -> af689758 -> d3534d4e`), `0`-byte freeze diff across all 5 frozen files, author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, zero `Co-Authored-By` trailers or `.local` emails, BOM-free LF and Git mode `100644` on all 6 files, bitwise W63 `val_id` parity, `0.0` future-token influence and `1.19e-6` max streaming-vs-sequence difference across all four Soft-KV arms at frozen `qk_scale = 4.0`, real CPython 3.14 executor SIGTERM-ignoring worker escalation & reaping in `5/5` trials, per-commit closure validation, `type(verify_published) is bool`, `--mode audit --out ''` exit `2`, live `--mode audit` (`exit 0`, byte-for-byte payload reconstruction, max Holm error `1.11e-15`), independent stdlib recomputation of all `48` cells + `96` recall + `12` prose Holm tests + both 90% prose upper bounds (max error `6.11e-15` raw, `2.89e-15` Holm), exact two-worker `controls_sha256` reproduction (`0a42463a...`), `78 passed` under both `umask 0077` & `umask 0022`, `test_optimizer_traces_once 1 passed, 4 deselected`, and **`4,838 passed, 0 failed, 0 skipped` in `20m 27s`** natively on Linux VPS CPU.

## Verified LF SHA-256 Manifest (`d3534d4e663b200341e60137c9b6b14b284d58b9`)
- **Freeze Commit:** `af689758510c10375eb2aebeffb739212b059f72` (direct child of certified Showcase `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w64-val-id-lag-tied-qk*`, live `--mode audit` `exit 0`, independent stdlib recompute max abs error `6.11e-15` raw / `2.89e-15` Holm):**
  - `journal_sha256`: `e84c2212cc16b4916b35e60228c8e24c44b948f2897e7e5833705c7d095f9a25`
  - `payload_sha256`: `1b92b80a05ce00a49a754867ae0c4d0fd650dfc478512bdc5d23a7ee8af2954e`
  - `controls_sha256`: `0a42463a6697fd936ff711b6c29fece8d544da2d71ce0c49e208ac706bfc959e`
  - `calibration_sha256`: `5d95f365c4c13ff95ab37930845d1bca2bb294a1cf404bc7c27ec1eed18d3d21`
- **Tracked HEAD Files (`d3534d4e663b200341e60137c9b6b14b284d58b9`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w64-d41-d49-i48-d52-val-id-lag-tied-qk-prereg.md`: `acd924dfc37167447dbd26fddb979de7b794a6b36122d407fda80e5e3140e6d4`
  - `docs/w64-d41-d49-i48-d52-val-id-lag-tied-qk.md`: `7ee14df1d1c3fa56cd612486d0e0bf95990ba29d449cf7e27d703e8d797a5341`
  - `scripts/run_w64_val_id_lag_tied_qk.py`: `7f5dca84d896c1d6f32610b602d1a88095cf607717cea7ba6e8d154a7cb2a51e`
  - `src/tmt/model/w64_val_id_lag_tied_qk.py`: `0da861743b31d7d4cd49165d31348d981d12d9d7694c87d67d3ba8304c5e3e6f`
  - `src/tmt/runtime/w64_val_id_lag_tied_qk.py`: `01b50e4398c6dac80c11d81558b1e9044cc85ed5770f38cbc5cbdf5d41e34fb7`
  - `test/runtime/test_w64_val_id_lag_tied_qk.py`: `58feba18a784e84ffea01eb6385a7098002282463cb1582d2a2b0a4e569038d7`
