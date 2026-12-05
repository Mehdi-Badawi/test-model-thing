> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w72-d56-d49-rnn-blocks-titans-benchmark` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `9b1604f51c726113b1ee0aa0d8ee73a347faea67` *(1-file report-only child directly over immutable freeze `a3469b848cc66a2899dd1155a6377ab2309c6419`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`8.5/10`, `0 Blocker / 0 Major / 2 Minor / 2 Info`)** (`VPS-AUDIT-CLAUDE-W72`, `mcp:6110b490-5834-44ce-9a7c-71ba3e676a8c`, `claudeAgent/claude-sonnet-5-5 medium`, **`4,781/4,781` passed under `nice -n 15`**; `21/21` W72 pytest under `umask 0077` & `0022`; `test_optimizer_traces_once` passed; in-process `audit_journal()` `cells=48, controls=18, max_error=1.1796119636642288e-15` verifying byte-identical report [disclosing `m2` branch check below]; `--mode audit --out ''` `exit 2`; independent stdlib Simpson recomputation `< 2e-10` relative error across all `22` paired tests matching `5/22 < 0.05`)

# PR Title: `D#56 × D#49 × D#41`: Matched-Parameter Benchmark of Recurrent Blocks & Titans (`tmt0`, `gdn`, `minGRU`, `mamba2_ssd`, `titans_mac`, `gdn_titans_cms`) on Real `V = 1,025` BPE Prose, Beyond-Window Recall & Throughput (`n = 8`)

## Summary & Honest Held-Out Results (`(10014001..10014078)`, `n = 8`, `df = 7`, `1,066.58 s <= 2,400 s`, `23,885–23,905` Trainable Params)
Wave 72 (`feat/w72-d56-d49-rnn-blocks-titans-benchmark`) benchmarks six parameter-matched causal block families (`tmt0_block`, `gdn_block`, `mingru_block`, `mamba2_ssd_lite`, `titans_neural_mem`, `gdn_titans_cms_hybrid`) on real `V = 1,025` BPE prose, 160-token beyond-window recall, `live M - reset M` memory ablations, state footprint, and CPU throughput (`B = 1` / `B = 16`) with `18/18` causal controls measuring exact `0.0` future-token influence:

| Arm | Params | State Bytes | Prose BPB | Recall | Reset | Live − Reset | `B=1` tok/s | `B=16` tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `23,885` | `80` | `3.6462` | `.2565` | — | — | `1,033` | `13,118` |
| `gdn` | `23,905` | `256` | `3.4902` | `.2624` | — | — | `848` | `10,655` |
| `minGRU` | `23,905` | `80` | `3.4784` | `.2604` | — | — | `1,197` | `13,218` |
| `mamba2_ssd` | `23,905` | `256` | `3.4726` | `.2594` | — | — | `775` | `10,065` |
| `titans_mac` | `23,886` | `512` | `3.4932` | `.2611` | `.2572` | `+0.0039` | `655` | `8,650` |
| `gdn_titans_cms` | `23,886` | `540` | `3.5127` | `.2510` | `.2490` | `+0.0020` | `372` | `5,217` |

1. **Five Significant Prose BPB Contrasts vs `tmt0` (`5/22` Holm-Significant):** All five modern recurrent/Titans architectures (`gdn`, `minGRU`, `mamba2_ssd`, `titans_mac`, `gdn_titans_cms`) outperformed the fixed-decay trace + per-token readout `tmt0` baseline by `0.13–0.17 BPB` (`Holm p` `1.7e-5` to `1.1e-4`), while remaining statistically indistinguishable from one another on prose BPB after Holm correction.
2. **Recall Floor & Unresolved Titans Memory Ablations (`Holm p = 1`):** Under the matched `90`-update / `360`-episode budget, recall sat near 4-way chance (`0.251–0.262`) across every arm. Consequently, both Titans `live M - reset M` fast-memory ablations (`+0.0039`, `p = 0.66`; `+0.0020`, `p = 0.59`; `Holm p = 1.0`, `~1 pp` SE) could not detect a fast-memory effect at this compute budget — directly motivating non-degenerate follow-up **Wave 74 (`VPS-W74-CLAUDE`)** with a mandatory `>= +15 pp` `live M - reset M` dev gate.
3. **Throughput / Footprint Reference:** `minGRU` delivered the fastest CPU throughput (`1,197 tok/s` at `B=1`, `13,218 tok/s` at `B=16`) with an `80`-byte recurrent state, whereas `gdn_titans_cms` carried `540` state bytes (`372` / `5,217 tok/s` under two-worker CPU contention).

## Audit Findings & Controls (`PASS WITH FINDINGS`, `8.5/10`, `B0 / M0 / m2 / I2`)
- **Non-Blocking Findings (`VPS-AUDIT-CLAUDE-W72`):**
  - `m1`: Recall training budget (`90` updates / `360` episodes) left recall at `0.251–0.262` chance floor across all arms, leaving the Titans memory ablation unresolved (no pre-freeze recall-above-chance dev gate; cleanly disclosed).
  - `m2`: `lineage()` in `scripts/run_w72_rnn_blocks_titans_benchmark.py` checks a hard-coded branch name (`feat/w72-d56-d49-rnn-blocks-titans-benchmark`), causing CLI `--mode audit` on `audit/*` worktrees to exit `2`; in-process `audit_journal()` verified `max_error = 1.1796119636642288e-15` and byte-identical report output.
  - `I1`: Naming note — the `25–64` lag band overlaps the `48`-token prose window (while the `65–128` and `129–156` bands are strictly beyond window; fixed 160-token boundary omission of lag `159` applied pre-freeze and documented in prereg).
  - `I2`: CPU throughput measured under 2-worker contention (treat throughput ratios as indicative).

## Verified LF SHA-256 Manifest (`9b1604f51c726113b1ee0aa0d8ee73a347faea67`)
- **Freeze Commit:** `a3469b848cc66a2899dd1155a6377ab2309c6419` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w72-rnn-blocks-titans-benchmark/*`, `0700` dir, `0400` files, `max_error = 1.1796119636642288e-15`):**
  - `lock.json`: `ca9572c5aa2adddbb07fd8ac5759457879ee5362d789d424ddf7030a3f0edb5b`
  - `journal.jsonl`: `30f23666fd75cb3ce159c85ed91c3084e9c23a88b7b84da29bc14e2db7a74c62`
  - `controls.json`: `232b070fdf73df971c1eaed7444e4479f67fefb3fc58f83db5b686e2cba88bca`
  - `payload.json`: `cd0677562d5791acf4a79a457a4c0609f9ea96f3c79eee93d8e0777dc8fd1590`
- **Tracked HEAD Files (`9b1604f51c726113b1ee0aa0d8ee73a347faea67`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w72-d56-d49-rnn-blocks-titans-benchmark-prereg.md`: `da4391ea7ddf4585d2360de89c20b6790b5655ebdcc0dada71994a1bf6a4f50d`
  - `docs/w72-d56-d49-rnn-blocks-titans-benchmark.md`: `e73d633f1daa4b3a728f86407756ab4093a92925d9140022a67681739a896059`
  - `scripts/run_w72_rnn_blocks_titans_benchmark.py`: `bd7e3ed5ead6a3a5263663f9fc7ddd85fcca7411521ce17f134b21744bff782b`
  - `src/tmt/model/w72_rnn_blocks_titans_benchmark.py`: `5166f06676c0f55da7f8d28f409864f4cc2c34974a6174e1cdbae4746c5028e3`
  - `src/tmt/runtime/w72_rnn_blocks_titans_benchmark.py`: `ad90c91f2f2f7cfa27350a1d03cf9bffcb10fb0666ccc9db8222bf6696cb45b9`
  - `test/runtime/test_w72_rnn_blocks_titans_benchmark.py`: `a251e52f369244bad584153e9177f5648cc477c5fdca99c8b2b19289ac72ebb1`
