> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/integrated-cl-suite-v2` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/modular-tbptt-cl-matrix` `70fe692`)*
> - **Commit SHA:** `9cb60183f1a7c2cb4861b482e9f7def2cee71d12` *(pushed on `origin`)*
> - **Cross-Family Audit Verdict:** **APPROVED WITH RESERVATIONS** (`R-AUDIT-CLAUDE-INTEGRATED-CL-SUITE`, `claudeAgent/claude-sonnet-5-5`, `0` Critical / `0` High / `1` non-blocking Medium disclosure / `7` Low — *"None of them blocks merging"*)

# PR Title: Add unified multi-seed CLI continual-learning suite across 5 architectures, TBPTT, and Modular Adapter (`cl-suite`)

## Summary
- Adds `tmt cl-suite` (`src/tmt/runtime/cl_suite.py`) delivering a single reproducible CLI benchmark (`135` rows across `27` `(architecture, method)` configs × `5` seeds `11..55` in `227.28 s`, `32` warmup updates / `4,096` tokens + `16` shift updates / `2,048` targets at `(B, T) = (16, 8)`) across all 5 core architectures (`tmt0`, `tmt1`, `gdn`, `cms`, `titans`), plus `TMT0 + TBPTT (K=8)` and detachable `Modular Adapter`.
- Fixes MLX frozen-recurrent double-counting (`cl_suite.py:201-213`): `parameter_bytes` uses `trainable_parameters()` and `recurrent_bytes` uses `snapshot()`, reconciling `memory_bytes == sum(memory breakdown)` across every row (e.g., `102,665` total adapter params = `99,585` base + `3,080` adapter; `32,768 B` frozen recurrent vs `~231 KB` Online).

## Held-Out `5`-Seed Matrix (`seeds=[11..55]`, Updated Recall Mean +/- SD %)
| Architecture | Online (%) | 1:1 CE Replay (%) | Uniform KL (%) | Plain LwF (%) | Selective LwF (%) |
|---|---:|---:|---:|---:|---:|
| `TMT0` | **`88.8 +/- 10.3`** | `35.0 +/- 17.5` | `22.5 +/- 13.0` | `71.2 +/- 11.4` | **`82.5 +/- 16.2`** |
| `TMT1` | `83.8 +/- 13.0` | `32.5 +/- 19.0` | `16.2 +/- 15.7` | `75.0 +/- 7.7` | `81.2 +/- 12.5` |
| `GDN` | `65.0 +/- 16.3` | `46.2 +/- 8.4` | `31.2 +/- 13.3` | `41.2 +/- 14.4` | `51.2 +/- 17.9` |
| `CMS` | `70.0 +/- 5.2` | `33.8 +/- 13.7` | `23.8 +/- 8.1` | `50.0 +/- 0.0` | `61.2 +/- 14.3` |
| `Titans` | `16.2 +/- 5.6` | `0.0 +/- 0.0` | `0.0 +/- 0.0` | `10.0 +/- 9.5` | `12.5 +/- 9.9` |

- **`TMT0` Ablations:** `TBPTT (K=8)` **`90.0 +/- 9.5%`** updated; detachable `Modular Adapter` `17.5 +/- 19.0%` attached with **exact `0.0` detach forgetting & exact `array_equal` base parameter restoration across all `5/5` seeds**.

## Diff Scope vs `70fe692`
- `10` files changed (`+700` insertions, `-15` deletions): `docs/integrated-cl-suite-v2.md`, `src/tmt/cli/{cli,commands,handlers}.py`, `src/tmt/commands.md`, `src/tmt/runtime/{cl_benchmark,cl_suite,consolidation,scaled_archs}.py`, `test/runtime/test_cl_suite.py`.
- Zero tracked `runs/`, zero PII/local paths/emails/secrets.

## Verification
- **Full Pytest Suite:** `258 passed in 147.83s` (Host R WSL1 CPU, independent Claude audit `R-AUDIT-CLAUDE-INTEGRATED-CL-SUITE`; author run `107.87s`).
- **Independent Full-Suite CLI Re-Run:** Re-executed full default `tmt cl-suite` independently (`323.2 s` on Host R WSL1) and matched **ALL `26` non-wall columns of ALL `27` rows** in `docs/integrated-cl-suite-v2.md:50-76` bit-for-bit, verifying `0` prompt overlap on all `5` seeds, detached LwF masks, wake invariant, and `5/5` exact adapter detach.

## Audit Disclosures (Non-Blocking `M1` + `L2–L8`)
1. **Shift-data epoch difference (`M1`, disclosed up front):** The shift corpus has `64` documents. Under `16` optimizer updates (`128` document-lane slots, `cl_suite.py:70-72,113`), `Online` and `LwF` make **2 passes (2 epochs)** over the shift documents, whereas `1:1 CE Replay` and `Uniform KL` make **1 epoch of shift + 1 epoch of prior**, explaining part of `Replay`/`Sleep` vs `Online` updated-recall gaps under matched `2,048` optimizer targets. *(Optional 1-sentence doc note if polished further.)*
2. **Low notes (`L2–L8`):** Wall time varies with host hardware (`227.28 s` vs `323.2 s`); `test_real_cli_report_and_determinism` exercises a compact `1L, dim=16` config (default `27`-config suite verified manually); `score_split` template check (`Rave code -> <name>`) isolates template phrasing rather than underlying facts (disclosed at `:17`); minor table label naming (`TMT0 + TBPTT` vs `tmt0 + TBPTT (K=8)`, "135 trials" = 135 rows); bare `cl-suite.json` default path outside gitignored `runs/`; non-atomic JSON/MD report write; `cli.py:14-19` missing-distribution guard enables `PYTHONPATH` test runs.
