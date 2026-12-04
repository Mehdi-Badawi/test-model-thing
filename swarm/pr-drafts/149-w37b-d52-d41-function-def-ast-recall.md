> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w37b-d52-d41-function-def-ast-recall` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `b577dec2e9cf904714b7a13c05399b6389df47e5` *(Verification Note 4 remediation over `cb1b2bf97e3e60442717bcbadbb0001334e2f0e6` and freeze `565896b72bc92bf8763a5ab47c6799945878c507`, based on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d`; `6` Wave 37b files added, `0`-byte diff on Showcase; `0`-byte freeze diff on `docs/w37b-d52-d41-function-def-ast-recall-prereg.md` and `src/tmt/model/w37b_function_ast.py`; `0`-byte diff vs `cb1b2bf9` on `scripts/run_w37b_function_def_recall.py` and `src/tmt/runtime/i48_benchmark.py`; report lines `1..243` LF SHA-256 `7cbdbc34ae55fb6ee4eb763f7be173177ae4d2836f9ed31a6fd17171f8978ad5` and lines `1..342` `db5efbeda5acb00aceaf503ea4ed7c34df2dda4711fe59b7ea6ee01f9c3eb9df` preserved byte-for-byte; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `9.5/10`, `0` blockers)** (`VPS-REAUDIT4-CLAUDE-W37B-D52-D41-FUNCTION-DEF-AST`, `mcp:launch:9b55ac44eb0b3dcc71263af78fa00225048c3d382d5c7e5cba97309c1bbd5ee3`, `claudeAgent/claude-sonnet-5-5`, **`1817 passed in 730.24s (0:12:10)`** natively on Linux VPS CPU, plus `355 passed` under BOTH `umask 0077` `66.80s` & `umask 0022` `67.82s` VPS, and exhaustive `n = 3, 4, 5` ground-truth model enumeration confirming exact scorer polytope with `0` false accepts and `0` false rejects)

# PR Title: `D#52 × D#41`: Made-Up Python Function-Definition Recall, AST Validity & Semantic Equivalence (`internal_robin_kv` `0.927–0.970`, `1.000` AST, `Holm p < 0.0001`, `n = 8`)

## Summary & Held-Out Results (`(9371001, 9371012, 9371023, 9371034, 9371045, 9371056, 9371067, 9371078)`, `n = 8`, `df = 7`, `796.4 s` / `13.3 min`)
Wave 37b (`feat/w37b-d52-d41-function-def-ast-recall`, replacing retired Wave 37a) evaluates three-byte greedy continuation of made-up Python function definitions across `4` parameter-matched arms (`37,354–37,487` parameters, `0.36%` spread; `base = 20,976`, `reader = 16,450`; `4` workers at `nice 10`; `768` probes per load/cell = `8` seeds × `3` beyond-window lags `48, 72, 96` measured from operator × `32` probes):
1. **Bank Arms vs Dense Baselines (`Holm p < 0.0001`, `8/8` Seeds):** Both bank arms (`internal_robin_kv` semantic equivalence **`0.927–0.970`**; `summary_tree_kv` semantic **`0.832–0.874`**) beat both dense arms (`base_recurrent` **`0.073–0.103`**, `context_swa` **`0.073–0.092`**, chance `0.083` for `12` bodies) on `recall`, `semantic_equiv`, and `bpb` in every `load × cell` combination (`Holm p <= 0.0002`, `8/8` seeds in every contrast). *(Per Note 1 M1 disclosure, bank arms share `100` backbone updates with dense arms while adding a trained 16-slot sparse backbone and reader updates; comparison measures the full bank architecture+recipe vs dense at matched parameters.)*
2. **Wave 37a Fix (`internal_robin_kv` Stop-Byte Storage):** Storing the stop byte with the operator and digit yields `96.7%–100.0%` termination, **`1.000` AST validity**, and `semantic_equiv == recall` in all four load/cell combinations.
3. **Robin vs Summary (`BPB` Significant, Recall/Semantic Unresolved):** `internal_robin_kv` achieves **`-0.316 to -0.438` lower BPB** across all four combinations (`8/8` seeds, `Holm p = 0.0002` to `0.0084`), while semantic equivalence (`+0.068 to +0.104`) and recall (`+0.038 to +0.060`) leave `Holm p >= 0.40` (non-significant). At load `0.40`, `internal_robin_kv` shows `15.17%` final valid-slot code occupancy (`1,373 / 9,053`) vs `5.49%` (`1,348 / 24,576`) for `summary_tree_kv` (`Holm p < 0.0001`; note different denominators per Note 1 L7).

### Held-Out Seed-Mean & Pooled Table (`n = 8`, `df = 7`, `768` Probes per Row)
| Load | Cell | Arm | Recall (Seed / Pooled) | AST Valid | Semantic Equiv (Seed / Pooled) | Terminated (Pooled) | BPB (Seed Mean) | Bank Hit (Pooled) | Acc \| Hit (Pooled) | Pointer OK (`n=768`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `unrevised` | `base_recurrent` | `0.082 / 0.082` | `1.000` | `0.082 / 0.082` | `1.000` | `1.280` | `n/a` | `n/a` | — |
| `0.0` | `unrevised` | `context_swa` | `0.092 / 0.092` | `1.000` | `0.092 / 0.092` | `1.000` | `1.262` | `n/a` | `n/a` | — |
| `0.0` | `unrevised` | `summary_tree_kv` | `0.908 / 0.908` | `0.965` | `0.874 / 0.874` | `0.875` | `0.635` | `1.000` | `0.908` | `768` |
| `0.0` | `unrevised` | `internal_robin_kv` | **`0.964 / 0.964`** | **`1.000`** | **`0.964 / 0.964`** | **`1.000`** | **`0.215`** | `1.000` | `0.964` | `750` |
| `0.0` | `revised` | `base_recurrent` | `0.073 / 0.073` | `1.000` | `0.073 / 0.073` | `1.000` | `1.281` | `n/a` | `n/a` | — |
| `0.0` | `revised` | `context_swa` | `0.073 / 0.073` | `1.000` | `0.073 / 0.073` | `1.000` | `1.264` | `n/a` | `n/a` | — |
| `0.0` | `revised` | `summary_tree_kv` | `0.910 / 0.910` | `0.962` | `0.866 / 0.866` | `0.868` | `0.642` | `1.000` | `0.910` | `768` |
| `0.0` | `revised` | `internal_robin_kv` | **`0.970 / 0.970`** | **`1.000`** | **`0.970 / 0.970`** | **`1.000`** | **`0.204`** | `1.000` | `0.970` | `754` |
| `0.4` | `unrevised` | `base_recurrent` | `0.103 / 0.103` | `1.000` | `0.103 / 0.103` | `1.000` | `1.257` | `n/a` | `n/a` | — |
| `0.4` | `unrevised` | `context_swa` | `0.092 / 0.092` | `1.000` | `0.092 / 0.092` | `0.995` | `1.258` | `n/a` | `n/a` | — |
| `0.4` | `unrevised` | `summary_tree_kv` | `0.908 / 0.908` | `0.962` | `0.863 / 0.863` | `0.863` | `0.653` | `1.000` | `0.908` | `768` |
| `0.4` | `unrevised` | `internal_robin_kv` | **`0.945 / 0.945`** | **`1.000`** | **`0.945 / 0.945`** | **`0.974`** | **`0.301`** | `1.000` | `0.945` | `733` |
| `0.4` | `revised` | `base_recurrent` | `0.076 / 0.076` | `1.000` | `0.076 / 0.076` | `1.000` | `1.285` | `n/a` | `n/a` | — |
| `0.4` | `revised` | `context_swa` | `0.083 / 0.083` | `1.000` | `0.083 / 0.083` | `0.997` | `1.272` | `n/a` | `n/a` | — |
| `0.4` | `revised` | `summary_tree_kv` | `0.875 / 0.875` | `0.965` | `0.832 / 0.832` | `0.831` | `0.661` | `1.000` | `0.875` | `768` |
| `0.4` | `revised` | `internal_robin_kv` | **`0.927 / 0.927`** | **`1.000`** | **`0.927 / 0.927`** | **`0.967`** | **`0.345`** | `1.000` | `0.927` | `720` |

### Key Paired Holm Contrasts (`df = 7`, `m = 24` per Recall / AST / Semantic / BPB Family)
- **Robin − Recurrent / SWA (`semantic_equiv` & `recall`, all 4 load×cell):** `+0.842 to +0.897` (`Holm p < 0.0001`, `8/8` seeds).
- **Summary − Recurrent / SWA (`semantic_equiv` & `recall`, all 4 load×cell):** `+0.749 to +0.837` (`Holm p < 0.0001`, `8/8` seeds).
- **Robin − Summary (`bpb`):** `0.0/unrev -0.421` (`Holm p = 0.0015`), `0.0/rev -0.438` (`Holm p = 0.0002`), `0.4/unrev -0.351` (`Holm p = 0.0036`), `0.4/rev -0.316` (`Holm p = 0.0084`), `8/8` seeds in all four.
- **Robin − Summary (`semantic_equiv` / `recall`):** `Holm p >= 0.40` across all 4 cells (`b/w` diffs `+0.038 to +0.104`).
- **Code-Write Occupancy (`load = 0.4`):** Robin `0.1517` (`1,373/9,053`) vs Summary `0.0549` (`1,348/24,576`), diff **`+0.097`** (`[0.087, 0.106]`, **`Holm p < 0.0001`**).

## Cross-Family Audit & Verification Closure (`APPROVED`, `9.5/10`, `0/0/0/0`)
- Verification Notes 1–4 closed every Codex audit item across 4 iterative cross-family re-audits without re-running held-out: documented equal-update vs reader-recipe distinction (M1), retracted `AST` parsing superiority phrasing (L4), clarified `pointer_ok` & executable lag/257-logit protocol details (L5–L7), hardened lock/freeze recovery, `RecursionError`, `ubits` overflow, full exact-obsolete-terminated-semantic-AST polytope invariants (`exact + terminated - n <= semantic`, `obsolete + terminated - n <= ast - semantic`, `exact + obsolete + terminated - n <= ast`), and pinned exact registered `int` parameter counts (`20976, 16450, 37487, 37354, 37426, 37426`, spread `133/37354`).
- `VPS-REAUDIT4-CLAUDE-W37B-D52-D41-FUNCTION-DEF-AST` independently enumerated all tuples at `n = 3, 4, 5` (`0` false accepts, `0` false rejects), tested parameter perturbations (`10**308`, `10**400`, `+1`, float, bool), verified `355 passed` under both `umask 0077` (`66.80s`) & `umask 0022` (`67.82s`), and ran the full Linux VPS CPU suite: **`1817 passed in 730.24s (0:12:10)`**.

## Verified LF SHA-256 Manifest (`b577dec2e9cf904714b7a13c05399b6389df47e5`)
- **Freeze Commit:** `565896b72bc92bf8763a5ab47c6799945878c507` (Showcase base `a1f64693db246e938c40bcdb194236f4fc7c889d`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w37b-d52-d41-function-def-ast-recall/`, untracked, verified in report):**
  - `held_out.json`: `c54e08d0c1140f40b8b7257b2df11f387beb0664243c105a4ef5c2d2c940c38c` (`373,834 B`)
  - `held_out.rows.jsonl`: `9d1530dc85f3ff6cbfec58db79c970a4e4b7fd5d568e845777880dca33630933` (`89,762 B`)
  - `held_out_w37b.lock`: `92b691e9ffc49b7c39e3152fdf1c4664a7b10efb3538da143ed30f74c5eddc2d` (`1,012 B`)
- **Tracked HEAD Files (`b577dec2e9cf904714b7a13c05399b6389df47e5`, LF-normalized SHA-256):**
  - `docs/w37b-d52-d41-function-def-ast-recall-prereg.md`: `d8b914fb7630a3795f048572d864ba8b2843f1eefc02046319ea34fe74d9a925`
  - `docs/w37b-d52-d41-function-def-ast-recall.md`: `f8e448573e68747e0ede878d87f52b67e138690fa4438111e61e720f5656e90a`
  - `scripts/run_w37b_function_def_recall.py`: `f23bb08474190435a664e27d04b1bd07b5689922f99b894ffda7be5e88ff08c1`
  - `src/tmt/model/w37b_function_ast.py`: `91d1a6ff0e2a426929e0c179b4cebd6de3f9773b1a541efd9a37857a109807ed`
  - `src/tmt/runtime/w37b_function_def_recall.py`: `07b52bbe262b3b241bcfa97c2862797ec2b8ab4e747137d5193bd07c1daaaac9`
  - `test/runtime/test_w37b_function_def_recall.py`: `afa94eacea063a20aedb05cc4db0cb0e1a25f092800fb9f5e5aaac596b5f6c39`
