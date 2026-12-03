> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w39-d41-bpe-long-horizon-tying` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `251aaeefb2b96c1fb9555c37ed0171a4be489c5c` *(post-audit remediation Note 1 over `ffed92e507ae44e83075107f239fc9c712f066db` and freeze `2b1dfaab6101206582a2494abadf767fea1409d1` based on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d`; `git diff --name-status a1f64693db246e938c40bcdb194236f4fc7c889d..HEAD` adds ONLY the `6` Wave 39 files [`0` bytes diff on Showcase & prereg]; lines `1–88` of `docs/w39-d41-bpe-long-horizon-tying.md` byte-identical to `ffed92e5` [`325ee774916a2c8ee739294041baf0b0c6e7196703f320b51d443f0eab619def`]; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, `9.5/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W39-D41-BPE-TYING-CROSSOVER`, `mcp:4319b3e9-95ab-4d05-b5c0-2725ef110229`, `claudeAgent/claude-sonnet-5-5`, **`1,508 passed, 0 failed, 0 skipped in 657.83s (0:10:57)`** natively on Linux VPS CPU — `1,476` baseline + `32` W39 tests; all `M1–M3` and `L4–L8` verified closed)

# PR Title: `D#41`: Long-Horizon BPE Weight-Tying Crossover & Low-Rank Decoupled Output Head (`n = 8`)

## Summary & Held-Out Results (`(7841001..7841078)`, `n = 8`, `df = 7`, `1287.13 s`, `--workers 4`)
Wave 39 (`feat/w39-d41-bpe-long-horizon-tying`) tests partner `reyvvon`'s `D#41` hypothesis on `tmt0` (`8` blocks) trained for `4,000` online BPE updates: whether full weight tying has an early BPB gap that closes/crosses over at long horizons, whether a decoupled low-rank output head (`tied_decoupled_lowrank_scale`) closes any early gap, and whether parameter share shifts from embeddings to recurrent blocks (`param` parity is intentionally asymmetric across tying modes).

### Parameter Share
| Arm | Params | Embed | Head | Block | Embedding-Side | Block |
|---|---:|---:|---:|---:|---:|---:|
| `untied` | `49,169` | `14,640` | `14,945` | `19,584` | `60.17%` | `39.83%` |
| `tied_full` | `34,224` | `14,640` | `0` | `19,584` | `42.78%` | `57.22%` |
| `tied_decoupled_lowrank_scale` | `34,913` | `14,640` | `689` | `19,584` | `43.91%` | `56.09%` |
| `partial_vocab_tied` | `40,368` | `14,640` | `6,144` | `19,584` | `51.49%` | `48.51%` |

### Held-Out Mean Eval BPB & Paired Contrasts (`arm - untied`, `df = 7`)
| Arm | Update `20` | Update `80` | Update `320` | Update `1280` | Update `4000` |
|---|---:|---:|---:|---:|---:|
| `untied` | `1.716` | `1.270` | `1.493` | `1.761` | `2.659` |
| `tied_full` | `1.723` | `1.250` | `1.408` | `1.774` | `2.060` |
| `tied_decoupled_lowrank_scale` | `1.872` | `1.243` | `1.543` | `1.856` | `1.827` |
| `partial_vocab_tied` | `1.798` | `1.279` | `1.342` | `1.667` | `2.244` |

| Contrast | Mean | `95% CI` | `p_raw` | `p_holm` |
|---|---:|---|---:|---:|
| `tied_full` `Δ` early (`20`) | `+0.008` | `[-0.268, +0.283]` | `0.949` | `1` (`m=15`) |
| `tied_full` `Δ` mid (`320`) | `-0.085` | `[-0.229, +0.059]` | `0.206` | `1` (`m=15`) |
| `tied_full` `Δ` late (`4000`) | `-0.599` | `[-1.107, -0.091]` | `0.0269` | `0.377` (`m=15`) |
| decoupled `Δ` early (`20`) | `+0.156` | `[-0.206, +0.518]` | `0.342` | `1` (`m=15`) |
| decoupled `Δ` mid (`320`) | `+0.051` | `[-0.268, +0.369]` | `0.719` | `1` (`m=15`) |
| decoupled `Δ` late (`4000`) | `-0.832` | `[-1.400, -0.264]` | `0.0105` | `0.157` (`m=15`) |
| partial `Δ` early (`20`) | `+0.082` | `[-0.211, +0.375]` | `0.529` | `1` (`m=15`) |
| partial `Δ` mid (`320`) | `-0.151` | `[-0.305, +0.004]` | `0.0544` | `0.707` (`m=15`) |
| partial `Δ` late (`4000`) | `-0.415` | `[-1.160, +0.330]` | `0.229` | `1` (`m=15`) |
| `tied_full` slope (`Δ_4000 - Δ_20`) | `-0.607` | `[-1.079, -0.134]` | `0.0189` | **`0.0379`** (`m=3`) |
| decoupled slope (`Δ_4000 - Δ_20`) | `-0.988` | `[-1.659, -0.317]` | `0.0103` | **`0.0308`** (`m=3`) |
| partial slope (`Δ_4000 - Δ_20`) | `-0.497` | `[-1.212, +0.218]` | `0.144` | `0.144` (`m=3`) |

### Greedy Coherence at Update `4000` (`24` Tokens, `4` Prompts — `0` Contrasts Survive `p_holm < 0.05`)
| Arm | `distinct-1` | `distinct-2` | `distinct-3` | `4`-gram repetition | Balance | Syntax |
|---|---:|---:|---:|---:|---:|---:|
| `untied` | `0.690` | `0.856` | `0.903` | `0.058` | `0.656` | `0.656` |
| `tied_full` | `0.701` | `0.876` | `0.930` | `0.037` | `0.458` | `0.656` |
| `tied_decoupled_lowrank_scale` | `0.714` | `0.872` | `0.938` | `0.030` | `0.469` | `0.812` |
| `partial_vocab_tied` | `0.680` | `0.876` | `0.936` | `0.037` | `0.469` | `0.312` |

## Honest Note 1 Disclosures & Audit Closure (`0/0/0/0`)
- **Early Gap & Slope Grouping Caveats:** The held-out cohort did not reproduce a significant early `tied_full` lag (`+0.008`, `p_holm = 1`), and checkpoint-level late BPB contrasts do not survive the `m = 15` checkpoint family (`0.377` / `0.157` / `1`). Slope significance (`0.0379` / `0.0308`) holds only in the pre-registered `m = 3` slope family (`m = 18` pooled -> `~0.185`), reflects **slower overfitting degradation relative to `untied`** (all arms peak at update `80` and degrade by update `4000`), and does **not** establish an absolute BPB improvement over `untied`.
- **Delimiter Balance, Nonce Ranges, Syntax & Throughput:** `delimiter_balance` scores only the continuation (so on paren-opening prompts a correct closing continuation scores `0.0` while zero-bracket output scores `1.0`); nonces use distinct ranges (`000000` train / `2000000` eval / `3000000` BPE merges); syntax regex allows independently optional parens; `train_tok_s` uses cumulative wall-clock while `eval_tok_s` uses scored BPE tokens.
- **Closure (`251aaeef`):** Closed `M1–M3` and `L4–L8` (4-arm grad/share/causality `0.0`/lock/surrogate/`PATH_MAX`/leafless/backslash/`O_EXCL` collision/`dir_fd` `fsync` `EIO`/`0700` artifact-root tests, **`46 passed in 3.41s`** Host R WSL1; **`1,508 passed, 0 failed, 0 skipped in 657.83s`** VPS Linux CPU).

## Verified LF SHA-256 Manifest (`251aaeefb2b96c1fb9555c37ed0171a4be489c5c`)
- **Freeze Commit:** `2b1dfaab6101206582a2494abadf767fea1409d1` (Showcase base `a1f64693db246e938c40bcdb194236f4fc7c889d`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w39-d41-bpe-long-horizon-tying/`, untracked):** `held_out.json` (`0cb37283d41bf038abb93f4ab4823d7e45abc43717aeeccfb2de109fd312623b`), `dev.json` (`8ea3aff6d20aed228c1a7e3430c4e99e8996231f44cecdfa7fde7a77c7844bab`).
- **Tracked HEAD Files (`251aaeefb2b96c1fb9555c37ed0171a4be489c5c`, LF-normalized SHA-256):**
  - `docs/w39-d41-bpe-long-horizon-tying-prereg.md`: `982e1001852e22a82bd2952de8c4e1e619c34d962741ebbc5d67ec772cd6af89`
  - `docs/w39-d41-bpe-long-horizon-tying.md`: `ff71c2f9003a8b24e1c78176155fae989af1e8918c92ce0caa8f5561c849295a` *(lines `1–88` prefix SHA-256 `325ee774916a2c8ee739294041baf0b0c6e7196703f320b51d443f0eab619def`)*
  - `scripts/run_w39_bpe_long_horizon.py`: `e002a92c1bf378237da32be4d6d560068fd96e56578e698d88368ee77f72fbf2`
  - `src/tmt/model/w39_bpe_long_horizon.py`: `a040d4c4ab82936e9c915a43bb357891de9b9bbebdb7c101d7c8a95e276e1955`
  - `src/tmt/runtime/w39_bpe_long_horizon.py`: `301c7b4cba2202f3e552f33d9e4ff608757ad5f8f0039780df83bdac29e22e5b`
  - `test/runtime/test_w39_bpe_long_horizon.py`: `61491875f9bb58f022d2a70e521066bfe7b1534459404b6d04f06dd168c2fb1d`
