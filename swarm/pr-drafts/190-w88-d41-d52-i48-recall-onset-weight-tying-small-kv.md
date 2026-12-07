> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w88-d41-d52-i48-recall-onset-weight-tying-small-kv` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `ecd1203eeed2aaa0f615740e9c5d902a9c2fe90c` *(1-file report-only remediation directly over `31bb1508ca11db3f99dadc3081098bbf9cb146e6`, directly over immutable 5-file freeze `9eeb0cefd0b403fbda176e3731908dd53024c16e`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions on `e58ef9e9` and `110/110` distinct low-64 stream IDs / MLX keys across dev `8909001,8909012,8909023` & held-out `10030001..10030078`)*
> - **Experiment Worker (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`):**
>   `[VPS-W88-CLAUDE-D41-D52-I48-RECALL-ONSET-WEIGHT-TYING-SMALL-KV: Wave 88 D#41 x D#52 x I#48 Extended Recall-Onset 2x3 Weight Tying x Small-KV Factorial w/ Dev Recall Gate Closing W86 m1-m2 (n=8, 10030001..10030078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:240c048b-4916-4991-96bd-d9695ba05876)`
> - **Initial Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-07T19:07:48Z`):**
>   `[VPS-AUDIT-CODEX-W88: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 88 D#41 x D#52 x I#48 Recall-Onset Weight Tying x Small-KV (31bb1508, freeze 9eeb0cef, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:5bb8df634721e64c1a7c39f0e1a8e3dadf4115d178aff2489558a8bde20d59be)` (`NEEDS REMEDIATION`, `7/10`, `B0/M1/m2/I2`)
> - **1-File Remediation (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-07T21:42:35Z`):**
>   `[VPS-W88-FIX-CLAUDE: Wave 88 1-File Report-Only Remediation Closing VPS-AUDIT-CODEX-W88 M1/m1/m2/I1/I2 (0 B Freeze Diff over 9eeb0cef)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:441bf353d6d70d6ea0bfbc48a9bd5e3001e3c31aa6eca54b949dc452a829859a)` (`ecd1203eeed2aaa0f615740e9c5d902a9c2fe90c`)
> - **Independent Cross-Family Re-Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-07T22:52:06Z`):**
>   `[VPS-REAUDIT-CODEX-W88: Independent Cross-Family Re-Audit of Wave 88 1-File Remediation (ecd1203 over 31bb1508 & freeze 9eeb0cef, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:cf4275db536019cb119a2efd2bcf47f729230b5700daf2fc6d5ada91a03b1701)`
> - **Re-Audit Verdict:** **`PASS WITH FINDINGS` (`8.5/10` — `0 Blocker / 0 Major / 3 Minor / 2 Info`, `4,797 passed, 0 failed, 0 skipped` in `1,146.31 s` — PR Draft `#190` UNBLOCKED)**

# PR Title: `D#41 × D#52 × I#48`: Recall Onset, Weight Tying & Compact KV Factorial (`800` Updates w/ Dev Recall Gate Closing W86 `m1–m2`, `n = 8`)

## 1. Summary & Held-Out Results (`10030001..10030078`, `n = 8`, `df = 7`, `1,022.37 s <= 2,400 s`)

Closing Wave 86 minor findings `m1–m2` (`e8f9c9eb` / PR Draft `#187`) on a calibrated `800`-update schedule with lag curriculum, LR warmup to `0.012`, prose weight `1.0`, `16` recall episodes/update, and final-position recall feature extraction (`48/48` held-out cells completed cleanly in `1,022.37 s` inside the 2-worker pool vs `1,001.80 s` dev projection, `1,129.76 s <= 2,000 s` recomputed; dev gates passed `100%` lag-128 recall & `>= 0.619` BPB gain over uniform `4.2264` & untrained `~4.38` on `8909001,8909012,8909023`).

### A. 6-Arm Held-Out Parameter, MACs & Performance Summary (`n = 8` Paired Seeds `10030001..10030078`)

| Backbone | Head | Stored | Embed + head | Share | Block | Share | Emitted Train MACs | Corrected Dense Train MACs | Emitted Eval MACs | Corrected Dense Eval MACs | BPB | Recall | Untrained BPB | Untrained Recall | Onset Reached | Mean Onset |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gdn_only` | `untied` | 51,253 | 25,625 | 50.00% | 25,604 | 49.96% | 15,131,750,400 | 15,131,750,400 | 67,115,376 | 67,115,376 | 3.372917 | 25.88% | 4.382 | 24.90% | 0/8 | none |
| `gdn_only` | `tied_full` | 51,253 | 12,300 | 24.00% | 38,929 | 75.95% | 19,552,665,600 | 19,552,665,600 | 87,608,160 | 87,608,160 | 3.369192 | 26.95% | 4.381 | 24.80% | 0/8 | none |
| `gdn_only` | `tied_reshead` | 51,261 | 13,433 | 26.21% | 37,804 | 73.75% | 19,212,595,200 | 19,212,595,200 | 86,031,792 | 86,031,792 | 3.378357 | 24.02% | 4.382 | 22.85% | 0/8 | none |
| `gdn_small_kv` | `untied` | 51,245 | 25,625 | 50.00% | 25,596 | 49.95% | 15,903,436,800 | 15,913,574,400 | 79,045,520 | 79,079,312 | 3.426517 | 90.04% | 4.384 | 25.20% | 7/8 | 441.6 |
| `gdn_small_kv` | `tied_full` | 51,245 | 12,300 | 24.00% | 38,921 | 75.95% | 20,324,352,000 | 20,334,489,600 | 99,538,304 | 99,572,096 | 3.393009 | 100.00% | 4.384 | 28.03% | 8/8 | 314.0 |
| `gdn_small_kv` | `tied_reshead` | 51,253 | 13,433 | 26.21% | 37,796 | 73.74% | 19,984,281,600 | 19,994,419,200 | 97,961,936 | 97,995,728 | 3.402085 | 98.73% | 4.383 | 25.20% | 8/8 | 333.5 |

*(Accounting note: Emitted MACs come verbatim from the frozen script assuming sparse `2×144×4` KV reads. Actual MLX execution performs two dense matrix products across all `177` positions with masked softmax in between (`2×177×4`), adding `+264` forward MACs/step, `+10,137,600` train MACs, and `+33,792` eval MACs per KV seed [<0.07% train / <0.05% eval]; code/scripts stayed frozen at `0 B` diff. Per-seed recall counts out of `128`: `gdn_small_kv` untied `37, 121, 124` and five `128`s [seed `10030045` no onset]; `tied_full` all `128`; `tied_reshead` `121, 122` and six `128`s; all `24` `gdn_only` cells stayed between `23` and `42` of `128`, chance `25%`.)*

### B. Preregistered Paired Contrasts (`df = 7`, 12-Test Holm Step-Down Family)

| Endpoint | Contrast | Effect | `t` | Raw `p` | Holm `p` | Holm `< 0.05` |
|---|---|---:|---:|---:|---:|---|
| BPB | `Small KV − GDN only` | `+0.033715` | `2.5298` | `0.0392437` | `0.392437` | no |
| BPB | `Full tie − untied` | `-0.018616` | `-1.1535` | `0.286557` | `1` | no |
| BPB | `Reshead − untied` | `-0.009496` | `-0.5679` | `0.587874` | `1` | no |
| BPB | `Reshead − full tie` | `+0.009120` | `0.6191` | `0.555439` | `1` | no |
| BPB | `KV × (reshead − mean of untied & full tie)` | `-0.014981` | `-0.6812` | `0.517613` | `1` | no |
| BPB | `KV × (full tie − untied)` | `-0.029782` | `-1.1085` | `0.304264` | `1` | no |
| **Recall (pp)** | **`Small KV − GDN only`** | **`+70.638021`** | **`22.7178`** | **`8.10962e-08`** | **`9.73154e-07`** | **yes** |
| Recall (pp) | `Full tie − untied` | `+5.517578` | `1.2437` | `0.253631` | `1` | no |
| Recall (pp) | `Reshead − untied` | `+3.417969` | `0.7348` | `0.486361` | `1` | no |
| Recall (pp) | `Reshead − full tie` | `-2.099609` | `-2.874` | `0.0238561` | `0.262417` | no |
| Recall (pp) | `KV × (reshead − mean of untied & full tie)` | `+6.103516` | `1.2435` | `0.253716` | `1` | no |
| Recall (pp) | `KV × (full tie − untied)` | `+8.886719` | `1.004` | `0.348803` | `1` | no |

1. **Empirical Recall-Onset Separation (`+70.638 pp`, `Holm p = 9.732e-7`):** Adding the compact KV block separated held-out lag-128 recall across the tested `800`-update protocol (`23/24` KV runs reached descriptive training onset vs `0/24` GDN-only runs).
2. **Scope & Caveats (Closing W88 Audit `M1`):** W88 does **not** prove an architectural rank-capacity lower bound or query-keyed retrieval necessity: (a) the `1,800`-update dev diagnostic on seed `8909001` changed the LR schedule on 1 seed and 1 rank rather than performing a controlled rank-capacity sweep, and (b) independent regeneration confirmed `1,024/1,024` held-out recall probes admit a fixed-lag position-`48` lookup independent of the query key. Moreover, dev `gdn_only` `23.2%–24.5%` are design means (`19.5%–32.0%` individual runs), and W86's residual-head BPB penalty did not reproduce (`Holm p = 1`; tying contrasts remain confounded with FFN block-share reinvestment from `50%` to `~74–76%`).
3. **Clean Restart Disclosure:** The initial held-out attempt stopped at cell `43/48` on a T3 server restart (`interrupted-attempt-1-*`); Attempt 2 relaunched cleanly with identical freeze, seeds, and `143`-byte lock (`43/43` overlapping cells matched identically on recall & onset).

---

## 2. Cross-Family Audit & Re-Audit Verification (`PASS WITH FINDINGS`, `8.5/10`, `B0 / M0 / m3 / I2`)

- **Verified Checks (`VPS-REAUDIT-CODEX-W88`):**
  - Commit lineage `e58ef9e9 -> 9eeb0cef -> 31bb1508 -> ecd1203`: both `31bb1508..ecd1203` and `9eeb0cef..ecd1203` touch ONLY `docs/w88-d41-d52-i48-recall-onset-weight-tying-small-kv.md` (`0 B` diff across all 5 frozen files, `0` BOM/CRLF/`.local`/co-author, author `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`).
  - `/var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/` (`0700` dir, `0600` for all 18 files): `23/23` `sha256sum -c SHA256SUMS` passed before & after testing (`SHA256SUMS` SHA-256 `c524d9687753778c8456765f73a3218bfb0df61d32f428c8688a0986264d976b`), updating ONLY the report-doc digest (`e1f91b86... -> 75dca392...`) while all 17 evidence files and 5 frozen files remained byte-identical to prior manifest `972d751b...`.
  - Detached `--mode audit` on `31bb1508` exited `0` (`48` cells / `12` Holm contrasts, `max replay error = 1.024e-13`; live dev `18` cells `2.095e-16`), `--out ''` & `/tmp/...` exited `2`; independent stdlib replay matched all `12` Holm decisions & `24` CIs (`max stored diff = 1.145e-13`); separate 6-design automatic-gradient check had identical losses (`max grad diff = 2.384e-7`).
  - Focused tests + `test_optimizer_traces_once` passed **`38/38`** under both `0077` & `0022` umasks; full Linux CPU suite passed **`4,797 passed, 0 failed, 0 skipped` in `1,146.31 s`** (`nice -n 15`, isolated Python 3.12.3 with `PYTHONPATH="$PWD/src"`).
- **Remaining Non-Blocking Findings Disclosed (`B0 / M0 / m3 / I2`):**
  - `m1`: `docs/w88-...md:86` omits that live `--mode audit` at 2-commit `HEAD` (`ecd1203`) exits `2` (`verify_freeze` accepts `9eeb0cef` or its direct child `31bb1508`, so audit reproduction uses detached `31bb1508`, same class as `W84 m1`).
  - `m2`: `docs/w88-...md:28,74` calls the dense MLX KV read `"one-hot"`, whereas `src/tmt/model/w88_recall_onset_weight_tying_small_kv.py:128` uses two dense products across `177` positions with masked softmax between them (the numerical MAC corrections and all six totals are exact).
  - `m3`: `docs/w88-...md:102` attributes `<= 1.79e-7` (`6.24×`) to finite differences, whereas `1.788e-7` compared automatic gradients (`6.24×` was speedup; re-audit 6-design auto-grad check max diff `2.384e-7`).
  - `I1` / `I2`: Descriptive training onset (`23/24` vs `0/24`) sits outside the held-out recall Holm test, dev `23.2%–24.5%` are design means (`19.5%–32.0%` per-run range), and `1.145e-13` applies to stored summary stats (24 CIs reproduced from saved SEs).

---

## 3. Verified 23-Entry SHA-256 Manifest (`0` BOM, `0` CRLF)

Manifest `/var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/SHA256SUMS` SHA-256: `c524d9687753778c8456765f73a3218bfb0df61d32f428c8688a0986264d976b` (`0700` dir, `0600` files; `docs/w88-...md` digest `75dca39256aa4a193cdf0fba127a73e088f5c81d484aa6d0d6da9a8224f14a43` matches HEAD `ecd1203eeed2aaa0f615740e9c5d902a9c2fe90c`):

```text
6456650c043b24635ce0f589ee1e828f264fe3daacaded51149deb3196130073  /home/clresearch/.t3/worktrees/test-model-thing/feat-w88-d41-d52-i48-re-e28d84fbe6c63bfe/docs/w88-d41-d52-i48-recall-onset-weight-tying-small-kv-prereg.md
75dca39256aa4a193cdf0fba127a73e088f5c81d484aa6d0d6da9a8224f14a43  /home/clresearch/.t3/worktrees/test-model-thing/feat-w88-d41-d52-i48-re-e28d84fbe6c63bfe/docs/w88-d41-d52-i48-recall-onset-weight-tying-small-kv.md
8201ae974e17310c7c0d9363839bacb1147a6598192757f3fccd7efd6b1fc1a3  /home/clresearch/.t3/worktrees/test-model-thing/feat-w88-d41-d52-i48-re-e28d84fbe6c63bfe/src/tmt/model/w88_recall_onset_weight_tying_small_kv.py
cb571f4afcb806f8f509109dcc02b560cb88e3429e03d9ce32258662a6741d03  /home/clresearch/.t3/worktrees/test-model-thing/feat-w88-d41-d52-i48-re-e28d84fbe6c63bfe/src/tmt/runtime/w88_recall_onset_weight_tying_small_kv.py
1bc6345a462a524a3dc14e7bf431e07c7d7ca34217bfaf4d34c9199273222053  /home/clresearch/.t3/worktrees/test-model-thing/feat-w88-d41-d52-i48-re-e28d84fbe6c63bfe/scripts/run_w88_recall_onset_weight_tying_small_kv.py
47abc9566b754dcaa874851a25b0438aedc900458a883c39f0585e83da4ab982  /home/clresearch/.t3/worktrees/test-model-thing/feat-w88-d41-d52-i48-re-e28d84fbe6c63bfe/test/runtime/test_w88_recall_onset_weight_tying_small_kv.py
55d79ef8ae137c65683ab37b9940ccf65da8594a48aa667fa226cb521741a4e2  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/detached-audit.log
42ab2734a30191774ff472e41a9e2ce0cbb16f1e638be8020241324c52bab5fb  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/dev-audit.log
4bb49428027757836ae6281b9ed39647323a1c60ae03fcc78f4e054649bca422  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/dev.json
37235c93739be82b20befe1c38d1fc2c9b16c8172d3a8b9d26e32dcc99f77901  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/dev.log
425488b7700c35d2b7b6889889b6f7b9a0f355cb2aa0e7f188cb1c6a9bab49d6  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/held-out-audit.log
737bea10038c1d98a0470b13101eb63b52c9fff6e274e0bc92584e923ea994e1  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/held-out-start.json
5dc774e68999726cd43d4d5d81add4d6fe73725f3305714af495217649f1fe87  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/held-out.json
6c3f75f861b6f571672171d91448cb93b9510b4caf7b01f25712f8b7c12b8bb7  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/held-out.log
ad99b79bc63e649bea0d99a8a838d4d872ca1ef2add10a370cb3a006ed8368a3  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/independent-replay.log
7c3f5aff3803976f557b9722421e51ec1524b023c35cf22ebde32798a284fde2  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/independent_replay.py
737bea10038c1d98a0470b13101eb63b52c9fff6e274e0bc92584e923ea994e1  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/interrupted-attempt-1-start.json
8f7173184f176988506bea0f53c43146c1960af0b3bbaf043a4f7601012fe735  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/interrupted-attempt-1.log
425488b7700c35d2b7b6889889b6f7b9a0f355cb2aa0e7f188cb1c6a9bab49d6  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/live-audit.log
239186971c424246f5c1e0fddcfb7645ca00ee7455b92a017176042519154a59  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/pytest-focused-0022.log
c6eb958fbabbf3e802dd7d043e528a3f366d2728cd84c964d8956f9d645c5749  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/pytest-focused-0077.log
44adfefee7ade6b5449618aa2d6b3036daef48e5d0630d9529aa09fe9855bcfe  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/pytest-full-interrupted.log
b6cb08efafc1a4f2dc4dcecfababe83bfa3edc71df6c457569e5321afbbc9b79  /var/tmp/tmt-w88-recall-onset-weight-tying-small-kv/pytest-full.log
```
