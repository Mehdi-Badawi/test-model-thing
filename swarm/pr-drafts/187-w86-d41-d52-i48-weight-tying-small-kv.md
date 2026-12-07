> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w86-d41-d52-i48-weight-tying-small-kv` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `e8f9c9eb5f99887e563adb5a8913b27a6707ea32` *(1-file report-only child directly over immutable 5-file freeze `6657d671fc06602d0ab25e11771e5e3a80412046`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions for dev `8907001,8907012,8907023` & held-out `10028001..10028078`)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`):**
>   `[VPS-W86-CODEX-D41-D52-I48-WEIGHT-TYING-SMALL-KV-FACTORIAL: Wave 86 D#41 x D#52 x I#48 2x3 Weight Tying (untied, tied_full, tied_reshead) x gdn_only/gdn_small_kv Factorial on V=1025 BPE Prose & Lag-128 Recall (n=8, 10028001..10028078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:32851200-9ab2-4679-8577-bf47087b7141)`
> - **Independent Cross-Family Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-07T03:54:43Z`):**
>   `[VPS-AUDIT-CLAUDE-W86: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 86 D#41 x D#52 x I#48 Weight Tying & Small KV Factorial (e8f9c9eb, freeze 6657d671, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:32e730d0-5bf2-4a0f-9f8e-cefbc3f2824d)`
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`9/10` — `0 Blocker / 0 Major / 2 Minor / 4 Info`, `4,775 passed, 0 failed, 0 skipped` in `18m48s` — PR Draft `#187` UNBLOCKED)**

# PR Title: `D#41 × D#52 × I#48`: 2×3 Weight Tying (`untied`, `tied_full`, `tied_reshead`) × `gdn_only` / `gdn_small_kv` Factorial at Matched ~`51.25k` Params (`n = 8`)

## 1. Summary & Held-Out Results (`10028001..10028078`, `n = 8`, `df = 7`, `625.38 s <= 2,400 s`)

Following up `@reyvvon`'s `D#41` observation (~51% embed+head share vs blocks) under matched total parameters (~`51,245–51,261` stored = active params, `V = 1,025` BPE prose, `3,374` validation bytes / `1,474` tokens, `48` held-out cells in `625.38 s` after `236.34 s` dev calibration):

| Backbone | Head | Stored / Active Params | Embed + Head Share | Block Share | Train MACs | Eval MACs | Val BPB | Lag-128 Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gdn_only` | `untied` | `51,253 / 51,253` | `25,625 (50.00%)` | `25,604 (49.96%)` | `14,201,896,800` | `616,798,576` | `3.645729` | `22.17%` |
| `gdn_only` | `tied_full` | `51,253 / 51,253` | `12,300 (24.00%)` | `38,929 (75.95%)` | `20,675,928,000` | `925,469,536` | `3.673538` | `23.93%` |
| `gdn_only` | `tied_reshead` | `51,261 / 51,261` | `13,433 (26.21%)` | `37,804 (73.75%)` | `20,142,444,000` | `899,562,928` | `3.684745` | `24.71%` |
| `gdn_small_kv` | `untied` | `51,245 / 51,245` | `25,625 (50.00%)` | `25,596 (49.95%)` | `14,762,630,400` | `658,499,472` | `3.623685` | `26.37%` |
| `gdn_small_kv` | `tied_full` | `51,245 / 51,245` | `12,300 (24.00%)` | `38,921 (75.95%)` | `21,236,661,600` | `967,170,432` | `3.691683` | `22.27%` |
| `gdn_small_kv` | `tied_reshead` | `51,253 / 51,253` | `13,433 (26.21%)` | `37,796 (73.74%)` | `20,703,177,600` | `941,263,824` | `3.674496` | `21.39%` |

### Preregistered 8 Paired Tests (`df = 7`, Holm Across All 8)

| Endpoint | Contrast | Effect | `t` | Raw `p` | Holm `p` |
|---|---|---:|---:|---:|---:|
| BPB | `Small KV − GDN only` | `−0.004716` | `−1.4990` | `0.177562` | `1.000000` |
| BPB | **`Reshead − untied`** | **`+0.044914`** | **`6.3379`** | **`0.000390`** | **`0.003118`** |
| BPB | `Reshead − full tie` | `−0.002989` | `−0.3805` | `0.714861` | `1.000000` |
| BPB | `KV × (reshead − mean of untied and full tie)` | `−0.008300` | `−0.8106` | `0.444270` | `1.000000` |
| Recall | `Small KV − GDN only` | `−0.260417 pp` | `−0.2693` | `0.795442` | `1.000000` |
| Recall | `Reshead − untied` | `−1.220703 pp` | `−0.6420` | `0.541324` | `1.000000` |
| Recall | `Reshead − full tie` | `−0.048828 pp` | `−0.0335` | `0.974231` | `1.000000` |
| Recall | `KV × (reshead − mean of untied and full tie)` | `−4.589844 pp` | `−2.2891` | `0.055883` | `0.391179` |

1. **Held-Out BPB Finding (`Reshead - untied = +0.044914 BPB`, `Holm p = 0.003118`):** At the short `175`-update / ~`51.25k`-param budget with head-parameter savings reinvested into FFN blocks (raising block share from `50.0%` to `73.7%–76.0%` and increasing train/eval MACs by `+42%–47%`), residual-head weight tying still **worsened** validation BPB relative to `untied` (`+0.044914 BPB`, `Holm p = 0.003118`), and did not recover `tied_full` (`−0.002989 BPB`, `Holm p = 1.000000`).
2. **Lag-128 Recall Floor Diagnosis (`VPS-AUDIT-CLAUDE-W86`):** Mean lag-128 recall (`21.39%–26.37%`) remained around the `25%` random chance floor across all 6 cells, and all 4 recall contrasts are null under Holm (`p_holm >= 0.391179`). Independent scratch diagnostics by `VPS-AUDIT-CLAUDE-W86` (`gdn_small_kv`/`untied`, recall-only loss) established this is an **optimization-onset / training-budget floor** rather than a horizon limit or readout bug (`175 × 4` episodes -> `27.3%`, `900 × 8` -> `22.7%`, **`2500 × 8` -> `100%`** once the `~1.386` loss plateau breaks near step `~900`). Follow-up with a longer schedule and dev learning gate is queued as **Wave 88**.

---

## 2. Cross-Family Audit Checks & Findings (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m2 / I4`)

- **Verified Checks (`VPS-AUDIT-CLAUDE-W86`):**
  - Freeze lineage `e58ef9e9 -> 6657d671 -> e8f9c9eb` (`0 B` freeze diff, `0` BOM/CRLF across 6 changed files, `0` tracked seed collisions).
  - `/var/tmp/tmt-w86-weight-tying-small-kv` (`0700` dir, `0600` files): all `17` `SHA256SUMS` entries re-hashed, manifest SHA-256 `6976f969cd4ad3e86696c0b8004f7428056b0a9a65dc9b33699b9ec73cc2db9c`.
  - Independent stdlib replay (no W86 imports) matched all `48` cells, ledger shares, analytical MACs, and all `8` paired `t`-tests / Holm p-values exactly.
  - Causal prefix / inclusive 144-position KV mask / root-pinned `--out` checks / exclusive `0600` publishing verified.
  - Live dev & held-out `--mode audit` `exit 0`; `--out ''` & `--out /tmp` `exit 2`; `15/15` focused W86 tests (`umask 0077` & `0022`); `test_optimizer_traces_once` (`1 passed`); full CPU suite **`4,775 passed, 0 failed, 0 skipped` in `18m48s`** (`nice -n 15`, 1 thread, isolated PEP 420 startup).
- **Disclosed Non-Blocking Findings (`0 Blocker / 0 Major / 2 Minor / 4 Info`):**
  - `m1`: Recall endpoints (`21.39%–26.37%`) are floor-limited (models remained at chance), so recall contrasts (`Holm p >= 0.39`) do not constrain tying or small-KV retrieval capacity without extended training (`2500 × 8` onset); report notes chance `25%` without explicitly stating models did not learn retrieval under `175 × 4`.
  - `m2`: Preregistration omitted a dev recall learning gate (dev sat at `22.14%–27.60%`), causing `m1`.
  - `I1`: Three cells below `25%` (`z = −2.67`, `−2.09`, `−2.02`) are consistent with stale/decoy picks or noise (non-significant over 6 cells).
  - `I2`: `SHA256SUMS` paths point into the original `feat-w86-...` worktree (`sha256` bytes verified identical in `audit/w86-e8f9c9eb`).
  - `I3`: Held-out prose documents match the two documents used in W49 (shared prose sources disclosed; W49 identity not explicitly cited).
  - `I4`: External schedule coordination claims ("Wave 84 had finished before launch"; cross-family reviewer availability at run time) sit outside artifact scope.

---

## 3. Verified 17-Entry SHA-256 Manifest (`0` BOM, `0` CRLF)

Manifest file `/var/tmp/tmt-w86-weight-tying-small-kv/SHA256SUMS` SHA-256: `6976f969cd4ad3e86696c0b8004f7428056b0a9a65dc9b33699b9ec73cc2db9c` (`0700` dir, `0600` files; source/report hashes match HEAD `e8f9c9eb5f99887e563adb5a8913b27a6707ea32` bytes verbatim):

```text
4b5bf67dd9fab0ed4108ab8d5cdbfffa37b20614de42958eefb1696362f77e46  /home/clresearch/.t3/worktrees/test-model-thing/feat-w86-d41-d52-i48-we-05933a1d86f371ba/docs/w86-d41-d52-i48-weight-tying-small-kv-prereg.md
7e149bdfaae21cb4a060ce54c5e466d186dfe7a8cc17604ee5fa2d923a3e6acc  /home/clresearch/.t3/worktrees/test-model-thing/feat-w86-d41-d52-i48-we-05933a1d86f371ba/docs/w86-d41-d52-i48-weight-tying-small-kv.md
f73842ab674ab3f72ec2a5bed6cd3af175a1461bfd6fb6b25b733a6257601403  /home/clresearch/.t3/worktrees/test-model-thing/feat-w86-d41-d52-i48-we-05933a1d86f371ba/scripts/run_w86_weight_tying_small_kv.py
ccb570c369dc10f08ee0887ac6a8b3201af3e2a3d64349d1fe05ca327d33be3d  /home/clresearch/.t3/worktrees/test-model-thing/feat-w86-d41-d52-i48-we-05933a1d86f371ba/src/tmt/model/w86_weight_tying_small_kv.py
e0fc1dd3d8d0f88e9ed6e3e299cadd553a9bf93f79e8ec4b8cd3aad321f18d76  /home/clresearch/.t3/worktrees/test-model-thing/feat-w86-d41-d52-i48-we-05933a1d86f371ba/src/tmt/runtime/w86_weight_tying_small_kv.py
65cb0e09379a7b354b238dcb0403a011d7845a080cf0922194bd35e34e87795d  /home/clresearch/.t3/worktrees/test-model-thing/feat-w86-d41-d52-i48-we-05933a1d86f371ba/test/runtime/test_w86_weight_tying_small_kv.py
18d4cf725938a6355d76872829e6960d806e0a42eb004dc74b34d9842e25848f  /var/tmp/tmt-w86-weight-tying-small-kv/SHA256SUMS.freeze-and-dev
b4c0ac2a07371acf1c220b328d6690338fc239c634fb700636f3347886b0de42  /var/tmp/tmt-w86-weight-tying-small-kv/audit.log
8c705d62554f2e24aa7726c673b2ddd6ce94d5deeaf9e0c0147ac7a2aa058abf  /var/tmp/tmt-w86-weight-tying-small-kv/dev.json
00f6e8526a9df2549187b609947a1f61d2cbb16f9ce6d5056ac3c3a9fbdc9b6d  /var/tmp/tmt-w86-weight-tying-small-kv/dev.log
6245f654384dbf777f1b723b3f49e78a1c257ec76a15e6db2c15ea1be887c84b  /var/tmp/tmt-w86-weight-tying-small-kv/held-out-audit.log
ac59280708553b229991bdd464a11f20eebbca5b645513a230807fba868f113e  /var/tmp/tmt-w86-weight-tying-small-kv/held-out-start.json
c31d572c9497ee1789ccf63ad7fb9b1dd8311097c43dd9acf36c1a1674140244  /var/tmp/tmt-w86-weight-tying-small-kv/held-out.json
424233d9070c7ec07b8cda95458ef2d162aa1bf35c921f8e8bd9fddb39672d7b  /var/tmp/tmt-w86-weight-tying-small-kv/held-out.log
ba72a408d27255f0784adbcd9445842d4320ef6b1687eb58af25584728348441  /var/tmp/tmt-w86-weight-tying-small-kv/negative-cli.log
cbbf5898b62519daa4e5c4b27cbeeca1824069a3922bb918a0b660c1b8afdc5d  /var/tmp/tmt-w86-weight-tying-small-kv/pytest-focused.log
f26748a649ce7fcbe4e0abaecbd07404caf5540875208bc205b23a402e42444a  /var/tmp/tmt-w86-weight-tying-small-kv/pytest-full.log
```
