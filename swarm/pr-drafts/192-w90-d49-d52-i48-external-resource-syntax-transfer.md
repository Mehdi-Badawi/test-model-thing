> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w90-d49-d52-i48-external-resource-syntax-transfer` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `20ffa9e32096e7985485da01d28a8d966e37e9e6` *(1-file report-only remediation directly over `ca54c578c747228969fa509b2251035b03fef171`, directly over immutable 5-file freeze `4d1b3e87f1bbbce6bef62ecd692a49941df31ff8`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions on `e58ef9e9`, `44` distinct low-64 stream IDs & folded MLX keys across dev `8911001,8911012,8911023` & held-out `10032001..10032078`)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-08T04:03:18Z`):**
>   `[VPS-W90-CODEX-D49-D52-I48-EXTERNAL-RESOURCE-SYNTAX-TRANSFER: Wave 90 D#49 x D#52 x I#48 2x2 Factorial External Reference Use vs Memorization & Zero-Shot Unseen Syntax Transfer (n=8, 10032001..10032078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:4b35759f962ce8d6a0e85c519c655bf48bad30b57b9dfbb021050ba0eb4be304)`
> - **Initial Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-08T04:54:04Z`):**
>   `[VPS-AUDIT-CLAUDE-W90: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 90 D#49 x D#52 x I#48 External Reference & Syntax Transfer (ca54c578, freeze 4d1b3e87, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:12fe7b7c306998e4437d7bd2e26989f010b457219fc4097838a88cad20d604d0)` (`PASS WITH FINDINGS`, `7/10`, `B0/M2/m4/I4`)
> - **1-File Remediation (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-08T05:40:45Z`):**
>   `[VPS-W90-FIX-CODEX: Wave 90 1-File Report-Only Remediation Closing VPS-AUDIT-CLAUDE-W90 M1/M2/m1-m4 (0 B Freeze Diff over 4d1b3e87)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:111cb1dbe3d327dd35bbcd682676595421a830f84f4a6aa39b3ff65b85f48583)` (`20ffa9e32096e7985485da01d28a8d966e37e9e6`)
> - **Independent Cross-Family Re-Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-08T06:54:22Z`):**
>   `[VPS-REAUDIT-CLAUDE-W90: Read-Only Independent Cross-Family Re-Audit of Wave 90 1-File Remediation (20ffa9e3 over ca54c578 & freeze 4d1b3e87, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:894191e14b9f2ff77419823b4f718319165f81af105130014628c04ad90c605a)`
> - **Re-Audit Verdict:** **`APPROVED` (`9/10` — `0 Blocker / 0 Major / 0 Minor / 2 Info`, `4,771 passed, 0 failed, 0 skipped` in `1,120.49 s` / `1,121 s` wall — PR Draft `#192` UNBLOCKED)**

# PR Title: `D#49 × D#52 × I#48`: Wave 90 Reference Transfer with Regex Normalization and Hard-Coded Exact-Identity Lookup (`n = 8`)

## 1. Summary & Held-Out Results (`10032001..10032078`, `n = 8`, `df = 7`, `246.156 s <= 1,500 s`)

Testing `D#49` (`jrz97619761`'s `2026-12-07T04:29:59Z` themes: external resource use vs memorization and unseen syntax transfer) alongside `D#52` & `I#48` on `Linux CPU` (`32/32` held-out cells completed in `246.156 s` at `nice -n 15` vs `258.580 s <= 1,500 s` dev projection from `83.640 s` 3-seed calibration on `8911001, 8911012, 8911023`). The `position_only()` query-ablated control returned exact `25.00%` on every development and held-out seed.

The KV resource-use arm (`gdn_small_kv__resource_use`) reached **`100.0000%`** unseen Syntax B accuracy (`0.00060549 BPB`) with correct references and **`25.0000%`** (`14.64143989 BPB`, **`+75.0000 pp`** causal manual gap) with coherently corrupted references across all 8 held-out seeds (`1024` vs `256` out of `1024`), while retaining `100.0000%` on Syntax A (`0.0000 pp` drop). As established in the cross-family audit (`M1`, `M2`) and explicitly scoped in the remediated report (`20ffa9e3`), `gdn_small_kv` zeroes raw identifiers when a reference is present (`raw = where(any(present), 0, queries)`), routing through retrieved descriptors scored by `scores = 8 * (q @ k.T) + match(q) @ match(k).T`, whereas `training()` always calls `_world(rng, 0)` with fixed `DIALECTS[0]` (`ab -> 0, bc -> 1, cd -> 2, da -> 3`), leaving the reference redundant for `gdn_only__resource_use`. Thus, `H1` and `H3` reflect that KV identifier-erasure routing change within an unmatched training comparison, and `gdn_only` capacity remains unresolved pending a matched-incentive follow-up (`Wave 91`).

### A. 2 × 2 Held-Out Results (`n = 8` Paired Seeds `10032001..10032078`, `1,024` Answer Bytes per Condition)

| Arm | Params | A accuracy | A BPB | B correct reference | B corrupted reference | Manual gap | B correct BPB | B corrupted BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gdn_only__memorize` | 36,906 | 100.0000% | 0.00367544 | 26.5381% | 26.8311% | -0.2930 pp | 5.71739693 | 5.53618761 |
| `gdn_only__resource_use` | 36,906 | 100.0000% | 0.00031225 | 27.0996% | 27.0386% | +0.0610 pp | 5.31469896 | 5.31097389 |
| `gdn_small_kv__memorize` | 36,938 | 100.0000% | 0.00367544 | 24.4385% | 26.1719% | -1.7334 pp | 7.03136781 | 6.57626568 |
| `gdn_small_kv__resource_use` | 36,938 | 100.0000% | 0.00058456 | 100.0000% | 25.0000% | +75.0000 pp | 0.00060549 | 14.64143989 |

Per-seed correct counts (`correct reference / corrupted reference` out of `1,024`):

| Held-out seed | GDN memorize | GDN resource use | KV memorize | KV resource use |
|---:|---:|---:|---:|---:|
| `10032001` | `278 / 276` | `302 / 303` | `223 / 210` | `1024 / 256` |
| `10032012` | `264 / 250` | `287 / 283` | `257 / 227` | `1024 / 256` |
| `10032023` | `265 / 265` | `280 / 280` | `228 / 284` | `1024 / 256` |
| `10032034` | `285 / 291` | `270 / 273` | `251 / 239` | `1024 / 256` |
| `10032045` | `293 / 296` | `277 / 273` | `219 / 305` | `1024 / 256` |
| `10032056` | `267 / 265` | `251 / 252` | `305 / 258` | `1024 / 256` |
| `10032067` | `258 / 291` | `274 / 277` | `278 / 286` | `1024 / 256` |
| `10032078` | `264 / 264` | `279 / 274` | `241 / 335` | `1024 / 256` |

### B. Preregistered 7-Test Holm Step-Down Family (`df = 7`, `alpha = 0.05`) & Independent Stdlib Verification

Recomputed independently from stored cell journals (`VPS-AUDIT-CLAUDE-W90`, pure Python 3 `-I` without MLX, 5-point Gauss–Legendre quadrature over 4,000 panels for exact Student-t tail integrals avoiding `1 - CDF` FP64 cancellation; max relative difference vs `heldout.json` & report = `1.1e-13`):

| Contrast | Mean difference | Student `t` | Raw `p` | Holm `p` |
|---|---:|---:|---:|---:|
| `H1` resource use, B accuracy | +38.061523 pp | 57.684248 | 1.23462499939e-10 | 6.17312499696e-10 |
| `H1` resource use, B BPB | -3.71673015 BPB | -2.7151641 | 0.0299743781207 | 0.089923134362 |
| `H2` KV, B accuracy | +35.400391 pp | 43.064181 | 9.50323162915e-10 | 3.80129265166e-09 |
| `H2` KV, B BPB | -2.00006130 BPB | -2.6526263 | 0.0328163626211 | 0.089923134362 |
| `H3` KV × resource use, B accuracy | +75.000000 pp | 70.915091 | 2.91558124456e-11 | 1.74934874674e-10 |
| `H4` resource-trained manual gap | +37.530518 pp | 669.20592 | 4.39375335482e-18 | 3.07562734838e-17 |
| `H4` resource use, A accuracy | +0.000000 pp | 0 | 1 | 1 |

### C. Parameter Count & Executed Dense vs Nominal MACs Verification

`Executor(False)` has `36,906` parameters and `Executor(True)` has `36,938` (`+32` for rank-4 `match` Linear on 8 inputs with no bias; spread `0.086707%`). Per-arm dense vs nominal MACs verified by independent hand derivation (`VPS-AUDIT-CLAUDE-W90` & `test_dense_mac_accounting`):

| Arm | Forward dense / nominal, train episode | Forward dense / nominal, B episode | Train dense (`×8`) | Train nominal (`×8`) | Eval dense (`×8`) | Eval nominal (`×8`) |
|---|---:|---:|---:|---:|---:|---:|
| `gdn_only__memorize` | 91,968 / 91,968 | 91,968 / 91,968 | 37,131,386,880 | 37,131,386,880 | 2,260,205,568 | 2,260,205,568 |
| `gdn_only__resource_use` | 91,968 / 91,968 | 91,968 / 91,968 | 37,131,386,880 | 37,131,386,880 | 2,260,205,568 | 2,260,205,568 |
| `gdn_small_kv__memorize` | 92,544 / 92,032 | 92,544 / 92,288 | 37,727,764,480 | 37,590,138,880 | 2,274,361,344 | 2,265,972,736 |
| `gdn_small_kv__resource_use` | 92,544 / 92,288 | 92,544 / 92,288 | 37,727,764,480 | 37,658,951,680 | 2,274,361,344 | 2,268,069,888 |

### D. Methodological Scope & Audit Disclosures (`M1`, `M2`, `m1–m4` Closed)

1. **Unmatched Training Comparison & KV Identifier Erasure (`M1` Closed):** Syntax A training uses fixed `DIALECTS[0]` (`_world(rng, 0)`), so the reference adds no information beyond raw identifiers during `gdn_only__resource_use` training (`27.0996%` vs `27.0386%`, `+0.0610 pp`), whereas the KV arm zeroes raw identifiers whenever a reference is present (`raw = where(any(present), 0, queries)`). `H1` and `H3` reflect this KV identifier-erasure routing change; without structural forcing or a reference-requiring training dictionary for `gdn_only`, `gdn_only` capacity remains unresolved.
2. **Hard-Coded Exact-Identity Lookup & Regex Normalization (`M2` Closed):** Retrieval computes `scores = 8 * (q @ k.T) + match(q) @ match(k).T` over two-letter one-hot identifiers (exact match `16`, half match `8`, mismatch `0`; `e^-8 ~= 3e-4` near-one-hot prior before training), and `test_query_and_key_interventions_change_retrieval` passes with `match.weight == 0`, showing the 32-parameter learned rank-4 projection is not required. Hand-written regex `encode()` strips Python/Go wrapper syntax (`:=`, `func`, braces; keeping `;` as `0.1`) while sharing the rule template and identifier alphabet, placing learned syntax parsing and learned key-query transfer outside scope.
3. **Additional Disclosures (`m1–m4` Closed):** (a) First dev calibration (`dev-v1.json`) failed across all 4 arms (best Syntax A mean `48.828125%` shared by memorize arms; KV resource-use `25%`/`25%`, `0 pp` gap; `dev-v1` code never committed); after adding program-row readouts and KV descriptor routing, `gdn_small_kv__resource_use` alone met dev gates; (b) `5–14 BPB` in low-accuracy conditions reflects confident wrong predictions exceeding the 2-bit uniform ceiling; (c) `SHA256SUMS` references the 6 repo files by absolute path in the `feat-w90-...` worktree and omits its own hash; (d) `check_environment()` pins `tmt.__path__` to `$PWD/src/tmt` across multi-portion namespace installs, and `--mode audit --freeze-commit 4d1b3e87...` requires either `freeze` or direct parent `ca54c578` (exiting `2` at 2-commit remediation `HEAD` `20ffa9e3` by design).

---

## 2. Cross-Family Audit & Re-Audit Verification (`APPROVED`, `9/10`, `B0 / M0 / m0 / I2`)

- **Closed Findings (`VPS-REAUDIT-CLAUDE-W90`, `B 0 / M 0 / m 0 / I 2`):**
  - `M1`, `M2`, `m1`, `m2`, `m3`, `m4` all verified **CLOSED** against frozen source (`src/tmt/model/w90_external_resource_syntax_transfer.py`, `src/tmt/runtime/w90_external_resource_syntax_transfer.py`, `test/runtime/test_w90_external_resource_syntax_transfer.py`), `/var/tmp/tmt-w90-external-resource-syntax-transfer/dev-v1.json`, and `docs/w90-d49-d52-i48-external-resource-syntax-transfer.md`.
  - Git ancestry `e58ef9e9 -> 4d1b3e87 -> ca54c578 -> 20ffa9e3`: `4d1b3e87..20ffa9e3` (`+96`) and `ca54c578..20ffa9e3` (`+26/-6`) touch ONLY `docs/w90-d49-d52-i48-external-resource-syntax-transfer.md` (**`0 B` diff across all 5 frozen files**), BOM-free LF UTF-8, `0` `.local` emails, `0` co-author trailers, author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
  - Manifest `/var/tmp/tmt-w90-external-resource-syntax-transfer/SHA256SUMS` (`6d4ccf71d229e76e9c9acdf1949dc7c6dca7b9cbf92ab4f2bb1f6c43d9c10119`): **`52/52 OK`** before and after testing (`0700` dir, `0600` files, zero `0700` scripts).
  - CLI & pytest (`nice -n 15 /home/clresearch/tmt-venv-cpu/bin/python`, `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1`): live `20ffa9e3` `--mode audit` `exit 2` (`HEAD does not match the freeze commit or allowed audit child`, by design), detached scratchpad clones at `ca54c578` & freeze `4d1b3e87` both `exit 0` (`32` cells, `max_error = 4.440892098500626e-16`, evidence hash `5437ccce...`), `--out ''` & `/tmp` `exit 2`, focused (`12` tests) `0077` `0.94 s` & `0022` `0.86 s`, and full Linux CPU pytest **`4,771 passed, 0 failed, 0 skipped` in `1,120.49 s` (`1,121 s` wall)**; clean `git status -sb` before & after.
- **Open Informational Notes (`I2`):**
  - `I1`: Re-audit worktree lacked a local copy of prior manifest `04a89b1f...` for a direct 51-line diff, though the 52-entry manifest contains only one report doc entry, all 52/52 entries passed, and `SHA-256` matches `6d4ccf71...` (and W90 remediation confirmed all 51 other entries stayed byte-identical to `04a89b1f...`).
  - `I2`: Because `--mode audit` requires direct freeze parent `ca54c578`, replay at `20ffa9e3` exits `2` and must be run on detached `ca54c578` (`32` cells, `max_error = 4.440892098500626e-16`), as documented.

---

## 3. Verified 52-Entry SHA-256 Manifest (`0` BOM, `0` CRLF)

Manifest `/var/tmp/tmt-w90-external-resource-syntax-transfer/SHA256SUMS` SHA-256: `6d4ccf71d229e76e9c9acdf1949dc7c6dca7b9cbf92ab4f2bb1f6c43d9c10119` (`0700` dir, `0600` files; `docs/w90-...md` digest `fc1f115f5a660fb92ebff997f7ecfdd24d44d56b2697b78ae6da34e052dcca5b` matches HEAD `20ffa9e32096e7985485da01d28a8d966e37e9e6`):

```text
ad3a9f507b34608801ed98181e3e40e1ca013532d1520ddeb0f6687f5bb430f6  /home/clresearch/.t3/worktrees/test-model-thing/feat-w90-d49-d52-i48-ex-9c61654716d6cd1a/docs/w90-d49-d52-i48-external-resource-syntax-transfer-prereg.md
1c70dada46d44edd8466ce2a43d7d0a6e5aaed836a2910a02ec1aea6b171b099  /home/clresearch/.t3/worktrees/test-model-thing/feat-w90-d49-d52-i48-ex-9c61654716d6cd1a/scripts/run_w90_external_resource_syntax_transfer.py
b951944edbdef81d0c57b09ed0d0f0560c6bb1418baf5da9c889964a0daedf8b  /home/clresearch/.t3/worktrees/test-model-thing/feat-w90-d49-d52-i48-ex-9c61654716d6cd1a/src/tmt/model/w90_external_resource_syntax_transfer.py
44f33f82e8660d010de4f117c6e0abdc739ee22a499d795c562d4ffa470a6f31  /home/clresearch/.t3/worktrees/test-model-thing/feat-w90-d49-d52-i48-ex-9c61654716d6cd1a/src/tmt/runtime/w90_external_resource_syntax_transfer.py
e3e337a775a922b9ddad2658d4432ee6e0e138451df3168102e241262adb4466  /home/clresearch/.t3/worktrees/test-model-thing/feat-w90-d49-d52-i48-ex-9c61654716d6cd1a/test/runtime/test_w90_external_resource_syntax_transfer.py
fc1f115f5a660fb92ebff997f7ecfdd24d44d56b2697b78ae6da34e052dcca5b  /home/clresearch/.t3/worktrees/test-model-thing/feat-w90-d49-d52-i48-ex-9c61654716d6cd1a/docs/w90-d49-d52-i48-external-resource-syntax-transfer.md
509d1b8b57729960068e8371e8dd389a10b4a954e7425cc3d535449a920ab480  ./cell-10032001-gdn_only__memorize.json
97c81b280e9e03fab585e9d5316e3b569fb58e0916d67e29f55f72d1c364e6d5  ./cell-10032001-gdn_only__resource_use.json
5cd6111f429c5da7f224677c57bbdb098f0139633f700da42c54e07708cbdf66  ./cell-10032001-gdn_small_kv__memorize.json
fe9f5994d392b4f915a33a53247fcfb46f21106c34e908a7f849061d858e6cd7  ./cell-10032001-gdn_small_kv__resource_use.json
135594a791645772ae04918329aa2e9bfbd95de67c85621db18837151e5b2caa  ./cell-10032012-gdn_only__memorize.json
0f96371d9bcf440bc5e840fe7aa6d0e785edbe3abc59684d7c53b448af1f0948  ./cell-10032012-gdn_only__resource_use.json
329a7bdef963ab9c6ee52b8a2e95814e7596c8e2af775ca09e35f52a75a4b392  ./cell-10032012-gdn_small_kv__memorize.json
cef569e879ee0c8d8ac1cb025edf24be309786f286358c65763221f96871dbdc  ./cell-10032012-gdn_small_kv__resource_use.json
5ad7ece95aa090502c43daced7ce397dbbf81c90f809ef1f5ffbbd4ed4bfc14d  ./cell-10032023-gdn_only__memorize.json
f0d98d6e13b349c6c431c37d4c570db1b11d54d24a735e2b334b6c3c43ec7331  ./cell-10032023-gdn_only__resource_use.json
4ac003da211d109582c4a1ba474502e9e1a2d010b8df05f385c0853e3fcba8ed  ./cell-10032023-gdn_small_kv__memorize.json
2559720b89adfa9fb14959f9856208a115def7c5854a3e175f42fd0505ce05ce  ./cell-10032023-gdn_small_kv__resource_use.json
0bd0dbc03efc9ff818f1c045c4d2492883e822072d6333eae690d46c99120857  ./cell-10032034-gdn_only__memorize.json
33e44580db5f5ba86d2c83672a17863945386230c974cc3c9a2ffa532291824a  ./cell-10032034-gdn_only__resource_use.json
6a0b3bb27f79fe6749344008a04eaea4bda3f03dea3f0980a8ae43b1f2d18eb0  ./cell-10032034-gdn_small_kv__memorize.json
74275858605d229aaf4d3109271948d431a9f2212652467995b5756b39ffbb4a  ./cell-10032034-gdn_small_kv__resource_use.json
f76536aca878359d0f8cfd7cadcf9bc77d07d0b7717b7f3d02d59e4dba3947ac  ./cell-10032045-gdn_only__memorize.json
ee5fc9e6f8b63085427ebb907427462660e454c1c126aec1908f52812ea9d33e  ./cell-10032045-gdn_only__resource_use.json
bd920800acd69ed9576848cf61f0b002b01596ee537f8d68af8f18f01c4e2a41  ./cell-10032045-gdn_small_kv__memorize.json
9b41b639baba723497132d58833821fb03e5980886901e696b67568090271058  ./cell-10032045-gdn_small_kv__resource_use.json
b4a39eda5bbd21584258bceecd13bcbe0ee2ad1b04826a0e4562e72a8031d60b  ./cell-10032056-gdn_only__memorize.json
d8928955fa4dfecab897e062c8114206cc5bc5322723e7e3bb81d370e94af51e  ./cell-10032056-gdn_only__resource_use.json
b57a8ec5dd9ffa4e81d3e193334cb34c0928d3923dae10a98745b673cdb990d6  ./cell-10032056-gdn_small_kv__memorize.json
8062ff3de47dd9309e47b895858192f269426b258086cd963345c0cc5f683a15  ./cell-10032056-gdn_small_kv__resource_use.json
2a362fc34f6733ea6c0933736fac7335f21f1d636915f366054ce261cb72e446  ./cell-10032067-gdn_only__memorize.json
5c42f5947f0f0f5b19b70dc34da28d0b71b665dd948930b394ec1c87fe34c3bd  ./cell-10032067-gdn_only__resource_use.json
fb3f9b07abb4b8d2f8b382d0d5adf4f8a9d6756df002c4de6a35411e80eba235  ./cell-10032067-gdn_small_kv__memorize.json
127455dadc8f9388e583fdfd791871ada5f5f357981c83ce7336b4fb7cec9959  ./cell-10032067-gdn_small_kv__resource_use.json
ca69ab528a6fa057ede35cc7dcb4405e838e48b8e1d60868b080bb336871460e  ./cell-10032078-gdn_only__memorize.json
0be1406471a271d2a004128481760cfe4d2b3844fdd55ae9599bf9d3ff7b7f1e  ./cell-10032078-gdn_only__resource_use.json
c6044c49d9ce5112b3f22073d34151db16bc83e7c87e04d68df67d4079a3be61  ./cell-10032078-gdn_small_kv__memorize.json
92b54c2bd7374e0661aa77e6f6b9ecafd02ff087b68ec4fc10e0d3d2fd6d0e4b  ./cell-10032078-gdn_small_kv__resource_use.json
1d988b859174c3bf9e21290dae62d6d967d3fd4a9cf174956c3365d04408fbb8  ./dev-v1.json
a64995b2781c66df172b226959a993ce2783014d40a14c58df97453bb0408ea7  ./dev.json
d82d5b7c3a7b79554989e3d9197d66330a199a4456d20832334566144cde412e  ./heldout-start.json
5437ccce6c34c669902585ddd088dec614cde27e9d7db23351e84a0d96c0da80  ./heldout.json
1f55b643300261f895f00a1c2122f5899a1333ee20d16af196b2397cb00b3d72  ./audit-freeze.log
1f55b643300261f895f00a1c2122f5899a1333ee20d16af196b2397cb00b3d72  ./audit-report.log
4e9ae65c09d244c311f9d5034f11f1fafc6ab107ec17d8e076a7f027eadfbaf3  ./dev-v1.log
d7035b468456acf8956aa60666298df70b3dc7e7e60232ae114df1b9db9579fe  ./dev.log
6af5cc6d3ec03c1fe6d295074c73d88ee3e9805c000c792022d3cca96d7dba6b  ./git-verification.log
68487022b2211e176380cdd5fbca08462ae00e904946abcf77a9b60541b57065  ./heldout.log
d68805a8485576eec2ecd2c24d8b2a4176cc2a6b30d9226640399bb63bf9091d  ./out-guards.log
53d86e4f067a3a3b804bd21781785c67d1db50dde925ebe4299616a73878f929  ./pytest-focused-0022.log
4e0848db29dc1f5f045cac916f058797867ed3782d8922e84597a912d2757657  ./pytest-focused-0077.log
ca7f6c5b5cff00b076f1e56fe003e9dcf083c6770bfdf63dad25802ffd1ad9bb  ./pytest-full.log
```
