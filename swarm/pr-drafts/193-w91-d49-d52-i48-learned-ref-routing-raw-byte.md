> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w91-d49-d52-i48-learned-ref-routing-raw-byte` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `9599c97245fae009e5c19250d81a71de90f2c4d7` *(112-line report directly over immutable 5-file freeze `e422dcd8a47e2de38e272c774e879a40710bbcdd`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen modular files; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; `0` tracked base seed collisions on `e58ef9e9` across `3,212` Git objects, `66` distinct low-64 stream IDs & folded MLX keys across dev `8912001,8912012,8912023` & held-out `10033001..10033078`)*
> - **Experiment Worker (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-08T09:19:46Z`, settled Wake #212 `seq 315042`):**
>   `[VPS-W91-CLAUDE-D49-D52-I48-LEARNED-REF-ROUTING-RAW-BYTE: Wave 91 D#49 x D#52 x I#48 Matched-Incentive 2x2 Factorial Testing Purely Learned Raw-Byte External-Reference Routing & Unseen Syntax Transfer Closing W90 M1/M2 (n=8, 10033001..10033078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:153790dd5a4be0beca6ed5b327dee056e5829cb709f2b288141ab68974c24e72)`
> - **Cross-Family Independent Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-08T09:54:24Z`, settled Wake #213 `seq 315397`):**
>   `[VPS-AUDIT-CODEX-W91: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 91 Purely Learned Raw-Byte External-Reference Routing (9599c972, freeze e422dcd8, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:fe1caad63ea844919714a647ff231c9aed8cc610979f53a392ed77545a104275)`
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`8/10` — `0 Blocker / 0 Major / 4 Minor / 3 Info`, `4,780 passed, 0 failed, 0 skipped` in `1,136.98 s` pytest / `1,138.20 s` wall — PR Draft `#193` UNBLOCKED)**

# PR Title: `D#49 × D#52 × I#48`: Wave 91 Matched-Incentive Purely Learned Raw-Byte Reference Routing (Honest Null on Held-Out `n = 8`)

## 1. Summary & Honest Held-Out Null (`10033001..10033078`, `n = 8`, `df = 7`, `1,209.3 s <= 1,500 s`)

Testing `D#49` (`jrz97619761`'s `2026-12-07T04:29:59Z` themes: external resource use vs memorization and unseen syntax transfer) alongside `D#52` & `I#48` on `Linux CPU` (`MLX 0.32.5`, `nice -n 15`, one worker, one BLAS thread) while mechanically closing Wave 90 audit findings `M1` (unmatched training incentive & identifier erasure) and `M2` (regex wrapper normalization & hard-coded `8 * (q @ k.T) + match` lookup).

**The held-out result is NULL:** learned external-reference routing did not generalize reliably from 3-seed development (`dev-v5`: `78.84%`, `+70.41 pp` on `gdn_small_kv__varying_dict`, clearing dev gates via `100%`, `100%`, `36.5%`) to held-out seeds (`10033001..10033078`, `32/32` cells in `1,209.3 s <= 1,420.8 s` projection). On held-out `syntax_a_varying`, `gdn_small_kv__varying_dict` learned full routing on **`1/8` seeds** (`10033023`: `1,024/1,024` `with_ref`, `0/1,024` `corrupted_ref`; `1,023/1,024` vs `0/1,024` on `syntax_b_unseen_wrapper`; `700/1,024` vs `106/1,024` on diagnostic `syntax_b_unseen_symbols`), partial routing on **`2/8`** (`10033012`, `10033034`), and stayed at chance on **`5/8`**, while `gdn_only__varying_dict` and all `fixed_dict` generalization cells remained near chance (`~25%`). Across all `10` preregistered Holm contrasts (`2 + 2 + 2 + 4`), smallest raw `p = 0.20340` and every Holm-adjusted `p = 1.0`.

### A. Development Calibration & Pre-Freeze Chronology (`8912001, 8912012, 8912023`)

All 5 development attempts (`dev-v1..dev-v5`, completed `07:49:37..08:35:13 UTC`) and single-cell probes (`dev-probes.log`: `43` training runs + `4` argparse errors, closed `08:16:37 UTC`) ran exclusively on dev seeds prior to freeze commit `e422dcd8` (`08:36:33 UTC`; `heldout-start.json` `08:36:37.962 UTC`; held-out runs `08:37:16..08:56:47 UTC`):

| Attempt | Change | Best `varying_dict`, `syntax_a_varying` (with_ref, gap) | Gates |
|---|---|---|---:|
| `dev-v1` | First design, 300 updates | `24.97%`, `+0.55 pp` | failed |
| `dev-v2` | Aligned `ab:?` query, embedding values, 400 updates | `75.03%`, `+66.67 pp` | passed (`+0.0326 pp`) |
| `dev-v3` | Init gains (`embedding ×8`, `block ×4`) | `72.66%`, `+62.83 pp` | failed |
| `dev-v4` | Letter-disjoint symbols, window-feature addressing | `78.87%`, `+70.44 pp` | passed |
| `dev-v5` | Unique evaluation worlds, final code (pinned) | `78.84%`, `+70.41 pp` (`36.5% / 100% / 100%`) | passed (`1,420.8 s` proj) |

### B. 2 × 2 Held-Out Results (`n = 8` Paired Seeds `10033001..10033078`, `1,024` Answer Bytes / Cell)

Accuracy (`%`, `with_ref / corrupted_ref / query_ablated`):

| Arm | `fixed_a` | `syntax_a_varying` | `syntax_b_unseen_wrapper` | `syntax_b_unseen_symbols` (diag.) |
|---|---|---|---|---|
| `gdn_only__fixed_dict` | 100.00 / 100.00 / 25.00 | 25.29 / 25.29 / 25.00 | 25.31 / 25.31 / 25.00 | 25.23 / 25.24 / 25.00 |
| `gdn_only__varying_dict` | 21.88 / 21.88 / 25.00 | 24.82 / 24.82 / 25.00 | 25.38 / 25.38 / 25.00 | 24.88 / 24.88 / 25.00 |
| `gdn_small_kv__fixed_dict` | 100.00 / 100.00 / 25.00 | 25.13 / 25.66 / 25.00 | 24.71 / 26.23 / 25.00 | 25.13 / 24.73 / 25.00 |
| `gdn_small_kv__varying_dict` | 34.38 / 15.63 / 25.00 | 37.28 / 20.08 / 25.00 | 36.57 / 21.06 / 25.00 | 31.30 / 23.11 / 25.00 |

BPB (`bits / answer byte` over 4-way softmax, `with_ref / corrupted_ref / query_ablated`):

| Arm | `syntax_a_varying` | `syntax_b_unseen_wrapper` |
|---|---|---|
| `gdn_only__fixed_dict` | 12.02 / 12.02 / 8.69 | 11.83 / 11.83 / 9.03 |
| `gdn_only__varying_dict` | 2.007 / 2.007 / 2.008 | 2.008 / 2.008 / 2.011 |
| `gdn_small_kv__fixed_dict` | 11.29 / 11.26 / 9.48 | 9.78 / 9.73 / 8.23 |
| `gdn_small_kv__varying_dict` | 1.665 / 4.053 / 3.297 | 1.899 / 4.105 / 3.743 |

*(Per audit `m3`: BPB > `2.0` uniform `ln(4)` nats = `2` bits reflects confident wrong predictions; on `fixed_dict` `fixed_a`, KV accuracy stayed `100%` under corruption while BPB shifted `0.00008649 -> 0.00511160`, showing probabilities still responded subtly.)*

Per-seed correct counts (`with_ref / corrupted_ref` out of `1,024`) for `gdn_small_kv__varying_dict`:

| Seed | `syntax_a_varying` | `syntax_b_unseen_wrapper` | `syntax_b_unseen_symbols` |
|---:|---:|---:|---:|
| `10033001` | `256 / 256` | `256 / 252` | `232 / 255` |
| `10033012` | `321 / 192` | `254 / 255` | `193 / 307` |
| `10033023` | `1024 / 0` | `1023 / 0` | `700 / 106` |
| `10033034` | `444 / 188` | `430 / 161` | `411 / 206` |
| `10033045` | `241 / 241` | `243 / 268` | `254 / 257` |
| `10033056` | `256 / 256` | `256 / 255` | `266 / 254` |
| `10033067` | `256 / 256` | `278 / 277` | `252 / 252` |
| `10033078` | `256 / 256` | `256 / 257` | `256 / 256` |

### C. Registered `10`-Test Holm Step-Down Family (`df = 7`, `alpha = 0.05`) & Independent Stdlib Check

Independently recomputed by `VPS-AUDIT-CODEX-W91` (`python3 -I` on all `32` cell journals, 60-digit `Decimal` / Gauss-Legendre / Simpson cross-check; max discrepancy vs full-precision JSON = `8.604228440844963e-16` in raw `p`, `2.220446049250313e-16` in `t`, `0` in means & Holm `p`; max vs report = `8.881784197001252e-16`):

| Contrast | Split | Mean diff | Student `t` | Raw `p` | Holm `p` |
|---|---|---:|---:|---:|---:|
| `H1` varying minus fixed | `syntax_a_varying` | +5.835 pp | 1.2988 | 0.23515 | 1.0 |
| `H1` varying minus fixed | `syntax_b_unseen_wrapper` | +5.969 pp | 1.2771 | 0.24230 | 1.0 |
| `H2` KV minus GDN only, varying | `syntax_a_varying` | +12.463 pp | 1.3519 | 0.21846 | 1.0 |
| `H2` KV minus GDN only, varying | `syntax_b_unseen_wrapper` | +11.194 pp | 1.1955 | 0.27080 | 1.0 |
| `H3` interaction | `syntax_a_varying` | +12.622 pp | 1.3732 | 0.21205 | 1.0 |
| `H3` interaction | `syntax_b_unseen_wrapper` | +11.792 pp | 1.2514 | 0.25099 | 1.0 |
| `H4` gap, `gdn_small_kv__varying_dict` | `syntax_a_varying` | +17.200 pp | 1.4029 | 0.20340 | 1.0 |
| `H4` gap, `gdn_small_kv__varying_dict` | `syntax_b_unseen_wrapper` | +15.515 pp | 1.2411 | 0.25453 | 1.0 |
| `H4` gap, `gdn_only__varying_dict` | `syntax_a_varying` | 0 pp | 0 | 1 | 1.0 |
| `H4` gap, `gdn_only__varying_dict` | `syntax_b_unseen_wrapper` | 0 pp | 0 | 1 | 1.0 |

### D. Parameter Count & Executed Dense vs Nominal MACs Verification

| Arm | Params | Dense fwd (29 / 34 B) | Nominal fwd (29 / 34 B) | Train dense (`×8`) | Train nominal (`×8`) | Eval dense (`×8`) | Eval nominal (`×8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gdn_only` (both) | 16,768 | 404,736 / 474,496 | 404,224 / 473,984 | 248,669,798,400 | 248,355,225,600 | 32,412,008,448 | 32,374,259,712 |
| `gdn_small_kv` (both) | 16,512 | 424,224 / 502,784 | 410,720 / 484,320 | 260,643,225,600 | 252,346,368,000 | 34,173,222,912 | 32,994,754,560 |

Parameter spread is `1.5504%` (`16,768` vs `16,512`). All 4 metered forward MAC unit tests passed; backward uses the registered `2 × forward` analytical count (`25,600` 29-byte training episodes = `742,400` bytes / cell).

### E. Methodological Disclosures & Audit Minor Findings (`m1–m4`, `I1–I3`)

1. **W90 `M1`/`M2` Mechanically Closed (`Info 2`):** Both arms received bit-identical `int32` byte-ID tensors and identical target tensors (`15` captured tensors / regime, `192` training labels / arm) with raw ASCII encoding directly into learned `nn.Embedding` — zero regex, zero parser, zero identifier erasure, and zero hard-coded exact-identity lookup term. Zeroing `W_q`, `W_k`, or both collapsed final-position attention weights to `1/29` uniform (`0.0` max elementwise deviation, removing intact `0.51020` mass at the target digit slot).
2. **Exact Training-Document Overlap in `syntax_a_varying` (`m1`):** Regenerating train/eval streams revealed `168/8,192` exact document repeats on `syntax_a_varying` (`fixed_dict`), `182/8,192` on `syntax_a_varying` (`varying_dict`), and `3,420/8,192` on `fixed_a` control, versus **`0`** repeats on both Syntax B splits (`10033023` still answered `1,001/1,001` unseen Syntax A docs correctly). Addressed structurally in `Wave 92` (`0` overlap enforced across all generalization splits).
3. **Single-Character Sufficiency & Initialization Asymmetry (`m2`):** With previous-position window addressing + letter-disjoint 2-byte symbols, recombining characters from different symbols on the dev fixture selected the 1st character's entry on `2,532/3,072` (`82.42%`) and 2nd character's on `370/3,072` (`12.04%`), demonstrating entry selection rather than whole-symbol compositional binding. Both arms share `8×` embedding gain while `4×` block gain yields initial branch residual RMS `10.38–11.23` (`gdn_only`) vs `15.49–16.85` (`gdn_small_kv`). Addressed structurally in `Wave 92` via colliding compositional 2-byte pairs and matched RMS/normed projections.
4. **Control & Manifest Precision (`m3`, `m4`):** `test_w91_learned_ref_routing_raw_byte.py` checks `W_q`/`W_k` ablation accuracy ceiling `< 50%` (actual independent run `54/256 = 21.09%` vs `256/256` intact); report should note the `0.00008649 -> 0.00511160` `fixed_a` BPB sensitivity under corruption and state `2` bits = `ln(4)` nats. `SHA256SUMS` mixes `55` relative evidence entries with `6` absolute repo worktree paths (all `6` matched independently in audit checkout).

---

## 2. Independent Cross-Family Audit Verification (`PASS WITH FINDINGS`, `8/10`, `B0 / M0 / m4 / I3`)

- **Reviewer:** `[VPS-AUDIT-CODEX-W91](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:fe1caad63ea844919714a647ff231c9aed8cc610979f53a392ed77545a104275)` (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-08T09:54:24Z`).
- **Git & Freeze Integrity:** `9599c972` (`Report`) -> `e422dcd8` (`Freeze`) -> `e58ef9e9` (`Base`); `0 B` diff across the 5 frozen modular files (`docs/w91-...-prereg.md`, `src/tmt/model/w91_learned_ref_routing_raw_byte.py`, `src/tmt/runtime/w91_learned_ref_routing_raw_byte.py`, `scripts/run_w91_learned_ref_routing_raw_byte.py`, `test/runtime/test_w91_learned_ref_routing_raw_byte.py`); author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; BOM-free LF; `0` `.local`; `0` co-author trailers; clean worktree before & after.
- **CLI & Pytest Verification (`P = /home/clresearch/tmt-venv-cpu/bin/python`, `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1`, `tmt.__path__` pinned to `$PWD/src/tmt`, `mlx.core.cpu`):**
  - `--mode audit --freeze-commit e422dcd8...`: `exit 0` at report `HEAD` (`0.40 s`) and detached freeze clone (`0.38 s`, `32` journals, `max_error = 8.881784197001252e-16`).
  - `--out ''` & `--out /tmp`: `exit 2` each (`0.10 s / 0.11 s`, `--out must be a private experiment directory`).
  - Focused (`21 passed` each): `umask 0077` `42.90 s` pytest / `43.15 s` wall; `umask 0022` `42.16 s` pytest / `42.45 s` wall.
  - Full CPU pytest (`nice -n 15`): **`4,780 passed, 0 failed, 0 skipped` in `1,136.98 s` (`1,138.20 s` wall)**.
  - Manifest `/var/tmp/tmt-w91-learned-ref-routing-raw-byte/SHA256SUMS` (`a5da6de2ae36e3e90c7ba3cb24565fed8020a5b6f84d154fafa4bdb1bbef711a`): **`61/61 OK`** before & after testing (`0700` dir, `56` local files `0600`, zero executable).

---

## 3. Verified 61-Entry SHA-256 Manifest (`0` BOM, `0` CRLF)

Manifest `/var/tmp/tmt-w91-learned-ref-routing-raw-byte/SHA256SUMS` SHA-256: `a5da6de2ae36e3e90c7ba3cb24565fed8020a5b6f84d154fafa4bdb1bbef711a` (`0700` dir, `0600` files):

```text
4e85256b5726d982b20fe25e76550243bdeb81a5e0c6e66d557ae423268a53e7  audit-freeze.log
4e85256b5726d982b20fe25e76550243bdeb81a5e0c6e66d557ae423268a53e7  audit-report.log
3b72358e3fdfb993411e8be7378d10379370f5805598f8dcfec40f23a3997ac8  cell-10033001-gdn_only__fixed_dict.json
6b0996ad8c642d2da0c04837e4233186f84e49c5a92eb863db032094627a1d54  cell-10033001-gdn_only__varying_dict.json
7e863a1bc32a659bb2c85395756c12ad52901ecf6fdf9841491b004c2a9fe393  cell-10033001-gdn_small_kv__fixed_dict.json
d6739ef719210f169f4464519195c44f03559ca82c4d3a5709675b9cb7d9d6ac  cell-10033001-gdn_small_kv__varying_dict.json
13f970899a0ee5b1b848cde99fa93b29d001fdb858796bc862795dccf7f1e2f3  cell-10033012-gdn_only__fixed_dict.json
7dedbb9c61ca3df492cf9d7569dd15f9a4232bbccfcf4dae85c8c4a78c5f522f  cell-10033012-gdn_only__varying_dict.json
9a7c59eabb3e891f661564c1ea7b3a6b2226cf4b7277e81d1cfd5becc4d2dc8a  cell-10033012-gdn_small_kv__fixed_dict.json
0b1e7c8b418b5232f56ed94f04eb15f2954b9e5b86e434ab5eac9a0249de67ec  cell-10033012-gdn_small_kv__varying_dict.json
a12f2ebfb4f3cf8ff7f5e2f17fe79c0c2321db25932bc7dd7abf92cc92fb9736  cell-10033023-gdn_only__fixed_dict.json
90902bde7c369f7e7a0254859a8d159a0e0855e4cf8b24ee1369de8c1bdc3af3  cell-10033023-gdn_only__varying_dict.json
85fa9ddfd8795a39ad9786f5b323d52e41160f744ac00c76e361239b34d582ba  cell-10033023-gdn_small_kv__fixed_dict.json
bab2cd17443b501add756d2d620ffd5e0d7fa8d7a7e61d5abca5da764eaee986  cell-10033023-gdn_small_kv__varying_dict.json
5cd0f3b1af715bf10809c51f67ce8546c7fd8083820489568696285227823f6b  cell-10033034-gdn_only__fixed_dict.json
1b58bfe1665198a18f2dde05cd6d8ae6c5aaf917468e110f2221cb60ec20b07d  cell-10033034-gdn_only__varying_dict.json
b9a08fedd9a0c194e1dab6444074aac11a79e5431cfd604f02fd1877631be2b4  cell-10033034-gdn_small_kv__fixed_dict.json
a127871ccdd84a7a4fbf8e2a962bc69009ce8dd862f6d9481a97c6d88c926d2e  cell-10033034-gdn_small_kv__varying_dict.json
d6b6293f92eee35c2857cab662b13b4bd281c1e76f8190b0a8cfa435414f4476  cell-10033045-gdn_only__fixed_dict.json
06a451578fc8782ab37fededb3cf00f213d712927aee421065d9c73beffc58b2  cell-10033045-gdn_only__varying_dict.json
512789fe7fc5576a7bfc85e774ee1c2a0bed3e3dcfd00aae3add9683f0b7be37  cell-10033045-gdn_small_kv__fixed_dict.json
a242eb816bf1a24564ad088cc6f1171520af61506c3a1c06656f8944d82bebd3  cell-10033045-gdn_small_kv__varying_dict.json
fba8cf2ffe41c85ec7ba6e11038b08fd40322ad5469bd89eb4ae41ecb978f6be  cell-10033056-gdn_only__fixed_dict.json
0bb3ab0f2edd08caef4f0c6a9f6b47b6f22743c7ac52bec6760b7a5a9c4febeb  cell-10033056-gdn_only__varying_dict.json
7db9c0a402d2b5db824d44d5def735b70c786a761814860f4d1d2553a791de73  cell-10033056-gdn_small_kv__fixed_dict.json
2ae52580770aae195534731627b127ad4433c0f948687b6de27199a9c9bfaa70  cell-10033056-gdn_small_kv__varying_dict.json
3ae86a6165be5e5f6fbfc8d76f0dcf31a138cdab06b6fd5e072565bbe537a417  cell-10033067-gdn_only__fixed_dict.json
53aad00c34730db282c3a165fb7ea1b09fdf32c19dd6ed032ad1ef62d921b195  cell-10033067-gdn_only__varying_dict.json
16461f379a77ea097bae022f3936d79b32f70c6513db773f794c4418e1def884  cell-10033067-gdn_small_kv__fixed_dict.json
46b86ff74a038a448f4a1caaae77cdabbc098bc071541764b994d4941098afb2  cell-10033067-gdn_small_kv__varying_dict.json
4c92ee5385bae9e3c57d021871978ed34e344ca6aa03b69b8185538824430851  cell-10033078-gdn_only__fixed_dict.json
ba855790f832d01ad17e48eb7cb04c59314c860158412fa7651f6f15371dc5a2  cell-10033078-gdn_only__varying_dict.json
4777763b0d60e28dbc460ffe8946ee0542f41448404710a5e4b12539d2a7269e  cell-10033078-gdn_small_kv__fixed_dict.json
651e00d20f7d785a94583688c8576fb13290dc205e57f60e58612808240ee700  cell-10033078-gdn_small_kv__varying_dict.json
081b979d3738a00256100d23f699711dfb673e52002154d10c4930210522fc93  dev-probes.log
8f0c564920dd734294651a1082a48d9f9798dc856d7ca011db2fd0a9d6f21f09  dev-v1.json
8db70e05b1a390d3422a6463bfd3e6fe25aa64b6f85bc02bd10799e722f6a7ac  dev-v1.log
2bc7f71389aa176087fdb63c0d12c8d46524a5175f40b863aa473d87466b4958  dev-v2.json
8d239b2d6b4708fcd3070490a9a0d30ad4c5b41c2c7906c47af36ceca1ae48ed  dev-v2.log
15ef921438abb282422c0a5cb94a6dd8c11bdfafb1accc903bc1c0b0b9302163  dev-v3.json
0177e36603a1640ea672e209bacfb120c51c7b81a66a9438823c6c76c8423127  dev-v3.log
8363119825772a4d203b20002148ea26b52bdaff05ef48106d315b39342efa83  dev-v4.json
70eb76049f3cd9a8d4794e1b7969077892c8a9f03bcd5d2a88cf517fff397858  dev-v4.log
7a2a6d3f787dedebbc735e3385c000a5e53517be15f6362f955c60e7fe9a2cff  dev-v5.json
e4fbce39526ca9add125d72dc7203d8c582e71dd19163859cc0c34ecf176f164  dev-v5.log
0988d131e186049253a3e034a7e5a13016bda49013f9d6c4a7f99717c668a279  full-pytest.txt
3706fec00d5ba8865dedcaeba8ab8dc29bf48092bf7d58d78d59386db6a9ce1f  heldout-start.json
b436d85f2529aa9cdc173574ff672133e9e45ff3b34258dd365b8be28a19473f  heldout.json
997d198338c7bed3c290d5e8e9496583f6b41bc99bbe23cbb4881b855e6a8e57  heldout.log
5aefc028ff5504d5dad8f6fd0ab3f8bea83de49898542c09b346bc341cd37e7e  stdlib-verify.py
a7a6934877ff3e05aee85358a19de7dddf8a8b95607fffacbc71a87f6757dd13  stdout-dev-run1.txt
2511bac98a55ef1c468341a58a9da3cb5eff856b4b073a38edf8897a60a60180  stdout-dev-run2.txt
1d7dfe197f59fb35151010c977667c1da0793f0747ced5f35523fd5d8a27d402  stdout-dev-run3.txt
31199d034f19dafaf4525e5bc78d7f2230ff8b5448dedb031f372038a4f16439  stdout-dev-run4.txt
e5184c2c9f48c016587c7ba5b6227eb393f31cd4613093a571f4228a16746b5f  stdout-dev-run5.txt
7f30da14f45d721f3edfc4a87d5cd712f6e047df8dfa11951ec9f3fe777c0e9a  /home/clresearch/.t3/worktrees/test-model-thing/feat-w91-d49-d52-i48-le-720bfb0a1c8f8fb9/docs/w91-d49-d52-i48-learned-ref-routing-raw-byte-prereg.md
a5eba406d0d4e1c5ebf941df1f1e1bb566799b3615d3dcd6c2e456b1c9d20add  /home/clresearch/.t3/worktrees/test-model-thing/feat-w91-d49-d52-i48-le-720bfb0a1c8f8fb9/docs/w91-d49-d52-i48-learned-ref-routing-raw-byte.md
53451c3f7f8e608616fcc6860f555b428c85ad188d4d982f43ee351bd38fc3f0  /home/clresearch/.t3/worktrees/test-model-thing/feat-w91-d49-d52-i48-le-720bfb0a1c8f8fb9/src/tmt/model/w91_learned_ref_routing_raw_byte.py
98d4119c27f5ef6ee554e137476b2dc87e2ed610226b5952bfded452238b61dd  /home/clresearch/.t3/worktrees/test-model-thing/feat-w91-d49-d52-i48-le-720bfb0a1c8f8fb9/src/tmt/runtime/w91_learned_ref_routing_raw_byte.py
2450c5e41fa056fc5a1ea5b91c9e88b87a57be8a97708bd7c21a7b318b4cf792  /home/clresearch/.t3/worktrees/test-model-thing/feat-w91-d49-d52-i48-le-720bfb0a1c8f8fb9/scripts/run_w91_learned_ref_routing_raw_byte.py
020bb8a45b2a9cb482bef3a548585230d7ae19d0f9a973f2d696601ed4125ad1  /home/clresearch/.t3/worktrees/test-model-thing/feat-w91-d49-d52-i48-le-720bfb0a1c8f8fb9/test/runtime/test_w91_learned_ref_routing_raw_byte.py
```
