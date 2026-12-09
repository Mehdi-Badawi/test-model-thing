> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w92-d49-d52-i48-tied-norm-compositional-raw-byte` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit SHA:** `027ba30a02a1af4788acf7faa6859d56cad95611` *(`+197/-0` report-only `docs/w92-d49-d52-i48-tied-norm-compositional-raw-byte.md` directly over immutable 5-file freeze `b48a9e5ebbb4457860defae44158c88f0ef1f7a0`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen modular files; `REPO_SHA256SUMS` matches `HEAD`; author/committer `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` `.local` emails; ZERO co-author trailers; BOM-free LF; clean `git status --short` before and after testing; `0` tracked seed collisions across `3,212` reachable Git objects; `88/88` distinct stream IDs & folded MLX keys across dev `8920001,8920012,8920023` & held-out `10034001..10034078`; `0/8,192` train/eval document overlap across all `4` generalization splits)*
> - **Experiment Worker (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-08T12:32:21.240Z`, settled Wake #215 `seq 316416`):**
>   `[VPS-W92-CODEX-D49-D52-I48-TIED-NORM-COMPOSITIONAL-RAW-BYTE: Wave 92 D#49 x D#52 x I#48 Tied-Norm Q/K Symmetry-Breaking & Compositional 2-Byte Raw-Byte External-Reference Routing Closing W91 Null & m1-m4 (n=8, 10034001..10034078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:9a3cf14c6e645999652fbeaa38cdf98990222e269db434bf5dc87deea3c32a77)`
> - **Cross-Family Independent Audit (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `isolation: shared`, completed `2026-12-09T12:05:50.389Z`, auto-settled `2026-12-09T12:05:50.469Z`):**
>   `[VPS-AUDIT-CLAUDE-W92: Independent Cross-Family Code, Method, Statistical, MACs & Full CPU Pytest Audit of Wave 92 Tied-Norm Compositional Raw-Byte Routing (027ba30a, freeze b48a9e5e, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:f2d712d513bd7b61783d001c998b3fb4ff8de0307904740062a13ace72ff3368)`
> - **Audit Verdict:** **`PASS WITH FINDINGS` (`9/10` — `0 Blocker / 0 Major / 5 Minor / 3 Info`, `4,789 passed` in `1,350 s` exit `0`, `49/49` `SHA256SUMS` `OK` — PR Draft `#195` UNBLOCKED)**

# PR Title: `D#49 × D#52 × I#48`: Wave 92 Tied RMS-Normalized Q/K Symmetry-Breaking & Compositional 2-Byte Raw-Byte Reference Routing (`n = 8`)

## 1. Summary & Honest Registered Criterion Disclosure (`10034001..10034078`, `n = 8`, `df = 7`, `1,083.606 s`)

Tests tied RMS-normalized `W_qk` projections with a trainable log-temperature (`Tied KV`) against untied `W_q`/`W_k` (`Untied KV`) and `GDN only` (`20`-wide MLP) across colliding compositional 2-byte raw-byte external references (`D#49`, `D#52`, `I#48`) on Linux CPU (`MLX 0.32.5`, `nice -n 15`, one worker, one BLAS thread), closing Wave 90 `M1`/`M2` and Wave 91 train/eval overlap & 1-byte shortcut issues.

**Registered joint `H1` criterion (positive Holm-adjusted advantage on BOTH `H1a` & `H1b`) was NOT met (`m1`):**
- On `Varying A`, `H1a` (`Tied KV varying - Untied KV varying`) reached `+26.2207 pp` (`raw p = 0.0820895`, **`Holm p = 0.0820895 > 0.05` NS**), driven by seed variance across `3/8` untied collapses (`10034012`, `10034056`, `10034078` — `m2`).
- On `Wrapper B`, `H1b` passed (`+52.9053 pp`, `raw p = 0.00128886`, **`Holm p = 0.00257771`**).
- All remaining registered contrasts (`H2a`, `H2b`, `H3a`, `H3b`, `H4a`, `H4b`) cleared Holm adjustment, and `Tied KV varying` reached **`100.00%`** (`8/8`) on descriptive `Recombined A` and **`89.94%`** on `Novel keys B` (`100.00%` `Fixed A`, `100.00%` `Varying A`, `98.66%` `Wrapper B`).

### A. Development Runs & Chronology (`8920001, 8920012, 8920023`)

`12` development cells per attempt (`Varying A / Wrapper B / Recombined A` intact-reference accuracy):

| Attempt | Wall | 32-cell projection | Untied varying | Tied varying |
|---|---:|---:|---:|---:|
| `dev-v1` | 384.117 s | 1,159.126 s | 75.20 / 74.71 / 75.10% | 100.00 / 97.53 / 100.00% |
| `dev-v2` | 386.837 s | 1,144.294 s | 100.00 / 64.26 / 89.23% | 100.00 / 98.40 / 100.00% |

`dev-v2` reserved individual 2-byte keys for recombination probing and partitioned train/eval worlds across seeds. Observed timestamps run strictly sequentially: `dev-v2.json` `11:51:39`, freeze commit `b48a9e5e` `11:51:41`, `heldout-start.json` `11:52:17`, held-out cells `11:52–12:10`, `heldout.json` `12:10:21`, report commit `027ba30a` `12:30:54` *(audit `m3` notes only `dev-v1-source.tar` was archived, not `dev-v2` source)*.

### B. Held-Out Results (`32/32` Cells in `1,083.606 s`, `1,024` Queries / Cell)

Mean intact-reference accuracy (`%`):

| Arm | `Fixed A` | `Varying A` | `Wrapper B` | `Novel keys B` | `Recombined A` |
|---|---:|---:|---:|---:|---:|
| `GDN only` | 21.88% | 24.52% | 25.28% | 25.13% | 25.28% |
| `Untied KV, varying` | 74.99% | 73.78% | 45.75% | 31.12% | 62.39% |
| `Tied KV, fixed` | 100.00% | 26.26% | 26.22% | 26.27% | 26.29% |
| `Tied KV, varying` | 100.00% | 100.00% | 98.66% | 89.94% | 100.00% |

Controls:
- **Fixed-dictionary corruption control:** `Tied KV, fixed` kept **all `8,192` `Fixed A` predictions unchanged** under reference corruption (`100.00%` intact/corrupted accuracy; BPB `0.00021278 -> 0.00025001`).
- **`query_ablated` control:** **`25.00%` (`256/1,024`) across all `160` arm × seed × split evaluations** (`ln(4)` nats = `2.0` uniform BPB).

Per-seed correct counts (`intact / corrupted` out of `1,024` for **`Varying A · Wrapper B`**):

| Seed | `GDN only` | `Untied varying` | `Tied fixed` | `Tied varying` |
|---:|---|---|---|---:|
| `10034001` | `270/270 · 250/250` | `1024/0 · 307/227` | `266/257 · 257/257` | `1024/0 · 1018/0` |
| `10034012` | `234/234 · 266/266` | `247/245 · 254/254` | `272/270 · 247/249` | `1024/0 · 1024/0` |
| `10034023` | `256/256 · 268/268` | `1024/0 · 355/201` | `280/217 · 273/242` | `1024/0 · 1024/0` |
| `10034034` | `248/248 · 256/256` | `1024/0 · 1022/0` | `223/223 · 252/225` | `1024/0 · 1024/0` |
| `10034045` | `251/251 · 266/266` | `1024/0 · 527/153` | `271/271 · 260/260` | `1024/0 · 1024/0` |
| `10034056` | `251/251 · 252/252` | `254/254 · 256/256` | `315/268 · 334/263` | `1024/0 · 995/6` |
| `10034067` | `256/256 · 256/256` | `1024/0 · 772/79` | `259/236 · 239/232` | `1024/0 · 949/16` |
| `10034078` | `243/243 · 257/257` | `423/218 · 255/268` | `265/243 · 286/242` | `1024/0 · 1024/0` |

### C. Registered `8`-Test Holm Step-Down Family (`df = 7`, `alpha = 0.05`)

Independently recomputed by `VPS-AUDIT-CLAUDE-W92` via `python3 -I` stdlib from raw cell JSON (`0` mean error across all `5 × 3 × 4` means; Simpson tail matched `heldout.json` to `~1e-18`, closed-form tail `max error = 2.8e-14`; repo audit `2.22e-16`):

| Test | `Δ` percentage points | Raw `p` | Holm `p` |
|---|---:|---:|---:|
| `H1a` | +26.2207 | 0.0820895 | 0.0820895 |
| `H1b` | +52.9053 | 0.00128886 | 0.00257771 |
| `H2a` | +75.4761 | 1.56501e-14 | 1.09550e-13 |
| `H2b` | +73.3765 | 8.26633e-12 | 4.13316e-11 |
| `H3a` | +73.7427 | 8.68588e-12 | 4.13316e-11 |
| `H3b` | +72.4365 | 2.01366e-10 | 6.04098e-10 |
| `H4a` | +100.0000 | 0 | 0 |
| `H4b` | +98.3887 | 6.51741e-12 | 3.91045e-11 |

*(Note `m4`: `H4a` identical `100`-point gaps across all `8` seeds use the registered `t = +inf, p = 0` convention.)*

### D. Parameter Count, State & Forward MACs Verification

| Backbone | Parameters | Syntax A Fwd MACs (`dense / nominal`) | Syntax B Fwd MACs (`dense / nominal`) |
|---|---:|---:|---:|
| `GDN only` | 16,000 | 382,464 / 381,952 | 448,384 / 447,872 |
| `Untied KV` | 16,000 | 402,648 / 392,392 | 476,128 / 462,152 |
| `Tied KV` (both regimes) | 15,745 | 395,224 / 384,968 | 467,424 / 453,448 |

- Parameter spread: **`1.6196%`** (`16,000` vs `15,745`); dense training MAC spread: **`5.2774%`** (`m5`; tied arm is `2.84%` cheaper than untied on dense training MACs); state size: `2 heads × 16 × 16 = 512` floats per sequence across every arm.
- Initial RMS parity: whole-branch initial RMS `0.349998–0.350002` (**`0.000937%`** spread); last-position RMS `0.1321–0.4481` (not matched, disclosed in report).

### E. Methodological & Audit Findings (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m5 / I3`)

- **W90 `M1`/`M2` Mechanically Closed:** All arms draw from bit-identical `training(random.Random(stream_id(seed, 'train')))` `int32` byte-ID streams & targets and share bit-equal embedding, recurrence, and classifier init weights; zero regex, wrapper parser, or exact-match lookup term; zeroing `W_q`/`W_k`/`W_qk` yields uniform attention; `1`-byte key gives `<= 50%` ceiling, `query-blind oracle` `25%`, disjoint `18` train vs `18` recombined keys.
- **Minor Findings (`5`):**
  1. **`m1` Headline vs Registered `H1` Criterion:** Registered criterion requires positive adjusted advantage on BOTH `H1a` & `H1b`; since `H1a` had `Holm p = 0.0820895`, the registered tied-reader `H1` criterion is unmet on both wrappers (`H1b` passed cleanly).
  2. **`m2` `H1a` Fragility:** Driven by `3/8` untied varying seeds (`10034012`, `10034056`, `10034078`) collapsing to chance.
  3. **`m3` Missing `dev-v2` Source Tar:** Archive includes `dev-v1-source.tar` only (`dev-v2.json` `11:51:39` -> freeze `11:51:41`).
  4. **`m4` `H4a` Zero-Variance Convention:** Registered `t = +inf, p = 0` convention flagged accurately in report.
  5. **`m5` `5.2774%` Dense Training-MAC Spread:** Tied KV is `2.84%` cheaper on dense train MACs than Untied KV (disclosed in report; directionally favors untied on compute).
- **Info Findings (`3`):** `tmt.__path__` secondary worktree portion pinned properly to `$PWD/src/tmt`; negative `--out /tmp/...` hits the `"must be an owned 0700 directory"` exit-2 guard because nonexistent; single-family cross-review (`Claude Sonnet 5.5 medium` auditing `Codex gpt-6.2-sol medium`).

---

## 2. Independent Cross-Family Audit & Verification (`9/10`, `4,789 passed` in `1,350 s`)

- **Reviewer:** `[VPS-AUDIT-CLAUDE-W92](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:f2d712d513bd7b61783d001c998b3fb4ff8de0307904740062a13ace72ff3368)` (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, `isolation: shared`, completed `2026-12-09T12:05:50.389Z`, auto-settled `12:05:50.469Z`).
- **Git & Encoding:** `HEAD == 027ba30a02a1af4788acf7faa6859d56cad95611`, `HEAD^ == b48a9e5ebbb4457860defae44158c88f0ef1f7a0`, `e58ef9e9729b2bb5854ba57b4555a02e0a243709` ancestor; `+197/-0` report-only (`0 B` diff across 5 frozen files); `REPO_SHA256SUMS` matches `HEAD`; `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; `0` trailers / `.local`; BOM-free LF; clean `git status --short` before and after.
- **CLI & Pytest (`/home/clresearch/tmt-venv-cpu/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`):**
  - `--mode audit`: `exit 0` (`32` cells, `8,192` docs/split, `0` overlap, `max_error = 2.22e-16`, matching `heldout.json` digest); negative `--out ""` and `--out /tmp/w92-reviewer-nonexistent`: both `exit 2`.
  - Focused Wave 92 pytest: **`29 passed`** under `umask 0077` (`20.0 s`) & **`29 passed`** under `umask 0022` (`18.7 s`) (`16.96 s` / `17.75 s` in author run).
  - Full Linux CPU pytest (`nice -n 15`, `-p no:cacheprovider`): **`4,789 passed` in `1,350 s`, `exit 0`** (`4,789 passed in 1,190.91 s` on detached freeze in author run).
- **Evidence Manifest:** `/var/tmp/tmt-w92-tied-norm-compositional-raw-byte/SHA256SUMS` (`49` entries, `50` files total in `0700` dir with `0600` perms, zero executables, manifest SHA-256 **`d4eb358e1c027f1ad693baf02eba9068ed008fb6adfe45c6a620bbca46097b36`**): **`49/49 OK`** before and after testing.
