# Wave 30 (`D#52` / `I#48`) Preregistration: Salience-KV Capacity Overload, Multi-Binding Definitions and In-Place Key Revision

Run id `R-W30-CLAUDE-D52-SALIENCE-KV-OVERLOAD-MULTIBIND`. Built on `31980a3` (Wave 29 report). No Wave 26/28/29 file is modified; Wave 30 is purely additive (`src/tmt/model/salience_kv_v2.py`, `src/tmt/runtime/w30_kv_overload_benchmark.py`, tests, scripts, this file). This file is committed inside the freeze commit, before the single held-out execution. Dev-calibrated values (marked **[DEV]**) are filled in before the freeze and recorded in the freeze digests.

## Question

Wave 29 (`salience_kv`, `M = 16` slots) reached `99.7%` beyond-window recall, but its benchmark bound only `K = 4` definitions into `M = 16` slots (`K << M`), the streaming eval cost `40–45%` extra, and its bank-hit diagnostic undercounted (`85–94%` hit vs `95–100%` recall). Wave 30 asks the harder `D#52` questions:

1. **Capacity / overload.** With `K ∈ {4, 8, 16, 24}` made-up symbol definitions and a fixed `M = 16`, at beyond-window spans `@48/@80/@128`: where does `salience_kv` hold, where does it saturate at `K = M = 16`, and what happens at `K = 24 > M` (more definitions than slots)? How do dense `tmt0_multiscalex3+swa` (`W = 24`) and the non-content-addressed `stride_kv` control behave?
2. **In-place key revision.** With `K = 8` definitions of which `R = 4` are later re-defined to a *different* value, does a content-addressed in-place overwrite (`salience_kv_overwrite`) recall the *latest* definition and avoid *obsolete-value intrusion* better than `salience_kv` (which keeps both definitions in separate slots), dense SWA and stride?
3. **Instrumentation.** Report bank-hit, overwrite-hit, prose BPB and streaming/training/batched-probe throughput cleanly.

## Task: multi-binding symbol definitions in distracting prose

Byte-level, 4-way answer (`1–4`, chance `25%`), identical scoring to Waves 26–29 (argmax over the four answer tokens at the query-symbol position). An episode is `<S₁><d₁>;<S₂><d₂>;…` (made-up symbols `S` drawn without replacement from `A–Z`, values `d ∈ {1,2,3,4}`), then a distractor span of lowercase prose words (digits, `;`, `?` and uppercase letters never occur in it, so a definition is syntactically unambiguous; code-like distractor spans were prototyped and dropped, see Dev calibration), then `?<S_q>`. The queried value token sits **exactly `span` tokens** before the query-symbol token (`span ∈ {16, 48, 80, 128}`: `16` in-window, `48/80/128` beyond the `W = 24` window); the number of definitions after the queried one is random.

- **Capacity cells:** `K ∈ {4, 8, 16, 24}` × 4 spans, `128` probes each, balanced answers (`i mod 4`).
- **Revision cells:** `K = 8`, `R = 4` revised symbols; `[original definitions] [gap 8–40] [R re-definitions with a different value] [distractor] ?S`. The query asks a revised symbol; its **latest** value token is exactly `span` back, the obsolete one further back. Metrics: `latest` recall (predicts the latest value), `obsolete` intrusion (predicts the obsolete value; chance `25%` each).
- **Unrevised control:** same layout, query asks an *unrevised* symbol at `span ∈ {48, 80, 128}` (detects collateral damage of the overwrite rule).
- **Training mix (identical for all arms):** `800` updates, each with `8` episodes + `8` prose documents; `25%` of the episodes are revision episodes, the rest multi-binding with `K` uniform over a pool that grows `{4} → {4,8} → {4,8,16} → {4,8,16,24}` along the span curriculum `8 → 128` (first `40%` of updates); `4` queries per sequence (teacher-forced follow-ups); `lr = 8e-3` with the Wave 25–29 schedule tuple `(0.7·updates, updates, lr)`.

Bank-only capacity reference for a bank that keeps exactly `min(K, M)` of `K` uniformly queried definitions: `ref(K) = min(K,M)/K + (1 − min(K,M)/K)·25%` = `100% / 100% / 100% / 75%` for `K = 4 / 8 / 16 / 24`. It is a reference line, **not a hard ceiling** (the TMT0 trunk and the 2-tap key can add recall; dev already shows `K = 24` above `75%`).

## Blocks and arms (4, parameter-matched, spread bound `≤ 2%`)

| Arm | Stack | TMT0 `spread` |
| --- | --- | ---: |
| `tmt0_multiscalex3+swa` (dense) | 3 × `tmt0` + dense `swa` (`W = 24`) | 96 |
| `tmt0_multiscalex3+swa+stride_kv` | 3 × `tmt0` + `salience_kv` (stride control, Wave 29) | 96 |
| `tmt0_multiscalex3+swa+salience_kv` | 3 × `tmt0` + `salience_kv` (learned top-`M` salience, Wave 29) | 96 |
| `tmt0_multiscalex3+swa+salience_kv_overwrite` | 3 × `tmt0` + `salience_kv_ow` (Wave 30) | 96 |

`salience_kv_ow` (`OverwriteKVSWABlock`) is the Wave 29 salience bank plus one rule at write time. Before a token that left the local window is offered to the salience top-`M` insertion, its **address** `a_j = k_prev_proj(LN(x_{j−1})) / ‖·‖` (the previous-token component of the existing 2-tap key, i.e. the symbol the definition binds) is compared by cosine with the addresses of the filled slots; if the best match exceeds the threshold `τ` the candidate **overwrites that slot in place** (key, value, salience, position, address); otherwise the ordinary Wave 29 insertion applies. It adds **zero parameters** (exact count equal to `salience_kv`), reads only tokens already in the bank (strictly causal), and the selection is discrete/stop-gradient exactly like the Wave 29 top-`M` selection; the batched path replays the same state machine step by step (`overwrite_selection`), so the step and batched forwards agree. Unit tests pin: step-vs-batched parity `≤ 1e-5`, exactly `0.0` future-token leakage in batched and step paths, step bank == batched selection at every step, `≤ 40` attended keys, unfilled/corrupted slots contribute exactly `0.0`, gradients into the memory parameters, and `τ → 1` reduces exactly to `salience_kv`.

Narrow-trunk arms are dropped (not needed for these questions and to hold the wall-clock to `~20–35 min`).

## Dev calibration (seeds `11, 22, 33` only; raw `runs/` artifacts are gitignored)

Free choices: the overwrite threshold `τ`, the learning rate `lr` (shared by all four arms) and the training budget (`updates`, `batch_mult`). The pre-comparison selection rule: `lr` by dev convergence of the Wave 29 salience arm and the overwrite arm; then `τ` by the highest dev mean `rev_latest_beyond` of the overwrite arm (ties: the higher `τ`, i.e. fewer overwrites). Nothing else is tuned; held-out mode ignores all tuning flags. The calibration was iterative and is recorded in full, including the failures (all runs `tmt0_multiscalex3` trunk, `K` curriculum on, recall % beyond the window `@48/80/128`, mean of the listed seeds):

| Stage | Setting | Result |
| --- | --- | --- |
| pilot (seed 11, 4 arms) | `400` updates, `lr 5e-3`, `τ 0.80`, code-snippet distractors (`40%` of pieces), no `K` curriculum | nothing learns: beyond recall at `K = 4` is `32.6 / 40.9 / 44.0 / 43.0%` (dense / stride / salience / overwrite), i.e. `≈` chance |
| budget / lr probes (salience arm, seed 11) | `800×4`, `400×8`, `600×8` at `lr 5e-3`, `1e-2`, code distractors | `K = 4` recall `39–57%` |
| difficulty isolation (salience arm, seed 11, `K = 4` only, `800×8`, `lr 5e-3`) | 8 lowercase keys + prose (Wave 29-like) / 26 uppercase symbols + prose / 8 lowercase + code / 26 uppercase + code | `100% / 99.7% / 91.4% / 57.0%`: **code-like distractor spans make the task unlearnable at this budget** (also at `15%` code share: `64.1%`) |
| frozen distractors | prose only (`CODE_PROB = 0`) — code-like spans are a stated limitation of the benchmark | full mix, `800×8`, `lr 5e-3`, seed 11: `K4/8/16/24 = 100 / 100 / 96.4 / 77.6%`, latest-value `98.7%` |
| `lr` (salience arm, `800×8`) | `lr 5e-3` vs `8e-3`; `lr 1.2e-2`, `1e-2` at `400×8` | `5e-3`: converges on seed 11 only (seeds 22, 33: `K4 = 52.9 / 56.2%`; at `500×8` `K4 = 87.5 / 52.3 / 54.4%`, and the overwrite arm at `τ 0.8` fails on all three); `8e-3` at `400×8` already reaches `79.9%` on seed 11; `8e-3`: converges on **all three** seeds (`K4 = 100 / 100 / 99.7%`); `1e-2`, `1.2e-2` do not converge. **Frozen: `lr = 8e-3`, `800` updates, batch `8`.** |
| `τ` (overwrite arm, `800×8`, `lr 8e-3`) | `τ ∈ {0.80, 0.90, 0.95, 0.99}` | see below; `τ ≤ 0.80` never trains (`K4 ≈ 53%`, value-in-bank `13–25%`: low thresholds let nearly every offered token match a slot, the bank plausibly thrashes — hypothesised, not isolated), `τ = 0.60` also failed at `lr 5e-3` (not re-run at `8e-3`) |

`τ` calibration at the frozen `lr = 8e-3`, `800×8` (3 dev seeds `11 / 22 / 33`; recall %, mean in the last column):

| `τ` | `rev_latest_beyond` | `rev_obsolete_beyond` | `recall_K8_beyond` | `recall_K16_beyond` | `recall_K24_beyond` | mean latest |
| ---: | --- | --- | --- | --- | --- | ---: |
| `0.80` | 37.8 / 36.5 / 37.8 | 34.1 / 32.3 / 29.7 | 43.0 / 43.0 / 47.1 | 35.9 / 38.8 / 35.9 | 36.2 / 38.5 / 37.5 | 37.4 (no training) |
| `0.90` | 99.7 / 88.3 / 89.6 | 0.3 / 4.7 / 3.9 | 99.5 / 92.2 / 95.6 | 95.6 / 82.3 / 83.9 | 78.9 / 72.4 / 72.1 | 92.5 |
| **`0.95`** | **100 / 100 / 93.0** | 0.0 / 0.0 / 3.1 | 100 / 100 / 95.8 | 93.8 / 99.0 / 86.2 | 78.4 / 81.2 / 76.6 | **97.7** |
| `0.99` | 100 / 88.0 / 100 | 0.0 / 11.2 / 0.0 | 99.7 / 98.7 / 99.7 | 96.1 / 89.8 / 95.1 | 81.0 / 71.4 / 82.0 | 96.0 |
| `salience_kv` reference | 95.3 / 88.3 / 69.8 | 4.7 / 9.9 / 21.1 | 100 / 96.9 / 87.2 | 96.1 / 91.1 / 74.5 | 85.2 / 75.0 / 63.0 | 84.5 |

**Frozen: `τ = 0.95`** (highest dev mean latest-value recall; the dev data are the only data used to choose it). Two honest observations from dev that the held-out run tests rather than assumes: (i) a bare-addressing overwrite rule only trains at high thresholds (`τ ≥ 0.9`); (ii) `salience_kv` already recalls the latest definition `84.5%` of the time on dev even though the obsolete value token stays in the bank `56–95%` of the time, i.e. the model also recovers recency from the multi-scale TMT0 trunk, so the held-out margin of the overwrite arm is an empirical question. Dev throughput under load (`6` concurrent processes plus another agent's jobs on Host R) is not comparable with the held-out measurement.

## Held-out protocol

- Seeds `(27901, 27912, 27923, 27934, 27945)`: not used anywhere in git history, in any ref or worktree of this repository (a unit test scans `src/ test/ scripts/ docs/` for them outside Wave 30 files and pins disjointness from the Wave 25/26/28/29 and dev seeds).
- Single execution behind an `O_EXCL` lock `runs/held_out_w30_d52_kv_overload.lock`; exact-cohort and "all arms" guards in code; the output artifact must not pre-exist; frozen defaults only; workers `≤ 4` (Host R is shared with other agents' jobs; Wave 29 used 3); jobs are `(seed, arm)` pairs and every arm of a seed gets the identical token/update budget (checked at summary time).
- Statistics: paired Student-*t* (`df = n − 1 = 4`, 95% CI) over the 5 seeds, **Holm–Bonferroni within each metric over `m = 6` contrasts**: `salience − dense`, `salience − stride`, `overwrite − dense`, `overwrite − stride`, `overwrite − salience`, `stride − dense`. Metrics are separate families (no correction across metrics); the Holm metrics are `recall_K{4,8,16,24}_beyond`, `recall_K{4,8,16,24}_inwin`, `rev_latest_beyond`, `rev_obsolete_beyond`, `rev_latest_inwin`, `unrev_beyond`, `prose_bpb`, and the three throughputs. Each arm is also tested against chance (`25%`) for the beyond-window recalls, Holm over `m = 4` arms. Per-span cells, per-seed values and all diagnostics are reported without inference.

## Preregistered verdicts

**Capacity (descriptive).** For every `K` and each of `salience_kv` / `salience_kv_overwrite`: mean beyond-window recall is classified `holds` (`≥ 90%`), `degraded` (`60–90%`) or `saturated` (`< 60%`), reported as a fraction of `ref(K)`, with Holm contrasts against dense SWA and stride. The questions "does it hold at `K = M`" and "what happens at `K > M`" are answered from these tables; no pass/fail is attached.

**`overwrite_wins`** (computed by `evaluate_criterion`, stored in the artifact) iff **all** hold for `salience_kv_overwrite`: (1) beyond-window **latest** recall beats `salience_kv` (positive difference, Holm `p < 0.05`); (2) beyond-window **obsolete intrusion** is lower than `salience_kv` (negative difference, Holm `p < 0.05`); (3) latest recall beats **both** dense SWA and stride (positive, Holm `p < 0.05`); (4) no collateral damage: unrevised beyond recall `≥ salience_kv − 5 pp`; (5) no capacity regression: beyond recall at `K = 4, 8, 16` each `≥ salience_kv − 5 pp`; (6) prose BPB `≤` dense SWA `+ 0.10`.

Throughput (training, streaming eval, batched probe) is reported with Holm contrasts but never gates the verdict; losses are reported as losses. A failed criterion is reported as a failure.

## Instrumentation fixes relative to Wave 29

- **Bank hit** is measured per episode at the answer position for the queried **value** token and for the definition neighbourhood (key token / value / `;`), together with accuracy conditional on hit and on miss (`acc_given_hit`, `acc_given_miss`, counts), so recall reached through routes other than the bank (the 2-tap key, the TMT0 trunk) is separated from bank retrieval instead of appearing as an "undercount".
- **Overwrite hit** (revision cells): `new_in_bank` (latest value token present), `old_in_bank` (obsolete value token still present) and `overwrite_hit = new ∧ ¬old` (latest present, obsolete evicted).
- **Throughput** is split: `train_tokens_per_sec` (training updates only), `eval_tokens_per_sec` (streaming `model.step` prose BPB — the Wave 29 `40–45%` overhead path) and `probe_tokens_per_sec` (batched frozen probe forward, timed around the forward pass only, diagnostics excluded). Absolute tok/s are load-dependent on the shared host; within-seed arm ratios are comparable.
