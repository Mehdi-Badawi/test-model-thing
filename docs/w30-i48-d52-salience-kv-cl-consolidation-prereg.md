# Wave 30 preregistration: SalienceKV x continual learning (`R-W30-CLAUDE-I48-D52-SALIENCE-KV-CL-CONSOLIDATION`)

Frozen before the held-out run. Code: `src/tmt/runtime/w30_salience_kv_cl.py`; launcher `scripts/w30_salience_kv_cl_run.py`; report `scripts/w30_salience_kv_cl_report.py`; tests `test/runtime/test_w30_salience_kv_cl.py`. Wave 26/28/29 files are untouched (new code imports them read-only).

## Question

Wave 29 showed `SalienceKVSWABlock` (`W = 24` dense causal SWA + `M = 16` bounded causal write-gated KV bank) breaks the beyond-window recall wall. Does training it sequentially over four domains `D1 -> D2 -> D3 -> D4` corrupt the learned write-gate scorer and cause beyond-window forgetting on `D1-D3`? Can a replay + write-gate/output-KL anchor, or freezing the scorer after `D1`, protect prior beyond-window recall within `<= 25,000 B` without blocking `D4` learning?

Naming note: the task text calls the scorer `salience_proj`. In code it is the two linears `sal_cur` and `sal_prev` of `SalienceKVSWABlock` (`score_t = sal_cur(norm x_t) + sal_prev(norm x_{t-1})`). "Frozen `salience_proj`" means both are frozen. `mem_bias` and all key/value/query projections stay trainable.

## Domains

Four domains, each a 4-binding key-value association task (4-choice answer) plus domain prose. Every symbol role is pairwise disjoint across all domains (tests enforce this, including filler/prose letters vs symbols).

| Domain | keys | values | separator | filler/prose |
| --- | --- | --- | --- | --- |
| D1 harbor | `A B C D` | `1 2 3 4` | `;` | harbor words |
| D2 foundry | `K L M N` | `5 6 7 8` | `,` | foundry words |
| D3 garden | `# $ % &` | `( ) [ ]` | `:` | garden words |
| D4 kitchen | `@ ~ ^ *` | `< > = +` | `\|` | kitchen words |

Episode: optional random lead-in (0-7 filler bytes, so no span lands on a fixed absolute-position lattice) + bindings + exact filler so the queried value is exactly `span` tokens before the answer position + `?` + key. Probes at spans `16` (in-window), `48/80/128` (beyond), 96 per span per domain, queried key exactly balanced against the answer (query index `(i//4)%4`, answer `i%4`); the answer is independent of key and position. 4-choice recall takes the argmax restricted to the domain's own four value symbols; chance 25%. Prose train/eval sentences are disjoint combinations. `bank_hit` (queried value token inside the bank at the answer position) is measured on prior and current domains for salience arms.

Rationale for disjoint value alphabets (dev finding, see below): with a shared value alphabet the scorer can learn "digit => salient" once and never needs to change.

## Training protocol

Single model per arm/seed, trained `D1` (600 updates), then `D2`, `D3`, `D4` (200 updates each). Per update: 8 association episodes + 8 prose docs of the current domain (spans curriculum 8 -> 128 over the first 40% of each stage), AdamW (peak lr `5e-3` on D1, `2e-3` later, linear tail, optimizer reset per stage), grad clip 2.0, CE-only loss as Wave 29. Replay arms add 8 sampled replay records per update. After every stage all four domains are evaluated (recall @16/48/80/128, bank-hit, prose BPB) and the scorer is compared with its `D1` snapshot.

## Arms (6; parameter spread <= 2%: dense 42,545 vs SalienceKV 42,646 = 0.24%)

1. `tmt0_multiscalex3+swa :: online_zero_replay`
2. `tmt0_multiscalex3+swa :: uniform_ce_replay_25kb`
3. `tmt0_multiscalex3+swa+salience_kv :: online_zero_replay`
4. `tmt0_multiscalex3+swa+salience_kv :: uniform_ce_replay_25kb`
5. `tmt0_multiscalex3+swa+salience_kv :: salience_gate_kl_anchor_25kb`
6. `tmt0_multiscalex3+swa+salience_kv :: frozen_gate_replay_25kb` (scorer frozen from the start of D2; frozen modules leave `trainable_parameters`, so AdamW weight decay cannot move them; parameters verified bit-identical)

## Replay budget (`<= 25,000 B`, identical for all replay arms)

Record cost = `8 + len(seq) + 2 * n_ans` (+ anchor bytes for arm 5). `ReplayBuffer.add` rejects any record that would push the total over the cap. After each of D1-D3 the buffer is uniformly rebalanced across seen domains (each keeps a prefix within `cap // n_seen`), then the new domain fills its share. Records are 3 association episodes per prose document, taken from the stage's own training stream. The buffer after D3 trains D4 (D4 records are never replayed and not stored).

Arm 5 anchors (teacher = the model at the end of the stage that produced the record) are charged inside the same cap, per record: fp16 gate scale (2 B) + one int8 gate logit per input token + per anchored position `K = 4` x (uint16 token id + int8 relative logit) = `2 + n_inputs + 12 * A` B, `A <= 6` anchored positions (answer positions first, then evenly spaced; positions are a deterministic function of the record and not stored). Loss: `CE + 0.05 * MSE(gate, teacher gate) + 0.5 * KL(teacher top-4 || student, renormalized over the same 4 ids)`. Anchors reduce the number of records the cap can hold (~92 vs ~236): that trade-off is part of the arm.

## Metrics (after D4)

Prior (`D1-D3` mean) and `D1` per-domain recall @16 and beyond (@48/@80/@128 and mean); current `D4` @16 and beyond; forgetting = mean over D1-D3 of (beyond-window recall right after learning the domain) - (after D4); prose BPB prior/`D4`; bank-hit prior/current; scorer cosine and relative L2 vs the D1 snapshot; probe-gate rank drift (1 - Spearman) and quantile W1 shift on fixed D1 probe prompts; exact replay bytes (peak and as used while training D4, anchors separately), records, unique records, answer facts (answer positions stored; "unique facts" = unique stored records and answer facts); train and streaming-eval throughput.

## Statistics

Seeds `(28101, 28112, 28123, 28134, 28145)`, one held-out execution. Paired two-sided Student-t on per-seed differences (`df = 4`), reported with the standard 95% paired CI, Holm-Bonferroni `p_holm` over the 8 comparisons per metric, and `Sig` (`p_holm < 0.05`). No Holm-adjusted CI is reported. Contrasts `(a - b)`: (3,1), (4,2), (4,3), (5,4), (6,4), (5,6), (2,1), (5,2). Also: each arm's `prior_beyond`, `d1_beyond`, `cur_beyond` vs the 25% chance floor, and each arm's forgetting vs 0 (Holm over 6 arms).

## Preregistered verdicts

`forgetting_confirmed`: zero-replay SalienceKV (arm 3) loses `>= 10 pp` mean D1-D3 beyond-window recall between the end of each domain and D4, with 95% paired CI above 0.

A protector `P` in {arm 5, arm 6} `protects` iff all hold versus arm 4: (1) D1-D3 beyond-window recall higher with `p_holm < 0.05` and positive mean difference; (2) its D1-D3 beyond-window recall `> 60%`; (3) D4 beyond-window recall `>= arm 4 - 10 pp` and D4 @16 `>= 90%`; (4) D1-D3 prose BPB `<= arm 4 + 0.10`; (5) replay + anchors `<= 25,000 B` on every seed. Secondary readings (not gating): prose BPB, gate drift, throughput.

## Dev calibration (seeds 11, 22, 33 only; no held-out seed was run)

- Trial A (shared value alphabet `1234` for all domains; 600/200 updates; arms 1-4 completed, stopped before arms 5-6): zero-replay SalienceKV kept beyond-window recall (D1 beyond-window 100/92/73 right after D1 -> 100/91/72 after D4 on seeds 22/11/33) while D1-D3 prose BPB rose from ~0.35 to 5-6. Diagnosis: the gate can learn a domain-independent "value digit" detector, so the design could not probe write-gate drift. Changed before any further run: disjoint per-domain value alphabets and a domain-aware 4-choice evaluator.
- Trial B (final design, all 6 arms, 3 seeds, df = 2): prior beyond-window recall / D1 beyond / D4 beyond: arm 3 64.5 / 45.7 / 99.7; arm 4 92.8 / 93.2 / 92.3; arm 5 92.9 / 87.6 / 96.1; arm 6 90.1 / 88.8 / 89.2 (dense: 32.8 / 27.0 / 51.6 zero replay, 48.3 / 47.2 / 54.5 replay). Zero-replay SalienceKV forgot 28.7 pp; scorer cosine to D1 0.82, probe-gate rank drift 0.34 (anchor arm 0.02). Uniform replay already restores most recall, so the protection clause (1) is expected to be hard to pass; this is not tuned for.
- No tuning of `lambda_gate = 0.05`, `lambda_kl = 0.5`, replay batch 8, or the criterion thresholds was done (thresholds were written before trial B). Only the update counts (600/200) were set from trial runs.

## Disclosures / limits

Held-out is a single execution with 5 seeds; the dense arms sit near 50% on every span (a Wave 29-inherited floor), so dense-vs-SalienceKV contrasts mostly restate Wave 29. The gate-drift metrics use the final salience block only. Anchors are computed from the model at the end of the producing stage. Synthetic byte-level domains: results do not transfer to natural-language CL without further evidence.
