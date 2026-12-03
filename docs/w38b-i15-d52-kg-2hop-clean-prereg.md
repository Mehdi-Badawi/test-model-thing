# Wave 38b I#15 × D#52 preregistration

The base is `a1f64693db246e938c40bcdb194236f4fc7c889d` on `origin/mehdi/research-showcase`. Development is restricted to `(11, 22, 33)`. The held-out seed tuple is `(5839001, 5839012, 5839023, 5839034, 5839045, 5839056, 5839067, 5839078)`. Search the base history for prior uses of these exact integers before freezing. The held-out runner requires the direct freeze commit and a clean checkout.

## Data and training

Each episode samples a fresh four-path byte graph and four candidate targets. A one-hop query asks for a direct edge. A two-hop query asks for the target of a path through a bridge. Revised graphs present four stale targets followed by four replacements for the same keys. Fact order is randomized within each phase. Typed byte ranges distinguish entity, bridge, target, and relation vocabulary. Decoys use the same raw triple layout and target vocabulary with independent keys. The query's latest required edge ends exactly 48, 80, or 128 bytes before the final query byte, beyond the 24-byte window. The model receives bytes only. Candidate restriction occurs after logits and is shared across arms.

Each seed has 16 balanced probes per hop × revision × lag cell, or 192 total. Train and evaluation use independent seed namespaces. Each training batch uses fresh graphs across both hop counts and revision states and cycles the three lags. All arms receive identical per-seed training examples. The objective adds full-vocabulary final-query cross entropy to mean byte next-token cross entropy on one of six training sentences. The held-out prose set consists of eight separate science sentences scored causally from a newline sentinel. Report summed NLL divided by byte count and ln 2. The fixed recipe uses Adam at 0.003, 96 updates, and 12 graph episodes per update. Dev checks assess this recipe before freeze.

## Models and controls

- `gdn_base` uses the repository Gated DeltaNet projections and delta recurrence with zero initial memory.
- `gdn_ppr_gated` scores causal three-byte hidden spans with learned source, relation, destination, and value projections. Softmax transitions first match source and relation 1, then compose through the inferred destination and relation 2. The read has one- and two-step masses with truncation at two steps, alpha 0.85, and a learned hop mixer. The current recurrent stream carries the residual restart. Both transitions exclude the 24-byte window. Concentration and query state determine the confidence gate.
- `gdn_salience_kv` uses `SalienceKVSWABlock` with a 24-byte local window and a 16-slot content-addressed top-salience bank.
- `gdn_ppr_salience_kv` uses the PPR residual to steer the KV query and scales KV reinjection by PPR confidence. The KV-only loss gradient must reach the PPR projections and gate, as well as KV query/key/value, salience, and bank bias weights on each dev seed.

The four arms use active residual MLP widths to keep trainable counts within 2% measured against the smallest arm. The registered counts, in the order above, are 21,619, 21,623, 21,621, and 21,625. Before any training, measure the two PPR arms' untrained four-choice accuracy on every dev seed and require each to be strictly below 45%. Chance is 25%.

## Decisions and publication

Primary metrics are unrevised 1-hop, unrevised 2-hop, revised recall pooled over hop counts, and OOD prose BPB. Report the 12 recall cells separately. Compute all six arm pairings for each primary metric using two-sided paired Student t tests by seed (`n = 8`, `df = 7`), with unadjusted 95% paired CIs and one 24-test Holm–Bonferroni family. A positive recall result requires a positive mean difference and adjusted `p < 0.05`. BPB preservation against `gdn_base` requires the upper endpoint of the paired 95% CI to be at most +0.10 BPB. A significant recall gain with preservation supports the joint claim for that metric.

Run once on Host R WSL1 Ubuntu with the existing gated CPU venv, `PYTHONPATH="$PWD/src"` and `PYTHONDONTWRITEBYTECODE=1`. The runner starts three workers, creates one persistent exclusive lock, fsyncs one header and 32 arm-seed journal rows, and publishes only after strict journal verification. Publication uses a same-directory temporary and an exclusive hard link. Journal recovery can publish a complete journal without launching training or overwriting an artifact. Save LF SHA-256 digests for the freeze and run artifacts. The report is the only post-freeze addition.

```sh
/root/tmt-venv-cpu/bin/python scripts/run_w38b_kg.py --mode held_out \
  --freeze <freeze-sha> \
  --pinned-lock /var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/held_out_w38b.lock \
  --out /var/tmp/tmt-w38b-i15-d52-kg-2hop-clean/held_out.json
```
