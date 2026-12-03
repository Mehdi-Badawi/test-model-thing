# Wave 41 results · D#41 × I#48 × D#52

Sliding-window attention (SWA) reduced peak attention state from 20,576 to 2,656 bytes at 256 streamed bytes, an 87.1% reduction versus global attention. Its logical state stays bounded as context grows. On this Host R run SWA streamed 507.0 tok/s versus 600.9 for the global implementation. SWA recall ranged from 23.73% to 26.27% against 25% chance, and all 20 registered recall contrasts had Holm-adjusted p = 1.00. On unseen prose, SWA improved on pure TMT0 and GDN improved on SWA. The result gives a concrete reason to choose SWA when attention state is the limiting resource in this setup. [Wave 41 preregistration](w41-d41-i48-swa-vs-alternatives-prereg.md)

## Held-out results

Each recall cell pools 1,024 four-choice probes (128 per seed × eight seeds). Prose BPB summarizes the same 539 unseen scored bytes per model, from eight sentences held apart from the training and development text. Attention and recurrent bytes are measured logical streaming state at 256 tokens, and tok/s is pooled tokens divided by summed per-cell seconds under four-worker scheduling.

| Arm | Backbone params | Total params | @16 | @48 | @80 | @128 | Prose BPB | Peak attention bytes | Peak recurrent bytes | Stream tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_tmt0` | 2592 | 15233 | 24.22% | 23.93% | 25.10% | 25.20% | 7.0313 | 0 | 480 | 742.2 |
| `pure_gdn` | 2548 | 15189 | 24.71% | 23.93% | 24.90% | 24.22% | 6.0271 | 0 | 384 | 448.2 |
| `tmt0_global_attn` | 2544 | 15185 | 34.47% | 33.50% | 34.47% | 37.40% | 6.5394 | 20576 | 288 | 600.9 |
| `tmt0_swa` | 2544 | 15185 | 25.10% | 25.29% | 23.73% | 26.27% | 6.3930 | 2656 | 288 | 507.0 |
| `tmt0_swa_salience_kv` | 2593 | 15234 | 24.32% | 24.22% | 26.07% | 27.73% | 6.4768 | 4128 | 288 | 414.1 |
| `tmt0_linear_attn_salience_kv` | 2593 | 15234 | 27.05% | 25.88% | 26.37% | 27.34% | 6.4307 | 4568 | 288 | 334.9 |

Backbone counts span 2,544–2,593 (1.9261%). Total trainable counts span 15,185–15,234 (0.3227%). Both spreads satisfy the 2.00% cap.

Global attention had the highest mean recall at every lag, with one seed (`6418001`) scoring 128/128 in each of the four lag cells. Its other seeds scored 20–51 correct out of 128 per cell. That variability matters for the eight-seed paired estimates. The SWA and linear SalienceKV banks used 4,128 and 4,568 attention bytes respectively. Their registered recall comparisons with SWA also had adjusted p = 1.00. The results apply to the frozen synthetic task, byte-model scale, and training budget. The prose contrasts use a fixed authored test corpus, so they measure seed variation on that corpus.

## Registered contrasts

All differences are comparator minus `tmt0_swa`. The two-sided paired tests use eight seeds and seven degrees of freedom. Holm adjustment was applied independently to the 20 recall contrasts and five prose contrasts. Throughput and memory have descriptive summaries.

### Recall family

| Comparator | Lag | Δ recall (pp) | t(7) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- |
| `pure_tmt0` | @16 | -0.88 | -0.3871 | 0.71015 | 1.00000 |
| `pure_gdn` | @16 | -0.39 | -0.1919 | 0.85324 | 1.00000 |
| `tmt0_global_attn` | @16 | +9.38 | 1.1084 | 0.30432 | 1.00000 |
| `tmt0_swa_salience_kv` | @16 | -0.78 | -0.5429 | 0.60405 | 1.00000 |
| `tmt0_linear_attn_salience_kv` | @16 | +1.95 | 1.1558 | 0.28568 | 1.00000 |
| `pure_tmt0` | @48 | -1.37 | -0.9091 | 0.39351 | 1.00000 |
| `pure_gdn` | @48 | -1.37 | -0.9272 | 0.38469 | 1.00000 |
| `tmt0_global_attn` | @48 | +8.20 | 0.8770 | 0.40959 | 1.00000 |
| `tmt0_swa_salience_kv` | @48 | -1.07 | -0.6509 | 0.53587 | 1.00000 |
| `tmt0_linear_attn_salience_kv` | @48 | +0.59 | 0.2327 | 0.82262 | 1.00000 |
| `pure_tmt0` | @80 | +1.37 | 0.7087 | 0.50145 | 1.00000 |
| `pure_gdn` | @80 | +1.17 | 0.5245 | 0.61612 | 1.00000 |
| `tmt0_global_attn` | @80 | +10.74 | 1.1584 | 0.28468 | 1.00000 |
| `tmt0_swa_salience_kv` | @80 | +2.34 | 1.6733 | 0.13818 | 1.00000 |
| `tmt0_linear_attn_salience_kv` | @80 | +2.64 | 1.9851 | 0.08752 | 1.00000 |
| `pure_tmt0` | @128 | -1.07 | -0.6908 | 0.51195 | 1.00000 |
| `pure_gdn` | @128 | -2.05 | -1.1578 | 0.28493 | 1.00000 |
| `tmt0_global_attn` | @128 | +11.13 | 1.1013 | 0.30718 | 1.00000 |
| `tmt0_swa_salience_kv` | @128 | +1.46 | 0.7691 | 0.46701 | 1.00000 |
| `tmt0_linear_attn_salience_kv` | @128 | +1.07 | 0.4767 | 0.64808 | 1.00000 |

### Prose BPB family

| Comparator | Δ BPB | t(7) | Raw p | Holm p |
| --- | --- | --- | --- | --- |
| `pure_tmt0` | +0.6383 | 4.7930 | 0.00198 | 0.00991 |
| `pure_gdn` | -0.3659 | -3.4945 | 0.01007 | 0.04027 |
| `tmt0_global_attn` | +0.1465 | 2.1077 | 0.07304 | 0.21911 |
| `tmt0_swa_salience_kv` | +0.0838 | 0.9450 | 0.37613 | 0.75227 |
| `tmt0_linear_attn_salience_kv` | +0.0377 | 0.2796 | 0.78785 | 0.78785 |

- `pure_tmt0` had 0.6383 BPB higher prose loss than SWA (Holm p = 0.00991).
- `pure_gdn` had 0.3659 BPB lower prose loss than SWA (Holm p = 0.04027).

## Execution and reproducibility

- Base `a1f64693db246e938c40bcdb194236f4fc7c889d` on `origin/mehdi/research-showcase`.
- Freeze `f0862a97b716f6d06b21cd2b22f75e482aff08de`. The five preregistered files were added at freeze. This report is the sole later addition.
- Host R WSL1 Ubuntu, gated Python 3.14.4 and MLX CPU 0.32.5. The timed seed-11 development run finished in 208.45 seconds, with maximum untrained recall of 38/128 (29.69%). Development used the separate development prose split.
- The pinned lock was acquired once. The four-worker run completed all 48 cells in 1,313.66 seconds from worker setup through aggregation (21m 54.32s shell wall clock). The JSONL journal contains one fsynced row per seed and arm. Every reported metric and all 25 paired tests were independently recomputed from those rows.
- The targeted Host R test file passed 39 tests before freeze and is rerun against the report commit before push. Full-suite verification is deferred to a native Linux VPS cross-family audit.

## LF SHA-256 digests

Repository digests use the committed LF blobs. Run digests use the raw files in the pinned artifact directory.

| File | SHA-256 |
| --- | --- |
| `docs/w41-d41-i48-swa-vs-alternatives-prereg.md` | `07f79d775cffbfc09ed2f85e26dbde326e81cd3b1f21db6c3bf00e26ce052539` |
| `scripts/run_w41_swa_alternatives.py` | `23a7c55d0d01591423974716ef0a2994b22781988c54d5eb3281a0dae1d80145` |
| `src/tmt/model/w41_swa_alternatives.py` | `5018f79f18e28fea6634146a01c5616722e16701d7a002105ea87a3127223c98` |
| `src/tmt/runtime/w41_swa_alternatives.py` | `0dc61ce8c1ef1c6fc554669878a2af3e22f49b6b9a38f2afb95df7a58b3279bf` |
| `test/runtime/test_w41_swa_alternatives.py` | `7b59a20888fe9e110d2905c0e3d7168a894472631bc2e789ecabc1476adf19ff` |
| `/var/tmp/tmt-w41-d41-i48-swa-vs-alternatives/held_out.json` | `b78720b3cd62fc7c362b39b59c3839b5748b939c9907baff0020ca978e7305e9` |
| `/var/tmp/tmt-w41-d41-i48-swa-vs-alternatives/held_out.rows.jsonl` | `6498ee25f0f86ea67b46074811916ad609e7f6f02b526753c2bcef62a3c55bc6` |
| `/var/tmp/tmt-w41-d41-i48-swa-vs-alternatives/held_out_w41.lock` | `3634fb6d4668ddbd495ea11e1ef15c82c98f419516cc3005143e0b7d19d70700` |
| `/var/tmp/tmt-w41-d41-i48-swa-vs-alternatives/dev-seed11-1400.json` | `f54275ba39b444f0c0a8f0746e6858612d3e45f124262ccd4bc0708d95a335bc` |

## Post-Audit Remediation Note 1

**Wave 41 does not establish a recall-based reason to choose SWA.** This supersedes line 3's claim that the result “gives a concrete reason to choose SWA when attention state is the limiting resource.” SWA recall stayed at chance (23.7–26.3% versus a 25% random baseline), including at `@16` within its 32-byte window. The 33–37% mean recall for `tmt0_global_attn` was driven by seed `6418001`, which scored 128/128 at each lag. The other seven seeds were consistent with chance. The 87.1% reduction in peak logical attention state (2,656 B versus 20,576 B at 256 streamed bytes) reflects the architecture and establishes only the state-size difference in this regime. Wave 42 investigates a non-degenerate recall regime.

All six arms scored 6.03–7.03 BPB on the 539-byte unseen prose corpus. The smoothed byte unigram scored 4.24 BPB, and the uniform byte baseline was 8.0 BPB. The Holm-significant prose contrasts with SWA (p_holm = 0.00991 for `pure_tmt0` and 0.04027 for `pure_gdn`) measure optimization behavior under the joint loss. Since every arm trailed the unigram, these differences do not establish learned prose language modeling.

The [preregistration](w41-d41-i48-swa-vs-alternatives-prereg.md#L24) registered dev seeds (11, 22, 33). The untrained-recall control ran only on dev seed 11 and reached a maximum of 29.69%. See the [development trial record](w41-d41-i48-swa-vs-alternatives-prereg.md#L40). The runtime's [`_run_arm`](../src/tmt/runtime/w41_swa_alternatives.py#L198) runs that control only in `dev` mode. The < 45% threshold was therefore never directly measured on the eight held-out seeds (`6418001..6418078`).

Full-suite verification (1,501+ tests) is deferred to the Linux VPS cross-family re-audit.
