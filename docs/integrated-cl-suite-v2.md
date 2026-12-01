# Integrated continual-learning suite v2

```sh
mkdir -p runs
PYTHONPATH=./src python -m tmt cl-suite \
  --json runs/cl-suite-v2.json --markdown runs/cl-suite-v2.md
```

The defaults reproduce the protocol used below with seeds `11 22 33 44 55`, 32 warmup updates, and 16 adaptation updates.
The suite generates its synthetic corpus from the seed and uses a byte tokenizer, dimension 128, two layers, and `ceonly` loss.
Architecture-specific FFN widths come from the scaled benchmark. Read the [command manual](../src/tmt/commands.md#cl-suite) for options.

## Protocol

Each seed assigns four possible byte codes to 48 synthetic entities. The three equally sized partitions contain unchanged facts, new facts, and facts with an obsolete and replacement code.
Prior documents contain unchanged and obsolete codes. Shift documents contain new and replacement codes.
The two training templates are `Save` and `Read`. The held-out `Rave` template measures transfer to different wording for the same facts.

Every optimizer update takes 16 lanes of eight real next-token targets each. A 16-byte document takes two updates. Lanes reset at document boundaries and carry recurrent state between windows within a document. Each phase counts stop targets and uses full windows without padding. The default budgets are 4,096 warmup targets per architecture and 2,048 adaptation targets per method. Every adaptation starts at optimizer step 32 from its architecture's shared warmup weights. Each arm checks its measured step delta and its target count.

| Method | Adaptation objective and inputs |
| --- | --- |
| Online | Cross-entropy (CE) on shift documents. |
| 1:1 CE Replay | CE on eight prior and eight shift documents in every batch. Prior documents are sampled in their seed-generated order. |
| Wake-to-Sleep Uniform KL | Same document schedule as CE Replay. Wake captures arrival logits and post-observation fast-decoder teacher logits from each observed target. Sleep applies CE and both KL terms with unit weights at every optimized target. The fast decoder is cleared between the prior and shift streams and again before scoring. |
| Plain LwF | CE on shift windows plus unit-weight KL to a frozen warmup model on the same causal inputs. |
| Selective Conflict-Masked LwF | Same teacher and stream as Plain LwF. A detached multiplier `exp(-2 * max(0, p_student - p_teacher) / max(1e-6, 1 - p_student))` attenuates KL when it opposes CE. Both probabilities are for the observed next token. |
| TMT0 + TBPTT (K=8) | Online CE with eight-token gradient truncation during adaptation. Forward recurrent state still carries, with cross-window eligibility disabled for this ablation. |
| TMT0 + Modular Adapter | Online CE updates a rank-8 decoder residual alone. Its AdamW moments start fresh at the warmup step. The suite removes the residual for a second frozen score and requires exact equality with the warmup weights, step, scores, and margins. |

The five consolidation methods run on TMT0, TMT1, GDN, CMS, and Titans. The last two methods are TMT0 ablations on the same single-shift task.
CE Replay and sleep each optimize 1,024 prior and 1,024 shift targets per seed and architecture. Sleep also records 1,024 prior and 1,024 shift wake arrivals without advancing the optimizer. An equal optimizer budget leaves these extra arrivals and frozen-teacher inference visible in the timing.

The suite checks for held-out prompt overlap before training. Only prior and shift documents supply optimizer targets, wake episodes, or teacher inputs. The loss settings are fixed before scoring, with no tuning on this corpus. The mask sees the observed target, with no partition labels or revision indicators. Frozen evaluation resets each lane and scores the answer at the prompt boundary in a single inference window. Subsequent punctuation contributes to BPB under teacher forcing.

## Report

JSON schema version 1 contains `protocol`, `verification`, one `runs` row per seed, architecture, and method, and one `summary` row per architecture and method. Raw rows include warmup budgets, before and after scores, optimizer steps, target counts, parameter counts, and memory breakdowns. The adapter row also contains its detached scores.

- **Scores.** Recall is four-way choice accuracy (25% chance). The JSON also includes target-span negative log-likelihood and bits per byte (BPB). Unchanged BPB Δ is after minus before. Reversal is the fraction of facts giving strict preference to the obsolete value before adaptation that strictly prefer the replacement afterward. A zero denominator yields `null`.
- **Parameters and memory.** Parameters count the base model and any attached adapter. The JSON separately records the number of parameters optimized during adaptation. Bytes sum learner parameters, optimizer tensors, recurrent state and training traces at the end of adaptation, plus the method's auxiliary payload. The latter is raw prior bytes for CE Replay, packed episode tensors and the fast decoder for sleep, and frozen teacher weights and recurrent tensors for LwF. Counts describe tensor and serialized data sizes. Process RSS, allocator overhead, and transient activations are outside this measure.
- **Time and aggregation.** Per-method wall seconds include synchronized adaptation, wake ingestion, teacher inference, and adapter initialization where applicable. Warmup, base cloning, evaluation, and report writing are timed separately or excluded from the per-method rows. The overall timer spans the full matrix through aggregation. Summary statistics are means and sample standard deviations; undefined rates are excluded with their contributing count recorded as `n`. JSON serialization rejects NaN and infinities. Fixed seeds reproduce scores on the same backend, while wall-clock time varies with load.

## Five-seed results

All 135 trials met the optimizer budget and prompt separation checks. The five detached adapter trials reproduced their warmup reference. The complete matrix took 473.04 seconds. The table reports means ± sample standard deviations.

| Architecture | Method | Unchanged % | New % | Updated % | Reversed % | Unchanged BPB Δ | Parameters | Memory bytes | Wall s | Opt updates | Opt tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 68.8 ± 13.3 | 78.8 ± 21.5 | 88.8 ± 10.3 | 91.2 ± 10.5 | 0.635 ± 0.594 | 99,585 ± 0 | 1,654,936 ± 2,372 | 0.75 ± 0.16 | 16 ± 0 | 2,048 ± 0 |
| tmt0 | 1:1 CE Replay | 97.5 ± 3.4 | 82.5 ± 14.3 | 35.0 ± 17.5 | 35.4 ± 17.4 | 0.434 ± 0.676 | 99,585 ± 0 | 1,656,376 ± 2,712 | 0.79 ± 0.17 | 16 ± 0 | 2,048 ± 0 |
| tmt0 | Wake-to-Sleep Uniform KL | 100.0 ± 0.0 | 71.2 ± 13.0 | 22.5 ± 13.0 | 22.9 ± 13.3 | 0.958 ± 0.685 | 99,585 ± 0 | 4,039,744 ± 2,712 | 4.37 ± 1.75 | 16 ± 0 | 2,048 ± 0 |
| tmt0 | Plain LwF | 86.2 ± 11.2 | 93.8 ± 8.8 | 71.2 ± 11.4 | 72.2 ± 12.0 | 0.296 ± 0.768 | 99,585 ± 0 | 2,118,812 ± 2,372 | 1.13 ± 0.26 | 16 ± 0 | 2,048 ± 0 |
| tmt0 | Selective Conflict-Masked LwF | 80.0 ± 16.2 | 92.5 ± 11.2 | 82.5 ± 16.2 | 82.4 ± 16.1 | 0.755 ± 0.694 | 99,585 ± 0 | 2,118,812 ± 2,372 | 1.14 ± 0.22 | 16 ± 0 | 2,048 ± 0 |
| tmt0 | tmt0 + TBPTT (K=8) | 68.8 ± 17.1 | 81.2 ± 19.8 | 90.0 ± 9.5 | 91.2 ± 10.5 | 0.623 ± 0.659 | 99,585 ± 0 | 1,260,568 ± 0 | 0.69 ± 0.14 | 16 ± 0 | 2,048 ± 0 |
| tmt0 | tmt0 + Modular Adapter | 71.2 ± 40.9 | 26.2 ± 6.8 | 17.5 ± 19.0 | 20.1 ± 22.2 | -0.179 ± 0.777 | 102,665 ± 0 | 500,856 ± 0 | 0.41 ± 0.15 | 16 ± 0 | 2,048 ± 0 |
| tmt1 | Online | 68.8 ± 20.3 | 82.5 ± 10.3 | 83.8 ± 13.0 | 84.8 ± 12.3 | 0.606 ± 1.299 | 100,353 ± 0 | 1,762,456 ± 2,372 | 0.93 ± 0.29 | 16 ± 0 | 2,048 ± 0 |
| tmt1 | 1:1 CE Replay | 98.8 ± 2.8 | 77.5 ± 12.2 | 32.5 ± 19.0 | 33.7 ± 19.9 | 0.376 ± 1.233 | 100,353 ± 0 | 1,763,896 ± 2,712 | 1.00 ± 0.37 | 16 ± 0 | 2,048 ± 0 |
| tmt1 | Wake-to-Sleep Uniform KL | 98.8 ± 2.8 | 73.8 ± 25.2 | 16.2 ± 15.7 | 16.7 ± 16.2 | 0.435 ± 1.259 | 100,353 ± 0 | 4,147,264 ± 2,712 | 4.93 ± 2.33 | 16 ± 0 | 2,048 ± 0 |
| tmt1 | Plain LwF | 87.5 ± 12.5 | 86.2 ± 9.3 | 75.0 ± 7.7 | 74.5 ± 7.3 | 0.272 ± 1.239 | 100,353 ± 0 | 2,327,708 ± 2,372 | 1.28 ± 0.33 | 16 ± 0 | 2,048 ± 0 |
| tmt1 | Selective Conflict-Masked LwF | 81.2 ± 14.7 | 92.5 ± 5.2 | 81.2 ± 12.5 | 82.2 ± 12.1 | 0.462 ± 1.298 | 100,353 ± 0 | 2,327,708 ± 2,372 | 1.32 ± 0.34 | 16 ± 0 | 2,048 ± 0 |
| gdn | Online | 31.2 ± 18.2 | 66.2 ± 16.9 | 65.0 ± 16.3 | 80.5 ± 12.9 | -0.052 ± 0.837 | 100,101 ± 0 | 1,242,184 ± 0 | 1.11 ± 0.24 | 16 ± 0 | 2,048 ± 0 |
| gdn | 1:1 CE Replay | 66.2 ± 20.1 | 43.8 ± 14.0 | 46.2 ± 8.4 | 54.8 ± 6.6 | -0.176 ± 1.455 | 100,101 ± 0 | 1,243,208 ± 0 | 1.13 ± 0.27 | 16 ± 0 | 2,048 ± 0 |
| gdn | Wake-to-Sleep Uniform KL | 73.8 ± 13.5 | 45.0 ± 14.3 | 31.2 ± 13.3 | 38.2 ± 15.1 | -0.234 ± 1.094 | 100,101 ± 0 | 3,626,576 ± 0 | 4.90 ± 1.79 | 16 ± 0 | 2,048 ± 0 |
| gdn | Plain LwF | 48.8 ± 12.0 | 53.8 ± 18.5 | 41.2 ± 14.4 | 51.3 ± 13.2 | -0.504 ± 0.884 | 100,101 ± 0 | 1,683,548 ± 0 | 1.69 ± 0.42 | 16 ± 0 | 2,048 ± 0 |
| gdn | Selective Conflict-Masked LwF | 35.0 ± 14.4 | 53.8 ± 10.5 | 51.2 ± 17.9 | 63.9 ± 12.3 | -0.226 ± 0.912 | 100,101 ± 0 | 1,683,548 ± 0 | 2.02 ± 0.75 | 16 ± 0 | 2,048 ± 0 |
| cms | Online | 57.5 ± 20.4 | 78.8 ± 16.9 | 70.0 ± 5.2 | 79.8 ± 8.0 | 1.609 ± 2.237 | 101,133 ± 0 | 1,442,984 ± 0 | 1.12 ± 0.30 | 16 ± 0 | 2,048 ± 0 |
| cms | 1:1 CE Replay | 92.5 ± 6.8 | 73.8 ± 8.1 | 33.8 ± 13.7 | 35.3 ± 15.4 | 1.043 ± 1.136 | 101,133 ± 0 | 1,444,008 ± 0 | 1.13 ± 0.27 | 16 ± 0 | 2,048 ± 0 |
| cms | Wake-to-Sleep Uniform KL | 87.5 ± 8.8 | 45.0 ± 14.9 | 23.8 ± 8.1 | 28.5 ± 11.1 | 1.650 ± 1.613 | 101,133 ± 0 | 3,827,376 ± 0 | 4.84 ± 2.19 | 16 ± 0 | 2,048 ± 0 |
| cms | Plain LwF | 70.0 ± 19.0 | 50.0 ± 15.3 | 50.0 ± 0.0 | 53.6 ± 11.1 | 1.520 ± 2.919 | 101,133 ± 0 | 2,076,892 ± 0 | 1.61 ± 0.41 | 16 ± 0 | 2,048 ± 0 |
| cms | Selective Conflict-Masked LwF | 66.2 ± 13.0 | 75.0 ± 8.8 | 61.2 ± 14.3 | 65.8 ± 11.1 | 1.727 ± 3.359 | 101,133 ± 0 | 2,076,892 ± 0 | 1.55 ± 0.39 | 16 ± 0 | 2,048 ± 0 |
| titans | Online | 100.0 ± 0.0 | 90.0 ± 8.4 | 16.2 ± 5.6 | 16.2 ± 5.6 | 0.309 ± 0.058 | 99,591 ± 0 | 9,616,480 ± 0 | 4.40 ± 0.45 | 16 ± 0 | 2,048 ± 0 |
| titans | 1:1 CE Replay | 100.0 ± 0.0 | 73.8 ± 11.2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.283 ± 0.024 | 99,591 ± 0 | 9,617,504 ± 0 | 4.45 ± 0.30 | 16 ± 0 | 2,048 ± 0 |
| titans | Wake-to-Sleep Uniform KL | 100.0 ± 0.0 | 68.8 ± 14.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.508 ± 0.043 | 99,591 ± 0 | 12,000,872 ± 0 | 9.24 ± 1.66 | 16 ± 0 | 2,048 ± 0 |
| titans | Plain LwF | 100.0 ± 0.0 | 88.8 ± 12.0 | 10.0 ± 9.5 | 10.0 ± 9.5 | 0.209 ± 0.049 | 99,591 ± 0 | 18,436,220 ± 0 | 6.33 ± 0.59 | 16 ± 0 | 2,048 ± 0 |
| titans | Selective Conflict-Masked LwF | 100.0 ± 0.0 | 90.0 ± 12.2 | 12.5 ± 9.9 | 12.5 ± 9.9 | 0.236 ± 0.059 | 99,591 ± 0 | 18,436,220 ± 0 | 6.10 ± 0.92 | 16 ± 0 | 2,048 ± 0 |
