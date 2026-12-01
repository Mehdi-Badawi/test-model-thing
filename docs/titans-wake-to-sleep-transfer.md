# Wave 22 Titans Wake-to-Sleep consolidation transfer

Calibrated direct-read distillation reached 98.75% morning latest accuracy at 4N and 98.78% at 8N on eight held-out seeds. The uncalibrated Wave 16 comparator reached 96.25% and 95.31%. Both paired latest intervals against Wave 16 include zero. Scoped Online reached 100.00% and 99.83% at the same slow-update budget.

## Protocol

Wave 22 started at `124f6572fb4968fda7b165024937740a735a6bfe`, the tip of `origin/feat/titans-conflict-erase-ablation`. The development matrix used seeds 11, 22 and 33. The held-out matrix used the eight prescribed seeds 667, 678, 689, 700, 711, 722, 733 and 744. The runner rejects held-out seed IDs at or below 599 before training and requires the exact ordered seed list for each split.

Each seed shares one clipped Titans pretraining checkpoint across arms, with 192 updates and 48 episodes per batch. All arms share the Wave 16 session generator, 32 distractors per context, frozen pre-arrival trace bank and conflict flags. Each night has 16 arriving facts and eight training presentations per fact. From night 2 onward eight facts are novel, four are revisions and four are unchanged repeats. Wake recall scores current facts over the eight context presentations before Sleep masking. Morning scores use four wrapper pairs absent from training. Latest scores each entity under its current value, while revised and unchanged repeat refer to the current night's arrivals. Each 4N endpoint is the same run's first four nights.

Every arm takes 64 AdamW slow updates per night with two 16-row presentations per update. This gives 2,048 example exposures or 16 passes over the 128 training rows. Learning rate starts from the same 0.012 schedule scale and decays over the night. Every arm restricts updates to the 16 arriving entity embedding rows and carries its slow weights forward. Sleep and morning both use fresh state with the Titans path disabled. The probe compares every full-vocabulary logit on untouched prior entities before and after each night's update.

Wave 16 reproduces the frozen erase-plus-mask direct-read arm with beta 1, margin 0 and a 0.10 multiplier on the flagged obsolete token's unnormalized probability. Raw Wake uses ordinary query logits with the same erase and mask rules. Online uses hard labels from the current arrivals with the same wrappers, scope, schedule and update budget. Its direct-read Wake score is a diagnostic on its own pre-update weights. Its training objective is cross-entropy on observed labels.

Calibrated arms redistribute 0.99 probability to the four possible answer tokens before applying the shared conflict mask. They preserve the relative scores of other tokens, which share the remaining 0.01 mass. The temperature scales logits within the answer set. Pooled arms average the eight post-mask teacher distributions for each entity and apply the resulting frozen distribution under all eight wrappers. All distillation arms use full-vocabulary KL against the slow-only student.

| Calibrated arm | Temperature | Answer mass before mask | Pool presentations |
| --- | --- | --- | --- |
| Mass | 1.00 | 0.99 | No |
| Sharp mass | 0.25 | 0.99 | No |
| Pool mass | 1.00 | 0.99 | Yes |
| Sharp pool | 0.25 | 0.99 | Yes |
| Harder pool | 0.10 | 0.99 | Yes |

Selection among calibrated arms maximizes mean morning latest accuracy across both endpoints and all three development seeds. Mean revised and unchanged-repeat accuracy break ties in that order. Any remaining tie uses the candidate order above. The held-out run includes the frozen selection and all three controls.

## Transfer diagnosis

Wave 16 reported that seed 88's night-8 Wake recall increased from 38.28% to 70.31% after switching to a direct key read. Its morning latest accuracy across Sleep arms ranged from 50.00% to 54.17%. The direct read changes the order of the four answer scores while retaining their total probability mass from the original query. Wake accuracy ranks only those four scores. Full-vocabulary KL uses the entire teacher distribution, so a correct top answer can still carry a small target probability. [Wave 16 report](titans-conflict-erase-ablation.md)

Development night 1 isolates the target intervention because all direct-read arms start from the same pretraining weights and no prior conflict mask fires. Mean direct Wake recall was 98.18%. The four answers together received only 24.16% mean teacher probability. Conditional top-answer confidence averaged 48.27%, and the observed answer received only 9.93% of full-vocabulary probability.

| Night-1 dev arm | Post-mask observed-answer probability % | Sleep target answer accuracy % | Slow replay accuracy after % | Morning current accuracy % |
| --- | --- | --- | --- | --- |
| Wave 16 | 9.93 | 98.18 | 91.67 | 91.67 |
| Mass | 47.73 | 98.18 | 95.83 | 95.83 |
| Harder pool | 91.90 | 100.00 | 100.00 | 100.00 |

Pre-update slow replay accuracy was 18.75% across these three arms. Increasing answer mass alone improved dev night-1 recall with identical Wake ranking and replay compute. Sharpening and pooling jointly increased the concentration further and produced a consistent target across wrappers. Mass-only and pool-mass tied on both development latest endpoints, as did sharp-mass and sharp-pool. The T=0.10 arm was evaluated with pooling, so the sweep does not isolate its effect at that temperature. The shared fresh-state slow forward bypasses the Titans block during both fitting and morning evaluation, ruling out persistent fast state as a direct student-side explanation in this implementation. Earlier slow updates can still change later Wake predictions through the updated entity embeddings.

## Development comparison

Harder pool led the eligible candidates at 96.34% mean morning latest across 4N and 8N. Sharp mass and sharp pool followed at 96.11%, then mass and pool mass at 95.05%. Online reached 100% at both endpoints under matched compute and provided a hard-label control.

### 4N development

| Arm | Wake % | Morning latest % | Revised % | Unchanged repeat % |
| --- | ---: | ---: | ---: | ---: |
| Wave 16 direct | 99.22 | 95.83 | 83.33 | 91.67 |
| Raw Wake | 77.60 | 88.33 | 83.33 | 91.67 |
| Online | 93.23 | 100.00 | 100.00 | 100.00 |
| Mass | 97.14 | 93.33 | 100.00 | 100.00 |
| Sharp mass | 94.79 | 95.00 | 100.00 | 91.67 |
| Pool mass | 96.88 | 93.33 | 100.00 | 100.00 |
| Sharp pool | 94.79 | 95.00 | 100.00 | 91.67 |
| Harder pool | 94.79 | 95.00 | 100.00 | 91.67 |

### 8N development

| Arm | Wake % | Morning latest % | Revised % | Unchanged repeat % |
| --- | ---: | ---: | ---: | ---: |
| Wave 16 direct | 100.00 | 93.52 | 91.67 | 100.00 |
| Raw Wake | 83.07 | 86.11 | 75.00 | 100.00 |
| Online | 99.48 | 100.00 | 100.00 | 100.00 |
| Mass | 95.57 | 96.76 | 100.00 | 100.00 |
| Sharp mass | 99.22 | 97.22 | 100.00 | 100.00 |
| Pool mass | 94.79 | 96.76 | 100.00 | 100.00 |
| Sharp pool | 99.22 | 97.22 | 100.00 | 100.00 |
| Harder pool | 99.48 | 97.69 | 100.00 | 100.00 |

## Held-out results

| Endpoint | Arm | Wake % | Morning latest % | Revised % | Unchanged repeat % | Morning current % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4N | Wave 16 direct | 97.56 | 96.25 | 84.38 | 100.00 | 94.53 |
| 4N | Raw Wake | 78.61 | 89.69 | 65.63 | 100.00 | 87.50 |
| 4N | Online | 93.95 | 100.00 | 100.00 | 100.00 | 100.00 |
| 4N | Harder pool | 94.82 | 98.75 | 100.00 | 96.88 | 98.44 |
| 8N | Wave 16 direct | 98.05 | 95.31 | 90.63 | 100.00 | 96.09 |
| 8N | Raw Wake | 78.52 | 86.28 | 75.00 | 96.88 | 85.94 |
| 8N | Online | 96.78 | 99.83 | 100.00 | 100.00 | 100.00 |
| 8N | Harder pool | 95.70 | 98.78 | 93.75 | 96.88 | 97.66 |

The paired comparisons subtract the named control from Harder pool within each seed. Cells give mean percentage points and two-sided 95% Student-t intervals, using eight seed differences, sample standard deviation and seven degrees of freedom. Intervals are marginal. Current scores all arrivals on the named morning.

| Endpoint | Control | Wake pp | Morning latest pp | Revised pp | Unchanged repeat pp | Morning current pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4N | Online | +0.88 [−0.25, +2.01] | −1.25 [−2.37, −0.13] | 0.00 [0.00, 0.00] | −3.13 [−10.51, +4.26] | −1.56 [−3.98, +0.86] |
| 4N | Wave 16 direct | −2.73 [−5.93, +0.47] | +2.50 [−0.46, +5.46] | +15.63 [+0.07, +31.18] | −3.13 [−10.51, +4.26] | +3.91 [−2.90, +10.71] |
| 8N | Online | −1.07 [−3.14, +0.99] | −1.04 [−2.07, −0.01] | −6.25 [−15.93, +3.43] | −3.13 [−10.51, +4.26] | −2.34 [−5.05, +0.36] |
| 8N | Wave 16 direct | −2.34 [−4.98, +0.29] | +3.47 [−0.40, +7.35] | +3.13 [−4.26, +10.51] | −3.13 [−10.51, +4.26] | +1.56 [−3.07, +6.19] |

Harder pool increased mean morning latest by 2.50 pp at 4N and 3.47 pp at 8N over Wave 16. Both intervals include zero. Revised accuracy reached 100% at 4N, a gain of 15.63 pp over Wave 16 with a lower interval bound of +0.07 pp. At 8N the observed gain on revisions was 3.13 pp and its interval includes zero. Harder pool's latest accuracy trailed matched Online by 1.25 pp at 4N and 1.04 pp at 8N.

On the held-out first night, both direct-read teachers began at 99.32% Wake recall. The calibrated target assigned 94.32% mean probability to the observed answer, up from 7.66% under Wave 16. Same-wrapper slow replay accuracy after fitting rose from 97.66% to 100.00%, and morning current recall rose by 2.34 pp. At the endpoints, the signed gap (Wake recall minus morning current accuracy) was +3.03 pp and +1.95 pp for Wave 16 and −3.61 pp and −1.95 pp for Harder pool. Paired reductions in that gap were 6.64 pp at 4N [0.05, 13.23] and 3.91 pp at 8N [−0.41, 8.22]. The gap uses separate sets of wrappers for Wake and morning. The reduction reflects both higher morning current recall and lower Wake recall on the calibrated arm's later-night trajectory. The answer set is known in this synthetic benchmark, and all results use the fixed replay and learning-rate schedule.

### Morning latest accuracy by held-out seed

| Seed | 4N Wave 16 % | 4N Harder pool % | 4N Online % | 8N Wave 16 % | 8N Harder pool % | 8N Online % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 667 | 97.50 | 97.50 | 100.00 | 94.44 | 98.61 | 100.00 |
| 678 | 95.00 | 100.00 | 100.00 | 95.83 | 100.00 | 100.00 |
| 689 | 97.50 | 100.00 | 100.00 | 91.67 | 97.22 | 100.00 |
| 700 | 97.50 | 97.50 | 100.00 | 100.00 | 97.22 | 100.00 |
| 711 | 97.50 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 722 | 87.50 | 97.50 | 100.00 | 86.11 | 98.61 | 98.61 |
| 733 | 97.50 | 97.50 | 100.00 | 94.44 | 98.61 | 100.00 |
| 744 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

All 224 held-out arm-night checks with untouched prior facts found exact equality and maximum absolute logit drift of `0.0` across 7,368,704 logit comparisons. Night 1 has no prior facts. The dev matrix also passed all 168 applicable checks.

## Reproduction and provenance

Freeze commit `18c2efcaa3e32f73a2e8b9d1ccb46709ab760837`. Host R ran MLX CPU 0.32.5 with three spawned workers. The development matrix took 379.63 s and the held-out matrix took 755.57 s. The report is the only tracked change after the freeze. The full Host R WSL validation result is recorded below.

Run from the frozen checkout on Host R in WSL. The held-out runner invokes Windows PowerShell Git to check live HEAD against the supplied SHA and to check the index and worktree before training and again before artifact emission. It writes the result under ignored `runs/`.

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src
~/tmt-venv-cpu/bin/python -m tmt.runtime.titans_wake_transfer dev runs/wave22/dev.json
~/tmt-venv-cpu/bin/python -m tmt.runtime.titans_wake_transfer held-out runs/wave22/held-out.json --freeze 18c2efcaa3e32f73a2e8b9d1ccb46709ab760837
```

Full suite in the same WSL environment from the repository root.

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```

The post-evaluation suite before the report commit passed **205 tests in 216.11 s**.

| Ignored artifact | SHA-256 |
| --- | --- |
| `runs/wave22/dev.json` | `b37d6cc283becb01063945cec9d11bff68e7d9a68b50fac8c6017534a2c5f9a0` |
| `runs/wave22/held-out.json` | `246a0ee8186b6392ec9c40c49975db9923248fc1c18d1a857a5574abcc2077c1` |

Both digests were computed independently in WSL and Windows. The frozen settings record the development digest, and the held-out artifact records both that digest and the full freeze commit.
