# Test-Model-Thing (TMT)

[Architectural Video (Nov '26)](https://youtu.be/nh9-oOiwhsM)

[Decentralization Video (Nov '26)](https://youtu.be/QdUGeTN_ouM)

[Original Video (Sep '26)](https://youtu.be/9UERVVwpNew)

## Overview

TMT is a work-in-progress MLX-based framework and command-line tool for experimenting with alternative language model architectures and distributed/decentralized training. It is in very, very early stages, so expect lots of missing, but roadmapped features and unimplemented ideas. I have a lot of plans for this, so stay tuned!

**TMT will forever be permissively open source (including all training code and data), because I firmly believe in the importance of open source in a world where frontier AIs are either closed or only open weight (with no code attached). Open source for the win!**

TMT runs on macOS (any Apple Silicon) and Linux and WSL (any CUDA-supported GPU, or CPU). AMD support is not available currently, as MLX doesn't natively support it, but feel free to port it yourself. Installation instructions in a below section.

As per the MIT License, please feel free to fork the project, try new ideas, and submit PRs. If you're building your own projects with TMT as a base, just make sure to credit appropriately. Contributions, feedback, and constructive criticism are very much welcome!

**Currently included:**

* A small proof-of-concept RNN block, inspired by recurrent trace units (RTUs) in place of backpropagation through time (BPTT)

* A base framework for implementing various layers/blocks and loss functions in code, that can directly plug into the default encoder and decoder. (Documentation WIP.)

* Byte pair encoding support, although you will need to import a BPE file from either HF or tiktoken yourself.

* CoLA (Corpus of Linguistic Acceptability) and bit-per-byte benchmarks. CoLA is a manual download now but will hopefully be automatic fetch soon.

* A command-line tool for training and benchmarking language models using these alternative designs, alongside sweeping through various combinations of sizes and blocks for comparison and experimentation.

**Planned:**
* A catalog of various recurrent blocks, such as Mamba, GDN, xLSTM, Titans/TTT, etc, in addition to lots of experimentation with custom designs.

* A catalog of various benchmarks.

* On-device parallel/batched training.

* RL and decentralized training. To really scale up the TMT effort internet-based decentralized training is the only way other than data centers, and the latter costs $$$. My vision is for ~10^5 to 10^7 consumer GPUs connected through the internet, training large scale models built off recurrent architectures.

* More things are planned, both short and long term, so stay tuned :)

_While I personally don't use LLM agents (due to $$$ requirements), LLM contributions are 100% welcome. I appreciate any suggestions for improvement! Note that, I also write documentation, like this README, by hand. The AGENTS.md in the repo is solely for other contributors._

## Installation

### TMT module (macOS)

First clone the repo via git. Python 3.12 to 3.14 are supported.

Then, run the following commands (you should see the version of TMT installed):

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install .
tmt --version
```

To install the dependencies for running unit tests:
```bash
pip install -e '.[test]'
```

You can also run the CLI with
```bash
python3 -m tmt
```

### TMT module (Linux/WSL)
Instructions WIP. Main difference is that the installation of MLX is slightly more complicated, especially for CUDA.

### Workspace initialiation

Once TMT is installed, you can initialize a TMT workspace by running:
```bash
mkdir workspace
cd workspace

tmt init
```

Some example TMT commands below:
```bash
tmt train --seed 325 --run run
tmt train runs/run/model.safetensors --seed 325 --resume

tmt generate runs/run/model.safetensors sample.bin "The " --seed 325

tmt evaluate runs/run/model.safetensors eval.json

tmt benchmark runs/run/model.safetensors benchmark.json --seed 325

tmt sweep grid.json sweep.json --seed 325
```

### Titans episodic meta-training

Run the standalone benchmark with the project installed in a Python environment with MLX CPU support.

```bash
python -m tmt.runtime.titans_episodic_benchmark
python -m pytest -q -p no:cacheprovider
```

The benchmark generates synthetic byte-token facts locally and prints its results to stdout. The default run uses seeds 11, 22, and 33, with 192 training batches of 48 episodes per model and 1,024 evaluation episodes per seed and distractor span. Each episode presents four randomly assigned facts. Train, development, and test use disjoint entities and ordered wrapper pairs. The individual wrapper tokens and four candidate value tokens are shared. The query contains the wrapper and entity, and four-choice chance is 25%. The 1x and 4x spans add 8 and 32 distractor tokens, measured against the eight entity/value tokens in support.

Both Titans arms start with identical 32-dimensional models, including learned key, value, and query projections and a learned surprise threshold and sharpness. Standard Titans uses next-token cross-entropy at each position with gradients cut at each state transition and averaged over the batch. Meta Titans uses final query cross-entropy and differentiates through every write, decay, and read in the episode. TMT0 uses the same width and next-token objective, with its recurrent state unrolled to recover the eligibility-trace gradients at fixed weights. All three see the same training streams and take the same number of optimizer steps.

Evaluation keeps slow parameters fixed. The reset arm zeros only `M` immediately before the query wrapper and preserves `S` and `prevkey`. The query can still write to `M`. The slow-only arm bypasses fast-memory reads throughout the query. The chatter test warms up a repeating two-token pattern, then interleaves the pattern with the facts. It pairs the learned gate with a zero-threshold override on the same model and reports fact and chatter surprise as the norm of the associative gradient before gating. The aggregates use sample standard deviation across seeds.

Titans projects each layer's episode inputs in batches and advances the fast state in compiled eight-token chunks, with a shorter chunk for any remainder. Meta-training differentiates across chunk boundaries. The online language-model path still applies one optimizer update per token.

For warmed CPU token throughput, compare with the episodic baseline.

```bash
git worktree add --detach ../titans-baseline 9ca1ced
python scripts/benchmark_titans_throughput.py ../titans-baseline
```

### Three-tier Titans wake-to-sleep consolidation

```bash
python -m tmt titans-consolidate results.json --diagnose-pretraining
python -m pytest -q -p no:cacheprovider
```

The benchmark generates its data and runs on MLX CPU. It uses no external model or service. A TMT0 block provides recurrent working memory over the query prefix. During Wake, the meta-pretrained Titans layers write to the episode-local fast matrix `M` while the slow parameters stay frozen. During Sleep, the recurrent student runs with Titans reads and writes disabled. It minimizes the full-vocabulary KL divergence from cached live-Wake logits, with optional replay of the pre-night slow model's predictions on prior facts. Morning queries have no support context and start with fresh recurrent state.

Each seed learns 16 prior facts through an initial KL-only night. All arms start the next session from those same slow weights. That session supplies 16 new facts in four-fact episodes with 32 distractors. The two frozen Wake arms score the same episodes with live `M` and with only the incoming `M` zeroed. Their queries can still write to `M`. All slow-update arms use 64 AdamW updates with 32 query rows per update and the same learning-rate schedule. They score new facts the following morning with Titans disabled.

| Slow-update arm | Targets per update |
| --- | --- |
| Online | 32 current fact labels at presentation |
| CE Replay | 16 current and 16 prior fact labels |
| Sleep KL | 32 current live-Wake distributions |
| Sleep KL + prior replay anchor | 16 current live-Wake and 16 prior pre-night slow distributions |
| FormatControl | 32 prior fact labels on the same wrapper schedule |
| Sleep KL, scoped to new entity embeddings | 32 current live-Wake distributions with updates restricted to new entity token rows |

The scoped arm leaves every weight outside the new entity embedding rows fixed. In this setup prior queries never contain new entity IDs, so the benchmark verifies that their morning logits stay exactly equal.

Each prior and new fact is tested using four wrapper pairs whose token IDs never appear as inputs or labels during pretraining, Wake teacher capture, or slow updates. Morning evaluation reuses the facts so it measures persistence across formats. The report includes four-choice accuracy, four-choice negative log-likelihood, and prior changes from the initial consolidated model. Accuracy for each session is computed over 64 correlated queries covering 16 facts. Aggregates use sample standard deviation across seeds. The pretraining diagnostics keep the original episodic test split. They independently test global gradient clipping at norm 1.0, a 24-update linear learning-rate warmup, and half-scale random initialization.

The runtime exposes `wake`, `sleep_step`, and `morning` in `tmt.runtime.consolidation`. To resume at a Sleep update boundary, save the student with the standard model checkpoint and retain the ordered replay batches. You can also reconstruct the replay from the frozen pre-night teacher checkpoint and the same session inputs. Resume at the saved optimizer step with the same learning-rate schedule.

### Four-night Meta-Titans consolidation

```bash
python -m tmt titans-multisession results.json
python -m pytest -q -p no:cacheprovider
```

The benchmark pairs eight arms over seeds 11, 22, and 33 by default. Each seed starts from the same clipped Meta-Titans pretraining across both curricula and all arms. Session S1 arrives before night N1, S2 before N2, and so on. Each session presents 16 facts in four-fact episodes with 32 distractor tokens. Sleep students and morning probes start with fresh recurrent state and `M = 0`, with Titans reads and writes disabled. Each trained arm takes exactly 64 slow updates per night, with 32 query rows per update. Only slow weights carry from one night to the next, and each night starts a fresh AdamW schedule.

| Arm | Update targets |
| --- | --- |
| Wake-only | Live fast memory during Wake, zero slow updates. Morning probes reset it. |
| Online slow update | Current hard labels processed at presentation with `M = 0`. |
| CE Replay | Current hard labels and a rotating batch of historical hard labels. |
| Unrestricted Sleep KL | Cached live-Wake logits for current facts. |
| Sleep KL + Prior Replay Anchor | Current live-Wake logits and frozen pre-night slow predictions on rotating historical queries. |
| Scoped Entity-Embedding Sleep KL | Current live-Wake logits, with updates restricted to the current entity embedding rows. |
| Scoped + Rolling-LwF Sleep KL | Scoped Sleep with 10% of the target probability mass on shared rows from frozen pre-night slow predictions on the same training queries. |
| FormatControl | Hard labels from an independent format-matched session on N1, then S1 labels on N2–N4. |

CE Replay and anchored Sleep KL use two current batches on N1. The historical replay stream subsequently rotates evenly across prior sessions. Historical hard labels include superseded assignments in the shared curriculum.

The disjoint curriculum uses 64 unique entities outside the pretraining entity set. The shared curriculum keeps S1, S2, and S4 fixed and replaces eight S3 entities with S1 entities whose values all change. The starts of N1 and N2 are identical across curricula. Morning probes score every session seen so far with four wrapper pairs that appear only in those probes. The JSON includes four-choice accuracy and negative log-likelihood, the latest value per entity, and pre- and post-night scores for both versions of revised entities. Since the two versions use identical queries, the model can predict only one value for each query. Both scoped arms check exact full-vocabulary logit equality on untouched prior entities, and the report measures drift separately for revised entities.

To save after N1 and resume at N2, use the same arm selection, seeds, and pretraining settings in both invocations.

```bash
python -m tmt titans-multisession night-1.json --checkpoint-dir checkpoints --through-night 1
python -m tmt titans-multisession results.json --checkpoint-dir checkpoints --through-night 2 --resume
```

Each checkpoint atomically stores the arm's model, optimizer state, and metric history from its last completed night. An interrupted night reruns from that boundary.

See the [four-night results](docs/titans-multisession-results.md) for the full comparison and the shared-entity revision results.

## Contributing

There aren't really that many rules to contributing here! Just be nice, abide by the GitHub community guidelines, and don't go _too_ off topic. I try to be as welcoming as possible, in the spirit of open source.

I have opened GitHub discussions for this repo so go discuss ideas, share cool results, ask questions, etc there. You can also open an issue or PR if you want to contribute directly! As mentioned previously, AI contributions are welcome. Thank you :)

## Side note about me and my vision

The original project, a miniature proof-of-concept RNN implementation, was something I (a high school dev) worked on throughout July and August of 2026. Given I had barely dabbled in ML prior to that I spent what was effectively 1.5 months trying ideas, making prototypes, and failing. _(I have been very interested in programming for the past decade or so though, so I do kind of have a head start.)_ Throughout that time, and since, I learned a lot about machine learning, however, and I still have a lot to learn (everyone does lol). I'm excited to keep going though! TMT will continue to grow just as I continue to learn.

When I first started to work on TMT I had a core vision (and still do): I want to create a completely open source continual learning language model framework with training 100% through decentralized means, as a replacement for closed source or open weight (but not open source code) LLM training and inference stacks.

Frontier companies are scaling their LLMs rapidly without giving us a single bit of their code, while ignoring alternative architectures and spending all their financial capital on data centers (with not enough work on algorithmic improvements)! All while they fearmonger about the technology to induce more regulation and direct time towards "safety" instead of continual learning. At the same time, experimental ideas (like recurrent models) aren't being scaled up enough to prove that they work, because people just don't have access to the compute that the labs have.

I wanted to change that (and, by extension, the general trajectory of the AI industry), which is why TMT exists, to hopefully allow rapid experimentation and decentralized scaling as soon as the required features are implemented. This would be worked on not just by humans, but also by LLMs that can test new, open source ideas through TMT 24/7. I think the vision is within reach, but getting there will take time and contributions from all of you. Thanks for helping :)
