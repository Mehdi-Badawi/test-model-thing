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

### Wake and sleep consolidation

Add the following entry under `custom` in the model config to enable consolidation for a new training run.

```json
{
  "consolidation": {
    "capacity": 128,
    "context_length": 16,
    "fast_lr": 1.0,
    "sleep_steps": 64,
    "teacher_weight": 1.0,
    "anchor_weight": 1.0,
    "anchor_mode": "uniform",
    "anchor_temperature": 1.0,
    "seed": 11
  }
}
```

During wake, each observed next token updates a fast residual on the decoder. The reservoir keeps up to `capacity` bounded token contexts, their targets, and FP16 logits from before and after the fast update. At the end of the run, sleep takes `sleep_steps` slow optimizer steps on shuffled replay. Each step uses the configured model loss plus KL penalties against the adapted teacher and the arrival prediction. Sleep then clears the residual and records its metrics in `sleep.jsonl`. Checkpoints carry the reservoir and any active residual across sessions.

Set `anchor_mode` to `"surprise_gated"` to multiply the arrival KL by `P_arrival(target) ** (1 / anchor_temperature)`. More surprising targets receive a weaker anchor. The default `"uniform"` uses the full anchor weight for every episode. The reported `anchor_kl` includes the per-episode gate and excludes the global `anchor_weight`.

Set `session_stratified` to `true` to divide the fixed buffer among observed sessions. Each session gets `capacity // session_count` slots, with remainder slots assigned to the earliest sessions. Opening a session downsamples older buckets to their new quotas. Arrivals then compete only within their own session. An undersized bucket leaves its unused slots free, and the number of sessions cannot exceed `capacity`. The first wake after a completed ordinary sleep opens the next session.

Set `origin_anchored` to `true` to freeze a retained episode's slow logits immediately after its first sleep. Its first sleep uses the wake teacher and arrival logits. Later sleeps use the frozen origin prediction for both KL terms and, when gated, compute surprise from the original pre-adaptation arrival. The checkpoint carries the per-session arrival counts and boundary when stratification is enabled, and the locked origin logits and pending locks when origin anchoring is enabled. Both options default to `false`.

Set `recency_current_steps` to reserve that many sleep updates for the latest session. This requires session stratification and a value between 1 and `sleep_steps - 1`. The remaining updates are split evenly across prior sessions, with remainder updates going to the earliest sessions. Sleep shuffles within each bucket, cycling over a bucket if its quota exceeds its size, then shuffles the combined schedule. The first sleep uses all updates on its only session. Buffer quotas stay tied to `session_stratified`.

Set `dual_anchor` to `true` with origin anchoring and a recency split to use the pre-sleep slow logits as the anchor for the most recent prior session. That session keeps its wake teacher. Older sessions use their frozen origin logits for both KL terms, and newly arrived episodes use their wake teacher and arrival anchor.

For test-time adaptation from Python, call `model.consolidation.wake_step(model, (token, observed_target, end), prefix)`. Ordinary inference uses the residual when enabled. Pass `fast=False` to `model.step` to score slow weights directly. Replayed prefixes reconstruct recurrent state with gradients detached at the scored token's context boundary.

Capture `control = model.consolidation.format_control()` before a new session to run the prior-stream ablation. On that control arm, call `model.consolidation.sleep(model, control=control)` after wake to use the same step budget and loss on prior clauses. The synthetic comparison runs five arms and three seeds with 64 slow updates per arm. It tests both the original disjoint subjects and a scoped stream that reuses four subjects with reversed labels. It scores factual labels separately from punctuation probability.

```bash
python -m pytest -q -s test/runtime/test_sleep_consolidation.py -k sequential_forgetting_comparison
```

### Four-night continual learning benchmark

Run the standalone MLX benchmark with seeds 11, 22, and 33. Each seed starts ten learning arms and the S1-only control from the same 160-update punctuation warmup on disjoint scopes and entities. Session 1 introduces eight facts. Each later session introduces four new entities and reverses four earlier values under a new scope. Each arm takes 64 slow optimizer steps per night for 256 after warmup.

| Arm | Update schedule |
| --- | --- |
| Online | Learn the current stream in arrival order. |
| CE Replay (reservoir) | Admit the stream to a 64-slot flat reservoir, then train with cross-entropy on its sampled episodes. |
| CE Replay (session-stratified) | Train with cross-entropy on the 64-slot session-stratified reservoir. |
| Sleep Uniform KL (reservoir) | Adapt the fast residual during wake, then train slow weights with CE, teacher KL, and uniform arrival KL. |
| Sleep Surprise-Gated KL (reservoir) | Use the same wake and replay schedule with surprise-gated arrival KL. |
| Sleep Origin-Anchored Uniform KL (stratified) | Use the stratified reservoir and lock origin predictions after each episode's first sleep. |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | Use origin targets with the surprise gate from the episode's first wake. |
| `ce_replay_recency_50_50` | Use CE with 32 updates for the current session and 32 split across prior sessions. |
| `sleep_origin_kl_recency_50_50` | Use the same recency schedule with uniform origin-anchored KL. |
| `sleep_dual_anchor_kl_recency_50_50` | Use the same recency schedule with the previous night's slow anchor and the wake teacher for the most recent prior session. Keep origin targets for older sessions. |
| FormatControl | Encode S1 during the first wake, then run four uniform-KL sleeps on those same S1 episodes. |

For a given replay schedule, CE Replay and the two corresponding sleep arms retain the same episode identities and use the same replay order for each seed and night. Each night evaluates every session on two held-out wrappers, with the fast residual disabled. Accuracy compares the two possible values. Punctuation confidence averages the full-vocabulary probability of `.` after the true value on the held-out wrappers. Even future sessions are scored, so below-chance accuracy can reflect the reversed labels on shared entities.

```bash
mkdir -p runs
python -m tmt.runtime.multisession --output runs/multisession-results.json
```

Use `--checkpoint-dir runs/multisession-checkpoints --through-night 2` to save all arms through Night 2. Rerun with the same checkpoint directory and `--resume` to continue with Session 3. The optional JSON includes per-seed probe scores, reservoir counts, and actual optimizer updates by session. The printed tables use sample standard deviations across seeds. See the [recency benchmark results](docs/multisession-recency-results.md) for the full comparison.

Backward transfer is Night 4 accuracy minus accuracy on the session's first night. Forgetting is the best accuracy from the session's first night through Night 3 minus Night 4 accuracy. Both metrics average S1–S3 within each seed. For FormatControl, these same calculations include accuracy drift on the untrained S2 and S3 probes. Arm times include updates and probe scoring. Matrix wall-clock measures the current invocation, including shared warmup, arm setup, and checkpoint I/O when enabled.

## Contributing

There aren't really that many rules to contributing here! Just be nice, abide by the GitHub community guidelines, and don't go _too_ off topic. I try to be as welcoming as possible, in the spirit of open source.

I have opened GitHub discussions for this repo so go discuss ideas, share cool results, ask questions, etc there. You can also open an issue or PR if you want to contribute directly! As mentioned previously, AI contributions are welcome. Thank you :)

## Side note about me and my vision

The original project, a miniature proof-of-concept RNN implementation, was something I (a high school dev) worked on throughout July and August of 2026. Given I had barely dabbled in ML prior to that I spent what was effectively 1.5 months trying ideas, making prototypes, and failing. _(I have been very interested in programming for the past decade or so though, so I do kind of have a head start.)_ Throughout that time, and since, I learned a lot about machine learning, however, and I still have a lot to learn (everyone does lol). I'm excited to keep going though! TMT will continue to grow just as I continue to learn.

When I first started to work on TMT I had a core vision (and still do): I want to create a completely open source continual learning language model framework with training 100% through decentralized means, as a replacement for closed source or open weight (but not open source code) LLM training and inference stacks.

Frontier companies are scaling their LLMs rapidly without giving us a single bit of their code, while ignoring alternative architectures and spending all their financial capital on data centers (with not enough work on algorithmic improvements)! All while they fearmonger about the technology to induce more regulation and direct time towards "safety" instead of continual learning. At the same time, experimental ideas (like recurrent models) aren't being scaled up enough to prove that they work, because people just don't have access to the compute that the labs have.

I wanted to change that (and, by extension, the general trajectory of the AI industry), which is why TMT exists, to hopefully allow rapid experimentation and decentralized scaling as soon as the required features are implemented. This would be worked on not just by humans, but also by LLMs that can test new, open source ideas through TMT 24/7. I think the vision is within reach, but getting there will take time and contributions from all of you. Thanks for helping :)
