"""Paired, one-factor-at-a-time diagnostics for episodic Titans pretraining."""

from statistics import mean

import mlx.core as mx
import mlx.optimizers as opt

from tmt.model.model import Model
from tmt.runtime import checkpoint, episodic
from tmt.runtime.titans_episodic_benchmark import SPANS, VALUES, batch, episodes


VARIANTS = ('baseline', 'clip', 'warmup', 'init')
CLIP_NORM = 1.0
WARMUP_STEPS = 24
INIT_SCALE = 0.5


def pretrain(
    seed: int, variant: str, steps: int, batch_size: int, *, stream_seed: int | None = None,
    dim: int = 32, chunk_size: int = 8, checkpoint_chunks: bool = False,
) -> tuple[Model, dict]:
    stream_seed = seed if stream_seed is None else stream_seed
    config = {
        **checkpoint.DEFAULT_CONFIG, 'dim': dim, 'layers': 1, 'loss': 'ceonly',
        'lr': (0, steps, 0.003), 'block': 'titans',
        'titans_chunk_size': chunk_size,
        'titans_checkpoint_chunks': checkpoint_chunks,
        'titans_learned_memory': True, 'titans_surprise_threshold': 0.65,
    }
    checkpoint.seed(seed)
    model = Model(config)
    if variant == 'warmup':
        def rate(step):
            return model.optimizer.lr(step) * mx.minimum(1.0, (step + 1) / WARMUP_STEPS)

        model.optimizer.opt = opt.AdamW(learning_rate = rate)
    if variant == 'init':
        model.encoder.embed.weight *= INIT_SCALE
        model.decoder.decode.weight *= INIT_SCALE
        model.decoder.decode.bias *= INIT_SCALE
        for block in model.blocks:
            block.key.weight *= INIT_SCALE
            block.query.weight *= INIT_SCALE
            block.gates.weight *= INIT_SCALE
            block.gates.bias *= INIT_SCALE

    norms = []
    losses = []
    for step in range(steps):
        position = step % 4
        chatter = position == 3
        span = 0 if chatter else SPANS[position]
        data = batch(list(episodes(
            stream_seed * 1000 + step, 'train', batch_size, span, interleave = chatter, warmup = chatter,
        )))
        metrics = {}
        losses.append(episodic.train_episode_batch(
            model, data, clip_norm = CLIP_NORM if variant == 'clip' else None, metrics = metrics,
        ))
        norms.append(metrics['grad_norm'])
    return model, {
        'early_loss': mean(losses[:WARMUP_STEPS]), 'final_loss': mean(losses[-24:]),
        'early_gradient_peak': max(norms[:WARMUP_STEPS]), 'gradient_peak': max(norms),
        'steps_above_clip_threshold': sum(norm > CLIP_NORM for norm in norms),
    }


def recall_diagnostics(model: Model, seed: int, count: int) -> dict:
    records = batch(list(episodes(seed + 70_000, 'test', count, 32)))
    trace = []
    _, state = episodic.rollout(
        model, records.context, episodic.initial_state(model, count), trace = trace,
    )
    scores = episodic.query_arms(model, records.query, state)
    values = mx.array(VALUES)
    correct = records.targets - VALUES[0]
    live_scores = scores['live'][:, values]
    margin = live_scores[mx.arange(count), correct] - mx.max(
        mx.where(mx.arange(len(VALUES)) == correct[:, None], -float('inf'), live_scores), axis = -1,
    )
    return {
        'live': 100 * mx.mean(mx.argmax(live_scores, axis = -1) == correct).item(),
        'reset': 100 * mx.mean(mx.argmax(scores['reset_M'][:, values], axis = -1) == correct).item(),
        'margin': mx.mean(margin).item(),
        'fact_gate': mx.mean(mx.stack([trace[step][0]['gate'] for step in (2, 5, 8, 11)])).item(),
        'distractor_gate': mx.mean(mx.stack([entry[0]['gate'] for entry in trace[12:]])).item(),
        'memory_norm': mx.mean(mx.linalg.norm(state[0]['M'], axis = (-2, -1))).item(),
    }
