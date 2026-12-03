"""Raw byte likelihoods and an identity-aligned read from retained KV slots."""

import mlx.core as mx


def uniform_byte_weights(targets):
    """One unit per real successor byte. Zero marks right padding."""
    return (targets != 0).astype(mx.float32)


def next_byte_loss(logits, tokens):
    targets = tokens[:, 1:]
    chosen = mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    weights = uniform_byte_weights(targets)
    nll = mx.logsumexp(logits, axis=-1) - chosen
    return mx.sum(weights * nll) / mx.maximum(weights.sum(), 1)


def uniform_cache_loss(scores, tokens, window, cutoff):
    """Train admission using raw successors with equal weight at every byte."""
    current, target = tokens[:, :-1], tokens[:, 1:]
    previous = mx.concatenate([mx.zeros_like(current[:, :1]), current[:, :-1]], axis=1)
    positions = mx.arange(current.shape[1])
    lag = positions[:, None] - positions[None, :]
    matches = (lag >= window) & (current[..., None] == previous[:, None, :]) & (current[..., None] != 0)
    correct = target[..., None] == current[:, None, :]
    recency = mx.exp(-mx.maximum(lag, 0) / 32.0)
    mass = mx.where(matches, recency * mx.sigmoid(2.0 * (scores[:, None, :] - cutoff)), 0.0)
    correct_mass = mx.where(correct, mass, 0.0).sum(axis=-1)
    predictive = (correct_mass + 0.10 / 256) / (mass.sum(axis=-1) + 0.10)
    weights = uniform_byte_weights(target)
    return -mx.sum(weights * mx.log(predictive)) / mx.maximum(weights.sum(), 1)


def aligned_log_probs(logits, tokens, positions, index, valid):
    """Use one-hot byte identity as a shared query/key space across all roles.

    Read the successor at the newest live slot whose predecessor equals the
    current byte. Integrate its point mass into the full neural distribution.
    The caller supplies the causal bank trace, containing only admitted slots.
    """
    rows = mx.arange(tokens.shape[0])[:, None]
    slots = index[rows, positions]
    live = valid[rows, positions]
    query = tokens[rows, positions]
    keys = tokens[rows[..., None], mx.maximum(slots - 1, 0)]
    matches = live & (slots > 0) & (keys == query[..., None]) & (query[..., None] != 0)
    newest = mx.max(mx.where(matches, slots, -1), axis=-1)
    value = tokens[rows, mx.maximum(newest, 0)]
    neural = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    has_match = newest >= 0
    copy_mass = mx.where(has_match, 0.9, 0.0)
    copied = mx.where(
        (mx.arange(logits.shape[-1]) == value[..., None]) & has_match[..., None],
        mx.log(mx.array(0.9)), -mx.inf,
    )
    return mx.logaddexp(neural + mx.log1p(-copy_mass[..., None]), copied)
