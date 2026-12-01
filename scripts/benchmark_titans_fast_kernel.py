"""Compare CPU, Metal or CUDA Titans recurrence and four-night benchmarks."""

import argparse
from collections import Counter
from contextlib import contextmanager
import cProfile
import json
import math
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model import blocks
from tmt.runtime import checkpoint, episodic, titans_multisession as multisession


ARMS = ('wake_reset', 'online', 'ce_replay', 'sleep_kl', 'sleep_kl_anchor',
        'sleep_kl_scoped', 'format_control')
MODES = ('legacy', 'eager-token', 'eager-chunk', 'bucket-serial', 'bucket')
PARITY_LIMIT = 1e-6


def error(before, after):
    worst = 0.0
    for (name, left), (other, right) in zip(tree_flatten(before), tree_flatten(after), strict = True):
        if name != other or left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f'incompatible tensor leaf {name}')
        delta = mx.max(mx.abs(left - right)).item()
        if not math.isfinite(delta):
            raise ValueError(f'non-finite difference for {name}')
        worst = max(worst, delta)
    return worst


def can_compile():
    traces = 0

    @mx.compile
    def probe(value):
        nonlocal traces
        traces += 1
        return value + 1

    value = mx.ones((4,))
    probe(value)
    probe(value)
    return traces == 1


class GraphProfile:
    def __init__(self, function):
        self.calls = Counter()
        self.traces = Counter()
        self.eager = Counter()
        self.autodiff = False
        self.trace_seconds = 0.0
        self.autodiff_build_seconds = 0.0
        self.dispatch_seconds = 0.0

        def trace(*args):
            start = perf_counter()
            counts = self.eager if self.autodiff else self.traces
            counts[self.signature(args)] += 1
            result = function(*args)
            elapsed = perf_counter() - start
            if self.autodiff:
                self.autodiff_build_seconds += elapsed
            else:
                self.trace_seconds += elapsed
            return result

        self.compiled = mx.compile(trace)

    @staticmethod
    def signature(args):
        return tuple(
            (name, value.shape, str(value.dtype)) if isinstance(value, mx.array) else (name, value)
            for name, value in tree_flatten(args)
        )

    def __call__(self, *args):
        self.calls[self.signature(args)] += 1
        start = perf_counter()
        result = self.compiled(*args)
        self.dispatch_seconds += perf_counter() - start
        return result

    def counts(self):
        calls = sum(self.calls.values())
        traces = sum(self.traces.values())
        eager = sum(self.eager.values())
        return {'hits': calls - traces - eager, 'misses': traces, 'autodiff_bypasses': eager}

    def report(self):
        counts = self.counts()
        return {
            **counts, 'recompilations': max(0, counts['misses'] - 1),
            'trace_seconds': self.trace_seconds, 'autodiff_build_seconds': self.autodiff_build_seconds,
            'dispatch_seconds': self.dispatch_seconds,
            'shape_guards': [
                {'inputs': key, 'calls': count, 'misses': self.traces[key], 'autodiff_bypasses': self.eager[key]}
                for key, count in self.calls.items()
            ],
        }


def exact_chunk(state, projected, threshold_sq, learned_gate, memory_bound, detach):
    reads = []
    for index in range(projected[0].shape[-2]):
        step = tuple(part[..., index, :] for part in projected)
        read, state, _ = blocks._titans_advance(state, step, threshold_sq, learned_gate, memory_bound)
        if detach:
            state = tuple(mx.stop_gradient(value) for value in state)
        reads.append(read)
    return mx.stack(reads, axis = -2), state


@contextmanager
def execution(mode, counters = False):
    bucket = mode.startswith('bucket')
    profile = GraphProfile(blocks._titans_bucket if bucket else exact_chunk) if (
        counters and (bucket or mode == 'legacy')
    ) else None
    chunk = (profile or mx.compile(exact_chunk)) if mode == 'legacy' else exact_chunk

    def legacy_sequence(self, x, state, *, detach = False, ungated = False):
        if x.shape[-2] == 0:
            return x, state
        projected = self._project(x)
        options = self._gate_options(ungated)
        recurrent = tuple(state[name] for name in self.statefields)
        reads = []
        for start in range(0, x.shape[-2], 8):
            inputs = tuple(part[..., start:start + 8, :] for part in projected)
            read, recurrent = chunk(recurrent, inputs, *options, detach)
            reads.append(read)
        return x + mx.concatenate(reads, axis = -2).astype(x.dtype), dict(zip(self.statefields, recurrent))

    def eager_sequence(self, x, state, *, detach = False, ungated = False):
        if x.shape[-2] == 0:
            return x, state
        reads = []
        for index in range(x.shape[-2]):
            read, state, _ = self.transition(x[..., index, :], state, ungated = ungated)
            if detach:
                state = {name: mx.stop_gradient(value) for name, value in state.items()}
            reads.append(read)
        return mx.stack(reads, axis = -2), state

    def working_sequence(self, x, state, enc, *, detach = False):
        if enc.shape[-2] == 0:
            return x, {'states': state}
        reads = []
        for index in range(enc.shape[-2]):
            read, fields, _ = self.transition(x[..., index, :], state, enc[..., index, :])
            state = mx.stop_gradient(fields['states']) if detach else fields['states']
            reads.append(read)
        return mx.stack(reads, axis = -2), {'states': state}

    sequence = {
        'eager-token': eager_sequence, 'legacy': legacy_sequence, 'eager-chunk': legacy_sequence,
    }.get(mode, blocks.TitansBlock.sequence)
    advance = blocks._titans_advance if mode.startswith('eager') else blocks._titans_advance_compiled
    working = blocks.TMT0Block.sequence if mode == 'bucket' else working_sequence
    wake = multisession._wake_cache if mode == 'bucket' else multisession.bench._wake_cache
    with patch.object(blocks.TitansBlock, 'sequence', sequence), patch.object(
        blocks, '_titans_advance_compiled', advance,
    ), patch.object(blocks.TMT0Block, 'sequence', working), patch.object(
        multisession, '_wake_cache', wake,
    ), patch.object(
        blocks, '_titans_bucket_compiled', profile if bucket and profile else blocks._titans_bucket_compiled,
    ):
        yield profile


def micro(args):
    from tmt.model.model import Model

    checkpoint.seed(11)
    model = Model({
        **checkpoint.DEFAULT_CONFIG, 'block': 'titans', 'dim': args.dim, 'layers': 1,
        'loss': 'ceonly', 'titans_learned_memory': True, 'titans_surprise_threshold': 0.65,
    })
    state = episodic.initial_state(model, args.batch_size)
    tokens = (mx.arange(args.batch_size * args.length).reshape(args.batch_size, args.length) * 53 + 17) % 256
    batch = episodic.EpisodeBatch(tokens[:, :-3], tokens[:, -3:], (tokens[:, -1] + 7) % 256)
    mx.eval(state, tokens, batch.context, batch.query, batch.targets)

    def invoke():
        if args.gradient:
            return episodic.episode_value_and_grad(model, batch)
        hidden, after = episodic.rollout(model, tokens, state)
        return model.decoder.decode(hidden), after

    with execution('eager-token'):
        expected = invoke()
        mx.eval(expected)

    def sample():
        start = perf_counter()
        outputs = invoke()
        built = perf_counter()
        mx.eval(outputs)
        return built - start, perf_counter() - built

    with execution(args.mode):
        cold = sample()
        measurements = [sample() for _ in range(args.repeats)]
        parity = error(expected, invoke())
    with execution(args.mode, counters = True) as profile:
        if profile is not None:
            profile.autodiff = args.gradient
            for _ in range(args.repeats + 1):
                sample()
    return {
        'wall_seconds': median(sum(sample) for sample in measurements),
        'build_seconds': median(sample[0] for sample in measurements),
        'eval_seconds': median(sample[1] for sample in measurements),
        'cold_build_seconds': cold[0], 'cold_eval_seconds': cold[1],
        'parity_max_abs_error': parity,
        'graphs': profile.report() if profile is not None else {},
    }


@contextmanager
def parity_audit(enabled):
    stats = {'max_abs_error': 0.0, 'rollouts': 0, 'gradient_shapes': 0}
    rollout = episodic.rollout
    value_and_grad = episodic.episode_value_and_grad
    shapes = set()
    training = False

    def compare_rollout(model, tokens, state, **options):
        outputs = rollout(model, tokens, state, **options)
        if not training and options.get('fast', True) and options.get('trace') is None:
            with patch.object(blocks, '_titans_advance_compiled', blocks._titans_advance):
                reference = rollout(model, tokens, state, **{**options, 'trace': []})
            left = model.decoder.decode(outputs[0][:, -1])
            right = model.decoder.decode(reference[0][:, -1])
            stats['max_abs_error'] = max(stats['max_abs_error'], error((outputs, left), (reference, right)))
            stats['rollouts'] += 1
        return outputs

    def compare_grad(model, batch, **options):
        nonlocal training
        training = True
        try:
            result = value_and_grad(model, batch, **options)
            key = (batch.context.shape, batch.query.shape)
            if key not in shapes:
                shapes.add(key)
                with execution('eager-token'):
                    reference = value_and_grad(model, batch, **options)
                stats['max_abs_error'] = max(stats['max_abs_error'], error(result, reference))
                stats['gradient_shapes'] += 1
            return result
        finally:
            training = False

    if enabled:
        with patch.object(episodic, 'rollout', compare_rollout), patch.object(
            episodic, 'episode_value_and_grad', compare_grad,
        ):
            yield stats
    else:
        yield None


def four_nights(args):
    phases = Counter()
    night_graphs = {}

    def timed(name, call):
        def run(*args, **kwargs):
            start = perf_counter()
            before = profile.counts() if profile is not None and name == 'nights' else None
            try:
                return call(*args, **kwargs)
            finally:
                phases[name] += perf_counter() - start
                if before is not None:
                    night = len(args[2])  # _night(source, arm, seen, seed)
                    counts = night_graphs.setdefault(night, Counter())
                    counts.update({key: value - before[key] for key, value in profile.counts().items()})
        return run

    value_and_grad = episodic.episode_value_and_grad

    def profile_gradient(*args, **kwargs):
        profile.autodiff = True
        try:
            return value_and_grad(*args, **kwargs)
        finally:
            profile.autodiff = False

    with execution(args.mode, counters = args.counters) as profile, patch.object(
        multisession, 'pretrain', timed('pretrain', multisession.pretrain),
    ), patch.object(multisession, '_night', timed('nights', multisession._night)), patch.object(
        multisession, '_wake_cache', timed('wake_cache', multisession._wake_cache),
    ), patch.object(
        multisession.consolidation, 'sleep_step', timed('sleep_step', multisession.consolidation.sleep_step),
    ), patch.object(
        episodic, 'episode_value_and_grad', profile_gradient if profile is not None else value_and_grad,
    ), parity_audit(args.audit) as audit:
        start = perf_counter()
        report = multisession.run(
            (11,), pretrain_steps = args.pretrain_steps, batch_size = args.pretrain_batch,
            arms = tuple(args.arms),
        )
        wall = perf_counter() - start
    result = {
        'wall_seconds': wall, 'phase_seconds': {name: phases[name] for name in ('pretrain', 'nights')},
        'night_phase_seconds': {name: phases[name] for name in ('wake_cache', 'sleep_step')},
        'graphs': profile.report() if profile is not None else {},
    }
    if profile is not None:
        result['night_graphs'] = night_graphs
    if audit is not None:
        result['parity'] = audit
        result['parity_max_abs_error'] = audit['max_abs_error']
    if args.report:
        result['report'] = report
    return result


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('workload', choices = ('micro', 'multisession'))
    parser.add_argument('--device', choices = ('cpu', 'metal', 'cuda'), default = 'cpu')
    parser.add_argument('--mode', choices = MODES, default = 'bucket')
    parser.add_argument('--baseline', choices = MODES, help = 'run a baseline first and report its speed ratio')
    parser.add_argument('--profile', action = 'store_true', help = 'print Python cumulative timings to stderr')
    parser.add_argument('--counters', action = 'store_true', help = 'instrument graph calls during multisession timing')
    parser.add_argument('--audit', action = 'store_true', help = 'check workflow tensors against eager recurrence')
    parser.add_argument('--report', action = 'store_true', help = 'include the full multisession report')
    parser.add_argument('--batch-size', type = int, default = 16)
    parser.add_argument('--dim', type = int, default = 32)
    parser.add_argument('--length', type = int, default = 44)
    parser.add_argument('--gradient', action = 'store_true')
    parser.add_argument('--repeats', type = int, default = 20)
    parser.add_argument('--pretrain-steps', type = int, default = 192)
    parser.add_argument('--pretrain-batch', type = int, default = 48)
    parser.add_argument('--arms', nargs = '+', choices = multisession.ARMS, default = ARMS)
    args = parser.parse_args()
    if min(args.batch_size, args.dim, args.length, args.repeats, args.pretrain_steps, args.pretrain_batch) < 1:
        parser.error('dimensions and repeat counts must be positive')
    if args.gradient and args.length < 3:
        parser.error('--gradient needs at least three tokens')
    if args.audit and args.counters:
        parser.error('run the parity audit separately from graph counters')
    if args.workload == 'micro' and (args.audit or args.counters or args.report):
        parser.error('--audit, --counters and --report are multisession options')
    if args.workload == 'multisession' and args.gradient:
        parser.error('--gradient is a microbenchmark option')
    if args.baseline == args.mode:
        parser.error('--baseline and --mode must differ')
    backend = getattr(mx, args.device, None)
    if args.device != 'cpu' and (backend is None or not backend.is_available()):
        parser.error(f'{args.device} is unavailable in this MLX installation')
    mx.set_default_device(mx.cpu if args.device == 'cpu' else mx.gpu)
    mx.enable_compile()
    if any(mode in ('legacy', 'bucket-serial', 'bucket') for mode in (args.mode, args.baseline)) and not can_compile():
        parser.error('MLX compilation is unavailable for this device and toolchain')
    workload = micro if args.workload == 'micro' else four_nights

    def run():
        baseline = None
        if args.baseline:
            baseline = workload(argparse.Namespace(**{**vars(args), 'mode': args.baseline}))
        result = workload(args)
        if baseline is not None:
            result['speedup'] = baseline['wall_seconds'] / result['wall_seconds']
            result['baseline'] = {'mode': args.baseline, **baseline}
        return result

    if args.profile:
        import pstats
        import sys

        profile = cProfile.Profile()
        result = profile.runcall(run)
        pstats.Stats(profile, stream = sys.stderr).strip_dirs().sort_stats('cumulative').print_stats(35)
    else:
        result = run()
    settings = (
        {'batch_size': args.batch_size, 'dim': args.dim, 'length': args.length,
         'gradient': args.gradient, 'repeats': args.repeats}
        if args.workload == 'micro' else
        {'pretrain_steps': args.pretrain_steps, 'pretrain_batch': args.pretrain_batch, 'arms': args.arms}
    )
    print(json.dumps({
        'mlx': mx.__version__, 'device': args.device, 'workload': args.workload,
        'mode': args.mode, 'settings': settings, **result,
    }))
    for report in (result, result.get('baseline', {})):
        parity = report.get('parity_max_abs_error', 0.0)
        if parity > PARITY_LIMIT:
            raise SystemExit(f'parity error {parity:.9g} exceeds {PARITY_LIMIT:.1g}')


if __name__ == '__main__':
    main()
