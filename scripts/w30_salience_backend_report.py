"""Render the frozen Wave 30 run and hash its Git inputs using LF-normalized blobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

from tmt.runtime.w30_salience_backend_benchmark import (
    COMPILED, DENSE, DENSE_COMPILED, EAGER, HELDOUT_SEEDS, MICRO_ARMS, MODEL_ARMS, SHAPES,
)

PREREG = 'docs/w30-d51-d52-compiled-salience-kv-backend-prereg.md'
LABELS = {
    DENSE: 'dense / generic',
    DENSE_COMPILED: 'dense / compiled',
    EAGER: 'Wave 29 eager',
    'fixed_buf_generic': 'fixed / generic',
    COMPILED: 'fixed / compiled',
}
SPANS = (16, 48, 80, 128, 51, 75, 99)


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def printable(value, metric):
    if metric.startswith('recall_'):
        return f'{100 * value:.3f}'
    if metric.endswith('_tok_s'):
        return f'{value:.1f}'
    return f'{value:.5f}'


def table_row(values):
    return '| ' + ' | '.join(str(value) for value in values) + ' |'


def report(run, artifact, git):
    if run['mode'] != 'held_out' or tuple(run['seeds']) != HELDOUT_SEEDS:
        raise ValueError('The final report requires the complete frozen held-out artifact')

    def git_bytes(*args):
        return subprocess.check_output([git, *args])

    rows = run['rows']
    by_seed = {row['seed']: row for row in rows}
    if tuple(by_seed) != HELDOUT_SEEDS or any(set(row['arms']) != set(MODEL_ARMS) for row in rows):
        raise ValueError('Held-out rows are incomplete or unordered')
    metrics = [*(f'recall_{s}' for s in SPANS), 'recall_beyond', 'prose_bpb', 'train_tok_s', 'stream_tok_s']
    names = [*(f'@{s}' for s in SPANS), 'Beyond', 'Prose BPB', 'Train tok/s', 'Stream tok/s']
    means = {
        arm: {m: statistics.mean(row['arms'][arm]['metrics'][m] for row in rows) for m in metrics}
        for arm in MODEL_ARMS
    }
    compiled = means[COMPILED]['stream_tok_s']
    eager = means[EAGER]['stream_tok_s']
    dense = means[DENSE]['stream_tok_s']
    freeze = run['freeze']
    diff = git_bytes('diff', '--binary', freeze, '--', 'src/', 'test/', 'scripts/', PREREG)
    if diff:
        raise ValueError('Frozen files differ from the recorded freeze commit')
    beyond = means[COMPILED]['recall_beyond']
    print('# Wave 30 — Compiled salience KV on Host R')
    print()
    print(f'Compiled salience streamed at **{compiled:.1f} tok/s**, versus **{eager:.1f}** for Wave 29 eager '
          f'and **{dense:.1f}** for dense SWA. That is **{compiled / eager - 1:+.1%}** versus eager and '
          f'**{compiled / dense - 1:+.1%}** versus dense. Beyond-window recall was **{beyond:.2%}**.')
    print()
    print(f'The streaming throughput target {"passed" if compiled >= dense else "missed"} the point-estimate gate. '
          f'The 99% beyond-window recall target {"passed" if beyond >= 0.99 else "missed"} the point-estimate gate.')
    print()
    print(f'Freeze `{freeze}`. The single held-out run used seeds `{tuple(run["seeds"])}`, '
          f'{run["workers"]} workers, niceness {run["nice"]}, and {run["wall_seconds"]:.1f} s wall time.')
    print(f'MLX `{run["device"]["mlx_version"]}` on {run["device"]["device_type"]}.')

    print('\n## Suite A — Controlled throughput and memory\n')
    print('Throughput and allocator peaks are medians over five seed workers. Step timings synchronize each '
          'token. Dense compiled uses the Wave 28 chunked path in batched forward and the same eager '
          'CausalSWABlock transition in streaming. The two dense streaming timings therefore measure the same operator.')
    print()
    print(table_row(('B', 'T', 'Arm', 'Step tok/s', 'vs eager', 'vs dense generic', 'Batch tok/s',
                     'Step state KiB', 'Step MLX peak KiB', 'Batch MLX peak KiB', 'Score elements', 'Rank elements')))
    print('| --: | --: | --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |')
    for b, t in SHAPES:
        samples = {
            arm: [entry for row in rows for entry in row['micro'] if (entry['b'], entry['t'], entry['arm']) == (b, t, arm)]
            for arm in MICRO_ARMS
        }
        if any(len(v) != len(rows) for v in samples.values()):
            raise ValueError(f'Incomplete Suite A samples for B={b}, T={t}')
        rate = {arm: statistics.median(item['step_tok_s'] for item in entries) for arm, entries in samples.items()}
        for arm in MICRO_ARMS:
            entries = samples[arm]
            batch_rate = statistics.median(e['batch_tok_s'] for e in entries)
            step_peak = statistics.median(e['step_memory']['incremental_peak'] for e in entries)
            batch_peak = statistics.median(e['batch_memory']['incremental_peak'] for e in entries)
            example = entries[0]
            print(table_row((b, t, LABELS[arm], f'{rate[arm]:.1f}', f'{rate[arm] / rate[EAGER]:.3f}x',
                             f'{rate[arm] / rate[DENSE]:.3f}x', f'{batch_rate:.1f}',
                             f'{example["step_persistent_bytes"] / 1024:.1f}', f'{step_peak / 1024:.1f}',
                             f'{batch_peak / 1024:.1f}', example['batch_attention_elements'],
                             example['batch_rank_elements'])))
    print()
    print('Step state counts the stored window, bank, masks, counters, and readout. Fixed-buffer state also '
          'includes the derived local projections and packed projection weights. MLX peaks are incremental over '
          'the pre-call allocator reading and exclude native compiler and Python memory. Score and rank counts '
          'describe analytic tensor sizes. Dense compiled score elements use the chunk-width upper bound.')

    print('\n## Suite B — Recall, prose and model throughput\n')
    print(table_row(('Arm', *names, 'Max step/batch logit delta', 'Probe decisions matched')))
    print('| --- |' + ' --: |' * (len(names) + 2))
    for arm in MODEL_ARMS:
        parity = [row['arms'][arm]['parity'] for row in rows]
        print(table_row((LABELS[arm], *(printable(means[arm][m], m) for m in metrics),
                         f'{max(p["max_abs_logit_delta"] for p in parity):.3g}',
                         f'{sum(p["matching_choice_exact"] for p in parity)}/{sum(p["episodes"] for p in parity)}')))
    print()
    print('Recall is percent and its contrasts below are percentage points. The model-level logit delta compares '
          'the Wave 29 vectorized training forward with streaming on the first episode at each span. It includes '
          'the three recurrent layers and decoder. The block-level acceptance bound is tested separately.')

    print('\n### Paired contrasts\n')
    print('Two-sided paired Student-t, df = 4. Holm step-down adjusts the three contrasts separately for each metric. '
          'The 95% paired intervals use the ordinary df = 4 t critical value.')
    print()
    print('| Metric | A minus B | Mean delta | 95% Paired CI | t | p_raw | p_holm |')
    print('| --- | --- | --: | --- | --: | --: | --: |')
    for metric, name in zip(metrics, names):
        for test in run['paired'][metric]:
            if test['df'] != 4:
                raise ValueError('Expected five seed pairs and df = 4')
            ci = ', '.join(printable(test[k], metric) for k in ('ci95_low', 'ci95_high'))
            print(table_row((name, f'{LABELS[test["a"]]} − {LABELS[test["b"]]}', printable(test['mean_diff'], metric),
                             f'[{ci}]', test['t_stat'], f'{test["p_raw"]:.8g}', f'{test["p_holm"]:.8g}')))

    print('\n### Per-seed results\n')
    print(table_row(('Seed', 'Arm', *names)))
    print('| --: | --- |' + ' --: |' * len(names))
    for seed, row in by_seed.items():
        for arm in MODEL_ARMS:
            print(table_row((seed, LABELS[arm], *(printable(row['arms'][arm]['metrics'][m], m) for m in metrics))))

    counts = [row['micro_dispatch']['fallback_count'] for row in rows]
    counts.extend(row['arms'][arm]['dispatch']['fallback_count'] for arm in MODEL_ARMS for row in rows)
    print(f'\nObserved fallback dispatches across the measured suites = {sum(counts)}.')
    print('\n## Freeze provenance\n')
    print('The binary Git diff from the freeze of `src/`, `test/`, `scripts/`, and the preregistration is **0 bytes**. '
          'The digests below are LF-normalized Git blobs and the as-written JSON artifact.')
    print()
    print('| Path | SHA-256 |')
    print('| --- | --- |')
    paths = git_bytes('diff', '--name-only', '35c8e37e', freeze, '--', 'src/', 'test/', 'scripts/', PREREG)
    reused = ('src/tmt/runtime/w29_kv_swa_benchmark.py', 'src/tmt/runtime/w26_benchmark.py',
              'src/tmt/runtime/w28_benchmark.py', 'src/tmt/runtime/i48_benchmark.py')
    for path in sorted((*paths.decode().splitlines(), *reused)):
        blob = git_bytes('show', f'{freeze}:{path}').replace(b'\r\n', b'\n')
        print(table_row((f'`{path}`', f'`{sha256(blob)}`')))
    print(table_row((f'`{artifact.as_posix()}`', f'`{sha256(artifact.read_bytes())}`')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('--git', default='git')
    args = parser.parse_args()
    report(json.loads(args.artifact.read_text(encoding='utf-8')), args.artifact, args.git)
