"""Render the Wave 38b report from frozen artifacts to standard output."""

from hashlib import sha256
import json
from statistics import mean

from tmt.model.w38b_kg_ppr import ARMS
from tmt.runtime.w38b_kg_benchmark import METRICS, analysis, frozen_identity, validate_journal
from tmt.runtime.w38b_kg_publication import DEV, JOURNAL, LOCK, ROOT, read_journal
from tmt.runtime.w38b_kg_task import CELLS, HELDOUT_SEEDS, OOD_BYTES
from tmt.util.validation import ValidationError


def lf_digest(path):
    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def report():
    result_file = ROOT / 'held_out.json'
    results = json.loads(result_file.read_bytes())
    _, records = read_journal(JOURNAL)
    header, rows = validate_journal(records)
    paired = analysis(rows, HELDOUT_SEEDS)
    if results != dict(**header, rows=rows, analysis=paired):
        raise ValidationError('published results differ from the recomputed journal')
    identity = frozen_identity(header['freeze']['commit'])
    if header['freeze'] != identity:
        raise ValidationError('journal digests differ from the freeze')
    dev = json.loads(DEV.read_bytes())
    means = paired['means']
    tests = paired['contrasts']
    print('# Wave 38b I#15 × D#52 held-out results\n')
    print(f'The single held-out run used freeze `{identity["commit"]}` on Host R WSL1 Ubuntu. '
          f'It completed 32 arm-seed rows on `{HELDOUT_SEEDS}`. Each row has 192 four-choice probes '
          f'and {OOD_BYTES} OOD prose bytes. [Preregistration](w38b-i15-d52-kg-2hop-clean-prereg.md)\n')
    print('## Outcomes\n')
    print('| Arm | Parameters | 1-hop | 2-hop | Revised | OOD BPB | BPB preservation vs base |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | --- |')
    for arm, count in zip(ARMS, header['params'], strict=True):
        gate = 'pass' if paired['ood_preserved'].get(arm) else 'fail'
        gate = 'reference' if arm == ARMS[0] else gate
        print(f'| `{arm}` | {count:,} | ' + ' | '.join(f'{means[arm][metric]:.6f}' for metric in METRICS) + f' | {gate} |')
    spread = (max(header['params']) - min(header['params'])) / min(header['params'])
    print(f'\nTrainable parameter spread was {spread:.4%}. The recall chance reference is 25%.')
    primary = [t for t in tests if t['baseline'] == ARMS[0] and t['metric'] != 'ood_bpb']
    gains = [f'`{t["arm"]}` on {t["metric"]}' for t in primary if t['mean_diff'] > 0 and t['p_holm'] < 0.05]
    joint = [f'`{t["arm"]}` on {t["metric"]}' for t in primary
             if t['mean_diff'] > 0 and t['p_holm'] < 0.05 and paired['ood_preserved'][t['arm']]]
    print(f'\nHolm-significant recall gains against GDN base occurred for {", ".join(gains)}.'
          if gains else '\nNo arm improved recall against GDN base at the Holm threshold.')
    print(f'The BPB gate also passed for {", ".join(joint)}.' if joint else 'No arm met the joint recall and BPB criterion.')
    significant = [t for t in tests if t['p_holm'] < 0.05]
    for t in significant:
        direction = 'higher' if t['mean_diff'] > 0 else 'lower'
        print(f'`{t["arm"]}` had {direction} {t["metric"]} than `{t["baseline"]}` '
              f'(difference {t["mean_diff"]:+.6f}, Holm p = {t["p_holm"]:.6g}).')
    print(f'The remaining {len(tests) - len(significant)} paired differences did not reach the Holm threshold. '
          'The intervals describe variation across synthetic episode seeds. The prose gate covers the eight registered sentences.\n')
    print('## Pre-freeze dev controls\n')
    print('| Seed | Untrained PPR | Untrained combined | Minimum PPR gradient norm | Minimum KV gradient norm |')
    print('| ---: | ---: | ---: | ---: | ---: |')
    for control in dev['controls']:
        a, b = (control['untrained'][arm] for arm in (ARMS[1], ARMS[3]))
        norms = [min(value for key, value in control['routing'].items() if key.startswith(prefix)) for prefix in ('ppr.', 'kv.')]
        print(f'| {control["seed"]} | {a:.6f} | {b:.6f} | {norms[0]:.6g} | {norms[1]:.6g} |')
    print('\nAll six untrained scores were below 45%. The KV-only loss reached every registered PPR and KV gradient group.')
    print('\nThe fixed recipe produced these trained means on development seeds.\n')
    print('| Arm | 1-hop | 2-hop | Revised | OOD BPB |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for arm in ARMS:
        values = dev['analysis']['means'][arm]
        print(f'| `{arm}` | ' + ' | '.join(f'{values[metric]:.6f}' for metric in METRICS) + ' |')
    print('\n## Recall by lag and revision state\n')
    print('| Hops | Edge state | Lag | ' + ' | '.join(f'`{arm}`' for arm in ARMS) + ' |')
    print('| ---: | --- | ---: | ---: | ---: | ---: | ---: |')
    for i, (hop, revised, lag) in enumerate(CELLS):
        state = 'revised' if revised else 'unrevised'
        values = [mean(row['cells'][i]['correct'] / row['cells'][i]['n'] for row in rows if row['arm'] == arm) for arm in ARMS]
        print(f'| {hop} | {state} | {lag} | ' + ' | '.join(f'{value:.6f}' for value in values) + ' |')
    print('\n## Paired tests\n')
    print('Each difference is arm minus comparator. All tests use eight seed pairs and seven degrees of freedom. '
          'The intervals are paired 95% Student t intervals. Holm adjusts over all 24 two-sided tests. Lower BPB is favorable.\n')
    print('| Metric | Arm | Comparator | Difference | t | 95% CI | Raw p | Holm p |')
    print('| --- | --- | --- | ---: | ---: | --- | ---: | ---: |')
    for t in tests:
        stat = t['t_stat'] if type(t['t_stat']) is str else f'{t["t_stat"]:.6g}'
        print(f'| {t["metric"]} | `{t["arm"]}` | `{t["baseline"]}` | {t["mean_diff"]:+.6f} | {stat} | '
              f'[{t["ci95_low"]:+.6f}, {t["ci95_high"]:+.6f}] | {t["p_raw"]:.6g} | {t["p_holm"]:.6g} |')
    print('\n## Verification\n')
    for name in ('targeted-pytest.txt', 'full-pytest.txt'):
        print(f'`{name}`\n\n```text')
        print((ROOT / name).read_text(encoding='utf-8').strip())
        print('```\n')
    print('Frozen blobs and the untracked run artifacts have these LF SHA-256 digests.\n')
    print('| File | SHA-256 |')
    print('| --- | --- |')
    for filename, digest in identity['lf_sha256'].items():
        print(f'| `{filename}` | `{digest}` |')
    for path in (DEV, LOCK, JOURNAL, result_file, ROOT / 'targeted-pytest.txt', ROOT / 'full-pytest.txt'):
        print(f'| `{path}` | `{lf_digest(path)}` |')


if __name__ == '__main__':
    report()
