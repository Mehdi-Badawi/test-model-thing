"""Print count-derived Wave 40 tables from a published dev or held-out JSON artifact."""

import argparse
import json

from tmt.model.w40_ppr_gate import ARMS
from tmt.runtime.w40_ppr_benchmark import GATE_METRICS, PRIMARY, metrics


def _fixed(value):
    """Format finite numbers to six places and pass 'inf' or '-inf' strings through."""
    try:
        return f'{float(value):.6f}'
    except (TypeError, ValueError):
        return str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('artifact', type=argparse.FileType('r', encoding='utf-8'))
    args = parser.parse_args(argv)
    payload = json.load(args.artifact, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if 'rows' not in payload:
        parser.error('artifact has no rows')
    print('means')
    for arm in ARMS:
        derived = {}
        rows = [row for row in payload['rows'] if row['arm'] == arm]
        for metric in (*PRIMARY, *GATE_METRICS):
            derived[metric] = sum(metrics(row)[metric] for row in rows) / len(rows)
        print(arm, ' '.join(f'{metric}={derived[metric]:.6f}' for metric in (*PRIMARY, *GATE_METRICS)))
    for key in ('contrasts', 'gate_contrasts'):
        print(key)
        for item in payload['analysis'][key]:
            print(
                f"{item['metric']} {item['arm']} - {item['baseline']} diff={item['mean_diff']:.6f} "
                f"t={_fixed(item['t_stat'])} ci=[{item['ci95_low']:.6f},{item['ci95_high']:.6f}] "
                f"p={item['p_raw']:.6g} p_holm={item['p_holm']:.6g}"
            )
    if 'controls' in payload:
        print('controls')
        for control in payload['controls']:
            print(control['seed'], control['untrained'])
    if 'ood_preserved' in payload['analysis']:
        print('preserved', payload['analysis']['ood_preserved'])


if __name__ == '__main__':
    main()
