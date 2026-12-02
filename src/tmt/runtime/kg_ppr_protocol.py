from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

import tmt.model.kg_ppr as kg
import tmt.util.validation as validation
from tmt.model.model import Model
from tmt.runtime.checkpoint import preserve_seed, seed as set_seed

# Dev-chosen constants live in kg_ppr. Held-out never searches them.
ARCHS = ('tmt0', 'gdn')
MODES = ('weight_only', 'flat_rag', 'kg_ppr_naive_add', 'kg_ppr_ln_gated')
BASELINES = ('weight_only', 'flat_rag', 'kg_ppr_naive_add')
METRICS = ('hop1', 'hop2', 'revised', 'ood_bpb')
LOW_IS_BETTER = frozenset(('ood_bpb',))

MARKER_M = ord('M')
MARKER_L = ord('L')
MARKER_G = ord('G')

MOTHER_REPEATS = 6
LIVES_REPEATS = 4
REVISED_REPEATS = 2
TABLE_SCALE = 8.0
GATE_LR = 0.08
GATE_CLIP = 8.0

OLD_LIVES = tuple((person, person % kg.CITIES) for person in range(kg.PEOPLE))
NEW_LIVES = tuple((person, (person + 1) % kg.CITIES) for person in range(kg.PEOPLE))

PROSE = (
    b'The small boat crossed the lake before sunset. A light shone from the shore. '
    b'The crew followed the light and reached the dock. By morning the boat was ready '
    b'for another trip across the lake.'
)

MODE_VALUE = {
    'weight_only': kg.MODE_WEIGHT,
    'flat_rag': kg.MODE_FLAT,
    'kg_ppr_naive_add': kg.MODE_NAIVE,
    'kg_ppr_ln_gated': kg.MODE_LN,
}


def person_token(person: int) -> int: return person + 1

def city_token(city: int) -> int: return kg.PEOPLE + city + 1

def node_of(token: int) -> int | None:
    if 1 <= token <= kg.N_NODES: return token - 1
    return None

def _lives_node(person: int, city: int) -> tuple[int, int]: return person, kg.PEOPLE + city

def build_graphs() -> dict[str, mx.array]:
    mother = mx.zeros((kg.N_NODES, kg.N_NODES))
    for src, dst in kg.MOTHER_EDGES: mother = mother.at[src, dst].add(1.0)

    old = mx.zeros((kg.N_NODES, kg.N_NODES))
    new = mx.zeros((kg.N_NODES, kg.N_NODES))

    for person, city in OLD_LIVES:
        src, dst = _lives_node(person, city)
        old = old.at[src, dst].add(1.0)

    for person, city in NEW_LIVES:
        src, dst = _lives_node(person, city)
        new = new.at[src, dst].add(1.0)

    mx.eval(mother, old, new)
    return {'mother': mother, 'lives_old': old, 'lives_new': new}

def mother_graph() -> mx.array: return build_graphs()['mother']

def entity_table(dim: int) -> mx.array:
    with preserve_seed():
        table = mx.random.normal((kg.N_NODES, dim), scale = TABLE_SCALE, key = mx.random.key(0))

    table = mx.stop_gradient(table)
    mx.eval(table)
    return table

def kg_features(
    token: int, mode: str, table: mx.array, graph: mx.array, alpha: float, two_hop: float,
) -> tuple[mx.array, bool]:
    node = node_of(token)
    width = table.shape[1]

    if mode == 'weight_only' or node is None: return mx.zeros((width,)), False

    seed = mx.zeros((kg.N_NODES,)).at[node].add(1.0)
    if mode == 'flat_rag': raw = kg.flat_mass(graph, seed)
    else: raw = kg.multi_hop_ppr(graph, seed, alpha, two_hop)

    return raw @ table, True

def eval_packet(
    token: int, mode: str, scale: mx.array, table: mx.array, graph: mx.array, alpha: float, two_hop: float,
) -> dict | None:
    if mode == 'weight_only': return None

    vector, entity = kg_features(token, mode, table, graph, alpha, two_hop)
    gate = scale if mode == 'kg_ppr_ln_gated' and entity else mx.array(0.0)
    return {
        'kg_vec': vector,
        'kg_mode': mx.array(MODE_VALUE[mode], dtype = mx.float32),
        'kg_gate': gate,
    }

def train_packet(
    token: int, mode: str, scale: mx.array, table: mx.array, graph: mx.array, alpha: float, two_hop: float,
) -> tuple[dict | None, mx.array | None]:
    if mode == 'weight_only': return None, None

    vector, entity = kg_features(token, mode, table, graph, alpha, two_hop)
    extra = {
        'kg_vec': vector,
        'kg_mode': mx.array(MODE_VALUE[mode], dtype = mx.float32),
    }

    if mode == 'kg_ppr_ln_gated' and entity: return extra, scale

    extra['kg_gate'] = mx.array(0.0)
    return extra, None

def rollout_logits(
    model: Model, tokens: bytes | list[int], mode: str, scale: mx.array, table: mx.array,
    graph: mx.array, alpha: float, two_hop: float,
) -> list[mx.array]:
    model.reset()
    outputs = []

    for token in list(tokens):
        extra = eval_packet(int(token), mode, scale, table, graph, alpha, two_hop)
        _, (logits, _) = model.step(mx.array(int(token)), frozen = True, extra = extra)
        outputs.append(logits)

    return outputs

def predict(
    model: Model, prefix: list[int], candidates: list[int], mode: str, scale: mx.array,
    table: mx.array, graph: mx.array, alpha: float, two_hop: float,
) -> int | None:
    logits = rollout_logits(model, prefix, mode, scale, table, graph, alpha, two_hop)[-1]
    if not bool(mx.all(mx.isfinite(logits)).item()): return None

    index = mx.array(candidates, dtype = mx.int32)
    scores = logits[index]
    if not bool(mx.all(mx.isfinite(scores)).item()): return None
    return candidates[int(mx.argmax(scores).item())]

def fraction(correct: int, total: int) -> float:
    validation.require(total > 0, 'recall split is empty')
    return correct / total

def recall(
    model: Model, pairs: tuple[tuple[int, int], ...], marker: int, candidates: list[int],
    answer, mode: str, scale: mx.array, table: mx.array, graph: mx.array, alpha: float, two_hop: float,
) -> float:
    correct = 0

    for src, dst in pairs:
        chosen = predict(
            model, [marker, person_token(src)], candidates, mode, scale, table, graph, alpha, two_hop,
        )
        correct += int(chosen == answer(dst))

    return fraction(correct, len(pairs))

def prose_bpb(
    model: Model, mode: str, scale: mx.array, table: mx.array, graph: mx.array, alpha: float, two_hop: float,
) -> float | None:
    model.reset()
    total = 0.0
    count = 0
    logits = None

    for index, token in enumerate(PROSE):
        if index:
            if not bool(mx.all(mx.isfinite(logits)).item()): return None

            nll = float((mx.logsumexp(logits) - logits[token]).item())
            if not math.isfinite(nll): return None

            total += nll
            count += 1

        extra = eval_packet(token, mode, scale, table, graph, alpha, two_hop)
        _, (logits, _) = model.step(mx.array(token), frozen = True, extra = extra)

    validation.require(count > 0, 'prose has no scored bytes')
    return total / (math.log(2.0) * count)

def model_config(arch: str) -> dict:
    return {
        'dim': 32, 'layers': 1, 'spread': 8,
        'block': arch, 'loss': 'ceonly',
        'temp': 0.75, 'lr': (1, 100000, 1e-2),
    }

def blank_row(arch: str, mode: str, seed: int, alpha: float, two_hop: float, gate: float | None) -> dict:
    return {
        'arch': arch, 'mode': mode, 'seed': seed,
        'alpha': alpha, 'two_hop_weight': two_hop,
        'hop1': None, 'hop2': None, 'revised': None, 'ood_bpb': None,
        'finite': False, 'gate': gate, 'seconds': None,
    }

def finite_gate(mode: str, scale: mx.array) -> float | None:
    if mode != 'kg_ppr_ln_gated': return None

    value = float(scale.item())
    return value if math.isfinite(value) else None

def run_cell(arch: str, mode: str, seed: int, alpha: float, two_hop: float, split: str) -> dict:
    if split != 'heldout' and seed in kg.HELDOUT_SEEDS:
        raise validation.ValidationError('refusing held-out seed outside the held-out split')
    if split == 'heldout' and seed not in kg.HELDOUT_SEEDS:
        raise validation.ValidationError('held-out split refuses other seeds')

    kg.validate_ppr(alpha, two_hop)
    started = time.perf_counter()
    set_seed(seed)
    model = Model(model_config(arch))
    table = entity_table(int(model.config['dim']))
    graphs = build_graphs()
    scale = mx.array(0.0)
    order = random.Random(seed)
    people = list(range(1, kg.PEOPLE + 1))
    cities = [city_token(city) for city in range(kg.CITIES)]

    phases = (
        (MOTHER_REPEATS, LIVES_REPEATS, OLD_LIVES, graphs['lives_old']),
        (0, REVISED_REPEATS, NEW_LIVES, graphs['lives_new']),
    )

    for mother_reps, lives_reps, lives, lives_graph in phases:
        sequences = []

        for _ in range(mother_reps):
            for src, dst in kg.MOTHER_EDGES:
                sequences.append((bytes([MARKER_M, person_token(src), person_token(dst)]), graphs['mother']))

        for _ in range(lives_reps):
            for person, city in lives:
                sequences.append((bytes([MARKER_L, person_token(person), city_token(city)]), lives_graph))

        order.shuffle(sequences)

        for sequence, graph in sequences:
            model.reset()

            for token, target in zip(sequence, sequence[1:]):
                extra, gate = train_packet(token, mode, scale, table, graph, alpha, two_hop)
                loss, _ = model.train_step((token, target, False), extra = extra, gate = gate)

                if gate is not None:
                    grad = model.kg_gate_grad
                    if grad is None or not bool(mx.all(mx.isfinite(grad)).item()):
                        row = blank_row(arch, mode, seed, alpha, two_hop, finite_gate(mode, scale))
                        show(row)
                        return row

                    scale = mx.stop_gradient(mx.clip(scale - GATE_LR * grad, -GATE_CLIP, GATE_CLIP))
                    mx.eval(scale)

                if not math.isfinite(float(loss.item())):
                    row = blank_row(arch, mode, seed, alpha, two_hop, finite_gate(mode, scale))
                    show(row)
                    return row

    hop1 = recall(
        model, kg.MOTHER_EDGES, MARKER_M, people, person_token,
        mode, scale, table, graphs['mother'], alpha, two_hop,
    )
    hop2 = recall(
        model, kg.HOP2_EDGES, MARKER_G, people, person_token,
        mode, scale, table, graphs['mother'], alpha, two_hop,
    )
    revised = recall(
        model, NEW_LIVES, MARKER_L, cities, city_token,
        mode, scale, table, graphs['lives_new'], alpha, two_hop,
    )
    ood = prose_bpb(model, mode, scale, table, graphs['mother'], alpha, two_hop)
    row = {
        'arch': arch, 'mode': mode, 'seed': seed,
        'alpha': alpha, 'two_hop_weight': two_hop,
        'hop1': hop1, 'hop2': hop2, 'revised': revised, 'ood_bpb': ood,
        'finite': True, 'gate': finite_gate(mode, scale),
        'seconds': time.perf_counter() - started,
    }
    show(row)
    return row

def show(row: dict) -> None:
    def fmt(value: float | None) -> str: return 'na' if value is None else f'{value:.3f}'

    print(
        f"{row['arch']} {row['mode']} seed={row['seed']} "
        f"hop1={fmt(row['hop1'])} hop2={fmt(row['hop2'])} revised={fmt(row['revised'])} "
        f"ood={fmt(row['ood_bpb'])} finite={row['finite']} gate={fmt(row['gate'])}",
        flush = True,
    )

def compare(rows: list[dict]) -> list[dict]:
    index = {(row['arch'], row['mode'], row['seed']): row for row in rows}
    seeds = sorted({row['seed'] for row in rows})
    records = []
    p_values = []

    for arch in ARCHS:
        for metric in METRICS:
            for baseline in BASELINES:
                left, right = [], []

                for seed in seeds:
                    treated = index.get((arch, 'kg_ppr_ln_gated', seed))
                    control = index.get((arch, baseline, seed))
                    left.append(None if treated is None else treated[metric])
                    right.append(None if control is None else control[metric])

                stats = kg.paired_t(left, right)
                p_values.append(stats['p'] if stats['defined'] else 1.0)
                records.append({
                    'arch': arch, 'metric': metric, 'baseline': baseline,
                    'difference': 'kg_ppr_ln_gated - baseline',
                    **stats,
                })

    for record, adjusted in zip(records, kg.holm(p_values)):
        record['holm_p'] = adjusted
        mean = record['mean']
        win = bool(record['defined'] and mean is not None and adjusted is not None and adjusted < 0.05)
        if win and record['metric'] in LOW_IS_BETTER: win = mean < 0.0
        elif win: win = mean > 0.0
        record['holm_win'] = win

    return records

def head_sha() -> str | None:
    root = Path(__file__).resolve().parents[3]

    def rev_parse(args: list[str], cwd: Path | None = None) -> str:
        return subprocess.check_output(args, text = True, cwd = cwd, stderr = subprocess.DEVNULL).strip()

    try:
        return rev_parse(['git', 'rev-parse', 'HEAD'], root)
    except (OSError, subprocess.CalledProcessError):
        pass

    pointer = root / '.git'
    try: text = pointer.read_text(encoding = 'utf-8').strip()
    except OSError: return None

    if not text.startswith('gitdir:'): return None

    gitdir = text.split(':', 1)[1].strip().replace('\\', '/')
    if len(gitdir) >= 2 and gitdir[1] == ':': gitdir = f'/mnt/{gitdir[0].lower()}/{gitdir[3:]}'

    try: return rev_parse(['git', '--git-dir', gitdir, 'rev-parse', 'HEAD'])
    except (OSError, subprocess.CalledProcessError): return None

def mlx_version() -> str | None:
    try:
        import mlx
        return getattr(mlx, '__version__', None)
    except ImportError:
        return None

def pack(split: str, rows: list[dict], extra: dict | None = None) -> dict:
    payload = {
        'split': split,
        'head': head_sha(),
        'alpha': kg.ALPHA,
        'two_hop_weight': kg.TWO_HOP_WEIGHT,
        'counts': {'hop1': len(kg.MOTHER_EDGES), 'hop2': len(kg.HOP2_EDGES), 'revised': len(NEW_LIVES)},
        'runtime': {
            'system': platform.system(),
            'python': platform.python_version(),
            'mlx': mlx_version(),
        },
        'rows': rows,
    }

    if split in ('dev', 'heldout'): payload['comparisons'] = compare(rows)
    if extra: payload.update(extra)
    return payload

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(_jsonable(payload), indent = 2, sort_keys = True) + '\n', encoding = 'utf-8')

def _jsonable(value):
    if isinstance(value, dict): return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value): return None
    return value

def prepare(out: Path, split: str) -> None:
    out.mkdir(parents = True, exist_ok = True)

    if split == 'heldout':
        validation.require(out.name == 'heldout', 'held-out output directory must be named heldout')
        kg.claim_once(out / 'ATTEMPT')
        return

    validation.require(out.name != 'heldout', 'refusing to write a development run into heldout')

def run_grid(out: Path, split: str, seeds: tuple[int, ...], modes: tuple[str, ...], grid: bool) -> dict:
    kg.check_seeds('dev' if split != 'heldout' else 'heldout', seeds)
    prepare(out, split)
    rows = []
    alphas = kg.ALPHA_GRID if grid else (kg.ALPHA,)
    weights = kg.TWO_HOP_GRID if grid else (kg.TWO_HOP_WEIGHT,)

    for alpha in alphas:
        for weight in weights:
            for arch in ARCHS:
                for mode in modes:
                    for seed in seeds:
                        rows.append(run_cell(arch, mode, seed, alpha, weight, 'dev' if split != 'heldout' else 'heldout'))

    extra = None
    if grid:
        extra = {'selected_by_rule': kg.select_hyperparams(rows), 'frozen_constants': {
            'alpha': kg.ALPHA, 'two_hop_weight': kg.TWO_HOP_WEIGHT,
        }}

    payload = pack('calibrate' if grid else split, rows, extra)
    write_json(out / 'results.json', payload)
    if grid: print(json.dumps(_jsonable(extra['selected_by_rule']), sort_keys = True), flush = True)
    return payload

def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required = True, choices = ('calibrate', 'dev', 'heldout', 'report'))
    parser.add_argument('--out', type = Path)
    parser.add_argument('--results', type = Path)
    args = parser.parse_args(argv)

    try:
        if args.split == 'report':
            validation.require(args.results is not None, 'report split requires --results')
            payload = json.loads(args.results.read_text(encoding = 'utf-8'))
            comparisons = payload.get('comparisons') or compare(payload['rows'])
            wins = [row for row in comparisons if row.get('holm_win')]
            print(json.dumps(_jsonable({'wins': len(wins), 'comparisons': comparisons}), indent = 2, sort_keys = True))
            return 0

        validation.require(args.out is not None, f'{args.split} split requires --out')

        if args.split == 'calibrate':
            run_grid(args.out, 'dev', kg.DEV_SEEDS, ('kg_ppr_ln_gated',), grid = True)
        elif args.split == 'dev':
            run_grid(args.out, 'dev', kg.DEV_SEEDS, MODES, grid = False)
        else:
            run_grid(args.out, 'heldout', kg.HELDOUT_SEEDS, MODES, grid = False)

    except validation.ValidationError as exc:
        print(str(exc), file = sys.stderr)
        return 1

    return 0

if __name__ == '__main__': raise SystemExit(main(sys.argv[1:]))
