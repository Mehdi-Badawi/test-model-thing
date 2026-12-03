from __future__ import annotations

import glob
import json
import os
import random
import stat
import tempfile

from typing import TYPE_CHECKING, Any, Generator, Iterator, Literal
from pathlib import Path
from contextlib import contextmanager

import tmt.util.validation as validation
from tmt.model import TIED_HEAD_MODES

if TYPE_CHECKING:
    import tmt.model.model as model
    import tmt.model.blocks as blocks
    import tmt.model.tokenizers as tokenizers

def __getattr__(name: str) -> Any:
    # Keep the model module available without loading MLX in a sweep coordinator.
    if name == 'model':
        from tmt.model import model
        return model
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

# seed

@contextmanager
def preserve_seed() -> Generator[None, None, None]:
    import mlx.core as mx

    pystate = random.getstate()
    mxstate = mx.random.state[0]

    try: yield
    finally:
        random.setstate(pystate)
        mx.random.state[0][...] = mxstate

def seed(s: int) -> None:
    import mlx.core as mx

    validation.seed(s)
    random.seed(s)
    mx.random.seed(s)

# defaults

DEFAULT_CONFIG: blocks.Config = {
    'dim': 512,
    'layers': 16,
    'spread': 32,

    'block': 'tmt0',
    'loss': 'tmt0',

    'temp': 0.75,
    'lr': (40000, 120000, 0.0005)
}

DEFAULT_GRID: dict[str, list[Any]] = {
    'dim': [512, 1024],
    'layers': [16],
    'spread': [32],

    'block': ['tmt0'],
    'loss': ['tmt0'],

    'seed': [11, 22]
}

CONFIG_VERSION = 2

# config handling

def validate_config(config: blocks.Config, *, check_registry: bool = True) -> None:
    validation.instance(config, dict, 'model config')
    validation.window_sizes(config)

    for key, value in config.items():
        validation.require(
            (DEFAULT_CONFIG.get(key) is None) or type(value) == type(DEFAULT_CONFIG[key]),
            f'model config has type mismatch at key \'{key}\''
        ) # custom blocks and losses can have custom config params

    if check_registry:
        from tmt.model.blocks import BLOCKS, LOSSES

        for key, registry in zip(('block', 'loss'), (BLOCKS, LOSSES)): validation.key_exists(config[key], registry)
    else:
        for key in ('block', 'loss'): validation.instance(config[key], str, key)
    for key in ('dim', 'layers', 'spread'): validation.positive(config[key], f'config key \'{key}\'')
    if 'block_stack' in config:
        stack = config['block_stack']
        validation.instance(stack, tuple, 'config key \'block_stack\'')
        validation.require(
            len(stack) == config['layers'],
            f'block_stack length ({len(stack)}) must match layers ({config["layers"]})'
        )
        for name in stack:
            if check_registry: validation.key_exists(name, BLOCKS)
            else: validation.instance(name, str, 'block_stack entry')
    if 'tie_weights' in config:
        validation.instance(config['tie_weights'], bool, "config key 'tie_weights'")
    if 'tied_head_mode' in config:
        mode = config['tied_head_mode']
        validation.instance(mode, str, "config key 'tied_head_mode'")
        validation.require(
            mode in TIED_HEAD_MODES,
            f"unknown config key 'tied_head_mode' {mode!r}, expected one of {TIED_HEAD_MODES}"
        )
        validation.require(
            bool(config.get('tie_weights', False)),
            "config key 'tied_head_mode' requires tie_weights=True"
        )
    if 'tied_head_rank' in config:
        rank = config['tied_head_rank']
        validation.instance(rank, int, "config key 'tied_head_rank'")
        validation.require(not isinstance(rank, bool), "config key 'tied_head_rank' cannot be boolean")
        validation.positive(rank, "config key 'tied_head_rank'")
        validation.require(
            rank <= int(config['dim']),
            f"tied_head_rank ({rank}) must be <= dim ({config['dim']})"
        )
    if 'tied_head_init_scale' in config:
        init_scale = config['tied_head_init_scale']
        validation.require(not isinstance(init_scale, bool), "config key 'tied_head_init_scale' cannot be boolean")
        validation.finite(init_scale, "config key 'tied_head_init_scale'")
        validation.positive(
            init_scale,
            "config key 'tied_head_init_scale'",
            strict = (config.get('tied_head_mode') == 'rmsnorm_scale'),
        )
    if 'tied_head_alpha' in config:
        alpha = config['tied_head_alpha']
        validation.require(not isinstance(alpha, bool), "config key 'tied_head_alpha' cannot be boolean")
        validation.finite(alpha, "config key 'tied_head_alpha'")
        validation.require(
            0.0 <= float(alpha) <= 1.0,
            f"tied_head_alpha ({alpha}) must be in [0, 1]"
        )
    if config.get('tied_head_mode') == 'grad_decoupled':
        validation.require(
            'tied_head_alpha' in config,
            "tied_head_mode 'grad_decoupled' requires config key 'tied_head_alpha'"
        )
    if 'untied_vocab_prefix' in config:
        prefix_k = config['untied_vocab_prefix']
        validation.instance(prefix_k, int, "config key 'untied_vocab_prefix'")
        validation.require(not isinstance(prefix_k, bool), "config key 'untied_vocab_prefix' cannot be boolean")
        validation.positive(prefix_k, "config key 'untied_vocab_prefix'")
        validation.require(
            config.get('tied_head_mode') == 'partial_vocab',
            "config key 'untied_vocab_prefix' requires tied_head_mode='partial_vocab'",
        )
    if config.get('tied_head_mode') == 'partial_vocab':
        validation.require(
            'untied_vocab_prefix' in config,
            "tied_head_mode 'partial_vocab' requires config key 'untied_vocab_prefix'",
        )
    validation.positive(config['temp'], 'config key \'temp\'', strict = False)

    for value in config['lr']: validation.positive(value, 'config learning rate key', strict = False)
    validation.require(config['lr'][1] > config['lr'][0], 'invalid learning rate bounds')

    for value, name in zip((config['temp'], config['lr'][2]), ('temp', 'lr rate')): validation.finite(value, name)

def validate_headers(path: validation.FilePath) -> tuple[blocks.Config, tokenizers.Merges | None]:
    with validation.trycatch((UnicodeDecodeError, json.JSONDecodeError), 'failed to decode checkpoint header', True):
        # decode envelope

        with open(path, 'rb') as source:
            size = os.fstat(source.fileno()).st_size

            length = source.read(8)
            validation.require(len(length) == 8, 'truncated checkpoint header length')

            length = int.from_bytes(length, 'little')
            validation.require(length != 0 and length <= size - 8, 'invalid checkpoint header length')

            raw = source.read(length)
            validation.require(len(raw) == length, 'truncated checkpoint header')

        envelope = json.loads(raw.decode('utf-8'))

    # validate header

    validation.instance(envelope, dict, 'checkpoint header')
    validation.require(bool(envelope), 'checkpoint header object must be nonempty')

    meta = envelope.get('__metadata__')
    validation.instance(meta, dict, 'checkpoint metadata')
    validation.instance(meta.get('tmt'), str, 'checkpoint metadata')

    validation.require(any(key != '__metadata__' for key in envelope), 'checkpoint has no tensors')

    # validate config

    with validation.trycatch(ValueError, 'checkpoint config is invalid json'):
        raw_config: dict[str, Any] = json.loads(meta.get('tmt'))

    validation.instance(raw_config, dict, 'checkpoint config')
    validation.instance(raw_config.get('model'), dict, 'checkpoint model config')

    validation.instance(raw_config.get('version'), int, 'checkpoint version')
    validation.require(raw_config.get('version') == CONFIG_VERSION, 'checkpoint version is not 2')

    validation.instance(raw_config.get('tokenizer'), dict, 'tokenizer metadata')

    return {
        key: validation.tuplify(value)
        for key, value in raw_config['model'].items()
    }, raw_config['tokenizer'].get('merges')

def dump_headers(config: blocks.Config, merges: tokenizers.Merges | None):
    return json.dumps({'version': CONFIG_VERSION, 'model': config, 'tokenizer': {'merges': merges}})

def group_config(config: blocks.Config, *, check_registry: bool = True) -> dict[str, Any]:
    validate_config(config, check_registry = check_registry)

    return {
        'core': {
            'modules': {
                'block': config['block'],
                'loss': config['loss']
            },
            'dimensions': {
                'dim': config['dim'],
                'layers': config['layers'],
                'spread': config['spread']
            }
        },
        'hparams': {
            'opt': {
                'lower': config['lr'][0],
                'upper': config['lr'][1],
                'rate': config['lr'][2]
            },
            'temp': config['temp']
        },
        'custom': {name: value for name, value in config.items() if name not in DEFAULT_CONFIG}
    }

def window_config(config: blocks.Config, batch_size: int | None, seq_len: int | None) -> blocks.Config:
    resolved = dict(config)
    for name, size in (('batch_size', batch_size), ('seq_len', seq_len)):
        if size is not None: resolved[name] = size
    validation.window_sizes(resolved)
    for name in ('batch_size', 'seq_len'):
        if resolved.get(name) == 1: resolved.pop(name)
    return resolved

def ungroup_config(config: dict[str, Any]) -> blocks.Config:
    validation.key_difference(config, ['core', 'hparams'], 'grouped config', strict = False)

    validation.key_difference(config['core'], ['modules', 'dimensions'], 'grouped config -> core')
    validation.key_difference(config['core']['modules'], ['block', 'loss'], 'grouped config -> core -> modules')
    validation.key_difference(config['core']['dimensions'], ['dim', 'layers', 'spread'], 'grouped config -> core -> dimensions')

    validation.key_difference(config['hparams'], ['opt', 'temp'], 'grouped config -> hparams')
    validation.key_difference(config['hparams']['opt'], ['lower', 'upper', 'rate'], 'grouped config -> hparams -> opt')

    flattened = {}

    flattened.update(config['core']['modules'])
    flattened.update(config['core']['dimensions'])

    flattened['temp'] = config['hparams']['temp']
    flattened['lr'] = (
        config['hparams']['opt']['lower'], config['hparams']['opt']['upper'], config['hparams']['opt']['rate']
    )

    for key in config.get('custom', {}):
        validation.require(key not in flattened, 'custom model config attempts to override base config option')

        value = config['custom'][key]
        flattened[key] = validation.tuplify(value)

    return flattened

def load_config(path: validation.FilePath, *, check_registry: bool = True) -> blocks.Config:
    data = read_json(path)
    validation.instance(data, dict, 'config json')

    config = {**DEFAULT_CONFIG, **ungroup_config(data)}
    validate_config(config, check_registry = check_registry)

    return config

# tree handling

def flatten(tree: Any, key: str) -> dict[str, Any]:
    import mlx.utils as util
    return {f'{key}.{name}': value for name, value in util.tree_flatten(tree)}

def unflatten(tensors: dict[str, Any], key: str) -> Any:
    import mlx.utils as util

    return util.tree_unflatten([
        (name[len(key) + 1:], value)
        for name, value in tensors.items()
        if name.startswith(f'{key}.')
    ])

# save load

def save(path: validation.FilePath, m: model.Model, config: blocks.Config, merges: tokenizers.Merges | None):
    import mlx.core as mx

    saved_config = dict(config)
    if m.tie_weights and 'tie_weights' not in saved_config:
        saved_config['tie_weights'] = True
    if m.tied_head_mode is not None and m.tied_head_mode != 'plain' and 'tied_head_mode' not in saved_config:
        saved_config['tied_head_mode'] = m.tied_head_mode
    for extra_key in ('tied_head_rank', 'tied_head_init_scale', 'tied_head_alpha', 'untied_vocab_prefix'):
        if extra_key in m.config and extra_key not in saved_config:
            saved_config[extra_key] = m.config[extra_key]
    validate_config(saved_config)
    if 'tie_weights' in saved_config:
        validation.require(
            bool(saved_config['tie_weights']) == m.tie_weights,
            'checkpoint config tie_weights does not match model.tie_weights'
        )
    if 'tied_head_mode' in saved_config:
        validation.require(
            saved_config['tied_head_mode'] == m.tied_head_mode,
            'checkpoint config tied_head_mode does not match model.tied_head_mode'
        )
    meta = dump_headers(saved_config, merges)

    m.optimizer.opt.init(m.trainable_parameters())
    parameters = flatten(m.parameters(), 'm')
    for index, block in enumerate(m.blocks):
        for name, value in block.checkpoint_fields().items():
            parameters[f'm.blocks.{index}.{name}'] = value
    parameters.update(flatten(m.optimizer.opt.state, 'o'))
    m.optimizer.evaluate(m)

    path = Path(path)
    validation.file_parent(path)

    with tempfile.NamedTemporaryFile(
        dir = path.parent, prefix = f'.{path.name}.', suffix = '.safetensors', delete = False
    ) as file: temp = Path(file.name)

    try:
        mx.save_safetensors(temp, parameters, metadata = {'tmt': meta})
        with temp.open('rb') as file:
            try: mode = stat.S_IMODE(path.stat().st_mode)
            except FileNotFoundError: pass
            else: temp.chmod(mode)

            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok = True)

def load(
    path: validation.FilePath, *, batch_size: int | None = None, seq_len: int | None = None
) -> tuple[model.Model, blocks.Config]:
    import mlx.core as mx
    from tmt.model.model import Model

    config, merges = validate_headers(path)
    validate_config(config)
    if batch_size is not None or seq_len is not None:
        config = window_config(config, batch_size, seq_len)

    with preserve_seed():
        seed(0)
        m = Model(config, merges)
        m.optimizer.opt.init(m.trainable_parameters())

        expected = flatten(m.parameters(), 'm')
        expected.update(flatten(m.optimizer.opt.state, 'o'))

        with validation.trycatch(Exception, 'invalid checkpoint', True):
            tensors = mx.load(path)

        dynamic = {
            f'm.blocks.{index}.{name}'
            for index, block in enumerate(m.blocks)
            for name in block.dynamicfields
        }

        validation.key_difference(tensors, expected, 'checkpoint tensors')
        for key, value in expected.items():
            if key in dynamic:
                validation.array_shape(tensors[key], (None, *value.shape[1:]), value.dtype, f'checkpoint tensors: {key}')
            else:
                validation.array_match(tensors[key], value, f'checkpoint tensors: {key}')

        runtime = [
            {name: tensors[f'm.blocks.{index}.{name}'] for name in block.fields()}
            for index, block in enumerate(m.blocks)
        ]

        m.update(unflatten(tensors, 'm'))
        m.restore(runtime)
        m.optimizer.opt.state = unflatten(tensors, 'o')
        m.optimizer.evaluate(m)
        # A live optimizer uses its compiled update after the first step.
        # Resume that path to preserve floating-point rounding on CUDA.
        if m.optimizer.opt.state['step'].item(): m.optimizer.compile_update()
        return m, config

# jsons

def read_json(path: validation.FilePath) -> Any:
    with open(path) as file:
        with validation.trycatch(json.JSONDecodeError, f'invalid json in path \'{path}\'', True):
            return json.load(file)

def write_json(path: validation.FilePath, obj: Any, exclusive: bool = False) -> Any:
    with open(path, 'x' if exclusive else 'w') as file:
        json.dump(obj, file, indent = 4)
        file.write('\n')

    return obj

def append_jsonl(path: validation.FilePath, row: Any) -> Any:
    with open(path, 'a') as file:
        file.write(json.dumps(row) + '\n')

    return row

def write_atomic_text(path: Path, content: str) -> None:
    """Publish a complete file snapshot with a same-directory rename."""
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode = 'w', encoding = 'utf-8', dir = path.parent,
            prefix = f'.{path.name}.', delete = False
        ) as file:
            temp = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None: temp.unlink(missing_ok = True)

# byte data handling

class ByteFiles:
    def __init__(self, pattern: validation.FilePath) -> None:
        self.paths = sorted(glob.glob(pattern, recursive = True))
        validation.require(self.paths, f'no files matched glob \'{pattern!r}\'')

        for path in self.paths:
            if Path(path).is_dir(): continue
            with open(path, 'rb') as file: file.read(1)

        self.pattern = str(pattern)

    def get(self, size: int = -1) -> Iterator[bytes]:
        remaining = size

        for path in self.paths:
            if Path(path).is_dir(): continue

            if remaining == 0: break

            data = Path(path).read_bytes()
            if not data: continue

            if remaining > 0:
                data = data[:remaining]
                remaining -= len(data)

            yield data

    def validate(self, size: int = -1) -> ByteFiles:
        targets = sum(max(len(document), 0) for document in self.get(size))
        validation.require(targets, 'byte documents require at least 1 byte pair')

        return self

    def shuffle(self, seed: int) -> ByteFiles:
        import random
        random.Random(seed).shuffle(self.paths)

        return self

    def filenames(self) -> list[str]:
        return [str(Path(path).resolve()) for path in self.paths]

    @staticmethod
    def load(pattern: validation.FilePath, size: int = -1) -> Iterator[bytes]:
        yield from ByteFiles(pattern).get(size)

class DummyByteFiles:
    def __init__(self, pattern: validation.FilePath) -> None:
        self.pattern = pattern
        
    def filenames(self) -> list[str]: return []

# other

def stamp(mode: Literal['iso', 'file']):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)

    match mode:
        case 'iso': return now.isoformat()
        case 'file': return now.strftime('%Y%m%dT%H%M%S.%fZ')
