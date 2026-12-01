from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# setup

type Arguments = dict[str, dict[str, Any]]
type Handler = Callable[[argparse.Namespace, argparse.ArgumentParser], None]

@dataclass(frozen = True)
class Command:
    name: str
    help: str
    args: tuple[Arguments, ...] = ()
    exclusive_args: tuple[Arguments, ...] = ()

    def options(self, shared: tuple[Arguments, ...]) -> tuple[str, ...]:
        return tuple(
            name for name in (
                *{key for arg in shared for key in arg},
                *{key for arg in self.args for key in arg},
                *{key for arg in self.exclusive_args for key in arg}
            )
            if name.startswith('--')
        )

def argument(parser: argparse.ArgumentParser | argparse._MutuallyExclusiveGroup, args: Arguments) -> None:
    for name, params in args.items():
        parser.add_argument(name, **params)

def nothing(args: argparse.Namespace, _: argparse.ArgumentParser) -> None: print(args.command)

def register(subparser: argparse._SubParsersAction[argparse.ArgumentParser], command: Command, parents: list[argparse.ArgumentParser], handler: Handler = nothing) -> None:
    parser = subparser.add_parser(command.name, help = command.help, parents = parents)
    for args in command.args: argument(parser, args)
    for args in command.exclusive_args: argument(parser.add_mutually_exclusive_group(), args)
    parser.set_defaults(handler = handler)

def fetch_defaults(args: Arguments, names: tuple[str, ...]) -> tuple[Any]:
    defaults = []
    for name in names: defaults.append(next(options['default'] for key, options in args.items() if key == name))

    return tuple(defaults)

# decorator

def wrap_interrupt(fn):
    def wrapper(*args, **kwargs):
        try: fn(*args, **kwargs)

        except KeyboardInterrupt:
            import sys
            previous_hook = sys.excepthook

            def interrupted(kind, value, traceback) -> None:
                if issubclass(kind, KeyboardInterrupt): print('tmt: interrupted', file = sys.stderr)
                else: previous_hook(kind, value, traceback)

            sys.excepthook = interrupted
            raise

    return wrapper

# arguments

METADATA: dict[str, Any] = {
    'prog': 'tmt',
    'description': 'TMT experiment commands',
    'epilog': 'Use tmt help for the complete command manual.'
}

INIT: Arguments = {
    '--output': {
        'help': 'write only model JSON to PATH; default: initialize current folder'
    }
}

TOKENIZER_CONVERT: Arguments = {
    'format': {
        'choices': ('huggingface', 'tiktoken'),
        'help': 'source tokenizer format',
    },

    'input': {
        'help': 'source tokenizer file'
    },
    'output': {
        'help': 'new TMT tokenizer JSON file'
    },
}

DEFAULT_UPDATES = 10000
UPDATES: Arguments = {
    '--updates': {
        'type': int,
        'help': 'maximum optimizer updates; train/sweep default: 10000 without a wall-clock budget',
    },
    '--wall-clock-seconds': {
        'type': float,
        'help': 'elapsed training budget in seconds; stop at whichever limit is reached first',
    },
}
BENCHMARK_SEEDS: Arguments = {
    '--seed': {'type': int, 'help': 'run one seed'},
    '--seeds': {'type': int, 'nargs': '+', 'help': 'run and aggregate multiple distinct seeds'},
}

TRAIN_BASE: Arguments = {
    **UPDATES,
    '--seed': {
        'type': int,
        'required': True,
        'help': 'model initialization and file-order seed'
    },

    '--data': {
        'default': 'data/train/**',
        'help': 'quoted raw-file train glob, one document per file'
    },
    '--eval-data': {
        'default': 'data/eval/**',
        'help': 'quoted held-out train glob, one document per file; required'
    },

    '--name': {
        'default': 'model',
        'help': 'safetensors file name; default: model'
    },

    '--max-bytes': {
        'type': int,
        'default': 8192,
        'help': 'positive input byte budget (held-out and sweep development); default: 8192'
    },

    '--log-interval': {
        'type': int,
        'default': 100,
        'help': 'positive loss report interval in updates; default: 100'
    },
    '--save-interval': {
        'type': int,
        'default': 500,
        'help': 'positive checkpoint save interval in updates; default: 500'
    },
    '--eval-interval': {
        'type': int,
        'default': 1000,
        'help': 'positive held-out BPB interval in updates; default: 1000'
    },
    '--sample-interval': {
        'type': int,
        'default': 500,
        'help': 'maximum sample interval in updates; default: 500'
    },

    '--sample-prompt': {
        'default': 'The ',
        'help': 'fixed nonempty sample prompt; default: \'The \''
    },
    '--sample-seed': {
        'type': int,
        'default': 11,
        'help': 'fixed sample seed; default: 11'
    },
    '--sample-length': {
        'type': int,
        'default': 256,
        'help': 'positive sample token count; default: 256'
    }
}

TRAIN: Arguments = {
    '--batch-size': {
        'type': int,
        'help': 'parallel training lanes; default: config or checkpoint value (1 if omitted)'
    },
    '--seq-len': {
        'type': int,
        'help': 'maximum tokens per lane per update; default: config or checkpoint value (1 if omitted)'
    },
    'checkpoint': {
        'nargs': '?',
        'help': 'explicit checkpoint path; required with --resume'
    },

    '--run': {
        'help': 'one relative folder name under runs/; default: UTC timestamp with microseconds; excludes checkpoint and --resume'
    },
    '--bpe': {
        'help': 'BPE tokenizer JSON for a fresh run; default: byte mode'
    },
}

TRAIN_SETTINGS: Arguments = {
    '--config': {
        'help': 'fresh model JSON; default: model.json in current folder; excludes --resume'
    },

    '--resume': {
        'action': 'store_true',
        'help': 'load checkpoint settings and add --updates with a new data pass; no exact cursor/RNG resume'
    }
}

EVAL: Arguments = {
    'checkpoint': {
        'help': 'strict model and optimizer checkpoint'
    },
    'output': {
        'help': 'JSON score file'
    },

    '--data': {
        'default': 'data/eval/**',
        'help': 'quoted raw-file glob, one document per file'
    },

    '--max-bytes': {
        'type': int,
        'default': 8192,
        'help': 'positive global input-byte prefix across sorted files; default: 8192'
    },
    '--windows': {
        'type': int,
        'nargs': '+',
        'default': (),
        'help': 'context lengths in input bytes; default: ()'
    }
}

BENCHMARK: Arguments = {
    'checkpoint': {
        'help': 'strict checkpoint; fixed byte suite always runs'
    },
    'output': {
        'help': 'JSON result file'
    },

    '--cola-data': {
        'default': 'data/cola/dev.tsv',
        'help': 'four-column CoLA TSV path'
    },
    
    '--epochs': {
        'type': int,
        'default': 1,
        'help': 'positive CoLA classifier epochs; default: 1'
    },
    '--split': {
        'type': float,
        'default': 0.5,
        'help': 'contiguous CoLA train fraction; default: 0.5'
    },
}

CL_BENCHMARK: Arguments = {
    'output': {'help': 'JSON result file'},
    '--warmup-updates': {'type': int, 'default': 2048, 'help': 'prior-stream updates per seed; default: 2048'},
    '--rank': {'type': int, 'default': 4, 'help': 'decoder adapter rank; default: 4'},
    **UPDATES,
}

CL_SUITE: Arguments = {
    '--json': {'type': Path, 'default': Path('runs/cl-suite.json'), 'help': 'JSON report path; default: runs/cl-suite.json'},
    '--markdown': {'type': Path, 'help': 'also save the Markdown table to this path'},
    '--seeds': {'type': int, 'nargs': '+', 'help': 'distinct seeds; default: 11 22 33 44 55'},
    '--warmup-updates': {'type': int, 'help': 'positive even warmup updates per architecture; default: 32'},
    '--shift-updates': {'type': int, 'help': 'positive even adaptation updates per method; default: 16'},
}

CL_SUITE_V3: Arguments = {
    '--json': {'type': Path, 'default': Path('runs/cl-suite-v3.json'),
               'help': 'JSON report path; default: runs/cl-suite-v3.json'},
    '--markdown': CL_SUITE['--markdown'],
    '--seeds': {'type': int, 'nargs': '+', 'help': 'distinct seeds; default: 99 110 121 132 143'},
    '--nights': {'type': int, 'choices': (4, 8), 'default': 8, 'help': 'final reporting boundary; default: 8'},
}

CL_SUITE_V4_RUN: Arguments = {
    '--json': {'type': Path, 'required': True, 'help': 'new JSON shard path'},
    '--markdown': CL_SUITE['--markdown'],
    '--seeds': {'type': int, 'nargs': '+', 'required': True, 'help': 'distinct seeds for this shard'},
    '--nights': CL_SUITE_V3['--nights'],
    '--freeze': {'help': 'full freeze commit SHA for a held-out shard'},
}

CL_SUITE_V4_MERGE: Arguments = {
    'shards': {'type': Path, 'nargs': '+', 'help': 'seed shard JSON files'},
    '--json': {'type': Path, 'required': True, 'help': 'merged JSON report path'},
    '--markdown': CL_SUITE['--markdown'],
}

CL_MODEL: Arguments = {
    '--checkpoint': {'help': 'warm-start from a strict checkpoint; uses its byte or BPE tokenizer'},
    '--config': {'help': 'model JSON for a fresh byte model; defaults to the bundled model settings'},
}

GENERATE: Arguments = {
    'checkpoint': {
        'help': 'strict checkpoint for frozen generation'
    },
    'output': {
        'help': 'raw-byte output file without the prompt'
    },

    'prompt': {
        'help': 'nonempty text encoded as UTF-8'
    },
    '--seed': {
        'type': int,
        'required': True,
        'help': 'sample seed'
    },

    '--steps': {
        'type': int,
        'default': 512,
        'help': 'maximum output steps; default: 512'
    },
    '--temperature': {
        'type': float,
        'default': -1.0,
        'help': 'finite nonnegative sampler temperature; effective minimum: 0.1; default: checkpoint value'
    }
}

INSPECT: Arguments = {
    'checkpoint': {
        'help': 'strict checkpoint to summarize'
    }
}

SWEEP: Arguments = {
    'grid': {
        'help': 'JSON object with nonempty arrays of model values or seed'
    },
    'output': {
        'help': 'sweep folder for run-NNNN and results.jsonl'
    },

    '--dev-data': {
        'default': 'data/dev/**',
        'help': 'quoted raw-file development glob'
    },
    '--config': {
        'default': 'model.json',
        'help': 'base model JSON; default: model.json in current folder'
    }
}

# commands

COMMANDS: list[Command] = [
    Command('init', 'write default model settings', (INIT, )),
    Command('tokenizer-convert', 'convert external byte BPE merges', (TOKENIZER_CONVERT, )),
    Command('train', 'train a model on byte files', (TRAIN, ), (TRAIN_SETTINGS, )),
    Command('evaluate', 'score next-token predictions', (EVAL, )),
    Command('benchmark', 'run byte and CoLA benchmarks', (BENCHMARK, ), (BENCHMARK_SEEDS, )),
    Command('cl-benchmark', 'run continual-learning baselines', (CL_BENCHMARK, ), (BENCHMARK_SEEDS, CL_MODEL)),
    Command('cl-suite', 'run the matched multi-seed continual-learning matrix', (CL_SUITE, )),
    Command('cl-suite-v3', 'run the step- and epoch-matched multi-night revision matrix', (CL_SUITE_V3, )),
    Command('cl-suite-v4', 'run or merge multi-night continual-learning seed shards'),
    Command('generate', 'generate bytes until stop or byte limit', (GENERATE, )),
    Command('sweep', 'run a sequential model grid', (SWEEP, )),
    Command('inspect', 'show checkpoint state and run status', (INSPECT, )),
    Command('help', 'read the bundled command manual or one topic')
]
