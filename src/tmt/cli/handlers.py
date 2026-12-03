from __future__ import annotations

import tmt.runtime.runtime as runtime
import tmt.runtime.checkpoint as checkpoint
import tmt.model.tokenizers as tokenizers
import tmt.cli.commands as commands
import tmt.util.validation as validation

import argparse
import glob
import json
import math
import sys
from pathlib import Path

def __getattr__(name: str):
    if name == 'benchmark':
        from tmt.runtime import benchmark
        return benchmark
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

# handlers

def _finite_report(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_report(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_report(item) for item in value]
    return value


def handle_distraction_benchmark(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    from tmt.runtime import distraction_benchmark

    settings = {
        key: getattr(args, key)
        for key in ('seeds', 'focus_epochs', 'warmup_epochs', 'arms', 'matched_syntax', 'adversarial', 'budgets')
        if getattr(args, key) is not None
    }
    if args.output is not None:
        validation.file_parent(args.output)
        if Path(args.output).exists():
            raise FileExistsError(f'output file already exists: {args.output}')
    result = distraction_benchmark.run_benchmark(
        **settings, progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    report = json.dumps(_finite_report(result), indent=4, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        with open(args.output, 'x', encoding='utf-8') as output:
            output.write(report + '\n')

def handle_init(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    updates, max_bytes, log_interval, save_interval, eval_interval, sample_interval, sample_prompt, sample_seed, sample_length = commands.fetch_defaults(
        commands.TRAIN_BASE,
        (
            '--updates', '--max-bytes',
            '--log-interval', '--save-interval', '--eval-interval', '--sample-interval',
            '--sample-prompt', '--sample-seed', '--sample-length'
        )
    )

    example_run = runtime.run_manifest(
        checkpoint.DEFAULT_CONFIG,
        checkpoint.DummyByteFiles('data/train/**'), checkpoint.DummyByteFiles('data/eval/**'),
        11,

        updates, False, (log_interval, save_interval, eval_interval, sample_interval),
        (sample_prompt, sample_seed, sample_length), max_bytes,
        0, 0, 0, None, None, 'example', None, None
    )

    config = checkpoint.group_config(checkpoint.DEFAULT_CONFIG)

    templates = (
        {args.output: config}
        if args.output is not None
        else {
            'model.json': config,
            'grid.json': checkpoint.DEFAULT_GRID,
            'run.example.json': example_run
        }
    )

    for dest, value in templates.items():
        dest = Path(dest)
        dest.parent.mkdir(parents = True, exist_ok = True)

        checkpoint.write_json(dest, value, exclusive = True)

    if args.output is None:
        for directory in ('data/train', 'data/eval', 'data/dev', 'runs'):
            Path(directory).mkdir(parents = True, exist_ok = True)

def handle_tokenizer_convert(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    match args.format:
        case 'huggingface': merges = tokenizers.BPEConverter.huggingface(checkpoint.read_json(args.input))
        case 'tiktoken': merges = tokenizers.BPEConverter.tiktoken(Path(args.input).read_text(encoding = 'utf-8'))

    if not merges: parser.error(f'{args.input} gave no merges, is the tokenizer file empty or invalid?')

    _ = tokenizers.BPE(merges)
    checkpoint.write_json(args.output, {'merges': merges}, exclusive = True)

def handle_train(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    # arg conflicts

    if args.checkpoint is not None and args.run is not None:
        parser.error('checkpoint and --run cannot be used together')

    if args.resume and args.checkpoint is None:
        parser.error('--resume requires an explicit checkpoint and forbids --run')

    if args.resume and args.bpe is not None:
        parser.error('--bpe cannot be used with --resume')

    # validation

    if args.run is not None: validation.file_name(args.run)
    validation.require(glob.glob(args.data, recursive = True), f'no files matched {args.data!r}')

    validation.positive(args.max_bytes, 'max bytes')

    # config loading

    config = merges = None
    if not args.resume:
        config = checkpoint.load_config(args.config or 'model.json')

        if args.bpe is not None:
            bpe = checkpoint.read_json(args.bpe)

            if not bpe.get('merges', []):
                parser.error(f'{args.bpe} gave no merges, is the tokenizer file empty or invalid?')

            merges = bpe['merges'] 
            tokenizers.BPE(merges)

    # folder handling

    new = args.checkpoint is None

    if new:
        name = args.run or checkpoint.stamp('file')
        folder = Path('runs') / name
        checkpoint_path = folder / (args.name + '.safetensors')
    else:
        checkpoint_path = args.checkpoint

    validation.require(args.resume or not Path(checkpoint_path).exists(), f'checkpoint {checkpoint_path} exists; use --resume, or remove it')

    # run

    window = {name: size for name, size in (
        ('batch_size', args.batch_size), ('seq_len', args.seq_len)
    ) if size is not None}
    runtime.TrainingRun(
        checkpoint_path, args.data, args.eval_data, config, merges,
        args.seed, args.updates,
        
        (args.log_interval, args.save_interval, args.eval_interval, args.sample_interval),
        (args.sample_prompt, args.sample_seed, args.sample_length),

        args.resume, args.max_bytes, new,
        **window
    ).run()

def handle_evaluate(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    from tmt.runtime.benchmark import bpb_score

    validation.positive(args.max_bytes, 'max bytes')

    checkpoint.write_json(args.output, bpb_score(
        checkpoint.load(args.checkpoint)[0],
        list(checkpoint.ByteFiles.load(args.data, args.max_bytes)),
        args.windows
    ))

def handle_benchmark(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    from tmt.runtime.benchmark import benchmark

    validation.seed(args.seed)
    checkpoint.write_json(args.output, benchmark(
        checkpoint.load(args.checkpoint)[0],
        args.cola_data, args.seed,
        args.epochs, args.split
    ))

def handle_generate(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    validation.seed(args.seed)
    validation.file_parent(args.output)

    generated = runtime.generate(
        checkpoint.load(args.checkpoint)[0],
        args.prompt, args.steps, args.seed, args.temperature
    )

    with open(args.output, 'wb') as file:
        file.write(generated)

def handle_sweep(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    validation.positive(args.max_bytes, 'max bytes')

    parallel = {} if args.workers == 1 else {'workers': args.workers}
    runtime.sweep(
        args.data, args.eval_data, args.dev_data, args.grid, args.config, args.output,
        args.name, args.seed, args.updates,
        
        (args.log_interval, args.save_interval, args.eval_interval, args.sample_interval),
        (args.sample_prompt, args.sample_seed, args.sample_length), args.max_bytes,
        **parallel
    )

def handle_inspect(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    summary = runtime.inspect(args.checkpoint)
    print(json.dumps(summary))
