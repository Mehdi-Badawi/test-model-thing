from __future__ import annotations

import tmt.runtime.runtime as runtime
import tmt.runtime.checkpoint as checkpoint
import tmt.runtime.benchmark as benchmark
from tmt.runtime.cl_benchmark import cl_benchmark
import tmt.model.tokenizers as tokenizers
import tmt.cli.commands as commands
import tmt.util.validation as validation

import argparse
import glob
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

# handlers

def handle_init(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    max_bytes, log_interval, save_interval, eval_interval, sample_interval, sample_prompt, sample_seed, sample_length = commands.fetch_defaults(
        commands.TRAIN_BASE,
        (
            '--max-bytes',
            '--log-interval', '--save-interval', '--eval-interval', '--sample-interval',
            '--sample-prompt', '--sample-seed', '--sample-length'
        )
    )

    example_run = runtime.run_manifest(
        checkpoint.DEFAULT_CONFIG,
        checkpoint.DummyByteFiles('data/train/**'), checkpoint.DummyByteFiles('data/eval/**'),
        11,

        commands.DEFAULT_UPDATES, False, (log_interval, save_interval, eval_interval, sample_interval),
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

def training_updates(args: argparse.Namespace) -> int | None:
    if args.updates is None and args.wall_clock_seconds is None: return commands.DEFAULT_UPDATES
    return args.updates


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

    runtime.TrainingRun(
        checkpoint_path, args.data, args.eval_data, config, merges,
        args.seed, training_updates(args),
        
        (args.log_interval, args.save_interval, args.eval_interval, args.sample_interval),
        (args.sample_prompt, args.sample_seed, args.sample_length),

        args.resume, args.max_bytes, new,
        batch_size = args.batch_size, seq_len = args.seq_len, wall_clock_seconds = args.wall_clock_seconds,
    ).run()

def handle_evaluate(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    validation.positive(args.max_bytes, 'max bytes')

    checkpoint.write_json(args.output, benchmark.bpb_score(
        checkpoint.load(args.checkpoint)[0],
        list(checkpoint.ByteFiles.load(args.data, args.max_bytes)),
        args.windows
    ))

def handle_benchmark(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    benchmark.validate_seeds(args.seed, args.seeds)
    checkpoint.write_json(args.output, benchmark.benchmark(
        checkpoint.load(args.checkpoint)[0],
        args.cola_data, args.seed,
        args.epochs, args.split, seeds = args.seeds,
    ))

def handle_cl_benchmark(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    benchmark.validate_seeds(args.seed, args.seeds)
    model = checkpoint.load(args.checkpoint)[0] if args.checkpoint else None
    config = checkpoint.load_config(args.config) if args.config else None
    checkpoint.write_json(args.output, cl_benchmark(
        model, seed = args.seed, seeds = args.seeds, config = config,
        warmup_updates = args.warmup_updates, updates = args.updates,
        wall_clock_seconds = args.wall_clock_seconds, rank = args.rank,
    ))


def suite_output_paths(args: argparse.Namespace, parser: argparse.ArgumentParser, default: Path | None) -> None:
    if args.markdown is not None and args.markdown.resolve() == args.json.resolve():
        parser.error('--json and --markdown require distinct paths')
    if args.json == default:
        args.json.parent.mkdir(exist_ok=True)
    validation.file_parent(args.json)
    if args.markdown is not None:
        validation.file_parent(args.markdown)


def atomic_report(path: Path, contents: str) -> None:
    stream = NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(contents.encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_suite_reports(args: argparse.Namespace, output: str, table: str) -> None:
    atomic_report(args.json, output)
    if args.markdown is not None:
        atomic_report(args.markdown, table)
    print(table, end='')


def suite_progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def handle_cl_suite(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from tmt.runtime import cl_suite

    suite_output_paths(args, parser, commands.CL_SUITE['--json']['default'])
    report = cl_suite.run(
        seeds=cl_suite.SEEDS if args.seeds is None else args.seeds,
        warmup_updates=cl_suite.WARMUP_UPDATES if args.warmup_updates is None else args.warmup_updates,
        shift_updates=cl_suite.SHIFT_UPDATES if args.shift_updates is None else args.shift_updates,
        progress=suite_progress,
    )
    write_suite_reports(args, cl_suite.json_report(report), cl_suite.markdown(report))


def handle_cl_suite_v3(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from tmt.runtime import cl_suite, cl_suite_v3

    suite_output_paths(args, parser, commands.CL_SUITE_V3['--json']['default'])
    report = cl_suite_v3.run(
        seeds=cl_suite_v3.SEEDS if args.seeds is None else args.seeds, nights=args.nights, progress=suite_progress,
    )
    write_suite_reports(args, cl_suite.json_report(report), cl_suite_v3.markdown(report))


def handle_cl_suite_v4(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from tmt.runtime import cl_suite, cl_suite_v4

    suite_output_paths(args, parser, None)
    outputs = {path.resolve() for path in (args.json, args.markdown) if path is not None}
    if args.phase == 'merge':
        validation.require(outputs.isdisjoint(path.resolve() for path in args.shards),
                           'merge outputs must be distinct from input shards')
        report = cl_suite_v4.merge(args.shards)
    else:
        validation.require(not any(path.exists() for path in outputs), 'shard outputs already exist')
        report = cl_suite_v4.run(args.seeds, args.nights, freeze=args.freeze, progress=suite_progress)
    write_suite_reports(args, cl_suite.json_report(report), cl_suite_v4.markdown(report))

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

    runtime.sweep(
        args.data, args.eval_data, args.dev_data, args.grid, args.config, args.output,
        args.name, args.seed, training_updates(args),
        
        (args.log_interval, args.save_interval, args.eval_interval, args.sample_interval),
        (args.sample_prompt, args.sample_seed, args.sample_length), args.max_bytes,
        wall_clock_seconds = args.wall_clock_seconds,
    )

def handle_inspect(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    summary = runtime.inspect(args.checkpoint)
    print(json.dumps(summary))
