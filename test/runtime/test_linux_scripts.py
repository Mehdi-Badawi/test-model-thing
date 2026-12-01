from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SCRIPT = REPO_ROOT / 'scripts' / 'install_linux.sh'
SWEEP_SCRIPT = REPO_ROOT / 'scripts' / 'run_sweep_linux.sh'
SCRIPTS = (INSTALL_SCRIPT, SWEEP_SCRIPT)


def _require_bash() -> str:
    bash = shutil.which('bash')
    if bash is None or os.name == 'nt':
        pytest.skip('POSIX bash is required for Linux shell script checks')
    return bash


@pytest.mark.parametrize('script', SCRIPTS, ids=lambda p: p.name)
def test_linux_script_lf_line_endings(script: Path) -> None:
    assert script.is_file()
    raw = script.read_bytes()
    assert b'\r\n' not in raw, f'{script.name} must use LF line endings, not CRLF'


@pytest.mark.parametrize('script', SCRIPTS, ids=lambda p: p.name)
def test_linux_script_bash_syntax(script: Path) -> None:
    bash = _require_bash()
    res = subprocess.run([bash, '-n', str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize('script', SCRIPTS, ids=lambda p: p.name)
def test_linux_script_help_exits_zero(script: Path) -> None:
    bash = _require_bash()
    res = subprocess.run([bash, str(script), '--help'], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert 'Usage:' in res.stdout


def test_run_sweep_linux_dry_run_multi_seed(tmp_path: Path) -> None:
    bash = _require_bash()
    out_dir = tmp_path / 'sweep_out'
    res = subprocess.run(
        [
            bash,
            str(SWEEP_SCRIPT),
            '--dry-run',
            '--grid', str(tmp_path / 'grid.json'),
            '--config', str(tmp_path / 'model.json'),
            '--output', str(out_dir),
            '--seeds', '10,20',
            '--name', 'custom',
            '--benchmark',
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert not out_dir.exists()
    assert 'seed-10' in res.stdout
    assert 'seed-20' in res.stdout
    assert '--seed 10' in res.stdout
    assert '--seed 20' in res.stdout
    assert 'custom_0001/custom_0001.safetensors' in res.stdout
    assert 'benchmark' in res.stdout


def test_run_sweep_linux_benchmark_discovers_sweep_layout_checkpoints(tmp_path: Path) -> None:
    bash = _require_bash()
    grid = tmp_path / 'grid.json'
    config = tmp_path / 'model.json'
    grid.write_text('{"dim": [4]}', encoding='utf-8')
    config.write_text('{}', encoding='utf-8')

    out_dir = tmp_path / 'sweep_out'
    venv_dir = tmp_path / 'mock_venv'
    bin_dir = venv_dir / 'bin'
    bin_dir.mkdir(parents=True)

    log_file = tmp_path / 'tmt_calls.log'
    mock_tmt = bin_dir / 'tmt'
    mock_tmt.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        f'printf "%s\\n" "$*" >> "{log_file}"\n'
        'if [[ "$1" == "sweep" ]]; then\n'
        '  out="$3"\n'
        '  mkdir -p "${out}/model_0001"\n'
        '  : > "${out}/model_0001/model_0001.safetensors"\n'
        'fi\n',
        encoding='utf-8',
    )
    mock_tmt.chmod(mock_tmt.stat().st_mode | stat.S_IXUSR)

    res = subprocess.run(
        [
            bash,
            str(SWEEP_SCRIPT),
            '--venv', str(venv_dir),
            '--grid', str(grid),
            '--config', str(config),
            '--output', str(out_dir),
            '--seeds', '7',
            '--benchmark',
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    calls = log_file.read_text(encoding='utf-8').splitlines()
    assert len(calls) == 2
    assert calls[0].startswith(f'sweep {grid} {out_dir / "seed-7"}')
    expected_ckpt = out_dir / 'seed-7' / 'model_0001' / 'model_0001.safetensors'
    expected_bench = out_dir / 'seed-7' / 'model_0001' / 'benchmark.json'
    assert calls[1] == f'benchmark {expected_ckpt} {expected_bench} --seed 7'


def test_run_sweep_linux_honors_existing_cuda_home(tmp_path: Path) -> None:
    bash = _require_bash()
    grid = tmp_path / 'grid.json'
    config = tmp_path / 'model.json'
    grid.write_text('{}', encoding='utf-8')
    config.write_text('{}', encoding='utf-8')

    venv_dir = tmp_path / 'mock_venv'
    (venv_dir / 'bin').mkdir(parents=True)
    (venv_dir / 'cuda_home' / 'include').mkdir(parents=True)
    (venv_dir / 'cuda_home' / 'include' / 'cuda_runtime.h').write_text('', encoding='utf-8')

    cuda_file = tmp_path / 'seen_cuda_home.txt'
    mock_tmt = venv_dir / 'bin' / 'tmt'
    mock_tmt.write_text(
        '#!/usr/bin/env bash\n'
        f'printf "%s" "${{CUDA_HOME:-}}" > "{cuda_file}"\n',
        encoding='utf-8',
    )
    mock_tmt.chmod(mock_tmt.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env['CUDA_HOME'] = '/opt/system-cuda'
    res = subprocess.run(
        [
            bash,
            str(SWEEP_SCRIPT),
            '--venv', str(venv_dir),
            '--grid', str(grid),
            '--config', str(config),
            '--output', str(tmp_path / 'out'),
            '--seeds', '1',
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stderr
    assert cuda_file.read_text(encoding='utf-8') == '/opt/system-cuda'


@pytest.mark.parametrize(
    'bad_seed',
    ['not_an_int', '-1', '10,-5', '18446744073709551616'],
)
def test_run_sweep_linux_rejects_invalid_and_negative_seeds(bad_seed: str) -> None:
    bash = _require_bash()
    res = subprocess.run(
        [bash, str(SWEEP_SCRIPT), '--dry-run', '--seeds', bad_seed],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0


def test_run_sweep_linux_accepts_boundary_seeds() -> None:
    bash = _require_bash()
    res = subprocess.run(
        [bash, str(SWEEP_SCRIPT), '--dry-run', '--seeds', '0,18446744073709551615'],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    'flag',
    ['--grid', '--config', '--output', '--seeds', '--name', '--venv', '--cola-data'],
)
def test_run_sweep_linux_rejects_missing_option_argument(flag: str) -> None:
    bash = _require_bash()
    res = subprocess.run(
        [bash, str(SWEEP_SCRIPT), flag],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert 'requires an argument' in res.stderr


def test_run_sweep_linux_rejects_unknown_flag() -> None:
    bash = _require_bash()
    bad_flag = subprocess.run(
        [bash, str(SWEEP_SCRIPT), '--definitely-unknown-flag'],
        capture_output=True,
        text=True,
    )
    assert bad_flag.returncode != 0


def test_cli_packaging_includes_commands_md() -> None:
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    pkg_data = pyproject['tool']['setuptools']['package-data']
    assert 'commands.md' in pkg_data['tmt']

    commands_md = files('tmt').joinpath('commands.md')
    assert commands_md.is_file()
    text = commands_md.read_text(encoding='utf-8')
    assert '# TMT command manual' in text
