from __future__ import annotations

import os
import shutil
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
    assert 'benchmark' in res.stdout


def test_run_sweep_linux_rejects_invalid_seed_and_unknown_flag() -> None:
    bash = _require_bash()
    bad_seed = subprocess.run(
        [bash, str(SWEEP_SCRIPT), '--dry-run', '--seeds', 'not_an_int'],
        capture_output=True,
        text=True,
    )
    assert bad_seed.returncode != 0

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
