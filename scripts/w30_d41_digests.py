"""Compute LF-normalized git-blob SHA-256 digests and file SHA-256 digests."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path


def git_blob_sha256(commit: str, path: str) -> str:
    raw = subprocess.check_output(['git', 'show', f'{commit}:{path}'])
    if b'\r\n' in raw:
        raise ValueError(f'{commit}:{path} contains CRLF bytes')
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        raise SystemExit('Usage: python scripts/w30_d41_digests.py <commit|--file> <path> [<path> ...]')
    commit, paths = args[0], args[1:]
    for path in paths:
        if commit == '--file':
            print(f'{file_sha256(Path(path))}  {path}')
        else:
            print(f'{git_blob_sha256(commit, path)}  {path}')


if __name__ == '__main__':
    main()
