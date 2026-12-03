"""Pinned, exclusive artifact I/O for Wave 38b."""

from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import secrets
import stat

from tmt.util.validation import ValidationError

ROOT = Path('/var/tmp/tmt-w38b-i15-d52-kg-2hop-clean')
LOCK = ROOT / 'held_out_w38b.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
DEV = ROOT / 'dev.json'
_PATH_TYPE = type(ROOT)


def _checked_path(value):
    if type(value) is not str and type(value) is not _PATH_TYPE:
        raise ValidationError('path must be a plain string or Path')
    raw = os.fspath(value)
    if not raw.startswith('/') or raw.startswith('//') or raw.split('/')[-1] in ('', '.'):
        raise ValidationError('expected an absolute path with a nonempty basename')
    parts = [part for part in raw.split('/') if part]
    try:
        invalid = '..' in parts or any('\0' in part or len(os.fsencode(part)) > 255 for part in parts)
    except UnicodeError as exc:
        raise ValidationError('invalid raw path encoding') from exc
    if invalid:
        raise ValidationError('invalid raw path component')
    prefix = ''
    for i, part in enumerate(parts):
        prefix += '/' + part
        try:
            info = os.lstat(prefix)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                info = None
                continue
            raise ValidationError(f'unusable path component {prefix}: {exc.strerror}') from exc
        if stat.S_ISLNK(info.st_mode):
            raise ValidationError(f'symlink component {prefix}')
        if i < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise ValidationError(f'non-directory path component {prefix}')
    return Path(raw), raw, info


def resolve_pinned_lock(value):
    path, raw, info = _checked_path(value)
    if raw != str(LOCK):
        raise ValidationError(f'lock must be pinned to {LOCK}')
    if info is not None:
        raise ValidationError('held-out lock already exists')
    return path


def _overlap(a, b):
    return a == b or a in b.parents or b in a.parents


def reject_unsafe_out_path(value, *, reserved=None):
    path, _, info = _checked_path(value)
    blocked = (LOCK, JOURNAL, DEV) if reserved is None else (*reserved, LOCK, JOURNAL, DEV)
    if ROOT not in path.parents or any(_overlap(path, item) for item in blocked):
        raise ValidationError('output must lie under the artifact root and outside reserved paths')
    if info is not None:
        raise ValidationError('output already exists')
    return path


@contextmanager
def directory_fd(directory, *, create=False):
    """Traverse without following symlinks, including if a path changes after validation."""
    if directory != ROOT and ROOT not in directory.parents:
        raise ValidationError('artifact directory must lie under the artifact root')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open('/', flags)
    try:
        for index, component in enumerate(directory.parts[1:], 1):
            try:
                child = os.open(component, flags, dir_fd=parent)
            except FileNotFoundError:
                if not create or index < len(ROOT.parts) - 1:
                    raise
                try:
                    os.mkdir(component, mode=0o700, dir_fd=parent)
                except FileExistsError:
                    pass
                child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent
    finally:
        os.close(parent)


def encode_json(payload):
    return (json.dumps(payload, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')


def write_record(handle, item):
    handle.write(encode_json(item))
    handle.flush()
    os.fsync(handle.fileno())


@contextmanager
def exclusive_file(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with directory_fd(path.parent, create=True) as parent:
        fd = os.open(path.name, flags, 0o600, dir_fd=parent)
        with os.fdopen(fd, 'wb') as handle:
            yield handle


def publish_json(path, payload):
    data = encode_json(payload)
    with directory_fd(path.parent, create=True) as parent:
        temp = f'.w38b-{secrets.token_hex(8)}.tmp'
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(temp, flags, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, 'wb') as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temp, path.name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        finally:
            os.unlink(temp, dir_fd=parent)


def _no_duplicates(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValidationError('duplicate JSON field')
    return result


def _invalid_constant(value):
    raise ValidationError(f'invalid JSON number {value}')


def read_journal(value):
    path, _, _ = _checked_path(value)
    if ROOT not in path.parents or _overlap(path, LOCK):
        raise ValidationError('journal must lie under the artifact root')
    with directory_fd(path.parent) as parent:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path.name, flags, dir_fd=parent)
        with os.fdopen(fd, 'rb') as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 1_000_000:
                raise ValidationError('journal must be a regular file within the size limit')
            data = handle.read(1_000_001)
    if not data.endswith(b'\n') or len(data) > 1_000_000:
        raise ValidationError('journal must contain complete LF-terminated records')
    try:
        records = [json.loads(line, object_pairs_hook=_no_duplicates, parse_constant=_invalid_constant)
                   for line in data.split(b'\n')[:-1]]
    except (ValueError, RecursionError) as exc:
        raise ValidationError('malformed journal JSON') from exc
    return path, records
