"""Pinned exclusive artifact I/O for Wave 40."""

from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import secrets
import stat

from tmt.util.validation import ValidationError

ROOT = Path('/var/tmp/tmt-w40-i15-ppr-ood-gate-preservation')
LOCK = ROOT / 'held_out_w40.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
DEV = ROOT / 'dev.json'
_PATH_TYPE = type(Path())
_PATH_MAX = 4095
_MAX_NAME_BYTES = 255
_TMP_PREFIX = '.w40tmp.'
_TMP_HEX_CHARS = 16


def _byte_len(text, what):
    try:
        text.encode('utf-8', errors='strict')
        return len(os.fsencode(text))
    except UnicodeError as exc:
        raise ValidationError(f'{what} is not encodable as a filesystem path') from exc


def _check_raw_text(text, what):
    """Budget the raw string before Path() can collapse repeated separators."""
    total = _byte_len(text, what)
    if total > _PATH_MAX:
        raise ValidationError(f'{what} is {total} bytes, over PATH_MAX usable {_PATH_MAX}')


def _sibling_name():
    return _TMP_PREFIX + ('f' * _TMP_HEX_CHARS)


def _sibling_probe(path):
    return path.with_name(_sibling_name())


def _forms(path):
    raw = os.fspath(path)
    absolute = os.path.abspath(raw)
    forms = [(path, raw)]
    if absolute != raw:
        forms.append((Path(absolute), absolute))
    return forms


def _check_path_limits(path, what):
    try:
        forms = _forms(path)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValidationError(f'{what} is not a valid path') from exc
    for form, text in forms:
        total = _byte_len(text, what)
        if total > _PATH_MAX:
            raise ValidationError(f'{what} is {total} bytes, over PATH_MAX usable {_PATH_MAX}')
        for part in form.parts:
            if part in ('/', ''):
                continue
            if _byte_len(part, what) > _MAX_NAME_BYTES:
                raise ValidationError(f'{what} component exceeds {_MAX_NAME_BYTES} bytes')


def _require_absolute(raw):
    if type(raw) is not str or not raw.startswith('/') or raw.startswith('//'):
        raise ValidationError('expected one absolute path')
    parts = raw.split('/')[1:]
    if any(part in ('', '.', '..') for part in parts):
        raise ValidationError('invalid raw path component')
    return parts


def _lstat_scan(path, what):
    raw = os.fspath(path)
    parts = _require_absolute(raw)
    prefix = ''
    for part in parts:
        prefix += '/' + part
        try:
            os.lstat(prefix)
        except FileNotFoundError:
            continue
        except (OSError, ValueError, UnicodeError) as exc:
            raise ValidationError(f'{what} cannot be inspected at {prefix} ({exc.errno if isinstance(exc, OSError) else type(exc).__name__})') from exc


def _stat_walk(path, what):
    """Return the leaf lstat, or None when the leaf is missing. Never stop on ENOENT."""
    raw = os.fspath(path)
    parts = _require_absolute(raw)
    prefix = ''
    leaf = None
    for index, part in enumerate(parts):
        prefix += '/' + part
        try:
            info = os.lstat(prefix)
        except FileNotFoundError:
            leaf = None
            continue
        except (OSError, ValueError, UnicodeError) as exc:
            raise ValidationError(f'{what} cannot be inspected at {prefix}') from exc
        if stat.S_ISLNK(info.st_mode):
            raise ValidationError(f'{what} has symlink component {prefix}')
        if index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise ValidationError(f'{what} has non-directory component {prefix}')
        leaf = info if index == len(parts) - 1 else None
    return leaf


def _plain_out_path(out_path):
    if type(out_path) is _PATH_TYPE:
        plain = out_path
    elif type(out_path) is str:
        try:
            _check_raw_text(out_path, 'held_out out_path')
            plain = Path(os.fspath(out_path))
        except (TypeError, ValueError, UnicodeError) as exc:
            raise ValidationError('held_out out_path is not a valid path') from exc
    else:
        raise ValidationError(f'held_out out_path must be an exact str or plain Path, got {type(out_path).__name__}')
    try:
        _check_path_limits(plain, 'held_out out_path')
        _require_absolute(os.fspath(plain))
        _check_path_limits(_sibling_probe(plain), 'held_out out_path sibling temp')
        for _, text in _forms(plain):
            _check_path_limits(Path(text), 'held_out out_path')
            _check_path_limits(_sibling_probe(Path(text)), 'held_out out_path sibling temp')
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValidationError('held_out out_path is not a valid path') from exc
    return plain


def _under_root(path):
    if path != ROOT and ROOT not in path.parents:
        raise ValidationError('output must lie under the artifact root and outside reserved paths')


def _overlap(left, right):
    return left == right or left in right.parents or right in left.parents


def validated_out_path(value, *, reserved=(), allow=()):
    plain = _plain_out_path(value)
    _under_root(plain)
    try:
        forms = [Path(text) for _, text in _forms(plain)]
    except (OSError, ValueError, RuntimeError, UnicodeError) as exc:
        raise ValidationError('held_out out_path cannot be resolved') from exc
    for form in forms:
        _lstat_scan(form, 'held_out out_path')
        if _stat_walk(form, 'held_out out_path') is not None:
            raise ValidationError('output already exists')
        sibling = _sibling_probe(form)
        _lstat_scan(sibling, 'held_out out_path sibling temp')
        _stat_walk(sibling, 'held_out out_path sibling temp')
    blocked = tuple(item for item in (LOCK, JOURNAL, DEV, *reserved) if item not in allow)
    try:
        real_forms = forms + [Path(os.path.realpath(os.fspath(form))) for form in forms]
        blocked_forms = []
        for item in blocked:
            blocked_forms.append(item)
            blocked_forms.append(Path(os.path.realpath(os.fspath(item))))
    except (OSError, ValueError, RuntimeError, UnicodeError) as exc:
        raise ValidationError('held_out out_path cannot be resolved') from exc
    for form in real_forms:
        for item in blocked_forms:
            if _overlap(form, item):
                raise ValidationError('output must lie under the artifact root and outside reserved paths')
    return plain


def resolve_pinned_lock(value):
    if type(value) is not str and type(value) is not _PATH_TYPE:
        raise ValidationError('path must be a plain string or Path')
    try:
        raw = os.fspath(value)
        _check_raw_text(raw, 'held-out lock path')
        _check_path_limits(Path(raw), 'held-out lock path')
        _require_absolute(raw)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValidationError('held-out lock path is not a valid path') from exc
    requested = Path(raw) if type(value) is not _PATH_TYPE else value
    canonical = LOCK
    if os.path.normpath(os.path.abspath(os.fspath(requested))) != os.path.normpath(os.path.abspath(os.fspath(canonical))):
        raise ValidationError(f'lock must be pinned to {LOCK}')
    try:
        if Path(os.path.realpath(raw)) != Path(os.path.realpath(os.fspath(canonical))):
            raise ValidationError(f'lock must be pinned to {LOCK}')
    except (OSError, RuntimeError, ValueError, UnicodeError) as exc:
        raise ValidationError('held-out lock path cannot be resolved') from exc
    _lstat_scan(requested, 'held-out lock path')
    if _stat_walk(requested, 'held-out lock path') is not None:
        raise ValidationError('held-out lock already exists')
    return canonical if type(value) is not _PATH_TYPE else value


@contextmanager
def directory_fd(directory, *, create=False):
    if directory != ROOT and ROOT not in directory.parents:
        raise ValidationError('artifact directory must lie under the artifact root')
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, 'O_NOFOLLOW', 0)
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
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    with directory_fd(path.parent, create=True) as parent:
        fd = os.open(path.name, flags, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, 'wb') as handle:
                fd = None
                yield handle
            os.fsync(parent)
        finally:
            if fd is not None:
                os.close(fd)


def publish_json(path, payload):
    if type(path) is not _PATH_TYPE:
        raise ValidationError('publisher requires the single validated Path')
    data = encode_json(payload)
    with directory_fd(path.parent, create=True) as parent:
        temp = _TMP_PREFIX + secrets.token_hex(_TMP_HEX_CHARS // 2)
        if _byte_len(temp, 'temp name') != len(_TMP_PREFIX) + _TMP_HEX_CHARS:
            raise ValidationError('temp basename is not the fixed 24-byte width')
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(temp, flags, 0o600, dir_fd=parent)
        linked = False
        try:
            with os.fdopen(fd, 'wb') as handle:
                fd = None
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temp, path.name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                linked = True
            except FileExistsError as exc:
                raise ValidationError('output already exists') from exc
            os.fsync(parent)
        finally:
            if fd is not None:
                os.close(fd)
            if not linked:
                try:
                    os.unlink(temp, dir_fd=parent)
                except FileNotFoundError:
                    pass
            else:
                os.unlink(temp, dir_fd=parent)
                os.fsync(parent)


def _no_duplicates(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValidationError('duplicate JSON field')
    return result


def _invalid_constant(value):
    raise ValidationError(f'invalid JSON number {value}')


def read_journal(value):
    if type(value) is not str and type(value) is not _PATH_TYPE:
        raise ValidationError('path must be a plain string or Path')
    raw = os.fspath(value)
    try:
        _check_path_limits(Path(raw), 'journal path')
        _require_absolute(raw)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValidationError('journal path is not a valid path') from exc
    path = Path(raw)
    if ROOT not in path.parents or _overlap(path, LOCK):
        raise ValidationError('journal must lie under the artifact root')
    _lstat_scan(path, 'journal path')
    _stat_walk(path, 'journal path')
    with directory_fd(path.parent) as parent:
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        fd = os.open(path.name, flags, dir_fd=parent)
        with os.fdopen(fd, 'rb') as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 2_000_000:
                raise ValidationError('journal must be a regular file within the size limit')
            data = handle.read(2_000_001)
    if not data.endswith(b'\n') or len(data) > 2_000_000:
        raise ValidationError('journal must contain complete LF-terminated records')
    try:
        records = [json.loads(line, object_pairs_hook=_no_duplicates, parse_constant=_invalid_constant)
                   for line in data.split(b'\n')[:-1]]
    except (ValueError, RecursionError) as exc:
        raise ValidationError('malformed journal JSON') from exc
    return path, records
