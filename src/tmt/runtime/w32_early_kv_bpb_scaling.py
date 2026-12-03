"""Wave 32 Partner (`D#51 x D#52`): Closing the Prose BPB Penalty in Zero-Cross-Stage-Gradient
`early_stage_kv` `K = 4` Async Pipelines (`n = 8, df = 7`).

Follow-up to Wave 31 (`4fc2db84`), which proved that moving `SalienceKVSWABlock` to Stage 0
(`early_stage_kv::local_ce_k4_1124_tau1`) shatters Wave 30's decoupling collapse
(`82.50 +- 23.86%` beyond-window recall, `+54.17 pp` vs rear, `p_holm = 0.03571`) with exact `0.0`
cross-stage gradients, but incurred a significant prose BPB penalty (`1.177 +- 0.169` vs `0.700`
E2E, `+0.4776`, `p_holm = 0.04646`).

Wave 32 tests strictly zero-cross-stage-gradient (`0.0` on `100%` of training steps) prose-BPB
stabilization mechanisms on 8-layer `K = 4` (`tau = 1`) pipelines at matched parameter budget
(`1.10% <= 2.00%` spread vs `tmt0x7+swa`):
1. `pair_k4_2114_tau1`: Partition `[2, 1, 1, 4]` pairing `[salience_kv, tmt0]` inside Stage 0
   before the first stop-gradient boundary, at identical `301.5 KB` peak stage activation memory.
2. `pair_lnh0_k4_2114_tau1`: Partition `[2, 1, 1, 4]` paired with RMSNorm-scaled detached Stage-0
   rear residual forwarding (`x + alpha * RMSNorm(sg(h0))`, `alpha = 0.5`, exact `0.0` cross-stage
   gradients).
3. `pair_lnh0_k4_2123_tau1`: Balanced `[2, 1, 2, 3]` Stage-0 pairing `[salience_kv, tmt0]` plus
   RMSNorm-scaled detached Stage-0 rear residual forwarding, matching `[1, 1, 2, 4]`'s exact
   `301.5 KB` peak stage activation memory ceiling.

Explicit Trainer vs DAG Schedule Scope:
- Single-process CPU trainer lag emulation (`trainer_lag_impl = 'lagged_weight_recomputation'`):
  recomputes upstream stage activations on the current batch using `tau = 1`-lagged weights
  `theta_{t-1}`. Single-process CPU `train_tokens_per_sec` reflects this extra lagged forward pass
  and is NOT a multi-device throughput measurement.
- Analytic discrete-event DAG schedule (`sim_schedule_kind = 'analytic_discrete_event_dag'`):
  models a multi-device discrete-event DAG schedule with `tau = 1` cached boundary ring buffers
  (no recomputation). Deterministic analytic schedule models, never multi-GPU measurements.
- Analytic stage memory (`stage_mem_kind = 'analytic_full_inventory'`): deterministic `(B, T, D)`
  fp32 activation-tensor ceilings (vocab-wide logits `(B, T, V)` excluded consistently). Measured
  process memory (`peak_rss_mb`, `ru_maxrss`) is reported separately.

Builds strictly additively without modifying any frozen Wave 26-31 file.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import secrets
import stat
import time
from concurrent.futures import ProcessPoolExecutor
import dataclasses
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.optimizers as opt
from mlx.utils import tree_flatten

import tmt.runtime.d51_heavy_rear_k4_eager as d51_w29
import tmt.runtime.d51_k_scaling_hnet as d51_k
import tmt.runtime.d51_unequal_blocks_hnet as d51_w27
import tmt.runtime.i48_benchmark as i48
import tmt.runtime.w26_benchmark as w26_bench
import tmt.runtime.w29_kv_swa_benchmark as w29_kv
import tmt.runtime.w31_early_kv_pipeline as w31
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.hybrid import build_stack_model
from tmt.model.model import Model
from tmt.model.salience_kv import LOCAL_WINDOW, MAX_SLOTS, MODE_SALIENCE, SalienceKVSWABlock

# ---------------------------------------------------------------------------
# Seed Cohorts, Cohort Identity & Single-Attempt O_EXCL Lock
# ---------------------------------------------------------------------------

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (33401, 33412, 33423, 33434, 33445, 33456, 33467, 33478)
W31_HELDOUT_SEEDS: tuple[int, ...] = w31.HELDOUT_SEEDS
PRIOR_HELDOUT_SEEDS: frozenset[int] = w31.PRIOR_HELDOUT_SEEDS | frozenset(W31_HELDOUT_SEEDS)


def cohort_sha(seeds: Sequence[int]) -> str:
    """Deterministic 16-hex-char SHA-256 identity digest for an ordered seed cohort."""

    raw = ','.join(str(int(s)) for s in seeds).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:16]


HELDOUT_COHORT_SHA: str = cohort_sha(HELDOUT_SEEDS)
HELDOUT_ARTIFACT_DIR: Path = Path('/var/tmp/tmt-w32-d51-d52-early-kv-bpb')
DEFAULT_HELDOUT_LOCK: Path = HELDOUT_ARTIFACT_DIR / (
    f'held_out_w32_d51_d52_early_kv_bpb_scaling_{HELDOUT_COHORT_SHA}.lock'
)

SPANS: tuple[int, ...] = (16, 48, 80)
SWA_WINDOW: int = LOCAL_WINDOW
CHANCE: float = 0.25

# ---------------------------------------------------------------------------
# Backbones, Regimes & Focused 7-Cell Experimental Matrix
# ---------------------------------------------------------------------------

BACKBONE_SWA = 'tmt0x7+swa'
BACKBONE_EARLY_KV = 'early_stage_kv'

BACKBONE_STACKS: dict[str, tuple[str, ...]] = {
    BACKBONE_SWA: ('tmt0',) * 7 + ('swa',),
    BACKBONE_EARLY_KV: ('salience_kv',) + ('tmt0',) * 6 + ('swa',),
}
BACKBONE_ORDER: tuple[str, ...] = (BACKBONE_SWA, BACKBONE_EARLY_KV)

# regime -> (partition, objective, tau, rear_h0_norm, rear_h0_alpha)
REGIME_SPECS: dict[str, tuple[tuple[int, ...], str, int, bool, float]] = {
    'e2e_k1': ((8,), 'e2e', 0, False, 0.0),
    'local_ce_k4_1124_tau1': ((1, 1, 2, 4), 'local_ce', 1, False, 0.0),
    'pair_k4_2114_tau1': ((2, 1, 1, 4), 'local_ce', 1, False, 0.0),
    'pair_lnh0_k4_2114_tau1': ((2, 1, 1, 4), 'local_ce_lnh0_fwd', 1, True, 0.5),
    'pair_lnh0_k4_2123_tau1': ((2, 1, 2, 3), 'local_ce_lnh0_fwd', 1, True, 0.5),
}
REGIME_ORDER: tuple[str, ...] = tuple(REGIME_SPECS.keys())
DECOUPLED_REGIMES: tuple[str, ...] = tuple(
    r for r, spec in REGIME_SPECS.items() if spec[1] != 'e2e'
)

# Focused 7-cell matrix (56 held-out cell-seeds across n = 8, df = 7):
FOCUSED_CELL_PAIRS: tuple[tuple[str, str], ...] = (
    (BACKBONE_SWA, 'e2e_k1'),
    (BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
    (BACKBONE_EARLY_KV, 'e2e_k1'),
    (BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
    (BACKBONE_EARLY_KV, 'pair_k4_2114_tau1'),
    (BACKBONE_EARLY_KV, 'pair_lnh0_k4_2114_tau1'),
    (BACKBONE_EARLY_KV, 'pair_lnh0_k4_2123_tau1'),
)

HOLM_METRICS: tuple[str, ...] = (
    'recall_span16',
    'recall_span48',
    'recall_span80',
    'recall_beyond',
    'prose_bpb',
)

# Exact pre-registered Holm family sizes (per metric), enforced by unit tests & prereg.
EXPECTED_FAMILY_SIZES: dict[str, int] = {
    'family_a_bpb_stabilization': 5,
    'family_b_gap_to_e2e': 4,
    'family_c_vs_swa_baseline': 5,
}


@dataclass(frozen = True)
class W32Hyperparams:
    base_dim: int = 32
    spread: int = 96
    swa_window: int = SWA_WINDOW
    swa_heads: int = 2
    swa_head_dim: int = 8
    kv_slots: int = MAX_SLOTS
    kv_mode: int = MODE_SALIENCE
    max_param_spread: float = 0.02
    lr: float = 8e-3
    updates: int = 200
    batch_mult: int = 2
    train_span_min: int = 8
    train_span_max: int = 84
    curriculum_frac: float = 0.4
    train_queries: int = 4
    assoc_pairs: int = 4
    context_loss_weight: float = 0.05
    prose_train_sentences: int = 2
    grad_clip: float = 2.0
    eval_spans: tuple[int, ...] = SPANS
    eval_per_span: int = 96
    eval_prose_docs: int = 8
    eval_prose_sentences: int = 3
    rms_norm_eps: float = 1e-5


def cell_key(backbone: str, regime: str) -> str:
    return f'{backbone}::{regime}'


# ---------------------------------------------------------------------------
# Seed Split, Cohort-Pinned Single-Attempt O_EXCL Lock, and Atomic JSON Write
# ---------------------------------------------------------------------------


def verify_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    # Exact container type (rejects str/bytes/range and tuple/list SUBCLASSES whose __iter__/__len__
    # could differ between calls), then ONE immutable snapshot that every later check and the
    # returned value use.
    validation.require(
        (type(seeds) is tuple or type(seeds) is list),
        f'seeds must be an exact tuple/list of exact ints, got {type(seeds).__name__}',
    )
    checked = tuple(seeds)
    validation.require(len(checked) > 0, 'seeds must be non-empty')
    # Exact-int check BEFORE any int() coercion (rejects 33401.0, 33401.5, "33401", True).
    validation.require(
        all(type(s) is int for s in checked),
        f'seeds must all be exact int (no float/str/bool coercion), got {[type(s).__name__ for s in checked]}',
    )

    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')
    dev_set = set(DEV_SEEDS)
    held_set = set(HELDOUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')
    validation.require(PRIOR_HELDOUT_SEEDS.isdisjoint(held_set), 'W32 held-out seeds overlap a prior wave')

    if mode == 'dev':
        overlap = sorted(set(checked) & (held_set | PRIOR_HELDOUT_SEEDS))
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(
            checked == HELDOUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {HELDOUT_SEEDS}, got {checked}',
        )
        validation.require(
            cohort_sha(checked) == HELDOUT_COHORT_SHA,
            f'held-out cohort_sha mismatch: {cohort_sha(checked)} != {HELDOUT_COHORT_SHA}',
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked


def acquire_heldout_lock(
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    *,
    seeds: Sequence[int] = HELDOUT_SEEDS,
    enforce_canonical_name: bool = True,
) -> Path:
    """Create an exclusive `O_CREAT | O_EXCL` lock file pinned to `cohort_sha`."""

    lock_path = Path(lock_path)
    c_sha = cohort_sha(seeds)
    validation.require(
        c_sha == HELDOUT_COHORT_SHA,
        f'lock cohort_sha mismatch: {c_sha} != {HELDOUT_COHORT_SHA}',
    )
    if enforce_canonical_name:
        validation.require(
            HELDOUT_COHORT_SHA in lock_path.name,
            f'held-out lock filename {lock_path.name!r} must include cohort_sha {HELDOUT_COHORT_SHA!r}',
        )

    lock_path.parent.mkdir(parents = True, exist_ok = True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise validation.ValidationError(
            f'single-attempt held-out lock already exists at {lock_path}'
        ) from exc
    with os.fdopen(fd, 'w', encoding = 'utf-8') as handle:
        json.dump(
            {
                'benchmark': 'w32_d51_d52_early_kv_bpb_scaling',
                'pid': os.getpid(),
                'seeds': [int(s) for s in seeds],
                'cohort_sha': c_sha,
                'created_unix': time.time(),
            },
            handle,
        )
        handle.write('\n')
    return lock_path


def _reject_symlink_components(path: Path, what: str) -> None:
    """Raise `ValidationError` if any prefix/component of the absolute `path` is a symlink.

    Uses `os.lstat` (never follows links). ONLY `ENOENT` counts as a missing component (nothing to
    inspect below it); any other `OSError` (`ENOTDIR` non-directory ancestor, `ELOOP`, ...) is rejected.
    """

    for prefix in (*reversed(path.parents), path):
        try:
            st = os.lstat(str(prefix))
        except FileNotFoundError:
            continue  # a missing prefix never stops the scan: later prefixes can still fail (ELOOP, ...)
        except (OSError, ValueError) as exc:
            raise validation.ValidationError(
                f'{what} {path} cannot be inspected ({type(exc).__name__}: {exc})'
            ) from exc
        if stat.S_ISLNK(st.st_mode) or os.path.islink(str(prefix)):
            raise validation.ValidationError(f'{what} {path} has symlink component {prefix}')


def resolve_pinned_lock(lock: Path | str) -> Path:
    """Return the canonical held-out lock path, or raise if `lock` does not resolve to it.

    Rejects any `..` part and any symlink component (`os.lstat`) up front. Touches nothing on disk.
    """

    try:
        requested = Path(lock)
        canonical = Path(DEFAULT_HELDOUT_LOCK)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise validation.ValidationError(f'held-out lock path {lock!r} is not a valid path') from exc
    validation.require(
        '..' not in requested.parts and '..' not in canonical.parts,
        f"held-out lock path must not contain '..' parts, got {requested}",
    )
    _check_path_limits(requested, 'held-out lock path')
    _reject_symlink_components(Path(os.path.abspath(requested)), 'held-out lock path')
    lexical_same = os.path.normpath(os.path.abspath(requested)) == os.path.normpath(os.path.abspath(canonical))
    # Always also compare fully-resolved paths (symlinks, cycles).
    try:
        resolved_same = requested.resolve() == canonical.resolve()
    except (RuntimeError, OSError, ValueError) as exc:
        raise validation.ValidationError(
            f'held-out lock path {requested} cannot be resolved ({type(exc).__name__}: {exc})'
        ) from exc
    validation.require(
        lexical_same and resolved_same,
        f'held-out lock must be the canonical path {canonical}, got {requested}',
    )
    return canonical


_PLAIN_PATH_TYPE = type(Path())
_MAX_NAME_BYTES = 255
# Usable Linux pathname bytes (`PATH_MAX` is 4096 including the trailing NUL).
_PATH_MAX = 4095
_TMP_PREFIX = '.w32tmp.'
_TMP_HEX_CHARS = 16


def _byte_len(text: str, what: str) -> int:
    try:
        # Strict UTF-8 first: rejects EVERY surrogate (U+D800..U+DFFF), including the U+DC80..U+DCFF range
        # that Linux `os.fsencode` would silently accept via `surrogateescape`.
        text.encode('utf-8', errors = 'strict')
        return len(os.fsencode(text))
    except UnicodeError as exc:  # any surrogate, unencodable text
        raise validation.ValidationError(f'{what} is not encodable as a filesystem path ({type(exc).__name__})') from exc


def _check_path_limits(path: Path, what: str) -> None:
    """Reject a `path` (raw AND absolute form) over `_PATH_MAX` bytes, any component over 255 bytes,
    or any unencodable (surrogate) text, without touching the disk."""

    try:
        forms = (path, Path(os.path.abspath(path)))
    except (TypeError, ValueError) as exc:
        raise validation.ValidationError(f'{what} {path!r} is not a valid path') from exc
    for form in forms:
        total = _byte_len(os.fspath(form), what)
        if total > _PATH_MAX:
            raise validation.ValidationError(f'{what} is {total} bytes, over PATH_MAX usable {_PATH_MAX} (ENAMETOOLONG)')
        for part in form.parts:
            if _byte_len(part, what) > _MAX_NAME_BYTES:
                raise validation.ValidationError(
                    f'{what} component exceeds {_MAX_NAME_BYTES} bytes (ENAMETOOLONG): {part[:32]!r}...'
                )


def _sibling_probe(path: Path) -> Path:
    """Worst-case `write_json_excl` sibling temp path for `path` (same fixed length as the real one)."""

    return path.with_name(_TMP_PREFIX + '0' * _TMP_HEX_CHARS)


def _lstat_scan(path: Path, what: str) -> None:
    """`os.lstat` EVERY prefix through the leaf; only `ENOENT` is tolerated (and never stops the scan)."""

    for prefix in (*reversed(path.parents), path):
        try:
            os.lstat(str(prefix))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            raise validation.ValidationError(
                f'{what} cannot be inspected at {prefix} ({type(exc).__name__}: {exc})'
            ) from exc


def _plain_out_path(out_path: Any) -> Path:
    """Copy `out_path` ONCE into a fresh plain `Path` (exact `str` / exact plain `Path` only).

    A `str`/`Path` subclass (e.g. a stateful `Path` whose `__fspath__`/`parts` change between calls) is
    rejected, so the validated value cannot be redirected after the lock is acquired. Also rejects an
    empty basename or any component longer than 255 bytes cleanly (no filesystem access).
    """

    if not (type(out_path) is str or type(out_path) is _PLAIN_PATH_TYPE):
        raise validation.ValidationError(
            f'held_out out_path must be an exact str or plain Path, got {type(out_path).__name__}'
        )
    try:
        plain = Path(os.fspath(out_path))
        _check_path_limits(plain, 'held_out out_path')
        if plain.name == '' or plain.name in ('.', '..'):
            raise validation.ValidationError(f'held_out out_path {plain} has no valid file basename')
        # The fixed-width sibling temp must fit too, else publication fails AFTER the lock is consumed.
        _check_path_limits(_sibling_probe(plain), 'held_out out_path sibling temp')
    except (TypeError, ValueError, UnicodeError) as exc:
        raise validation.ValidationError(f'held_out out_path {out_path!r} is not a valid path') from exc
    return plain


def _reject_unsafe_out_path(out_path: Path | str) -> None:
    """Preflight `out_path` BEFORE any lock exists; touches nothing on disk (only `os.lstat`).

    Rejects any `..` part, any symlink prefix component, any non-`ENOENT` `OSError` (`ENOTDIR`,
    `ELOOP`, `ENAMETOOLONG`, ...) on EVERY raw prefix through the final leaf (a missing prefix does
    not stop the scan), and ANY existing directory entry at `out_path` itself (including a dangling
    symlink), so the single held-out attempt cannot be consumed by a doomed publication.
    """

    out = _plain_out_path(out_path)
    validation.require('..' not in out.parts, f"held_out out_path must not contain '..' parts, got {out}")
    abs_out = Path(os.path.abspath(out))
    # Worst-case sibling temp (`.w32tmp.<16hex>`) first: any non-ENOENT error (e.g. ENAMETOOLONG) is rejected pre-lock.
    for probe in (_sibling_probe(out), _sibling_probe(abs_out)):
        _lstat_scan(probe, 'held_out out_path sibling temp')
    exists = False
    for prefix in (*reversed(abs_out.parents), abs_out):
        try:
            st = os.lstat(str(prefix))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            raise validation.ValidationError(
                f'held_out out_path {out} cannot be inspected at {prefix} ({type(exc).__name__}: {exc})'
            ) from exc
        if stat.S_ISLNK(st.st_mode) or os.path.islink(str(prefix)):
            raise validation.ValidationError(f'held_out out_path {out} has symlink component {prefix}')
        exists = prefix == abs_out
    if exists:
        raise validation.ValidationError(f'refusing to run held_out: output path already exists at {out}')


def _reject_out_path_lock_collision(out_path: Path | str, canonical_lock: Path) -> None:
    """Reject an `out_path` that equals, lies under, or is an ancestor of `canonical_lock`.

    Compares both the lexical absolute forms and the fully resolved forms (non-strict
    `os.path.realpath`, so nonexistent paths and dangling symlinks resolve to their targets).
    Touches nothing on disk.
    """

    out = _plain_out_path(out_path)
    try:
        out_forms = {Path(os.path.abspath(out)), Path(os.path.realpath(out))}
        lock_forms = {Path(os.path.abspath(canonical_lock)), Path(os.path.realpath(canonical_lock))}
    except (OSError, ValueError, RuntimeError) as exc:
        raise validation.ValidationError(
            f'held_out out_path {out_path} cannot be resolved ({type(exc).__name__}: {exc})'
        ) from exc
    for o in out_forms:
        for lk in lock_forms:
            validation.require(
                o != lk and lk not in o.parents and o not in lk.parents,
                f'held_out out_path {out_path} collides with the held-out lock {canonical_lock} '
                '(equal, descendant or ancestor)',
            )
    _reject_unsafe_out_path(out_path)


def write_json_excl(out_path: Path, payload: dict[str, Any]) -> Path:
    """Publish JSON atomically: serialize to a temp file, `fsync`, then no-overwrite `os.link`.

    A serialization failure or an existing target leaves no (new) target file behind, and the
    temp file is always removed.
    """

    out_path = _plain_out_path(out_path)
    if not out_path.name:
        raise validation.ValidationError(f'held_out out_path {out_path} has no valid file basename')
    out_path.parent.mkdir(parents = True, exist_ok = True)
    if out_path.exists():
        raise validation.ValidationError(f'refusing to overwrite existing output file at {out_path}')
    # Short fixed-length sibling temp name, independent of `out_path.name` (a valid 255-byte leaf must
    # not hit ENAMETOOLONG on the temp file).
    tmp_path = out_path.with_name(f'{_TMP_PREFIX}{secrets.token_hex(_TMP_HEX_CHARS // 2)}')
    created_tmp = False
    try:
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        created_tmp = True  # only after O_EXCL succeeded: a FileExistsError collision never unlinks a foreign file
        with os.fdopen(fd, 'w', encoding = 'utf-8') as handle:
            json.dump(payload, handle, indent = 2, allow_nan = False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(str(tmp_path), str(out_path))
        except FileExistsError as exc:
            raise validation.ValidationError(
                f'refusing to overwrite existing output file at {out_path}'
            ) from exc
    finally:
        if created_tmp:
            try:
                os.unlink(str(tmp_path))
            except FileNotFoundError:
                pass
    return out_path


# ---------------------------------------------------------------------------
# Parameter Matching (<= 2.00% spread)
# ---------------------------------------------------------------------------


def estimate_params(config: Config, vocab: int = 257) -> int:
    return w31.estimate_params(config, vocab = vocab)


def make_backbone_config(backbone: str, dim: int, hp: W32Hyperparams, lr: tuple[int, int, float]) -> Config:
    validation.require(backbone in BACKBONE_STACKS, f'unknown backbone {backbone!r}')
    stack = BACKBONE_STACKS[backbone]
    cfg: Config = {
        'dim': dim,
        'layers': len(stack),
        'spread': hp.spread,
        'block': stack[0],
        'block_stack': stack,
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': lr,
        'swa_window': hp.swa_window,
        'swa_heads': hp.swa_heads,
        'swa_head_dim': hp.swa_head_dim,
    }
    if 'salience_kv' in stack:
        cfg['kv_mode'] = hp.kv_mode
        cfg['kv_slots'] = hp.kv_slots
    return cfg


def build_backbone_configs(
    hp: W32Hyperparams | None = None,
    backbones: Sequence[str] = BACKBONE_ORDER,
) -> dict[str, Config]:
    """Build parameter-matched 8-layer configs within `hp.max_param_spread` (`<= 2.00%`)."""

    hp = hp if hp is not None else W32Hyperparams()
    lower = max(1, int(hp.updates * 0.70))
    lr = (lower, max(lower + 1, hp.updates), hp.lr)

    ref_cfg = make_backbone_config(BACKBONE_SWA, hp.base_dim, hp, lr)
    target = estimate_params(ref_cfg)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}
    for backbone in backbones:
        best: Config | None = None
        best_err = float('inf')
        for dim in range(max(8, hp.base_dim - 24), hp.base_dim + 25):
            cand = make_backbone_config(backbone, dim, hp, lr)
            err = abs(estimate_params(cand) - target)
            if err < best_err:
                best, best_err = cand, err
        assert best is not None
        configs[backbone] = best
        counts[backbone] = estimate_params(best)

    if len(counts) >= 2:
        min_p, max_p = min(counts.values()), max(counts.values())
        spread = (max_p - min_p) / float(min_p)
        validation.require(
            spread <= hp.max_param_spread,
            f'parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}: {counts}',
        )
    return configs


# ---------------------------------------------------------------------------
# Analytic Stage Memory & Discrete-Event DAG Schedule Accounting
# ---------------------------------------------------------------------------


def stage_mem_bytes(
    partition: tuple[int, ...],
    bsz: int,
    seq_len: int,
    dim: int,
    *,
    has_local_ce: bool = False,
    has_rear_h0_residual: bool = False,
    stale_tau: int = 0,
) -> list[int]:
    """Analytic full-inventory per-stage `(B, T, D)` fp32 activation ceiling (bytes).

    Vocab-wide logits `(B, T, V)` are excluded consistently across all regimes.
    Not a runtime allocation (`peak_rss_mb` is reported separately).
    """

    h0_mode = 'rear_residual' if has_rear_h0_residual else 'none'
    return w31.stage_mem_bytes(
        partition,
        bsz,
        seq_len,
        dim,
        has_local_ce = has_local_ce,
        h0_fwd_mode = h0_mode,
        stale_tau = stale_tau,
    )


def kv_bank_mem_bytes(config: Config) -> int:
    return w31.kv_bank_mem_bytes(config)


# ---------------------------------------------------------------------------
# RMSNorm-Scaled Detached Stage-0 Rear Residual Forward
# ---------------------------------------------------------------------------


def rms_norm(x: mx.array, eps: float = 1e-5) -> mx.array:
    """Parameter-free per-token RMS normalization (strictly token-local & causal)."""

    return x * mx.rsqrt(mx.mean(x * x, axis = -1, keepdims = True) + eps)


def forward_staged_batched(
    model: Model,
    token_ids: mx.array,
    partition: tuple[int, ...],
    *,
    detach_boundaries: bool = True,
    rear_h0_alpha: float = 0.0,
    rear_h0_norm: bool = False,
    rms_norm_eps: float = 1e-5,
    capture_kv: list[tuple[SalienceKVSWABlock, mx.array]] | None = None,
    stop_after_stage: int | None = None,
) -> dict[str, Any]:
    """Batched causal forward across `K` stages with exact `stop_gradient` boundaries
    and optional RMSNorm-scaled detached Stage-0 rear residual forwarding.
    """

    bounds = d51_k._partition_bounds(partition, len(model.blocks))
    seq_len = int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    causal_mask, dist, nonneg_dist = d51_k._causal_grid(seq_len, enc.dtype)

    x = enc
    stage_outputs: list[mx.array] = []
    h0: mx.array | None = None

    for s, (start, end) in enumerate(bounds):
        if s == 0:
            enc_in = enc
        else:
            enc_in = mx.stop_gradient(enc) if detach_boundaries else enc
            if detach_boundaries:
                x = mx.stop_gradient(x)

        for idx in range(start, end):
            blk = model.blocks[idx]
            if capture_kv is not None and isinstance(blk, SalienceKVSWABlock):
                capture_kv.append((blk, x))
            x = w31.forward_block_batched(blk, x, enc_in, causal_mask, dist, nonneg_dist)

        if s == 0:
            h0 = x
        stage_outputs.append(x)
        if stop_after_stage is not None and s >= stop_after_stage:
            return {'enc': enc, 'stage_outputs': stage_outputs, 'logits': None}

    if rear_h0_alpha != 0.0 and h0 is not None:
        h0_res = mx.stop_gradient(h0) if detach_boundaries else h0
        if rear_h0_norm:
            h0_res = rms_norm(h0_res, eps = rms_norm_eps)
        x = x + mx.array(rear_h0_alpha, dtype = x.dtype) * h0_res

    logits = model.decoder.decode(x)
    return {'enc': enc, 'stage_outputs': stage_outputs, 'logits': logits}


_F32_TINY_DENORM: float = 1.401298464324817e-45


def verify_zero_cross_stage_gradient(
    model: Model,
    in_ids: mx.array,
    tgt_ids: mx.array,
    weights: mx.array,
    partition: tuple[int, ...],
    *,
    rear_h0_alpha: float = 0.0,
    rear_h0_norm: bool = False,
    rms_norm_eps: float = 1e-5,
) -> float:
    """Return max upstream-stage elementwise gradient magnitude `max(|g|)` from final stage's loss under `detach_boundaries=True`.

    Must be exact `0.0` for every decoupled `K >= 2` regime.
    """

    num_stages = len(partition)
    validation.require(num_stages >= 2, 'cross-stage gradient check requires K >= 2')
    stage_params = d51_k._split_k_stage_params(model, partition)

    def _final_loss(sp_list: list[dict[str, Any]]) -> mx.array:
        model.update(d51_k._merge_k_stage_params(sp_list))
        out = forward_staged_batched(
            model,
            in_ids,
            partition,
            detach_boundaries = True,
            rear_h0_alpha = rear_h0_alpha,
            rear_h0_norm = rear_h0_norm,
            rms_norm_eps = rms_norm_eps,
        )
        return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

    _, grads = mx.value_and_grad(_final_loss)(stage_params)
    model.update(d51_k._merge_k_stage_params(stage_params))
    return _max_abs_upstream_grad(grads[: num_stages - 1])


def _max_abs_upstream_grad(upstream_grads: Sequence[Any]) -> float:
    """Elementwise max `|g|` over every upstream gradient leaf (no squaring, so no float32 underflow).

    Raises `ValidationError` if any element is non-finite (`NaN`/`Inf`); a `NaN` can never be
    silently ignored by a `>` comparison. Returns exactly `0.0` iff every element is `== 0`.
    """

    max_abs = 0.0
    for tree in upstream_grads:
        for _, leaf in tree_flatten(tree):
            if leaf.size == 0:
                continue
            finite = bool(mx.all(mx.isfinite(leaf)).item())
            validation.require(finite, 'non-finite (NaN/Inf) upstream cross-stage gradient element')
            leaf_max = float(mx.max(mx.abs(leaf)).item())
            if leaf_max > max_abs:
                max_abs = leaf_max
            if leaf_max == 0.0 and bool(mx.any(leaf != 0).item()):
                max_abs = max(max_abs, _F32_TINY_DENORM)  # denormal flushed by abs/max: still a leak
    return max_abs


# ---------------------------------------------------------------------------
# Training Runners (E2E & Purely Zero-Cross-Stage-Gradient Decoupled tau=1)
# ---------------------------------------------------------------------------


def _make_lr_schedule(hp: W32Hyperparams):
    lower = max(1, int(hp.updates * 0.70))
    total = max(lower + 1, hp.updates)
    decay = max(1, total - lower)

    def lr_fn(step: mx.array) -> mx.array:
        s = step.astype(mx.float32)
        ratio = mx.clip((s - float(lower)) / float(decay), 0.0, 1.0)
        return mx.array(hp.lr, dtype = mx.float32) * (1.0 - 0.9 * ratio)

    return lr_fn


def _run_e2e_k1(
    model: Model,
    batches: Sequence[Sequence[Any]],
    hp: W32Hyperparams,
) -> dict[str, Any]:
    dim = int(model.config['dim'])
    num_layers = len(model.blocks)
    partition = (num_layers,)
    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    max_bsz, max_seq_len = d51_w27._batch_extents(batches)

    t0 = time.perf_counter()
    for batch in batches:
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)

        def loss_fn(params: Any) -> mx.array:
            model.update(params)
            out = forward_staged_batched(model, in_ids, partition, detach_boundaries = False)
            return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

        params = model.trainable_parameters()
        loss, grads = mx.value_and_grad(loss_fn)(params)
        model.update(params)
        gnorm_sq = d51_k._grad_sq_norm_mx(grads)
        clipped = i48._clip_grads(grads, hp.grad_clip)
        model.optimizer.apply(model, clipped)
        mx.eval(loss, gnorm_sq, model.trainable_parameters())
        grad_norms.append(math.sqrt(max(float(gnorm_sq.item()), 0.0)))
        total_tokens += toks
        last_loss = float(loss.item())

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = d51_k._variance_and_cv(grad_norms)
    full_mem = stage_mem_bytes(partition, max_bsz, max_seq_len, dim)
    sim = d51_w29.simulated_pipeline_metrics(partition, steps = len(batches), tau = 0, uses_bridge = False)
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'sync_steps': len(batches),
        'decoupled_steps': 0,
        'sync_fraction': 1.0,
        'cross_stage_grad_max_sq_norm': None,
        'cross_stage_checked_steps': 0,
        'cross_stage_leak_steps': 0,
        'train_head_params': 0,
        'trainer_lag_impl': 'none',
        'sim_schedule_kind': 'analytic_discrete_event_dag',
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'stale_boundary_drift_mse': 0.0,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'stage_mem_bytes': full_mem,
        'stage_mem_peak_bytes': int(max(full_mem)),
        'stage_mem_kind': 'analytic_full_inventory',
        'kv_bank_mem_bytes': kv_bank_mem_bytes(model.config),
        'peak_rss_mb': d51_k._peak_rss_mb(),
        'sim_sync_bubble_c0': float(sim['sim_sync_bubble_c0']),
        'sim_sync_bubble_c4': float(sim['sim_sync_bubble_c4']),
        'sim_speedup_vs_tau0_c0': float(sim['sim_speedup_vs_tau0_c0']),
        'sim_speedup_vs_tau0_c4': float(sim['sim_speedup_vs_tau0_c4']),
    }


def _run_decoupled_zero_grad(
    model: Model,
    config: Config,
    batches: Sequence[Sequence[Any]],
    hp: W32Hyperparams,
    partition: tuple[int, ...],
    seed: int,
    *,
    rear_h0_norm: bool = False,
    rear_h0_alpha: float = 0.0,
    stale_tau: int = 1,
) -> dict[str, Any]:
    """Purely decoupled `K`-stage trainer (`tau = 1`) preserving EXACT `0.0` cross-stage
    backward gradients on `100%` of training steps.

    Trainer lag implementation: `lagged_weight_recomputation` (snapshots `theta_{t-tau}` and
    recomputes upstream stage activations on the current batch). Distinct from the analytic
    discrete-event DAG schedule model (`sim_*`), which models cached boundary ring buffers.
    """

    num_stages = len(partition)
    validation.require(num_stages >= 2, 'decoupled runner needs K >= 2')
    validation.require(stale_tau >= 0, f'stale_tau must be >= 0, got {stale_tau}')

    bounds = d51_k._partition_bounds(partition, len(model.blocks))
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = _make_lr_schedule(hp)

    mx.random.seed(seed + 10007 + num_stages * 131)

    local_ces: list[d51_k.LocalCEHead | None] = []
    stage_opts: list[opt.AdamW] = [opt.AdamW(learning_rate = lr_fn) for _ in range(num_stages)]
    aux_opts: list[opt.AdamW | None] = []
    for s in range(num_stages):
        if s < num_stages - 1:
            local_ces.append(d51_k.LocalCEHead(dim, vocab = vocab))
            aux_opts.append(opt.AdamW(learning_rate = lr_fn))
        else:
            local_ces.append(None)
            aux_opts.append(None)

    stale_model = build_stack_model(config, model_seed = seed) if stale_tau > 0 else None
    param_history: list[dict[str, Any]] = []

    mx.random.seed(seed + 10007 + num_stages * 131)

    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    stale_drift_hist: list[float] = []
    max_bsz, max_seq_len = d51_w27._batch_extents(batches)
    cross_stage_grad_max_sq_norm = 0.0
    cross_stage_checked_steps = 0
    cross_stage_leak_steps = 0
    train_head_params = sum(
        d51_k._count_trainable_params(c) for c in local_ces if c is not None
    )

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        seq_len = int(in_ids.shape[1])

        # Verify exact 0.0 cross-stage backward gradient on the live model & batch at EVERY step.
        g_leak = verify_zero_cross_stage_gradient(
            model,
            in_ids,
            tgt_ids,
            weights,
            partition,
            rear_h0_alpha = rear_h0_alpha,
            rear_h0_norm = rear_h0_norm,
            rms_norm_eps = hp.rms_norm_eps,
        )
        cross_stage_checked_steps += 1
        if g_leak != 0.0:
            cross_stage_leak_steps += 1
        validation.require(
            g_leak == 0.0,
            f'cross-stage gradient invariant violated at step {step_idx}: max upstream |g| = {g_leak}',
        )
        cross_stage_grad_max_sq_norm = max(cross_stage_grad_max_sq_norm, g_leak)

        if stale_tau > 0:
            param_history.append(w31._snapshot_params(model))
            if len(param_history) > stale_tau + 1:
                param_history.pop(0)
            assert stale_model is not None
            stale_model.update(param_history[0])
            fwd_stale = forward_staged_batched(
                stale_model,
                in_ids,
                partition,
                detach_boundaries = True,
                rear_h0_alpha = rear_h0_alpha,
                rear_h0_norm = rear_h0_norm,
                rms_norm_eps = hp.rms_norm_eps,
                stop_after_stage = num_stages - 2,
            )
            enc_sg = mx.stop_gradient(fwd_stale['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd_stale['stage_outputs']]
            if step_idx >= tail_start:
                fwd_fresh = forward_staged_batched(
                    model,
                    in_ids,
                    partition,
                    detach_boundaries = True,
                    rear_h0_alpha = rear_h0_alpha,
                    rear_h0_norm = rear_h0_norm,
                    rms_norm_eps = hp.rms_norm_eps,
                    stop_after_stage = num_stages - 2,
                )
                h_fresh_sg = [mx.stop_gradient(h) for h in fwd_fresh['stage_outputs']]
                drifts = [mx.mean((h_fresh_sg[b] - h_sg[b]) ** 2) for b in range(num_stages - 1)]
                mean_d = sum(drifts) / float(max(len(drifts), 1))
                mx.eval(enc_sg, *h_sg, mean_d)
                stale_drift_hist.append(float(mean_d.item()))
            else:
                mx.eval(enc_sg, *h_sg)
        else:
            fwd = forward_staged_batched(
                model,
                in_ids,
                partition,
                detach_boundaries = True,
                rear_h0_alpha = rear_h0_alpha,
                rear_h0_norm = rear_h0_norm,
                rms_norm_eps = hp.rms_norm_eps,
                stop_after_stage = num_stages - 2,
            )
            enc_sg = mx.stop_gradient(fwd['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
            mx.eval(enc_sg, *h_sg)
            if step_idx >= tail_start:
                stale_drift_hist.append(0.0)

        causal_mask, dist, nonneg_dist = d51_k._causal_grid(seq_len, enc_sg.dtype)
        stage_params = d51_k._split_k_stage_params(model, partition)
        new_stages = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        last_loss_mx = mx.array(0.0, dtype = mx.float32)

        for s in range(num_stages):
            start, _ = bounds[s]
            local_ce_s = local_ces[s]
            aux_opt_s = aux_opts[s]
            aux_p = local_ce_s.trainable_parameters() if local_ce_s is not None else {}
            bundle = {'stage': stage_params[s], 'aux': aux_p}

            def _stage_loss_fn(
                b_in: dict[str, Any],
                _s: int = s,
                _start: int = start,
                _local_ce: d51_k.LocalCEHead | None = local_ce_s,
            ) -> mx.array:
                st = b_in['stage']
                if _s == 0:
                    model.encoder.update(st['encoder'])
                    enc_local = model.encoder.embed(in_ids)
                    x = enc_local
                else:
                    enc_local = enc_sg
                    x = h_sg[_s - 1]
                for offset, blk_p in enumerate(st['blocks']):
                    blk = model.blocks[_start + offset]
                    blk.update(blk_p)
                    x = w31.forward_block_batched(blk, x, enc_local, causal_mask, dist, nonneg_dist)

                if _s == num_stages - 1:
                    if rear_h0_alpha != 0.0:
                        h0_r = rms_norm(h_sg[0], eps = hp.rms_norm_eps) if rear_h0_norm else h_sg[0]
                        x = x + mx.array(rear_h0_alpha, dtype = x.dtype) * h0_r
                    model.decoder.update(st['decoder'])
                    return d51_k._weighted_ce(model.decoder.decode(x), tgt_ids, weights)

                assert _local_ce is not None
                _local_ce.update(b_in['aux'])
                return d51_k._weighted_ce(_local_ce(x), tgt_ids, weights)

            loss_s, grads_s = mx.value_and_grad(_stage_loss_fn)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + d51_k._grad_sq_norm_mx(grads_s['stage'])
            clipped_s = i48._clip_grads(grads_s, hp.grad_clip)
            updated_stage = stage_opts[s].apply_gradients(clipped_s['stage'], stage_params[s])
            new_stages.append(updated_stage)
            if local_ce_s is not None:
                assert aux_opt_s is not None
                updated_aux = aux_opt_s.apply_gradients(clipped_s['aux'], aux_p)
                local_ce_s.update(updated_aux)
            if s == num_stages - 1:
                last_loss_mx = loss_s

        model.update(d51_k._merge_k_stage_params(new_stages))
        mx.eval(
            step_grad_sq_mx,
            last_loss_mx,
            model.trainable_parameters(),
            *[o.state for o in stage_opts],
            *[o.state for o in aux_opts if o is not None],
            *[c.trainable_parameters() for c in local_ces if c is not None],
        )
        grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
        last_loss = float(last_loss_mx.item())
        total_tokens += toks

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = d51_k._variance_and_cv(grad_norms)
    dec_mem = stage_mem_bytes(
        partition,
        max_bsz,
        max_seq_len,
        dim,
        has_local_ce = True,
        has_rear_h0_residual = rear_h0_alpha != 0.0,
        stale_tau = stale_tau,
    )
    sim = d51_w29.simulated_pipeline_metrics(
        partition,
        steps = len(batches),
        tau = stale_tau,
        uses_bridge = False,
    )
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'sync_steps': 0,
        'decoupled_steps': len(batches),
        'sync_fraction': 0.0,
        'cross_stage_grad_max_sq_norm': cross_stage_grad_max_sq_norm,
        'cross_stage_checked_steps': cross_stage_checked_steps,
        'cross_stage_leak_steps': cross_stage_leak_steps,
        'train_head_params': int(train_head_params),
        'trainer_lag_impl': 'lagged_weight_recomputation' if stale_tau > 0 else 'none',
        'sim_schedule_kind': 'analytic_discrete_event_dag',
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'stale_boundary_drift_mse': sum(stale_drift_hist) / max(len(stale_drift_hist), 1) if stale_drift_hist else 0.0,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'stage_mem_bytes': dec_mem,
        'stage_mem_peak_bytes': int(max(dec_mem)),
        'stage_mem_kind': 'analytic_full_inventory',
        'kv_bank_mem_bytes': kv_bank_mem_bytes(model.config),
        'peak_rss_mb': d51_k._peak_rss_mb(),
        'sim_sync_bubble_c0': float(sim['sim_sync_bubble_c0']),
        'sim_sync_bubble_c4': float(sim['sim_sync_bubble_c4']),
        'sim_speedup_vs_tau0_c0': float(sim['sim_speedup_vs_tau0_c0']),
        'sim_speedup_vs_tau0_c4': float(sim['sim_speedup_vs_tau0_c4']),
    }


# ---------------------------------------------------------------------------
# Batched Evaluation (Recall @16/@48/@80 + Bank Hits + Prose BPB)
# ---------------------------------------------------------------------------


def evaluate_span_probes(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str]],
    span: int,
    *,
    partition: tuple[int, ...],
    rear_h0_alpha: float = 0.0,
    rear_h0_norm: bool = False,
    rms_norm_eps: float = 1e-5,
) -> dict[str, float]:
    max_len = max(len(prompt) for _, prompt, _ in probes)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in probes]
    capture_kv: list[tuple[SalienceKVSWABlock, mx.array]] = []
    out = forward_staged_batched(
        model,
        mx.array(rows, dtype = mx.int32),
        partition,
        detach_boundaries = False,
        rear_h0_alpha = rear_h0_alpha,
        rear_h0_norm = rear_h0_norm,
        rms_norm_eps = rms_norm_eps,
        capture_kv = capture_kv,
    )
    logits = out['logits']
    mx.eval(logits)

    choice = exact = 0
    for i, (_, prompt, answer) in enumerate(probes):
        c_ok, e_ok = i48._choice_correct(logits[i, len(prompt) - 1], answer)
        choice += int(c_ok)
        exact += int(e_ok)

    res: dict[str, float] = {
        'choice_acc': choice / float(len(probes)),
        'exact_acc': exact / float(len(probes)),
    }
    if capture_kv:
        blk, hidden = capture_kv[-1]
        answer_pos = mx.array([len(prompt) - 1 for _, prompt, _ in probes], dtype = mx.int32)
        hits = w29_kv.bank_hits(blk, hidden, answer_pos, answer_pos - span)
        mx.eval(hits)
        res['bank_hit'] = float(mx.mean(hits.astype(mx.float32)).item())
    return res


def evaluate_prose_bpb(
    model: Model,
    docs: Sequence[bytes],
    *,
    partition: tuple[int, ...],
    rear_h0_alpha: float = 0.0,
    rear_h0_norm: bool = False,
    rms_norm_eps: float = 1e-5,
) -> tuple[float, int, float]:
    t0 = time.perf_counter()
    max_in = max(len(d) - 1 for d in docs)
    in_rows = []
    tgt_rows = []
    w_rows = []
    total_targets = 0
    for d in docs:
        n_tgt = len(d) - 1
        in_rows.append(list(d[:-1]) + [0] * (max_in - n_tgt))
        tgt_rows.append(list(d[1:]) + [0] * (max_in - n_tgt))
        w_rows.append([1.0] * n_tgt + [0.0] * (max_in - n_tgt))
        total_targets += n_tgt

    out = forward_staged_batched(
        model,
        mx.array(in_rows, dtype = mx.int32),
        partition,
        detach_boundaries = False,
        rear_h0_alpha = rear_h0_alpha,
        rear_h0_norm = rear_h0_norm,
        rms_norm_eps = rms_norm_eps,
    )
    ce = d51_k._weighted_ce(
        out['logits'],
        mx.array(tgt_rows, dtype = mx.int32),
        mx.array(w_rows, dtype = mx.float32),
    )
    mx.eval(ce)
    bpb = float(ce.item()) / math.log(2.0)
    sec = max(time.perf_counter() - t0, 1e-9)
    return bpb, total_targets, sec


def evaluate_model(
    model: Model,
    datasets: dict[str, Any],
    hp: W32Hyperparams,
    *,
    partition: tuple[int, ...] | None = None,
    rear_h0_alpha: float = 0.0,
    rear_h0_norm: bool = False,
) -> dict[str, float]:
    t0 = time.perf_counter()
    eval_part = partition if partition is not None else (len(model.blocks),)
    recall: dict[str, float] = {}
    exact: dict[str, float] = {}
    bank_hits_out: dict[str, float] = {}

    for span in hp.eval_spans:
        res = evaluate_span_probes(
            model,
            datasets['eval_assoc'][span],
            span,
            partition = eval_part,
            rear_h0_alpha = rear_h0_alpha,
            rear_h0_norm = rear_h0_norm,
            rms_norm_eps = hp.rms_norm_eps,
        )
        recall[f'span{span}'] = res['choice_acc']
        exact[f'span{span}'] = res['exact_acc']
        if 'bank_hit' in res:
            bank_hits_out[f'bank_hit_span{span}'] = res['bank_hit']

    prose_bpb, prose_targets, bpb_sec = evaluate_prose_bpb(
        model,
        datasets['eval_prose'],
        partition = eval_part,
        rear_h0_alpha = rear_h0_alpha,
        rear_h0_norm = rear_h0_norm,
        rms_norm_eps = hp.rms_norm_eps,
    )
    eval_sec = max(time.perf_counter() - t0, 1e-9)

    in_win = [recall[f'span{s}'] for s in hp.eval_spans if s <= hp.swa_window]
    beyond = [recall[f'span{s}'] for s in hp.eval_spans if s > hp.swa_window]

    out: dict[str, float] = {f'recall_{k}': v for k, v in recall.items()}
    out.update({f'exact_{k}': v for k, v in exact.items()})
    out.update(bank_hits_out)
    out['recall_in_window'] = sum(in_win) / float(len(in_win)) if in_win else float('nan')
    out['recall_beyond'] = sum(beyond) / float(len(beyond)) if beyond else float('nan')
    out['prose_bpb'] = float(prose_bpb)
    out['eval_tokens_per_sec'] = float(prose_targets) / bpb_sec
    out['eval_sec'] = eval_sec
    return out


# ---------------------------------------------------------------------------
# Single Cell & Multi-Seed Runner
# ---------------------------------------------------------------------------


def run_cell(
    backbone: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: W32Hyperparams,
) -> dict[str, Any]:
    validation.require(backbone in BACKBONE_STACKS, f'unknown backbone {backbone!r}')
    validation.require(regime in REGIME_SPECS, f'unknown regime {regime!r}')
    partition, objective, tau, rear_h0_norm, rear_h0_alpha = REGIME_SPECS[regime]

    model = build_stack_model(config, model_seed = seed)
    n_params = d51_k._count_trainable_params(model)
    batches = datasets['batches']

    if objective == 'e2e':
        stats = _run_e2e_k1(model, batches, hp)
        eval_partition = (len(model.blocks),)
        eval_alpha = 0.0
        eval_norm = False
    else:
        stats = _run_decoupled_zero_grad(
            model,
            config,
            batches,
            hp,
            partition,
            seed,
            rear_h0_norm = rear_h0_norm,
            rear_h0_alpha = rear_h0_alpha,
            stale_tau = tau,
        )
        eval_partition = partition if rear_h0_alpha != 0.0 else (len(model.blocks),)
        eval_alpha = rear_h0_alpha
        eval_norm = rear_h0_norm

    ev = evaluate_model(
        model,
        datasets,
        hp,
        partition = eval_partition,
        rear_h0_alpha = eval_alpha,
        rear_h0_norm = eval_norm,
    )
    return {
        'cell': cell_key(backbone, regime),
        'backbone': backbone,
        'regime': regime,
        'objective': objective,
        'rear_h0_norm': eval_norm,
        'rear_h0_alpha': eval_alpha,
        'k': len(partition),
        'partition': list(partition),
        'tau': tau,
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        'block_stack': list(config['block_stack']),
        **ev,
        **stats,
    }


def _cell_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    seed, backbone, regime, config, hp, verbose = args
    datasets = w26_bench.build_seed_datasets(seed, hp)  # type: ignore[arg-type]
    row = run_cell(backbone, regime, config, seed, datasets, hp)
    if verbose:
        hit_str = (
            f" hit48={row['bank_hit_span48']*100:4.0f}% hit80={row['bank_hit_span80']*100:4.0f}%"
            if 'bank_hit_span48' in row else ''
        )
        print(
            f"[seed={seed} {backbone:16s} {regime:24s}] "
            f"r16={row['recall_span16']*100:5.1f}% "
            f"r48={row['recall_span48']*100:5.1f}% "
            f"r80={row['recall_span80']*100:5.1f}% "
            f"bey={row['recall_beyond']*100:5.1f}% "
            f"bpb={row['prose_bpb']:.3f} "
            f"({row['train_sec']:.1f}s){hit_str}",
            flush = True,
        )
    return row


# ---------------------------------------------------------------------------
# Statistics (Exact df = n - 1 Paired-t + Holm-Bonferroni, Standard 95% Paired CI)
# ---------------------------------------------------------------------------


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1), input order."""

    m = len(p_values)
    order = sorted(range(m), key = lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(p_values[idx])))
        adjusted[idx] = running
    return adjusted


def summarize_results(
    runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    backbones: Sequence[str],
    regimes: Sequence[str],
) -> dict[str, Any]:
    by_cell: dict[str, dict[int, dict[str, Any]]] = {}
    for r in runs:
        by_cell.setdefault(r['cell'], {})[int(r['seed'])] = r

    scalar_keys = (
        'recall_span16',
        'recall_span48',
        'recall_span80',
        'recall_beyond',
        'recall_in_window',
        'prose_bpb',
        'train_tokens_per_sec',
        'eval_tokens_per_sec',
        'train_sec',
        'final_loss',
        'stale_boundary_drift_mse',
        'sync_fraction',
        'stage_mem_peak_bytes',
        'kv_bank_mem_bytes',
        'peak_rss_mb',
        'sim_sync_bubble_c0',
        'sim_sync_bubble_c4',
        'sim_speedup_vs_tau0_c0',
        'sim_speedup_vs_tau0_c4',
    )
    optional_keys = ('bank_hit_span16', 'bank_hit_span48', 'bank_hit_span80')

    cells_summary: dict[str, Any] = {}
    param_counts: dict[str, int] = {}
    for ck, seed_map in by_cell.items():
        sample = seed_map[int(seeds[0])]
        param_counts[sample['backbone']] = int(sample['params'])
        metrics: dict[str, dict[str, float]] = {}
        for k in scalar_keys:
            if k in sample:
                metrics[k] = w31._mean_sd([float(seed_map[int(s)][k]) for s in seeds])
        for k in optional_keys:
            if k in sample:
                metrics[k] = w31._mean_sd([float(seed_map[int(s)][k]) for s in seeds])
        cross_vals = [
            float(seed_map[int(s)]['cross_stage_grad_max_sq_norm'])
            for s in seeds
            if seed_map[int(s)]['cross_stage_grad_max_sq_norm'] is not None
            and not math.isnan(float(seed_map[int(s)]['cross_stage_grad_max_sq_norm']))
        ]
        cells_summary[ck] = {
            'backbone': sample['backbone'],
            'regime': sample['regime'],
            'objective': sample['objective'],
            'rear_h0_norm': sample['rear_h0_norm'],
            'rear_h0_alpha': sample['rear_h0_alpha'],
            'k': sample['k'],
            'partition': sample['partition'],
            'tau': sample['tau'],
            'dim': sample['dim'],
            'params': sample['params'],
            'trainer_lag_impl': sample['trainer_lag_impl'],
            'sim_schedule_kind': sample['sim_schedule_kind'],
            'cross_stage_grad_max_sq_norm': max(cross_vals) if cross_vals else None,
            'cross_stage_checked_steps': sum(
                int(seed_map[int(s)]['cross_stage_checked_steps']) for s in seeds
            ),
            'cross_stage_leak_steps': sum(
                int(seed_map[int(s)]['cross_stage_leak_steps']) for s in seeds
            ),
            'train_updates_total': sum(int(seed_map[int(s)]['train_updates']) for s in seeds),
            'train_head_params': int(sample['train_head_params']),
            'total_train_params': int(sample['params']) + int(sample['train_head_params']),
            'metrics': metrics,
        }

    min_p = min(param_counts.values())
    max_p = max(param_counts.values())
    param_spread = (max_p - min_p) / float(min_p) if min_p > 0 else 0.0
    total_train = [int(c['total_train_params']) for c in cells_summary.values()]
    total_train_param_spread = (
        (max(total_train) - min(total_train)) / float(min(total_train)) if total_train else 0.0
    )

    # Pre-registered Holm-Bonferroni contrast families (exact m per metric).
    fam_a_specs = (
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_k4_2114_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            'pair_2114 - w31_1124',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2114_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            'pair_lnh0_2114 - w31_1124',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2123_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            'pair_lnh0_2123 - w31_1124',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2114_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'pair_k4_2114_tau1'),
            'pair_lnh0_2114 - pair_2114',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2123_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2114_tau1'),
            'pair_lnh0_2123 - pair_lnh0_2114',
        ),
    )

    fam_b_specs = (
        (
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            'early: w31_1124 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_k4_2114_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            'early: pair_2114 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2114_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            'early: pair_lnh0_2114 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2123_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            'early: pair_lnh0_2123 - e2e_k1',
        ),
    )

    fam_c_specs = (
        (
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            cell_key(BACKBONE_SWA, 'e2e_k1'),
            'e2e_k1: early_kv - swa',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            cell_key(BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
            'w31_1124: early_kv - swa',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_k4_2114_tau1'),
            cell_key(BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
            'pair_2114 vs swa_1124',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2114_tau1'),
            cell_key(BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
            'pair_lnh0_2114 vs swa_1124',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'pair_lnh0_k4_2123_tau1'),
            cell_key(BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
            'pair_lnh0_2123 vs swa_1124',
        ),
    )

    family_specs = {
        'family_a_bpb_stabilization': fam_a_specs,
        'family_b_gap_to_e2e': fam_b_specs,
        'family_c_vs_swa_baseline': fam_c_specs,
    }

    paired_families: dict[str, dict[str, list[dict[str, Any]]]] = {}
    family_sizes: dict[str, int] = {}
    for fam_name, specs in family_specs.items():
        fam_by_metric: dict[str, list[dict[str, Any]]] = {}
        for metric in HOLM_METRICS:
            rows = [
                w31._paired_contrast_row(by_cell, ca, cb, metric, seeds, label)
                for ca, cb, label in specs
                if ca in by_cell and cb in by_cell
            ]
            if rows:
                fam_by_metric[metric] = w31._holm_family(rows, alpha = 0.05)
        # Conservative sensitivity analysis: Holm pooled over every (metric, contrast) in the family.
        pooled_rows = [r for metric in HOLM_METRICS for r in fam_by_metric.get(metric, [])]
        for r, p_adj in zip(pooled_rows, holm_adjust([float(r['p_raw']) for r in pooled_rows])):
            r['p_holm_pooled'] = p_adj
        paired_families[fam_name] = fam_by_metric
        if fam_by_metric:
            family_sizes[fam_name] = len(next(iter(fam_by_metric.values())))

    return {
        'seeds': list(seeds),
        'cohort_sha': cohort_sha(seeds),
        'backbones': list(backbones),
        'regimes': list(regimes),
        'param_counts': param_counts,
        'param_spread': param_spread,
        'total_train_param_spread': total_train_param_spread,
        'cells': cells_summary,
        'family_sizes': family_sizes,
        'paired_families': paired_families,
    }


def _exact_typed_equal(got: Any, want: Any) -> bool:
    """Recursive equality that also requires identical types at every nesting level."""
    if type(got) is not type(want):
        return False
    if isinstance(want, (tuple, list)):
        return len(got) == len(want) and all(_exact_typed_equal(g, w) for g, w in zip(got, want))
    if isinstance(want, dict):
        if list(got.keys()) != list(want.keys()):
            return False
        return all(
            _exact_typed_equal(k, k2) and _exact_typed_equal(got[k], want[k2])
            for k, k2 in zip(got.keys(), want.keys())
        )
    if isinstance(got, float) and got != got:
        return False
    return bool(got == want)


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: W32Hyperparams | None = None,
    cell_pairs: Sequence[tuple[str, str]] = FOCUSED_CELL_PAIRS,
    workers: int = 1,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    out_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    hp = hp if hp is not None else W32Hyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    if mode == 'held_out':
        # Exact-container + exact-type guards BEFORE any coercion or lock acquisition. Each caller
        # container is materialized into an immutable snapshot ONCE; all later validation and the
        # job construction use only the snapshots (a list/tuple subclass cannot change after passing).
        validation.require(
            (type(seeds) is tuple or type(seeds) is list),
            f'held_out requires seeds as an exact tuple/list of exact ints, got {type(seeds).__name__}',
        )
        seeds = tuple(seeds)
        validation.require(
            all(type(s) is int for s in seeds),
            'held_out requires exact int seeds (no float/str/bool)',
        )
        validation.require(
            (type(cell_pairs) is tuple or type(cell_pairs) is list),
            f'held_out requires cell_pairs as an exact tuple/list, got {type(cell_pairs).__name__}',
        )
        # Materialize the immutable snapshot FIRST (exact container types only), THEN validate
        # pair length and exact element types on the snapshot, never on mutable caller containers.
        outer_pairs = tuple(cell_pairs)
        validation.require(
            all((type(p) is tuple or type(p) is list) for p in outer_pairs),
            'held_out requires cell_pairs of exact tuple/list pairs',
        )
        cell_pairs_snap = tuple(tuple(p) for p in outer_pairs)
        validation.require(
            all(len(p) == 2 and type(p[0]) is str and type(p[1]) is str for p in cell_pairs_snap),
            'held_out requires cell_pairs of exact (str, str) pairs',
        )
    else:
        cell_pairs_snap = tuple(tuple(p) for p in cell_pairs)
    checked_seeds = verify_seed_split(seeds, mode)

    if mode == 'held_out':
        # Frozen-protocol guards; all must pass BEFORE any lock is created.
        canonical_lock = resolve_pinned_lock(lock_path)
        validation.require(type(hp) is W32Hyperparams, 'held_out requires an exact W32Hyperparams instance')
        default_hp = W32Hyperparams()
        for f in dataclasses.fields(W32Hyperparams):
            got, want = getattr(hp, f.name), getattr(default_hp, f.name)
            validation.require(
                _exact_typed_equal(got, want),
                f'held_out requires the frozen default W32Hyperparams(): field {f.name!r} '
                f'is {got!r} ({type(got).__name__}), expected {want!r} ({type(want).__name__})',
            )
        validation.require(
            all(type(s) is int for s in checked_seeds),
            'held_out requires exact int seeds',
        )
        validation.require(type(workers) is int, 'held_out requires an exact int workers')
        validation.require(
            tuple(checked_seeds) == HELDOUT_SEEDS,
            f'held_out requires the exact frozen seeds {HELDOUT_SEEDS}',
        )
        validation.require(
            cell_pairs_snap == tuple(tuple(p) for p in FOCUSED_CELL_PAIRS),
            'held_out requires the exact frozen FOCUSED_CELL_PAIRS',
        )

    if mode == 'held_out' and out_path is not None:
        # Convert ONCE to a fresh plain Path; every later step (and the publication) uses this value.
        out_path = _plain_out_path(out_path)
        # Before any lock exists: out_path may not equal, sit under, or contain the lock, and must
        # pass the lexists/`..`/symlink-prefix/ENOTDIR preflight.
        _reject_out_path_lock_collision(out_path, canonical_lock)

    backbones = tuple(dict.fromkeys(b for b, _ in cell_pairs_snap))
    regimes = tuple(dict.fromkeys(r for _, r in cell_pairs_snap))
    configs = build_backbone_configs(hp, backbones = backbones)

    if mode == 'held_out':
        acquire_heldout_lock(canonical_lock, seeds = checked_seeds)

    jobs: list[tuple[Any, ...]] = [
        (s, b, r, configs[b], hp, verbose)
        for s in checked_seeds
        for b, r in cell_pairs_snap
    ]

    t0 = time.perf_counter()
    if workers > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = workers, mp_context = ctx) as pool:
            runs = list(pool.map(_cell_worker, jobs))
    else:
        runs = [_cell_worker(j) for j in jobs]
    wall_sec = max(time.perf_counter() - t0, 1e-9)

    summary = summarize_results(runs, checked_seeds, backbones, regimes)
    payload: dict[str, Any] = {
        'benchmark': 'w32_d51_d52_early_kv_bpb_scaling',
        'mode': mode,
        'cohort_sha': cohort_sha(checked_seeds),
        'lock_path': str(canonical_lock) if mode == 'held_out' else None,
        'workers': workers,
        'wall_sec': wall_sec,
        'hyperparams': asdict(hp),
        'configs': {b: dict(cfg) for b, cfg in configs.items()},
        'runs': runs,
        'summary': summary,
    }
    if out_path is not None:
        if mode == 'held_out':
            write_json_excl(out_path, payload)
        else:
            p = Path(out_path)
            p.parent.mkdir(parents = True, exist_ok = True)
            p.write_text(json.dumps(payload, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8')
    return payload


__all__ = [
    'BACKBONE_EARLY_KV',
    'BACKBONE_ORDER',
    'BACKBONE_STACKS',
    'BACKBONE_SWA',
    'CHANCE',
    'DECOUPLED_REGIMES',
    'DEFAULT_HELDOUT_LOCK',
    'DEV_SEEDS',
    'HELDOUT_ARTIFACT_DIR',
    'EXPECTED_FAMILY_SIZES',
    'FOCUSED_CELL_PAIRS',
    'HELDOUT_COHORT_SHA',
    'HELDOUT_SEEDS',
    'HOLM_METRICS',
    'PRIOR_HELDOUT_SEEDS',
    'REGIME_ORDER',
    'REGIME_SPECS',
    'SPANS',
    'SWA_WINDOW',
    'W31_HELDOUT_SEEDS',
    'W32Hyperparams',
    'acquire_heldout_lock',
    'build_backbone_configs',
    'cell_key',
    'cohort_sha',
    'estimate_params',
    'holm_adjust',
    'evaluate_model',
    'evaluate_prose_bpb',
    'evaluate_span_probes',
    'forward_staged_batched',
    'kv_bank_mem_bytes',
    'make_backbone_config',
    'resolve_pinned_lock',
    'rms_norm',
    'run_benchmark',
    'run_cell',
    'stage_mem_bytes',
    'summarize_results',
    'verify_seed_split',
    'verify_zero_cross_stage_gradient',
    'write_json_excl',
]
