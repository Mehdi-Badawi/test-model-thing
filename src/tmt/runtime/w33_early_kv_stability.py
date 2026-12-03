"""Wave 33 Partner (`D#51 x D#52`): Stabilizing Bimodal Early-Stage `SalienceKV` Recall in
Zero-Cross-Stage-Gradient `K = 4` Pipelines (`n = 8, df = 7`).

Follow-up to Wave 32 (`f01d8a2`), which cut `~68%` of the `early_stage_kv` prose-BPB penalty with
`[salience_kv, tmt0]` pairing plus an RMSNorm-scaled detached rear residual, but left (1) a bimodal
seed-to-seed beyond-window recall (`25.5% .. 100%` per seed, per-arm SD `22-30 pp`) and (2) a
`+0.148` BPB gap to `early_stage_kv::e2e_k1`.

Dev diagnosis (`DEV_SEEDS = (11, 22, 33)` only, see the pre-registration): on the failing dev seed the
Stage-0 salience scorer starts with the queried value digit inside the top-`M` bank (`92.7%` of probes)
but is then driven *negative* during training (digit salience `-2.16` vs `-1.48` for non-digits; bank
hit `46%` at span 48). The hard top-`M` selection uses `stop_gradient(score)`, so the scorer only
receives gradient through the additive `log_sigmoid(gate)` attention term of tokens that are already
selected; before the retrieval path (`q/k/v/out`) is useful that term (and the prose LM loss that never
needs the bank) pushes selected scores down, and a token that falls out of the bank is never pushed back
up. Seeds whose initial scorer misses the digits are never explored at all.

Wave 33 therefore pre-registers three strictly Stage-0-internal interventions, all on top of the
Wave 32 best arm (`pair_lnh0_k4_2123_tau1`, partition `[2, 1, 2, 3]`, `0.5 * RMSNorm(sg(h0))` rear
residual). Every one of them only changes how Stage 0 trains on its *own* local-CE loss, so the exact
`0.0` cross-stage backward gradient (checked on `100%` of decoupled steps by
`w32.verify_zero_cross_stage_gradient`) is preserved:

1. `warm_k4_2123_tau1` (`gate_warm_frac = 0.25`): salience-gate gradient warm-up. For the first `25%`
   of updates the gate in `mem_bias + log_sigmoid(gate)` is `stop_gradient`-ed, so the retrieval path
   trains on a bank whose scorer cannot yet be dragged negative; afterwards the gate is released.
2. `warm50_k4_2123_tau1` (`gate_warm_frac = 0.50`): the same mechanism at a longer dose.
3. `warm_explore_k4_2123_tau1` (`gate_warm_frac = 0.25` plus annealed Gumbel exploration noise,
   `explore_noise = 2.0` annealed to `0` over the first `50%` of updates): the warm-up plus noise on
   the (stop-gradient) *selection* score during training only, so tokens outside the current top-`M`
   get a chance to be selected and receive gate gradient. Eval is noise-free.

Dev-only candidates that were screened and *rejected* (kept in `ARM_SPECS` for provenance, refused by
held-out mode): constant and decaying Stage-0 associative-row loss up-weighting (`boost*`: Stage 0
over-fits the recall rows and BPB rises by `0.1-0.8`), exploration noise alone, and their combinations.

A `LocalCEHead` per upstream stage is training-only and discarded at inference (disclosed per cell); the
inference backbone parameter spread stays `<= 2.00%` because no intervention adds inference parameters.

Builds strictly additively on frozen Wave 26-32 modules (`0` edits to any of them).
"""

from __future__ import annotations

import errno
import json
import math
import multiprocessing
import os
import secrets
import stat
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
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
import tmt.runtime.w31_early_kv_pipeline as w31
import tmt.runtime.w32_early_kv_bpb_scaling as w32
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.hybrid import build_stack_model
from tmt.model.model import Model
from tmt.model.salience_kv import (
    MODE_SALIENCE,
    NEG,
    SalienceKVSWABlock,
    _gather_tokens,
    log_sigmoid,
    salience_selection,
)

# ---------------------------------------------------------------------------
# Seed Cohorts, Cohort Identity & Single-Attempt O_EXCL Lock
# ---------------------------------------------------------------------------

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (41201, 41212, 41223, 41234, 41245, 41256, 41267, 41278)
W32_HELDOUT_SEEDS: tuple[int, ...] = w32.HELDOUT_SEEDS
PRIOR_HELDOUT_SEEDS: frozenset[int] = w32.PRIOR_HELDOUT_SEEDS | frozenset(W32_HELDOUT_SEEDS)

cohort_sha = w32.cohort_sha
HELDOUT_COHORT_SHA: str = cohort_sha(HELDOUT_SEEDS)
HELDOUT_ARTIFACT_DIR: Path = Path('/var/tmp/tmt-w33-d51-d52-early-kv-stab')
DEFAULT_HELDOUT_LOCK: Path = HELDOUT_ARTIFACT_DIR / (
    f'held_out_w33_d51_d52_early_kv_stability_{HELDOUT_COHORT_SHA}.lock'
)

SPANS: tuple[int, ...] = w32.SPANS
SWA_WINDOW: int = w32.SWA_WINDOW
CHANCE: float = w32.CHANCE

# Per-seed binding classification thresholds (beyond-window recall, mean of @48/@80).
BOUND_THRESHOLD: float = 0.90
COLLAPSE_THRESHOLD: float = 0.30

# ---------------------------------------------------------------------------
# Backbones, Arms & Focused Experimental Matrix
# ---------------------------------------------------------------------------

BACKBONE_SWA = w32.BACKBONE_SWA
BACKBONE_EARLY_KV = w32.BACKBONE_EARLY_KV
BACKBONE_STACKS = w32.BACKBONE_STACKS
BACKBONE_ORDER = w32.BACKBONE_ORDER


@dataclass(frozen = True)
class ArmSpec:
    """One training regime: partition/objective/tau/rear residual plus Stage-0 interventions."""

    partition: tuple[int, ...]
    objective: str  # 'e2e' | 'local_ce' | 'local_ce_lnh0_fwd'
    tau: int
    rear_h0_norm: bool = False
    rear_h0_alpha: float = 0.0
    gate_warm_frac: float = 0.0  # fraction of updates with a stop-gradient salience gate
    explore_noise: float = 0.0  # Gumbel scale on the selection score at step 0 (training only)
    explore_anneal_frac: float = 0.0  # fraction of updates over which explore_noise anneals to 0
    s0_assoc_mult: float = 1.0  # Stage-0 loss multiplier on associative-recall rows (at step 0)
    s0_assoc_anneal_frac: float = 0.0  # `> 0`: multiplier decays linearly to 1 over this fraction of updates

    @property
    def has_stage0_intervention(self) -> bool:
        return self.gate_warm_frac > 0.0 or self.explore_noise > 0.0 or self.s0_assoc_mult != 1.0


_REF = dict(partition = (2, 1, 2, 3), objective = 'local_ce_lnh0_fwd', tau = 1, rear_h0_norm = True, rear_h0_alpha = 0.5)

# Confirmatory arms (frozen) and dev-only screened candidates. Held-out accepts FOCUSED arms only.
ARM_SPECS: dict[str, ArmSpec] = {
    'e2e_k1': ArmSpec((8,), 'e2e', 0),
    'local_ce_k4_1124_tau1': ArmSpec((1, 1, 2, 4), 'local_ce', 1),
    'pair_lnh0_k4_2123_tau1': ArmSpec(**_REF),  # Wave 32 best arm == Wave 33 reference
    'warm_k4_2123_tau1': ArmSpec(**_REF, gate_warm_frac = 0.25),
    'explore_k4_2123_tau1': ArmSpec(**_REF, explore_noise = 2.0, explore_anneal_frac = 0.5),
    'boost_k4_2123_tau1': ArmSpec(**_REF, s0_assoc_mult = 4.0),
    # --- dev-only screening candidates (never run on held-out) ---
    'warm_boost_k4_2123_tau1': ArmSpec(**_REF, gate_warm_frac = 0.25, s0_assoc_mult = 4.0),
    'explore_boost_k4_2123_tau1': ArmSpec(
        **_REF, explore_noise = 2.0, explore_anneal_frac = 0.5, s0_assoc_mult = 4.0
    ),
    'warm_explore_k4_2123_tau1': ArmSpec(
        **_REF, gate_warm_frac = 0.25, explore_noise = 2.0, explore_anneal_frac = 0.5
    ),
    'all3_k4_2123_tau1': ArmSpec(
        **_REF, gate_warm_frac = 0.25, explore_noise = 2.0, explore_anneal_frac = 0.5, s0_assoc_mult = 4.0
    ),
    # --- dev-only round 2 (after round 1: constant boost wrecked BPB/recall; warm helped all 3 seeds) ---
    'warm50_k4_2123_tau1': ArmSpec(**_REF, gate_warm_frac = 0.5),
    'warm_lowexp_k4_2123_tau1': ArmSpec(
        **_REF, gate_warm_frac = 0.25, explore_noise = 1.0, explore_anneal_frac = 0.25
    ),
    'boostsched_k4_2123_tau1': ArmSpec(**_REF, s0_assoc_mult = 3.0, s0_assoc_anneal_frac = 0.5),
    'warm_boostsched_k4_2123_tau1': ArmSpec(
        **_REF, gate_warm_frac = 0.25, s0_assoc_mult = 3.0, s0_assoc_anneal_frac = 0.5
    ),
}
REGIME_SPECS = ARM_SPECS
REGIME_ORDER: tuple[str, ...] = tuple(ARM_SPECS.keys())
INTERVENTION_ARMS: tuple[str, ...] = (
    'warm_k4_2123_tau1',
    'warm50_k4_2123_tau1',
    'warm_explore_k4_2123_tau1',
)
REFERENCE_ARM = 'pair_lnh0_k4_2123_tau1'
DECOUPLED_REGIMES: tuple[str, ...] = tuple(r for r, s in ARM_SPECS.items() if s.objective != 'e2e')

# Confirmatory matrix (6 cells x 8 seeds = 48 held-out cell-seeds).
FOCUSED_CELL_PAIRS: tuple[tuple[str, str], ...] = (
    (BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
    (BACKBONE_EARLY_KV, 'e2e_k1'),
    (BACKBONE_EARLY_KV, REFERENCE_ARM),
    (BACKBONE_EARLY_KV, 'warm_k4_2123_tau1'),
    (BACKBONE_EARLY_KV, 'warm50_k4_2123_tau1'),
    (BACKBONE_EARLY_KV, 'warm_explore_k4_2123_tau1'),
)
FOCUSED_REGIMES: frozenset[str] = frozenset(r for _, r in FOCUSED_CELL_PAIRS)

HOLM_METRICS: tuple[str, ...] = w32.HOLM_METRICS

# Exact pre-registered Holm family sizes (per metric), enforced by unit tests & prereg.
EXPECTED_FAMILY_SIZES: dict[str, int] = {
    'family_a_stabilization_vs_w32_ref': 3,
    'family_b_gap_to_e2e': 4,
    'family_c_vs_swa_baseline': 4,
}


@dataclass(frozen = True)
class W33Hyperparams(w32.W32Hyperparams):
    bound_threshold: float = BOUND_THRESHOLD
    collapse_threshold: float = COLLAPSE_THRESHOLD
    explore_key_base: int = 1000003
    assoc_row_weight_floor: float = 0.1  # rows whose max token weight exceeds this are assoc rows


def cell_key(backbone: str, regime: str) -> str:
    return f'{backbone}::{regime}'


# ---------------------------------------------------------------------------
# Seed Split, Cohort-Pinned Single-Attempt O_EXCL Lock, Atomic JSON Write
# ---------------------------------------------------------------------------


def verify_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')
    dev_set = set(DEV_SEEDS)
    held_set = set(HELDOUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')
    validation.require(PRIOR_HELDOUT_SEEDS.isdisjoint(held_set), 'W33 held-out seeds overlap a prior wave')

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
                'benchmark': 'w33_d51_d52_early_kv_stability',
                'pid': os.getpid(),
                'seeds': [int(s) for s in seeds],
                'cohort_sha': c_sha,
                'created_unix': time.time(),
            },
            handle,
        )
        handle.write('\n')
    return lock_path


_NAME_MAX = 255
_PATH_MAX = 4095  # Linux PATH_MAX is 4096 INCLUDING the trailing NUL, so at most 4095 usable bytes
_TMP_PREFIX = '.w33tmp.'  # 8 bytes; + 16 hex chars = a fixed 24-byte sibling temp basename
_TMP_HEX_CHARS = 16
_PLAIN_PATH = type(Path())  # concrete plain Path class (PosixPath / WindowsPath); never a subclass


def _fsbytes(value: Any, what: str) -> bytes:
    """`os.fsencode` that maps an unencodable path (unpaired surrogate, ...) to `ValidationError`."""

    try:
        return os.fsencode(value)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise validation.ValidationError(f'{what} cannot be encoded as a filesystem path: {exc}') from exc


def _fixed_tmp_name() -> str:
    """Fixed-width (24-byte) sibling temp basename, independent of PID, time and the target name."""

    return f'{_TMP_PREFIX}{secrets.token_hex(_TMP_HEX_CHARS // 2)}'


def _reject_overlong_component(raw: Path, what: str) -> None:
    """Reject any path component longer than `NAME_MAX` bytes (`ENAMETOOLONG`), even under a missing parent.

    `lstat` cannot see such a component once an earlier prefix is missing (the kernel stops at the first
    `ENOENT`), so it is also checked lexically; the `lstat` walk still covers every other `OSError`.
    """

    for part in raw.parts:
        if len(_fsbytes(part, what)) > _NAME_MAX:
            raise validation.ValidationError(f'{what} has a path component longer than {_NAME_MAX} bytes: {raw}')


def _reject_overlong_path(raw: Path, what: str) -> None:
    """Reject a raw or absolute path longer than `_PATH_MAX` bytes (`ENAMETOOLONG`), before any disk work."""

    try:
        absolute = os.path.abspath(os.fspath(raw))
    except (OSError, ValueError, TypeError) as exc:
        raise validation.ValidationError(f'{what} is not usable: {exc}') from exc
    for label, candidate in (('raw', os.fspath(raw)), ('absolute', absolute)):
        if len(_fsbytes(candidate, what)) > _PATH_MAX:
            raise validation.ValidationError(f'{what} {label} path is longer than {_PATH_MAX} bytes')


def _reject_unusable_sibling_tmp(raw: Path, what: str) -> None:
    """Pre-lock: the worst-case fixed sibling temp path must fit `_PATH_MAX` and `lstat` as `ENOENT`."""

    try:
        probe = raw.with_name(_TMP_PREFIX + '0' * _TMP_HEX_CHARS)
    except ValueError as exc:
        raise validation.ValidationError(f'{what} has no usable file name: {raw}') from exc
    _reject_overlong_path(probe, f'{what} sibling temp file')
    try:
        os.lstat(str(probe))
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            return
        raise validation.ValidationError(
            f'{what} sibling temp file {probe} is not usable ({exc.strerror or exc})'
        ) from exc
    except ValueError as exc:
        raise validation.ValidationError(f'{what} sibling temp file {probe} is not usable') from exc


def resolve_pinned_lock(lock: Path | str) -> Path:
    """Return the canonical held-out lock path, or raise `ValidationError` if `lock` is not it.

    Fail-closed, before any lock or dispatch work, and touching nothing on disk but `lstat`:

    * any `..` component of the raw path is rejected outright (no lexical or resolved reinterpretation);
    * every prefix of the raw path is `lstat`-ed: a symlink at any component, or any `OSError` other than
      "does not exist" (e.g. `ELOOP` from a symlink cycle), is rejected, so a cycle such as
      `a -> b -> a` can never be silently skipped by `Path.resolve()`;
    * the filesystem-resolved path must equal the resolved canonical path.

    Cyclic symlinks, embedded NULs and non-path inputs are "not the canonical path", never a raw traceback.
    """

    canonical = Path(DEFAULT_HELDOUT_LOCK)
    try:
        raw = Path(os.fspath(lock))
        if '\x00' in str(raw):
            raise ValueError('embedded NUL in lock path')
        _fsbytes(str(raw), 'held-out lock')
        if '..' in raw.parts:
            raise validation.ValidationError(
                f"held-out lock must be the canonical path (no '..' components allowed), got {lock}"
            )
        _reject_overlong_component(raw, 'held-out lock')
        _reject_overlong_path(raw, 'held-out lock')
        prefixes = [*reversed(raw.parents), raw]
        for prefix in prefixes:
            try:
                st = os.lstat(str(prefix))
            except OSError as exc:
                if exc.errno == errno.ENOENT:
                    continue  # missing prefix: keep lstat-ing EVERY descendant through the leaf
                raise  # ENOTDIR / ELOOP / ENAMETOOLONG / ... fall to the handler below
            if stat.S_ISLNK(st.st_mode) or os.path.islink(str(prefix)):
                raise validation.ValidationError(
                    f'held-out lock must be the canonical path (no symlink components allowed; {prefix}), got {lock}'
                )
        same = raw.resolve() == canonical.resolve()
    except validation.ValidationError:
        raise
    except (RuntimeError, OSError, ValueError, TypeError):
        same = False
    validation.require(
        same,
        f'held-out lock must be the canonical path {canonical}, got {lock}',
    )
    return canonical


def reject_out_path_overlapping_lock(out_path: Any, lock_path: Path | str) -> Path | None:
    """Validate the held-out output path against the lock path, before any lock is created.

    Fail-closed (`ValidationError`), touching nothing on disk but `lstat`:

    * any `..` component of the RAW `out_path` is rejected (so `<lock>/../x.json` can never be
      reinterpreted as a sibling of the lock by `abspath` / `realpath` while the writer opens the raw path);
    * every prefix of the raw path is `lstat`-ed: an existing entry at `out_path` (including a dangling
      symlink), a symlink at any component, or any `OSError` other than `ENOENT` (`ENOTDIR` non-directory
      ancestor, `ELOOP`, ...) is rejected;
    * `out_path` must not equal, sit inside, or contain `lock_path`, compared lexically (`abspath`) and
      filesystem-resolved (`realpath`).

    Returns the normalized validated `Path` (what the JSON writer must open), or `None` when `out_path`
    is `None` (no output file).
    """

    if out_path is None:
        return None
    try:
        out_raw = os.fspath(out_path)
        lock_raw = os.fspath(lock_path)
        if '\x00' in str(out_raw) or '\x00' in str(lock_raw):
            raise ValueError('embedded NUL in path')
        raw = Path(out_raw)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise validation.ValidationError(f'cannot compare output path {out_path!r} with the lock path') from exc
    validation.require(
        '..' not in raw.parts,
        f"held-out output path must not contain '..' components, got {out_path}",
    )
    _fsbytes(str(raw), 'held-out output path')
    _fsbytes(str(lock_raw), 'held-out lock path')
    _reject_overlong_component(raw, 'held-out output path')
    _reject_overlong_path(raw, 'held-out output path')
    _reject_unusable_sibling_tmp(raw, 'held-out output path')  # BEFORE any lock, directory or temp file
    for prefix in [*reversed(raw.parents), raw]:
        try:
            st = os.lstat(str(prefix))
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                continue  # missing prefix: keep lstat-ing EVERY descendant through the leaf
            raise validation.ValidationError(
                f'held-out output path {out_path} is not usable ({prefix}: {exc.strerror or exc})'
            ) from exc
        except ValueError as exc:
            raise validation.ValidationError(f'held-out output path {out_path!r} is not usable') from exc
        if stat.S_ISLNK(st.st_mode) or os.path.islink(str(prefix)):
            raise validation.ValidationError(
                f'held-out output path must not contain symlink components ({prefix}), got {out_path}'
            )
        validation.require(
            prefix != raw,
            f'refusing to run held_out: output path already exists at {out_path}',
        )
    try:
        views = (
            (Path(os.path.abspath(out_raw)), Path(os.path.abspath(lock_raw))),
            (Path(os.path.realpath(out_raw)), Path(os.path.realpath(lock_raw))),
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise validation.ValidationError(f'cannot compare output path {out_path!r} with the lock path') from exc
    for out_p, lock_p in views:
        overlap = out_p == lock_p or lock_p in out_p.parents or out_p in lock_p.parents
        validation.require(
            not overlap,
            f'held-out output path {out_path} must not equal, sit inside, or contain the lock path {lock_path}',
        )
    return raw


def write_json_excl(out_path: Path, payload: dict[str, Any]) -> Path:
    """Publish strict RFC 8259 JSON atomically: temp file, `fsync`, then no-overwrite `os.link`.

    `allow_nan = False`: a non-finite float raises (`ValueError`) instead of emitting `NaN`/`Infinity`.
    A serialization failure or an existing target leaves no (new) target file behind, and the temp file
    is always removed.
    """

    out_path = Path(out_path)
    tmp_path = out_path.with_name(_fixed_tmp_name())
    _reject_overlong_path(out_path, 'output file')
    _reject_overlong_path(tmp_path, 'output sibling temp file')
    out_path.parent.mkdir(parents = True, exist_ok = True)
    if out_path.exists():
        raise validation.ValidationError(f'refusing to overwrite existing output file at {out_path}')
    # Short fixed-length sibling name, independent of `out_path.name`, so a valid 255-byte basename can
    # never fail with `ENAMETOOLONG` after the lock has been acquired.
    try:
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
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
        try:
            os.unlink(str(tmp_path))
        except FileNotFoundError:
            pass
    return out_path


def json_safe(obj: Any) -> Any:
    """Recursively map `NaN` -> `None` (JSON `null`) so inapplicable fields serialize as strict JSON.

    Applied only at the output boundary (after every statistic has been computed from the raw rows),
    so no statistic changes. `+-Inf` is left untouched and makes `allow_nan = False` raise loudly.
    """

    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Parameter Matching (<= 2.00% inference-backbone spread)
# ---------------------------------------------------------------------------


def estimate_params(config: Config, vocab: int = 257) -> int:
    return w32.estimate_params(config, vocab = vocab)


def build_backbone_configs(
    hp: w32.W32Hyperparams | None = None,
    backbones: Sequence[str] = BACKBONE_ORDER,
) -> dict[str, Config]:
    """Parameter-matched 8-layer configs (`<= 2.00%` spread); identical to Wave 32 (no new params)."""

    hp = hp if hp is not None else W33Hyperparams()
    return w32.build_backbone_configs(hp, backbones = backbones)


stage_mem_bytes = w32.stage_mem_bytes
kv_bank_mem_bytes = w32.kv_bank_mem_bytes
rms_norm = w32.rms_norm
forward_staged_batched = w32.forward_staged_batched


def max_abs_upstream_gradient(grads: Sequence[Any], num_stages: int) -> float:
    """Exact elementwise `max(|g|)` over every upstream-stage (`0 .. num_stages - 2`) gradient leaf.

    Hardened replacement for the frozen Wave 32 check, which accumulated `sum(g * g)` in float32: a
    genuine gradient entry below `~1e-23` squares to `0.0` (float32 underflow; `1e-30 ** 2 == 1e-60`),
    so a small-but-real leak would have been reported as `0.0`. Here the magnitude is taken without
    squaring, and any `NaN` / `+-Inf` entry is rejected explicitly (`mx.isnan` / `mx.isinf`, evaluated
    before `mx.max`, because `NaN` comparisons are `False` and could otherwise let a corrupted
    gradient pass as `0.0`).
    """

    validation.require(num_stages >= 2, 'cross-stage gradient check requires K >= 2')
    probes: list[tuple[mx.array, mx.array, mx.array]] = []
    for s in range(num_stages - 1):
        for _, g in tree_flatten(grads[s]):
            if int(g.size) == 0:
                continue
            g32 = g.astype(mx.float32)
            probes.append((mx.any(mx.isnan(g32)), mx.any(mx.isinf(g32)), mx.max(mx.abs(g32))))
    if not probes:
        return 0.0
    mx.eval([x for trio in probes for x in trio])
    max_abs = 0.0
    for has_nan, has_inf, m in probes:
        validation.require(
            not bool(has_nan.item()) and not bool(has_inf.item()),
            'non-finite (NaN/Inf) upstream gradient in cross-stage check',
        )
        max_abs = max(max_abs, float(m.item()))
    return max_abs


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
    """Return `max(|g|)` over all upstream-stage gradients of the final stage's loss (`detach_boundaries=True`).

    Must be exact `0.0` for every decoupled `K >= 2` regime; raises `ValidationError` on `NaN`/`+-Inf`.
    Unlike `w32.verify_zero_cross_stage_gradient` (max of per-stage float32 *squared* norms), the value
    is an elementwise max-abs and cannot underflow to `0.0`.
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

    try:
        _, grads = mx.value_and_grad(_final_loss)(stage_params)
    finally:
        model.update(d51_k._merge_k_stage_params(stage_params))
    return max_abs_upstream_gradient(grads, num_stages)
evaluate_model = w32.evaluate_model
holm_adjust = w32.holm_adjust


# ---------------------------------------------------------------------------
# Stage-0 Salience Interventions (training-only, Stage-0-internal)
# ---------------------------------------------------------------------------


def salience_kv_forward(
    block: SalienceKVSWABlock,
    x: mx.array,
    *,
    gate_stopgrad: bool = False,
    select_noise: mx.array | None = None,
) -> mx.array:
    """`salience_kv.batched_forward` with two optional training-time Stage-0 controls.

    With `gate_stopgrad = False` and `select_noise = None` this is bit-identical to
    `tmt.model.salience_kv.batched_forward`. `select_noise (B, T)` perturbs only the (already
    stop-gradient) *selection* score; `gate_stopgrad` blocks gradient through the additive gate.
    """

    validation.require(block.mode == MODE_SALIENCE, 'w33 salience forward requires MODE_SALIENCE')
    bsz, seq_len = int(x.shape[0]), int(x.shape[1])
    window, slots, heads, head_dim = block.window, block.slots, block.num_heads, block.head_dim

    normed = block.norm(x)
    normed_prev = mx.concatenate(
        [mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1
    )
    q = block.q_proj(normed).reshape((bsz, seq_len, heads, head_dim))
    k_flat = block.k_proj(normed) + block.k_prev_proj(normed_prev)
    v_flat = block.v_proj(normed)

    lags = mx.arange(window, dtype = mx.int32)
    pos = mx.arange(seq_len, dtype = mx.int32)
    src = pos[:, None] - lags[None, :]
    local_valid = (src >= 0).astype(x.dtype)
    src = mx.maximum(src, 0)
    k_local = k_flat.reshape((bsz, seq_len, heads, head_dim))[:, src]
    v_local = v_flat.reshape((bsz, seq_len, heads, head_dim))[:, src]

    scale = 1.0 / math.sqrt(float(head_dim))
    local_scores = (
        mx.sum(q[:, :, None, :, :] * k_local, axis = -1) * scale
        + mx.transpose(block.rel_bias)[None, None, :, :]
    )

    score = block.salience(normed, normed_prev)
    sel_score = mx.stop_gradient(score)
    if select_noise is not None:
        sel_score = sel_score + select_noise
    index, valid = salience_selection(sel_score, window, slots)
    mem_k_flat, mem_v_flat = _gather_tokens(k_flat, index), _gather_tokens(v_flat, index)
    gate_src = mx.stop_gradient(score) if gate_stopgrad else score
    gate = mx.take_along_axis(gate_src, index.reshape((bsz, seq_len * slots)), axis = 1).reshape(
        (bsz, seq_len, slots)
    )
    mem_valid = valid.astype(x.dtype)
    mem_extra = block.mem_bias[None, None, None, :] + log_sigmoid(gate)[..., None]

    mem_k = mem_k_flat.reshape((bsz, seq_len, slots, heads, head_dim))
    mem_v = mem_v_flat.reshape((bsz, seq_len, slots, heads, head_dim))
    mem_scores = mx.sum(q[:, :, None, :, :] * mem_k, axis = -1) * scale + mem_extra

    scores = mx.concatenate([local_scores, mem_scores], axis = 2)
    mask = mx.concatenate(
        [mx.broadcast_to(local_valid[None], (bsz, seq_len, window)), mem_valid], axis = 2
    )[..., None]
    masked = mx.where(mask > 0.5, scores, mx.array(NEG, dtype = scores.dtype))
    weights = mx.softmax(masked, axis = 2) * mask
    weights = weights / mx.maximum(mx.sum(weights, axis = 2, keepdims = True), 1e-12)

    values = mx.concatenate([v_local, mem_v], axis = 2)
    ctx = mx.sum(weights[..., None] * values, axis = 2).reshape((bsz, seq_len, heads * head_dim))
    pred = x + block.out_proj(ctx)
    return pred + block.silu(block.ffn(block.ffn_norm(pred)))


def stage0_control(arm: ArmSpec, step_idx: int, n_steps: int) -> tuple[bool, float]:
    """Return `(gate_stopgrad, noise_scale)` for training step `step_idx` of `n_steps`."""

    warm_steps = int(round(arm.gate_warm_frac * n_steps))
    anneal_steps = int(round(arm.explore_anneal_frac * n_steps))
    gate_sg = step_idx < warm_steps
    if arm.explore_noise > 0.0 and anneal_steps > 0 and step_idx < anneal_steps:
        scale = arm.explore_noise * (1.0 - step_idx / float(anneal_steps))
    else:
        scale = 0.0
    return gate_sg, float(scale)


def stage0_assoc_mult(arm: ArmSpec, step_idx: int, n_steps: int) -> float:
    """Stage-0 assoc-row loss multiplier at `step_idx` (constant, or linearly decayed to `1`)."""

    if arm.s0_assoc_mult == 1.0:
        return 1.0
    anneal_steps = int(round(arm.s0_assoc_anneal_frac * n_steps))
    if anneal_steps <= 0:
        return float(arm.s0_assoc_mult)
    if step_idx >= anneal_steps:
        return 1.0
    return float(1.0 + (arm.s0_assoc_mult - 1.0) * (1.0 - step_idx / float(anneal_steps)))


def assoc_row_multiplier(weights: mx.array, mult: float, floor: float) -> mx.array:
    """`(B, 1)` row multipliers: `mult` for associative-recall rows (max token weight `> floor`)."""

    is_assoc = (mx.max(weights, axis = 1) > floor).astype(weights.dtype)
    return (1.0 + (mult - 1.0) * is_assoc)[:, None]


def _block_forward(
    blk: Any,
    x: mx.array,
    enc: mx.array,
    causal_mask: mx.array,
    dist: mx.array,
    nonneg_dist: mx.array,
    *,
    gate_sg: bool,
    noise: mx.array | None,
) -> mx.array:
    if isinstance(blk, SalienceKVSWABlock) and (gate_sg or noise is not None):
        return salience_kv_forward(blk, x, gate_stopgrad = gate_sg, select_noise = noise)
    return w31.forward_block_batched(blk, x, enc, causal_mask, dist, nonneg_dist)


# ---------------------------------------------------------------------------
# Decoupled Trainer (exact 0.0 cross-stage backward gradient, tau = 1)
# ---------------------------------------------------------------------------


def _run_decoupled_w33(
    model: Model,
    config: Config,
    batches: Sequence[Sequence[Any]],
    hp: W33Hyperparams,
    arm: ArmSpec,
    seed: int,
) -> dict[str, Any]:
    """`w32._run_decoupled_zero_grad` plus the three Stage-0-internal interventions.

    With every intervention off this reproduces the Wave 32 trainer step-for-step (unit-tested).
    """

    partition = arm.partition
    stale_tau = arm.tau
    rear_h0_alpha = arm.rear_h0_alpha
    rear_h0_norm = arm.rear_h0_norm
    num_stages = len(partition)
    validation.require(num_stages >= 2, 'decoupled runner needs K >= 2')
    validation.require(stale_tau >= 0, f'stale_tau must be >= 0, got {stale_tau}')

    bounds = d51_k._partition_bounds(partition, len(model.blocks))
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = w32._make_lr_schedule(hp)
    n_steps = len(batches)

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
    cross_stage_grad_max_abs = 0.0
    cross_stage_checked_steps = 0
    cross_stage_leak_steps = 0
    stage0_gate_sg_steps = 0
    stage0_noise_steps = 0
    train_head_params = sum(d51_k._count_trainable_params(c) for c in local_ces if c is not None)

    tail_start = max(0, int(0.75 * n_steps))
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        seq_len = int(in_ids.shape[1])
        bsz_now = int(in_ids.shape[0])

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
        cross_stage_grad_max_abs = max(cross_stage_grad_max_abs, g_leak)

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

        # Stage-0-internal controls for this step (never visible to later stages).
        gate_sg, noise_scale = stage0_control(arm, step_idx, n_steps)
        noise_arr: mx.array | None = None
        if noise_scale > 0.0:
            key = mx.random.key(int(seed) * hp.explore_key_base + step_idx * 7919 + 17)
            noise_arr = noise_scale * mx.random.gumbel(shape = (bsz_now, seq_len), key = key)
            stage0_noise_steps += 1
        if gate_sg:
            stage0_gate_sg_steps += 1
        mult_now = stage0_assoc_mult(arm, step_idx, n_steps)
        row_mult = (
            assoc_row_multiplier(weights, mult_now, hp.assoc_row_weight_floor)
            if mult_now != 1.0
            else None
        )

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
                    stage_gate_sg, stage_noise = gate_sg, noise_arr
                    stage_w = weights * row_mult if row_mult is not None else weights
                else:
                    enc_local = enc_sg
                    x = h_sg[_s - 1]
                    stage_gate_sg, stage_noise = False, None
                    stage_w = weights
                for offset, blk_p in enumerate(st['blocks']):
                    blk = model.blocks[_start + offset]
                    blk.update(blk_p)
                    x = _block_forward(
                        blk,
                        x,
                        enc_local,
                        causal_mask,
                        dist,
                        nonneg_dist,
                        gate_sg = stage_gate_sg,
                        noise = stage_noise,
                    )

                if _s == num_stages - 1:
                    if rear_h0_alpha != 0.0:
                        h0_r = rms_norm(h_sg[0], eps = hp.rms_norm_eps) if rear_h0_norm else h_sg[0]
                        x = x + mx.array(rear_h0_alpha, dtype = x.dtype) * h0_r
                    model.decoder.update(st['decoder'])
                    return d51_k._weighted_ce(model.decoder.decode(x), tgt_ids, stage_w)

                assert _local_ce is not None
                _local_ce.update(b_in['aux'])
                return d51_k._weighted_ce(_local_ce(x), tgt_ids, stage_w)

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
        partition, steps = n_steps, tau = stale_tau, uses_bridge = False
    )
    return {
        'train_tokens': total_tokens,
        'train_updates': n_steps,
        'sync_steps': 0,
        'decoupled_steps': n_steps,
        'sync_fraction': 0.0,
        'cross_stage_grad_max_abs': cross_stage_grad_max_abs,
        # LEGACY NAME (frozen held-out JSON used it for a float32 sum-of-squares); now an alias of
        # `cross_stage_grad_max_abs` (elementwise max |g|). Prefer `cross_stage_grad_max_abs`.
        'cross_stage_grad_max_sq_norm': cross_stage_grad_max_abs,
        'cross_stage_checked_steps': cross_stage_checked_steps,
        'cross_stage_leak_steps': cross_stage_leak_steps,
        'stage0_gate_sg_steps': stage0_gate_sg_steps,
        'stage0_noise_steps': stage0_noise_steps,
        'train_head_params': int(train_head_params),
        'trainer_lag_impl': 'lagged_weight_recomputation' if stale_tau > 0 else 'none',
        'sim_schedule_kind': 'analytic_discrete_event_dag',
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'stale_boundary_drift_mse': (
            sum(stale_drift_hist) / max(len(stale_drift_hist), 1) if stale_drift_hist else 0.0
        ),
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
# Stage-0 Binding Diagnostics (digit-vs-filler salience gap)
# ---------------------------------------------------------------------------


def salience_digit_gap(model: Model, datasets: dict[str, Any], span: int) -> dict[str, float]:
    """Mean eligible-token salience of value digits (`'1'..'4'`) vs non-digits on eval probes.

    Returns `{'digit_mean', 'nondigit_mean', 'gap', 'value_rank_mean'}`; only defined when block 0
    is a `SalienceKVSWABlock` (otherwise all `nan`).
    """

    nan = float('nan')
    blk = model.blocks[0]
    if not isinstance(blk, SalienceKVSWABlock):
        return {'digit_mean': nan, 'nondigit_mean': nan, 'gap': nan, 'value_rank_mean': nan}
    probes = datasets['eval_assoc'][span]
    max_len = max(len(p) for _, p, _ in probes)
    rows = [list(p) + [0] * (max_len - len(p)) for _, p, _ in probes]
    ids = mx.array(rows, dtype = mx.int32)
    enc = model.encoder.embed(ids)
    normed = blk.norm(enc)
    prev = mx.concatenate(
        [mx.zeros((normed.shape[0], 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1
    )
    scores = blk.salience(normed, prev)
    mx.eval(scores)
    sc = scores.tolist()
    digit: list[float] = []
    other: list[float] = []
    ranks: list[int] = []
    for i, (_, prompt, _) in enumerate(probes):
        ans = len(prompt) - 1
        eligible = range(0, ans - blk.window + 1)
        vp = ans - span
        for j in eligible:
            (digit if 49 <= prompt[j] <= 52 else other).append(sc[i][j])
        if vp in eligible:
            ranks.append(sum(1 for j in eligible if sc[i][j] > sc[i][vp]))
    d_mean = sum(digit) / len(digit) if digit else nan
    o_mean = sum(other) / len(other) if other else nan
    return {
        'digit_mean': d_mean,
        'nondigit_mean': o_mean,
        'gap': d_mean - o_mean,
        'value_rank_mean': sum(ranks) / len(ranks) if ranks else nan,
    }


# ---------------------------------------------------------------------------
# Single Cell & Multi-Seed Runner
# ---------------------------------------------------------------------------


def run_cell(
    backbone: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: W33Hyperparams,
) -> dict[str, Any]:
    validation.require(backbone in BACKBONE_STACKS, f'unknown backbone {backbone!r}')
    validation.require(regime in ARM_SPECS, f'unknown regime {regime!r}')
    arm = ARM_SPECS[regime]

    model = build_stack_model(config, model_seed = seed)
    n_params = d51_k._count_trainable_params(model)
    batches = datasets['batches']

    if arm.objective == 'e2e':
        stats = dict(w32._run_e2e_k1(model, batches, hp))
        # Inapplicable (no cross-stage check under E2E): NaN here, `null` in the JSON output.
        stats['cross_stage_grad_max_abs'] = float('nan')
        eval_partition = (len(model.blocks),)
        eval_alpha = 0.0
        eval_norm = False
    else:
        stats = _run_decoupled_w33(model, config, batches, hp, arm, seed)
        eval_partition = arm.partition if arm.rear_h0_alpha != 0.0 else (len(model.blocks),)
        eval_alpha = arm.rear_h0_alpha
        eval_norm = arm.rear_h0_norm

    ev = evaluate_model(
        model,
        datasets,
        hp,
        partition = eval_partition,
        rear_h0_alpha = eval_alpha,
        rear_h0_norm = eval_norm,
    )
    gap48 = salience_digit_gap(model, datasets, 48)
    beyond = float(ev['recall_beyond'])
    return {
        'cell': cell_key(backbone, regime),
        'backbone': backbone,
        'regime': regime,
        'objective': arm.objective,
        'rear_h0_norm': eval_norm,
        'rear_h0_alpha': eval_alpha,
        'gate_warm_frac': arm.gate_warm_frac,
        'explore_noise': arm.explore_noise,
        'explore_anneal_frac': arm.explore_anneal_frac,
        's0_assoc_mult': arm.s0_assoc_mult,
        's0_assoc_anneal_frac': arm.s0_assoc_anneal_frac,
        'k': len(arm.partition),
        'partition': list(arm.partition),
        'tau': arm.tau,
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        'block_stack': list(config['block_stack']),
        'sal_digit_gap': gap48['gap'],
        'sal_value_rank_mean': gap48['value_rank_mean'],
        'bound': bool(beyond >= hp.bound_threshold),
        'collapsed': bool(beyond <= hp.collapse_threshold),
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
            f"[seed={seed} {backbone:16s} {regime:26s}] "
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
# Statistics (exact df = n - 1 paired-t, per-metric Holm AND pooled-family Holm)
# ---------------------------------------------------------------------------


def _family_specs() -> dict[str, tuple[tuple[str, str, str], ...]]:
    ek = BACKBONE_EARLY_KV
    ref = cell_key(ek, REFERENCE_ARM)
    e2e = cell_key(ek, 'e2e_k1')
    swa = cell_key(BACKBONE_SWA, 'local_ce_k4_1124_tau1')
    short = {
        'warm_k4_2123_tau1': 'warm25',
        'warm50_k4_2123_tau1': 'warm50',
        'warm_explore_k4_2123_tau1': 'warm_explore',
    }

    fam_a = tuple(
        (cell_key(ek, a), ref, f'{short[a]} - w32_ref_2123') for a in INTERVENTION_ARMS
    )
    fam_b = (
        (ref, e2e, 'early: w32_ref_2123 - e2e_k1'),
        *((cell_key(ek, a), e2e, f'early: {short[a]} - e2e_k1') for a in INTERVENTION_ARMS),
    )
    fam_c = (
        (ref, swa, 'w32_ref_2123 vs swa_1124'),
        *((cell_key(ek, a), swa, f'{short[a]} vs swa_1124') for a in INTERVENTION_ARMS),
    )
    return {
        'family_a_stabilization_vs_w32_ref': fam_a,
        'family_b_gap_to_e2e': fam_b,
        'family_c_vs_swa_baseline': fam_c,
    }


def binding_counts(
    by_cell: dict[str, dict[int, dict[str, Any]]],
    cell: str,
    seeds: Sequence[int],
    hp: W33Hyperparams,
) -> dict[str, Any]:
    vals = [float(by_cell[cell][int(s)]['recall_beyond']) for s in seeds]
    return {
        'n': len(vals),
        'n_bound': sum(1 for v in vals if v >= hp.bound_threshold),
        'n_collapsed': sum(1 for v in vals if v <= hp.collapse_threshold),
        'n_middle': sum(1 for v in vals if hp.collapse_threshold < v < hp.bound_threshold),
        'bound_threshold': hp.bound_threshold,
        'collapse_threshold': hp.collapse_threshold,
        'per_seed_beyond': {str(int(s)): v for s, v in zip(seeds, vals)},
    }


def summarize_results(
    runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    backbones: Sequence[str],
    regimes: Sequence[str],
    hp: W33Hyperparams | None = None,
) -> dict[str, Any]:
    hp = hp if hp is not None else W33Hyperparams()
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
        'sal_digit_gap',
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

    def _finite(v: float) -> bool:
        return not math.isnan(v)

    def _num(v: Any) -> float:
        return float('nan') if v is None else float(v)

    cells_summary: dict[str, Any] = {}
    param_counts: dict[str, int] = {}
    for ck, seed_map in by_cell.items():
        sample = seed_map[int(seeds[0])]
        param_counts[sample['backbone']] = int(sample['params'])
        metrics: dict[str, dict[str, float]] = {}
        for k in scalar_keys + optional_keys:
            if k in sample:
                col = [_num(seed_map[int(s)][k]) for s in seeds]
                if k == 'sal_digit_gap' and not all(_finite(v) for v in col):
                    continue
                metrics[k] = w31._mean_sd(col)
        cross_vals = [
            v
            for v in (_num(seed_map[int(s)].get('cross_stage_grad_max_abs', seed_map[int(s)].get(
                'cross_stage_grad_max_sq_norm'))) for s in seeds)
            if not math.isnan(v)
        ]
        cells_summary[ck] = {
            'backbone': sample['backbone'],
            'regime': sample['regime'],
            'objective': sample['objective'],
            'rear_h0_norm': sample['rear_h0_norm'],
            'rear_h0_alpha': sample['rear_h0_alpha'],
            'gate_warm_frac': sample['gate_warm_frac'],
            'explore_noise': sample['explore_noise'],
            'explore_anneal_frac': sample['explore_anneal_frac'],
            's0_assoc_mult': sample['s0_assoc_mult'],
            's0_assoc_anneal_frac': sample['s0_assoc_anneal_frac'],
            'k': sample['k'],
            'partition': sample['partition'],
            'tau': sample['tau'],
            'dim': sample['dim'],
            'params': sample['params'],
            'trainer_lag_impl': sample['trainer_lag_impl'],
            'sim_schedule_kind': sample['sim_schedule_kind'],
            'cross_stage_grad_max_abs': max(cross_vals) if cross_vals else None,
            'cross_stage_grad_max_sq_norm': max(cross_vals) if cross_vals else None,  # legacy alias
            'cross_stage_checked_steps': sum(
                int(seed_map[int(s)]['cross_stage_checked_steps']) for s in seeds
            ),
            'cross_stage_leak_steps': sum(
                int(seed_map[int(s)]['cross_stage_leak_steps']) for s in seeds
            ),
            'train_updates_total': sum(int(seed_map[int(s)]['train_updates']) for s in seeds),
            'train_head_params': int(sample['train_head_params']),
            'total_train_params': int(sample['params']) + int(sample['train_head_params']),
            'binding': binding_counts(by_cell, ck, seeds, hp),
            'metrics': metrics,
        }

    min_p = min(param_counts.values())
    max_p = max(param_counts.values())
    param_spread = (max_p - min_p) / float(min_p) if min_p > 0 else 0.0
    total_train = [int(c['total_train_params']) for c in cells_summary.values()]
    total_train_param_spread = (
        (max(total_train) - min(total_train)) / float(min(total_train)) if total_train else 0.0
    )

    paired_families: dict[str, dict[str, list[dict[str, Any]]]] = {}
    family_sizes: dict[str, int] = {}
    for fam_name, specs in _family_specs().items():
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


def _exact_equal(a: Any, b: Any) -> bool:
    """Equality that also requires identical concrete types (`200.0 != 200`, `True != 1`), recursively."""

    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_exact_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _guard_heldout_call(
    hp: Any,
    seeds: Any,
    cell_pairs: Any,
    workers: Any,
    lock_path: Any,
    out_path: Any,
) -> tuple[Path, tuple[int, ...], tuple[tuple[str, str], ...], Path | None]:
    """Direct-Python held-out guards (mirrors the CLI). Touches nothing on disk but `lstat`.

    Returns `(canonical_lock, seeds, cell_pairs, out_checked)` where `seeds` / `cell_pairs` are immutable
    `tuple` snapshots and `out_checked` is the fresh plain `Path` (or `None`), all materialized exactly once
    here; callers must use these, never the original arguments, so a stateful container or `Path`
    subclass can never change after validation.
    """

    canonical_lock = resolve_pinned_lock(lock_path)
    if out_path is None:
        out_fresh: Path | None = None
    else:
        validation.require(
            type(out_path) is str or type(out_path) is _PLAIN_PATH,
            f'held-out mode requires out_path to be exactly a str or Path, got {type(out_path).__name__}',
        )
        out_fresh = Path(os.fspath(out_path))  # converted exactly ONCE, into a fresh plain Path
    out_checked = reject_out_path_overlapping_lock(out_fresh, canonical_lock)

    if hp is not None:
        default = W33Hyperparams()
        validation.require(
            type(hp) is W33Hyperparams, f'held-out mode requires exact W33Hyperparams, got {type(hp).__name__}'
        )
        bad = [
            f.name for f in fields(W33Hyperparams)
            if not _exact_equal(getattr(hp, f.name), getattr(default, f.name))
        ]
        validation.require(not bad, f'held-out mode requires the frozen hyperparameters; mismatched: {bad}')

    # Container types first, then immutable snapshots, and only THEN element types / lengths on the
    # snapshots, so a mutable caller list can never change between validation and use.
    if seeds is None:
        seeds_snap: tuple[int, ...] = HELDOUT_SEEDS
    else:
        validation.require(
            type(seeds) is tuple or type(seeds) is list,
            f'held-out mode requires seeds to be exactly a tuple or list, got {type(seeds).__name__}',
        )
        seeds_snap = tuple(seeds)
        validation.require(
            all(type(x) is int for x in seeds_snap) and seeds_snap == HELDOUT_SEEDS,
            f'held-out mode requires the exact frozen int seed cohort {HELDOUT_SEEDS}',
        )

    validation.require(
        type(cell_pairs) is tuple or type(cell_pairs) is list,
        f'held-out mode requires cell_pairs to be exactly a tuple or list, got {type(cell_pairs).__name__}',
    )
    outer = tuple(cell_pairs)
    validation.require(
        all(type(p) is tuple or type(p) is list for p in outer),
        'held-out mode requires every cell pair to be exactly a tuple or list',
    )
    pairs_snap = tuple(tuple(p) for p in outer)
    validation.require(
        all(len(p) == 2 and all(type(x) is str for x in p) for p in pairs_snap)
        and pairs_snap == FOCUSED_CELL_PAIRS,
        'held-out mode requires the exact frozen cell_pairs (FOCUSED_CELL_PAIRS)',
    )

    validation.require(
        type(workers) is int and workers >= 1,
        f'held-out mode requires an int workers >= 1, got {workers!r}',
    )

    if out_checked is not None and os.path.lexists(str(out_checked)):
        raise validation.ValidationError(
            f'refusing to run held_out: output file already exists at {out_checked}'
        )
    return canonical_lock, seeds_snap, pairs_snap, out_checked


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: W33Hyperparams | None = None,
    cell_pairs: Sequence[tuple[str, str]] = FOCUSED_CELL_PAIRS,
    workers: int = 1,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    out_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    if mode == 'held_out':
        # Every held-out guard runs BEFORE the lock is touched, so a rejected call can never burn the
        # single attempt (no lock file is created when any guard fails).
        lock_path, seeds, cell_pairs, out_path = _guard_heldout_call(
            hp, seeds, cell_pairs, workers, lock_path, out_path
        )
    hp = hp if hp is not None else W33Hyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    checked_seeds = verify_seed_split(seeds, mode)

    if mode == 'held_out':
        stray = sorted({r for _, r in cell_pairs} - FOCUSED_REGIMES)
        validation.require(not stray, f'held-out mode forbids non-frozen arms: {stray}')

    backbones = tuple(dict.fromkeys(b for b, _ in cell_pairs))
    regimes = tuple(dict.fromkeys(r for _, r in cell_pairs))
    configs = build_backbone_configs(hp, backbones = backbones)

    if mode == 'held_out':
        acquire_heldout_lock(lock_path, seeds = checked_seeds)

    jobs: list[tuple[Any, ...]] = [
        (s, b, r, configs[b], hp, verbose) for s in checked_seeds for b, r in cell_pairs
    ]

    t0 = time.perf_counter()
    if workers > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = workers, mp_context = ctx) as pool:
            runs = list(pool.map(_cell_worker, jobs))
    else:
        runs = [_cell_worker(j) for j in jobs]
    wall_sec = max(time.perf_counter() - t0, 1e-9)

    summary = summarize_results(runs, checked_seeds, backbones, regimes, hp)
    payload: dict[str, Any] = json_safe({
        'benchmark': 'w33_d51_d52_early_kv_stability',
        'mode': mode,
        'cohort_sha': cohort_sha(checked_seeds),
        'lock_path': str(lock_path) if mode == 'held_out' else None,
        'workers': workers,
        'wall_sec': wall_sec,
        'hyperparams': asdict(hp),
        'arms': {r: asdict(ARM_SPECS[r]) for r in regimes},
        'configs': {b: dict(cfg) for b, cfg in configs.items()},
        'runs': runs,
        'summary': summary,
    })
    if out_path is not None:
        if mode == 'held_out':
            # `out_path` is the fresh validated plain `Path` from the guard: never re-converted from the caller.
            assert out_path is not None
            write_json_excl(out_path, payload)
        else:
            p = Path(out_path)
            p.parent.mkdir(parents = True, exist_ok = True)
            p.write_text(json.dumps(payload, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8')
    return payload


__all__ = [
    'ARM_SPECS',
    'ArmSpec',
    'BACKBONE_EARLY_KV',
    'BACKBONE_ORDER',
    'BACKBONE_STACKS',
    'BACKBONE_SWA',
    'BOUND_THRESHOLD',
    'COLLAPSE_THRESHOLD',
    'DECOUPLED_REGIMES',
    'DEFAULT_HELDOUT_LOCK',
    'DEV_SEEDS',
    'EXPECTED_FAMILY_SIZES',
    'FOCUSED_CELL_PAIRS',
    'FOCUSED_REGIMES',
    'HELDOUT_ARTIFACT_DIR',
    'HELDOUT_COHORT_SHA',
    'HELDOUT_SEEDS',
    'HOLM_METRICS',
    'INTERVENTION_ARMS',
    'PRIOR_HELDOUT_SEEDS',
    'REFERENCE_ARM',
    'REGIME_ORDER',
    'REGIME_SPECS',
    'W32_HELDOUT_SEEDS',
    'W33Hyperparams',
    'acquire_heldout_lock',
    'assoc_row_multiplier',
    'binding_counts',
    'build_backbone_configs',
    'cell_key',
    'cohort_sha',
    'estimate_params',
    'evaluate_model',
    'holm_adjust',
    'json_safe',
    'max_abs_upstream_gradient',
    'reject_out_path_overlapping_lock',
    'resolve_pinned_lock',
    'run_benchmark',
    'run_cell',
    'salience_digit_gap',
    'salience_kv_forward',
    'stage0_assoc_mult',
    'stage0_control',
    'summarize_results',
    'verify_seed_split',
    'verify_zero_cross_stage_gradient',
    'write_json_excl',
]
