"""Route a decoder residual using the observed support of a content key."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class RoutingConfig:
    strength: float
    full_support: int

    def __post_init__(self) -> None:
        if not 0 < self.strength <= 1:
            raise ValueError('routing strength must be in (0, 1]')
        if type(self.full_support) is not int or self.full_support < 1:
            raise ValueError('full support must be a positive integer')


class KeySupport:
    """Count keys from the adapter's optimizer stream, including repeated writes."""

    def __init__(self) -> None:
        self._counts: Counter[int] = Counter()

    def observe(self, keys: Iterable[int]) -> None:
        self._counts.update(keys)

    def alpha(self, keys: Iterable[int], config: RoutingConfig) -> tuple[float, ...]:
        """Leave unsupported keys at zero and ramp up with observed support."""
        return tuple(config.strength * min(1.0, self._counts[key] / config.full_support) for key in keys)
