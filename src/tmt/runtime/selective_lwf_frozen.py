"""Eight-night masks selected on dev seeds 11, 22, and 33."""

from tmt.runtime.selective_lwf import DUAL, HYBRID, ROLLING, Mask


MASKS = {
    ROLLING: Mask(beta = 1.0, gamma = 2.0, buffer_gap = 1.0),
    DUAL: Mask(beta = 1.0, gamma = 0.5, buffer_gap = 0.5),
    HYBRID: Mask(beta = 0.25, gamma = 2.0, buffer_gap = 1.0),
}
