#!/usr/bin/env python3
"""Run the Wave 39 D#41 BPE long-horizon tying benchmark."""

from __future__ import annotations

import sys

from tmt.runtime.w39_bpe_long_horizon import main

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
