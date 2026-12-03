"""Wave 31 D#41 dev calibration and single-attempt held-out runner.

Usage:
  python scripts/w31_d41_run.py --mode dev --output runs/dev_w31_d41_partial_vocab_high_power.json --workers 2
  python scripts/w31_d41_run.py --mode held-out --workers 2 \\
      --lock runs/held_out_w31_d41_partial_vocab_high_power.lock \\
      --output runs/held_out_w31_d41_partial_vocab_high_power.json
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tmt.runtime.w31_d41_partial_vocab_high_power import main


if __name__ == '__main__':
    main()
