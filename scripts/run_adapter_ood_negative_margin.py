"""Run the Wave 24 experiment from the repository root with PYTHONPATH=./src.

    python scripts/run_adapter_ood_negative_margin.py dev --seeds 11 22 33 --workers 3 --output runs/<new>.json
    python scripts/run_adapter_ood_negative_margin.py heldout --seeds 6601 6612 6623 --workers 3 \
        --freeze <40-hex commit> --output runs/<new>.json
"""
from tmt.runtime.adapter_ood_negative_margin import main

if __name__ == '__main__':
    main()
