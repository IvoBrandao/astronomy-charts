"""Backwards-compatible entry point: `python main.py` renders the polar star charts.

Prefer `make images` or `uv run astrocharts <chart>`; see `uv run astrocharts --help`.
"""

import sys

from astrocharts.cli import main

if __name__ == "__main__":
    main(sys.argv[1:] or ["polar"])
