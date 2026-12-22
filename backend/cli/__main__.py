"""Entry point for ``python -m backend.cli``."""

import sys

from backend.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
