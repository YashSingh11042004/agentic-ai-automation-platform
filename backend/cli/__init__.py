"""Command-line interface for evaluation, cost estimation and cron inspection.

Run with ``python -m backend.cli --help`` from the repository root.
"""

import os
import sys

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from .commands import main  # noqa: E402

__all__ = ["main"]
