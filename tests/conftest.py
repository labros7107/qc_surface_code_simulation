"""Test configuration: make the repository root importable.

The library is imported as ``lib.surface_code...``, so the repo root has to be
on ``sys.path`` whether the tests run under pytest or as plain scripts.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
