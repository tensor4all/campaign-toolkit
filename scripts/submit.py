#!/usr/bin/env python3
"""Thin CLI shim for ``campaign_toolkit.submit`` (dry-run by default; ``--submit`` to enqueue)."""
import pathlib
import sys

TOOLKIT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(TOOLKIT_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLKIT_ROOT))

from campaign_toolkit.submit import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
