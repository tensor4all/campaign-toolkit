#!/usr/bin/env python3
"""Thin executable shim for `python -m campaign_toolkit.new_host_smoke`."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from campaign_toolkit.new_host_smoke import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
