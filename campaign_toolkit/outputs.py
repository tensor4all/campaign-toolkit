"""One place where job scripts create their output directories before a long step.

A script that writes its last artefact into a subdirectory it never created loses the
whole job at the end of its long step (a build that wrote ``logs/build.meta.txt`` after
twenty minutes without ``logs/``). Every job script calls :func:`ensure_output_dirs`
before its first long step; the recorder's rehearsal calls the same function and fails
at step ``outputs`` when a directory cannot be created.
"""
from __future__ import annotations

import pathlib
import sys


class OutputDirError(RuntimeError):
    """An output directory could not be created."""


def _as_paths(paths):
    return [pathlib.Path(path) for path in paths]


def require_output_dirs(paths):
    """Return the directories after proving every one already exists."""
    directories = _as_paths(paths)
    missing = [str(path) for path in directories if not path.is_dir()]
    if missing:
        noun = "directory" if len(missing) == 1 else "directories"
        raise OutputDirError(f"output {noun} does not exist: {', '.join(missing)}")
    return directories


def ensure_output_dirs(paths):
    """Create every output directory and verify it exists before the long step runs."""
    directories = _as_paths(paths)
    for path in directories:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OutputDirError(f"cannot create output directory {path}: {exc}") from exc
    return require_output_dirs(directories)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m campaign_toolkit.outputs DIR [DIR...]", file=sys.stderr)
        return 2
    try:
        directories = ensure_output_dirs(args)
    except OutputDirError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for directory in directories:
        print(directory.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
