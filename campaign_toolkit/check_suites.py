#!/usr/bin/env python3
"""Check suite declarations statically, in seconds, without a build or a benchmark host.

    campaign-check-suites [CAMPAIGN_ROOT | SUITE.yaml ...] [--root ROOT] [--descriptor PATH]

A campaign repository is checked through its descriptor (all suites in its `suites_dir`); a
suite file is checked against the campaign descriptor above it (or `--root`). Every problem of
every suite is printed with its file and key, and the command exits non-zero when any fails.
The rules are the shared static functions `record_run` also calls, so a suite this command
accepts is one the recorder will not refuse for a file-only reason before it builds.
"""
import argparse
import os
import pathlib
import sys

import yaml

from . import declarations


def _descriptor_above(suite_path, root_hint=None, descriptor_file=None):
    suite_path = pathlib.Path(suite_path).resolve()
    if root_hint is not None:
        return pathlib.Path(root_hint).resolve(), descriptor_file
    env_descriptor = os.environ.get("CAMPAIGN_DESCRIPTOR")
    for candidate in (suite_path.parent, *suite_path.parents):
        if (candidate / "benchmarks/campaign.yaml").is_file():
            return candidate, descriptor_file
        benchmarks = candidate / "benchmarks"
        if not benchmarks.is_dir():
            continue
        for desc in sorted(benchmarks.glob("campaign*.yaml")):
            if env_descriptor and (candidate / env_descriptor).resolve() != desc.resolve():
                continue
            try:
                data = yaml.safe_load(desc.read_text()) or {}
            except (OSError, yaml.YAMLError):
                continue
            suites_dir = data.get("suites_dir") if isinstance(data, dict) else None
            if suites_dir and (candidate / suites_dir).resolve() in suite_path.parents:
                return candidate, descriptor_file or desc.relative_to(candidate).as_posix()
        if env_descriptor:
            named = pathlib.Path(env_descriptor)
            named = named if named.is_absolute() else candidate / named
            if named.is_file():
                return candidate, descriptor_file or env_descriptor
    return None, descriptor_file


def check_targets(targets, *, root=None, descriptor_file=None, out=None) -> list:
    out = out or sys.stdout
    if not targets:
        targets = [root or os.environ.get("CAMPAIGN_ROOT") or pathlib.Path.cwd()]
    problems = []
    groups = {}
    for raw in targets:
        path = pathlib.Path(raw).resolve()
        if path.is_dir():
            key = (path, descriptor_file)
            groups.setdefault(key, []).append(None)
        elif path.is_file():
            campaign_root, desc = _descriptor_above(path, root_hint=root, descriptor_file=descriptor_file)
            if campaign_root is None:
                problems.append(f"{path}: no campaign descriptor found above this suite "
                                f"(pass --root or --descriptor)")
                continue
            key = (campaign_root, desc)
            groups.setdefault(key, []).append(path)
        else:
            problems.append(f"{path}: no such suite or campaign repository")
    for (campaign_root, desc), suite_paths in groups.items():
        if any(p is None for p in suite_paths):
            found = declarations.check(campaign_root, out=out, descriptor_file=desc,
                                       label="check-suites")
        else:
            found = declarations.check(campaign_root, out=out, suites=suite_paths,
                                       descriptor_file=desc, label="check-suites")
        problems.extend(found)
    return problems


def main(argv=None, root=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="*", help="campaign repository roots or suite declaration files")
    ap.add_argument("--root", default=None, help="campaign root for suite files (default: above the suite)")
    ap.add_argument("--descriptor", default=None, help="campaign descriptor, relative to the root or absolute")
    args = ap.parse_args(argv)
    problems = check_targets(args.paths, root=root or args.root, descriptor_file=args.descriptor)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
