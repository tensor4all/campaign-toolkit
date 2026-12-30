#!/usr/bin/env python3
"""Compare two recorded runs of the same suite: what changed between two revisions.

    compare_runs.py <before-run-dir> <after-run-dir> [--families a,b] [--threads 1]

Both directories are raw run directories, and both must have been produced by the
harness over overlapping cells **of the same vendor arm**: one binary links one
vendor library, so a run of one arm shares no engine row with a run of another,
and the two are compared by reading their pages side by side rather than here.
For every cell the table reports the ratio `after / before`, so a value below 1 means the
change made that cell faster. Legacy v1 runs use the best wall time; v2 runs use the median
of the process medians read from the raw chronological samples in each process set, with
the operation variant (CSV `note`) kept as part of the cell identity.

What this is and is not:

* it is a **scan** over whatever the two runs covered. A cell that only one run
  contains is reported as such and contributes no ratio, because a difference
  between two different populations is not a comparison;
* a ratio from a single complete set is not a performance claim. The timing policy
  requires complete-set repeats for that, and this prints the A/A spread when the
  runs have them, so a reader can see whether the difference is above the noise;
* it says nothing about a family neither run measured.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import statistics
import sys

from . import descriptor
from .campaign import case_label, cell_of


def columns():
    return descriptor.current().csv_columns


def _load_manifest(manifest_path: pathlib.Path):
    import yaml
    try:
        manifest = yaml.safe_load(manifest_path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        sys.exit(f"ERROR: {manifest_path}: cannot read manifest: {exc}")
    if not isinstance(manifest, dict):
        sys.exit(f"ERROR: {manifest_path}: manifest is not a mapping")
    policy = manifest.get("timing_policy")
    if not isinstance(policy, dict):
        sys.exit(f"ERROR: {manifest_path}: missing or malformed timing_policy")
    version = policy.get("version")
    if type(version) is not int or version not in (1, 2):
        sys.exit(f"ERROR: {manifest_path}: unsupported or missing timing_policy.version "
                 f"{version!r} (expected 1 or 2)")
    return manifest, version


def read(run_dir: pathlib.Path):
    """(cell -> [ms per repeat]), the repeat count, and the manifest.

    Only the files the manifest names: that is what the validator checked, and a ratio built from
    anything else would compare numbers nothing gated. Legacy v1 rows contribute their recorded
    best wall time; v2 rows contribute the median of their chronological process samples (the
    process median the v2 report uses), not a legacy minimum.
    """
    manifest_path = run_dir / "run.yaml"
    if not manifest_path.exists():
        sys.exit(f"{run_dir} has no run.yaml: a comparison needs to know what was measured")
    manifest, version = _load_manifest(manifest_path)
    cols = columns()
    listed = manifest.get("result_files")
    if not isinstance(listed, list) or not listed:
        sys.exit(f"{manifest_path} names no result files")
    if any(not isinstance(f, str) or not f for f in listed):
        sys.exit(f"ERROR: {manifest_path}: result_files must be filenames")
    absent = [f for f in listed if not (run_dir / f).exists()]
    if absent:
        sys.exit(f"{run_dir}: result files named by the manifest are absent: {absent}")
    repetitions = None
    if version == 2:
        repetitions = manifest["timing_policy"].get("repetitions")
        if type(repetitions) is not int or repetitions < 1:
            sys.exit(f"ERROR: {manifest_path}: timing policy v2 needs a positive integer "
                     f"repetitions, got {repetitions!r}")
        from .timing_evidence import samples
    cells: dict[tuple, list[float]] = {}
    repeats = set()
    for path in [run_dir / f for f in listed]:
        repeats.add(path.stem.split("-")[0])
        with open(path) as handle:
            for row in csv.DictReader(handle):
                missing = [c for c in cols if c not in row]
                if missing:
                    sys.exit(f"{path}: missing columns {missing}")
                if row["status"] != "ok":
                    continue
                key = cell_of(row)
                if version == 2:
                    key = (key, row.get("note") or "")
                    try:
                        values = samples(row, repetitions)
                    except (ValueError, TypeError) as exc:
                        sys.exit(f"ERROR: {path}: {shape(key)}: {exc}")
                    cells.setdefault(key, []).append(statistics.median(values))
                else:
                    cells.setdefault(key, []).append(float(row["total_ms"]))
    return cells, len(repeats), manifest


def cell_key(key):
    return key[0] if type(key) is tuple else key


def shape(key) -> str:
    if type(key) is tuple:
        cell, note = key
        label = case_label(cell)
        return label + (f" [{note}]" if note else "")
    return case_label(key)


def cell_mark(before_times, after_times, central=min) -> str:
    """` **faster**` / ` slower` only when both runs have repeats and the move clears the spread.

    Sibling of `report_run.comparison_verdict` (#87): a bare ±5% ratio without a spread gate
    labels noise as a change. A single-repeat scan carries no A/A spread, and when both sides have
    at least two repeats the difference between their central values must exceed ±5%, the sum of
    the two sides' between-repeat SDs, and each side's between-repeat range (`max - min`). v1
    compares the minima (the legacy best time); v2 passes `statistics.median`.
    """
    if len(before_times) < 2 or len(after_times) < 2:
        return ""
    b, a = central(before_times), central(after_times)
    if b <= 0 or a <= 0 or 0.95 <= a / b <= 1.05:
        return ""
    diff = abs(a - b)
    spread = statistics.stdev(before_times) + statistics.stdev(after_times)
    worst_range = max(max(before_times) - min(before_times), max(after_times) - min(after_times))
    if diff <= spread or diff <= worst_range:
        return ""
    return " **faster**" if a < b else " slower"


def aggregate(pairs):
    """(family, engine row, threads, dtype) -> ratios, for the family-level table.

    The engine stays in the key. A median over these ratios would otherwise pool the measured
    provider's rows with the vendor row and call the result a family statistic, and a change that
    moves one of them would be hidden by the other.
    """
    groups: dict[tuple, list[float]] = {}
    for key, ratio in pairs:
        cell = cell_key(key)
        groups.setdefault((cell.family, cell.row, cell.threads, cell.dtype), []).append(ratio)
    return groups


def main(argv=None, root=None) -> int:
    if root is not None:
        descriptor.set_root(root)
    descriptor.current()
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--families", default=None, help="only these families (comma separated)")
    ap.add_argument("--threads", default=None, help="only this thread count")
    args = ap.parse_args(argv)

    before_dir, after_dir = pathlib.Path(args.before), pathlib.Path(args.after)
    before, before_repeats, before_manifest = read(before_dir)
    after, after_repeats, after_manifest = read(after_dir)
    before_version = before_manifest['timing_policy']['version']
    after_version = after_manifest['timing_policy']['version']
    if before_version != after_version:
        sys.exit(f"ERROR: cannot compare runs recorded under different timing policies "
                 f"(before is timing policy v{before_version}, after is v{after_version}); "
                 f"a revision comparison needs both runs under the same timing policy")
    v2 = before_version == 2
    central = statistics.median if v2 else min

    # One binary links one vendor library, so two runs of different arms have no engine row in
    # common except the measured provider's rows, which are the same code on both sides and say
    # nothing about either vendor. Comparing them here would produce a table of those ratios and
    # read as a vendor comparison; the vendor comparison is two pages read side by side.
    before_arm = (before_manifest.get("vendor") or {}).get("name")
    after_arm = (after_manifest.get("vendor") or {}).get("name")
    if before_arm != after_arm:
        sys.exit(f"ERROR: these are two vendor arms ({before_arm} and {after_arm}), which is not a "
                 f"revision comparison: the two binaries share no engine row but the measured "
                 f"provider's rows, and those are identical code on both sides. Compare each arm "
                 f"with the previous revision recorded for the same arm, and compare the arms by "
                 f"reading their pages side by side.")

    pinned = [(m.get("threads") or {}).get("pinned") is not False for m in (before_manifest, after_manifest)]
    if pinned[0] != pinned[1]:
        sys.exit("ERROR: one run is pinned and the other is not (threads.pinned); an unpinned "
                 "profile's cells are never compared with a pinned profile's")

    # A ratio is only a revision comparison when the thing that changed is the thing under
    # test. The measured library is expected to differ; if two runs were taken against
    # different baselines, or by different harnesses, the change measured is a different one
    # and the table would silently attribute it to the measured library.
    for what in ("upstream", "harness"):
        if (what == "harness" and v2
                and descriptor.current().measured.get("protocol") == "measured"):
            # The harness lives in the measured checkout, so harness code changes are already
            # in the measured library revision; `harness.commit` is the campaign repository's
            # HEAD (which moves with committed result/docs updates) and is not the harness
            # revision being varied. The measured library is expected to differ.
            continue
        b = (before_manifest.get(what) or {}).get("commit")
        a = (after_manifest.get(what) or {}).get("commit")
        if b != a:
            sys.exit(f"ERROR: the two runs were taken against different {what} revisions "
                     f"({b!r} and {a!r}); that difference is part of what the ratio would "
                     f"measure, so it is not a one-variable comparison.")

    wanted = set(args.families.split(",")) if args.families else None
    keys = sorted(set(before) & set(after))
    if wanted:
        keys = [k for k in keys if cell_key(k).family in wanted]
    if args.threads:
        keys = [k for k in keys if cell_key(k).threads == int(args.threads)]

    print(f"# {args.before} -> {args.after}")
    print()
    print(f"- vendor arm: `{before_arm}` on both sides")
    if v2:
        print("- timing policy: v2 (median of process medians from raw samples)")
    print(f"- complete-set repeats: before {before_repeats}, after {after_repeats}")
    only_before = len(set(before) - set(after))
    only_after = len(set(after) - set(before))
    print(f"- cells only in one run (no ratio): {only_before} before, {only_after} after")
    if min(before_repeats, after_repeats) < 2:
        print("- this is a **scan**, not a paired comparison: at least one side has a single")
        print("  complete set, so the ratios carry no A/A spread")
    print()

    pairs = []
    print("## Per cell")
    print()
    print("| cell | before (ms) | after (ms) | after/before |")
    print("|---|---|---|---|")
    for key in keys:
        b, a = central(before[key]), central(after[key])
        pairs.append((key, a / b))
        mark = cell_mark(before[key], after[key], central=central)
        print(f"| {shape(key)} | {b:.6g} | {a:.6g} | {a / b:.3f}{mark} |")

    print()
    print("## Per family")
    print()
    print("| family | row | threads | dtype | cells | median after/before | min | max |")
    print("|---|---|---|---|---|---|---|---|")
    for (family, row, threads, dtype), ratios in sorted(aggregate(pairs).items()):
        print(f"| `{family}` | `{row}` | {threads}T | {dtype} | {len(ratios)} | "
              f"{statistics.median(ratios):.3f} | {min(ratios):.3f} | {max(ratios):.3f} |")

    if min(before_repeats, after_repeats) >= 2:
        print()
        print("## A/A spread within each run")
        print()
        for name, cells in (("before", before), ("after", after)):
            spreads = [max(v) / min(v) for v in cells.values() if len(v) > 1 and min(v) > 0]
            if spreads:
                print(f"- {name}: median max/min {statistics.median(spreads):.3f}, "
                      f"worst {max(spreads):.3f} over {len(spreads)} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
