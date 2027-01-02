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


def _mapping(value, what):
    if value is None:
        return {}
    if not isinstance(value, dict):
        sys.exit(f"ERROR: manifest {what} is not a mapping")
    return value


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
    axes = descriptor.current().case_axes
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
                    # report_run.report_axes adds `order` to a v2 report even when the descriptor
                    # omitted it from `case_axes`; the comparison must split those cells too.
                    order = (row.get("order") or "") if "order" not in axes else ""
                    key = (key, order, row.get("note") or "")
                    try:
                        values = samples(row, repetitions)
                    except (ValueError, TypeError) as exc:
                        sys.exit(f"ERROR: {path}: {shape(key)}: {exc}")
                    value = statistics.median(values)
                    if value <= 0:
                        sys.exit(f"ERROR: {path}: {shape(key)}: non-positive timing value "
                                 f"{value!r}")
                    cells.setdefault(key, []).append(value)
                else:
                    value = float(row["total_ms"])
                    if value <= 0:
                        sys.exit(f"ERROR: {path}: {shape(key)}: non-positive timing value "
                                 f"{value!r}")
                    cells.setdefault(key, []).append(value)
    return cells, len(repeats), manifest


def cell_key(key):
    return key[0] if type(key) is tuple else key


def shape(key) -> str:
    if type(key) is tuple:
        if len(key) == 3:
            cell, order, note = key
        else:
            cell, note = key
            order = ""
        label = case_label(cell)
        if order:
            label += f" [{order} order]"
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

    before_host = _mapping(before_manifest.get("host"), "host").get("hostname")
    after_host = _mapping(after_manifest.get("host"), "host").get("hostname")
    if before_host != after_host:
        sys.exit(f"ERROR: the two runs were recorded on different hosts "
                 f"({before_host!r} and {after_host!r}); before and after must be measured on "
                 f"the same machine. Compare runs recorded on the same host, or use the "
                 f"new-host smoke comparison for two machines.")

    # One binary links one vendor library, so two runs of different arms have no engine row in
    # common except the measured provider's rows, which are the same code on both sides and say
    # nothing about either vendor. Comparing them here would produce a table of those ratios and
    # read as a vendor comparison; the vendor comparison is two pages read side by side.
    before_vendor = _mapping(before_manifest.get("vendor"), "vendor")
    after_vendor = _mapping(after_manifest.get("vendor"), "vendor")
    before_arm = before_vendor.get("name")
    after_arm = after_vendor.get("name")
    if before_arm != after_arm:
        sys.exit(f"ERROR: these are two vendor arms ({before_arm} and {after_arm}), which is not a "
                 f"revision comparison: the two binaries share no engine row but the measured "
                 f"provider's rows, and those are identical code on both sides. Compare each arm "
                 f"with the previous revision recorded for the same arm, and compare the arms by "
                 f"reading their pages side by side.")

    before_threads = _mapping(before_manifest.get("threads"), "threads")
    after_threads = _mapping(after_manifest.get("threads"), "threads")
    pinned = [threads.get("pinned") is not False for threads in (before_threads, after_threads)]
    if pinned[0] != pinned[1]:
        sys.exit("ERROR: one run is pinned and the other is not (threads.pinned); an unpinned "
                 "profile's cells are never compared with a pinned profile's")

    # A ratio is only a revision comparison when the thing that changed is the thing under
    # test. The measured library is expected to differ; if two runs were taken against
    # different baselines, or by different harnesses, the change measured is a different one
    # and the table would silently attribute it to the measured library.
    before_upstream = _mapping(before_manifest.get("upstream"), "upstream").get("commit")
    after_upstream = _mapping(after_manifest.get("upstream"), "upstream").get("commit")
    if before_upstream != after_upstream:
        sys.exit(f"ERROR: the two runs were taken against different upstream revisions "
                 f"({before_upstream!r} and {after_upstream!r}); that difference is part of "
                 f"what the ratio would measure, so it is not a one-variable comparison.")

    before_harness = _mapping(before_manifest.get("harness"), "harness").get("commit")
    after_harness = _mapping(after_manifest.get("harness"), "harness").get("commit")
    # A measured-protocol campaign keeps the timing protocol and harness in the measured
    # checkout, but the campaign repository still owns its build script, suites and collector
    # scripts. Only a run without a collector can exempt the campaign-repository commit, and
    # then only after the recorded measurement inputs are shown to be equal.
    protocol = descriptor.current().measured.get("protocol", "measured")
    has_collector = any(m.get("collector") for m in (before_manifest, after_manifest))
    exempt_harness = v2 and protocol == "measured" and not has_collector
    if before_harness != after_harness:
        if not exempt_harness:
            sys.exit(f"ERROR: the two runs were taken against different harness revisions "
                     f"({before_harness!r} and {after_harness!r}); that difference is part of "
                     f"what the ratio would measure, so it is not a one-variable comparison.")
        if before_manifest.get("target_profile") != after_manifest.get("target_profile"):
            sys.exit(f"ERROR: the two runs were recorded on different target profiles "
                     f"({before_manifest.get('target_profile')!r} and "
                     f"{after_manifest.get('target_profile')!r}); a harness-commit exemption "
                     f"does not cover a different measurement host profile.")
        before_env = _mapping(before_manifest.get("harness_env"), "harness_env")
        after_env = _mapping(after_manifest.get("harness_env"), "harness_env")
        if before_env != after_env:
            sys.exit(f"ERROR: the two runs recorded different harness_env "
                     f"({before_env!r} and {after_env!r}); a harness-commit exemption does not "
                     f"cover different measurement environment settings.")
        before_cpu = _mapping(before_threads.get("cpu_sets"), "threads.cpu_sets")
        after_cpu = _mapping(after_threads.get("cpu_sets"), "threads.cpu_sets")
        before_counts, after_counts = before_threads.get("counts"), after_threads.get("counts")
        if isinstance(before_counts, list) and isinstance(after_counts, list):
            shared = {str(t) for t in before_counts} & {str(t) for t in after_counts}
        else:
            shared = set(before_cpu) & set(after_cpu)
        cpu_diffs = [t for t in sorted(shared) if before_cpu.get(t) != after_cpu.get(t)]
        if cpu_diffs:
            sys.exit(f"ERROR: the two runs recorded different threads.cpu_sets for shared "
                     f"thread budgets {cpu_diffs} ({before_cpu!r} and {after_cpu!r}); a "
                     f"harness-commit exemption does not cover a different CPU placement.")
        if before_vendor.get("build_env") != after_vendor.get("build_env"):
            sys.exit(f"ERROR: the two runs recorded different vendor.build_env "
                     f"({before_vendor.get('build_env')!r} and "
                     f"{after_vendor.get('build_env')!r}); a harness-commit exemption does not "
                     f"cover a different vendor build environment.")
        def features(manifest):
            value = _mapping(manifest.get("library"), "library").get("features")
            if value is None:
                return []
            if not isinstance(value, list):
                sys.exit("ERROR: manifest library.features is not a list")
            return value
        if features(before_manifest) != features(after_manifest):
            sys.exit(f"ERROR: the two runs recorded different library.features "
                     f"({features(before_manifest)!r} and {features(after_manifest)!r}); a "
                     f"harness-commit exemption does not cover a different measured build.")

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
        if before_harness != after_harness:
            print(f"- harness commits differ: before `{before_harness}`, after `{after_harness}`")
        before_library = _mapping(before_manifest.get("library"), "library").get("commit")
        after_library = _mapping(after_manifest.get("library"), "library").get("commit")
        if before_library == after_library:
            print(f"- library commit: same on both sides (`{before_library}`)")
        if before_manifest.get("suite_sha256") != after_manifest.get("suite_sha256"):
            print(f"- suite_sha256 differs: before `{before_manifest.get('suite_sha256')}`, "
                  f"after `{after_manifest.get('suite_sha256')}`")
        before_toolkit = _mapping(before_manifest.get("toolkit"), "toolkit").get("commit")
        after_toolkit = _mapping(after_manifest.get("toolkit"), "toolkit").get("commit")
        if before_toolkit != after_toolkit:
            print(f"- toolkit commit differs: before `{before_toolkit}`, "
                  f"after `{after_toolkit}`")

        def rustc(manifest):
            toolchain = _mapping(_mapping(manifest.get("build"), "build").get("toolchain"),
                                 "build.toolchain")
            value = toolchain.get("rustc")
            return " ".join(str(value).split()) if value is not None else None
        before_rustc, after_rustc = rustc(before_manifest), rustc(after_manifest)
        if before_rustc != after_rustc:
            print(f"- rustc differs: before `{before_rustc}`, after `{after_rustc}`")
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
