#!/usr/bin/env python3
"""Validate one run manifest against the schema and the declared profiles/suites.

Schema validation is only half of it. The rest is the part a schema cannot
express: that the profile and suite are declared, that `cpu_sets` lines up with
`threads`, and that the recorded commit actually exists in the checkout it
names -- a manifest that points at a commit nobody can resolve is not evidence.
"""
import argparse
import csv
import json
import pathlib
import subprocess
import sys

from . import cells, descriptor, diagnostics, frequency, hostinfo, jsonschema_lite, quiet_cell
from .campaign import (canonical_engines, collector_engines, collector_of_engines, engines_for_arm,
                       find_suite, load, populations, same_populations, threads_for,
                       vendor_engines, vendor_of_engines, with_recorded_threads)


def known_profiles():
    return set(descriptor.current().profile_names())


def declaration_drifted(manifest, suite_file):
    """True when this run was taken under a different suite declaration.

    Evidence is immutable and declarations are not: adding an engine to a suite
    must not retroactively invalidate a manifest that was correct when it was
    written, and reconstructing the old declaration is impossible. A manifest
    with no recorded hash predates the field, so it is treated the same way.
    """
    recorded = manifest.get("suite_sha256")
    if not recorded:
        return True
    import hashlib
    current = hashlib.sha256(pathlib.Path(suite_file).read_bytes()).hexdigest()
    # A rename that changed only names maps the recorded hash to the renamed file's (`aliases`).
    return descriptor.current().canonical_suite_sha(recorded) != current


def check_vendor(manifest, errors):
    """The recorded vendor library has to be the one the declared engines name.

    Checked against the manifest's *own* recorded engines rather than against the
    current declaration: this has to hold for a manifest measured under a declaration
    that has since moved, and it is the part that decides whether a page may name its
    vendor at all. One binary links one vendor library, so a run carries one arm.
    """
    named = vendor_engines(manifest.get("run_spec", {}).get("engines", []))
    vendor = manifest.get("vendor") or {}
    if len(named) > 1:
        errors.append(f"run_spec.engines declares the vendors {named}: one binary links one vendor "
                      f"library, so a run measures one arm")
        return
    if not named:
        if vendor:
            errors.append(f"the manifest records vendor {vendor.get('name')!r}, but no declared "
                          f"engine is backed by a vendor library")
        return
    if not vendor:
        errors.append(f"run_spec.engines declares the vendor arm {named[0]!r}, but the manifest "
                      f"records no vendor identity; nothing is published from an arm whose library "
                      f"cannot be named")
    elif vendor.get("name") != named[0]:
        errors.append(f"the manifest records vendor {vendor.get('name')!r}, but its declared engines "
                      f"name {named[0]!r}")


def check_collector(manifest, errors):
    """The recorded external collector has to match the engines the run measured and carry provenance."""
    engines = manifest.get("run_spec", {}).get("engines", [])
    named = collector_engines(engines)
    vendors = vendor_engines(engines)
    collector = manifest.get("collector") or {}
    if len(named) > 1:
        errors.append(f"run_spec.engines declares the external collectors {named}: one run executes "
                      f"one external collector")
        return
    if named and vendors:
        errors.append(f"run_spec.engines mixes vendor arm(s) {vendors} with external collector "
                      f"{named[0]!r}; an external collector is recorded as its own run")
        return
    if not named:
        if collector:
            errors.append(f"the manifest records collector {collector.get('name')!r}, but no declared "
                          f"engine is backed by an external collector")
        return
    if not collector:
        errors.append(f"run_spec.engines declares external collector {named[0]!r}, but the manifest "
                      f"records no collector block")
    elif collector.get("name") != named[0]:
        errors.append(f"the manifest records collector {collector.get('name')!r}, but its declared "
                      f"engines name {named[0]!r}")
    providers = {p.get("name"): p for p in manifest.get("providers") or [] if isinstance(p, dict)}
    entry = providers.get(named[0])
    if not entry or not entry.get("commit"):
        errors.append(f"external collector {named[0]!r} has no provider entry with a non-empty commit "
                      f"in providers")


def check_result_rows(path, manifest, errors):
    """Every timed row has to be a measurement, not a failure.

    A family can pass verification and still fail while timing. The harness records that
    in its CSV as `failed` and still exits zero, and the report drops such a row silently,
    so without this a run could be published at full coverage with measurements missing.
    """
    run_dir = pathlib.Path(path).parent
    failures = []
    names = manifest.get("result_files") or []
    if not names:
        errors.append("result_files is empty: a run has to name the files that hold what it "
                      "measured, or the report and the validator are reading different evidence")
    for name in names:
        csv_path = run_dir / name
        if not csv_path.exists():
            errors.append(f"result file {name} is not in the run directory")
            continue
        with open(csv_path) as handle:
            for row in csv.DictReader(handle):
                if row.get("status") not in ("ok", "skipped"):
                    failures.append(f"{name}: {row.get('family')}/{row.get('row')} "
                                    f"{row.get('status')!r} {row.get('note', '')}".strip())
    if failures:
        errors.append(f"{len(failures)} row(s) were recorded as failed rather than measured: "
                      + "; ".join(failures[:3])
                      + (" ..." if len(failures) > 3 else ""))


def check_failed_cells(path, manifest, errors):
    """A failed cell (#163) has exactly one archive inside the run directory and no result file."""
    run_dir = pathlib.Path(path).parent
    seen = set()
    for c in manifest.get("failed_cells") or []:
        name, archive = c.get("cell"), pathlib.PurePosixPath(c.get("archive", ""))
        identity = (c.get("repeat"), c.get("regime"), c.get("threads"))
        if name in seen or identity in seen:
            errors.append(f"failed_cells names cell {name} twice: one archive, one entry")
        seen.update((name, identity))
        if archive.is_absolute() or ".." in archive.parts or not archive.parts:
            errors.append(f"failed cell {name}: archive {str(archive)!r} must be a path inside the run directory")
        elif not (run_dir / archive).is_dir():
            errors.append(f"failed cell {name}: archive {archive} is not in the run directory")
        if f"{name}.csv" in (manifest.get("result_files") or []):
            errors.append(f"cell {name} is recorded as both measured and failed")


def spec_of(suite):
    return suite["runs"][0]


def check_declaration(manifest, suite, spec, errors, *, rehearsal=False):
    """The checks that only make sense against the declaration as it stands today.

    A manifest was correct under the declaration it was written against and that declaration
    cannot be reconstructed, so these are skipped once the suite has moved -- but only these.
    What a manifest says about itself, what it recorded and what it linked is checked either way.
    """
    rs = manifest.get("run_spec", {})
    raw_engines = rs.get("engines", [])
    vendor_arm = vendor_of_engines(raw_engines)
    collector_arm = collector_of_engines(raw_engines)
    arm = collector_arm or vendor_arm
    declared_list = populations(suite, arm, manifest.get("target_profile"))
    declared = {}
    for population in declared_list:
        declared.setdefault(population["regime"], []).append(population)
    # A partial run is legitimate -- the campaign is not run in full on every
    # profile -- but for this vendor arm it may only be a subset of what the suite
    # declares, and the manifest has to say whether it covered the declaration.
    for t in manifest["threads"]["counts"]:
        if t not in threads_for(suite, manifest["target_profile"], arm):
            errors.append(f"threads.counts contains {t}, which the suite does not declare")
        if str(t) not in manifest["threads"]["cpu_sets"]:
            errors.append(f"threads.cpu_sets is missing an entry for {t}T")
    covered = rs.get("populations", [])
    if not covered:
        errors.append("run_spec.populations is empty: a run states what it covered")
    for population in covered:
        candidates = declared.get(population.get("regime"))
        if not candidates:
            errors.append(f"run_spec.populations names regime {population.get('regime')!r}, "
                          f"which the suite does not declare")
            continue
        declared_families = {f for want in candidates for f in want["families"]}
        declared_n = {n for want in candidates for n in want["n"]}
        declared_batches = {b for want in candidates for b in want["batch"]}
        declared_threads = {t for want in candidates for t in want.get("threads", [])}
        if population.get("threads") is not None:
            extra = [t for t in population["threads"] if t not in declared_threads]
            if extra:
                errors.append(f"run_spec.populations[{population['regime']}] contains threads "
                              f"{extra}, which the suite does not declare for that population")
        for family in population.get("families", []):
            if family not in declared_families:
                errors.append(f"run_spec.populations[{population['regime']}] contains family "
                              f"{family!r}, which the suite does not declare for that regime")
        for n in population.get("n", []):
            if n not in declared_n:
                errors.append(f"run_spec.populations[{population['regime']}] contains n {n!r}, "
                              f"which the suite does not declare for that regime")
        for batch in population.get("batch", []):
            if batch not in declared_batches:
                errors.append(f"run_spec.populations[{population['regime']}] contains batch "
                              f"{batch!r}, which the suite does not declare for that regime")
    # Engines are compared under their current names: a run recorded under a historical engine
    # name measured the engine its current name declares.
    declared_engines = canonical_engines(
        engines_for_arm(suite, vendor=vendor_arm, collector=collector_arm))
    recorded_engines = canonical_engines(raw_engines)
    # A declared axis (`order`, in the campaigns that declare one) is checked the same way as
    # the dtype list: a value the suite does not declare is not part of any cell.
    for key, declared_values in (("dtypes", spec["dtypes"]),
                                 ("order", spec.get("order")),
                                 ("engines", declared_engines)):
        if declared_values is None:
            continue
        for v in (recorded_engines if key == "engines" else rs.get(key, [])):
            if v not in declared_values:
                errors.append(f"run_spec.{key} contains {v!r}, which the suite does not declare "
                              f"for a run of this vendor arm")
    recorded_cells = rs.get("cells")
    cells_full = True
    if recorded_cells is not None:
        try:
            declared_full = cells.declared_cells(
                suite, arm, manifest["target_profile"])
        except (KeyError, ValueError, descriptor.DescriptorError) as exc:
            errors.append(f"run_spec.cells cannot be checked against the declaration: {exc}")
            declared_full = []
        by_key = {}
        for declared_cell in declared_full:
            by_key.setdefault(cells.cell_key(declared_cell), []).append(declared_cell)
        seen_cells = set()
        recorded_keys = set()
        for recorded_cell in recorded_cells:
            key = cells.cell_key(recorded_cell)
            batch = int(recorded_cell.get("batch", 1))
            if key + (batch,) in seen_cells:
                errors.append(f"run_spec.cells names cell {key} twice")
                continue
            seen_cells.add(key + (batch,))
            matches = by_key.get(key)
            if not matches:
                errors.append(f"run_spec.cells contains {key}, which the suite does not declare "
                              "for this profile and arm")
                continue
            if not any(int(m.get("batch", 1)) == batch for m in matches):
                errors.append(f"run_spec.cells cell {key} names batch {batch}, which the "
                              "declaration does not give it")
                continue
            recorded_keys.add(key + (int(batch),))
        full_keys = {
            cells.cell_key(c) + (int(c.get("batch", 1)),) for c in declared_full
        }
        cells_full = recorded_keys == full_keys
        try:
            orders = spec.get("order")
            order_env = descriptor.current().measured.get("order_env")
            if rehearsal and order_env and orders:
                if rs.get("order") != orders[:1] or any(c["order"] != orders[0] for c in recorded_cells):
                    errors.append("run_spec.cells: rehearsal must use the first declared order")
                declared_full = [c for c in declared_full if c["order"] == orders[0]]
            cells.check_complete_orders(recorded_cells, declared_full)
        except (cells.CellSelectionError, KeyError, TypeError) as exc:
            errors.append(f"run_spec.cells: {exc}")
    covered_for_compare = (with_recorded_threads(covered, manifest["threads"]["counts"])
                           if any(p.get("threads") is not None for p in declared_list)
                           else covered)
    covers = (same_populations(covered_for_compare, declared_list)
              and manifest["threads"]["counts"] == threads_for(suite, manifest["target_profile"], arm)
              and rs.get("dtypes") == spec["dtypes"]
              and rs.get("order", []) == spec.get("order", [])
              and recorded_engines == declared_engines
              and cells_full)
    if rs.get("covers_declared_suite") != covers:
        errors.append(f"run_spec.covers_declared_suite should be {covers}")
    if collector_arm is not None:
        collector = manifest.get("collector")
        if isinstance(collector, dict):
            declared_cfg = descriptor.current().collector_config(collector_arm) or {}
            declared_skips = dict(declared_cfg.get("skipped_families") or {})
            recorded_skips = dict(collector.get("skipped_families") or {})
            if recorded_skips != declared_skips:
                offending = sorted(
                    (set(recorded_skips) ^ set(declared_skips))
                    | {f for f in set(recorded_skips) & set(declared_skips)
                       if recorded_skips[f] != declared_skips[f]}
                )
                errors.append(
                    f"collector.skipped_families does not match "
                    f"external_collectors[{collector_arm!r}].skipped_families "
                    f"(order-insensitive) for {offending}: "
                    f"recorded {recorded_skips!r}, declared {declared_skips!r}"
                )
            arm_families = sorted({f for populations in declared.values() for p in populations for f in p["families"]})
            outside = sorted(set(recorded_skips) - set(arm_families))
            if outside:
                errors.append(
                    f"collector.skipped_families names {outside} outside the narrowed grid for "
                    f"collector {collector_arm!r}: recorded {sorted(recorded_skips)}, "
                    f"declared arm families {arm_families}"
                )


def check_commit(identity, info, errors):
    """The recorded commit has to resolve in a checkout that exists here.

    Resolved in a checkout that exists *here*, never in the path recorded by the
    measuring host: a committed manifest has to be verifiable in any checkout, or it
    is not evidence.
    """
    commit = (info or {}).get("commit")
    if not commit:
        return
    d = descriptor.current()
    candidates = [d.checkout_dir(identity)]
    measured = (info or {}).get("measured_path")
    if measured and pathlib.Path(measured, ".git").exists():
        candidates.insert(0, pathlib.Path(measured))
    for directory in candidates:
        if not (directory / ".git").exists():
            continue
        r = subprocess.run(["git", "-C", str(directory), "cat-file", "-e", f"{commit}^{{commit}}"],
                           capture_output=True)
        if r.returncode == 0:
            return
    tried = ", ".join(str(c) for c in candidates)
    errors.append(f"{identity}.commit {commit} could not be resolved in any available "
                  f"checkout ({tried})")


def cpu_ids(text):
    """The CPU ids a list names, however it is written: `0-2, 4-6`, `0-2,4-6` and `20-16` all read as
    sets, whitespace around a part ignored. A declaration interleaved over NUMA nodes is neither
    ascending nor contiguous, and the recorded side is its range-compressed form, so the two sides of
    the `matches_declaration` check are sets of CPUs, never strings (#172 follow-up)."""
    ids = set()
    for part in str(text).replace("\t", " ").split(","):
        low, _, high = part.strip().partition("-")
        if not low:
            continue
        low, high = int(low), int(high.strip() or low)
        ids.update(range(min(low, high), max(low, high) + 1))
    return ids


def allocation_errors(manifest):
    """`threads.allocation` is the evidence for a row's CPU set, so it has to agree with the rest of the
    manifest and with itself (#172): one record per measured thread count, declaring the set
    `threads.cpu_sets` names, `ok` true exactly when no row carries a problem, and a row that says it
    matches its declaration really recording the declared set. Whether `ok` is false is the
    recorder's and `publish_report`'s business, not a malformed manifest."""
    threads = manifest["threads"]
    record = threads.get("allocation")
    if record is None:
        return []
    errors = []
    for t in threads["counts"]:
        if str(t) not in record["rows"]:
            errors.append(f"threads.allocation has no record for the {t}T row")
    for key, row in record["rows"].items():
        if key not in threads["cpu_sets"]:
            errors.append(f"threads.allocation.rows[{key}] is not a row of threads.cpu_sets")
        elif row["declared"] != threads["cpu_sets"][key]:
            errors.append(f"threads.allocation.rows[{key}].declared {row['declared']!r} is not "
                          f"threads.cpu_sets[{key}] {threads['cpu_sets'][key]!r}")
        if row["matches_declaration"]:
            try:
                declared, recorded = cpu_ids(row["declared"]), cpu_ids(row["recorded"] or "")
            except ValueError:
                errors.append(f"threads.allocation.rows[{key}] carries a CPU list that is not a list of "
                              f"CPU ids: recorded {row['recorded']!r}, declared {row['declared']!r}")
                continue
            if declared != recorded:
                errors.append(f"threads.allocation.rows[{key}] says it matches its declaration but "
                              f"recorded {row['recorded']!r}, declared {row['declared']!r} "
                              f"(missing {hostinfo.format_cpu_list(declared - recorded) or 'none'}, "
                              f"unexpected {hostinfo.format_cpu_list(recorded - declared) or 'none'})")
        if not row["matches_declaration"] and not row["problems"]:
            errors.append(f"threads.allocation.rows[{key}] differs from its declaration and lists no problem")
    required = record.get("required_placement")
    for key, row in record["rows"].items():
        if required and row.get("placement") != required and not row["problems"]:
            errors.append(f"threads.allocation.rows[{key}] says placement {row.get('placement')!r} against a "
                          f"required {required!r} and lists no problem (colmat-benchmark#176)")
    if record["ok"] != all(not row["problems"] for row in record["rows"].values()):
        errors.append("threads.allocation.ok disagrees with the problems its rows list")
    return errors


def frequency_errors(manifest, run_dir=None):
    """`threads.frequency` has to agree with the rest of the manifest and with itself (#119).

    Absent is absent: a manifest recorded before this field existed is valid and is not treated as
    an empty record full of nulls. When present, every measured row needs a record naming its own
    CPU set, a row that says it is unobserved must name no observer, a `below_min_freq` or
    `unmeasured` status must carry a problem, a row with `cells == 0` (no successful cell to judge
    against `min_freq_khz`) must have `status == "ok"`, and the raw sample sidecars it names must
    be beside the cells. The `cells == 0` rule is newer than some archived manifests: a run
    recorded before it can carry a row the recorder of the day called `unmeasured` with
    `cells == 0`, and re-validating that run now reports it (the current recorder cannot write
    that row). Rows without `cell_measurements` (pre-b1 manifests) keep the `sample_count >= cells`
    rule; per-cell `cell_measurements` validation (which allows zero-sample `unmeasured` cells) is
    newer than archived pre-b1 manifests, so archived manifests without `cell_measurements`
    continue to be checked under the row-level `sample_count < cells` rule. Whether the guard
    failed is the recorder's and `publish_report`'s business, not a malformed manifest.
    """
    threads = manifest["threads"]
    record = threads.get("frequency")
    if record is None:
        return []
    errors = []
    for t in threads["counts"]:
        if str(t) not in record["rows"]:
            errors.append(f"threads.frequency has no record for the {t}T row")
    for key, row in record["rows"].items():
        if key not in threads["cpu_sets"]:
            errors.append(f"threads.frequency.rows[{key}] is not a row of threads.cpu_sets")
        elif row["cpus"] != threads["cpu_sets"][key]:
            errors.append(f"threads.frequency.rows[{key}].cpus {row['cpus']!r} is not "
                          f"threads.cpu_sets[{key}] {threads['cpu_sets'][key]!r}")
        if row["unobserved"] and row["observer_cpus"] is not None:
            errors.append(f"threads.frequency.rows[{key}] is unobserved but names observer CPUs")
        if not row["unobserved"] and not row["observer_cpus"]:
            errors.append(f"threads.frequency.rows[{key}] names no observer and is not unobserved")
        freq = row["freq_khz"]
        floor = row["min_freq_khz"]
        status = row["status"]
        if status in ("below_min_freq", "unmeasured"):
            if not row["problems"]:
                errors.append(f"threads.frequency.rows[{key}] is {status} and lists no problem")
            if floor is None and (status == "below_min_freq" or "cell_measurements" not in row):
                errors.append(f"threads.frequency.rows[{key}] is {status} without a declared min_freq_khz")
        elif row["problems"]:
            errors.append(f"threads.frequency.rows[{key}] is ok but lists a problem")
        if status == "below_min_freq" and (freq is None or floor is None or freq["min"] >= floor):
            errors.append(f"threads.frequency.rows[{key}] says below_min_freq but its samples do not "
                          f"show a frequency below {floor}")
        if status == "unmeasured" and freq is not None and "cell_measurements" not in row:
            errors.append(f"threads.frequency.rows[{key}] says unmeasured but records a frequency")
        if row["cells"] == 0 and status != "ok":
            errors.append(f"threads.frequency.rows[{key}] has cells == 0 (no measured cell) and "
                          f"must be ok, not {status}")
        if status == "ok" and floor is not None:
            if freq is None and row["cells"] > 0:
                errors.append(f"threads.frequency.rows[{key}] declares min_freq_khz {floor} but records "
                              f"no frequency and is not unmeasured")
            elif freq is not None and freq["min"] < floor:
                errors.append(f"threads.frequency.rows[{key}] is ok but fell to {freq['min']} kHz, "
                              f"below its min_freq_khz {floor}")
        if row["cells"] != len(row["samples"]):
            errors.append(f"threads.frequency.rows[{key}] names {len(row['samples'])} sample file(s) "
                          f"for {row['cells']} cell(s)")
        if row["sample_count"] == 0 and freq is not None:
            errors.append(f"threads.frequency.rows[{key}] claims frequency from zero samples")
        cells = row.get("cell_measurements")
        if cells is None and row["sample_count"] < row["cells"]:
            errors.append(f"threads.frequency.rows[{key}] has fewer samples than cells")
        if (cells is None) != (row.get("pinned_script") is None):
            errors.append(f"threads.frequency.rows[{key}] needs both cell_measurements and pinned_script")
        if cells is not None:
            if [cell["sample_file"] for cell in cells] != row["samples"]:
                errors.append(f"threads.frequency.rows[{key}] cell evidence disagrees with samples")
            if sum(cell["sample_count"] for cell in cells) != row["sample_count"]:
                errors.append(f"threads.frequency.rows[{key}] cell sample counts do not sum to the row")
            for cell in cells:
                label = f"threads.frequency.rows[{key}] cell {cell['sample_file']}"
                expected_status, expected_problems = frequency.guard(floor, cell, cells=1)
                if cell["status"] != expected_status or cell["problems"] != expected_problems:
                    errors.append(f"{label} status/problems disagree with its in-cell samples")
                if cell["sample_count"] == 0 and (cell["freq_khz"] is not None or cell["temp_max_c"] is not None):
                    errors.append(f"{label} claims statistics from zero samples")
                if "freq_khz_samples" in cell:
                    samples = cell["freq_khz_samples"]
                    if (not isinstance(samples, list)
                            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in samples)):
                        errors.append(f"{label}.freq_khz_samples must be a list of positive integers")
                    elif cell["freq_khz"] is None and samples:
                        errors.append(f"{label}.freq_khz_samples has readings but freq_khz is null")
                    elif cell["freq_khz"] is not None and not samples:
                        errors.append(f"{label}.freq_khz_samples is empty but freq_khz is recorded")
                    elif samples and cell["freq_khz"] is not None and min(samples) != cell["freq_khz"]["min"]:
                        errors.append(f"{label}.freq_khz_samples min {min(samples)} disagrees with "
                                      f"freq_khz.min {cell['freq_khz']['min']}")
                    elif len(samples) > cell["sample_count"]:
                        errors.append(f"{label}.freq_khz_samples has more entries than sample_count")
                if "frequency_below_floor" in cell:
                    if not isinstance(cell["frequency_below_floor"], bool) or (
                        cell["frequency_below_floor"] != (cell["status"] == "below_min_freq")
                    ):
                        errors.append(f"{label}.frequency_below_floor disagrees with its status")
                if "below_floor_count" in cell:
                    cnt = cell["below_floor_count"]
                    if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0:
                        errors.append(f"{label}.below_floor_count must be a non-negative integer (got {cnt!r})")
                    elif cnt > cell["sample_count"]:
                        errors.append(f"{label}.below_floor_count ({cnt}) exceeds sample_count ({cell['sample_count']})")
                    elif (cnt > 0) != (cell["status"] == "below_min_freq"):
                        errors.append(f"{label}.below_floor_count ({cnt}) disagrees with status {cell['status']!r}")
                if run_dir is not None and pathlib.PurePosixPath(cell["sample_file"]).name == cell["sample_file"]:
                    path = pathlib.Path(run_dir) / cell["sample_file"]
                    if path.is_file():
                        with path.open(newline="") as handle:
                            count = len({entry.get("sample") for entry in csv.DictReader(handle)})
                        if count != cell["sample_count"]:
                            errors.append(f"{label} sample_count disagrees with its raw sidecar")
            expected_status, expected_problems = frequency.cell_verdict(cells)
            if status != expected_status or row["problems"] != expected_problems:
                errors.append(f"threads.frequency.rows[{key}] verdict disagrees with its cells")
        if row["sample_count"] == 0 and row["temp_max_c"] is not None:
            errors.append(f"threads.frequency.rows[{key}] records a temperature from no samples")
        if "frequency_below_floor" in row:
            expected_row_below = frequency.row_has_below_floor(row)
            if row["frequency_below_floor"] != expected_row_below:
                errors.append(f"threads.frequency.rows[{key}].frequency_below_floor disagrees with its status/cells")
        if "below_floor_count" in row:
            rcnt = row["below_floor_count"]
            if isinstance(rcnt, bool) or not isinstance(rcnt, int) or rcnt < 0:
                errors.append(
                    f"threads.frequency.rows[{key}].below_floor_count must be a non-negative integer (got {rcnt!r})"
                )
            else:
                if (rcnt > 0) != frequency.row_has_below_floor(row):
                    errors.append(
                        f"threads.frequency.rows[{key}].below_floor_count ({rcnt}) disagrees with its status/cells"
                    )
                if cells is not None and all(
                    isinstance(c.get("below_floor_count"), int) and not isinstance(c.get("below_floor_count"), bool)
                    for c in cells
                ):
                    if rcnt != sum(c["below_floor_count"] for c in cells):
                        errors.append(
                            f"threads.frequency.rows[{key}].below_floor_count ({rcnt}) does not sum its cells"
                        )
        if run_dir is not None:
            for name in row["samples"]:
                if pathlib.PurePosixPath(name).name != name:
                    errors.append(f"threads.frequency.rows[{key}] sample {name!r} is not beside the cells")
                elif not (pathlib.Path(run_dir) / name).is_file():
                    errors.append(f"threads.frequency.rows[{key}] sample {name!r} is not in the run directory")
    if "frequency_below_floor" in record:
        expected_ok = not any(frequency.row_has_unmeasured(row) for row in record["rows"].values())
        expected_below = any(frequency.row_has_below_floor(row) for row in record["rows"].values())
        if record["frequency_below_floor"] != expected_below:
            errors.append("threads.frequency.frequency_below_floor disagrees with its rows")
        below_cells = record.get("below_floor_cells")
        if "below_floor_cells" in record:
            if bool(below_cells) != expected_below:
                errors.append("threads.frequency.below_floor_cells disagrees with frequency_below_floor")
            if isinstance(below_cells, list):
                for entry in below_cells:
                    if not isinstance(entry, dict):
                        continue
                    ecnt = entry.get("below_floor_count")
                    scnt = entry.get("sample_count")
                    if "below_floor_count" in entry and (
                        isinstance(ecnt, bool) or not isinstance(ecnt, int) or ecnt < 1
                    ):
                        errors.append(
                            f"threads.frequency.below_floor_cells[{entry.get('cell', '?')}].below_floor_count "
                            f"must be a positive integer (got {ecnt!r})"
                        )
                    if "sample_count" in entry and (
                        isinstance(scnt, bool) or not isinstance(scnt, int) or scnt < 1
                    ):
                        errors.append(
                            f"threads.frequency.below_floor_cells[{entry.get('cell', '?')}].sample_count "
                            f"must be a positive integer (got {scnt!r})"
                        )
                    if (
                        isinstance(ecnt, int) and not isinstance(ecnt, bool)
                        and isinstance(scnt, int) and not isinstance(scnt, bool)
                        and ecnt > scnt
                    ):
                        errors.append(
                            f"threads.frequency.below_floor_cells[{entry.get('cell', '?')}].below_floor_count "
                            f"({ecnt}) exceeds sample_count ({scnt})"
                        )
        if "below_floor_count" in record:
            tcnt = record["below_floor_count"]
            if isinstance(tcnt, bool) or not isinstance(tcnt, int) or tcnt < 0:
                errors.append(f"threads.frequency.below_floor_count must be a non-negative integer (got {tcnt!r})")
            else:
                if (tcnt > 0) != expected_below:
                    errors.append("threads.frequency.below_floor_count disagrees with frequency_below_floor")
                if isinstance(below_cells, list) and all(
                    isinstance(entry, dict)
                    and isinstance(entry.get("below_floor_count"), int)
                    and not isinstance(entry.get("below_floor_count"), bool)
                    for entry in below_cells
                ):
                    if tcnt != sum(entry["below_floor_count"] for entry in below_cells):
                        errors.append("threads.frequency.below_floor_count does not sum below_floor_cells")
    else:
        expected_ok = all(not row["problems"] for row in record["rows"].values())
    if record["ok"] != expected_ok:
        errors.append("threads.frequency.ok disagrees with the problems its rows list")
    return errors


def verification_errors(manifest):
    """Cross-implementation `verification` has to agree with the contract and with itself (#29).

    Absent or grid-only `verification` (single-arm runs) returns `[]`. When cross-arm diagnostics
    are recorded, every contract constant (the four diagnostic names, 1e-9 tolerance, rtol 1e-8 /
    atol 1e-10) and every per-cell outcome (`agreed` vs `problems`, `comparison` vs
    `full_tensor_below`, `ok` and `status`) must be self-consistent. Whether `ok` is false is the
    recorder's and `publish_report`'s business, not a malformed manifest.
    """
    record = manifest.get("verification")
    if not record:
        return []
    cross_fields = ("diagnostics", "tolerance", "full_tensor_below", "full_tensor_rtol",
                    "full_tensor_atol", "arms", "key", "ok", "cells")
    if not any(field in record for field in cross_fields):
        return []
    errors = []
    for req in ("diagnostics", "tolerance", "full_tensor_below", "arms", "cells", "ok", "status"):
        if req not in record:
            errors.append(f"verification.{req} is required when cross-implementation diagnostics are recorded")
    if errors:
        return errors
    if list(record["diagnostics"]) != list(diagnostics.DIAGNOSTICS):
        errors.append(f"verification.diagnostics {record['diagnostics']!r} must be "
                      f"{list(diagnostics.DIAGNOSTICS)!r}")
    if record["tolerance"] != diagnostics.TOLERANCE:
        errors.append(f"verification.tolerance {record['tolerance']!r} must be {diagnostics.TOLERANCE!r}")
    claims_full = record["full_tensor_below"] > 0 or any(
        entry.get("comparison") == "full" for entry in record["cells"]
    )
    if claims_full:
        for req in ("full_tensor_rtol", "full_tensor_atol"):
            if req not in record:
                errors.append(
                    f"verification.{req} is required when full-tensor comparison is claimed"
                )
    if "full_tensor_rtol" in record and record["full_tensor_rtol"] != diagnostics.FULL_RTOL:
        errors.append(f"verification.full_tensor_rtol {record['full_tensor_rtol']!r} must be "
                      f"{diagnostics.FULL_RTOL!r}")
    if "full_tensor_atol" in record and record["full_tensor_atol"] != diagnostics.FULL_ATOL:
        errors.append(f"verification.full_tensor_atol {record['full_tensor_atol']!r} must be "
                      f"{diagnostics.FULL_ATOL!r}")
    if len(set(record["arms"])) < 2:
        errors.append("verification.arms must name at least two distinct arms")
    threshold = record["full_tensor_below"]
    cells = record["cells"]
    if not cells:
        errors.append("verification.cells is empty: a cross-implementation check must record its compared cells")
    for entry in cells:
        label = entry["cell"]
        if entry["agreed"] and entry["problems"]:
            errors.append(f"verification.cells[{label}] says agreed but lists problems {entry['problems']}")
        if not entry["agreed"] and not entry["problems"]:
            errors.append(f"verification.cells[{label}] says disagreed and lists no problem")
        elements = entry.get("elements")
        if threshold == 0 and entry["comparison"] != "scalars":
            errors.append(f"verification.cells[{label}] says comparison {entry['comparison']!r} "
                          f"with full_tensor_below 0")
        elif threshold > 0 and elements is None:
            if "full_tensor:unknown_size" not in entry["problems"]:
                errors.append(f"verification.cells[{label}] has unknown element count against "
                              f"full_tensor_below {threshold} and must record problem "
                              f"'full_tensor:unknown_size'")
            if entry["comparison"] != "scalars":
                errors.append(f"verification.cells[{label}] has unknown element count so "
                              f"comparison must be 'scalars', not {entry['comparison']!r}")
        elif threshold > 0 and elements is not None:
            want = "full" if elements < threshold else "scalars"
            if entry["comparison"] != want:
                errors.append(f"verification.cells[{label}] has {elements} element(s) against "
                              f"full_tensor_below {threshold} so comparison must be {want!r}, "
                              f"not {entry['comparison']!r}")
    expected_ok = bool(cells) and all(entry["agreed"] for entry in cells)
    if record["ok"] != expected_ok:
        errors.append("verification.ok disagrees with the per-cell outcomes")
    expected_status = "clean" if record["ok"] else "failed"
    if record["status"] != expected_status:
        errors.append(f"verification.status is {record['status']!r}, expected {expected_status!r}")
    return errors


def _quiet_cell_record_errors(record, prefix="quiet_cell"):
    """Validate one `quiet_cell` record (from `run.yaml` or `quiet.json`) fail-closed."""
    if not isinstance(record, dict) or not record:
        return [f"{prefix} must be a non-empty mapping"]
    errors = []
    raw_ram = record.get("ram_stage")
    if not isinstance(raw_ram, dict):
        errors.append(
            f"{prefix}.ram_stage is required and must be a mapping "
            f"(got {type(raw_ram).__name__})"
        )
        ram = {}
    else:
        ram = raw_ram
        enabled = ram.get("enabled")
        if not isinstance(enabled, bool):
            errors.append(
                f"{prefix}.ram_stage.enabled is required and must be a boolean "
                f"(got {enabled!r})"
            )
        cleaned = ram.get("cleaned")
        if not isinstance(cleaned, bool):
            errors.append(
                f"{prefix}.ram_stage.cleaned is required and must be a boolean "
                f"(got {cleaned!r})"
            )
        max_bytes = ram.get("max_bytes")
        peak_bytes = ram.get("peak_bytes")
        valid_max = isinstance(max_bytes, int) and not isinstance(max_bytes, bool) and max_bytes > 0
        valid_peak = isinstance(peak_bytes, int) and not isinstance(peak_bytes, bool) and peak_bytes >= 0
        if not valid_max:
            errors.append(
                f"{prefix}.ram_stage.max_bytes must be a positive integer (got {max_bytes!r})"
            )
        if not valid_peak:
            errors.append(
                f"{prefix}.ram_stage.peak_bytes must be a non-negative integer (got {peak_bytes!r})"
            )
        if enabled is True:
            ram_root = ram.get("ram_root")
            if not isinstance(ram_root, str) or not ram_root.strip():
                errors.append(
                    f"{prefix}.ram_stage.ram_root is required and must be a non-empty path "
                    f"when ram_stage.enabled is true"
                )
            stage_dir = ram.get("stage_dir")
            if not isinstance(stage_dir, str) or not stage_dir.strip():
                errors.append(
                    f"{prefix}.ram_stage.stage_dir is required and must be a non-empty path "
                    f"when ram_stage.enabled is true"
                )
            if valid_peak and valid_max and peak_bytes > max_bytes:
                errors.append(
                    f"{prefix}.ram_stage.peak_bytes ({peak_bytes}) exceeds "
                    f"max_bytes ({max_bytes})"
                )

    services_requested = record.get("services_requested")
    if not isinstance(services_requested, bool):
        errors.append(
            f"{prefix}.services_requested is required and must be a boolean "
            f"(got {services_requested!r})"
        )
    raw_services = record.get("services")
    if not isinstance(raw_services, list):
        errors.append(
            f"{prefix}.services is required and must be a list "
            f"(got {type(raw_services).__name__})"
        )
        services = []
    else:
        services = raw_services

    all_service_dicts = True
    for entry in services:
        if not isinstance(entry, dict):
            all_service_dicts = False
            errors.append(f"{prefix}.services entry must be a mapping (got {entry!r})")
            continue
        unit = str(entry.get("unit") or "").strip()
        if not unit:
            errors.append(f"{prefix}.services entry is missing a non-empty unit name")
        elif unit.lower() in quiet_cell.FORBIDDEN_SYSTEM_UNITS:
            errors.append(
                f"{prefix}.services names forbidden system unit {unit!r}: "
                f"containerd and tailscaled must never be stopped"
            )
        label = unit or "?"
        if entry.get("scope") != "user":
            errors.append(f"{prefix}.services[{label}] must use scope 'user', got {entry.get('scope')!r}")
        stop_status = entry.get("stop_status")
        if stop_status not in ("stopped", "failed", "skipped"):
            errors.append(f"{prefix}.services[{label}] has invalid stop_status {stop_status!r}")
        stop_err = entry.get("stop_error")
        if stop_status == "failed" and (not isinstance(stop_err, str) or not stop_err.strip()):
            errors.append(f"{prefix}.services[{label}] says stop_status 'failed' without stop_error")
        restore_status = entry.get("restore_status")
        if restore_status not in ("restored", "failed", "not_attempted"):
            errors.append(f"{prefix}.services[{label}] has invalid restore_status {restore_status!r}")
        restore_err = entry.get("restore_error")
        if restore_status == "failed" and (not isinstance(restore_err, str) or not restore_err.strip()):
            errors.append(f"{prefix}.services[{label}] says restore_status 'failed' without restore_error")
        restore_verified = entry.get("restore_verified")
        if not isinstance(restore_verified, bool):
            errors.append(
                f"{prefix}.services[{label}].restore_verified is required and must be a boolean "
                f"(got {restore_verified!r})"
            )
        elif restore_verified is True:
            if restore_status != "restored":
                errors.append(
                    f"{prefix}.services[{label}] says restore_verified true with "
                    f"restore_status {restore_status!r}"
                )
            if entry.get("post_state") != "active":
                errors.append(
                    f"{prefix}.services[{label}] says restore_verified true with "
                    f"post_state {entry.get('post_state')!r}"
                )
        if (restore_status == "restored"
                and entry.get("post_state") not in (None, "active")
                and restore_verified is not False):
            errors.append(
                f"{prefix}.services[{label}] says restore_status 'restored' with non-active "
                f"post_state {entry.get('post_state')!r}"
            )

    restored_ok = record.get("restored_ok")
    if not isinstance(restored_ok, bool):
        errors.append(
            f"{prefix}.restored_ok is required and must be a boolean (got {restored_ok!r})"
        )
    elif isinstance(services_requested, bool) and isinstance(raw_services, list) and all_service_dicts:
        expected_ok = quiet_cell.services_restored_ok(
            services, services_requested=services_requested
        )
        if restored_ok != expected_ok:
            errors.append(
                f"{prefix}.restored_ok ({restored_ok!r}) disagrees with recorded services "
                f"(expected {expected_ok!r})"
            )

    exit_code = record.get("cell_exit_code")
    outcome = record.get("cell_outcome")
    accepted = record.get("accepted")
    if accepted is not None and not isinstance(accepted, bool):
        errors.append(f"{prefix}.accepted must be a boolean (got {accepted!r})")
    if exit_code is not None and (isinstance(exit_code, bool) or not isinstance(exit_code, int)):
        errors.append(f"{prefix}.cell_exit_code must be an integer (got {exit_code!r})")
    elif exit_code is not None and exit_code != 0:
        if accepted is not False:
            errors.append(
                f"{prefix}.accepted is {accepted!r} despite nonzero cell_exit_code {exit_code}; "
                f"nonzero exits must carry an explicit discard record (accepted: false)"
            )
        if outcome not in ("failed", "killed", "refused"):
            errors.append(
                f"{prefix}.cell_outcome is {outcome!r} despite nonzero cell_exit_code {exit_code}; "
                f"expected failed, killed, or refused"
            )
        if ram.get("copied_to") is not None:
            errors.append(
                f"{prefix}.ram_stage.copied_to is {ram.get('copied_to')!r} despite nonzero "
                f"cell_exit_code {exit_code}; failed/killed/refused cells must not copy results"
            )
    if outcome is not None and outcome not in ("accepted", "failed", "killed", "refused"):
        errors.append(f"{prefix}.cell_outcome has invalid value {outcome!r}")
    if outcome == "accepted" and accepted is not True:
        errors.append(
            f"{prefix}.accepted is {accepted!r} despite cell_outcome 'accepted'; "
            f"expected accepted: true"
        )
    if outcome in ("failed", "killed", "refused") and accepted is not False:
        errors.append(
            f"{prefix}.accepted is {accepted!r} despite cell_outcome {outcome!r}; "
            f"expected accepted: false"
        )
    if restored_ok is False and accepted is True:
        errors.append(f"{prefix}.accepted is true despite restored_ok: false")
    if ram.get("enabled") is True and ram.get("cleaned") is False and accepted is True:
        errors.append(f"{prefix}.accepted is true despite ram_stage.cleaned: false")
    if "frequency_below_floor" in record and not isinstance(record["frequency_below_floor"], bool):
        errors.append(
            f"{prefix}.frequency_below_floor must be a boolean (got {record['frequency_below_floor']!r})"
        )
    if "frequency" in record:
        freq_rec = record["frequency"]
        if not isinstance(freq_rec, dict):
            errors.append(f"{prefix}.frequency must be a mapping (got {type(freq_rec).__name__})")
        else:
            fbf = freq_rec.get("frequency_below_floor")
            if not isinstance(fbf, bool):
                errors.append(
                    f"{prefix}.frequency.frequency_below_floor must be a boolean (got {fbf!r})"
                )
            elif "frequency_below_floor" in record and record["frequency_below_floor"] != fbf:
                errors.append(
                    f"{prefix}.frequency_below_floor disagrees with {prefix}.frequency.frequency_below_floor"
                )
            below = freq_rec.get("below_floor_cells")
            if not isinstance(below, list):
                errors.append(
                    f"{prefix}.frequency.below_floor_cells must be a list (got {type(below).__name__})"
                )
            elif isinstance(fbf, bool) and bool(below) != fbf:
                errors.append(
                    f"{prefix}.frequency.below_floor_cells disagrees with frequency_below_floor"
                )
            if "below_floor_count" in freq_rec:
                qcnt = freq_rec["below_floor_count"]
                if isinstance(qcnt, bool) or not isinstance(qcnt, int) or qcnt < 0:
                    errors.append(
                        f"{prefix}.frequency.below_floor_count must be a non-negative integer (got {qcnt!r})"
                    )
                else:
                    if isinstance(fbf, bool) and (qcnt > 0) != fbf:
                        errors.append(
                            f"{prefix}.frequency.below_floor_count disagrees with frequency_below_floor"
                        )
                    if isinstance(below, list) and all(
                        isinstance(entry, dict)
                        and isinstance(entry.get("below_floor_count"), int)
                        and not isinstance(entry.get("below_floor_count"), bool)
                        for entry in below
                    ):
                        if qcnt != sum(entry["below_floor_count"] for entry in below):
                            errors.append(
                                f"{prefix}.frequency.below_floor_count does not sum below_floor_cells"
                            )
    return errors


def quiet_cell_errors(manifest, run_dir=None):
    """Validate optional `quiet_cell` noise-reduction harness provenance and sidecar."""
    errors = []
    has_manifest_qc = "quiet_cell" in manifest
    if has_manifest_qc:
        record = manifest.get("quiet_cell")
        errors += _quiet_cell_record_errors(record, "quiet_cell")
        if run_dir is not None:
            try:
                sidecar = quiet_cell.read_sidecar(run_dir)
            except (OSError, ValueError) as exc:
                errors.append(
                    f"quiet_cell: {quiet_cell.QUIET_SIDECAR_NAME} is unreadable or invalid ({exc})"
                )
            else:
                if sidecar is None:
                    errors.append(
                        f"quiet_cell: missing {quiet_cell.QUIET_SIDECAR_NAME} sidecar in {run_dir}"
                    )
                else:
                    errors += _quiet_cell_record_errors(sidecar, quiet_cell.QUIET_SIDECAR_NAME)
                    if isinstance(record, dict) and sidecar != record:
                        errors.append(
                            f"quiet_cell: {quiet_cell.QUIET_SIDECAR_NAME} disagrees with "
                            f"run.yaml quiet_cell"
                        )
    elif run_dir is not None:
        try:
            sidecar = quiet_cell.read_sidecar(run_dir)
        except (OSError, ValueError) as exc:
            errors.append(
                f"quiet_cell: {quiet_cell.QUIET_SIDECAR_NAME} is unreadable or invalid ({exc})"
            )
        else:
            if sidecar is not None:
                errors += _quiet_cell_record_errors(sidecar, quiet_cell.QUIET_SIDECAR_NAME)
    return errors


def validate(path, check_git=True, allow_pre_release=False, *, rehearsal=False):
    errors = []
    manifest = load(path)
    schema = json.loads((descriptor.schemas_dir() / "benchmark-run.schema.json").read_text())
    try:
        jsonschema_lite.validate(manifest, schema)
    except jsonschema_lite.ValidationError as e:
        return [f"schema: {e.json_path}: {e.message}"]

    if manifest.get("pre_release") and not allow_pre_release:
        errors.append("pre_release: true: this run is for merge decisions only and cannot be published")

    if manifest["target_profile"] not in known_profiles():
        errors.append(f"target_profile {manifest['target_profile']!r} is not in "
                      f"{descriptor.current().data['profiles_file']}")

    profile = next((p for p in descriptor.current().profiles() if p["name"] == manifest["target_profile"]), {})
    if profile.get("record_numa") and not manifest["host"].get("numa"):
        errors.append(f"host.numa: profile {profile['name']!r} requires the NUMA layout to be recorded")
    if profile and (profile.get("pinned") is not False) != (manifest["threads"].get("pinned") is not False):
        errors.append(f"threads.pinned: profile {profile['name']!r} declares pinned: "
                      f"{str(profile.get('pinned', True)).lower()}, and the manifest says otherwise")

    errors += allocation_errors(manifest)
    errors += frequency_errors(manifest, pathlib.Path(path).parent)
    errors += verification_errors(manifest)
    errors += quiet_cell_errors(manifest, pathlib.Path(path).parent)

    suite_file, suite = find_suite(manifest["suite_id"])
    if suite is None:
        errors.append(f"suite_id {manifest['suite_id']!r} has no {descriptor.current().data['suites_dir']}"
                      f"/*.yaml declaration")
    else:
        declared = pathlib.Path(manifest["suite_file"])
        if not declared.is_absolute():
            # A committed manifest names the declaration relative to the campaign
            # root; resolving against the process's working directory would make
            # validation depend on where it happens to be run from.
            declared = descriptor.root() / declared
        # A run recorded before its suite was renamed names the declaration by its historical
        # file name, which no longer exists: accepted only when the manifest's suite_id is itself a
        # historical id of this suite and the file named is exactly `<suites_dir>/<that id>.yaml`.
        old_file = suite_file.parent / f"{manifest['suite_id']}.yaml"
        historical = (manifest["suite_id"] != suite["id"]
                      and declared.resolve() == old_file.resolve()
                      and not old_file.exists())     # a file still there is another declaration
        if declared.resolve() != suite_file.resolve() and not historical:
            errors.append(f"suite_file {declared} is not the declaration for {manifest['suite_id']!r} ({suite_file})")
        check_vendor(manifest, errors)
        check_collector(manifest, errors)
        if manifest["target_profile"] not in suite["required_profiles"] + suite.get("optional_profiles", []):
            errors.append(f"suite {manifest['suite_id']!r} does not list profile {manifest['target_profile']!r}")
        # Only the declaration-derived checks are skipped when the declaration has moved: a
        # manifest was correct under the declaration it was written against, and reconstructing
        # that declaration is impossible. Everything that stands on its own -- the commit it
        # names, the rows it recorded, the vendor it linked -- is still checked, so a later suite
        # edit cannot switch those off for every manifest in the tree.
        drifted = declaration_drifted(manifest, suite_file)
        if drifted:
            print(f"note {path}: measured under a different declaration than the current one "
                  f"(recorded suite_sha256 {manifest.get('suite_sha256') or 'absent'}); "
                  f"declaration-derived checks skipped", file=sys.stderr)
        else:
            check_declaration(manifest, suite, spec_of(suite), errors, rehearsal=rehearsal)

    check_result_rows(path, manifest, errors)
    check_failed_cells(path, manifest, errors)
    if manifest['timing_policy']['version'] == 2:
        from . import timing_evidence
        try:
            timing_evidence.validate(manifest, pathlib.Path(path).parent)
        except (ValueError, KeyError, OSError) as error:
            errors.append(f"v2 timing evidence: {error}")

    if check_git:
        check_commit("library", manifest.get("library") or {}, errors)
        if manifest.get("upstream"):
            check_commit("upstream", manifest["upstream"], errors)
    return errors


def main(argv=None, root=None):
    if root is not None:
        descriptor.set_root(root)
    descriptor.current()
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="+")
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--allow-pre-release", action="store_true",
                    help="validate unpublished candidate evidence, not for publication")
    ap.add_argument("--rehearsal", action="store_true", help="validate scratch rehearsal evidence")
    args = ap.parse_args(argv)
    failed = False
    for m in args.manifest:
        errors = validate(m, check_git=not args.no_git, allow_pre_release=args.allow_pre_release,
                          rehearsal=args.rehearsal)
        if errors:
            failed = True
            print(f"FAIL {m}")
            for e in errors:
                print(f"  {e}")
        else:
            print(f"ok   {m}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
