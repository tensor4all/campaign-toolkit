"""The cross-implementation diagnostic of docs/cross-implementation-verification.md (#29).

Every arm computes `sum`, `sum_sq`, `max_abs` and `weighted` from its own output buffer, outside
the timed region, and writes them to its `verify-*.csv`. For outputs below a declared element-count
threshold (`full_tensor_below`), each arm also dumps the full output tensor in row-major order and
names it in `tensor_file`. This module is the reference definition of the weights and the agreement
rule that other languages must reproduce, `compare_csvs` compares two arms' verify CSVs cell by
cell, and `compare_arms` is what `record_run` calls when a suite declaration names more than one
arm.
"""
import csv
import json
import math
import pathlib
import struct

MASK = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
DIAGNOSTICS = ("sum", "sum_sq", "max_abs", "weighted")
TOLERANCE = 1e-9
FULL_RTOL = 1e-8
FULL_ATOL = 1e-10


def splitmix64(state):
    """One SplitMix64 step from `state` (the standard generator: add the golden gamma, then mix)."""
    z = (state + GOLDEN) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def weight(i):
    """The fixed weight in [0, 1) of the element at row-major linear index `i` (53 bits)."""
    return (splitmix64((i * GOLDEN) & MASK) >> 11) * 2.0 ** -53


def diagnostics(values):
    """The four scalars of a flat, row-major sequence of real values."""
    total = total_sq = weighted = 0.0
    biggest = 0.0
    for i, x in enumerate(values):
        total += x
        total_sq += x * x
        weighted += weight(i) * x
        biggest = max(biggest, abs(x))
    return {"sum": total, "sum_sq": total_sq, "max_abs": biggest, "weighted": weighted}


def agree(a, b, tolerance=TOLERANCE):
    """|a - b| / max(|a|, |b|, 1) <= tolerance; a NaN never agrees with anything."""
    if math.isnan(a) or math.isnan(b):
        return False
    if a == b:
        return True
    return abs(a - b) / max(abs(a), abs(b), 1.0) <= tolerance


def number(row, name):
    """The value of diagnostic `name` in `row` as a float, or None when it is absent, blank or not
    a number. `nan` and `inf` are numbers here; whether they agree is `agree`'s business."""
    value = row.get(name)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def malformed(a, b):
    """The names of the diagnostics that either arm's row does not carry as a number."""
    return [name for name in DIAGNOSTICS if number(a, name) is None or number(b, name) is None]


def compare(a, b, tolerance=TOLERANCE):
    """The names of every diagnostic on which the two arms disagree, in `DIAGNOSTICS` order
    (empty: they agree). All four are checked, so an early disagreement does not hide a later
    one. A value that is absent, blank or not a number agrees with nothing, like a NaN; use
    `malformed` to tell the two apart."""
    disagree = []
    for name in DIAGNOSTICS:
        x, y = number(a, name), number(b, name)
        if x is None or y is None or not agree(x, y, tolerance):
            disagree.append(name)
    return disagree


def compare_full(a, b, rtol=FULL_RTOL, atol=FULL_ATOL):
    """The first row-major index at which two full tensors differ beyond `rtol`/`atol`, or None.

    A NaN in either tensor differs from everything, including a NaN at the same index. A length
    mismatch is a difference at the first index past the shorter one, unless an earlier index
    already differs.
    """
    for i, (x, y) in enumerate(zip(a, b)):
        if not abs(x - y) <= atol + rtol * max(abs(x), abs(y)):
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


KEY = ("regime", "family", "dtype", "order", "m", "n", "k", "batch", "threads")


def _read_csv(path, key=KEY):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [k for k in key if k not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: no key column {', '.join(missing)}; the cells cannot be "
                             f"told apart, so the file is not compared")
        rows = {}
        for r in reader:
            cell = tuple(r[k] if r[k] is not None else "" for k in key)
            if cell in rows:
                raise ValueError(f"{path}:{reader.line_num}: a second row for cell {cell}; "
                                 f"the key {key} does not identify one cell, so the file "
                                 f"is not compared")
            rows[cell] = r
        return rows


def _compare_rows(left, right, tolerance=TOLERANCE):
    problems = []
    for cell in sorted(set(left) | set(right)):
        a, b = left.get(cell), right.get(cell)
        if a is None or b is None or a.get("status") != "ok" or b.get("status") != "ok":
            problems.append((cell, "status"))
            continue
        bad = malformed(a, b)
        problems.extend((cell, f"malformed:{name}") for name in bad)
        problems.extend((cell, name) for name in compare(a, b, tolerance) if name not in bad)
    return problems


def compare_csvs(path_a, path_b, key=KEY, tolerance=TOLERANCE):
    """Compare two arms' verify CSVs cell by cell; returns [(cell, problem)], empty when they agree.

    `problem` is one of:

    * `status` - the cell is in one file only, or its `status` is not `ok` in either;
    * `malformed:<name>` - diagnostic `<name>` is absent, blank or not a number in either file's
      row for the cell (the row is unusable for that value, so it is reported, never raised);
    * `<name>` - both values are numbers and disagree beyond `tolerance` (every disagreeing name
      is reported, not just the first).

    The comparison is by `key` columns, so the arms may list their cells in any order and the
    arm's own `row` column is deliberately not part of it. A file whose header lacks a `key`
    column, or that has two rows for one cell, is refused with ValueError: either would collapse
    distinct cells into one and silently drop their disagreements. Comparing a file against
    itself is also refused with ValueError.

    A path that does not exist, a broken symlink and a symlink loop are not refused here: the
    read raises `FileNotFoundError`/`OSError` from the arm source it cannot open. `check_arm_sources`
    (which `compare_arms` calls) turns those into the ValueError a caller can act on.
    """
    pa, pb = pathlib.Path(path_a), pathlib.Path(path_b)
    if pa.exists() and pb.exists() and pa.samefile(pb):
        raise ValueError(f"{pa} and {pb} resolve to the same file; comparing a file against "
                         f"itself is refused")
    return _compare_rows(_read_csv(path_a, key), _read_csv(path_b, key), tolerance)


def write_tensor(path, values):
    """Write a flat row-major sequence of real values for full-tensor comparison.

    `.json` writes a JSON array of floats; any other suffix (conventionally `.f64`) writes
    little-endian IEEE-754 float64 bytes, which preserves exact values including NaN/Inf across
    languages.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    floats = [float(x) for x in values]
    if path.suffix == ".json":
        path.write_text(json.dumps(floats) + "\n")
    else:
        path.write_bytes(struct.pack(f"<{len(floats)}d", *floats))


def read_tensor(path):
    """Read a flat row-major tensor dump (`.f64`/`.bin` little-endian f64, `.json`, or `.txt`)."""
    path = pathlib.Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if not isinstance(data, list) or any(
            not isinstance(v, (int, float)) or isinstance(v, bool) for v in data
        ):
            raise ValueError(f"{path}: expected a JSON list of numbers")
        return [float(v) for v in data]
    if path.suffix == ".txt":
        tokens = path.read_text().replace(",", " ").split()
        return [float(tok) for tok in tokens]
    raw = path.read_bytes()
    if len(raw) % 8 != 0:
        raise ValueError(f"{path}: byte length {len(raw)} is not a multiple of 8 (IEEE-754 f64)")
    count = len(raw) // 8
    return list(struct.unpack(f"<{count}d", raw))


def cell_elements(row):
    """Output element count for a verify CSV row: explicit `output_elements`, else `m * n * batch`.

    Returns None when neither is present. Raises ValueError when an explicit `output_elements`
    column is present and non-blank but not a non-negative integer.
    """
    explicit = row.get("output_elements")
    if explicit is not None and str(explicit).strip() != "":
        try:
            count = int(str(explicit).strip())
        except ValueError as exc:
            raise ValueError(f"invalid output_elements {explicit!r}") from exc
        if count < 0:
            raise ValueError(f"negative output_elements {count}")
        return count
    m, n = str(row.get("m", "")).strip(), str(row.get("n", "")).strip()
    if m and n:
        try:
            batch = int(str(row.get("batch", "")).strip() or "1")
            mi, ni = int(m), int(n)
        except ValueError:
            return None
        if mi >= 0 and ni >= 0 and batch >= 0:
            return mi * ni * batch
    return None


def format_cell(key_map):
    """Human-readable unique label for one cell from its key-column mapping."""
    standard = ("regime", "family", "dtype", "order", "m", "n", "k", "batch", "threads")
    parts = []
    if key_map.get("regime"):
        parts.append(key_map["regime"])
    if key_map.get("family"):
        parts.append(key_map["family"])
    if key_map.get("dtype"):
        parts.append(key_map["dtype"])
    if key_map.get("order"):
        parts.append(key_map["order"])
    m, n, k = key_map.get("m", ""), key_map.get("n", ""), key_map.get("k", "")
    if m or n or k:
        parts.append(f"{m}x{k}x{n}" if k else (f"{m}x{n}" if m and n else (m or n)))
    if key_map.get("batch"):
        parts.append(f"b{key_map['batch']}")
    if key_map.get("threads"):
        parts.append(f"{key_map['threads']}t")
    extra = [f"{col}={key_map[col]}" for col in key_map if col not in standard and key_map[col] != ""]
    parts.extend(extra)
    return "/".join(parts) if parts else ",".join(f"{col}={val}" for col, val in key_map.items())


def _normalize_arm_paths(arm_name, source):
    if isinstance(source, (str, pathlib.Path)):
        p = pathlib.Path(source)
        if not p.exists():
            raise ValueError(f"arm {arm_name!r}: path {p} does not exist")
        if p.is_dir():
            paths = sorted(p.glob("verify-*.csv"))
            missing = [str(x) for x in paths if not x.exists()]
            if missing:
                raise ValueError(
                    f"arm {arm_name!r}: broken or missing verify CSV(s): {', '.join(missing)}"
                )
        else:
            paths = [p]
    else:
        paths = [pathlib.Path(x) for x in source]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise ValueError(f"arm {arm_name!r}: missing verify CSV(s): {', '.join(missing)}")
    if not paths:
        raise ValueError(f"arm {arm_name!r}: no verify-*.csv files found")
    return paths


def check_arm_sources(arm_paths, prechecked=None):
    """Validate that every arm source exists, holds `verify-*.csv` files, and is distinct.

    Returns `{arm_name: [Path, ...]}` for the validated arms. Raises ValueError when a path does
    not exist (including a broken symlink), a directory contains no `verify-*.csv` files, a matched
    `verify-*.csv` entry is a broken symlink or cannot be stat'd (a symlink loop included), or any
    two arms resolve to the same `verify-*.csv` file (identical path, symlink, or hardlink). The
    loop is a `RuntimeError` from `Path.resolve()` before Python 3.13 and an `OSError` after, so
    both become the one ValueError a caller handles.

    `prechecked` is a mapping this function returned for some of the arms earlier (the recorder's
    plan-time pre-check, which has to fail before a build): those arms keep the paths resolved then
    and are not globbed or normalized a second time; they are still resolved and `stat`ed for the
    identity check, and a missing file is still refused. The cross-arm identity pass still covers
    every arm, the pre-checked ones included, because that is what refuses one file reached through
    two arms. The comprehension is written `prechecked.get(name) or _normalize_arm_paths(name,
    src)`, so a truthy entry in `prechecked` wins over `arm_paths` for its name and is used as
    returned, without checking that it names the same source `arm_paths` gives (re-deriving that
    would be the second normalization this parameter exists to avoid); a missing entry, or one
    whose value is empty or otherwise false, falls back to normalizing `arm_paths[name]` (this
    function never returns an empty list for an arm, since it refuses one with no `verify-*.csv`,
    but the `or` is what the code does).
    """
    prechecked = prechecked or {}
    normalized = {name: prechecked.get(name) or _normalize_arm_paths(name, src)
                  for name, src in arm_paths.items()}
    seen_files = {}
    for name, paths in normalized.items():
        for path in paths:
            try:
                resolved = path.resolve()
                st = resolved.stat()
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    f"arm {name!r}: cannot stat verify CSV {path}: {exc}"
                ) from exc
            file_id = (st.st_dev, st.st_ino)
            if file_id in seen_files:
                other_name, other_path = seen_files[file_id]
                if other_name != name:
                    raise ValueError(
                        f"arms {other_name!r} and {name!r} resolve to the same verify CSV "
                        f"({other_path} and {resolved}); cross-implementation comparison "
                        f"requires distinct sources"
                    )
            else:
                seen_files[file_id] = (name, resolved)
    return normalized


def _read_arm(arm_name, paths, key):
    rows = {}
    dirs = {}
    for path in paths:
        file_rows = _read_csv(path, key)
        for cell, row in file_rows.items():
            if cell in rows:
                raise ValueError(f"{path}: a second row for cell {cell} in arm {arm_name!r}; "
                                 f"the key {key} does not identify one cell, so the arm is not compared")
            rows[cell] = row
            dirs[cell] = path.parent
    return rows, dirs


def _resolve_tensor_path(base_dir, rel):
    rel = (rel or "").strip()
    if not rel:
        return None, "missing"
    candidate = pathlib.PurePosixPath(rel)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None, "unsafe_path"
    resolved = (pathlib.Path(base_dir) / rel).resolve()
    try:
        resolved.relative_to(pathlib.Path(base_dir).resolve())
    except ValueError:
        return None, "unsafe_path"
    if not resolved.is_file():
        return None, "missing"
    return resolved, None


def compare_arms(arm_paths, key=KEY, tolerance=TOLERANCE, full_tensor_below=0,
                 rtol=FULL_RTOL, atol=FULL_ATOL, prechecked=None):
    """Compare two or more arms' `verify-*.csv` files cell by cell and return the `verification:` record.

    `arm_paths` is an ordered mapping `{arm_name: dir_or_csv_or_list_of_csvs}` with at least two
    arms; the first arm is the reference (the arm being recorded) and every other arm is compared
    against it via `compare_csvs` (for the four diagnostics at `tolerance`) and, for cells with
    fewer than `full_tensor_below` output elements, entry-wise via `compare_full` at `rtol`/`atol`
    on each arm's row-major `tensor_file` dump.

    Raises ValueError when fewer than two arms are given, when an arm path or matched
    `verify-*.csv` is missing or a broken symlink, when a file lacks a key column or repeats a
    cell, or when any two arms resolve to the same `verify-*.csv` file (same path, symlink, or
    hardlink). A shared full-tensor *dump* is refused only where the dump is read: the identity
    check runs per cell that takes the full-tensor path (`full_tensor_below > 0`, both rows `ok`,
    both dumps resolvable, `elements < full_tensor_below`), so two arms naming one dump under
    `full_tensor_below: 0` are compared under `scalars` and pass. When `full_tensor_below > 0` and
    a cell's element count cannot be derived (`m`/`n` blank and no `output_elements` column), the
    cell fails with `full_tensor:unknown_size` instead of silently downgrading to `scalars`.

    `prechecked` is `check_arm_sources`' result for the arms a caller already validated (see
    there): those arms are not globbed or normalized a second time; they are still resolved and
    `stat`ed for the identity check, and a missing file is still refused. They are still part of
    the cross-arm identity pass, and an entry there wins over `arm_paths` for its name.
    """
    key = tuple(key)
    if not isinstance(arm_paths, dict) or len(arm_paths) < 2:
        raise ValueError("cross-implementation comparison requires at least two arms")
    arm_names = list(arm_paths)
    normalized = check_arm_sources(arm_paths, prechecked)
    arm_rows = {}
    arm_dirs = {}
    for name, paths in normalized.items():
        arm_rows[name], arm_dirs[name] = _read_arm(name, paths, key)

    ref_name = arm_names[0]
    ref_paths = normalized[ref_name]
    ref_rows = arm_rows[ref_name]
    ref_dirs = arm_dirs[ref_name]
    multi = len(arm_names) > 2

    def tag(other_name, problem):
        return f"{other_name}:{problem}" if multi else problem

    problems_by_cell = {}
    for other_name in arm_names[1:]:
        other_paths = normalized[other_name]
        if len(ref_paths) == 1 and len(other_paths) == 1:
            pair_problems = compare_csvs(ref_paths[0], other_paths[0], key=key, tolerance=tolerance)
        elif (len(ref_paths) == len(other_paths)
              and {p.name for p in ref_paths} == {p.name for p in other_paths}):
            by_name_a = {p.name: p for p in ref_paths}
            by_name_b = {p.name: p for p in other_paths}
            pair_problems = []
            for fname in sorted(by_name_a):
                pair_problems.extend(
                    compare_csvs(by_name_a[fname], by_name_b[fname], key=key, tolerance=tolerance)
                )
        else:
            pair_problems = _compare_rows(ref_rows, arm_rows[other_name], tolerance=tolerance)
        for cell, prob in pair_problems:
            problems_by_cell.setdefault(cell, []).append(tag(other_name, prob))

    all_cells = sorted({cell for rows in arm_rows.values() for cell in rows})
    cell_records = []
    for cell in all_cells:
        key_map = dict(zip(key, cell))
        cell_problems = list(problems_by_cell.get(cell, []))
        elements_by_arm = {}
        explicit_elements = False
        for name in arm_names:
            row = arm_rows[name].get(cell)
            if row is None:
                continue
            if row.get("output_elements") is not None and str(row.get("output_elements")).strip() != "":
                explicit_elements = True
            try:
                elements_by_arm[name] = cell_elements(row)
            except ValueError:
                prob = tag(name, "malformed:output_elements") if name != ref_name else "malformed:output_elements"
                if prob not in cell_problems:
                    cell_problems.append(prob)
                elements_by_arm[name] = None

        non_null_sizes = [v for v in elements_by_arm.values() if v is not None]
        elements = elements_by_arm.get(ref_name)
        if elements is None and non_null_sizes:
            elements = non_null_sizes[0]
        if len(set(non_null_sizes)) > 1 and "output_elements" not in cell_problems:
            cell_problems.append("output_elements")

        use_full = bool(full_tensor_below > 0 and elements is not None and elements < full_tensor_below)
        comparison = "full" if use_full else "scalars"
        if full_tensor_below > 0 and elements is None:
            if "full_tensor:unknown_size" not in cell_problems:
                cell_problems.append("full_tensor:unknown_size")

        if use_full:
            row_a = ref_rows.get(cell)
            seen_tensors = {}
            for other_name in arm_names[1:]:
                row_b = arm_rows[other_name].get(cell)
                if (row_a is None or row_b is None
                        or row_a.get("status") != "ok" or row_b.get("status") != "ok"):
                    continue
                path_a, err_a = _resolve_tensor_path(ref_dirs[cell], row_a.get("tensor_file"))
                path_b, err_b = _resolve_tensor_path(arm_dirs[other_name][cell], row_b.get("tensor_file"))
                if err_a or err_b:
                    err = "unsafe_path" if "unsafe_path" in (err_a, err_b) else "missing"
                    cell_problems.append(tag(other_name, f"full_tensor:{err}"))
                    continue
                for arm_label, tensor_path in ((ref_name, path_a), (other_name, path_b)):
                    st = tensor_path.stat()
                    tid = (st.st_dev, st.st_ino)
                    if tid in seen_tensors and seen_tensors[tid][0] != arm_label:
                        prev_arm, prev_path = seen_tensors[tid]
                        raise ValueError(
                            f"arms {prev_arm!r} and {arm_label!r} resolve to the same tensor dump "
                            f"({prev_path} and {tensor_path}); cross-implementation comparison "
                            f"requires distinct sources"
                        )
                    seen_tensors.setdefault(tid, (arm_label, tensor_path))
                try:
                    vals_a = read_tensor(path_a)
                    vals_b = read_tensor(path_b)
                except (OSError, ValueError):
                    cell_problems.append(tag(other_name, "full_tensor:malformed"))
                    continue
                diff = compare_full(vals_a, vals_b, rtol=rtol, atol=atol)
                if diff is not None:
                    cell_problems.append(tag(other_name, f"full_tensor:index={diff}"))
                elif elements > 0 and len(vals_a) == 0:
                    cell_problems.append(tag(other_name, "full_tensor:empty"))
                elif explicit_elements and len(vals_a) != elements:
                    cell_problems.append(tag(other_name, "full_tensor:length"))

        cell_records.append({
            "cell": format_cell(key_map),
            "key": key_map,
            "elements": elements,
            "comparison": comparison,
            "agreed": not cell_problems,
            "problems": cell_problems,
        })

    ok = bool(cell_records) and all(c["agreed"] for c in cell_records)
    return {
        "diagnostics": list(DIAGNOSTICS),
        "tolerance": tolerance,
        "full_tensor_below": int(full_tensor_below),
        "full_tensor_rtol": rtol,
        "full_tensor_atol": atol,
        "arms": arm_names,
        "key": list(key),
        "ok": ok,
        "status": "clean" if ok else "failed",
        "cells": cell_records,
    }


def format_failures(record):
    """One-line summary of every disagreeing cell and value in a `compare_arms` record."""
    failed = [c for c in record.get("cells") or [] if not c.get("agreed")]
    if not failed:
        return "no cells compared"
    return "; ".join(f"{c['cell']} ({', '.join(c['problems'])})" for c in failed)
