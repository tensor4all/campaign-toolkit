"""The cross-implementation diagnostic of docs/cross-implementation-verification.md (#29).

Every arm computes `sum`, `sum_sq`, `max_abs` and `weighted` from its own output buffer, outside
the timed region, and writes them to its `verify-*.csv`. This module is the reference definition
of the weights and the agreement rule that other languages must reproduce, and `compare_csvs`
compares two arms' verify CSVs. Nothing in the toolkit calls it yet: the recorder does not read
another arm's `verify-*.csv` or record `verification.diagnostics` in `run.yaml`, so no run has
been checked against an independent implementation by this module.
"""
import csv
import math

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
    distinct cells into one and silently drop their disagreements.
    """
    def read(path):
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

    left, right = read(path_a), read(path_b)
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
