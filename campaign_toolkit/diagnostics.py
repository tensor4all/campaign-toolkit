"""The cross-implementation diagnostic of docs/cross-implementation-verification.md (#29).

Every arm computes `sum`, `sum_sq`, `max_abs` and `weighted` from its own output buffer, outside
the timed region, and writes them to its `verify-*.csv`. The recorder compares two arms' values
with `compare`; no arm needs anything but to emit the same columns. This module is the reference
definition of the weights and the agreement rule that other languages must reproduce.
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


def compare(a, b, tolerance=TOLERANCE):
    """The names of the diagnostics on which the two arms disagree (empty: they agree)."""
    return [name for name in DIAGNOSTICS if not agree(float(a[name]), float(b[name]), tolerance)]


def compare_full(a, b, rtol=FULL_RTOL, atol=FULL_ATOL):
    """The first row-major index at which two full tensors differ beyond `rtol`/`atol`, or None.

    A length mismatch is a difference at the first index past the shorter one.
    """
    for i, (x, y) in enumerate(zip(a, b)):
        if not abs(x - y) <= atol + rtol * max(abs(x), abs(y)):
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_csvs(path_a, path_b, key=("regime", "family", "dtype", "order", "m", "n", "k", "batch",
                                      "threads"), tolerance=TOLERANCE):
    """Compare two arms' verify CSVs cell by cell; returns [(cell, diagnostic)] disagreements.

    A cell present in one file only, or not `ok` in either, is reported as `status`. The
    comparison is by `key` columns, so the arms may list their cells in any order and the arm's
    own `row` column is deliberately not part of it.
    """
    def read(path):
        with open(path, newline="") as handle:
            return {tuple(r.get(k, "") for k in key): r for r in csv.DictReader(handle)}

    left, right = read(path_a), read(path_b)
    problems = []
    for cell in sorted(set(left) | set(right)):
        a, b = left.get(cell), right.get(cell)
        if a is None or b is None or a.get("status") != "ok" or b.get("status") != "ok":
            problems.append((cell, "status"))
            continue
        problems.extend((cell, name) for name in compare(a, b, tolerance))
    return problems
