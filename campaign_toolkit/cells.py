"""Exact cell selection over (regime, family, shape, dtype, order, threads).

A campaign suite declares a grid; a split submission needs to run an arbitrary
subset of that grid without measuring the Cartesian product around it.  A cell
is the six-axis identity named in the declaration, independent of batch (the
declaration supplies batch for the selected shape).  The selector is accepted
from a JSON/YAML list of objects, a JSON string, ``key=value`` pairs or the
slash shorthand ``regime/family/shape/dtype/order/threads``.
"""
from __future__ import annotations

import json
import pathlib

import yaml

AXES = ("regime", "family", "shape", "dtype", "order", "threads")


class CellSelectionError(ValueError):
    """An invalid or undeclared cell selector."""


def _normalize_threads(value):
    text = str(value).strip()
    if text.endswith(("T", "t")):
        text = text[:-1]
    try:
        n = int(text)
    except ValueError as exc:
        raise CellSelectionError(f"invalid threads {value!r}: expected a positive integer") from exc
    if n < 1:
        raise CellSelectionError(f"invalid threads {value!r}: expected a positive integer")
    return n


def _normalize_item(item):
    if isinstance(item, str):
        text = item.strip()
        if text.count("/") == 5:
            parts = text.split("/")
            item = dict(zip(AXES, parts))
        else:
            raise CellSelectionError(
                f"invalid cell {item!r}: expected regime/family/shape/dtype/order/threads or a mapping"
            )
    if not isinstance(item, dict):
        raise CellSelectionError(f"invalid cell {item!r}: expected a mapping of the six axes")
    item = dict(item)
    if "shape" not in item and "n" in item:
        item["shape"] = item.pop("n")
    if "order" not in item:
        item["order"] = ""
    missing = [key for key in ("regime", "family", "shape", "dtype", "threads") if key not in item]
    if missing:
        raise CellSelectionError(f"cell {item!r} is missing axis/axes {', '.join(missing)}")
    order = str(item.get("order") if item.get("order") is not None else "").strip()
    if order == "-":
        order = ""
    out = {
        "regime": str(item["regime"]).strip(),
        "family": str(item["family"]).strip(),
        "shape": str(item["shape"]).strip(),
        "dtype": str(item["dtype"]).strip(),
        "order": order,
        "threads": _normalize_threads(item["threads"]),
    }
    if any(not out[key] for key in ("regime", "family", "shape", "dtype")):
        raise CellSelectionError(f"cell {item!r} has an empty required axis")
    return out


def parse_selector(values):
    """Parse one or more CLI selector tokens into a list of six-axis cell dicts."""
    if isinstance(values, (str, dict)):
        values = [values]
    parsed: list[dict] = []
    for raw in values or ():
        if isinstance(raw, dict):
            items = [raw]
        else:
            text = str(raw).strip()
            if not text:
                continue
            if text.startswith(("[", "{")):
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    data = yaml.safe_load(text)
            elif "=" in text and "/" not in text:
                data = {}
                for pair in text.split(","):
                    if "=" not in pair:
                        raise CellSelectionError(f"invalid cell selector pair {pair!r}")
                    key, value = pair.split("=", 1)
                    data[key.strip()] = value.strip()
            else:
                path = pathlib.Path(text)
                try:
                    is_file = path.is_file()
                except OSError:
                    is_file = False
                if is_file:
                    if path.suffix.lower() == ".json":
                        data = json.loads(path.read_text())
                    else:
                        data = yaml.safe_load(path.read_text())
                else:
                    data = text
            if isinstance(data, dict) and "cells" in data and len(data) == 1:
                data = data["cells"]
            if isinstance(data, (str, dict)):
                items = [data]
            elif isinstance(data, list):
                items = data
            else:
                raise CellSelectionError(f"invalid cell selector {raw!r}")
        for item in items:
            parsed.append(_normalize_item(item))
    deduped, seen = [], set()
    for cell in parsed:
        key = tuple(cell[axis] for axis in AXES)
        if key not in seen:
            seen.add(key)
            deduped.append(cell)
    if not deduped:
        raise CellSelectionError("no cell was selected")
    return deduped


def cell_key(cell):
    """The six-axis key of an internal or recorded cell mapping."""
    return (
        str(cell.get("regime", "")),
        str(cell.get("family", "")),
        str(cell.get("shape", "")),
        str(cell.get("dtype", cell.get("dtype", ""))),
        str(cell.get("order") or ""),
        str(cell.get("threads", "")),
    )


def record_cell(cell):
    """The six-axis mapping recorded under ``run_spec.cells`` in run.yaml."""
    out = {
        "regime": str(cell["regime"]),
        "family": str(cell["family"]),
        "shape": str(cell["shape"]),
        "dtype": str(cell["dtype"]),
        "order": str(cell.get("order") or ""),
        "threads": int(cell["threads"]),
    }
    # Batch is not a selector axis; retain it only when the declaration is not the default
    # single batch, so the exact recorded grid is unambiguous.
    if int(cell.get("batch", 1)) != 1:
        out["batch"] = int(cell["batch"])
    return out


def declared_cells(suite, arm, profile):
    """Every cell the suite currently declares for this arm and profile, in declaration order."""
    from . import campaign

    spec = campaign.run_spec(suite)
    dtypes = [str(v) for v in spec["dtypes"]]
    orders = [str(v) for v in spec.get("order", [""])]
    out, seen = [], set()
    for pop in campaign.populations(suite, arm, profile):
        threads = [int(t) for t in campaign.population_threads(suite, profile, pop)]
        for family in pop["families"]:
            for shape in pop["n"]:
                for dtype in dtypes:
                    for order in orders:
                        for nthreads in threads:
                            for batch in pop["batch"]:
                                cell = {
                                    "regime": str(pop["regime"]),
                                    "family": str(family),
                                    "shape": str(shape),
                                    "dtype": dtype,
                                    "order": order,
                                    "threads": nthreads,
                                    "batch": int(batch),
                                }
                                key = cell_key(cell) + (cell["batch"],)
                                if key not in seen:
                                    seen.add(key)
                                    out.append(cell)
    return out


def select_cells(requested, declared):
    """Match the requested exact cells against the declared grid, preserving selector order."""
    by_axes = {}
    for cell in declared:
        by_axes.setdefault(cell_key(cell), []).append(cell)
    selected = []
    unknown = []
    for item in requested:
        matches = by_axes.get(cell_key(item))
        if not matches:
            unknown.append(format_label(item))
            continue
        selected.extend(matches)
    if unknown:
        raise CellSelectionError(
            "selected cell(s) are not declared by this suite/profile: " + ", ".join(unknown)
        )
    # Deduplicate while keeping selection / declaration order.
    out, seen = [], set()
    for cell in selected:
        key = cell_key(cell) + (cell.get("batch"),)
        if key not in seen:
            seen.add(key)
            out.append(cell)
    return out


def format_label(cell):
    return (f"{cell.get('regime')}/{cell.get('family')}/{cell.get('shape')}/"
            f"{cell.get('dtype')}/{cell.get('order') or '-'}/{cell.get('threads')}T")


def shape_dims(shape, family=""):
    """Map a declared shape name to the CSV `(m, n, k)` columns for a family.

    `N` is a scalar/normal shape (`m=n=N`, and `k=N` for `gemm`), `MxN` is a
    two-index square/rectangular shape with no `k`, and `MxKxN` names all three
    indices.  Filtering rows and validating v2 evidence both use this mapping.
    """
    parts = str(shape).split("x")
    if len(parts) == 1:
        m = n = parts[0]
        k = m if family == "gemm" else ""
    elif len(parts) == 2:
        m, n = parts
        k = ""
    elif len(parts) == 3:
        m, k, n = parts
    else:
        raise CellSelectionError(f"invalid shape {shape!r}: expected N, MxN or MxKxN")
    return str(m), str(n), str(k)


def row_dims(row):
    """The CSV `(m, n, k)` identity of one row, as strings."""
    return (str(row.get("m", "")), str(row.get("n", "")),
            str(row.get("k", "")))


def shape_from_dims(m, n, k, family=""):
    """The canonical shape name of CSV dimensions (a scalar `gemm` reads as `N`)."""
    m, n, k = str(m), str(n), str(k)
    if k:
        if family == "gemm" and m == n == k:
            return m
        return f"{m}x{k}x{n}"
    return n if m == n else f"{m}x{n}"


def shape_from_row(row, family=None):
    """The canonical declared shape name of a CSV row (`N`, `MxN` or `MxKxN`)."""
    m, n, k = row_dims(row)
    return shape_from_dims(m, n, k, family or "")


def row_matches(cell, row):
    """Whether one CSV row belongs to an exact internal cell."""
    if str(row.get("regime", "")) != str(cell["regime"]):
        return False
    family = str(row.get("family", ""))
    if family != str(cell["family"]):
        return False
    if str(row.get("dtype", "")) != str(cell["dtype"]):
        return False
    order = str(row.get("order") or "")
    if order != str(cell.get("order") or ""):
        return False
    if row_dims(row) != shape_dims(cell["shape"], family):
        return False
    if str(row.get("threads", "")) != str(cell["threads"]):
        return False
    if "batch" in row and row.get("batch") not in (None, ""):
        if str(row.get("batch")) != str(cell.get("batch", row.get("batch"))):
            return False
    return True


def check_complete_orders(selected, declared):
    """Refuse an exact selection that drops a declared order of a selected cell.

    The harness invocation filters carry no `order` flag, so a harness that
    emits several orders still runs every declared order for the selected
    family/shape/dtype/threads/batch.  Keeping the "only those cells" contract
    therefore means selecting all declared orders of every selected cell.
    """
    declared_orders = {}
    for cell in declared:
        key = (cell["regime"], cell["family"], cell["shape"], cell["dtype"],
               str(cell["threads"]), int(cell.get("batch", 1)))
        declared_orders.setdefault(key, set()).add(str(cell.get("order") or ""))
    selected_orders = {}
    for cell in selected:
        key = (cell["regime"], cell["family"], cell["shape"], cell["dtype"],
               str(cell["threads"]), int(cell.get("batch", 1)))
        selected_orders.setdefault(key, set()).add(str(cell.get("order") or ""))
    missing = []
    for key, orders in selected_orders.items():
        absent = sorted(declared_orders.get(key, set()) - orders)
        if absent:
            missing.append(f"{key[0]}/{key[1]}/{key[2]}/{key[3]}/{key[4]}T"
                           f"{'/{key[5]}' if key[5] != 1 else ''}: {','.join(absent)!r}")
    if missing:
        raise CellSelectionError(
            "exact selection cannot narrow the order axis: harness invocations do not "
            "pass an order filter, so each selected cell must include every declared "
            "order for its regime/family/shape/dtype/threads/batch (missing "
            + "; ".join(missing) + ")"
        )


def group_for_invocation(cells):
    """Group cells into exact (families, dtypes, batch, shapes) invocations.

    Families that share dtype, batch and the exact set of shapes run in one harness
    process (`--family a,b,c`), and then invocations that share families, batch and
    shapes combine their dtypes (`--dtype f64,c64`). Each invocation's Cartesian
    product stays identical to the selected cells.
    """
    by_family: dict[tuple, list[str]] = {}
    for cell in cells:
        key = (cell["family"], cell["dtype"], int(cell.get("batch", 1)))
        shapes = by_family.setdefault(key, [])
        if cell["shape"] not in shapes:
            shapes.append(cell["shape"])
    by_dtype: dict[tuple, dict] = {}
    for (family, dtype, batch), shapes in by_family.items():
        merge_key = (dtype, batch, frozenset(shapes))
        entry = by_dtype.get(merge_key)
        if entry is None:
            by_dtype[merge_key] = {
                "families": [family],
                "dtype": dtype,
                "batch": batch,
                "shapes": shapes,
            }
        else:
            entry["families"].append(family)
    merged: dict[tuple, dict] = {}
    for entry in by_dtype.values():
        merge_key = (frozenset(entry["families"]), entry["batch"], frozenset(entry["shapes"]))
        combined = merged.get(merge_key)
        if combined is None:
            merged[merge_key] = {
                "families": list(entry["families"]),
                "dtypes": [entry["dtype"]],
                "batch": entry["batch"],
                "shapes": list(entry["shapes"]),
            }
        else:
            combined["dtypes"].append(entry["dtype"])
    return list(merged.values())


def selected_record_cells(cells):
    return [record_cell(cell) for cell in cells]
