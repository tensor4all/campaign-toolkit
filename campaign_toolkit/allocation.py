"""The CPU set a measured process was actually given, judged against the one the row declares.

colmat-benchmark#172. A row's label (`ohtaka-fat`, `16T`) and the CPU list the profile declares for it
are claims about placement. On a Slurm host the site's model is `-c <threads>` and `srun`, so the
scheduler, not the profile, decides where the threads land, and `taskset -c <declared>` silently
intersects the declaration with the job's cpuset. This module reads what the *measured process*
reported about itself and says whether the claim held:

* The harness writes `<csv>.affinity` beside every CSV: `observed_cpus` is the `Cpus_allowed_list` of
  `/proc/self/status` read inside the measured process, `placement` says who named the CPUs --
  `declared` (the wrapper pinned the process to the profile's list) or `allocated` (the scheduler
  placed it and the list is its answer).
* `judge` compares every cell's observed set with the row's declaration and applies the NUMA symmetry
  rule colmat-benchmark#171 applies to declared rows: the per-node counts of the nodes the row uses
  differ by at most one and no node between the first and last used node is empty. The node of a CPU
  comes from `host.numa.cpulists`, which the recorder reads from the host.

A row that fails either test makes the run fail; the manifest still records it, and the page says so.
"""
from __future__ import annotations

import pathlib

from . import hostinfo

SOURCE = ("Cpus_allowed_list of /proc/self/status, read inside the measured process "
          "(the harness's <csv>.affinity sidecar)")
PLACEMENTS = ("declared", "allocated")


def read_sidecar(csv_path) -> dict | None:
    """The `key: value` lines of `<csv_path>.affinity`, or None when the harness wrote none."""
    path = pathlib.Path(str(csv_path) + ".affinity")
    try:
        text = path.read_text()
    except OSError:
        return None
    fields = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    return fields


def node_counts(cpus, cpulists) -> tuple[dict, list]:
    """CPUs per NUMA node (`{node: count}`, every node of the host) and the CPUs in no node."""
    owner = {}
    for node, text in cpulists.items():
        for cpu in hostinfo.parse_cpu_list(text):
            owner[cpu] = int(node)
    counts = {int(node): 0 for node in cpulists}
    stray = []
    for cpu in cpus:
        if cpu in owner:
            counts[owner[cpu]] += 1
        else:
            stray.append(cpu)
    return dict(sorted(counts.items())), stray


def symmetry_problems(counts: dict) -> list[str]:
    """The #171 rule on per-node counts: used nodes within one CPU of each other, none empty between."""
    used = [n for n, c in counts.items() if c]
    problems = []
    shown = "/".join(str(counts[n]) for n in sorted(counts))
    if used and max(counts[n] for n in used) - min(counts[n] for n in used) > 1:
        problems.append(f"per-node counts {shown} differ by more than one "
                        f"(a row is floor(t/s) / ceil(t/s) CPUs over the s nodes it uses)")
    if used and any(counts[n] == 0 for n in range(used[0], used[-1] + 1) if n in counts):
        problems.append(f"per-node counts {shown} leave a node inside the span of the row empty")
    return problems


def judge_row(threads, declared: str, cells: list[dict | None], cpulists: dict | None,
              required: str = "allocated") -> dict:
    """One row's record: what its cells reported, who named the CPUs, and what is wrong.

    `required` is the placement the profile promises (colmat-benchmark#176): a row whose cells say
    anything else is a problem, so `require_allocation: true` next to `placement: declared` rows cannot
    publish."""
    problems = []
    reported = [c for c in cells if c is not None]
    if not reported:
        problems.append("no cell reported its Cpus_allowed_list: the CPU set of this row is unverified")
        return {"placement": None, "declared": declared, "recorded": None, "recorded_count": None,
                "nodes": None, "cells": 0, "matches_declaration": False, "symmetric": None,
                "problems": problems}
    if len(reported) < len(cells):
        problems.append(f"{len(cells) - len(reported)} of {len(cells)} cells reported no "
                        f"Cpus_allowed_list")
    want = hostinfo.parse_cpu_list(declared) if declared and declared != "unpinned" else None
    seen = {}
    for cell in reported:
        raw = cell.get("observed_cpus", "")
        try:
            seen[raw] = hostinfo.parse_cpu_list(raw)
        except ValueError:
            problems.append(f"unreadable observed_cpus {raw!r}")
    placements = sorted({c.get("placement") or "" for c in reported})
    if "" in placements:
        problems.append("a cell did not say who placed it (`placement:` is missing from its report)")
    placements = [p for p in placements if p]
    if any(p not in PLACEMENTS for p in placements):
        problems.append(f"unknown placement {placements}; expected one of {list(PLACEMENTS)}")
    if len(placements) > 1:
        problems.append(f"the row's cells disagree on who placed them: {placements}")
    wrong = [p for p in placements if p in PLACEMENTS and p != required]
    if wrong:
        problems.append(f"the profile requires `placement: {required}` but the cells say {wrong}: "
                        + ("nothing launched the measured process through the site's placement "
                           "(`srun -c <threads>`), so the set is one this harness declared, not one the "
                           "site allocated" if required == "allocated" else
                           "the process was placed by the site, not pinned to the declared set"))
    recorded = None
    for raw, cpus in seen.items():
        shown = hostinfo.format_cpu_list(cpus)
        if want is not None and sorted(set(cpus)) != sorted(set(want)):
            problems.append(f"declared `{declared}` but the measured process was allowed `{shown}` "
                            f"({len(set(cpus))} CPUs, not {len(set(want))})")
    if len(seen) > 1:
        problems.append("the row's cells ran on different CPU sets: "
                        + "; ".join(f"`{hostinfo.format_cpu_list(c)}`" for c in seen.values()))
    first = next(iter(seen.values()), None)
    if first is not None:
        recorded = hostinfo.format_cpu_list(first)
        if len(set(first)) != threads:
            problems.append(f"{len(set(first))} CPUs recorded for a {threads}T row")
    matches = bool(seen) and want is not None and all(
        sorted(set(c)) == sorted(set(want)) for c in seen.values())
    counts = None
    symmetric = None
    if first is not None and cpulists:
        counts, stray = node_counts(sorted(set(first)), cpulists)
        if stray:
            problems.append(f"CPUs {hostinfo.format_cpu_list(stray)} are in no NUMA node of host.numa")
        sym = symmetry_problems(counts)
        symmetric = not sym
        problems += sym
    return {"placement": placements[0] if len(placements) == 1 and placements[0] in PLACEMENTS else None,
            "declared": declared, "recorded": recorded,
            "recorded_count": len(set(first)) if first is not None else None,
            "nodes": "/".join(str(counts[n]) for n in sorted(counts)) if counts else None,
            "cells": len(reported), "matches_declaration": matches, "symmetric": symmetric,
            "problems": problems}


def judge(cpu_sets: dict, cells_by_threads: dict, cpulists: dict | None,
          required: str = "allocated") -> dict:
    """The manifest's `threads.allocation`: one record per row and an overall verdict.

    `cells_by_threads` maps a thread count to the sidecar dict of each of its cells (None for a cell
    that wrote none). A row of the manifest with no cell at all is itself a problem: its CPU set is
    stated on the page and nobody verified it."""
    rows = {}
    for key, declared in sorted(cpu_sets.items(), key=lambda kv: int(kv[0])):
        rows[key] = judge_row(int(key), declared, cells_by_threads.get(int(key), []), cpulists, required)
    return {"source": SOURCE, "required_placement": required, "ok": all(not r["problems"] for r in rows.values()), "rows": rows}


def problems_of(allocation: dict) -> list[str]:
    return [f"{key}T: {p}" for key, row in allocation["rows"].items() for p in row["problems"]]
