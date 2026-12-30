#!/usr/bin/env python3
"""Turn one run's harness CSVs into the tracked report for a (profile, suite) cell.

Only the numbers that came from a verified run are published: every row here was
gated by the harness's verify pass before the timing pass started. A run whose verify was
narrowed to some shapes (`verification.grid`) says so above its tables, and which shapes the
pass covered.

The page is read in this order, so a reader meets the result before the paperwork: a five-line
summary (hardware, date, library revision and version, vendor arm, host role), the charts (or the
profile's chart page), then the tables - one per (family, regime, dtype, order), thread budgets as
columns, families folded open on the campaign's default variant - and, folded at the end, the
measurement conditions and provenance the run recorded. The prose every page of a campaign would
otherwise repeat (what a cell means, and what these numbers cannot show) lives in
`docs/measurement-scope.md`, which the page links; the campaign's own shared prose stays in its
suite declaration, which the page links too. The Markdown is the source of truth: the site renders
it, and `<details>` is the only thing added for the HTML.
"""
import argparse
import csv
import hashlib
import itertools
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys

import yaml

from . import allocation, descriptor, quiet_cell, timing_evidence
from .campaign import (below_timing_baseline, case_dims, load, page_relative, provider_of,
                       relative_or_self, same_name)


def columns():
    return descriptor.current().csv_columns


def read_rows(csv_paths):
    """Rows from the run CSVs, tagged with the repeat they came from.

    A repeat is one complete pass over the declared populations. Legacy rows
    contain a best time; v2 retains chronological calls whose per-process median
    is re-derived during reporting.
    """
    cols = columns()
    rows = []
    for path in csv_paths:
        repeat = pathlib.Path(path).stem.split("-")[0]  # run0-small-8t -> run0
        with open(path) as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                missing = [c for c in cols if c not in row]
                if missing:
                    raise SystemExit(f"{path}: missing columns {missing}")
                row["repeat"] = repeat
                rows.append(row)
    return rows


def case_name(row, variants=False):
    shape = case_dims(int(row["m"]), int(row["n"]), row.get("k", ""))
    name = f"{row['family']}/{shape}/b{row['batch']}"
    return name + (f" [{row['note']}]" if variants and row.get('note') else '')


def report_axes(rows, policy):
    axes = descriptor.current().case_axes
    # V2 validates order even when the campaign omitted it from its display axes.
    if policy and policy['version'] == 2 and 'order' not in axes and any(r.get('order') for r in rows):
        return [*axes, 'order']
    return axes


def best_per_case(rows, policy=None, omissions=()):
    """(regime, case, dtype, *axes, threads) -> engine row -> times, and skipped cases.

    A declared case axis is part of the key, so a cell of one order is never pooled with
    the same shape of another. A skipped row of a cell the manifest declares omitted
    (`timing_evidence.declared_omissions`) is dropped by its base cell, whatever note it carries:
    the omission is already declared on the page, and it is neither a case of its own nor a
    "not applicable" skip.
    """
    from .timing_evidence import BASE, omitted_reason
    axes = report_axes(rows, policy)
    best, skipped, within, series = {}, {}, {}, {}
    v2 = policy is not None and policy['version'] == 2
    for row in rows:
        key = (row["regime"], case_name(row, variants=v2), row["dtype"],
               *(row[a] for a in axes), int(row["threads"]))
        if row["status"] == "skipped":
            if omissions and omitted_reason(tuple(row.get(c, '') for c in BASE), omissions) is not None:
                continue
            skipped.setdefault((row["regime"], int(row["threads"])), set()).add(
                f"{row['family']}/{row['m']}x{row['n']}")
            continue
        if row["status"] != "ok":
            continue
        times = best.setdefault(key, {}).setdefault(row["row"], [])
        if v2:
            from .timing_evidence import samples
            values = samples(row, policy['repetitions'])
            times.append(statistics.median(values))
            within.setdefault(key, {}).setdefault(row['row'], []).append(statistics.stdev(values))
            # Kept by explicit repeat identity: a ratio joins two engines of one start, never two
            # rows that merely happen to sit next to each other in a list.
            series.setdefault((key, row['row']), {})[row['repeat']] = times[-1]
        else:
            times.append(float(row["total_ms"]))
    return best, skipped, within, series


def rotation_ratios(series, key, engines, fork):
    """Rotation-averaged engine/fork ratio for one cell, and whether it is position-balanced.

    The per-start ratios are averaged in log space, so the result is the geometric mean of the
    ratios measured inside each process start. It removes a position effect only when every
    declared engine has a measured row (each engine then visits every row position once) and only
    under a position effect shared by the engines and stable across starts; the caller must keep
    that qualifier and the per-start ratios visible.
    """
    ratios, detail = {}, {}
    for engine in engines:
        if engine == fork:
            continue
        first, second = series.get((key, fork)) or {}, series.get((key, engine)) or {}
        shared = sorted(set(first) & set(second))
        if len(shared) < 2:
            ratios[engine] = None
            continue
        logs = [math.log(second[r]) - math.log(first[r]) for r in shared]
        ratios[engine] = math.exp(statistics.fmean(logs))
        detail[engine] = ' '.join(f'{math.exp(value):.3f}' for value in logs)
    return ratios, detail


def cell_statistics(series, key, engines):
    """(position-balanced?, worst between-start relative range, position-effect ratio or None).

    `between` is the largest relative range of a *single* engine's own per-start medians, so it
    measures variation between process starts rather than the difference between engines.
    `position` is exp(max - min) of the per-position mean log medians, and is defined only where
    every declared engine has a measured row in every start (a real Latin square) and only for the
    shared, start-invariant position model; it is None otherwise.
    """
    per_start = {engine: series.get((key, engine)) or {} for engine in engines}
    balanced = all(per_start.values())
    between = max(((max(values.values()) - min(values.values())) / statistics.median(values.values())
                   for values in per_start.values()
                   if len(values) > 1 and statistics.median(values.values()) > 0), default=0.0)
    position = None
    if balanced and len(engines) > 1 and len(per_start[engines[0]]) > 1:
        means = {}
        for repeat in per_start[engines[0]]:
            try:
                rotation = int(repeat[3:]) % len(engines)
            except ValueError:
                return balanced, between, None
            order = engines[rotation:] + engines[:rotation]
            for spot, engine in enumerate(order):
                means.setdefault(spot, []).append(math.log(per_start[engine][repeat]))
        if len(means) == len(engines):
            values = [statistics.fmean(positions) for positions in means.values()]
            position = math.exp(max(values) - min(values))
    return balanced, between, position


def spread_guide(best, within):
    """Run-level noise guide computed from the run's own rows: what counts as spread here.

    `within` is a descriptive spread read off the chronological calls, not a confidence interval,
    and the between-start range includes the rotating-order schedule, so this is a reading aid that
    lets a reader tell "this cell moved" from "this cell is noisy" without a model.
    """
    within_rel, between_rel, signal_rel = [], [], []
    for key, per_engine in best.items():
        for engine, medians in per_engine.items():
            center = statistics.median(medians) if medians else 0.0
            if center > 0:
                sds = within.get(key, {}).get(engine, [])
                within_rel += [sd / m for sd, m in zip(sds, medians) if m > 0]
                if len(medians) > 1:
                    between_rel.append((max(medians) - min(medians)) / center)
                    if center >= 1e-3:      # >= 1 us: below that a row is timer/scheduler jitter
                        signal_rel.append((max(medians) - min(medians)) / center)
    return {
        "within_median": statistics.median(within_rel) if within_rel else None,
        "between_median": statistics.median(between_rel) if between_rel else None,
        "between_worst": max(between_rel) if between_rel else None,
        "between_worst_signal": max(signal_rel) if signal_rel else None,
        "between_flagged": sum(1 for r in between_rel if r > 0.05),
        "between_cells": len(between_rel),
    }


def provider_text(prov):
    """One provider's identity as a report fragment."""
    text = f"`{prov['name']}`"
    if prov.get("version"):
        text += f" {prov['version']}"
    if prov.get("commit"):
        text += f" @ `{prov['commit']}`"
    if prov.get("tag"):
        text += f" tag `{prov['tag']}`"
    if prov.get("sha256"):
        text += f" sha256 `{prov['sha256']}`"
    if prov.get("note"):
        text += f" ({prov['note']})"
    return text


VERDICT_FLOOR = 0.05        # a difference below this is not reported even when the starts agreed
DISPATCH_US = 0.02          # below ~20 us/call the multi-thread rows pay thread-region start-up


MARGINAL = 0.6  # a verdict whose largest spread is at least this share of its difference is marginal


def comparison_verdict(best, within, key, row_names, min_ratio=1.0):
    """One verdict per other engine: `(ratio, band, marginal)` when the difference beats the spread.

    The band is the combined between-start spread of the two rows (sqrt of the two relative
    sample SDs) floored at 5%, so a cell is only annotated when the difference is larger than
    the spread the run itself recorded. `within` holds each row's per-process sample SDs, in the
    cell's own unit (the page prints their median as `W`).

    The relative band cannot hold a cell to the sentence the page's spread guide prints, "a cell
    whose `±`, `W` or between-start range is as large as the difference is not evidence": it
    compares a dimensionless spread with a log-ratio. In colmat-benchmark#121 a 4.46x ratio
    (|log| 1.49) cleared the 0.78 band that the noisy row's CV produced, while that row's `±`
    (239.7 ms) was larger than the 237.6 ms difference claimed. Three further rules withhold a
    verdict in the cell's own unit, and a fourth marks one that clears them all marginal. The
    printed cell carries both rows' `±` and `W`, so a reader can check those two bounds from it;
    the between-start range is max - min of the per-start medians recorded in the run's CSVs (the
    magnitude behind the page's `!` and `p` notes), which the legend names but the cell does not
    print.

    - the difference must exceed the *sum* of the two printed `±`: a median ± SD interval that
      overlaps the other row's is not a difference. The sum is at least the larger of the two, so
      the earlier "beyond each printed `±`" rule still holds. colmat-benchmark#102 ohtaka small
      cholesky 2048 64T printed "1.14x faster" for 21.19 ± 2.57 against 24.20 ± 0.45: the 3.01 ms
      difference beat the larger `±` but not their sum (3.02), and with two process sets the
      fork's between-start range was 3.63 ms (colmat-benchmark#102 review).
    - the difference must exceed each row's `W`. A row whose calls inside one process disagree
      by more than the difference is bimodal or contended, and its process median hides that: the
      same run's OpenBLAS lu 2048 128T was 783.7 ± 72.4 (W 1071.7) against a 720.9 ms difference.
      Such a cell gets `'unresolved'`, not a ratio: it is neither a difference nor its absence,
      and the honest fix is a rerun, not a number.
    - the difference must exceed each of the two compared rows' between-start range (max - min of
      its per-start medians), the magnitude behind the page's `!` and `p` notes: `!` says some
      row's range is over 5% of its median, and a position effect (`p`) appears as between-start
      motion. A row's range is at least as large as its own `±`, but the `±` rule compares the two
      rows' sum; the per-row range is what withholds an asymmetric cell where one row is quiet and
      the other moves between starts. campaign-toolkit#87 (colmat-benchmark zen5 qr_factor/n64/b1
      1T) printed `!` and "fork 3.44x faster" while the MKL per-start medians spanned 0.2325 ms
      against a 0.2115 ms difference. Unlike `W` — which flags a single process whose own calls
      disagreed (bimodal or contended, so its median is suspect and the cell needs a rerun, `?`) —
      the between-start range is ordinary variation across internally consistent starts, the same
      between-start spread `±` and the relative band measure; failing it means only that the
      difference does not clear the recorded run-to-run noise (`·`). This rule is tested after the
      `W` rule, so a cell that fails both still prints `?` and its rerun hint; a range-only
      failure is `·`.
    - a verdict that clears every rule but whose largest spread (the `±` sum, either `W` or either
      between-start range) is at least `MARGINAL` of the difference carries that share, and the
      page calls it marginal.

    `min_ratio` is the campaign's `timing.baseline.min_verdict_ratio` for a run recorded below the
    baseline (`below_timing_baseline`): such a run carries a known bias of a few percent, so a
    ratio inside it is not called either way (`False`, before the `W` rule is consulted).
    """
    fork = best.get(key, {}).get(row_names[0])
    if not fork or len(fork) < 2:
        return {}
    out = {}
    for engine in row_names[1:]:
        other = best.get(key, {}).get(engine)
        if not other or len(other) < 2:
            out[engine] = None
            continue
        fork_median, other_median = statistics.median(fork), statistics.median(other)
        if fork_median <= 0 or other_median <= 0:
            out[engine] = None
            continue
        band = max(math.hypot(statistics.stdev(fork) / fork_median,
                              statistics.stdev(other) / other_median), VERDICT_FLOOR)
        ratio = fork_median / other_median
        difference = abs(other_median - fork_median)
        spread = statistics.stdev(fork) + statistics.stdev(other)
        # The absolute max - min here is the same quantity `cell_statistics` and `spread_guide`
        # normalise by the median for the `!`/`p` notes; keep the two definitions together.
        ranges = [max(values) - min(values) for values in (fork, other)]
        if (abs(math.log(ratio)) <= band or difference <= spread
                or max(ratio, 1 / ratio) <= min_ratio):
            out[engine] = False
            continue
        rows_w = [statistics.median(sds) for sds in
                  (within.get(key, {}).get(row_names[0]), within.get(key, {}).get(engine)) if sds]
        if rows_w and difference <= max(rows_w):
            out[engine] = 'unresolved'
            continue
        if difference <= max(ranges):
            out[engine] = False
            continue
        share = max([spread] + ranges + rows_w) / difference
        out[engine] = (ratio, band, share if share >= MARGINAL else None)
    return out


def row_label(engine, report=None):
    """The name a row is printed under: the descriptor's `report.row_labels`, or the row itself.

    The harness names a row after what it measures (a provider variant, an order), and a campaign
    whose table is a competition may want to print the library's name instead. The key stays the
    row's own name: only the label changes.
    """
    report = descriptor.current().report if report is None else report
    return (report.get('row_labels') or {}).get(engine, engine)


def verdict_text(verdict, fork_us, other, subject='fork'):
    """`🔵 <subject> 2.5x faster than <row>` / `🔴 <subject> 2.5x slower than <row>` / `·` / `-`.

    The subject is the measured library and the object is named in the cell, so a BLAS row and an
    upstream row can never be confused when the columns are read apart: blue means the subject is
    faster than that named row, red means it is slower. The name comes from the descriptor's
    `report.subject`, because not every campaign measures a fork.
    """
    if verdict is None:
        return '-'
    if verdict is False:
        return '·'
    if verdict == 'unresolved':
        return f'`?` not evidence vs `{other}`: a row\'s `W` is as large as the difference (rerun)'
    ratio, _, marginal = verdict
    mark = '🔴' if ratio > 1 else '🔵'
    return (f'{mark} {subject} {max(ratio, 1 / ratio):.2f}× ' + ('slower' if ratio > 1 else 'faster')
            + f' than `{other}`'
            + (f' (marginal: spread {marginal:.2f} of the difference)' if marginal else ''))


def spread_guide_text(best, within):
    """One line telling a reader what spread looks like in this run, plus how to read it."""
    guide = spread_guide(best, within)
    if guide["between_cells"] < 1:
        return ("Spread guide: this run kept one process set per cell, so no between-start spread is "
                "available; the within-process SD of each row is still in its `W` value.")
    worst = (f", worst {guide['between_worst_signal']:.2%} among cells of 1 us or more "
             f"(a sub-microsecond row is timer and scheduler jitter, not kernel time)"
             if guide.get("between_worst_signal") is not None else "")
    return (
        f"Spread guide (computed from this run's own rows): per-engine between-start range median "
        f"{guide['between_median']:.2%}{worst}; "
        f"{guide['between_flagged']} of {guide['between_cells']} engine cells exceed 5% and carry `!`; "
        f"median within-process relative SD {guide['within_median']:.2%}. A cell whose `±`, `W` or "
        f"between-start range (the magnitude behind `!` and `p`) is as large as the difference you "
        f"are reading is not evidence of a regression."
    )


def baseline_line(manifest, below, baseline):
    """The header line of a run below the campaign's timing baseline, or `[]`."""
    if not below:
        return []
    version = manifest['timing_policy']['version']
    ratio = baseline.get('min_verdict_ratio')
    reference = f", {baseline['reference']}" if baseline.get('reference') else ""
    return [f"- timing baseline: **not comparable with this campaign's v{version} pages** "
            f"({'; '.join(below)}; the frozen v{version} settings are priming {baseline['prime_ms']} ms "
            f"and {baseline['reps']} reps{reference}). Too little priming reads a few percent fast, so "
            f"compare these cells only with runs recorded the same way"
            + (f"; a verdict here also needs a ratio beyond {ratio:.2f}×" if ratio and ratio > 1 else "")]


def harness_env_line(manifest):
    """The harness variables the recorder passed, as the manifest's `harness_env` records them."""
    env = manifest.get('harness_env')
    if not env:
        return []
    return ["- harness environment: " + ", ".join(
        f"`{name}={value}`" if value is not None else f"`{name}` unset" for name, value in env.items())]


def allocation_from_sidecars(manifest, run_dir):
    """The `threads.allocation` record the committed `<csv>.affinity` sidecars support.

    A manifest recorded before the judge existed (#102) has no `threads.allocation`, but the harness
    still wrote a sidecar beside every CSV. Rebuild the record from those files -- the row's thread
    count from its CSV, the declaration from `threads.cpu_sets`, the NUMA layout from `host.numa` --
    so an old dataset can be re-scored without re-measuring. None when no listed CSV has a sidecar.
    """
    threads = manifest["threads"]
    if threads.get("pinned") is False or not threads.get("cpu_sets"):
        return None
    cells_by_threads = {}
    found = False
    for name in manifest.get("result_files") or []:
        path = pathlib.Path(run_dir) / name
        sidecar = allocation.read_sidecar(path)
        if sidecar is not None:
            found = True
        try:
            with open(path) as handle:
                first = next(csv.DictReader(handle), None)
        except OSError:
            first = None
        if not first or not first.get("threads"):
            continue
        cells_by_threads.setdefault(int(first["threads"]), []).append(sidecar)
    if not found:
        return None
    # An old manifest does not say which placement its profile required. The sidecars do say what
    # each cell was; when all of them agree, that is the placement the dataset exercised. Rows that
    # disagree keep their per-row finding, and an absent placement stays the schema's default.
    placements = {cell.get("placement") for cells in cells_by_threads.values()
                  for cell in cells if cell and cell.get("placement") in allocation.PLACEMENTS}
    required = next(iter(placements)) if len(placements) == 1 else "allocated"
    numa = (manifest.get("host") or {}).get("numa") or {}
    return allocation.judge(threads["cpu_sets"], cells_by_threads, numa.get("cpulists"), required)


def allocation_tag(manifest, threads, allocation_record=None):
    """`, declared` / `, allocated` (and `, UNVERIFIED`/`, MISMATCH`) after a section's CPU set (#172)."""
    allocation_record = allocation_record or manifest["threads"].get("allocation")
    if not allocation_record:
        return ""
    row = allocation_record["rows"].get(str(threads))
    if row is None or row["problems"]:
        return f", {(row or {}).get('placement') or 'unverified'} - NOT AS DECLARED"
    return f", {row['placement']}, verified in the measured process"


def allocation_lines(manifest, run_dir=None, allocation_record=None):
    """The page lines for `threads.allocation`: per row, who named the CPUs, what the measured process
    reported, the per-node counts, and a warning for every row whose allocation is not its declaration.
    A manifest without the field reads the committed sidecars when `run_dir` is given; otherwise it says
    that its CPU sets are claims nobody read back."""
    allocation_record = allocation_record or manifest["threads"].get("allocation")
    if not allocation_record and run_dir is not None:
        allocation_record = allocation_from_sidecars(manifest, run_dir)
    if not allocation_record:
        if manifest["threads"].get("pinned") is False:
            return []
        return ["- CPU allocation: **not recorded** - the CPU sets above are the declared ones, "
                "never read back from the measured process"]
    out = [f"- CPU allocation: read from {allocation_record['source']}; **declared** = the wrapper pinned the "
           f"process to the profile's list, **allocated** = the scheduler placed it and the list is its "
           f"answer"]
    for key, row in sorted(allocation_record["rows"].items(), key=lambda kv: int(kv[0])):
        flag = "  **WARNING: " + "; ".join(row["problems"]) + "**" if row["problems"] else ""
        out.append(f"  - {key}T: **{row.get('placement') or 'unverified'}**, process allowed "
                   f"`{row['recorded'] or '-'}` ({row.get('recorded_count') or 0} CPUs"
                   + (f", per NUMA node {row['nodes']}" if row.get("nodes") else "")
                   + f", {row['cells']} cell(s) reported)"
                   + ("; matches the declaration" if row["matches_declaration"] and not row["problems"] else "")
                   + flag)
    required = allocation_record.get("required_placement")
    if required == "allocated":
        out.append("- CPU placement of this dataset: **(a) allocated** - every row was launched through the "
                   "site's placement (`srun -c <threads>`); the CPU set printed is the scheduler's answer.")
    elif required == "declared":
        out.append("- CPU placement of this dataset: **(b) declared set** - the wrapper pinned each row to "
                   "the profile's list; the site did not allocate it, and the set is a claim this harness "
                   "enforced and read back.")
    if not allocation_record["ok"]:
        out.append("  - **This run measured something other than its labels; it is not published.**")
    return out


def frequency_lines(manifest):
    """The page lines for `threads.frequency`: per row, the clock and temperature held during the
    cells, where the samples were taken from, and a warning for every row below its declared floor.
    A manifest recorded before this field existed has no lines and is not an error.
    """
    record = manifest["threads"].get("frequency")
    if not record:
        return []
    out = [f"- CPU frequency / temperature: sampled every {record['interval_s']:g} s from "
           f"{record['source']}"]
    for key, row in sorted(record["rows"].items(), key=lambda kv: int(kv[0])):
        freq = row.get("freq_khz")
        if row.get("cells") == 0:
            reading = "no successful cell"
        elif row.get("sample_count") == 0:
            reading = "no measurement produced (all cells unmeasured)"
        else:
            if freq:
                freq_text = f"min {freq['min']} kHz, mean {freq['mean']} kHz"
                if "median" in freq:
                    freq_text += f", median {freq['median']} kHz"
            else:
                freq_text = "frequency not readable (null)"
            temp_text = (f"max {row['temp_max_c']:g} °C" if row.get("temp_max_c") is not None
                         else "temperature not readable (null)")
            reading = f"{freq_text}; {temp_text}"
        where = ("**unobserved** (no observer CPU declared; sampled from the recorder's own CPUs)"
                 if row.get("unobserved") else f"observer `{row.get('observer_cpus') or '-'}`")
        guard = (f"; min_freq_khz {row['min_freq_khz']}"
                 if row.get("min_freq_khz") is not None else "; no frequency floor declared")
        flag = ("  **WARNING: " + "; ".join(row["problems"]) + "**"
                if row.get("problems") else "")
        out.append(f"  - {key}T: {reading}; {where}{guard} "
                   f"({row['cells']} cell(s), {row['sample_count']} sample(s)){flag}")
    has_unmeasured = any(
        row.get("status") == "unmeasured"
        or any(cell.get("status") == "unmeasured" for cell in (row.get("cell_measurements") or ()))
        for row in record["rows"].values()
    )
    has_below_floor = bool(record.get("frequency_below_floor")) or any(
        row.get("status") == "below_min_freq"
        or any(cell.get("status") == "below_min_freq" for cell in (row.get("cell_measurements") or ()))
        for row in record["rows"].values()
    )
    if has_unmeasured:
        if all(row["sample_count"] == 0 for row in record["rows"].values()):
            out.append("  - **no measurement produced: all cells are unmeasured; not published.**")
        else:
            out.append("  - **This run has missing frequency evidence; it is not published.**")
    elif has_below_floor:
        if "frequency_below_floor" in record or record.get("ok"):
            below_cnt = record.get("below_floor_count")
            below_cells = record.get("below_floor_cells") or []
            if isinstance(below_cnt, int) and not isinstance(below_cnt, bool) and below_cnt > 0:
                cell_part = f" across {len(below_cells)} cell(s)" if below_cells else ""
                out.append(f"  - **WARNING: sampled frequency fell below the profile's `min_freq_khz` "
                           f"({below_cnt} sample(s){cell_part}; recorded; run kept).**")
            else:
                out.append("  - **WARNING: sampled frequency fell below the profile's `min_freq_khz` "
                           "(recorded; run kept).**")
        else:
            out.append("  - **This run has missing frequency evidence or a row below its profile's "
                       "`min_freq_khz`; it is not published.**")
    elif not record["ok"]:
        out.append("  - **This run has missing frequency evidence or a row below its profile's "
                   "`min_freq_khz`; it is not published.**")
    return out


def quiet_cell_lines(manifest, run_dir=None):
    """One summary line for the Slurm job-side quiet-cell harness, or `[]` when unused.

    Reads `manifest['quiet_cell']` first and falls back to `quiet.json` beside `run.yaml`,
    so both `record_run`-integrated runs and runs wrapped externally by `scripts/bench_ram.sh`
    surface their RAM-staging and service stop/restore state in one line on the page.
    """
    record = manifest.get("quiet_cell")
    if not record and run_dir is not None:
        record = quiet_cell.read_sidecar(run_dir)
    if not record:
        return []
    return [quiet_cell.format_report_line(record)]


def cross_verification_lines(manifest):
    """Summary line for cross-implementation verification (#29), or `[]` for a single-arm run.

    A page may state that an independent implementation agreed on the four diagnostics only when
    another arm's values were actually compared (`verification.diagnostics` recorded); never
    "verified against X" when only scalars were compared or when no other arm was checked.
    """
    record = manifest.get("verification") or {}
    if "diagnostics" not in record:
        return []
    arms = record.get("arms") or []
    ref_arm = arms[0] if arms else "?"
    other_text = ", ".join(f"`{a}`" for a in arms[1:])
    diags = ", ".join(f"`{name}`" for name in record.get("diagnostics") or [])
    tol = record.get("tolerance", 1e-9)
    threshold = record.get("full_tensor_below", 0)
    rtol = record.get("full_tensor_rtol", 1e-8)
    atol = record.get("full_tensor_atol", 1e-10)
    cells = record.get("cells") or []
    if not record.get("ok"):
        failed = [f"`{c['cell']}` ({', '.join(c['problems'])})" for c in cells if not c.get("agreed")]
        return [f"**WARNING: cross-implementation diagnostics against {other_text} FAILED** "
                f"({'; '.join(failed) or 'disagreement recorded'}). **This run is not published.**"]
    if threshold > 0 and any(c.get("comparison") == "full" for c in cells):
        return [f"Cross-implementation diagnostics: independent implementation {other_text} agreed "
                f"with `{ref_arm}` on the four diagnostics ({diags}, relative tolerance {tol:g}); "
                f"outputs below {threshold} elements also passed entry-wise full-tensor comparison "
                f"(rtol {rtol:g}, atol {atol:g}). The `verify` column in each table states per cell "
                f"whether full-tensor or four-scalar comparison applied."]
    return [f"Cross-implementation diagnostics: independent implementation {other_text} agreed "
            f"with `{ref_arm}` on the four diagnostics ({diags}, relative tolerance {tol:g}); no "
            f"full-tensor comparison applied (the four scalars are a diagnostic, not a full "
            f"entry-wise proof). The `verify` column in each table states per cell which "
            f"comparison applied."]


def cross_verification_index(manifest, axes, v2):
    """Map `(regime, case, dtype, *axes, threads)` -> `verification.cells` entry, or `{}`."""
    record = manifest.get("verification") or {}
    if "diagnostics" not in record:
        return {}
    index = {}
    for entry in record.get("cells") or []:
        ck = entry.get("key") or {}
        if not (ck.get("regime") and ck.get("family") and ck.get("m") and ck.get("n")
                and ck.get("batch") and ck.get("threads")):
            continue
        try:
            shape = case_dims(int(ck["m"]), int(ck["n"]), ck.get("k", ""))
            threads = int(ck["threads"])
        except ValueError:
            continue
        case = f"{ck['family']}/{shape}/b{ck['batch']}"
        if v2 and ck.get("note"):
            case = f"{case} [{ck['note']}]"
        key = (ck["regime"], case, ck.get("dtype", ""), *(ck.get(a, "") for a in axes), threads)
        index[key] = entry
    return index


def cell_verification_text(entry):
    """Per-cell wording for the table's `verify` column (#29)."""
    if entry is None:
        return "timed only"
    comp = "full tensor" if entry.get("comparison") == "full" else "4 scalars"
    if entry.get("agreed"):
        return comp
    return f"FAIL ({comp}): {', '.join(entry.get('problems') or ['failed'])}"


def failed_cells_lines(manifest):
    """The page's record of cells that were measured and broke (#163), or nothing.

    Not the same as `-` (a row with no measurement) or `skipped` (the harness said not applicable):
    these cells ran, and their command failed, so the numbers around them are the survivors of a
    run that lost a piece.
    """
    failed = manifest.get("failed_cells") or []
    if not failed:
        return []
    out = ["## FAILED cells - measured and broke, not `n/a`", "",
           f"**{len(failed)} timing cell(s) of this run failed.** Each has no numbers on this page; "
           "a table that lacks a cell for these process sets lacks it because the measurement broke, "
           "not because it was not applicable. This page is not full coverage.", "",
           "| cell | regime | threads | process set | how it ended | archive |", "|---|---|---|---|---|---|"]
    for c in failed:
        ended = (f"killed by signal {c.get('signal', '?')} ({c.get('signal_name', '?')}), status {c['status']}"
                 + ("; the kernel's OOM killer sends SIGKILL, so check memory first" if c["status"] == 137 else "")
                 if c["kind"] == "signal" else f"exit status {c['status']}")
        out.append(f"| `{c['cell']}` | {c['regime']} | {c['threads']}T | {c['repeat']} | {ended} | `{c['archive']}` |")
    out.append("")
    return out


def thin_groups(manifest):
    """(regime, threads) groups of a v2 run that lost process sets and kept fewer than two (#163)."""
    lost = {}
    for c in manifest.get("failed_cells") or []:
        lost.setdefault((c["regime"], int(c["threads"])), set()).add(c["repeat"])
    aa = manifest["run_spec"]["aa"]
    return {group for group, repeats in lost.items() if aa - len(repeats) < 2}


SCOPE_DOC = 'docs/measurement-scope.md'


def scope_url(manifest=None):
    """Where the measurement-scope document a page links to lives.

    Always points at `main` in `tensor4all/campaign-toolkit`: `docs/measurement-scope.md` documents
    the current renderer's page layout and cell conventions, and historical v2 runs whose recorded
    `toolkit.commit` predates the document (as well as v1 runs without a toolkit commit, or runs
    recorded on an unmerged commit) would carry a 404 link if pointed at `toolkit.commit`. Pointing
    at `main` is also checkout-independent across editable clones and installed wheels.
    """
    return f'https://github.com/tensor4all/campaign-toolkit/blob/main/{SCOPE_DOC}'


def chart_page(d, manifest):
    """Where the site's chart page sits, relative to the page this report is published at.

    The charts are drawn into `<result>/figures/` when the site is built and the page is published
    at `page_relative(...)`, one level below `<result>/index.html`, which groups them by profile.
    The link is computed from the published location, so it is what a reader of the site follows:
    the copy of this Markdown in the run directory is the source of the publication, and its links
    are resolved against where the page is published, not where it is written.
    """
    page = pathlib.Path(page_relative(manifest['target_profile'], manifest['suite_id'], manifest))
    site_root = page.parent.parent.parent        # <result>/<profile>/<suite>/<page>.md
    return os.path.relpath(site_root / 'index.html', page.parent).replace(os.sep, '/')


def summary_lines(manifest, report, library, vendor):
    """The three to five lines that open a page: hardware, date, library, vendor arm, host role.

    Everything else a page has to say -- its conditions, its provenance, the method behind its
    cells -- is folded at the end, so the first screen of a page is the run's identity and then
    its numbers.
    """
    host = manifest['host']
    lines = [f"- hardware: `{host['cpu']}`, `{host['logical_cpus']}` logical CPUs, "
             f"L3 `{host['l3']}`, profile `{manifest['target_profile']}`, host `{host['hostname']}`",
             f"- timestamp: `{manifest['timestamp']}`",
             f"- {report['library_label']}: `{library['commit']}`"
             + (" **(dirty)**" if library['dirty'] else '')
             + (f", {report['library_version_label']} `{library['version'] or '-'}`"
                if report.get('library_version_label') else '')
             + f", features `{', '.join(library['features']) or 'default'}`"]
    if vendor.get('name'):
        parts = [f"`{vendor['name']}`" + (f" {vendor['version']}" if vendor.get('version') else ''),
                 f"linked {vendor.get('linkage', '?')}",
                 f"kernel `{vendor['corename']}`" if vendor.get('corename')
                 else 'kernel not reported by the vendor']
        if vendor.get('parallel'):
            parts.append(f"{vendor['parallel']} threading")
        if vendor.get('config'):
            parts.append(f"config `{vendor['config']}`")
        lines.append('- vendor arm: ' + ', '.join(parts))
    else:
        lines.append('- vendor arm: none (this run measured no vendor library)')
    role = (manifest.get('host') or {}).get('role', 'development')
    lines.append(f"- host role: `{role}`" + (
        " — **provisional**: recorded on a development host, superseded by the measurement host's "
        "dataset" if role != 'measurement' else ' — published dataset host'))
    return lines


def chart_lines(d, manifest):
    """The charts section: the profile's chart page for this dataset, or a statement that the
    campaign declares none (a page without charts must not read like a page that lost them)."""
    profile = manifest['target_profile']
    declared = (d.data.get('figures') or {}).get('throughput') if isinstance(d.data, dict) else None
    if not declared:
        return ["This campaign declares no throughput chart for this run to draw; the tables below "
                "are its dataset.",
                f"The campaign's site page groups whatever charts it does have under `{profile}` "
                f"([`index.html`]({chart_page(d, manifest)}))."]
    return [f"The charts against size are on the campaign's index page "
            f"([`index.html`]({chart_page(d, manifest)})), under the `{profile}` profile: one per "
            f"family, drawn from the runs its current pages hold.",
            "The tables below hold the same numbers; a chart is a view of them, not a second "
            "measurement."]


def legend_lines(manifest, report, min_ratio):
    """The short legend beside the first table: what a column is, and a link to the method.

    It replaces the paragraphs the site's pages used to repeat word for word; those live in
    `docs/measurement-scope.md` now, so a change to them changes one file and every page at once.
    Only v2 pages carry `±`, `W`, `vs` verdicts and `notes` warnings; a v1 page prints only its
    own best-wall-time wording, and a v2 page with `verdicts: false` omits the `vs`/`·` prose.
    """
    v2 = manifest['timing_policy']['version'] == 2
    if not v2:
        return [
            "Times are milliseconds, the best wall time per case and engine row; a thread budget "
            "is a column and `-` is not measured.",
            f"What these numbers cannot show: [measurement scope]({scope_url(manifest)}).",
        ]
    verdicts_on = bool(report.get('verdicts', True))
    if not verdicts_on:
        return [
            "Each value is milliseconds: the median of the process medians ± their sample SD, and `W`",
            "the median within-process SD. A thread budget is a column. `-` is not measured,",
            "`*` a declared row with no measurement here, `!` a between-start range over 5%,",
            "and `p` a position effect over 5%.",
            f"How each mark is decided, and what these numbers cannot show: "
            f"[measurement scope]({scope_url(manifest)}).",
        ]
    marks = ("measured, `*` a declared row with no measurement here, `!` a between-start range over "
             "5%, `p` a position effect over 5%, and a `·` a difference inside the band")
    if min_ratio > 1:
        marks += f"; below the timing baseline `·` also covers a ratio within {min_ratio:.2f}×"
    return ["Each value is milliseconds: the median of the process medians ± their sample SD, and `W`",
            "the median within-process SD. A thread budget is a column. `vs <row>` is the",
            "rotation-averaged ratio of that engine to the first row (`R > 1`: slower). `-` is not",
            marks + ".",
            f"How each mark is decided, and what these numbers cannot show: "
            f"[measurement scope]({scope_url(manifest)})."]


def blob_url(d, manifest, path):
    """`https://.../blob/<commit>/<path>` from recorded metadata, or None.

    Built only from the campaign's declared repository URL (or the run's recorded `harness.url`)
    and the run's clean recorded `harness.commit` — never from the local checkout's `git remote`
    and never hardcoded to `main`. That way regenerating a page is byte-identical across checkouts,
    a renamed suite removed from `main` still links the revision that held it, and runs without a
    deterministic repository/revision print the path without a URL instead of inventing one.
    """
    harness = manifest.get('harness') or {}
    if harness.get('dirty') is not False or manifest.get('local_commits_allowed'):
        return None
    commit = str(harness.get('commit') or '')
    if not re.fullmatch(r'[0-9a-fA-F]{7,40}', commit):
        return None
    repo = str(harness.get('url') or d.data.get('repository') or '').rstrip('/').removesuffix('.git')
    if not repo.startswith(('https://', 'http://')):
        return None
    return f'{repo}/blob/{commit}/{path}'


def run_identity_lines(row_names, d, deps, external, vendor):
    """[(engine, text)]: what this run built for each engine row.

    The row's shared description (what it is, its caveat) is declared in the suite file the page
    links; this is the half only the run can say -- the revision it measured and the vendor library
    it linked.
    """
    out = []
    for engine in row_names:
        parts = []
        if provider_of(engine) in d.measured_providers and deps:
            own = [p for p in deps if same_name(p['name'], provider_of(engine))] or deps
            parts.append(provider_text(own[0]))
        if provider_of(engine) in d.external_providers:
            own = [p for p in external if same_name(p['name'], provider_of(engine))]
            if own:
                parts.append(provider_text(own[0]))
        if engine == f"lapack-{vendor.get('name')}":
            # From the identity the harness read out of the library it linked, never from the arm
            # that was requested.
            vendor_parts = [f"linked {vendor.get('linkage', '?')}", str(vendor.get('name'))]
            if vendor.get('version'):
                vendor_parts[-1] += f" {vendor['version']}"
            vendor_parts.append(f"kernel dispatched to `{vendor['corename']}`" if vendor.get('corename')
                                else 'kernel not reported by the vendor')
            if vendor.get('parallel'):
                vendor_parts.append(f"{vendor['parallel']} threading")
            if vendor.get('config'):
                vendor_parts.append(f"config `{vendor['config']}`")
            parts.append('; '.join(vendor_parts))
        if parts:
            out.append((engine, '; '.join(parts)))
    return out


def joined_quiet_cell_lines(source_runs):
    """Per-run quiet-cell summary lines for a page joined from several archived runs."""
    entries = []
    for src_dir, src_manifest in source_runs:
        record = src_manifest.get("quiet_cell")
        if not record:
            record = quiet_cell.read_sidecar(src_dir)
        if not record:
            continue
        label = ",".join(f"{t}T" for t in src_manifest["threads"]["counts"])
        formatted = quiet_cell.format_report_line(record)
        if formatted.startswith("- "):
            formatted = formatted[2:]
        entries.append(f"  - {label}: {formatted}")
    if not entries:
        return []
    return ["- quiet cell (per joined run):", *entries]


def render(manifest, suite, rows, run_dir, *, source_runs=None):
    d = descriptor.current()
    baseline = d.timing_baseline
    below = below_timing_baseline(manifest)
    min_ratio = (baseline.get('min_verdict_ratio') or 1.0) if below else 1.0
    axes = report_axes(rows, manifest['timing_policy'])
    report = d.report
    # A run recorded under historical names printed the labels of its time: `aliases.report`
    # overrides `report` fields for it, so its report regenerates as it was written.
    recorded_engines = manifest.get("run_spec", {}).get("engines", [])
    if (manifest.get("suite_id") in d.aliases["suites"]
            or any(e in d.aliases["engines"] for e in recorded_engines)):
        report = {**report, **d.aliases["report"]}
    vendor = manifest.get("vendor") or {}
    library = manifest["library"]
    upstream = manifest.get("upstream") or {}
    providers = manifest.get("providers", [])
    # A run recorded before an engine rename names its providers by the historical name; they are
    # the providers of the current name, and the page keeps printing the name it recorded.
    deps = ([p for p in providers if p["name"] in d.provider_packages]
            or [p for p in providers if d.canonical_engine(p["name"]) in d.measured_providers])
    # An external provider is not a Cargo dependency of the measured checkout, so it is printed
    # on its own line rather than left to the dependency selection to include or drop.
    external = [p for p in providers if d.canonical_engine(p["name"]) in d.external_providers]
    engines = manifest["run_spec"]["engines"]
    # The columns are the engines this run recorded measuring, in the declaration's order: a page
    # prints the arms it has, and a vendor arm has one LAPACK row because one binary links one
    # vendor library.
    row_names = list(engines)
    v2 = manifest['timing_policy']['version'] == 2
    if v2:
        from .timing_evidence import validate
        if source_runs is not None:
            for src_dir, src_manifest in source_runs:
                validate(src_manifest, src_dir)
        else:
            validate(manifest, run_dir)
        # A group that lost process sets down to one has no between-process spread: its numbers
        # would print an SD of nothing, and the statistics below need two. They stay in the CSV, but
        # the page publishes none and says so (the group is told apart from a measured one).
        rows = [r for r in rows if (r['regime'], int(r['threads'])) not in thin_groups(manifest)]
    omissions = []
    if v2:
        from .timing_evidence import declared_omissions
        omissions = declared_omissions(manifest)
    best, skipped, within, series = best_per_case(rows, manifest['timing_policy'], omissions)
    # A manifest from before the allocation judge (#102) can still be scored from the sidecars the
    # harness committed beside its CSVs, on the header line and on every section's CPU set.
    allocation_record = (manifest["threads"].get("allocation")
                         or (None if source_runs is not None else allocation_from_sidecars(manifest, run_dir)))
    # A run with no CPU outside the measured L3 domains (a node measured whole, or a host with a
    # single L3 domain) was recorded from the measured cores themselves. Its idle gate still ran,
    # but it sampled cores the recorder shares, and the observer audit had no side to audit, so
    # the page has to say so or its lines read exactly like a properly split run's.
    caveat = (manifest["threads"].get("observer") or {}).get("caveat")
    # A suite may narrow the shapes its verify runs on (`verification.grid`); the larger declared
    # shapes are then timed without being verified, and the page must say what was checked
    # instead of implying it checked everything (docs/cross-implementation-verification.md).
    # A `verify:` block that names every declared shape narrows nothing, so it is checked against
    # the populations, the way the recorder and `timing_evidence` apply it: a population the grid
    # names is narrowed to the named shapes, one it does not name keeps all of its own.
    grid_n = list(dict.fromkeys(str(v) for v in ((manifest.get("verification") or {}).get("grid")
                                                 or {}).get("n", [])))    # declared order, no sort
    narrowed_n = grid_n if any(
        {str(n) for n in pop["n"]} & set(grid_n) and not {str(n) for n in pop["n"]} <= set(grid_n)
        for pop in manifest["run_spec"]["populations"]) else []
    # Only v2 evidence refuses a skipped unverified cell (`timing_evidence.validate`); a v1 page
    # cannot claim that those cells succeeded.
    narrowed_note = ([f"Verification was narrowed (`verification.grid`): only the shapes n = "
                      f"{', '.join(narrowed_n)} were verified. Cells at the other declared shapes of "
                      f"those populations were timed"
                      + (" and had to succeed" if v2 else "")
                      + ", but no verification checked them; a population the grid does not name "
                      "was verified at every shape."] if narrowed_n else [])
    # `verify.threads` (#28): the verify ran at one budget; the cells at the other measured budgets
    # were timed without it, and the page says which, whatever the shapes were.
    grid_threads = ((manifest.get("verification") or {}).get("grid") or {}).get("threads")
    timed_only_threads = ([str(t) for t in manifest["threads"]["counts"] if str(t) != str(grid_threads)]
                          if grid_threads is not None else [])
    if timed_only_threads:
        narrowed_note.append(
            f"Verification ran at {grid_threads}T only (`verification.grid.threads`): cells at "
            f"{', '.join(t + 'T' for t in timed_only_threads)} were timed"
            + (" and had to succeed" if v2 else "")
            + ", but no verification checked them at that budget.")
    # from the merged `report`, so `aliases.report` can restore a pre-rename verify note too
    verify_note = (report.get("verify_note") or descriptor.DEFAULT_VERIFY_NOTE).replace(
        "{binary}", d.measured["binary"])
    cross_verify_lines = cross_verification_lines(manifest)
    has_cross_verify = bool(cross_verify_lines)
    cross_verify_cells = cross_verification_index(manifest, axes, v2) if has_cross_verify else {}
    if narrowed_n or timed_only_threads:
        # The campaign's note describes the pass; on a narrowed run its "every row ... on the same
        # grid" opening would contradict the line above it, so it is scoped to the verified shapes.
        verify_note = (verify_note.replace("Every row below passed", "Every row below at a verified "
                                            + ("shape" if narrowed_n else "budget") + " passed")
                       .replace(" on the same grid", "").replace("\non the same grid", "\n"))
    # The declaration this page's shared prose lives in: linked, not repeated (it is one file in
    # the campaign repository, so a page that copied it would be a second, drifting copy). The path
    # is the name the run recorded, so an old page regenerates byte for byte even after a rename
    # (`aliases.suites`) took that file away: the page states what its run was declared under.
    suite_rel = (manifest.get('suite_file') or
                 f'{d.suites_dir.relative_to(d.root).as_posix()}/{manifest["suite_id"]}.yaml')
    suite_url = blob_url(d, manifest, suite_rel)
    run_identity = run_identity_lines(row_names, d, deps, external, vendor)
    # How the numbers were produced, folded under the legend: the verification the run passed, the
    # repeat schedule behind each cell, and where its per-start ratios are. A reader who wants the
    # tables does not have to scroll past it, and the paragraph is still one click away rather than
    # on another page. A verify the run narrowed stays visible above the tables (`narrowed_note`),
    # because it changes what the page may claim.
    verdicts_on = bool(report.get("verdicts", True))
    process_runs = manifest['run_spec']['aa'] * sum(
        len(timing_evidence.manifest_population_threads(manifest, pop))
        for pop in manifest['run_spec']['populations'])
    method = (
        verify_note.splitlines() + [""] * bool(cross_verify_lines) + cross_verify_lines + [
            'The recorded timings are in the run directory named in the provenance section below '
            '(`run*.csv`).',
        ]
        if not v2 else [
            ('Every verified cell matches a successful verification census, including operation '
             'variants.' if narrowed_n or timed_only_threads else
             'Every timed cell matches a successful verification census, including operation variants.'),
            *cross_verify_lines,
            f"Each process retains {manifest['timing_policy']['repetitions']} chronological calls; "
            f"{manifest['run_spec']['aa']} complete process sets were declared"
            + (f", {process_runs - len(manifest['failed_cells'])} of {process_runs} "
               f"process runs are recorded (the rest FAILED)." if manifest.get('failed_cells')
               else " and recorded."),
            spread_guide_text(best, within),
            'Per-start ratios and every chronological sample are in the run directory named in the '
            'provenance section below (`run*.csv`).',
            (f'How a cell, its `±`/`W` and its `vs` marks are decided, and what they cannot show: '
             f'[measurement scope]({scope_url(manifest)}).'
             if verdicts_on else
             f'How a cell, its `±`/`W` and its notes are decided, and what they cannot show: '
             f'[measurement scope]({scope_url(manifest)}).'),
        ])
    method_summary = ("How these numbers were verified, and what their spread means"
                      if v2 else "How these numbers were verified")
    # The page opens with the run's identity and then its numbers: the method is one fold under the
    # legend, and the conditions and the provenance are folded at the end (`conditions`), so
    # neither stands between the title and the first table.
    out = [
        f"# `{manifest['suite_id']}` on `{manifest['target_profile']}`",
        "",
        *([f"> **{len(manifest['failed_cells'])} cell(s) FAILED in this run** - see the table of failed "
           f"cells below; they are not `n/a`.", ""] if manifest.get("failed_cells") else []),
        "## Summary",
        "",
        *summary_lines(manifest, report, library, vendor),
        "",
        "## Charts",
        "",
        *chart_lines(d, manifest),
        "",
        "## Results",
        "",
        *legend_lines(manifest, report, min_ratio),
        "",
        *(narrowed_note + [""] if narrowed_note else []),
        "<details markdown=\"1\">",
        f"<summary>{method_summary}</summary>",
        "",
        *method,
        "</details>",
        "",
    ]
    # Everything below is folded at the end under "Measurement conditions and provenance": the
    # build, the harness, the guards, the hardware, and the run's own notes.
    conditions = [
        *([f"- {report['upstream_label']}: `{upstream.get('commit') or '-'}`"
           + (" **(dirty)**" if upstream.get("dirty") else ""),
           f"- {report['upstream_ref_label']}: `{upstream.get('ref') or '-'}` / "
           f"`{upstream.get('version') or '-'}`"]
          if report.get("upstream_label") else []),
        *([f"- {report['provider_label']}: " + "; ".join(provider_text(p) for p in deps)] if deps else []),
        *(["- external providers: " + "; ".join(provider_text(p) for p in external)] if external else []),
        *([f"- external collector: `{manifest['collector']['name']}` (`{' '.join(manifest['collector']['command'])}`)"
           + ("; env " + ", ".join(f"`{k}={v}`" for k, v in sorted(manifest["collector"]["env"].items()))
              if manifest["collector"].get("env") else "")]
          if manifest.get("collector") else []),
        f"- {report['harness_label']}: `{manifest['harness']['commit']}`",
        *([f"- toolkit commit: `{manifest['toolkit']['commit']}`",
           f"- measured binary SHA-256: `{manifest['binary']['sha256']}`"] if v2 else []),
        *(["- CPU affinity: **unpinned** (the profile declares `pinned: false`): no CPU set, observer "
           "split or idle gate applied, so compare these cells only with other runs of this profile, "
           "never with a pinned profile's"] if manifest["threads"].get("pinned") is False else []),
        *([f"- observer: **unavailable** ({caveat}): the recorder and the harness driver ran on the "
           f"measured cores, recorder affinity `{manifest['threads']['observer'].get('affinity') or '-'}`; "
           f"the observer audit was not run, so compare these cells only with runs recorded the "
           f"same way"] if caveat else []),
        f"- timing policy: v{manifest['timing_policy']['version']}, "
        f"{manifest['timing_policy']['statistic']} of {manifest['timing_policy']['repetitions']} reps, "
        f"priming {manifest['timing_policy']['minimum_untimed_priming_ms']} ms "
        f"(time-based, identical on every row)",
        *baseline_line(manifest, below, baseline),
        (f"- guards: idle window {manifest['guards']['idle_window_seconds']} s, "
         f"max busy {manifest['guards']['max_busy_percent']}% including SMT siblings, "
         f"{manifest['guards']['attempts']} attempts"
         + ("; sampled on the measured cores the recorder shares, so the gate cannot tell the "
            "recorder's own load from foreign load" if caveat else "")
         if 'idle_window_seconds' in manifest['guards']
         else "- guards: none, no idle gate applied"),
        *(joined_quiet_cell_lines(source_runs) if source_runs is not None
          else quiet_cell_lines(manifest, run_dir)),
        *(["- timestamps (per joined run): " + ", ".join(
            f"{','.join(f'{t}T' for t in src_manifest['threads']['counts'])}: `{src_manifest['timestamp']}`"
            for _, src_manifest in source_runs)]
          if source_runs is not None else []),
        *(["- commands (per joined run):"] + [
            f"  - {','.join(f'{t}T' for t in src_manifest['threads']['counts'])}: `{src_manifest['command']}`"
            for _, src_manifest in source_runs
        ] if source_runs is not None else [f"- command: `{manifest['command']}`"]),
        *harness_env_line(manifest),
        *(["- raw data (joined runs): " + ", ".join(
            f"`{relative_or_self(src_dir, d.root)}/`" for src_dir, _ in source_runs)]
          if source_runs is not None else [f"- raw data: `{relative_or_self(run_dir, d.root)}/`"]),
        "",
        "**What was measured**",
        "",
        f"The `{suite['workloads'].get('name') or manifest['suite_id']}` workload, declared in "
        f"`{suite_rel}`" + (f" ([declaration]({suite_url}))" if suite_url else '')
        + ": its blind spots and the notes for each engine row live there, once, rather than being "
        "repeated on every page. The lines below are what this run itself recorded.",
        *[f"- `{engine}` as built in this run: {text}" for engine, text in run_identity],
        "",
        "**Hardware**",
        "",
        f"- CPU: `{manifest['host']['cpu']}`",
        f"- logical CPUs: `{manifest['host']['logical_cpus']}`",
        f"- L3: `{manifest['host']['l3']}`",
        f"- L3 domains: `{manifest['host'].get('l3_domains') or manifest['host']['l3']}`",
        f"- OS / arch: `{manifest['host']['os']}` / `{manifest['host']['arch']}`",
        f"- hostname: `{manifest['host']['hostname']}`",
        *(["- hostnames (per joined run): " + ", ".join(
            f"{','.join(f'{t}T' for t in src_manifest['threads']['counts'])}: "
            f"`{(src_manifest.get('host') or {}).get('hostname') or '-'}`"
            for _, src_manifest in source_runs)]
          if source_runs is not None
          and len({(src_manifest.get("host") or {}).get("hostname") for _, src_manifest in source_runs}) > 1
          else []),
        "- CPU sets: " + ", ".join(f"{t}T -> `{c}`"
                                   for t, c in sorted(manifest["threads"]["cpu_sets"].items(),
                                                      key=lambda kv: int(kv[0]))),
        *allocation_lines(manifest, run_dir, allocation_record),
        *frequency_lines(manifest),
    ]
    # One folded block per (family, dtype, order): a reader opens the family and the arithmetic
    # they came for, and the thread budgets of one family sit side by side as columns, so a single
    # row can be read across the budgets the run measured instead of hunting for a later table.
    tables = []
    folds = {}
    notes = []
    stubbed, incomplete_noted = set(), set()
    placed_csv_skipped, pop_skipped_regimes = set(), set()
    subject = (report.get('subject') or row_label(row_names[0], report))
    # The columns each thread budget contributes after the row values: one verdict per compared
    # row, the verification, and the notes that explain the cell's warnings.
    extra = ((len(row_names) - 1 if verdicts_on else 0) + (1 if has_cross_verify else 0)
             + (1 if v2 else 0))

    def cell_group(regime, case, dtype, axis_values, threads):
        """One thread budget's cells for one case, in the order the header names the columns."""
        key = (regime, case, dtype, *axis_values, threads)
        measured = best.get(key) or {}
        cells = []
        for engine in row_names:
            times = measured.get(engine, [])
            if times and v2:
                cells.append(f"{statistics.median(times):.6g} ± {statistics.stdev(times):.6g} "
                             f"(W {statistics.median(within[key][engine]):.6g})")
            else:
                cells.append(f"{min(times):.4f}" if times else "-")
        if not v2:
            if has_cross_verify:
                cells.append(cell_verification_text(cross_verify_cells.get(key)))
            return cells
        if not measured:
            # Not measured at this budget: the cell says so rather than pretending the shape had
            # no comparison, and no note is invented for a case that has no rows at all.
            return cells + [''] * extra
        balanced, between, position = cell_statistics(series, key, row_names)
        forks = measured.get(row_names[0]) or []
        fork_us = statistics.median(forks) if forks else None
        if verdicts_on:
            verdicts = comparison_verdict(best, within, key, row_names, min_ratio)
            for engine in row_names[1:]:
                cells.append(verdict_text(verdicts.get(engine), fork_us,
                                          row_label(engine, report), subject))
        if has_cross_verify:
            entry = cross_verify_cells.get(key)
            if entry is None and " [" in case:
                entry = cross_verify_cells.get(
                    (regime, case.split(" [", 1)[0], dtype, *axis_values, threads))
            cells.append(cell_verification_text(entry))
        warnings = []
        if not balanced:
            warnings.append('`*` one row has no measurement here')
        if between > 0.05:
            warnings.append('`!` between-start range over 5%')
        if position and position > 1.05:
            warnings.append('`p` position effect over 5%')
        if fork_us is not None and fork_us < DISPATCH_US:
            warnings.append('dispatch-dominated (row under 20 us)')
        cells.append('; '.join(warnings) if warnings else '')
        return cells

    for population in manifest["run_spec"]["populations"]:
        regime = population["regime"]
        # A regime can carry more than one population (two shape grids cannot share one), and
        # both are labelled with the same regime in the CSV, so the cases are narrowed to this
        # population's families rather than to the whole regime.
        # A declared axis is taken from what the run recorded; a manifest that predates the
        # axis still gets its tables split by what its rows actually carry, so two values of
        # an axis are never pooled into one table.
        axis_values_lists = [(manifest["run_spec"].get(axis) or sorted({row[axis] for row in rows}))
                             for axis in axes]
        counts = manifest["threads"]["counts"]
        placed_pop_skipped = set()
        if population.get("skipped"):
            pop_skipped_regimes.add(regime)
        for dtype in manifest["run_spec"]["dtypes"]:
            for axis_values in itertools.product(*axis_values_lists):
                head = 3 + len(axis_values)
                # The order axis is what a page is folded by: it is the variant a reader chooses
                # between, so it labels the fold rather than repeating in every heading inside it.
                order = axis_values[axes.index('order')] if 'order' in axes else None
                by_family = {}
                for family in population["families"]:
                    by_family[family] = {}
                    for threads in counts:
                        by_family[family][threads] = sorted({
                            k[1] for k in best
                            if k[0] == regime and k[2] == dtype
                            and k[3:head] == axis_values and k[head] == threads
                            and k[1].split("/")[0] == family})
                for threads in counts:
                    broke = [c for c in manifest.get("failed_cells") or []
                             if c["regime"] == regime and c["threads"] == threads]
                    if any(by_family[f][threads] for f in by_family):
                        # A lost process set is stated once per (regime, threads) right above the
                        # table folds it costs rather than repeated inside every fold.
                        if broke and (regime, threads) not in incomplete_noted:
                            incomplete_noted.add((regime, threads))
                            tables += [f"**{regime}, {threads}T — Incomplete: process set(s) "
                                       f"{', '.join(str(c['repeat']) for c in broke)} of this group FAILED "
                                       f"(see the failed-cells table); these numbers come from the surviving "
                                       f"process sets only"
                                       + ("; its row rotation is incomplete, so the `vs` ratios no longer "
                                          "remove a row-position effect" if v2 else "") + ".**", ""]
                        continue
                    # Every process set of this group failed: no table would be drawn for any of
                    # its families, and an absent section reads as "not measured".
                    if (regime, threads) in stubbed or (regime, threads) not in thin_groups(manifest):
                        continue
                    stubbed.add((regime, threads))
                    tables += [f"## {regime}, {threads}T - FAILED", "",
                               f"No numbers are published for this group: {len(broke)} of its "
                               f"{manifest['run_spec']['aa']} process sets failed, and fewer than two "
                               f"survived (a cell needs two to have a between-process spread). Any "
                               f"surviving set is in the run's CSVs. See the failed-cells table below.",
                               ""]
                for family in population["families"]:
                    by_thread = by_family[family]
                    cases = sorted(set().union(*by_thread.values()))
                    if not cases:
                        continue
                    heading = ", ".join([regime] + [f"{v} {a}" for v, a in zip(axis_values, axes)
                                                    if a != 'order'])
                    block = folds.setdefault((family, dtype, order), [])
                    block += [f"### {family}, {heading}", ""]
                    # The CPU set each budget ran on is part of the table's own conditions: a
                    # thread count without the cores it was given is not a comparable column.
                    block += ["Threads: " + ", ".join(
                        f"`{t}T` (CPU {manifest['threads']['cpu_sets'].get(str(t), '?')}"
                        f"{allocation_tag(manifest, t, allocation_record)})" for t in counts), ""]
                    labels = []
                    for threads in counts:
                        suffix = f" {threads}T" if len(counts) > 1 else ""
                        for engine in row_names:
                            # v1 records the minimum of its repeats; v2 the between-process median
                            # of process medians and its spread.
                            labels.append(f"{row_label(engine, report)}{suffix or ' (ms)'}")
                        # v2 drops the raw ratio column - the per-start ratios and every
                        # chronological sample are in the run's own CSVs - and keeps one verdict
                        # column per other row plus a separate notes column for the cell's warnings.
                        # A campaign whose rows are two modes of one library carries no verdict: a
                        # ratio between two schedules of the same code is not a comparison between
                        # implementations, and a column of coloured ratios invites it to be read
                        # as one.
                        if v2 and verdicts_on:
                            for engine in row_names[1:]:
                                labels.append(f"vs `{row_label(engine, report)}`{suffix or ''}")
                        if has_cross_verify:
                            labels.append(f"verify{suffix or ''}")
                        if v2:
                            labels.append(f"notes{suffix or ''}")
                    block += ["| case | " + " | ".join(labels) + " |",
                              "|" + "---|" * (len(labels) + 1)]
                    for case in cases:
                        cells = []
                        for threads in counts:
                            cells += cell_group(regime, case, dtype, axis_values, threads)
                        block.append(f"| `{case}` | " + " | ".join(cells) + " |")
                    block.append("")
                    # Emit skipped-cell notes directly beside the table they belong to.
                    if population.get("skipped"):
                        fam_skipped = [c for c in population["skipped"] if c.split("/", 1)[0] == family]
                        if fam_skipped:
                            placed_pop_skipped.update(fam_skipped)
                            block += [f"Not applicable to this population's shapes and reported as skipped: "
                                      f"{', '.join('`' + c + '`' for c in fam_skipped)}.", ""]
                    else:
                        per_thread = [(t, sorted(c for c in skipped.get((regime, t), ())
                                                 if c.split("/", 1)[0] == family))
                                      for t in counts]
                        non_empty = [(t, items) for t, items in per_thread if items]
                        if non_empty:
                            for t, items in non_empty:
                                for item in items:
                                    placed_csv_skipped.add((regime, t, item))
                            unique_sets = {tuple(items) for _, items in non_empty}
                            if len(non_empty) == len(counts) and len(unique_sets) == 1:
                                block += [f"Not applicable to these shapes and reported as skipped: "
                                          f"{', '.join('`' + c + '`' for c in non_empty[0][1])}.", ""]
                            else:
                                for t, items in non_empty:
                                    label = f"{t}T: " if len(counts) > 1 else ""
                                    block += [f"{label}Not applicable to these shapes and reported as skipped: "
                                              f"{', '.join('`' + c + '`' for c in items)}.", ""]
        # A run that recorded its skips records them once for the population; any skipped family
        # with no table of its own stays visible under the folds with its regime named.
        if population.get("skipped"):
            leftover = [c for c in population["skipped"] if c not in placed_pop_skipped]
            if leftover:
                notes += [f"{regime}: Not applicable to this population's shapes and reported as skipped: "
                          f"{', '.join('`' + c + '`' for c in leftover)}.", ""]
    for (r, t) in sorted(skipped, key=lambda rt: (rt[0], rt[1])):
        if r in pop_skipped_regimes:
            continue
        leftover = sorted(c for c in skipped[(r, t)] if (r, t, c) not in placed_csv_skipped)
        if not leftover:
            continue
        label = f"{r}, {t}T: " if len(manifest["threads"]["counts"]) > 1 else f"{r}: "
        notes += [f"{label}Not applicable to these shapes and reported as skipped: "
                  f"{', '.join('`' + c + '`' for c in leftover)}.", ""]
    # The folds: f64 and forward order open, because they are what the run exists to report; the
    # other variants are one click away rather than three tables down.
    for (family, dtype, order), block in folds.items():
        summary = f"<code>{family}</code>: {dtype}" + (f", {order} order" if order else '')
        opened = ' open' if dtype == 'f64' and order in (None, 'f') else ''
        tables += [f"<details{opened} markdown=\"1\">", f"<summary>{summary}</summary>", "",
                   *block, "</details>", ""]
    tables += notes
    tables += failed_cells_lines(manifest)
    if v2:
        tables += ['Repeated process sets describe observed repeatability under the recorded order '
                   'schedule; they are not a paired baseline/candidate experiment and do not '
                   'establish equal performance between engines.', '']
    elif manifest["run_spec"]["aa"] > 1:
        spreads = []
        for key, per_row in best.items():
            for engine, times in per_row.items():
                if len(times) > 1 and min(times) > 0:
                    spreads.append(max(times) / min(times))
        if spreads:
            tables.append(f"A/A across {manifest['run_spec']['aa']} complete set repeats: "
                          f"median max/min {statistics.median(spreads):.3f}, "
                          f"worst {max(spreads):.3f}. A comparison is made from paired repeats, "
                          f"not from one table read twice.")
            tables.append("")
    else:
        tables.append("This run made a single complete set, so it carries no A/A: it is a scan, "
                      "not a paired comparison.")
        tables.append("")
    out += tables
    # The conditions, the provenance and the method come after the numbers: a reader who needs
    # them wants them at the end of the page, not between its title and its first table.
    out += ["## Measurement conditions and provenance", "",
            "<details markdown=\"1\">",
            "<summary>What this run measured, how, and on what hardware</summary>",
            "", *conditions, "</details>", ""]
    return "\n".join(out).rstrip("\n") + "\n"


def _git_lines(d, *args):
    """stdout lines of a git command in the campaign root; [] without git."""
    try:
        return subprocess.run(['git', '-C', str(d.root), *args], capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        return []


def _git_blob(d, commit, path):
    try:
        blob = subprocess.run(['git', '-C', str(d.root), 'show', f'{commit}:./{path}'], capture_output=True)
    except FileNotFoundError:
        return None
    return blob.stdout if blob.returncode == 0 else None


def recorded_declaration(d, manifest):
    """The suite declaration a run was recorded under, read back from git by its hash, or None.

    A run records its declaration's `suite_sha256`. When the declaration has since moved -- an
    edit, or a rename (`aliases.suites`), whose old file no longer exists -- its report printed the
    old prose, so it can only regenerate from that exact file: the blob, under any of the suite's
    names, whose sha256 is the recorded value. None when no such blob is reachable: the manifest
    records no hash, the declaration it was recorded against was never committed, or there is no
    history to read (a shallow clone, no git).
    """
    want = manifest.get('suite_sha256')
    if not want:
        return None
    current = d.suite_path(manifest['suite_id'])
    if current.exists() and hashlib.sha256(current.read_bytes()).hexdigest() == want:
        return load(current)
    names = d.suite_names(d.canonical_suite(manifest['suite_id']))
    paths = [(d.suites_dir / f'{name}.yaml').relative_to(d.root).as_posix() for name in names]
    for commit in _git_lines(d, 'log', '--all', '--format=%H', '--', *paths):
        for path in paths:
            blob = _git_blob(d, commit, path)
            if blob is not None and hashlib.sha256(blob).hexdigest() == want:
                return yaml.safe_load(blob)
    return None


def last_historical_declaration(d, manifest):
    """The newest committed file under a run's historical suite id, or None.

    Not the declaration the run recorded -- only the last one the campaign had under that name. It
    is never used to write a report; `check_generated` compares against it when the exact one is not
    reachable, and says so.
    """
    own = (d.suites_dir / f"{manifest['suite_id']}.yaml").relative_to(d.root).as_posix()
    for commit in _git_lines(d, 'log', '--all', '--format=%H', '--', own):
        blob = _git_blob(d, commit, own)
        if blob is not None:
            return yaml.safe_load(blob)
    return None


def declaration_for(manifest, exact=True):
    """The suite declaration a run's report is rendered against.

    The current declaration, except for a run recorded under a historical suite id (renamed,
    `aliases.suites`): its report printed the declaration it was recorded under, which the rename
    replaced, so it is rendered against that one (`recorded_declaration`). When that exact file
    cannot be read, `report_run --run-dir` (exact=True) refuses -- writing a report from any other
    file would print prose the run never recorded. `check_generated` (exact=False) compares instead
    against the last file under the historical id, which writes nothing; a difference is then
    reported as an ordinary "differs" finding.
    """
    d = descriptor.current()
    if manifest["suite_id"] == d.canonical_suite(manifest["suite_id"]):
        return load(d.suite_path(manifest["suite_id"]))
    found = recorded_declaration(d, manifest)
    if found is not None:
        return found
    if not exact:
        fallback = last_historical_declaration(d, manifest)
        if fallback is not None:
            return fallback
    if not manifest.get("suite_sha256"):
        why = "the manifest records no suite_sha256, so the exact file cannot be identified"
    else:
        why = ("no reachable commit holds a file with its recorded suite_sha256 "
               f"{manifest['suite_sha256']} (never committed, or a shallow clone / no git: "
               "CI needs fetch-depth: 0)")
    raise SystemExit(
        f"cannot read the declaration run under suite {manifest['suite_id']!r} recorded: it was renamed "
        f"to {d.canonical_suite(manifest['suite_id'])!r}, and {why}")


def main(argv=None, root=None):
    if root is not None:
        descriptor.set_root(root)
    descriptor.current()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    run_dir = pathlib.Path(args.run_dir).resolve()
    manifest = load(run_dir / "run.yaml")
    suite = declaration_for(manifest)
    # Exactly the files the manifest names, not every CSV that happens to be in the directory:
    # the manifest is what the validator checked, and a report built from anything else would
    # publish numbers nothing gated.
    listed = manifest.get("result_files") or []
    if not listed:
        raise SystemExit(f"{run_dir}/run.yaml names no result files")
    missing = [f for f in listed if not (run_dir / f).exists()]
    if missing:
        raise SystemExit(f"{run_dir}: result files named by the manifest are absent: {missing}")
    rows = read_rows([run_dir / f for f in listed])
    (run_dir / "report.md").write_text(render(manifest, suite, rows, run_dir))
    print(f"wrote {run_dir}/report.md from {len(rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
