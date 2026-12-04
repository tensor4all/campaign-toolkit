"""Throughput charts from recorded runs: nominal GFLOP/s against problem size.

The package knows nothing about any campaign's workloads: the operation count for each family, the
series (which engine comes from which recorded run, its colour and marker) and the family list all
arrive as a small config document, so the same code serves any suite that records square problems.

One SVG per family (one panel per thread budget, side by side) plus a markdown file of the same
name holding the plotted numbers, so a reader - or a model - can read the trend without a
rasteriser. The drawing is `charts`: log axes with minor ticks, the legend above the panels, and
the layout checker that fails the render when a label would overlap another or leave its panel.
"""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from . import charts, descriptor


PLOTTABLE_NOTES = frozenset({"", "api-inclusive"})


def _cell_fields(key):
    """(threads, family, size, batch, note, engine) from a throughput cell key.

    `load_run` writes `(threads, family, n, note, engine, batch)`, keeping the historical five
    fields in place. The other common spelling (batch immediately after the size) is accepted too,
    because callers and tests build cells by hand as well as through the loader.
    """
    key = tuple(key)
    if len(key) == 5:
        threads, family, size, note, engine = key
        return threads, family, size, 1, note, engine
    if len(key) == 6:
        # The loader's key: batch appended after the engine.
        if isinstance(key[3], str) and isinstance(key[4], str) and isinstance(key[5], int):
            threads, family, size, note, engine, batch = key
            return threads, family, size, batch, note, engine
        # Batch immediately after the size, the other natural six-field spelling.
        if isinstance(key[3], int) and isinstance(key[4], str) and isinstance(key[5], str):
            return key
        # Batch after the note.
        if isinstance(key[3], str) and isinstance(key[4], int) and isinstance(key[5], str):
            threads, family, size, note, batch, engine = key
            return threads, family, size, batch, note, engine
    raise ValueError(f'not a throughput cell key: {key!r}')


def _batches(cells, family, engine, threads=None):
    """The batch extents a series recorded for a family, sorted."""
    engine = descriptor.canonical_engine(engine)
    found = set()
    for key in cells:
        t, f, _size, batch, note, row = _cell_fields(key)
        if note not in PLOTTABLE_NOTES:
            continue
        if f == family and row == engine and (threads is None or t == threads):
            found.add(batch)
    return sorted(found)


def load_run(run_dir, dtype='f64', order='c'):
    """{(threads, family, size, note, engine, batch): {repeat: median ms}} for square, ok rows.

    A CSV with no `order` column has no order axis, so it matches any requested order; a missing
    `batch` is one item. A batched row's time covers the whole batch, so the batch extent is part
    of the key (two batches at one size are different workloads, not one point).
    """
    run_dir = Path(run_dir)
    manifest = yaml.safe_load((run_dir / 'run.yaml').read_text())
    cells = defaultdict(dict)
    for name in manifest['result_files']:
        repeat = name.split('-')[0]
        with (run_dir / name).open(newline='') as handle:
            for row in csv.DictReader(handle):
                if row['status'] != 'ok' or row['dtype'] != dtype:
                    continue
                # `order` is a declared case axis in some campaigns and absent in others (a
                # campaign that times a whole batch per row). An absent or blank column is "no
                # order axis": match any.
                if row.get('order') not in ('', None, order):
                    continue
                if row['m'] != row['n']:
                    continue
                # The series name engines by their current names, so a run recorded under a
                # historical engine name draws on the same line as a new one.
                engine = descriptor.canonical_engine(row['row'])
                batch = int(row.get('batch') or 1)
                cells[(int(row['threads']), row['family'], int(row['n']), row['note'], engine, batch)][repeat] = \
                    statistics.median(json.loads(row['samples_ms']))
    return cells


def points(cells, threads, family, engine, coefficient, complex_dtype=False, batch=None):
    """[(n, nominal GFLOP/s, between-start sample SD)] for one series in one panel.

    `batch` selects one batch extent; the default is every extent present (the renderer calls
    once per extent, so a line never mixes them). The operation count is that of the whole timed
    call, `coefficient * batch * n^3`, not one item of the batch.
    """
    # One point per size and batch. A run can carry the same cell under `note=""` and
    # `note="api-inclusive"` (the daily and large-tier runs, or two call
    # modes), and plotting both makes a vertical stack at one x. Prefer the
    # plain row; the api-inclusive row is the fallback for vendor rows only.
    chosen = {}
    # The cells are keyed by current engine names (`load_run`); a config naming a historical
    # engine draws the same line rather than an empty one.
    engine = descriptor.canonical_engine(engine)
    for key, medians in sorted(cells.items(), key=lambda item: _cell_fields(item[0])):
        t, f, size, b, note, row = _cell_fields(key)
        if t != threads or f != family or row != engine or note not in PLOTTABLE_NOTES:
            continue
        if batch is not None and b != batch:
            continue
        values = [ms for ms in medians.values() if ms > 0]
        if len(values) < 2:
            continue
        choice = (size, b)
        if choice in chosen and chosen[choice][3] == "":
            continue
        ms = statistics.median(values)
        gflops = coefficient * (4 if complex_dtype else 1) * b * size ** 3 / (ms * 1e6)
        chosen[choice] = (size, gflops, gflops * statistics.stdev(values) / ms, note, b)
    return [(size, gflops, err) for size, gflops, err, _note, _batch in
            (chosen[choice] for choice in sorted(chosen))]


def _series_entries(series, cells_by_engine, family):
    """Expand configured series into one entry per batch extent they measured.

    A batch is its own line: a family can carry a batched grid and a single-call canary, and
    joining them would draw one line through two different operation counts. When a family has
    more than one extent (or the extent is not one) the label says which, so the legend and the
    data table name the same line.
    """
    per_series = []
    all_batches = set()
    for spec in series:
        batches = _batches(cells_by_engine.get(spec['engine'], {}), family, spec['engine'])
        per_series.append((spec, batches))
        all_batches.update(batches)
    entries, columns = [], []
    for spec, batches in per_series:
        label = spec.get('label', spec['engine'])
        for b in batches or [None]:
            suffix = f' (batch {b})' if b is not None and (len(all_batches) > 1 or b != 1) else ''
            entries.append(dict(label=label + suffix, colour=spec['colour'],
                                marker=spec.get('marker', 'circle'), dash=spec.get('dash'),
                                width=spec.get('width', 1.6), size=spec.get('size', 3.5), batch=b))
            columns.append(dict(engine=spec['engine'], batch=b, label=spec['engine'] + suffix))
    return entries, columns


def render_family(family, family_spec, series, cells_by_engine, budgets, dtype='f64'):
    """One SVG: a panel per thread budget, side by side, log size against log throughput.

    Returns (svg, dropped tick labels) so a caller can report a crowded axis.
    """
    entries, columns = _series_entries(series, cells_by_engine, family)
    blocks = {threads: [points(cells_by_engine[column['engine']], threads, family, column['engine'],
                              family_spec['coefficient'], complex_dtype=dtype == 'c64',
                              batch=column['batch'])
                        for column in columns]
              for threads in budgets}
    data = [p for pts in blocks.values() for points_ in pts for p in points_]
    x_range = charts.log_range([p[0] for p in data]) if data else (10.0, 100.0)
    y_range = charts.log_range([max(p[1], 1e-6) for p in data]) if data else (1.0, 10.0)
    panels = [charts.xy_panel(f'{threads}T', {'label': 'n (matrix size)', 'range': x_range},
                              {'label': 'nominal GFLOP/s', 'range': y_range},
                              [dict(entry, points=pts) for entry, pts in zip(entries, blocks[threads])])
              for threads in budgets]
    return charts.figure(f'{family}: nominal GFLOP/s vs n', entries, panels)


def ops_label(family_spec, dtype):
    """The nominal count a table or page prints, a complex dtype qualified: `4 x 2n^3`."""
    label = family_spec['label']
    return f'4 x {label} (a complex element counts four times the real operations)' if dtype == 'c64' else label


def data_markdown(family, family_spec, series, cells_by_engine, budgets, dtype='f64'):
    _entries, columns = _series_entries(series, cells_by_engine, family)
    lines = [f'# {family} - plotted data (nominal GFLOP/s)', '',
             f'Nominal operation count: `{ops_label(family_spec, dtype)}`. Each value is the median of the process',
             'medians for that cell, `+-` is the between-start sample SD, a dot means that row is not',
             'measured in that arm, and the chart of the same name holds the same numbers.', '']
    for threads in budgets:
        table = {column['label']: {x: (y, err) for x, y, err in
                                   points(cells_by_engine[column['engine']], threads, family, column['engine'],
                                          family_spec['coefficient'], complex_dtype=dtype == 'c64',
                                          batch=column['batch'])}
                 for column in columns}
        sizes = sorted({x for rows in table.values() for x in rows})
        if not sizes:
            continue
        lines += [f'## {threads}T', '', '| n | ' + ' | '.join(column['label'] for column in columns) + ' |',
                  '|---|' + '---|' * len(columns)]
        for size in sizes:
            lines.append(f'| {size} | ' + ' | '.join(
                f'{table[column["label"]][size][0]:.3g} +- {table[column["label"]][size][1]:.2g}'
                if size in table[column['label']] else '.'
                for column in columns) + ' |')
        lines.append('')
    return '\n'.join(lines) + '\n'


def revisions_line(run_dirs, labels=None):
    """One line naming, per run, its role, vendor arm and the revisions it was measured at, read from
    each run's `run.yaml`; a `None` entry is a run that does not exist and is named as missing."""
    parts, missing = [], []
    for index, run_dir in enumerate(run_dirs):
        if run_dir is None:
            missing.append((labels[index] if labels and index < len(labels) else f'run {index}'))
            continue
        manifest = yaml.safe_load((Path(run_dir) / 'run.yaml').read_text())
        role = 'large tier' if 'large' in descriptor.canonical_suite(str(manifest.get('suite_id', ''))) else 'daily'
        short = lambda block: str((manifest.get(block) or {}).get('commit') or 'none')[:7]  # noqa: E731
        parts.append(f'{role} {manifest.get("vendor", {}).get("name", "?")}: fork `{short("library")}`, '
                     f'upstream `{short("upstream")}`, harness `{short("harness")}`')
    line = 'Revisions: ' + '; '.join(parts) + '.'
    if missing:
        line += (' No run was given for ' + ', '.join(missing) + ' (none recorded at this fork revision, and '
                 'an older recording is not mixed in), so the series that would use it stops at the sizes '
                 'of its other run.')
    return line


def page_markdown(config, families, budgets, dtype='f64', order='c', revisions=None):
    """The page that links the charts: a table of contents, then one section per family."""
    page = config.get('page', {})
    version = config.get('version', 'v1')
    # One README per dataset names its dataset, so four variants are four distinguishable pages
    # instead of four copies of the same title.
    lines = [f'# {page.get("title", "Throughput charts")} ({dtype}, {order.upper()} order)', '']
    lines += [line for line in page.get('notes', [])]
    if revisions:
        lines.append(revisions)
    lines += ['', '## Contents', '',
              '| family (chart, data) | nominal flops |', '|---|---|']
    for family in families:
        spec = config['families'][family]
        lines.append(f'| [{family}](throughput-{family}-{version}.svg) '
                     f'([data](throughput-{family}-{version}.md)) | `{ops_label(spec, dtype)}` |')
    lines.append('')
    for family in families:
        lines += [f'## {family}', '', f'![{family}](throughput-{family}-{version}.svg)', '',
                  f'Plotted numbers: [throughput-{family}-{version}.md](throughput-{family}-{version}.md). '
                  f'Nominal operation count `{ops_label(config["families"][family], dtype)}`.', '']
    return '\n'.join(lines) + '\n'


def write_report(run_dirs, config, out_dir, budgets=(1, 4, 8), dtype='f64', order='c'):
    """Write `throughput-<family>-<version>.svg` and `.md` for every family in the config."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A run that was not recorded is `None`: its cells are empty and the page says so.
    cells_by_run = [load_run(run_dir, dtype=dtype, order=order) if run_dir is not None else {}
                    for run_dir in run_dirs]
    # A series may name several runs (a daily suite and the large-tier suite, say): the cells are
    # merged, and a size measured in both keeps the later run's value.
    cells_by_series = {}
    for spec in config['series']:
        indexes = spec['run'] if isinstance(spec['run'], list) else [spec['run']]
        merged = {}
        for index in indexes:
            merged.update(cells_by_run[index])
        cells_by_series[spec['engine']] = merged
    written, dropped = [], []
    for family, family_spec in config['families'].items():
        svg, skipped = render_family(family, family_spec, config['series'], cells_by_series, budgets, dtype)
        dropped += [f'{family}:{label}' for label in skipped]
        version = config.get('version', 'v1')
        (out_dir / f'throughput-{family}-{version}.svg').write_text(svg)
        (out_dir / f'throughput-{family}-{version}.md').write_text(
            data_markdown(family, family_spec, config['series'], cells_by_series, budgets, dtype))
        written.append(family)
    (out_dir / 'README.md').write_text(page_markdown(
        config, written, budgets, dtype, order,
        revisions_line(run_dirs, config.get('page', {}).get('run_labels'))))
    return written, dropped
