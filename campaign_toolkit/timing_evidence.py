"""Version-2 raw timing evidence: complete verification census and process sets."""
import csv
import itertools
import json
import math
import pathlib
import re
import statistics

from . import cells as cell_identity


BASE = ('regime', 'family', 'dtype', 'order', 'm', 'n', 'k', 'batch', 'row', 'threads')


def cell(row):
    # Notes distinguish separately timed variants; never pool different operations.
    return tuple(row.get(k, '') for k in BASE) + (row.get('note', ''),)


def samples(row, repetitions):
    values = json.loads(row.get('samples_ms') or 'null')
    if not isinstance(values, list) or len(values) != repetitions:
        raise ValueError('missing raw samples or repetition count mismatch')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('samples must be finite nonnegative numbers')
    return values


def manifest_population_threads(manifest, population):
    """The thread budgets one recorded population timed.

    A manifest that records the population's own list (new recordings) is judged by it; a
    manifest from before that field timed every population at `threads.counts`.
    """
    recorded = population.get('threads')
    return list(recorded) if recorded is not None else list(manifest['threads']['counts'])


def expected_cells(manifest):
    spec = manifest['run_spec']
    expected = set()

    def add(regime, family, dtype, order, shape, batch, threads):
        m, n, k = cell_identity.shape_dims(shape, family)
        for engine in spec['engines']:
            expected.add(tuple(map(str, (regime, family, dtype, order, m, n, k,
                                         batch, engine, threads))))

    if spec.get('cells'):
        for cell in spec['cells']:
            add(cell['regime'], cell['family'], cell['dtype'], cell.get('order', ''),
                cell['shape'], cell.get('batch', 1), cell['threads'])
        return expected
    for pop in spec['populations']:
        for family, dtype, order, shape, batch, engine, threads in itertools.product(
                pop['families'], spec['dtypes'], spec.get('order', ['']), pop['n'],
                pop['batch'], spec['engines'], manifest_population_threads(manifest, pop)):
            m, n, k = cell_identity.shape_dims(shape, family)
            expected.add(tuple(map(str, (pop['regime'], family, dtype, order, m, n, k,
                                         batch, engine, threads))))
    return expected


def _match_policy(pattern, actual):
    return actual.startswith(pattern[:-1]) if pattern.endswith('*') else pattern == actual


def _shape_matches(pattern, family, m, n, k):
    if str(pattern).endswith('*'):
        return cell_identity.shape_from_dims(m, n, k, family).startswith(str(pattern)[:-1])
    try:
        return cell_identity.shape_dims(pattern, family) == (str(m), str(n), str(k))
    except cell_identity.CellSelectionError:
        return False


def narrow_verify_shapes(shapes, narrow_n):
    """Apply a verify grid's `n` list to one set of shapes.

    Only values present in the selection narrow it; a set with none of the named
    shapes keeps all its own shapes (the canary/population rule), never an empty grid.
    """
    narrow = {str(v) for v in (narrow_n or ())}
    return [s for s in shapes if str(s) in narrow] or list(shapes)


def apply_verify_grid_threads(grid, selected_threads, *, exact_subset=False):
    """The verify thread budget that actually applies to a selection.

    `verify.threads` applies only when that budget is among the selected threads.
    An exact subset that excludes it verifies at its own selected budgets instead;
    a whole run whose budget is outside its threads is a configuration error.
    """
    budget = (grid or {}).get('threads')
    if budget is None:
        return None
    if str(budget) not in {str(t) for t in selected_threads}:
        if exact_subset:
            return None
        raise ValueError('verification.grid.threads is not a measured budget')
    return int(budget)


class OmitRule(tuple):
    """`(family, shape, threads, row, reason)` plus the `regime` pattern the rule is scoped to."""

    regime = '*'


def declared_omissions(manifest):
    """Parsed `(family, shape, threads, row, reason)` rules from any `*_CELL_OMIT` in `harness_env`.

    Uses the harness policy grammar (`family|shape|threads[|row]=reason;...`, trailing `*` prefix
    match, absent `row` means `*`). A rule may be scoped to one regime/population by ending its key
    with `@regime` (`family|shape|threads|row@regime=reason`, prefix match); without it the rule
    applies to every regime. A malformed entry raises ValueError rather than silently ignoring a
    broken declaration, and so does a value that is not a string under any `harness_env` key
    (a mistyped `*_CELL_OMITS` must not be skipped).
    """
    env = manifest.get('harness_env') or {}
    rules = []
    for name, text in env.items():
        if text is not None and not isinstance(text, str):
            raise ValueError(f'malformed declared omission value for {name}: expected string')
        if not (name == 'CELL_OMIT' or name.endswith('_CELL_OMIT')) or text is None or text == '':
            continue
        for item in text.split(';'):
            item = item.strip()
            if not item:
                continue
            if '=' not in item:
                raise ValueError(f'malformed declared omission entry {item!r} in {name}')
            key, reason = item.split('=', 1)
            key, at, regime = key.partition('@')
            parts = key.split('|')
            reason = reason.strip()
            if at and not regime.strip():
                raise ValueError(f'malformed declared omission entry {item!r} in {name}')
            if len(parts) not in (3, 4) or any(not p for p in parts) or not reason:
                raise ValueError(f'malformed declared omission entry {item!r} in {name}')
            family, shape, threads = parts[:3]
            row = parts[3] if len(parts) == 4 else '*'
            rule = OmitRule((family, shape, threads, row, reason))
            rule.regime = regime.strip() if at else '*'
            rules.append(rule)
    return rules


def omitted_reason(base, omissions):
    """The declared omission reason for a 10-tuple base cell, or None if not declared omitted."""
    if not omissions:
        return None
    regime, family, row, threads = base[0], base[1], base[8], base[9]
    m, n, k = base[4], base[5], base[6]
    for rule in omissions:
        fam_pat, shape_pat, thr_pat, row_pat, reason = rule
        if (_match_policy(rule.regime, regime) and _match_policy(row_pat, row)
                and _match_policy(fam_pat, family)
                and _shape_matches(shape_pat, family, m, n, k)
                and _match_policy(thr_pat, threads)):
            return reason
    return None


def validate(manifest, run_dir):
    """Raise ValueError for incomplete, duplicate, failed or inconsistent v2 evidence."""
    policy = manifest['timing_policy']
    for identity in ('library', 'upstream', 'harness', 'toolkit'):
        if identity == 'upstream' and identity not in manifest:
            continue
        source = manifest.get(identity) or {}
        if not source.get('commit') or source.get('dirty') is not False:
            raise ValueError(f'v2 requires clean committed {identity} identity')
    binary = manifest.get('binary') or {}
    if not binary.get('path') or not re.fullmatch(r'[0-9a-f]{64}', binary.get('sha256', '')):
        raise ValueError('v2 requires the measured binary path and SHA-256')
    spec = manifest['run_spec']
    repeats = spec['aa']
    repetitions = policy['repetitions']
    engines = spec['engines']
    if policy['statistic'] != 'median' or repetitions < 2:
        raise ValueError('v2 requires median and at least two timed calls per row')
    if repeats < 2:
        raise ValueError('v2 requires at least two complete process sets')
    if not engines or repeats % len(engines) or policy.get('row_rotation_step') != 1:
        raise ValueError('v2 requires complete engine-order rotation cycles')
    run_dir = pathlib.Path(run_dir)

    def read(name):
        if pathlib.Path(name).name != name:
            raise ValueError('evidence filenames must be basenames')
        with (run_dir / name).open(newline='') as handle:
            return list(csv.DictReader(handle))

    census = {}
    if not manifest.get('verification_files'):
        raise ValueError('v2 requires the successful verification census')
    collector_skips = dict((manifest.get('collector') or {}).get('skipped_families') or {})
    for name in manifest['verification_files']:
        for row in read(name):
            key = cell(row)
            if key in census or row.get('status') not in ('ok', 'skipped'):
                raise ValueError(f'{name}: duplicate or failed verification cell {key}')
            if key[1] in collector_skips:
                reason = collector_skips[key[1]]
                if row['status'] != 'skipped' or reason not in key[-1]:
                    raise ValueError(
                        f'{name}: collector-skipped family {key[1]!r} must be skipped with '
                        f'declared reason {reason!r} in its note'
                    )
            census[key] = row['status']
    bases = {key[:-1] for key in census}
    all_expected = expected_cells(manifest)
    # A suite may narrow the grid its verify runs on: the check is stated by the run rather than
    # implied by the timing grid, because recomputing every case can cost more than the run it
    # guards. A narrowed grid must be a subset of what the declaration covers - the recorder
    # refuses one that is not - so the census is compared with the cells it claims to have checked.
    grid = dict((manifest.get('verification') or {}).get('grid') or {})
    narrowed = {str(v) for v in grid.get('n', [])}
    checked = all_expected
    # `verify.threads`: one verify budget; the cells at the other budgets are timed only (#28).
    # An exact subset applies it only when the selected threads include that budget; otherwise
    # the subset verifies at its own budgets (the same rule the recorder applies).
    exact_subset = bool(spec.get('cells'))
    verify_budget = apply_verify_grid_threads(
        grid, manifest['threads']['counts'], exact_subset=exact_subset)
    if verify_budget is None:
        grid.pop('threads', None)
    else:
        checked = {k for k in all_expected if k[BASE.index('threads')] == str(verify_budget)}
    if narrowed:
        # The recorder narrows a population only if the narrowed shapes name some of it; a
        # population the grid does not name keeps its own (a canary with one shape), so the same
        # rule has to be applied here or the census it produced looks incomplete.
        by_regime = {}
        for k in all_expected:
            by_regime.setdefault(k[0], set()).add(k[BASE.index('n')])
        kept = {regime: set(narrow_verify_shapes(shapes, narrowed))
                for regime, shapes in by_regime.items()}
        checked = {
            k for k in checked
            if k[BASE.index('n')] in kept[k[0]]
        }
    if bases != checked:
        raise ValueError('verification census does not match the declared run grid')
    omissions = declared_omissions(manifest)
    # The process groups are the *declared* ones: the verify grid may be narrower than the timing
    # grid, and a run must still carry a timing file for every regime at every declared budget.
    if manifest['run_spec'].get('cells'):
        groups = {(str(c['regime']), str(c['threads']))
                  for c in manifest['run_spec']['cells']}
    else:
        groups = {(str(pop['regime']), str(t))
                  for pop in manifest['run_spec']['populations']
                  for t in manifest_population_threads(manifest, pop)}
    seen_groups = set()
    # The notes an unverified cell carries are not compared with anything checked, but they must be
    # the same in every process set of its group: a variant timed in one set only would leave the
    # report a single process median for it, which it cannot summarise (and must not pass off as
    # repeated). No note set is guessed; the first file of the group fixes it for the others.
    unverified_notes = {}
    omitted_notes = {}
    for name in manifest['result_files']:
        match = re.match(r'^run(\d+)-', name)
        if not match or int(match[1]) not in range(repeats):
            raise ValueError(f'{name}: invalid complete-set repeat identity')
        repeat = int(match[1])
        rows = read(name)
        present_groups = {(r.get('regime'), r.get('threads')) for r in rows}
        if len(present_groups) != 1:
            raise ValueError(f'{name}: expected one population/thread process')
        group = next(iter(present_groups))
        if (repeat, group) in seen_groups or group not in groups:
            raise ValueError(f'{name}: duplicate or unexpected process group')
        seen_groups.add((repeat, group))
        group_expected = {k for k in all_expected if (k[0], k[9]) == group}
        # A cell declared omitted in `harness_env` (`*_CELL_OMIT`, colmat-benchmark#190/#209) is
        # recorded as a `skipped` row carrying the omission reason rather than a measurement; the
        # manifest declaration is the authority, so it is validated as an expected skip rather than
        # compared against a verified census status/note or required to succeed as an unverified cell.
        omitted = {base for base in group_expected if omitted_reason(base, omissions) is not None}
        expected = {key: status for key, status in census.items()
                    if (key[0], key[9]) == group and key[:-1] not in omitted}
        # A narrowed verify leaves declared cells unverified - a larger shape of a family that was
        # checked below it. They are still declared and must appear and succeed; what they do not
        # get is a status comparison, because there is no verified status for them. Nor do they
        # get a note comparison: which separately timed variants a cell emits is the harness's
        # business, and nothing was checked that could say which notes to expect, so they are
        # compared on the ten base cells only. Every checked cell keeps its exact census match.
        unverified = (group_expected - bases - omitted) if grid else set()
        actual = {}
        order_by_case = {}
        for row in rows:
            key = cell(row)
            if key in actual or row.get('status') not in ('ok', 'skipped'):
                raise ValueError(f'{name}: duplicate or failed timed cell {key}')
            actual[key] = row['status']
            case = key[:8] + key[9:10]
            order = order_by_case.setdefault(case, [])
            if not order or order[-1] != row['row']:
                order.append(row['row'])
            budget = row['threads']
            # `pool_threads` is the harness's pool budget; `rayon_threads` is the historical name
            # (and what harnesses that still use rayon write).
            pool = row['pool_threads'] if 'pool_threads' in row else row.get('rayon_threads')
            if pool != budget or row.get('vendor_threads') != budget:
                raise ValueError(f'{name}: observed thread budgets differ from requested {budget}')
            if row['status'] == 'ok':
                values = samples(row, repetitions)
                total = statistics.median(values)
                aggregate = float(row['total_ms'])
                per_item = float(row['per_item_us'])
                if (not math.isfinite(aggregate) or not math.isfinite(per_item)
                        or total <= 0 or abs(aggregate - total) > 1e-6
                        or abs(per_item - total * 1000 / int(row['batch'])) > 1e-6):
                    raise ValueError(f'{name}: aggregate is inconsistent with chronological samples')
            elif row.get('samples_ms'):
                raise ValueError(f'{name}: skipped row carries timing samples')
        omitted_rows = {key: status for key, status in actual.items() if key[:-1] in omitted}
        unverified_rows = {key: status for key, status in actual.items() if key[:-1] in unverified}
        checked_rows = {key: status for key, status in actual.items()
                        if key[:-1] not in unverified and key[:-1] not in omitted}
        bad_unverified = False
        for key, status in unverified_rows.items():
            if key[1] in collector_skips:
                if status != 'skipped' or collector_skips[key[1]] not in key[-1]:
                    bad_unverified = True
                    break
            elif status != 'ok':
                bad_unverified = True
                break
        if (checked_rows != expected or {key[:-1] for key in unverified_rows} != unverified
                or bad_unverified):
            raise ValueError(f'{name}: missing, unexpected or status-changed timed cells')
        if ({key[:-1] for key in omitted_rows} != omitted
                or any(status != 'skipped' for status in omitted_rows.values())):
            raise ValueError(f'{name}: declared omission cell missing or not skipped')
        for base in unverified:
            notes = frozenset(key[-1] for key in unverified_rows if key[:-1] == base)
            if unverified_notes.setdefault((group, base), notes) != notes:
                raise ValueError(f'{name}: unverified cell {base} carries notes {sorted(notes)}, '
                                 f'another process set {sorted(unverified_notes[(group, base)])}')
        for base in omitted:
            notes = frozenset(key[-1] for key in omitted_rows if key[:-1] == base)
            if omitted_notes.setdefault((group, base), notes) != notes:
                raise ValueError(f'{name}: omitted cell {base} carries notes {sorted(notes)}, '
                                 f'another process set {sorted(omitted_notes[(group, base)])}')
            # The skipped row must carry the declared reason: a bare skip is not the recorded
            # declaration, whatever the manifest says.
            reason = omitted_reason(base, omissions)
            if any(reason not in note for note in notes):
                raise ValueError(f'{name}: declared omission cell {base} does not carry the declared '
                                 f'reason {reason!r} in its note {sorted(notes)}')
        rotation = repeat % len(engines)
        wanted_order = engines[rotation:] + engines[:rotation]
        if any(order != wanted_order for order in order_by_case.values()):
            raise ValueError(f'{name}: engine order does not match recorded rotation')
    # A failed cell (#163) is a recorded hole: its process set has no file, and it has to be the
    # manifest that says so. A cell cannot be both measured and failed, and a failure the declared
    # grid does not contain is not evidence of anything.
    failed = {(int(c['repeat']), (str(c['regime']), str(c['threads'])))
              for c in manifest.get('failed_cells') or []}
    if failed & seen_groups or not failed <= set(itertools.product(range(repeats), groups)):
        raise ValueError('failed_cells names a process set that was measured or is not in the declared grid')
    if seen_groups | failed != set(itertools.product(range(repeats), groups)):
        raise ValueError('missing complete-set process repeat')
