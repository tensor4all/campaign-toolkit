import csv
import pathlib
import statistics
import tempfile
import unittest
from unittest import mock

import yaml

from campaign_toolkit import throughput


class PointsTest(unittest.TestCase):
    def test_points_scale_with_the_operation_count_and_report_spread(self):
        cells = {(1, 'gemm', 32, '', 'faer-fork'): {'run0': 1.0, 'run1': 1.1}}
        out = throughput.points(cells, 1, 'gemm', 'faer-fork', coefficient=2.0)
        self.assertEqual(len(out), 1)
        size, gflops, err = out[0]
        self.assertEqual(size, 32)
        self.assertAlmostEqual(gflops, 2.0 * 32 ** 3 / (1.05 * 1e6), places=6)
        self.assertGreater(err, 0)

    def test_one_point_per_size_when_two_notes_carry_the_same_cell(self):
        cells = {(1, 'gemm', 32, '', 'faer-fork'): {'run0': 1.0, 'run1': 1.0},
                 (1, 'gemm', 32, 'api-inclusive', 'faer-fork'): {'run0': 2.0, 'run1': 2.0}}
        out = throughput.points(cells, 1, 'gemm', 'faer-fork', coefficient=2.0)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0][1], 2.0 * 32 ** 3 / (1.0 * 1e6), places=6)

    def test_api_inclusive_rows_are_plotted_and_variant_notes_are_skipped(self):
        cells = {(1, 'gemm', 32, 'api-inclusive', 'lapack-mkl'): {'run0': 1.0, 'run1': 1.0},
                 (1, 'gemm', 64, 'variant-a', 'lapack-mkl'): {'run0': 1.0, 'run1': 1.0}}
        out = throughput.points(cells, 1, 'gemm', 'lapack-mkl', coefficient=2.0)
        self.assertEqual([size for size, _, _ in out], [32])

    def test_c64_counts_four_times_the_real_operations(self):
        cells = {(1, 'gemm', 32, '', 'faer-fork'): {'run0': 1.0, 'run1': 1.0}}
        real = throughput.points(cells, 1, 'gemm', 'faer-fork', coefficient=2.0, complex_dtype=False)[0][1]
        cplx = throughput.points(cells, 1, 'gemm', 'faer-fork', coefficient=2.0, complex_dtype=True)[0][1]
        self.assertAlmostEqual(cplx, 4 * real, places=6)


class RenderFamilyLabelTest(unittest.TestCase):
    def test_a_series_label_replaces_the_engine_name_in_the_legend_and_the_points_still_load(self):
        cells = {(1, 'gemm', 32, '', 'faer-fork'): {'run0': 1.0, 'run1': 1.1},
                 (1, 'gemm', 64, '', 'faer-fork'): {'run0': 0.9, 'run1': 0.9}}
        series = [{'engine': 'faer-fork', 'label': 'colmat', 'colour': '#1f77b4', 'run': [0]}]
        svg, _dropped = throughput.render_family('gemm', {'coefficient': 2.0}, series,
                                                 {'faer-fork': cells}, [1])
        self.assertIn('colmat', svg)
        self.assertNotIn('faer-fork', svg)
        self.assertIn('<polyline points=', svg)   # the labeled series' points are plotted


class RevisionsLineTest(unittest.TestCase):
    def test_names_role_vendor_and_revisions_and_the_missing_run(self):
        import tempfile
        import yaml
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'run.yaml').write_text(yaml.safe_dump({
                'suite_id': 'faer-kernels-large', 'vendor': {'name': 'mkl'},
                'library': {'commit': 'a' * 40}, 'upstream': {'commit': 'b' * 40},
                'harness': {'commit': 'c' * 40}}))
            line = throughput.revisions_line([run, None], ['large mkl', 'large openblas'])
        self.assertIn('large tier mkl: fork `aaaaaaa`, upstream `bbbbbbb`, harness `ccccccc`', line)
        self.assertIn('No run was given for large openblas', line)



class ThroughputFiguresVariantsTest(unittest.TestCase):
    """`figures.site_figures` writes one chart set per declared (dtype, order) variant, each
    plotted from that variant's own recorded cells."""

    CAMPAIGN = {
        'schema_version': 1, 'id': 'variants-campaign',
        'measured': {'name': 'fixture-rs', 'url': 'https://example.invalid/fixture-rs',
                     'pin_file': 'pins/fixture-rs.rev', 'extern_dir': 'extern/fixture-rs',
                     'build_script': 'scripts/build_fixture_rev.sh', 'binary': 'fixturebench',
                     'pin_env': {'rev': 'FIXTURE_REV', 'dirty': 'FIXTURE_DIRTY', 'dir': 'FIXTURE_DIR'}},
        'identities': ['library'], 'profiles_file': 'benchmarks/profiles.yaml',
        'suites_dir': 'benchmarks/suites', 'data_dir': 'data/results', 'result_dir': 'result',
        'engines': {'faer-fork': 'fork'}, 'vendor_providers': ['mkl'],
        'page_name': '{library12}', 'default_invalidated_by': ['fixture/**'],
        'figures': {'throughput': {'config': 'benchmarks/throughput.yaml',
                                   'runs': [{'suite': 's', 'vendor': 'mkl'}]}},
        'report': {'library_label': 'fixture-rs commit', 'provider_label': 'fork',
                   'harness_label': 'harness commit', 'index_generator': 'scripts/gen_index.py',
                   'setup_script': 'scripts/setup_extern_deps.sh'},
    }
    SERIES = [{'engine': 'faer-fork', 'label': 'fork', 'colour': '#111', 'run': [0]}]
    FAMILIES = {'gemm': {'coefficient': 2.0, 'label': '2n^3'}}

    def _site(self, tmp, config, thread_counts=(1,)):
        import yaml
        from campaign_toolkit import descriptor, figures
        root = pathlib.Path(tmp) / 'campaign'
        run = root / 'data' / 'results' / 'run'
        (root / 'benchmarks').mkdir(parents=True)
        run.mkdir(parents=True)
        (root / 'result').mkdir()
        (root / 'benchmarks' / 'campaign.yaml').write_text(yaml.safe_dump(self.CAMPAIGN))
        (root / 'benchmarks' / 'throughput.yaml').write_text(yaml.safe_dump(config))
        # One recorded run: gemm at n = 32 and 64, both repeats, every (dtype, order) cell.
        # The c64 samples are three times the f64 ones, so a chart set that quietly plotted the
        # f64 cells under a c64 name is distinguishable from a correctly generated one.
        lines = ['status,dtype,order,m,n,threads,family,note,row,samples_ms\n']
        for threads in thread_counts:
            for dtype, scale in (('f64', 1.0), ('c64', 3.0)):
                for order in ('f', 'c'):
                    for n in (32, 64):
                        lines.append(f'ok,{dtype},{order},{n},{n},{threads},gemm,,faer-fork,'
                                     f'"[{scale * 1.0}, {scale * 1.2}]"\n')
        for repeat in ('run0', 'run1'):
            (run / f'{repeat}-gemm-1t.csv').write_text(''.join(lines))
        (run / 'run.yaml').write_text(yaml.safe_dump({
            'result_files': ['run0-gemm-1t.csv', 'run1-gemm-1t.csv'],
            'target_profile': 'p', 'suite_id': 's', 'vendor': {'name': 'mkl'}}))
        page = root / 'result' / 'page.md'
        page.write_text('<!-- generated from data/results/run/report.md by the recorder -->\n')
        descriptor.set_root(root)
        return root, figures.site_figures(root, root / 'result', [page])

    def test_one_chart_set_per_variant_from_that_variants_own_cells(self):
        import re
        import tempfile
        config = {'version': 'v9', 'budgets': [1],
                  'variants': [{'dtype': 'f64', 'order': 'f'}, {'dtype': 'f64', 'order': 'c'},
                               {'dtype': 'c64', 'order': 'f'}, {'dtype': 'c64', 'order': 'c'}],
                  'page': {'title': 'throughput', 'notes': []},
                  'series': self.SERIES, 'families': self.FAMILIES}
        with tempfile.TemporaryDirectory() as tmp:
            root, found = self._site(tmp, config)
            self.assertEqual(len(found), 4)   # one chart per (family, variant)
            self.assertEqual([(f['dtype'], f['order']) for f in found],
                             [('f64', 'f'), ('f64', 'c'), ('c64', 'f'), ('c64', 'c')])
            for f in found:
                self.assertIn(f"({f['dtype']}, {f['order'].upper()} order)", f['title'])
                self.assertIn('daily mkl', f['revisions'])   # the runs behind the charts
            # One directory per variant, and the README of each set names its dataset.
            per_variant = root / 'result' / 'figures' / 'throughput' / 'p'
            self.assertEqual(sorted(p.name for p in per_variant.iterdir()),
                             ['c64-c', 'c64-f', 'f64-c', 'f64-f'])
            for variant in ('c64-c', 'c64-f', 'f64-c', 'f64-f'):
                readme = (per_variant / variant / 'README.md').read_text()
                self.assertIn(f'# throughput ({variant[0:3]}, {variant[-1].upper()} order)', readme)
            # The c64 set is plotted from the recorded c64 cells with the complex x4 count:
            # 2 * 4 * 64^3 / (median([3.0, 3.6]) ms). An f64 copy, or a forgotten x4, fails this.
            table = (per_variant / 'c64-f' / 'throughput-gemm-v9.md').read_text()
            value = float(re.search(r'\| 64 \| ([0-9.e+-]+) ', table).group(1))
            expected = 2.0 * 4 * 64 ** 3 / (statistics.median([3.0, 3.6]) * 1e6)
            self.assertAlmostEqual(value / expected, 1.0, places=2)
            # The same x4 must reach the drawn chart, not only the table: the renderer has to
            # ask `points` for the complex count when it draws a c64 chart. An auto-scaled log
            # axis hides a dropped multiplier (every value shifts by the same factor), so the
            # contract is asserted at the call the renderer makes.
            cells = throughput.load_run(root / 'data' / 'results' / 'run', dtype='c64', order='f')
            asked = []
            real_points = throughput.points

            def spy(*args, **kwargs):
                asked.append(kwargs.get('complex_dtype'))
                return real_points(*args, **kwargs)

            with mock.patch.object(throughput, 'points', side_effect=spy):
                svg, _ = throughput.render_family('gemm', self.FAMILIES['gemm'], self.SERIES,
                                                  {'faer-fork': cells}, [1], 'c64')
            self.assertEqual(asked, [True])
            self.assertIn('<polyline points=', svg)   # the complex-scaled points are plotted

    def test_the_orders_form_stays_one_f64_chart_set_in_a_flat_directory(self):
        import tempfile
        config = {'version': 'v9', 'budgets': [1], 'orders': ['f'],
                  'page': {'title': 'throughput', 'notes': []},
                  'series': self.SERIES, 'families': self.FAMILIES}
        with tempfile.TemporaryDirectory() as tmp:
            root, found = self._site(tmp, config)
            self.assertEqual(len(found), 1)
            self.assertEqual((found[0]['dtype'], found[0]['order']), ('f64', 'f'))
            self.assertIn('(f64, F order)', found[0]['title'])
            self.assertTrue((root / 'result' / 'figures' / 'throughput' / 'p' /
                             'throughput-gemm-v9.svg').is_file())

    def test_declared_budgets_restrict_panels_and_omitted_budgets_use_measured_threads(self):
        # Production path (`figures.site_figures` -> `figures.throughput_figures` -> `write_report`):
        # a run measuring 1T and 4T (not 8T) must respect a declared `budgets` restriction, never
        # invent an unmeasured 8T panel, and draw every measured budget when `budgets` is absent.
        base = {'version': 'v9', 'orders': ['f'], 'page': {'title': 'throughput', 'notes': []},
                'series': self.SERIES, 'families': self.FAMILIES}
        with tempfile.TemporaryDirectory() as tmp:
            _, found = self._site(tmp, {**base, 'budgets': [1]}, thread_counts=(1, 4))
            svg = found[0]['svg'].read_text()
            md = found[0]['data'].read_text()
            self.assertIn('>1T<', svg)
            self.assertNotIn('>4T<', svg)
            self.assertIn('## 1T', md)
            self.assertNotIn('## 4T', md)
        with tempfile.TemporaryDirectory() as tmp:
            _, found = self._site(tmp, {**base, 'budgets': [1, 8]}, thread_counts=(1, 4))
            svg = found[0]['svg'].read_text()
            self.assertIn('>1T<', svg)
            self.assertNotIn('>4T<', svg)
            self.assertNotIn('>8T<', svg)
        for unconfigured in (base, {**base, 'budgets': []}):
            with tempfile.TemporaryDirectory() as tmp:
                _, found = self._site(tmp, unconfigured, thread_counts=(1, 4))
                svg = found[0]['svg'].read_text()
                md = found[0]['data'].read_text()
                self.assertIn('>1T<', svg)
                self.assertIn('>4T<', svg)
                self.assertNotIn('>8T<', svg)
                self.assertIn('## 1T', md)
                self.assertIn('## 4T', md)


class BatchedCsvTest(unittest.TestCase):
    """A recorded CSV with no `order` column, and one batched row measured over 1024 items."""

    HEADER = ['status', 'dtype', 'm', 'n', 'batch', 'threads', 'family', 'note', 'row', 'samples_ms']

    def _run(self, tmp, header, rows):
        run = pathlib.Path(tmp)
        with (run / 'run0-gemm-1t.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        (run / 'run.yaml').write_text(yaml.safe_dump({'result_files': ['run0-gemm-1t.csv']}))
        return run

    def test_a_csv_without_an_order_column_loads_and_matches_any_order(self):
        row = ['ok', 'f64', '16', '16', '1024', '8', 'svd_full', '', 'faer-pool', '[1.0, 1.1]']
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run(tmp, self.HEADER, [row])
            for order in ('c', 'f'):
                cells = throughput.load_run(run, dtype='f64', order=order)
                self.assertEqual(set(cells), {(8, 'svd_full', 16, '', 'faer-pool', 1024)})
                self.assertEqual(cells[(8, 'svd_full', 16, '', 'faer-pool', 1024)],
                                 {'run0': statistics.median([1.0, 1.1])})

    def test_an_order_column_still_selects_its_rows(self):
        header = ['status', 'dtype', 'order', 'm', 'n', 'batch', 'threads', 'family', 'note', 'row', 'samples_ms']
        rows = [['ok', 'f64', 'c', '16', '16', '1', '8', 'gemm', '', 'faer-pool', '[1.0, 1.1]'],
                ['ok', 'f64', 'f', '16', '16', '1', '8', 'gemm', '', 'faer-pool', '[2.0, 2.2]']]
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run(tmp, header, rows)
            self.assertEqual(throughput.load_run(run, dtype='f64', order='c')
                             [(8, 'gemm', 16, '', 'faer-pool', 1)], {'run0': 1.05})
            self.assertEqual(throughput.load_run(run, dtype='f64', order='f')
                             [(8, 'gemm', 16, '', 'faer-pool', 1)], {'run0': 2.1})

    def test_a_missing_batch_column_is_one_item(self):
        header = ['status', 'dtype', 'm', 'n', 'threads', 'family', 'note', 'row', 'samples_ms']
        row = ['ok', 'f64', '32', '32', '1', 'gemm', '', 'faer-fork', '[1.0, 1.1]']
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run(tmp, header, [row])
            cells = throughput.load_run(run)
            self.assertEqual(set(cells), {(1, 'gemm', 32, '', 'faer-fork', 1)})


class BatchPointsTest(unittest.TestCase):
    def test_points_count_the_whole_batch(self):
        cells = {(1, 'svd_full', 16, '', 'faer-pool', 1024): {'run0': 1.0, 'run1': 1.1}}
        out = throughput.points(cells, 1, 'svd_full', 'faer-pool', coefficient=4.0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][0], 16)
        self.assertAlmostEqual(out[0][1], 4.0 * 1024 * 16 ** 3 / (1.05 * 1e6), places=6)

    def test_two_batches_at_one_size_are_two_points_not_a_collision(self):
        cells = {(1, 'svd_full', 16, '', 'faer-pool', 1): {'run0': 1.0, 'run1': 1.0},
                 (1, 'svd_full', 16, '', 'faer-pool', 1024): {'run0': 2.0, 'run1': 2.0}}
        out = throughput.points(cells, 1, 'svd_full', 'faer-pool', coefficient=4.0)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0][1], 4.0 * 1 * 16 ** 3 / (1.0 * 1e6), places=6)
        self.assertAlmostEqual(out[1][1], 4.0 * 1024 * 16 ** 3 / (2.0 * 1e6), places=6)
        self.assertEqual(throughput.points(cells, 1, 'svd_full', 'faer-pool', coefficient=4.0, batch=1024),
                         out[1:])

    def test_a_chart_does_not_join_two_batch_extents_on_one_line(self):
        cells = {}
        for batch, scale in ((1, 1.0), (1024, 2.0)):
            for size in (16, 32):
                cells[(1, 'gemm', size, '', 'faer-fork', batch)] = {
                    'run0': scale * size ** 3 * 1e-6, 'run1': scale * size ** 3 * 1.1e-6}
        # A variant note is not plotted, so its batch extent must not become an empty line.
        cells[(1, 'gemm', 16, 'variant-a', 'faer-fork', 7)] = {'run0': 1.0, 'run1': 1.1}
        series = [{'engine': 'faer-fork', 'colour': '#111', 'run': [0]}]
        svg, _ = throughput.render_family('gemm', {'coefficient': 2.0, 'label': '2n^3'}, series,
                                          {'faer-fork': cells}, [1])
        self.assertIn('batch 1', svg)
        self.assertIn('batch 1024', svg)
        self.assertNotIn('batch 7', svg)
        self.assertEqual(svg.count('<polyline points='), 2)   # one line per extent
        table = throughput.data_markdown('gemm', {'coefficient': 2.0, 'label': '2n^3'}, series,
                                         {'faer-fork': cells}, [1])
        row = next(line for line in table.splitlines() if line.startswith('| 16 |'))
        self.assertEqual(row.count('+-'), 2)   # both extents at n=16, side by side


class SeriesSelectionTest(unittest.TestCase):
    """A series selects its runs by {engine, tier, vendor}, and the panels follow the recorded data.

    The fixture is deliberately small and explicit: four runs, two tiers, two vendor arms, each run
    with its own scale, so a line drawn from the wrong run shows a different number.
    """

    FAMILIES = {'gemm': {'coefficient': 2.0, 'label': '2n^3'}}
    TIERS = {'kernels': 'daily', 'kernels-large': 'large'}
    SERIES = [
        {'engine': 'fork', 'label': 'fork', 'colour': '#111',
         'tier': ['daily', 'large'], 'vendor': 'mkl'},
        {'engine': 'lapack-openblas', 'label': 'OpenBLAS', 'colour': '#222',
         'tier': 'daily', 'vendor': 'openblas'},
    ]

    def _run(self, root, name, suite, vendor, engines, rows):
        """One recorded run; `rows` is [(threads, n, base ms)], one value per engine."""
        run = pathlib.Path(root) / name
        run.mkdir(parents=True)
        lines = ['status,dtype,order,m,n,threads,family,note,row,samples_ms\n']
        for threads, size, base in rows:
            for factor, engine in enumerate(engines, 1):
                lines.append(f'ok,f64,c,{size},{size},{threads},gemm,,{engine},'
                             f'"[{base * factor}, {base * factor}]"\n')
        (run / 'run0-gemm.csv').write_text(''.join(lines))
        (run / 'run1-gemm.csv').write_text(''.join(lines))
        (run / 'run.yaml').write_text(yaml.safe_dump({
            'suite_id': suite, 'vendor': {'name': vendor}, 'target_profile': 'p',
            'result_files': ['run0-gemm.csv', 'run1-gemm.csv'],
            'run_spec': {'engines': list(engines)}}))
        return run

    def _four_runs(self, tmp):
        """Daily and large-tier runs of both arms, each with a scale of its own."""
        return [self._run(tmp, 'daily-mkl', 'kernels', 'mkl', ['fork', 'lapack-mkl'], [(1, 64, 1.0)]),
                self._run(tmp, 'daily-openblas', 'kernels', 'openblas', ['fork', 'lapack-openblas'],
                          [(1, 64, 2.0)]),
                self._run(tmp, 'large-mkl', 'kernels-large', 'mkl', ['fork', 'lapack-mkl'], [(1, 1024, 4.0)]),
                self._run(tmp, 'large-openblas', 'kernels-large', 'openblas',
                          ['fork', 'lapack-openblas'], [(1, 1024, 8.0)])]

    def _config(self, series=None, **extra):
        return {'version': 'v9', 'page': {'title': 'throughput', 'notes': []},
                'tiers': dict(self.TIERS),
                'series': series or self.SERIES, 'families': self.FAMILIES, **extra}

    def test_a_series_selects_its_runs_by_engine_tier_and_vendor_not_by_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = self._four_runs(tmp)
            metas = [throughput.run_meta(run, tiers=self.TIERS) for run in runs]
            self.assertEqual([meta['tier'] for meta in metas], ['daily', 'daily', 'large', 'large'])
            # No substring guessing: without a config `tiers:` map or suite declaration, tier is None.
            self.assertIsNone(throughput.tier_of('kernels-large'))
            self.assertIsNone(throughput.tier_of('kernels'))
            self.assertEqual(throughput.tier_of('kernels-large', tiers=self.TIERS), 'large')
            self.assertEqual(throughput.tier_of('kernels', tiers=self.TIERS), 'daily')
            self.assertEqual(throughput.tier_of('sweep-a', tiers={'sweep-a': 'nightly'}), 'nightly')
            self.assertEqual(throughput.series_runs(self.SERIES[0], metas), [0, 2])   # fork: daily+large mkl
            self.assertEqual(throughput.series_runs(self.SERIES[1], metas), [1])      # openblas: daily only
            # The engine row is part of the selection: no vendor-openblas run measured MKL's row.
            self.assertEqual(throughput.series_runs(
                {'engine': 'lapack-mkl', 'tier': 'daily', 'vendor': 'openblas'}, metas), [])

            straight, reverse = pathlib.Path(tmp) / 'straight', pathlib.Path(tmp) / 'reverse'
            throughput.write_report(runs, self._config(), straight)
            throughput.write_report(list(reversed(runs)), self._config(), reverse)
            table = (straight / 'throughput-gemm-v9.md').read_text()
            # Not vacuous: the numbers are the intended runs' own (2 * n^3 / ms), and a reordered
            # run list draws the same ones.
            self.assertIn('| 64 | 0.524 +- 0 | 0.131 +- 0 |', table)          # daily mkl / daily openblas
            self.assertIn('| 1024 | 537 +- 0 | . |', table)                   # large mkl, no openblas there
            self.assertEqual(table, (reverse / 'throughput-gemm-v9.md').read_text())
            # When every series matches a run, no unmatched-series note appears on the page.
            self.assertNotIn('matched no run', (straight / 'README.md').read_text())
            # The positional form is what breaks under a reordered list; that is why it is a fallback.
            positional = [dict(spec, **{'run': [0, 1]}) for spec in self.SERIES]
            for spec in positional:
                spec.pop('tier')
                spec.pop('vendor')
            throughput.write_report(list(reversed(runs)), self._config(positional), pathlib.Path(tmp) / 'old')
            self.assertNotEqual(table, (pathlib.Path(tmp) / 'old' / 'throughput-gemm-v9.md').read_text())

    def test_tier_of_reads_suite_declaration_and_respects_config_tiers_and_aliases(self):
        import shutil
        from campaign_toolkit import declarations, descriptor
        fixture = pathlib.Path(__file__).resolve().parent / 'fixture'
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / 'campaign'
            shutil.copytree(fixture, root)
            suite_path = root / 'benchmarks/suites/fixture-kernels.yaml'
            suite_data = yaml.safe_load(suite_path.read_text())
            suite_data['tier'] = 'heavy'
            suite_path.write_text(yaml.safe_dump(suite_data, sort_keys=False))
            desc_path = root / 'benchmarks/campaign.yaml'
            desc_data = yaml.safe_load(desc_path.read_text())
            desc_data['aliases'] = {'suites': {'old-fixture': 'fixture-kernels'}}
            desc_path.write_text(yaml.safe_dump(desc_data, sort_keys=False))
            self.assertEqual(declarations.check(root), [])
            descriptor.set_root(root)
            self.assertEqual(throughput.tier_of('fixture-kernels'), 'heavy')
            self.assertEqual(throughput.tier_of('old-fixture'), 'heavy')
            self.assertEqual(throughput.tier_of('fixture-kernels', tiers={'fixture-kernels': 'custom'}), 'custom')
            self.assertEqual(throughput.tier_of('fixture-kernels', tiers={'old-fixture': 'custom'}), 'custom')
            # An undeclared suite is never guessed from its name, even if it contains 'large'.
            self.assertIsNone(throughput.tier_of('undeclared-large-suite'))

    def test_unmatched_series_emits_a_page_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = self._four_runs(tmp)
            metas = [throughput.run_meta(run, tiers=self.TIERS) for run in runs]
            series = [
                self.SERIES[0],
                {'engine': 'orphan', 'label': 'no-selector', 'colour': '#333'},
                {'engine': 'lapack-mkl', 'label': 'mkl-on-openblas', 'colour': '#444',
                 'tier': 'daily', 'vendor': 'openblas'},
            ]
            self.assertEqual(throughput.unmatched_series_notes(series, metas), [
                'Series `no-selector` matched no run.',
                'Series `mkl-on-openblas` matched no run.',
            ])
            out = pathlib.Path(tmp) / 'unmatched'
            throughput.write_report(runs, self._config(series), out)
            readme = (out / 'README.md').read_text()
            self.assertIn('Series `no-selector` matched no run.', readme)
            self.assertIn('Series `mkl-on-openblas` matched no run.', readme)
            self.assertNotIn('Series `fork` matched no run.', readme)

    def test_the_thread_panels_are_the_budgets_the_runs_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            # The daily run measured 1T and 4T; the large-tier run only 1T. No run measured 8T.
            runs = [self._run(tmp, 'daily-mkl', 'kernels', 'mkl', ['fork'], [(1, 64, 1.0), (4, 64, 0.5)]),
                    self._run(tmp, 'large-mkl', 'kernels-large', 'mkl', ['fork'], [(1, 1024, 4.0)])]
            series = [self.SERIES[0]]
            cells = throughput.load_run(runs[0])
            self.assertEqual(throughput.measured_threads('gemm', {'fork': cells}, series), [1, 4])
            out = pathlib.Path(tmp) / 'data'
            written, _ = throughput.write_report(runs, self._config(series, budgets=[1, 4, 8]), out)
            self.assertEqual(written, ['gemm'])
            svg = (out / 'throughput-gemm-v9.svg').read_text()
            self.assertIn('>1T<', svg)      # measured by both runs
            self.assertIn('>4T<', svg)      # measured by the daily run only
            self.assertNotIn('>8T<', svg)   # configured nowhere, measured nowhere: no panel, no title
            self.assertIn('## 4T', (out / 'throughput-gemm-v9.md').read_text())
            # Without the config's list the panels are the same: the data decides, not the config.
            throughput.write_report(runs, self._config(series), pathlib.Path(tmp) / 'data2')
            self.assertEqual((out / 'throughput-gemm-v9.svg').read_text(),
                             (pathlib.Path(tmp) / 'data2' / 'throughput-gemm-v9.svg').read_text())
            # A narrower declared `budgets` list restricts the measured panels.
            restricted = pathlib.Path(tmp) / 'restricted'
            throughput.write_report(runs, self._config(series, budgets=[1]), restricted)
            self.assertIn('>1T<', (restricted / 'throughput-gemm-v9.svg').read_text())
            self.assertNotIn('>4T<', (restricted / 'throughput-gemm-v9.svg').read_text())

    def test_legacy_run_positions_out_of_range_raise_naming_the_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = self._four_runs(tmp)[:2]
            metas = [throughput.run_meta(run) for run in runs]
            too_high = {'engine': 'fork', 'label': 'fork-legacy', 'colour': '#111', 'run': [0, 5]}
            negative = {'engine': 'fork', 'label': 'fork-neg', 'colour': '#111', 'run': [-1]}
            with self.assertRaisesRegex(ValueError, r"fork-legacy.*\[5\].*2 run"):
                throughput.series_runs(too_high, metas)
            with self.assertRaisesRegex(ValueError, r"fork-neg.*\[-1\].*2 run"):
                throughput.series_runs(negative, metas)
            with self.assertRaisesRegex(ValueError, r"fork-legacy.*\[5\].*2 run"):
                throughput.write_report(runs, self._config([too_high]), pathlib.Path(tmp) / 'bad')
            # A declared None slot in `run_dirs` is still in range and does not raise.
            ok_missing = {'engine': 'fork', 'label': 'fork-ok', 'colour': '#111', 'run': [0, 1]}
            throughput.write_report([runs[0], None], self._config([ok_missing]), pathlib.Path(tmp) / 'ok')


    def test_the_old_positional_form_still_draws_the_same_table(self):
        """`run: [0, 3]` is kept, and draws what the selector that names those runs draws.

        The canonical form is `{engine, tier, vendor}`; a config written before it names positions,
        and a page built from it must not change because the selector was added.
        """
        with tempfile.TemporaryDirectory() as tmp:
            runs = self._four_runs(tmp)
            legacy = [{'engine': 'fork', 'label': 'fork', 'colour': '#111', 'run': [0, 2]},
                      {'engine': 'lapack-openblas', 'label': 'OpenBLAS', 'colour': '#222', 'run': [1]}]
            throughput.write_report(runs, self._config(legacy), pathlib.Path(tmp) / 'legacy')
            throughput.write_report(runs, self._config(), pathlib.Path(tmp) / 'selected')
            # Positions 0 and 2 are the daily and the large MKL runs; 1 is the daily OpenBLAS one.
            self.assertEqual((pathlib.Path(tmp) / 'legacy' / 'throughput-gemm-v9.md').read_text(),
                             (pathlib.Path(tmp) / 'selected' / 'throughput-gemm-v9.md').read_text())


if __name__ == '__main__':
    unittest.main()
