import copy
import csv
import json
import pathlib
import shutil
import statistics
import subprocess
import io
import contextlib
import tempfile
import unittest

import yaml

from campaign_toolkit import campaign, compare_runs, descriptor, report_run, timing_evidence


class TimingEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.engines = ['candidate', 'baseline', 'vendor']
        self.manifest = {
            **{name: {'commit': 'abc', 'dirty': False}
               for name in ('library', 'harness', 'toolkit')},
            'binary': {'path': '/synthetic/not-executed', 'sha256': '0' * 64},
            'timing_policy': {'version': 2, 'statistic': 'median', 'repetitions': 2,
                              'row_rotation_step': 1},
            'run_spec': {'aa': 3, 'dtypes': ['f64'], 'order': ['c'],
                         'engines': self.engines,
                         'populations': [{'regime': 'small', 'families': ['mul'],
                                          'n': ['2'], 'batch': [1]}]},
            'threads': {'counts': [1]},
            'verification_files': ['verify-small-1t.csv'],
            'result_files': [f'run{i}-small-1t.csv' for i in range(3)],
        }
        census = []
        for engine in self.engines:
            for variant in ('block', 'sequence'):
                census.append(dict(zip(timing_evidence.BASE,
                              ('small', 'mul', 'f64', 'c', '2', '2', '', '1', engine, '1')))
                              | {'note': variant, 'status': 'ok', 'samples_ms': '',
                                 'total_ms': '', 'per_item_us': '',
                                 'rayon_threads': '1', 'vendor_threads': '1'})
        self.write('verify-small-1t.csv', census)
        for repeat, name in enumerate(self.manifest['result_files']):
            order = self.engines[repeat:] + self.engines[:repeat]
            rows = []
            for engine in order:
                for original in census:
                    if original['row'] == engine:
                        rows.append(original | {'samples_ms': json.dumps([1 + repeat, 3 + repeat]),
                                                'total_ms': str(2 + repeat),
                                                'per_item_us': str((2 + repeat) * 1000)})
            self.write(name, rows)

    def write(self, name, rows):
        with (self.root / name).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def rows(self, name):
        with (self.root / name).open(newline='') as handle:
            return list(csv.DictReader(handle))

    def validate(self, manifest=None):
        timing_evidence.validate(manifest or self.manifest, self.root)

    def test_a_declared_omission_is_evidence_and_validates(self):
        # The suite declares a cell omitted, so the harness writes one `skipped` row carrying the
        # reason instead of running it. That row is declared evidence, not a gap: the run must
        # validate, and the row must be the only thing recorded for that cell.
        self.manifest['harness_env'] = {
            'FBENCH_CELL_OMIT': "mul|2|1|candidate=declared not run: synthetic"
        }
        omitted = dict(zip(timing_evidence.BASE,
                           ('small', 'mul', 'f64', 'c', '2', '2', '', '1', 'candidate', '1')))
        for name in self.manifest['result_files']:
            # The rotation still records the engine; only the cell becomes one `skipped` row.
            rows, seen = [], False
            for row in self.rows(name):
                if row['row'] != 'candidate':
                    rows.append(row)
                elif not seen:  # one `skipped` row per omitted cell, whatever variants it had
                    seen = True
                    rows.append(omitted | {'note': "omitted by the suite's declaration: declared not run: synthetic",
                                           'status': 'skipped', 'samples_ms': '', 'total_ms': '',
                                           'per_item_us': '', 'rayon_threads': '1',
                                           'vendor_threads': '1'})
            self.write(name, rows)
        self.validate()

    def test_a_declared_omission_that_is_not_one_skipped_row_is_rejected(self):
        self.manifest['harness_env'] = {
            'FBENCH_CELL_OMIT': "mul|2|1|candidate=declared not run: synthetic"
        }
        with self.assertRaisesRegex(ValueError, 'declared omission'):
            self.validate()

    def test_complete_process_sets_preserve_variants(self):
        self.validate()
        self.assertEqual(timing_evidence.samples(self.rows('run0-small-1t.csv')[0], 2), [1, 3])

    def test_v2_report_uses_process_medians_and_distinct_variants(self):
        # The fixture deliberately has no configured case_axes. Validated C/F
        # cells must still have separate report keys, tables and process SDs.
        self.manifest['run_spec']['order'].append('f')
        for name in self.manifest['verification_files'] + self.manifest['result_files']:
            rows = self.rows(name)
            other_order = []
            for row in rows:
                other = row | {'order': 'f'}
                if row['status'] == 'ok' and row['samples_ms']:
                    other |= {'samples_ms': json.dumps([v + 10 for v in json.loads(row['samples_ms'])]),
                              'total_ms': str(float(row['total_ms']) + 10),
                              'per_item_us': str(float(row['per_item_us']) + 10000)}
                other_order.append(other)
            self.write(name, rows + other_order)
        self.validate()
        fixture = pathlib.Path(__file__).parent / 'fixture'
        shutil.copytree(fixture / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)
        source = next((fixture / 'data/results').glob('*/*/*/run.yaml'))
        manifest = yaml.safe_load(source.read_text())
        manifest.update({key: value for key, value in self.manifest.items()
                         if key not in ('library', 'harness', 'threads')})
        manifest['timing_policy']['minimum_untimed_priming_ms'] = 3000
        suite = yaml.safe_load((fixture / 'benchmarks/suites/fixture-kernels.yaml').read_text())
        rows = report_run.read_rows([self.root / name for name in self.manifest['result_files']])
        best, _, within, series = report_run.best_per_case(rows, manifest['timing_policy'])
        self.assertEqual(len(best), 4)  # Two variants, two orders.
        self.assertEqual(best[('small', 'mul/n2/b1 [block]', 'f64', 'c', 1)]['candidate'], [2, 3, 4])
        self.assertEqual(best[('small', 'mul/n2/b1 [block]', 'f64', 'f', 1)]['candidate'], [12, 13, 14])
        self.assertEqual(len(within[('small', 'mul/n2/b1 [block]', 'f64', 'c', 1)]['candidate']), 3)
        key = ('small', 'mul/n2/b1 [block]', 'f64', 'c', 1)
        ratios, detail = report_run.rotation_ratios(series, key, self.engines, 'candidate')
        self.assertEqual(ratios['baseline'], 1.0)      # Synthetic rows differ only by rotation.
        self.assertEqual(detail['baseline'], '1.000 1.000 1.000')
        balanced, between, position = report_run.cell_statistics(series, key, self.engines)
        self.assertTrue(balanced)                       # All three declared engines have rows.
        self.assertGreater(between, 0.05)               # Each engine moves 2/3/4 ms across starts.
        self.assertEqual(position, 1.0)                 # Identical engines carry no position signal.
        text = report_run.render(manifest, suite, rows, self.root)
        self.assertIn('3 ± 1', text)
        self.assertIn('13 ± 1', text)
        # The verdict columns are the compared rows, and the paragraph that explains the ratio
        # itself is in docs/measurement-scope.md (linked from the page), not on the page.
        self.assertIn('vs `baseline`', text)
        self.assertIn('vs `vendor`', text)
        self.assertIn('c order', text)
        self.assertIn('f order', text)
        self.assertIn('[block]', text)
        self.assertIn('[sequence]', text)
        # #137: one folded block per (family, dtype, order), the f64 forward-order one open and
        # the other variant one click away.
        self.assertIn('<details open markdown="1">\n<summary><code>mul</code>: f64, f order</summary>', text)
        self.assertIn('<details markdown="1">\n<summary><code>mul</code>: f64, c order</summary>', text)
        # Both orders are still on the page: the fold changes where a table is, not whether.
        self.assertEqual(text.count('| case |'), 2)
        self.assertNotIn('A comparison is made from paired repeats', text)
        self.assertIn('Every timed cell matches a successful verification census', text)
        self.assertNotIn('Verification was narrowed', text)
        # #87: the spread guide and the legend name the between-start range as the magnitude
        # behind `!`/`p`, and the legend says it is read from the per-start medians in the run
        # CSVs (the cell prints only the median ± SD and W).
        self.assertIn('`±`, `W` or between-start range (the magnitude behind `!` and `p`)', text)
        # The paragraph that used to sit on the page is in the shared scope document, unwrapped
        # here because a document wraps its lines and a page's legend is one long line.
        scope = ' '.join((pathlib.Path(__file__).resolve().parent.parent
                          / 'docs/measurement-scope.md').read_text().split())
        self.assertIn("larger than each compared row's `W` and between-start range (max - min of "
                      "the per-start medians in the run CSVs", scope)
        self.assertIn('exp(mean over starts of log(engine median', scope)
        self.assertIn('[measurement scope](', text)
        # A `verify:` grid naming every declared shape narrows nothing and changes nothing.
        whole = copy.deepcopy(manifest) | {'verification': {'grid': {'n': ['2']}}}
        self.assertEqual(report_run.render(whole, suite, rows, self.root), text)
        self.assertEqual(report_run.report_axes(rows, {'version': 1}), ())
        orderless = [{k: v for k, v in row.items() if k != 'order'} for row in rows]
        self.assertEqual(report_run.report_axes(orderless, manifest['timing_policy']), ())
        self.assertEqual(campaign.page_name_values(manifest)['timing'], '-timing-v2')
        manifest['timing_policy']['version'] = 1
        self.assertEqual(campaign.page_name_values(manifest)['timing'], '')

    def test_the_thread_budgets_are_columns_of_one_table(self):
        """#137: one table per (family, regime, dtype, order), the budgets side by side.

        A run that measured two budgets used to print the same case twice, in two sections; the
        column is what makes a row comparable across the budgets it was measured at.
        """
        for name in ['verify-small-1t.csv'] + self.manifest['result_files']:
            rows = self.rows(name)
            for row in rows:
                row['threads'] = '4'
                for key in ('rayon_threads', 'vendor_threads'):
                    if key in row:
                        row[key] = '4'
            self.write(name.replace('1t', '4t'), rows)
        manifest = yaml.safe_load(next(
            (pathlib.Path(__file__).parent / 'fixture' / 'data/results').glob('*/*/*/run.yaml')).read_text())
        manifest.update({key: value for key, value in self.manifest.items()
                         if key not in ('library', 'harness', 'threads')})
        manifest['threads'] = {'counts': [1, 4], 'cpu_sets': {'1': '0', '4': '0-3'}}
        manifest['verification_files'] = ['verify-small-1t.csv', 'verify-small-4t.csv']
        manifest['result_files'] = list(self.manifest['result_files']) + [
            name.replace('1t', '4t') for name in self.manifest['result_files']]
        manifest['timing_policy']['minimum_untimed_priming_ms'] = 3000
        shutil.copytree(pathlib.Path(__file__).parent / 'fixture' / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)
        suite = yaml.safe_load((self.root / 'benchmarks/suites/fixture-kernels.yaml').read_text())
        rows = report_run.read_rows([self.root / name for name in manifest['result_files']])
        text = report_run.render(manifest, suite, rows, self.root)
        heads = [line for line in text.splitlines() if line.startswith('| case |')]
        self.assertEqual(len(heads), 1, heads)              # one table for the one order
        self.assertIn('candidate 1T', heads[0])
        self.assertIn('candidate 4T', heads[0])
        self.assertIn('Threads: `1T` (CPU 0), `4T` (CPU 0-3)', text)
        # The header and every row agree on how many columns there are: the v1 table used to lose
        # one column's header, so a reader could not tell which budget a value belonged to.
        body = [line for line in text.splitlines() if line.startswith('| `mul/')]
        self.assertEqual(len(body), 2)
        for line in body:
            self.assertEqual(line.count('|'), heads[0].count('|'), line)

    def _render_with_failed(self, lost):
        """Render the v2 page of the synthetic run after the process sets in `lost` failed (#163)."""
        self.manifest['result_files'] = [f'run{i}-small-1t.csv' for i in range(3) if i not in lost]
        self.manifest['failed_cells'] = [
            {'cell': f'run{i}-small-1t', 'regime': 'small', 'threads': 1, 'repeat': i, 'status': 137,
             'kind': 'signal', 'signal': 9, 'signal_name': 'SIGKILL', 'archive': f'run{i}-small-1t.failed'}
            for i in lost]
        self.validate()
        fixture = pathlib.Path(__file__).parent / 'fixture'
        shutil.copytree(fixture / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)
        source = next((fixture / 'data/results').glob('*/*/*/run.yaml'))
        manifest = yaml.safe_load(source.read_text())
        manifest.update({key: value for key, value in self.manifest.items()
                         if key not in ('library', 'harness', 'threads')})
        manifest['timing_policy']['minimum_untimed_priming_ms'] = 3000
        suite = yaml.safe_load((fixture / 'benchmarks/suites/fixture-kernels.yaml').read_text())
        rows = report_run.read_rows([self.root / name for name in self.manifest['result_files']])
        return report_run.render(manifest, suite, rows, self.root)

    def test_a_group_that_lost_a_process_set_is_marked_and_keeps_its_survivors(self):
        text = self._render_with_failed({2})
        self.assertIn('FAILED cells', text)
        self.assertIn('Incomplete: process set(s) 2', text)
        self.assertIn('killed by signal 9 (SIGKILL), status 137', text)
        self.assertIn('2 of 3 process runs are recorded', text)
        self.assertNotIn('3 complete process sets are recorded', text)
        self.assertIn('2.5 ± ', text)

    def test_the_recorders_own_failed_cell_record_validates_against_v2_evidence(self):
        # the shape record_run writes (not a hand-built one) is what the v2 validator has to accept
        from campaign_toolkit import record_run
        run_dir = self.root
        (run_dir / 'run2-small-1t.csv.failed.Ab').mkdir()
        record = record_run.failed_cell(
            'run2-small-1t', 'small', 1, 2,
            subprocess.CompletedProcess([], 76, '', 'pinned.sh: cell failed: status=137 kind=signal '
                                        f'signal=KILL archive={run_dir}/run2-small-1t.csv.failed.Ab\n'), run_dir)
        self.assertEqual((record['status'], record['kind'], record['signal_name'], record['archive']),
                         (137, 'signal', 'SIGKILL', 'run2-small-1t.csv.failed.Ab'))
        manifest = copy.deepcopy(self.manifest)
        manifest['result_files'].pop()
        manifest['failed_cells'] = [record]
        self.validate(manifest)
        # a marker that names nothing on disk is not an archive: the recorder archives itself
        gone = record_run.failed_cell('run2-small-1t', 'small', 1, 2,
                                      subprocess.CompletedProcess([], 76, 'o', 'pinned.sh: cell failed: '
                                                                  'status=1 kind=exit archive=/nowhere/x\n'), run_dir)
        self.assertEqual((gone['status'], gone['archive']), (1, 'run2-small-1t.failed'))
        self.assertEqual((run_dir / 'run2-small-1t.failed/command.stdout').read_text(), 'o')

    def test_a_group_left_with_one_process_set_publishes_no_numbers_and_does_not_crash(self):
        # one survivor has no between-process spread; statistics.stdev would raise after the hours
        text = self._render_with_failed({1, 2})
        self.assertIn('## small, 1T - FAILED', text)
        self.assertIn('fewer than two survived', text)
        self.assertNotIn('| `mul/n2/b1', text)

    def test_single_engine_still_requires_two_processes(self):
        for name in self.manifest['verification_files'] + self.manifest['result_files']:
            self.write(name, [row for row in self.rows(name) if row['row'] == 'candidate'])
        manifest = copy.deepcopy(self.manifest)
        manifest['run_spec']['engines'] = ['candidate']
        manifest['run_spec']['aa'] = 1
        manifest['result_files'] = manifest['result_files'][:1]
        with self.assertRaisesRegex(ValueError, 'at least two complete process sets'):
            self.validate(manifest)
        manifest['run_spec']['aa'] = 2
        manifest['result_files'] = self.manifest['result_files'][:2]
        self.validate(manifest)

    def _compare_fixture(self):
        fixture = pathlib.Path(__file__).parent / 'fixture'
        if not (self.root / 'benchmarks').exists():
            shutil.copytree(fixture / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)

    def _make_compare_run(self, name, *, version=2, offset=0.0):
        directory = self.root / name
        directory.mkdir()
        manifest = copy.deepcopy(self.manifest)
        manifest['timing_policy']['version'] = version
        if version == 1:
            manifest['timing_policy']['statistic'] = 'best'
        (directory / 'run.yaml').write_text(yaml.safe_dump(manifest))
        for filename in self.manifest['verification_files'] + self.manifest['result_files']:
            rows = self.rows(filename)
            out = []
            for row in rows:
                new = dict(row)
                if filename.startswith('run') and row['status'] == 'ok':
                    if version == 2:
                        values = [v + offset for v in json.loads(row['samples_ms'])]
                        median = statistics.median(values)
                        new.update(samples_ms=json.dumps(values), total_ms=str(median),
                                   per_item_us=str(median * 1000))
                    else:
                        new['total_ms'] = str(float(row['total_ms']) + offset)
                out.append(new)
            with (directory / filename).open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(out[0]))
                writer.writeheader()
                writer.writerows(out)
        return directory

    def test_v2_revision_comparison_uses_process_medians_and_variants(self):
        self._compare_fixture()
        before = self._make_compare_run('before')
        after = self._make_compare_run('after', offset=10)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = compare_runs.main([str(before), str(after)], root=self.root)
        self.assertEqual(rc, 0)
        text = buffer.getvalue()
        self.assertIn('## Per cell', text)
        self.assertIn('## Per family', text)
        self.assertIn('timing policy: v2', text)
        # Before process medians are 2, 3, 4 (median 3); after are 12, 13, 14 (median 13).
        # The v2 ratio is 13/3 = 4.333, not the legacy-minimum 12/2 = 6.
        self.assertIn('4.333', text)
        self.assertNotIn('6.000', text)
        self.assertIn('[block]', text)
        self.assertIn('[sequence]', text)
        # The --families / --threads filters still work on the v2 (cell, note) keys.
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = compare_runs.main([str(before), str(after), '--families', 'mul', '--threads', '1'],
                                   root=self.root)
        self.assertEqual(rc, 0)
        self.assertIn('`mul`', buffer.getvalue())

    def test_legacy_v1_revision_comparison_still_works(self):
        self._compare_fixture()
        before = self._make_compare_run('v1-before', version=1)
        after = self._make_compare_run('v1-after', version=1, offset=10)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = compare_runs.main([str(before), str(after)], root=self.root)
        self.assertEqual(rc, 0)
        text = buffer.getvalue()
        self.assertIn('## Per cell', text)
        self.assertNotIn('timing policy: v2', text)
        self.assertIn('6.000', text)

    def _edit_manifest(self, run_dir, update):
        path = run_dir / 'run.yaml'
        manifest = yaml.safe_load(path.read_text())
        update(manifest)
        path.write_text(yaml.safe_dump(manifest))

    def _compare(self, before, after, *extra):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = compare_runs.main([str(before), str(after), *extra], root=self.root)
        return rc, buffer.getvalue()

    def _rewrite_rows(self, path, update):
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        update(rows)
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_v2_harness_commit_difference_is_allowed_when_protocol_is_measured(self):
        self._compare_fixture()
        before = self._make_compare_run('proto-before')
        after = self._make_compare_run('proto-after', offset=10)
        campaign_path = self.root / 'benchmarks/campaign.yaml'
        data = yaml.safe_load(campaign_path.read_text())
        data['measured']['protocol'] = 'campaign'
        campaign_path.write_text(yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)
        self._edit_manifest(after, lambda m: m['harness'].update(commit='different-harness'))
        with self.assertRaisesRegex(SystemExit, 'different harness revisions'):
            compare_runs.main([str(before), str(after)], root=self.root)
        # An absent protocol defaults to `measured`, so the same exemption applies.
        data['measured'].pop('protocol')
        campaign_path.write_text(yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)
        rc, text = self._compare(before, after)
        self.assertEqual(rc, 0)
        self.assertIn('## Per cell', text)
        self.assertIn('harness commits differ', text)
        self.assertIn('`abc`', text)
        self.assertIn('`different-harness`', text)

    def test_v2_collector_run_still_refuses_different_harness_commit(self):
        self._compare_fixture()
        before = self._make_compare_run('col-before')
        after = self._make_compare_run('col-after', offset=10)
        collector = {'name': 'torch', 'command': ['python3', 'scripts/benchmark_torch.py']}
        for run in (before, after):
            self._edit_manifest(run, lambda m: m.update(collector=collector))
        self._edit_manifest(after, lambda m: m['harness'].update(commit='other'))
        with self.assertRaisesRegex(SystemExit, 'different harness revisions'):
            compare_runs.main([str(before), str(after)], root=self.root)
        self._edit_manifest(after, lambda m: m['harness'].update(commit='abc'))
        rc, _ = self._compare(before, after)
        self.assertEqual(rc, 0)

    def test_v2_harness_exemption_refuses_changed_measurement_inputs(self):
        self._compare_fixture()
        cases = [
            ('target_profile', lambda m: m.update(target_profile='other-cpu'),
             'different target profiles'),
            ('harness-env', lambda m: m.update(harness_env={'A': '2'}), 'different harness_env'),
            ('cpu-sets', lambda m: m['threads'].update(cpu_sets={'1': '1', '4': '0-3'}),
             'different threads.cpu_sets'),
            ('vendor-build-env', lambda m: m['vendor'].update(build_env='X=2'),
             'different vendor.build_env'),
            ('library-features', lambda m: m['library'].update(features=['b']),
             'different library.features'),
        ]
        for name, change, message in cases:
            with self.subTest(name=name):
                before = self._make_compare_run(f'{name}-before')
                after = self._make_compare_run(f'{name}-after', offset=10)
                for run in (before, after):
                    self._edit_manifest(run, lambda m: m.update(
                        target_profile='fixture-cpu',
                        harness_env={'A': '1'},
                        threads={'counts': [1, 4], 'cpu_sets': {'1': '0', '4': '0-3'}},
                        vendor={'name': 'openblas', 'build_env': 'X=1'},
                        library={**m['library'], 'features': ['a']}))
                self._edit_manifest(after, lambda m: m['harness'].update(commit='new'))
                self._edit_manifest(after, change)
                with self.assertRaisesRegex(SystemExit, message):
                    compare_runs.main([str(before), str(after)], root=self.root)

    def test_v2_harness_exemption_prints_host_and_suite_changes_without_refusing(self):
        self._compare_fixture()
        before = self._make_compare_run('allow-before')
        after = self._make_compare_run('allow-after', offset=10)
        for run in (before, after):
            self._edit_manifest(run, lambda m: m.update(
                target_profile='fixture-cpu', harness_env={'A': '1'},
                threads={'counts': [1], 'cpu_sets': {'1': '0'}},
                vendor={'name': 'openblas', 'build_env': 'X=1'},
                library={**m['library'], 'features': ['a']},
                toolkit={'commit': 'tool-old'}, build={'toolchain': {'rustc': 'rustc 1.85'}},
                host={'hostname': 'host-a'}, suite_sha256='s-old'))

        def change(manifest):
            manifest['harness']['commit'] = 'new-harness'
            manifest['suite_sha256'] = 's-new'
            manifest['toolkit']['commit'] = 'tool-new'
            manifest['build']['toolchain']['rustc'] = 'rustc 1.86'

        self._edit_manifest(after, change)
        rc, text = self._compare(before, after)
        self.assertEqual(rc, 0)
        self.assertIn('harness commits differ', text)
        self.assertIn('`abc`', text)
        self.assertIn('`new-harness`', text)
        self.assertIn('library commit: same on both sides', text)
        self.assertIn('suite_sha256 differs', text)
        self.assertIn('`s-old`', text)
        self.assertIn('`s-new`', text)
        self.assertIn('toolkit commit differs', text)
        self.assertIn('`tool-old`', text)
        self.assertIn('`tool-new`', text)
        self.assertIn('rustc differs', text)
        self.assertIn('rustc 1.85', text)
        self.assertIn('rustc 1.86', text)
        self.assertIn('## Per cell', text)

    def test_v2_harness_exemption_still_refuses_runs_from_different_hosts(self):
        self._compare_fixture()
        before = self._make_compare_run('host-before')
        after = self._make_compare_run('host-after', offset=10)
        for run in (before, after):
            self._edit_manifest(run, lambda m: m.update(
                target_profile='fixture-cpu', harness_env={'A': '1'},
                threads={'counts': [1], 'cpu_sets': {'1': '0'}},
                vendor={'name': 'openblas', 'build_env': 'X=1'},
                library={**m['library'], 'features': ['a']},
                host={'hostname': 'host-a'}))
        self._edit_manifest(after, lambda m: m['harness'].update(commit='new'))
        self._edit_manifest(after, lambda m: m['host'].update(hostname='host-b'))
        with self.assertRaisesRegex(SystemExit, 'different hosts'):
            compare_runs.main([str(before), str(after)], root=self.root)

    def test_v1_still_refuses_harness_difference_under_measured_protocol(self):
        self._compare_fixture()
        campaign_path = self.root / 'benchmarks/campaign.yaml'
        data = yaml.safe_load(campaign_path.read_text())
        data['measured']['protocol'] = 'measured'
        campaign_path.write_text(yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)
        before = self._make_compare_run('v1-proto-before', version=1)
        after = self._make_compare_run('v1-proto-after', version=1, offset=10)
        self._edit_manifest(after, lambda m: m['harness'].update(commit='other'))
        with self.assertRaisesRegex(SystemExit, 'different harness revisions'):
            compare_runs.main([str(before), str(after)], root=self.root)

    def test_v2_comparison_splits_order_when_case_axes_omits_it(self):
        self._compare_fixture()
        before = self._make_compare_run('order-before')
        after = self._make_compare_run('order-after', offset=10)
        for run in (before, after):
            for name in self.manifest['result_files']:
                def add_other_order(rows):
                    extra = []
                    for row in rows:
                        other = dict(row)
                        other['order'] = 'f'
                        if other['status'] == 'ok' and other.get('samples_ms'):
                            values = [v + 20 for v in json.loads(other['samples_ms'])]
                            other['samples_ms'] = json.dumps(values)
                            other['total_ms'] = str(statistics.median(values))
                            other['per_item_us'] = str(statistics.median(values) * 1000)
                        extra.append(other)
                    rows.extend(extra)
                self._rewrite_rows(run / name, add_other_order)
        rc, text = self._compare(before, after)
        self.assertEqual(rc, 0)
        self.assertEqual(text.count('[c order]'), 6)
        self.assertEqual(text.count('[f order]'), 6)

    def test_v2_zero_samples_are_refused_instead_of_dividing_by_zero(self):
        self._compare_fixture()
        before = self._make_compare_run('zero-before')
        after = self._make_compare_run('zero-after', offset=10)

        def zero_first(rows):
            rows[0]['samples_ms'] = json.dumps([0, 0])
            rows[0]['total_ms'] = '0'
            rows[0]['per_item_us'] = '0'

        self._rewrite_rows(before / self.manifest['result_files'][0], zero_first)
        with self.assertRaisesRegex(SystemExit, 'non-positive timing value'):
            compare_runs.main([str(before), str(after)], root=self.root)

    def test_non_mapping_vendor_is_refused_cleanly(self):
        self._compare_fixture()
        before = self._make_compare_run('vendor-before')
        after = self._make_compare_run('vendor-after', offset=10)
        self._edit_manifest(after, lambda m: m.update(vendor='openblas'))
        with self.assertRaisesRegex(SystemExit, 'manifest vendor is not a mapping'):
            compare_runs.main([str(before), str(after)], root=self.root)

    def test_mixed_timing_policy_versions_are_refused_clearly(self):
        self._compare_fixture()
        before = self._make_compare_run('v2-before')
        after = self._make_compare_run('v1-after', version=1)
        with self.assertRaisesRegex(SystemExit, 'different timing policies'):
            compare_runs.main([str(before), str(after)], root=self.root)

    def test_malformed_manifest_is_refused(self):
        self._compare_fixture()
        cases = {
            'not-a-mapping': ('- not a mapping\n', 'manifest is not a mapping'),
            'no-policy': ('result_files: [run0-small-1t.csv]\n',
                          'missing or malformed timing_policy'),
            'bad-version': ('timing_policy: {version: 9}\nresult_files: [run0-small-1t.csv]\n',
                            'unsupported or missing timing_policy.version'),
            'missing-version': ('timing_policy: {}\nresult_files: [run0-small-1t.csv]\n',
                                'unsupported or missing timing_policy.version'),
            'no-result-files': ('timing_policy: {version: 2, repetitions: 2}\n',
                                'names no result files'),
            'bad-result-files': ('timing_policy: {version: 2, repetitions: 2}\n'
                                 'result_files: [1]\n', 'result_files must be filenames'),
            'bad-repetitions': ('timing_policy: {version: 2, repetitions: 0}\n'
                                'result_files: [run0-small-1t.csv]\n',
                                'positive integer repetitions'),
        }
        for name, (text, message) in cases.items():
            with self.subTest(name=name):
                directory = self.root / name
                directory.mkdir()
                (directory / 'run.yaml').write_text(text)
                if name == 'bad-repetitions':
                    shutil.copy(self.root / 'run0-small-1t.csv',
                                directory / 'run0-small-1t.csv')
                with self.assertRaisesRegex(SystemExit, message):
                    compare_runs.read(directory)

    def test_v2_bad_samples_ms_is_refused_with_the_cell(self):
        self._compare_fixture()
        before = self._make_compare_run('samples-before')
        self._rewrite_rows(before / self.manifest['result_files'][0],
                           lambda rows: rows[0].update(samples_ms='[1]'))
        with self.assertRaisesRegex(SystemExit, 'missing raw samples or repetition count mismatch'):
            compare_runs.read(before)

    def test_missing_repeat_and_missing_cell_are_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['result_files'].pop()
        with self.assertRaisesRegex(ValueError, 'missing complete-set'):
            self.validate(manifest)
        name = 'run0-small-1t.csv'
        self.write(name, self.rows(name)[:-1])
        with self.assertRaisesRegex(ValueError, 'missing, unexpected'):
            self.validate()

    def test_a_recorded_failed_cell_replaces_its_missing_process_set_and_nothing_else(self):
        # #163: a process set with no file is accepted only when the manifest names it as failed.
        failed = {'cell': 'run2-small-1t', 'regime': 'small', 'threads': 1, 'repeat': 2,
                  'status': 137, 'kind': 'signal', 'archive': 'run2-small-1t.csv.failed.x'}
        manifest = copy.deepcopy(self.manifest)
        manifest['result_files'].pop()
        manifest['failed_cells'] = [failed]
        self.validate(manifest)
        # a hole the manifest does not name is still a hole
        manifest['failed_cells'] = []
        with self.assertRaisesRegex(ValueError, 'missing complete-set'):
            self.validate(manifest)
        # a cell cannot be both measured and failed
        manifest = copy.deepcopy(self.manifest)
        manifest['failed_cells'] = [failed]
        with self.assertRaisesRegex(ValueError, 'failed_cells names a process set'):
            self.validate(manifest)
        # nor can a failure outside the declared grid stand in for a missing set
        manifest = copy.deepcopy(self.manifest)
        manifest['result_files'].pop()
        manifest['failed_cells'] = [{**failed, 'threads': 4}]
        with self.assertRaisesRegex(ValueError, 'failed_cells names a process set'):
            self.validate(manifest)

    def test_failed_check_and_duplicate_cell_are_rejected(self):
        name = 'run0-small-1t.csv'
        rows = self.rows(name)
        rows[0]['status'] = 'failed'
        self.write(name, rows)
        with self.assertRaisesRegex(ValueError, 'failed timed'):
            self.validate()
        rows[0]['status'] = 'ok'
        rows.append(rows[0])
        self.write(name, rows)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.validate()

    def test_samples_aggregate_and_thread_readback_are_checked(self):
        name = 'run0-small-1t.csv'
        original = self.rows(name)
        for key, value, error in [('samples_ms', '[NaN, 3]', 'finite'),
                                  ('samples_ms', '[1]', 'count'),
                                  ('total_ms', '1', 'aggregate'),
                                  ('per_item_us', '1', 'aggregate'),
                                  ('rayon_threads', '24', 'thread budgets')]:
            with self.subTest(key=key, value=value):
                rows = copy.deepcopy(original)
                rows[0][key] = value
                self.write(name, rows)
                with self.assertRaisesRegex(ValueError, error):
                    self.validate()

    def _rename_budget_column(self, new):
        for name in self.manifest['result_files'] + self.manifest['verification_files']:
            rows = [{(new if k == 'rayon_threads' else k): v for k, v in row.items()}
                    for row in self.rows(name)]
            self.write(name, rows)

    def test_pool_threads_column_is_the_pool_budget(self):
        """tlinalg 0.6.0 writes pool_threads; a wrong value is still refused."""
        self._rename_budget_column('pool_threads')
        self.validate()
        name = 'run0-small-1t.csv'
        rows = self.rows(name)
        rows[0]['pool_threads'] = '24'
        self.write(name, rows)
        with self.assertRaisesRegex(ValueError, 'thread budgets'):
            self.validate()

    def test_rayon_threads_column_still_accepted(self):
        """Historical runs and harnesses that still write rayon_threads (fbench, tcbench, cpueinsum)."""
        self.assertIn('rayon_threads', self.rows('run0-small-1t.csv')[0])
        self.validate()

    def test_schedule_dirty_source_and_wrong_grid_are_checked(self):
        name = 'run1-small-1t.csv'
        self.write(name, self.rows(name)[2:] + self.rows(name)[:2])
        with self.assertRaisesRegex(ValueError, 'engine order'):
            self.validate()
        manifest = copy.deepcopy(self.manifest)
        manifest['harness']['dirty'] = True
        with self.assertRaisesRegex(ValueError, 'clean committed harness'):
            self.validate(manifest)
        manifest = copy.deepcopy(self.manifest)
        manifest['run_spec']['populations'][0]['n'].append('4')
        with self.assertRaisesRegex(ValueError, 'declared run grid'):
            self.validate(manifest)


    def narrowed(self, family, checked_notes, unchecked_notes):
        """A run whose verify is narrowed to n=2 while n=4 is timed too.

        `checked_notes` are the notes every engine's n=2 row carries, in the census and in the
        timing files; `unchecked_notes` are the notes the timing files carry at the unverified n=4.
        """
        manifest = copy.deepcopy(self.manifest)
        manifest['run_spec']['populations'][0].update(families=[family], n=['2', '4'])
        manifest['verification'] = {'grid': {'n': ['2']}}

        def row(n, engine, note, **extra):
            return (dict(zip(timing_evidence.BASE,
                             ('small', family, 'f64', 'c', n, n, '', '1', engine, '1')))
                    | {'note': note, 'status': 'ok', 'samples_ms': '', 'total_ms': '',
                       'per_item_us': '', 'rayon_threads': '1', 'vendor_threads': '1'} | extra)

        self.write('verify-small-1t.csv',
                   [row('2', engine, note) for engine in self.engines for note in checked_notes])
        for repeat, name in enumerate(manifest['result_files']):
            order = self.engines[repeat:] + self.engines[:repeat]
            timed = {'samples_ms': json.dumps([1 + repeat, 3 + repeat]),
                     'total_ms': str(2 + repeat), 'per_item_us': str((2 + repeat) * 1000)}
            self.write(name, [row(n, engine, note, **timed)
                              for n, notes in (('2', checked_notes), ('4', unchecked_notes))
                              for engine in order for note in notes])
        return manifest

    def test_a_verify_at_one_budget_leaves_the_other_budgets_timed_only(self):
        # #28: one verify at 2 threads; the 1T cells are timed and must succeed, nothing more.
        manifest = copy.deepcopy(self.manifest)
        manifest['threads'] = {'counts': [1, 2]}
        manifest['verification'] = {'grid': {'threads': 2}}
        manifest['verification_files'] = ['verify-small-2t.csv']
        manifest['result_files'] = [f'run{i}-small-{t}t.csv' for i in range(3) for t in (1, 2)]

        def row(engine, threads, **extra):
            return (dict(zip(timing_evidence.BASE,
                             ('small', 'mul', 'f64', 'c', '2', '2', '', '1', engine, str(threads))))
                    | {'note': 'block', 'status': 'ok', 'samples_ms': '', 'total_ms': '',
                       'per_item_us': '', 'rayon_threads': str(threads),
                       'vendor_threads': str(threads)} | extra)

        self.write('verify-small-2t.csv', [row(e, 2) for e in self.engines])
        for repeat in range(3):
            order = self.engines[repeat:] + self.engines[:repeat]
            timed = {'samples_ms': json.dumps([1 + repeat, 3 + repeat]),
                     'total_ms': str(2 + repeat), 'per_item_us': str((2 + repeat) * 1000)}
            for t in (1, 2):
                self.write(f'run{repeat}-small-{t}t.csv', [row(e, t, **timed) for e in order])
        self.validate(manifest)
        # A census at a budget other than the declared one is not the check the run claims.
        wrong = copy.deepcopy(manifest)
        wrong['verification']['grid']['threads'] = 1
        with self.assertRaisesRegex(ValueError, 'declared run grid'):
            self.validate(wrong)
        unknown = copy.deepcopy(manifest)
        unknown['verification']['grid']['threads'] = 8
        with self.assertRaisesRegex(ValueError, 'not a measured budget'):
            self.validate(unknown)
        # The timed-only budget must still succeed.
        skipped = self.rows('run0-small-1t.csv')
        skipped[0]['status'] = 'skipped'
        skipped[0]['samples_ms'] = ''
        self.write('run0-small-1t.csv', skipped)
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            self.validate(manifest)

    def test_exact_cells_verify_grid_applies_only_to_selected_values(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['run_spec']['cells'] = [{
            'regime': 'small', 'family': 'mul', 'shape': '2', 'dtype': 'f64',
            'order': 'c', 'threads': 1,
        }]
        manifest['verification'] = {'grid': {'n': ['4'], 'threads': 2}}
        self.validate(manifest)
        # A grid naming a shape that is in the selection still narrows it to the named shapes.
        manifest['verification'] = {'grid': {'n': ['2']}}
        self.validate(manifest)

    def test_an_unverified_shape_is_compared_on_its_base_cell_not_on_a_guessed_note(self):
        # The checked n=2 emits a plain and an `api-inclusive` row; the unchecked n=4 emitting only
        # the plain row is still a complete run. Copying the checked shape's notes onto n=4 would
        # refuse it as "missing" - nothing was verified at n=4 that could say which notes to expect.
        self.validate(self.narrowed('lu', ['', 'api-inclusive'], ['']))

    def test_an_unverified_shape_may_carry_separately_timed_variants(self):
        # The opposite direction: the unchecked shape carries variant rows. Expecting only an
        # empty note there (the rule before the census learned about notes) refused a finished run.
        self.validate(self.narrowed('lu', ['', 'api-inclusive'], ['', 'api-inclusive']))
        self.validate(self.narrowed('mul', ['block', 'sequence'], ['block', 'sequence']))

    def test_an_unverified_shape_must_still_appear_and_succeed(self):
        manifest = self.narrowed('lu', [''], [''])
        self.validate(manifest)
        name = 'run0-small-1t.csv'
        original = self.rows(name)
        missing = [r for r in original if not (r['n'] == '4' and r['row'] == 'vendor')]
        skipped = [r | ({'status': 'skipped', 'samples_ms': '', 'total_ms': '', 'per_item_us': ''}
                        if r['n'] == '4' and r['row'] == 'vendor' else {}) for r in original]
        for label, rows in (('missing', missing), ('skipped', skipped)):
            with self.subTest(label):
                self.write(name, rows)
                with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
                    self.validate(manifest)
        self.write(name, original)
        self.validate(manifest)

    def test_a_checked_shape_still_matches_its_census_exactly(self):
        # Only the shapes the census never saw are compared on the base cell: a checked shape that
        # drops a verified variant, or adds one nothing verified, is still refused.
        manifest = self.narrowed('lu', ['', 'api-inclusive'], [''])
        name = 'run0-small-1t.csv'
        original = self.rows(name)
        dropped = [r for r in original if not (r['n'] == '2' and r['note'] == 'api-inclusive'
                                               and r['row'] == 'candidate')]
        added = original + [original[0] | {'note': 'extra'}]
        for label, rows in (('dropped', dropped), ('added', added)):
            with self.subTest(label):
                self.write(name, rows)
                with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
                    self.validate(manifest)

    def test_a_narrowed_verify_is_not_published_as_a_full_census_match(self):
        narrowed = self.narrowed('mul', ['block', 'sequence'], ['block', 'sequence'])
        self.validate(narrowed)
        fixture = pathlib.Path(__file__).parent / 'fixture'
        shutil.copytree(fixture / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)
        manifest = yaml.safe_load(next((fixture / 'data/results').glob('*/*/*/run.yaml')).read_text())
        manifest.update({key: value for key, value in narrowed.items()
                         if key not in ('library', 'harness', 'threads')})
        manifest['timing_policy']['minimum_untimed_priming_ms'] = 3000
        suite = yaml.safe_load((fixture / 'benchmarks/suites/fixture-kernels.yaml').read_text())
        rows = report_run.read_rows([self.root / name for name in narrowed['result_files']])
        text = report_run.render(manifest, suite, rows, self.root)
        self.assertNotIn('Every timed cell matches', text)
        self.assertIn('Every verified cell matches a successful verification census', text)
        self.assertIn('Verification was narrowed (`verification.grid`): only the shapes n = 2 were verified',
                      text)
        self.assertIn('were timed and had to succeed', text)    # v2 evidence refuses a skipped one

    def test_an_unverified_cell_carries_the_same_notes_in_every_process_set(self):
        # Which notes an unverified cell carries is not guessed, but a variant timed in one process
        # set only has a single process median, which the report cannot summarise; it is refused at
        # validation instead of crashing the page at publish time.
        manifest = self.narrowed('lu', ['', 'api-inclusive'], [''])
        name = 'run1-small-1t.csv'
        rows = self.rows(name)
        extra = [r | {'note': 'api-inclusive'} for r in rows if r['n'] == '4']
        # keep the engine order of the n=4 case: each engine's variant row follows its plain row
        ordered = [x for r in rows for x in ([r] + [e for e in extra if e['row'] == r['row']]
                                              if r['n'] == '4' else [r])]
        self.write(name, ordered)
        with self.assertRaisesRegex(ValueError, 'another process set'):
            self.validate(manifest)
        # the same variant in every process set is accepted: test_an_unverified_shape_may_carry_separately_timed_variants

    def _omitted_unverified_fixture(self, regimes=('linalg-ohtaka',), omit='', skip_in=None):
        """A narrowed-verify v2 run matching colmat-benchmark#209 (full_piv_lu at 8192, lapack-* omitted).

        `regimes` are populations that differ only by regime; `omit` is the rule key suffix (e.g.
        `@linalg-ohtaka`); `skip_in` names the regimes whose lapack-mkl 8192 cell is recorded skipped
        (default: all of them).
        """
        skip_in = regimes if skip_in is None else skip_in
        engines = ['colmat', 'lapack-mkl']
        reason = 'vendor full_piv_lu (?getc2, unblocked) at 8192 is not run'
        manifest = {
            **{name: {'commit': 'abc', 'dirty': False}
               for name in ('library', 'harness', 'toolkit')},
            'binary': {'path': '/synthetic/not-executed', 'sha256': '0' * 64},
            'timing_policy': {'version': 2, 'statistic': 'median', 'repetitions': 2,
                              'row_rotation_step': 1},
            'run_spec': {'aa': 2, 'dtypes': ['f64'], 'order': ['f'], 'engines': engines,
                         'populations': [{'regime': regime, 'families': ['full_piv_lu'],
                                          'n': ['4096', '8192'], 'batch': [1]}
                                         for regime in regimes]},
            'threads': {'counts': [128]},
            'verification': {'grid': {'n': ['4096']}},
            'verification_files': [f'verify-{regime}-128t.csv' for regime in regimes],
            'result_files': [f'run{repeat}-{regime}-128t.csv'
                             for regime in regimes for repeat in range(2)],
            'harness_env': {'FBENCH_CELL_OMIT': f'full_piv_lu|8192|*|lapack-*{omit}={reason}'},
        }

        def row(regime, n, engine, **extra):
            return (dict(zip(timing_evidence.BASE,
                             (regime, 'full_piv_lu', 'f64', 'f', n, n, '', '1', engine, '128')))
                    | {'note': '', 'status': 'ok', 'samples_ms': '', 'total_ms': '',
                       'per_item_us': '', 'rayon_threads': '128', 'vendor_threads': '128'} | extra)

        for regime in regimes:
            self.write(f'verify-{regime}-128t.csv', [row(regime, '4096', e) for e in engines])
            for repeat in range(2):
                order = engines[repeat:] + engines[:repeat]
                timed = {'samples_ms': json.dumps([10 + repeat, 30 + repeat]),
                         'total_ms': str(20 + repeat), 'per_item_us': str((20 + repeat) * 1000)}
                rows = []
                for n in ('4096', '8192'):
                    for engine in order:
                        if n == '8192' and engine == 'lapack-mkl' and regime in skip_in:
                            rows.append(row(regime, n, engine, status='skipped',
                                            note=f"omitted by the suite's declaration: {reason}"))
                        else:
                            rows.append(row(regime, n, engine, **timed))
                self.write(f'run{repeat}-{regime}-128t.csv', rows)
        return manifest

    def test_a_declared_omission_skipped_row_passes_on_an_unverified_shape(self):
        # colmat-benchmark#209: a skipped row declared in harness_env passes v2 validation;
        # undeclared skips and missing numbers on ordinary rows still fail.
        manifest = self._omitted_unverified_fixture()
        self.validate(manifest)

        # Removing the declaration makes the exact same skipped row fail validation.
        undeclared = copy.deepcopy(manifest)
        undeclared['harness_env']['FBENCH_CELL_OMIT'] = None
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            self.validate(undeclared)

        # The declaration omits lapack-* only: skipping colmat at the same cell is still refused.
        name = 'run0-linalg-ohtaka-128t.csv'
        original = self.rows(name)
        wrong_engine = [r | ({'status': 'skipped', 'samples_ms': '', 'total_ms': '', 'per_item_us': '',
                              'note': "omitted by the suite's declaration: fake"}
                             if r['n'] == '8192' and r['row'] == 'colmat' else {}) for r in original]
        self.write(name, wrong_engine)
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            self.validate(manifest)

        # An ordinary ok row missing its numbers without being declared skipped still fails clearly.
        missing_samples = [r | ({'samples_ms': '', 'total_ms': '', 'per_item_us': ''}
                                if r['n'] == '8192' and r['row'] == 'colmat' else {}) for r in original]
        self.write(name, missing_samples)
        with self.assertRaisesRegex(ValueError, 'missing raw samples'):
            self.validate(manifest)

        # A declared-omitted row must stay skipped without timing samples, and cannot be absent.
        with_samples = [r | ({'samples_ms': '[1, 3]'}
                             if r['n'] == '8192' and r['row'] == 'lapack-mkl' else {}) for r in original]
        self.write(name, with_samples)
        with self.assertRaisesRegex(ValueError, 'skipped row carries timing samples'):
            self.validate(manifest)

        dropped = [r for r in original if not (r['n'] == '8192' and r['row'] == 'lapack-mkl')]
        self.write(name, dropped)
        with self.assertRaisesRegex(ValueError, 'declared omission'):
            self.validate(manifest)

        measured_instead = [r | ({'status': 'ok', 'samples_ms': '[10, 30]', 'total_ms': '20',
                                  'per_item_us': '20000'}
                                 if r['n'] == '8192' and r['row'] == 'lapack-mkl' else {}) for r in original]
        self.write(name, measured_instead)
        with self.assertRaisesRegex(ValueError, 'declared omission'):
            self.validate(manifest)

        self.write(name, original)
        self.validate(manifest)

    def test_a_declared_omission_skipped_row_passes_on_a_checked_shape(self):
        # Even when the omitted cell is in the verify census (carrying a different note or status),
        # a declared omission passes when every timing process set records it as skipped.
        manifest = copy.deepcopy(self.manifest)
        manifest['harness_env'] = {'FBENCH_CELL_OMIT': 'mul|2|*|vendor=omitted for timing'}
        omit_note = "omitted by the suite's declaration: omitted for timing"
        for name in manifest['result_files']:
            rows = []
            seen_vendor = False
            for r in self.rows(name):
                if r['row'] == 'vendor':
                    if not seen_vendor:
                        seen_vendor = True
                        rows.append(r | {'note': omit_note, 'status': 'skipped',
                                         'samples_ms': '', 'total_ms': '', 'per_item_us': ''})
                else:
                    rows.append(r)
            self.write(name, rows)
        self.validate(manifest)

        # Without the declaration, the census mismatch is still refused.
        undeclared = copy.deepcopy(manifest)
        undeclared.pop('harness_env')
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            self.validate(undeclared)

        # Inconsistent omission notes across process sets are refused.
        run1 = self.rows('run1-small-1t.csv')
        changed = [r | ({'note': 'different note'} if r['row'] == 'vendor' else {}) for r in run1]
        self.write('run1-small-1t.csv', changed)
        with self.assertRaisesRegex(ValueError, 'another process set'):
            self.validate(manifest)
        self.write('run1-small-1t.csv', run1)

        # When the verify census itself also recorded the omission as skipped, validation passes too.
        census = []
        seen_vendor = False
        for r in self.rows('verify-small-1t.csv'):
            if r['row'] == 'vendor':
                if not seen_vendor:
                    seen_vendor = True
                    census.append(r | {'note': omit_note, 'status': 'skipped'})
            else:
                census.append(r)
        self.write('verify-small-1t.csv', census)
        self.validate(manifest)

        # Rendering the v2 page for a run with a declared omission succeeds without crashing
        # and leaves the omitted engine cell blank (`-`).
        fixture = pathlib.Path(__file__).parent / 'fixture'
        shutil.copytree(fixture / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)
        source = next((fixture / 'data/results').glob('*/*/*/run.yaml'))
        page_manifest = yaml.safe_load(source.read_text())
        page_manifest.update({key: value for key, value in manifest.items()
                              if key not in ('library', 'harness', 'threads')})
        page_manifest['timing_policy']['minimum_untimed_priming_ms'] = 3000
        suite = yaml.safe_load((fixture / 'benchmarks/suites/fixture-kernels.yaml').read_text())
        rows = report_run.read_rows([self.root / name for name in manifest['result_files']])
        text = report_run.render(page_manifest, suite, rows, self.root)
        self.assertIn('FBENCH_CELL_OMIT=mul|2|*|vendor=omitted for timing', text)
        self.assertIn('`*` one row has no measurement here', text)

    def test_declared_omission_policy_matching_and_malformed_entries(self):
        manifest = {'harness_env': {
            'FBENCH_ORDER': 'f',
            'FBENCH_CELL_CAPS': '*|*|*=1500',
            'FBENCH_CELL_OMIT': (
                'full_piv_lu|8192|*|lapack-*=vendor too slow (n=8192); '
                'lu|8192x512|128=tall too slow; '
                'gemm|128x64x256|*=non-square gemm;'
            ),
            'OTHER_CELL_OMIT': None,
        }}
        rules = timing_evidence.declared_omissions(manifest)
        self.assertEqual(rules, [
            ('full_piv_lu', '8192', '*', 'lapack-*', 'vendor too slow (n=8192)'),
            ('lu', '8192x512', '128', '*', 'tall too slow'),
            ('gemm', '128x64x256', '*', '*', 'non-square gemm'),
        ])
        def base(fam, m, n, k, row, t):
            return ('r', fam, 'f64', 'f', m, n, k, '1', row, t)
        self.assertEqual(
            timing_evidence.omitted_reason(base('full_piv_lu', '8192', '8192', '', 'lapack-mkl', '128'), rules),
            'vendor too slow (n=8192)')
        self.assertIsNone(
            timing_evidence.omitted_reason(base('full_piv_lu', '8192', '8192', '', 'colmat', '128'), rules))
        self.assertEqual(
            timing_evidence.omitted_reason(base('lu', '8192', '512', '', 'colmat', '128'), rules),
            'tall too slow')
        self.assertIsNone(
            timing_evidence.omitted_reason(base('lu', '8192', '512', '', 'colmat', '64'), rules))
        self.assertEqual(
            timing_evidence.omitted_reason(base('gemm', '128', '256', '64', 'colmat', '1'), rules),
            'non-square gemm')
        for bad in ('lu|8192=why', 'lu|8192|*=', 'no-equals', 'lu|8192|*|a|b=why', 'lu||*=why'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, 'malformed declared omission'):
                    timing_evidence.declared_omissions({'harness_env': {'FBENCH_CELL_OMIT': bad}})

    def test_a_declared_omission_is_scoped_to_its_regime(self):
        # Two populations differing only by regime: the rule names one, and only that population's
        # skipped cell is an omission; the other is still refused as a census mismatch.
        regimes = ('linalg-ohtaka', 'linalg-other')
        manifest = self._omitted_unverified_fixture(regimes, omit='@linalg-ohtaka',
                                                    skip_in=('linalg-ohtaka',))
        self.validate(manifest)  # the other regime measured its cell: nothing declared, nothing skipped
        skipped_undeclared = self._omitted_unverified_fixture(regimes, omit='@linalg-ohtaka')
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            self.validate(skipped_undeclared)
        # Declared for the other regime instead: the first one is the undeclared skip.
        swapped = self._omitted_unverified_fixture(regimes, omit='@linalg-other')
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            self.validate(swapped)
        # Both named: both skips are declared.
        both = self._omitted_unverified_fixture(regimes, omit='@linalg-*')
        self.validate(both)

        base = ('linalg-other', 'full_piv_lu', 'f64', 'f', '8192', '8192', '', '1', 'lapack-mkl', '128')
        scoped = timing_evidence.declared_omissions(manifest)
        self.assertIsNone(timing_evidence.omitted_reason(base, scoped))
        self.assertIsNotNone(timing_evidence.omitted_reason(('linalg-ohtaka',) + base[1:], scoped))
        for bad in ('lu|8|*@=why', '@r|8|*=why'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, 'malformed declared omission'):
                    timing_evidence.declared_omissions({'harness_env': {'FBENCH_CELL_OMIT': bad}})

    def test_declared_omissions_refuse_a_non_string_value_under_any_key(self):
        for value in ({'lu|8|*': 'why'}, ['lu|8|*=why'], 3):
            with self.subTest(value=value):
                # an ordinary (e.g. mistyped) key: refused, and the message names the key
                with self.assertRaisesRegex(ValueError, 'FBENCH_CELL_OMITS'):
                    timing_evidence.declared_omissions({'harness_env': {'FBENCH_CELL_OMITS': value}})
                with self.assertRaisesRegex(ValueError, 'FBENCH_CELL_OMIT:'):
                    timing_evidence.declared_omissions({'harness_env': {'FBENCH_CELL_OMIT': value}})
        # an unset (None) or empty string value on any key is still a declaration of nothing
        self.assertEqual(timing_evidence.declared_omissions(
            {'harness_env': {'FBENCH_CELL_OMITS': None, 'FBENCH_CELL_OMIT': ''}}), [])

    def test_a_campaign_without_order_or_k_renders_a_declared_omission(self):
        """A CSV with neither `order` nor `k` (tlinalg-benchmark's csv_columns) is reportable.

        `timing_evidence.cell()` reads a cell's base with `.get`; `best_per_case` indexed the
        same columns directly, so a declared omission raised KeyError before a page was
        rendered (campaign-toolkit#176).
        """
        fixture = pathlib.Path(__file__).parent / 'fixture'
        shutil.copytree(fixture / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)
        rows = [
            {'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'm': '2', 'n': '2',
             'batch': '1', 'row': 'candidate', 'threads': '1', 'status': 'ok', 'note': '',
             'samples_ms': json.dumps([1, 3]), 'total_ms': '2', 'per_item_us': '2000',
             'pool_threads': '1', 'vendor_threads': '1', 'repeat': 'run0'},
            {'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'm': '4', 'n': '4',
             'batch': '1', 'row': 'vendor', 'threads': '1', 'status': 'skipped',
             'note': 'a 1-thread run does not measure the pool row', 'samples_ms': '',
             'total_ms': '', 'per_item_us': '', 'pool_threads': '1', 'vendor_threads': '1',
             'repeat': 'run0'},
        ]
        omissions = timing_evidence.declared_omissions(
            {'harness_env': {'FBENCH_CELL_OMIT':
                             '*|4|1|vendor=a 1-thread run does not measure the pool row'}})
        best, skipped, _, _ = report_run.best_per_case(rows, {'version': 2, 'repetitions': 2},
                                                       omissions)
        # the declared omission is dropped, not turned into a "not applicable" skip
        self.assertEqual(skipped, {})
        self.assertEqual([(key[0], int(key[-1])) for key in best], [('small', 1)])

    def _omitted_render_fixture(self, note=True):
        """The checked-shape fixture (vendor omitted at mul|2) with a note-carrying skipped row."""
        manifest = copy.deepcopy(self.manifest)
        manifest['harness_env'] = {'FBENCH_CELL_OMIT': 'mul|2|*|vendor=omitted for timing'}
        omit_note = "omitted by the suite's declaration: omitted for timing" if note else ''
        for name in manifest['result_files']:
            rows, seen_vendor = [], False
            for r in self.rows(name):
                if r['row'] != 'vendor':
                    rows.append(r)
                elif not seen_vendor:
                    seen_vendor = True
                    rows.append(r | {'note': omit_note, 'status': 'skipped',
                                     'samples_ms': '', 'total_ms': '', 'per_item_us': ''})
            self.write(name, rows)
        return manifest

    def test_a_note_carrying_omitted_row_does_not_split_a_rendered_case(self):
        manifest = self._omitted_render_fixture()
        fixture = pathlib.Path(__file__).parent / 'fixture'
        shutil.copytree(fixture / 'benchmarks', self.root / 'benchmarks')
        descriptor.set_root(self.root)
        source = next((fixture / 'data/results').glob('*/*/*/run.yaml'))
        page = yaml.safe_load(source.read_text())
        page.update({key: value for key, value in manifest.items()
                     if key not in ('library', 'harness', 'threads')})
        page['timing_policy']['minimum_untimed_priming_ms'] = 3000
        suite = yaml.safe_load((fixture / 'benchmarks/suites/fixture-kernels.yaml').read_text())
        rows = report_run.read_rows([self.root / n for n in manifest['result_files']])
        with_omitted = report_run.render(page, suite, rows, self.root)
        omissions = timing_evidence.declared_omissions(manifest)

        # (i) the omitted row's note adds no case: the keys equal those of the rows without it
        kept = [r for r in rows if r['status'] != 'skipped']
        best, skipped, _, _ = report_run.best_per_case(rows, manifest['timing_policy'], omissions)
        best_without, skipped_without, _, _ = report_run.best_per_case(kept, manifest['timing_policy'])
        self.assertEqual(sorted(best), sorted(best_without))
        self.assertEqual(skipped, {})  # a declared omission is not a "not applicable" skip either
        self.assertEqual(skipped_without, {})
        # ... where the same skipped row, undeclared, is a skip entry of the page
        self.assertEqual(report_run.best_per_case(rows, manifest['timing_policy'])[1],
                         {('small', 1): {'mul/2x2'}})
        table_cases = [line for line in with_omitted.splitlines() if line.startswith('| `mul/')]
        self.assertEqual(len(table_cases), len(best_without))
        self.assertNotIn('Not applicable to these shapes', with_omitted)

        # (ii) the same fixture without the note is refused, and validation refuses it before a page
        bare = self._omitted_render_fixture(note=False)
        with self.assertRaisesRegex(ValueError, 'does not carry the declared reason'):
            self.validate(bare)
        # (iii) with the note it is accepted
        self.validate(self._omitted_render_fixture(note=True))

    def _job_3246579_checked_omission_fixture(self):
        """A checked-census v2 run matching colmat-benchmark#209 / ohtaka job 3246579.

        The verify census contains the omitted `full_piv_lu` 8192 `lapack-mkl` base cell under its
        verify-side note (distinct from the timing CSV's omission note), while non-omitted cells
        keep their multi-variant notes (`api-inclusive` and `''`) checked by 11-tuple identity.
        """
        engines = ['colmat', 'lapack-mkl']
        reason = (
            'vendor full_piv_lu (?getc2, unblocked) at 8192 is not run: '
            'extrapolated, not measured, from a 2048 cell on 16T that exceeded '
            '3600 s (#189) with cost scaling as n^3, so it would not fit a '
            '30-minute allocation, see #190'
        )
        manifest = {
            **{name: {'commit': 'abc', 'dirty': False}
               for name in ('library', 'harness', 'toolkit')},
            'binary': {'path': '/synthetic/not-executed', 'sha256': '0' * 64},
            'timing_policy': {'version': 2, 'statistic': 'median', 'repetitions': 2,
                              'row_rotation_step': 1},
            'run_spec': {'aa': 2, 'dtypes': ['f64'], 'order': ['f'], 'engines': engines,
                         'populations': [{'regime': 'linalg-ohtaka', 'families': ['full_piv_lu'],
                                          'n': ['4096', '8192'], 'batch': [1]}]},
            'threads': {'counts': [128]},
            'verification_files': ['verify-linalg-ohtaka-128t.csv'],
            'result_files': [f'run{repeat}-linalg-ohtaka-128t.csv' for repeat in range(2)],
            'harness_env': {'FBENCH_CELL_OMIT': f'full_piv_lu|8192|*|lapack-*={reason}'},
        }

        def row(n, engine, note='', **extra):
            return (dict(zip(timing_evidence.BASE,
                             ('linalg-ohtaka', 'full_piv_lu', 'f64', 'f', n, n, '', '1', engine, '128')))
                    | {'note': note, 'status': 'ok', 'samples_ms': '', 'total_ms': '',
                       'per_item_us': '', 'rayon_threads': '128', 'vendor_threads': '128'} | extra)

        census = []
        for n in ('4096', '8192'):
            census.append(row(n, 'colmat', 'api-inclusive'))
            census.append(row(n, 'colmat', ''))
            # Keep a verify-side note on the omitted base cell that differs from the timing skip note.
            census.append(row(n, 'lapack-mkl', 'verify-census' if n == '8192' else ''))
        self.write('verify-linalg-ohtaka-128t.csv', census)

        for repeat, name in enumerate(manifest['result_files']):
            order = engines[repeat:] + engines[:repeat]
            timed = {'samples_ms': json.dumps([10 + repeat, 30 + repeat]),
                     'total_ms': str(20 + repeat), 'per_item_us': str((20 + repeat) * 1000)}
            rows = []
            for n in ('4096', '8192'):
                for engine in order:
                    if engine == 'colmat':
                        rows.append(row(n, 'colmat', 'api-inclusive', **timed))
                        rows.append(row(n, 'colmat', '', **timed))
                    elif n == '8192':
                        rows.append(row(n, 'lapack-mkl',
                                        f"omitted by the suite's declaration: {reason}",
                                        status='skipped'))
                    else:
                        rows.append(row(n, 'lapack-mkl', '', **timed))
            self.write(name, rows)
        return manifest, reason

    def test_job_3246579_declared_omission_accepts_skipped_row_with_different_census_note(self):
        manifest, _ = self._job_3246579_checked_omission_fixture()
        timing_evidence.validate(manifest, self.root)

    def test_job_3246579_undeclared_skipped_row_is_rejected(self):
        manifest, _ = self._job_3246579_checked_omission_fixture()
        # Removing the declaration turns the skipped lapack-mkl 8192 row into an undeclared skip.
        undeclared = copy.deepcopy(manifest)
        undeclared['harness_env'].pop('FBENCH_CELL_OMIT')
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            timing_evidence.validate(undeclared, self.root)

        # Keeping the declaration for lapack-* only, skipping colmat at 8192 is still rejected.
        name = 'run0-linalg-ohtaka-128t.csv'
        rows = [
            (r | {'status': 'skipped', 'samples_ms': '', 'total_ms': '', 'per_item_us': '',
                  'note': "omitted by the suite's declaration: undeclared engine"}
             if r['n'] == '8192' and r['row'] == 'colmat' and r['note'] == '' else r)
            for r in self.rows(name)
        ]
        self.write(name, rows)
        with self.assertRaisesRegex(ValueError, 'missing, unexpected or status-changed'):
            timing_evidence.validate(manifest, self.root)

    def test_job_3246579_declared_omission_measured_ok_is_rejected(self):
        manifest, _ = self._job_3246579_checked_omission_fixture()
        name = 'run0-linalg-ohtaka-128t.csv'
        rows = [
            (r | {'status': 'ok', 'note': 'verify-census', 'samples_ms': '[10, 30]',
                  'total_ms': '20', 'per_item_us': '20000'}
             if r['n'] == '8192' and r['row'] == 'lapack-mkl' else r)
            for r in self.rows(name)
        ]
        self.write(name, rows)
        with self.assertRaisesRegex(ValueError, 'declared omission cell missing or not skipped'):
            timing_evidence.validate(manifest, self.root)

    def test_job_3246579_declared_omission_without_declared_reason_is_rejected(self):
        manifest, _ = self._job_3246579_checked_omission_fixture()
        for bad_note in ('', "omitted by the suite's declaration: wrong reason"):
            with self.subTest(note=bad_note):
                for name in manifest['result_files']:
                    rows = [
                        (r | {'note': bad_note}
                         if r['n'] == '8192' and r['row'] == 'lapack-mkl' else r)
                        for r in self.rows(name)
                    ]
                    self.write(name, rows)
                with self.assertRaisesRegex(ValueError, 'does not carry the declared reason'):
                    timing_evidence.validate(manifest, self.root)
