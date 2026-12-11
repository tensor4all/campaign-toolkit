"""Where a page puts what it has (#137): summary, charts, tables, then the conditions.

`colmat-benchmark#115`: a reader came to a page for a number and met ten lines of provenance first.
The order and the grouping changed; every number, and the Markdown as the source of truth, did not.
"""
import copy
import pathlib
import shutil
import sys
import tempfile
import unittest

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import campaign, descriptor, report_run, site  # noqa: E402

FIXTURE = TOOLKIT / 'tests/fixture'
SUITE_REL = 'benchmarks/suites/fixture-kernels.yaml'
RUN_A_REL = 'data/results/fixture-cpu/fixture-kernels/20260101T000000Z'


def _section(text, heading):
    """The lines under `heading`, up to the next `## ` heading."""
    rest = text[text.index(heading) + len(heading):]
    end = rest.find('\n## ')
    return rest if end < 0 else rest[:end]


class PageOrderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name) / 'campaign'
        shutil.copytree(FIXTURE, self.root)
        descriptor.set_root(self.root)
        self.run = self.root / RUN_A_REL
        self.manifest = campaign.load(self.run / 'run.yaml')
        self.suite = campaign.load(self.root / SUITE_REL)
        self.rows = report_run.read_rows([self.run / f for f in self.manifest['result_files']])
        self.text = report_run.render(self.manifest, self.suite, self.rows, self.run)

    def multi_thread(self):
        """The fixture run as if it had measured two budgets: 1T and 4T.

        The fixture declares one budget, and the layout this page has to get right is the one with
        several; the rows are copied rather than invented, so the numbers stay the fixture's own.
        """
        manifest = copy.deepcopy(self.manifest)
        manifest['threads']['counts'] = [1, 4]
        manifest['threads']['cpu_sets'] = {'1': '0', '4': '0-3'}
        rows = list(self.rows) + [dict(row, threads='4') for row in self.rows]
        return report_run.render(manifest, self.suite, rows, self.run)

    def test_the_page_opens_with_the_summary_then_the_charts_then_the_results(self):
        summary = self.text.index('## Summary')
        charts = self.text.index('## Charts')
        results = self.text.index('## Results')
        conditions = self.text.index('## Measurement conditions and provenance')
        self.assertLess(summary, charts)
        self.assertLess(charts, results)
        self.assertLess(results, conditions)
        # Nothing before the results is a number: the summary describes the run, and the first
        # table is the first place a reader meets a measurement.
        self.assertNotIn('|', self.text[:results])
        self.assertNotIn('±', self.text[:results])
        # The page ends in the folded provenance rather than opening with it.
        self.assertTrue(self.text.rstrip().endswith('</details>'))
        self.assertGreater(self.text.index('<details'), results)

    def test_the_summary_carries_the_five_facts_and_the_provisional_badge(self):
        block = _section(self.text, '## Summary')
        bullets = [line for line in block.splitlines() if line.startswith('- ')]
        self.assertEqual(len(bullets), 5, block)
        for fact in ('hardware:', 'timestamp:', 'fixture-rs commit:', 'vendor arm:', 'host role:'):
            self.assertTrue(any(fact in line for line in bullets), fact)
        self.assertIn('**provisional**', block)
        # The hardware, not the provenance: the toolkit commit and the binary hash are folded.
        self.assertNotIn('SHA-256', block)

    def test_the_conditions_are_folded_at_the_end_with_every_line_still_on_the_page(self):
        folded = self.text[self.text.index('## Measurement conditions and provenance'):]
        for line in ('- harness commit:', '- timing policy:', '- guards:', '- command:',
                     '- raw data:', '- CPU:', '- hostname:', '- L3 domains:', '- CPU allocation:',
                     '- fixdeps provider:'):
            self.assertIn(line, folded)
        # The headline facts are printed once, in the summary, and not again in the fold.
        self.assertNotIn('- hardware:', folded)
        self.assertNotIn('- timestamp:', folded)
        self.assertIn('- timestamp:', _section(self.text, '## Summary'))

    def test_the_shared_prose_is_linked_instead_of_repeated_on_every_page(self):
        self.assertIn(f'`{SUITE_REL}`', self.text)
        self.assertIn('[measurement scope](', self.text)
        # The workload's description and its blind spots are declared once, in that file: a page
        # that quoted them would be a second copy that drifts.
        self.assertNotIn(self.suite['workloads']['description'], self.text)
        for spot in self.suite['workloads'].get('known_blind_spots') or []:
            self.assertNotIn(spot, self.text)

    def test_one_table_per_family_regime_dtype_and_order_with_the_budgets_as_columns(self):
        text = self.multi_thread()
        heads = [line for line in text.splitlines() if line.startswith('| case |')]
        # One table per (family, regime, dtype, order): the fixture's two families in one regime.
        self.assertEqual(len(heads), 2, heads)
        for head in heads:
            self.assertIn('algo-lane 1T', head)
            self.assertIn('algo-lane 4T', head)
        shapes = [line for line in text.splitlines() if line.startswith('| `mul/')]
        # One row per case, both budgets on it, instead of the case appearing once per budget.
        self.assertEqual(len(shapes), 2, shapes)
        self.assertIn('0.4000', shapes[0])       # the 1T value
        self.assertIn('0.4000', shapes[0].split('| 0.8000')[0])
        self.assertEqual(text.count('### mul, small'), 1)
        # The CPU set each budget ran on is part of the table's own conditions.
        self.assertIn('Threads: `1T` (CPU 0', text)
        self.assertIn('`4T` (CPU 0-3', text)

    def test_a_campaign_that_declares_charts_links_its_chart_page(self):
        path = self.root / 'benchmarks/campaign.yaml'
        data = yaml.safe_load(path.read_text())
        data['figures']['throughput'] = {'config': 'benchmarks/throughput.yaml',
                                         'runs': [{'suite': 'fixture-kernels'}]}
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)
        text = report_run.render(self.manifest, self.suite, self.rows, self.run)
        # The page is published at `result/<profile>/<suite>/<name>.md`; the chart page the site
        # builds is `result/index.html`, two levels up from there.
        self.assertIn('[`index.html`](../../index.html)', text)
        self.assertNotIn('declares no throughput charts', text)

    def test_a_narrowed_verification_is_stated_above_the_tables(self):
        """#137 moved prose down the page, and this line has to stay where it was: out of a fold."""
        manifest = copy.deepcopy(self.manifest)
        manifest['verification'] = {'grid': {'n': [4]}}
        text = report_run.render(manifest, self.suite, self.rows, self.run)
        note = text.index('Verification was narrowed')
        self.assertLess(note, text.index('<details'))
        self.assertLess(note, text.index('| case |'))
        self.assertGreater(note, text.index('## Results'))

    def test_the_fold_holds_the_tables_and_the_legend_sits_beside_the_first_one(self):
        results = _section(self.text, '## Results')
        legend, first = results.split('<details', 1)
        self.assertIn('[measurement scope](', legend)
        self.assertIn('A thread budget is a column', legend)
        # The method paragraph is one fold away, under the legend and above the tables; the tables
        # themselves are the folds that are open.
        self.assertIn('<summary>How these numbers were verified', first)
        tables = results[results.index('<details open markdown="1">'):]
        self.assertTrue(tables.startswith('<details open markdown="1">'))
        self.assertIn('<summary><code>mul</code>: f64</summary>', tables)
        self.assertNotIn('How these numbers were verified', tables)
        # The verify note's "every row below" now has the tables below it again.
        self.assertLess(results.index('Every row below passed'), len(results))

    def test_the_folded_page_is_rendered_as_html_not_left_as_markdown(self):
        page = self.root / 'result' / 'fixture-cpu' / 'fixture-kernels' / f'{self.manifest["suite_id"]}.md'
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(self.text)
        rendered = site.render_page(page, page.parent, self.root, '', 'HEAD', 'fixture').read_text()
        self.assertIn('<details open="open">', rendered)
        # The table inside the fold is a table, and the folded bullets are a list: `md_in_html`
        # renders them, the page does not leak a pipe table into the HTML.
        self.assertIn('<table>', rendered)
        self.assertIn('<li>command: <code>', rendered)
        self.assertNotIn('markdown="1"', rendered)


if __name__ == '__main__':
    unittest.main()
