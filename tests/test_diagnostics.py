"""The cross-implementation diagnostic (#29): two fake arms, one permutation."""
import csv
import pathlib
import sys
import tempfile
import unittest

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import diagnostics  # noqa: E402

ARM_A = [1.0, -2.5, 3.25, 4.0, 0.5, -6.0, 7.75, 8.0]
ARM_B = [ARM_A[i] for i in (1, 0, 2, 3, 4, 5, 7, 6)]     # same entries, two swapped pairs


class DiagnosticsTest(unittest.TestCase):
    def test_weights_are_pinned(self):
        # Fixed values, so another language can check its implementation against them.
        self.assertEqual(diagnostics.splitmix64(0), 0xE220A8397B1DCDAF)
        self.assertEqual(diagnostics.weight(0), (0xE220A8397B1DCDAF >> 11) * 2.0 ** -53)
        self.assertTrue(all(0.0 <= diagnostics.weight(i) < 1.0 for i in range(1000)))

    def test_a_permutation_passes_sum_and_sum_sq_and_fails_weighted(self):
        a, b = diagnostics.diagnostics(ARM_A), diagnostics.diagnostics(ARM_B)
        self.assertEqual(diagnostics.compare(a, b), ['weighted'])
        self.assertEqual(diagnostics.compare(a, diagnostics.diagnostics(ARM_A)), [])

    def test_scale_and_nan_are_caught_and_the_tolerance_is_relative(self):
        a = diagnostics.diagnostics(ARM_A)
        self.assertEqual(diagnostics.compare(a, diagnostics.diagnostics([2 * x for x in ARM_A])),
                         ['sum', 'sum_sq', 'max_abs', 'weighted'])
        self.assertEqual(diagnostics.compare(a, diagnostics.diagnostics(ARM_A[:-1] + [float('nan')])),
                         list(diagnostics.DIAGNOSTICS))
        self.assertTrue(diagnostics.agree(1e12, 1e12 * (1 + 1e-10)))
        self.assertFalse(diagnostics.agree(1e12, 1e12 * (1 + 1e-8)))
        self.assertTrue(diagnostics.agree(0.0, 5e-10))            # the 1 in the denominator

    def test_full_comparison_names_the_first_differing_index(self):
        self.assertIsNone(diagnostics.compare_full(ARM_A, list(ARM_A)))
        self.assertEqual(diagnostics.compare_full(ARM_A, ARM_B), 0)
        self.assertEqual(diagnostics.compare_full(ARM_A, ARM_A[:3]), 3)
        self.assertEqual(diagnostics.compare_full(ARM_A[:3], ARM_A), 3)
        self.assertEqual(diagnostics.compare_full(ARM_A, ARM_B[:3]), 0)   # earlier index wins

    def test_full_comparison_never_lets_a_nan_agree(self):
        nan = float('nan')
        with_nan = ARM_A[:4] + [nan] + ARM_A[5:]
        self.assertEqual(diagnostics.compare_full(ARM_A, with_nan), 4)
        self.assertEqual(diagnostics.compare_full(with_nan, ARM_A), 4)
        self.assertEqual(diagnostics.compare_full(with_nan, list(with_nan)), 4)
        self.assertIsNone(diagnostics.compare_full([0.0, 1.0], [-0.0, 1.0 + 1e-9]))

    CELL = ('small', 'mul', 'f64', 'c', '2', '2', '', '1', '1')

    @staticmethod
    def write(path, rows):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def row(values, status='ok', n='2', **override):
        row = {'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'order': 'c', 'm': '2',
               'n': n, 'k': '', 'batch': '1', 'threads': '1', 'row': 'rust', 'status': status,
               **{k: repr(v) for k, v in diagnostics.diagnostics(values).items()}}
        row.update(override)
        return row

    def test_csvs_are_compared_by_cell_and_name_the_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            self.write(tmp / 'a.csv', [self.row(ARM_A)])
            self.write(tmp / 'same.csv', [self.row(ARM_A)])
            self.write(tmp / 'perm.csv', [self.row(ARM_B)])
            self.write(tmp / 'skip.csv', [self.row(ARM_A, status='skipped')])
            cell = self.CELL
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'same.csv'), [])
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'perm.csv'),
                             [(cell, 'weighted')])
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'skip.csv'),
                             [(cell, 'status')])

    def test_a_cell_in_one_file_only_is_a_status_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            self.write(tmp / 'a.csv', [self.row(ARM_A), self.row(ARM_A, n='4')])
            self.write(tmp / 'b.csv', [self.row(ARM_A)])
            other = self.CELL[:5] + ('4',) + self.CELL[6:]
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'b.csv'),
                             [(other, 'status')])
            self.assertEqual(diagnostics.compare_csvs(tmp / 'b.csv', tmp / 'a.csv'),
                             [(other, 'status')])

    def test_a_malformed_cell_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            self.write(tmp / 'a.csv', [self.row(ARM_A)])
            self.write(tmp / 'blank.csv', [self.row(ARM_A, sum='')])
            self.write(tmp / 'text.csv', [self.row(ARM_A, max_abs='n/a')])
            no_column = self.row(ARM_B)
            del no_column['sum_sq']
            self.write(tmp / 'no-column.csv', [no_column])
            cell = self.CELL
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'blank.csv'),
                             [(cell, 'malformed:sum')])
            self.assertEqual(diagnostics.compare_csvs(tmp / 'text.csv', tmp / 'a.csv'),
                             [(cell, 'malformed:max_abs')])
            # the missing column is named, and the permutation still shows on `weighted`
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'no-column.csv'),
                             [(cell, 'malformed:sum_sq'), (cell, 'weighted')])
        # `compare` itself does not raise on such a row either: the value agrees with nothing
        good = diagnostics.diagnostics(ARM_A)
        self.assertEqual(diagnostics.compare(good, {**good, 'sum': ''}), ['sum'])
        self.assertEqual(diagnostics.compare(good, {k: v for k, v in good.items() if k != 'sum'}),
                         ['sum'])
        self.assertEqual(diagnostics.malformed(good, {**good, 'weighted': 'x'}), ['weighted'])

    def test_a_missing_key_column_or_a_repeated_cell_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            self.write(tmp / 'a.csv', [self.row(ARM_A), self.row(ARM_A, n='4')])
            no_order = [self.row(ARM_A), self.row(ARM_B, n='4')]
            for r in no_order:
                del r['order']
            self.write(tmp / 'no-order.csv', no_order)
            with self.assertRaisesRegex(ValueError, 'no key column order'):
                diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'no-order.csv')
            with self.assertRaisesRegex(ValueError, 'no key column order'):
                diagnostics.compare_csvs(tmp / 'no-order.csv', tmp / 'a.csv')
            # two implementations in one arm's file: the default key cannot tell them apart
            self.write(tmp / 'two-rows.csv', [self.row(ARM_A), self.row(ARM_B, row='other')])
            with self.assertRaisesRegex(ValueError, 'a second row for cell'):
                diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'two-rows.csv')
            # a key the arms do share is accepted
            key = tuple(k for k in diagnostics.KEY if k != 'order')
            cell = self.CELL[:3] + self.CELL[4:5] + ('4',) + self.CELL[6:]
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'no-order.csv',
                                                      key=key), [(cell, 'weighted')])

if __name__ == '__main__':
    unittest.main()
