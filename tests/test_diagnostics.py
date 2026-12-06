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

    def test_csvs_are_compared_by_cell_and_name_the_value(self):
        def write(path, values, status='ok'):
            row = {'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'order': 'c', 'm': '2',
                   'n': '2', 'k': '', 'batch': '1', 'threads': '1', 'row': path.stem,
                   'status': status, **{k: repr(v) for k, v in diagnostics.diagnostics(values).items()}}
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            write(tmp / 'a.csv', ARM_A)
            write(tmp / 'same.csv', ARM_A)
            write(tmp / 'perm.csv', ARM_B)
            write(tmp / 'skip.csv', ARM_A, status='skipped')
            cell = ('small', 'mul', 'f64', 'c', '2', '2', '', '1', '1')
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'same.csv'), [])
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'perm.csv'),
                             [(cell, 'weighted')])
            self.assertEqual(diagnostics.compare_csvs(tmp / 'a.csv', tmp / 'skip.csv'),
                             [(cell, 'status')])


if __name__ == '__main__':
    unittest.main()
