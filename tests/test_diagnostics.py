"""The cross-implementation diagnostic (#29): two fake arms, one permutation."""
import contextlib
import copy
import csv
import hashlib
import io
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import (  # noqa: E402
    campaign, check_generated, declarations, descriptor, diagnostics, frequency,
    publish_report, record_run, report_run, validate_run,
)

FIXTURE = TOOLKIT / "tests/fixture"
SUITE_REL = "benchmarks/suites/fixture-kernels.yaml"
RUN_A_REL = "data/results/fixture-cpu/fixture-kernels/20260101T000000Z"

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

    def test_tensor_round_trip_and_malformed_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            for suffix in ('.f64', '.json'):
                p = tmp / f'out{suffix}'
                diagnostics.write_tensor(p, ARM_A)
                self.assertEqual(diagnostics.read_tensor(p), ARM_A)
            txt = tmp / 'out.txt'
            txt.write_text(' '.join(repr(x) for x in ARM_A))
            self.assertEqual(diagnostics.read_tensor(txt), ARM_A)
            bad = tmp / 'trunc.f64'
            bad.write_bytes(b'\x00\x01\x02')
            with self.assertRaisesRegex(ValueError, 'multiple of 8'):
                diagnostics.read_tensor(bad)
            bad_json = tmp / 'bad.json'
            bad_json.write_text('[1.0, true]')
            with self.assertRaisesRegex(ValueError, 'JSON list of numbers'):
                diagnostics.read_tensor(bad_json)

    def test_characterize_row_major_sequence_order_on_write_read_and_compare(self):
        # Characterization test: write_tensor/read_tensor preserve flat sequence order verbatim
        # (they do not enforce 2D layout on write), and a column-major vs row-major mismatch is
        # caught by `weighted` and by `compare_full` at row-major index 1 (2.0 vs 4.0) for the
        # fixed 2x3 matrix [[1, 2, 3], [4, 5, 6]], while sum, sum_sq, and max_abs still match.
        row_major = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        col_major = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            f64_path = tmp / 'mat.f64'
            json_path = tmp / 'mat.json'
            diagnostics.write_tensor(f64_path, row_major)
            diagnostics.write_tensor(json_path, row_major)
            self.assertEqual(f64_path.read_bytes(), struct.pack('<6d', *row_major))
            self.assertNotEqual(f64_path.read_bytes(), struct.pack('<6d', *col_major))
            self.assertEqual(json.loads(json_path.read_text()), row_major)
            self.assertEqual(diagnostics.read_tensor(f64_path), row_major)
            self.assertEqual(diagnostics.diagnostics(diagnostics.read_tensor(f64_path)),
                             diagnostics.diagnostics(row_major))
            self.assertEqual(diagnostics.compare(diagnostics.diagnostics(row_major),
                                                 diagnostics.diagnostics(col_major)),
                             ['weighted'])
            self.assertEqual(diagnostics.compare_full(row_major, col_major), 1)

            # Both arms dumping row-major (even for an order='f' cell) agree on full comparison.
            dir_a, dir_b = tmp / 'arm_a', tmp / 'arm_b'
            dir_a.mkdir()
            dir_b.mkdir()
            diagnostics.write_tensor(dir_a / 'out.f64', row_major)
            diagnostics.write_tensor(dir_b / 'out.f64', row_major)
            self.write(dir_a / 'verify-small-1t.csv',
                       [self.row(row_major, m='2', n='3', order='f', tensor_file='out.f64')])
            self.write(dir_b / 'verify-small-1t.csv',
                       [self.row(row_major, m='2', n='3', order='f', row='ref', tensor_file='out.f64')])
            rec = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=16)
            self.assertIs(rec['ok'], True)
            self.assertEqual(rec['cells'][0]['elements'], 6)
            self.assertEqual(rec['cells'][0]['comparison'], 'full')
            self.assertEqual(rec['cells'][0]['problems'], [])

            # If arm B writes its tensor dump in column-major order (even with matching scalars),
            # full-tensor comparison catches the layout mismatch at row-major index 1.
            diagnostics.write_tensor(dir_b / 'out.f64', col_major)
            rec = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=16)
            self.assertIs(rec['ok'], False)
            self.assertEqual(rec['cells'][0]['problems'], ['full_tensor:index=1'])

            # If arm B computes both scalars and dump in column-major order, both weighted and
            # full_tensor:index=1 fire (while sum, sum_sq, max_abs still match).
            self.write(dir_b / 'verify-small-1t.csv',
                       [self.row(col_major, m='2', n='3', order='f', row='ref', tensor_file='out.f64')])
            rec = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=16)
            self.assertIs(rec['ok'], False)
            self.assertEqual(rec['cells'][0]['problems'], ['weighted', 'full_tensor:index=1'])

    def test_identical_arm_sources_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a = tmp / 'arm_a'
            dir_a.mkdir()
            csv_a = dir_a / 'verify-small-1t.csv'
            self.write(csv_a, [self.row(ARM_A)])

            # compare_csvs refuses comparing a file against itself or a symlink to it.
            sym_csv = tmp / 'link.csv'
            sym_csv.symlink_to(csv_a)
            with self.assertRaisesRegex(ValueError, 'resolve to the same file'):
                diagnostics.compare_csvs(csv_a, csv_a)
            with self.assertRaisesRegex(ValueError, 'resolve to the same file'):
                diagnostics.compare_csvs(csv_a, sym_csv)

            # compare_arms refuses identical dirs, symlinked dirs, hardlinked CSVs, and 3-arm overlap.
            with self.assertRaisesRegex(ValueError, 'resolve to the same verify CSV'):
                diagnostics.compare_arms({'algo': dir_a, 'ref': dir_a})

            sym_dir = tmp / 'arm_link'
            sym_dir.symlink_to(dir_a)
            with self.assertRaisesRegex(ValueError, 'resolve to the same verify CSV'):
                diagnostics.compare_arms({'algo': dir_a, 'ref': sym_dir})

            hard_dir = tmp / 'arm_hard'
            hard_dir.mkdir()
            os.link(csv_a, hard_dir / 'verify-small-1t.csv')
            with self.assertRaisesRegex(ValueError, 'resolve to the same verify CSV'):
                diagnostics.compare_arms({'algo': dir_a, 'ref': hard_dir})

            dir_b = tmp / 'arm_b'
            dir_b.mkdir()
            self.write(dir_b / 'verify-small-1t.csv', [self.row(ARM_A, row='ref_a')])
            with self.assertRaisesRegex(ValueError, 'resolve to the same verify CSV'):
                diagnostics.compare_arms({'algo': dir_a, 'ref_a': dir_b, 'ref_b': dir_b})

            # Distinct CSVs whose tensor_file resolves to the same tensor dump are also refused.
            sub_dir = dir_a / 'nested'
            sub_dir.mkdir()
            diagnostics.write_tensor(sub_dir / 'out.f64', ARM_A[:4])
            self.write(dir_a / 'verify-small-1t.csv',
                       [self.row(ARM_A[:4], tensor_file='nested/out.f64')])
            self.write(sub_dir / 'verify-small-1t.csv',
                       [self.row(ARM_A[:4], row='ref', tensor_file='out.f64')])
            with self.assertRaisesRegex(ValueError, 'resolve to the same tensor dump'):
                diagnostics.compare_arms({'algo': dir_a, 'ref': sub_dir}, full_tensor_below=16)

    def test_unknown_element_count_records_full_tensor_unknown_size_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a, dir_b = tmp / 'arm_a', tmp / 'arm_b'
            dir_a.mkdir()
            dir_b.mkdir()
            self.write(dir_a / 'verify-small-1t.csv', [self.row(ARM_A, m='', n='')])
            self.write(dir_b / 'verify-small-1t.csv', [self.row(ARM_A, m='', n='', row='ref')])

            # Under full_tensor_below > 0, undeterminable size must fail, never silently downgrade.
            rec = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=32)
            self.assertIs(rec['ok'], False)
            self.assertEqual(rec['status'], 'failed')
            cell = rec['cells'][0]
            self.assertIsNone(cell['elements'])
            self.assertEqual(cell['comparison'], 'scalars')
            self.assertIs(cell['agreed'], False)
            self.assertEqual(cell['problems'], ['full_tensor:unknown_size'])

            # With full_tensor_below == 0, unknown size is not a full-tensor problem.
            rec_off = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=0)
            self.assertIs(rec_off['ok'], True)
            self.assertEqual(rec_off['cells'][0]['problems'], [])

    def test_output_elements_escape_hatch_passes_full_tensor_and_scalars_gates(self):
        # #129(c): when m and n are blank, an explicit output_elements column supplies the size so
        # full_tensor_below > 0 runs the full-tensor gate (below threshold) or scalars (at/above)
        # instead of failing with full_tensor:unknown_size.
        vals16 = [float(i + 1) * 0.5 for i in range(16)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a, dir_b = tmp / 'arm_a', tmp / 'arm_b'
            dir_a.mkdir()
            dir_b.mkdir()
            diagnostics.write_tensor(dir_a / 'out.f64', vals16)
            diagnostics.write_tensor(dir_b / 'out.f64', vals16)
            self.write(dir_a / 'verify-small-1t.csv', [self.row(
                vals16, m='', n='', output_elements='16', tensor_file='out.f64')])
            self.write(dir_b / 'verify-small-1t.csv', [self.row(
                vals16, m='', n='', row='ref', output_elements='16', tensor_file='out.f64')])
            rec = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=32)
            self.assertIs(rec['ok'], True)
            self.assertEqual(rec['status'], 'clean')
            cell = rec['cells'][0]
            self.assertEqual(cell['elements'], 16)
            self.assertEqual(cell['comparison'], 'full')
            self.assertIs(cell['agreed'], True)
            self.assertEqual(cell['problems'], [])

            # At or above threshold, explicit output_elements passes under scalars without a dump.
            self.write(dir_a / 'verify-small-1t.csv', [self.row(
                vals16, m='', n='', output_elements='64', tensor_file='')])
            self.write(dir_b / 'verify-small-1t.csv', [self.row(
                vals16, m='', n='', row='ref', output_elements='64', tensor_file='')])
            rec_scalars = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=32)
            self.assertIs(rec_scalars['ok'], True)
            self.assertEqual(rec_scalars['cells'][0]['elements'], 64)
            self.assertEqual(rec_scalars['cells'][0]['comparison'], 'scalars')
            self.assertEqual(rec_scalars['cells'][0]['problems'], [])

            # Explicit output_elements also catches a tensor dump of the wrong length.
            diagnostics.write_tensor(dir_a / 'out.f64', vals16[:8])
            diagnostics.write_tensor(dir_b / 'out.f64', vals16[:8])
            self.write(dir_a / 'verify-small-1t.csv', [self.row(
                vals16[:8], m='', n='', output_elements='16', tensor_file='out.f64')])
            self.write(dir_b / 'verify-small-1t.csv', [self.row(
                vals16[:8], m='', n='', row='ref', output_elements='16', tensor_file='out.f64')])
            rec_len = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, full_tensor_below=32)
            self.assertIs(rec_len['ok'], False)
            self.assertEqual(rec_len['cells'][0]['problems'], ['full_tensor:length'])

    def test_a_shared_tensor_dump_is_refused_only_on_the_full_tensor_path(self):
        # #132 note 1: the docs and `compare_arms`' docstring say where the dump identity check
        # runs. Both arms naming one dump passes under `scalars` (no dump is read), and the same
        # pair is refused once `full_tensor_below` puts the cell on the full-tensor path.
        # This also passes on the parent commit: it pins the boundary as characterized, it is not a
        # regression test for a behaviour change.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a = tmp / 'arm_a'
            dir_a.mkdir()
            nested = dir_a / 'nested'
            nested.mkdir()
            diagnostics.write_tensor(nested / 'out.f64', ARM_A)     # one dump, two arms
            self.write(dir_a / 'verify-small-1t.csv',
                       [self.row(ARM_A, tensor_file='nested/out.f64')])
            self.write(nested / 'verify-small-1t.csv',
                       [self.row(ARM_A, row='ref', tensor_file='out.f64')])
            rec = diagnostics.compare_arms({'algo': dir_a, 'ref': nested}, full_tensor_below=0)
            self.assertIs(rec['ok'], True)
            self.assertEqual(rec['cells'][0]['comparison'], 'scalars')
            with self.assertRaisesRegex(ValueError, 'resolve to the same tensor dump'):
                diagnostics.compare_arms({'algo': dir_a, 'ref': nested}, full_tensor_below=16)

    def test_a_symlink_loop_is_the_same_value_error_as_a_missing_source(self):
        # #132 note 7: `Path.resolve()` reports a symlink loop as `RuntimeError` before Python 3.13
        # and as `OSError` after, so a bare resolve() escaped the recorder's `except ValueError`.
        # Only the mocked half below reaches that `except`: with a real loop, `_normalize_arm_paths`
        # exits first, because `Path.exists()` swallows ELOOP and reports the path as missing.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a = tmp / 'arm_a'
            dir_a.mkdir()
            self.write(dir_a / 'verify-small-1t.csv', [self.row(ARM_A)])
            loop = tmp / 'loop'
            loop.symlink_to(loop)
            with self.assertRaises(ValueError):
                diagnostics.check_arm_sources({'algo': loop})
            with mock.patch.object(pathlib.Path, 'resolve',
                                   side_effect=RuntimeError('Symlink loop')):
                with self.assertRaisesRegex(ValueError, 'cannot stat verify CSV'):
                    diagnostics.check_arm_sources({'algo': dir_a})

    def test_a_prechecked_arm_source_is_not_globbed_and_resolved_again(self):
        # #132 note 8: the recorder's plan-time pre-check hands its mapping to `compare_arms`, so
        # the declared arms are normalized once in a run, not twice.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a, dir_b = tmp / 'arm_a', tmp / 'arm_b'
            dir_a.mkdir()
            dir_b.mkdir()
            self.write(dir_a / 'verify-small-1t.csv', [self.row(ARM_A)])
            self.write(dir_b / 'verify-small-1t.csv', [self.row(ARM_A, row='ref')])
            checked = diagnostics.check_arm_sources({'ref': dir_b})
            once = diagnostics._normalize_arm_paths

            def normalize(name, source):
                self.assertNotIn(name, checked, f'{name} was normalized a second time')
                return once(name, source)

            with mock.patch.object(diagnostics, '_normalize_arm_paths', side_effect=normalize):
                rec = diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, prechecked=checked)
            self.assertIs(rec['ok'], True)

    def test_a_prechecked_arm_source_still_fails_the_cross_arm_identity_pass(self):
        # #132 note 8 follow-up / #135 review 1: the two arms reach one verify CSV only through the
        # pre-checked entry. `arm_paths` names two different directories, so normalization alone
        # cannot produce the collision: the ValueError pins both the identity pass over pre-checked
        # names and `prechecked`'s precedence over `arm_paths`.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a, dir_b = tmp / 'arm_a', tmp / 'arm_b'
            dir_a.mkdir()
            dir_b.mkdir()
            self.write(dir_a / 'verify-small-1t.csv', [self.row(ARM_A)])
            self.write(dir_b / 'verify-small-1t.csv', [self.row(ARM_A, row='ref')])
            # Without `prechecked`, 'ref' is dir_b and the two arms compare fine.
            self.assertIs(diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b})['ok'], True)
            checked = diagnostics.check_arm_sources({'ref': dir_a})
            with self.assertRaisesRegex(ValueError, 'resolve to the same verify CSV'):
                diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b}, prechecked=checked)

    def test_broken_verify_csv_symlink_raises_value_error_not_file_not_found(self):
        # #129(f): a broken symlink matched by verify-*.csv glob raises ValueError cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            dir_a, dir_b = tmp / 'arm_a', tmp / 'arm_b'
            dir_a.mkdir()
            dir_b.mkdir()
            self.write(dir_a / 'verify-small-1t.csv', [self.row(ARM_A)])
            (dir_b / 'verify-small-1t.csv').symlink_to(tmp / 'does-not-exist.csv')
            with self.assertRaisesRegex(ValueError, 'broken or missing verify CSV'):
                diagnostics.compare_arms({'algo': dir_a, 'ref': dir_b})


def _git(cwd, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME='fixture', GIT_AUTHOR_EMAIL='fixture@example.invalid',
               GIT_COMMITTER_NAME='fixture', GIT_COMMITTER_EMAIL='fixture@example.invalid')
    return subprocess.run(['git', *args], cwd=cwd, env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


def _same_four_scalars_different_entries():
    """Two 16-element tensors whose four scalars all agree to < 1e-12 while entries differ by > 1e-4."""
    base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
            -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]
    w = [diagnostics.weight(i) for i in range(4)]
    # Two basis vectors of the 2D nullspace of [1,1,1,1] and [w0,w1,w2,w3]:
    # fix a2=1, a3=0 -> a0+a1=-1, w0*a0+w1*a1=-w2; and fix a2=0, a3=1 -> a0+a1=-1, w0*a0+w1*a1=-w3.
    det = w[0] - w[1]
    u = [(-w[2] + w[1]) / det, (w[2] - w[0]) / det, 1.0, 0.0]
    v = [(-w[3] + w[1]) / det, (w[3] - w[0]) / det, 0.0, 1.0]
    # Combine u and v so dot(a, [1,2,3,4]) is small nonzero (~1e-3), making t = -2*c/sum(a^2) small.
    cu = sum((i + 1) * u[i] for i in range(4))
    cv = sum((i + 1) * v[i] for i in range(4))
    alpha = (1e-3 - cu) / cv
    a = [u[i] + alpha * v[i] for i in range(4)]
    c = sum((i + 1) * a[i] for i in range(4))
    t = -2.0 * c / sum(x * x for x in a)
    perturbed = [base[i] + t * a[i] for i in range(4)] + base[4:]
    return base, perturbed


class CrossImplementationRecorderTest(unittest.TestCase):
    """End-to-end #29 tests against the toolkit's fixture campaign."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name) / 'campaign'
        shutil.copytree(FIXTURE, self.root)

        self.checkout = self.root / 'extern/fixture-rs'
        self.checkout.mkdir(parents=True)
        _git(self.checkout, 'init', '-q')
        (self.checkout / 'README').write_text('fixture\n')
        _git(self.checkout, 'add', 'README')
        _git(self.checkout, 'commit', '-q', '-m', 'fixture')
        self.rev = _git(self.checkout, 'rev-parse', 'HEAD')

        suite_path = self.root / SUITE_REL
        sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()
        for path in self.root.rglob('*'):
            if path.suffix in ('.yaml', '.rev'):
                path.write_text(path.read_text().replace('@COMMIT@', self.rev).replace('@SUITE_SHA@', sha))
        descriptor.set_root(self.root)

        from tests.frequency_fixture import patch_frequency
        patch_frequency(self)
        self.sysfs = pathlib.Path(self.tmp.name) / 'sysfs'
        cpufreq = self.sysfs / 'sys/devices/system/cpu/cpu0/cpufreq'
        cpufreq.mkdir(parents=True, exist_ok=True)
        (cpufreq / 'scaling_cur_freq').write_text('3000000')
        hwmon = self.sysfs / 'sys/class/hwmon/hwmon0'
        hwmon.mkdir(parents=True, exist_ok=True)
        (hwmon / 'temp1_input').write_text('45000')

        for p in (
            mock.patch.object(record_run, 'ancestor_processes', return_value=[]),
            mock.patch.object(record_run, 'require_commits_on_remote'),
            mock.patch.object(record_run, 'l3_domain', return_value={0}),
            mock.patch.object(record_run, 'online_cpus', return_value=set(range(16))),
            mock.patch.object(frequency, 'SYSFS_ROOT', str(self.sysfs)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _values_for(family, n):
        count = int(n) * int(n)
        offset = 0.25 if family == 'mul' else -0.5
        return [float(((i % 7) - 3) + offset + 0.1 * (i // 7)) for i in range(count)]

    def _write_arm_verify(self, directory, arm_label, values_fn, shapes=('4', '8'),
                          families=('mul', 'solve'), dump_below=0, row_override=None,
                          drop_column=None, duplicate_first=False):
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for family in families:
            for n in shapes:
                vals = values_fn(family, n)
                row = {
                    'regime': 'small', 'family': family, 'dtype': 'f64', 'order': 'c',
                    'm': str(n), 'n': str(n), 'k': '', 'batch': '1', 'threads': '1',
                    'row': arm_label, 'status': 'ok',
                    **{k: repr(v) for k, v in diagnostics.diagnostics(vals).items()},
                }
                if dump_below > 0 and len(vals) < dump_below:
                    rel = f'tensors/{family}-n{n}.f64'
                    diagnostics.write_tensor(directory / rel, vals)
                    row['tensor_file'] = rel
                else:
                    row['tensor_file'] = ''
                if row_override:
                    row.update(row_override(family, n, row))
                if drop_column and drop_column in row:
                    del row[drop_column]
                rows.append(row)
        if duplicate_first and rows:
            dup = dict(rows[0])
            dup['row'] = f'{arm_label}-second'
            rows.append(dup)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        csv_path = directory / 'verify-small-1t.csv'
        with csv_path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return csv_path

    def _configure_suite_verify(self, verify_block):
        suite_path = self.root / SUITE_REL
        suite = yaml.safe_load(suite_path.read_text())
        if verify_block is None:
            suite.pop('verify', None)
        else:
            suite['verify'] = verify_block
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))

    def _record_fixture(self, label, write_own_verify, extra_args=(), publish=False,
                        build_side_effect=None):
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': self.rev, 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        timing_calls = []

        def process(args, **kwargs):
            if 'verify' in args:
                if '--csv' in args:
                    csv_path = pathlib.Path(args[args.index('--csv') + 1])
                    write_own_verify(csv_path.parent, kwargs.get('env', {}))
                return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')
            if 'run' in args and '--csv' in args:
                timing_calls.append(args)
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
                return subprocess.CompletedProcess(args, 0, stdout='', stderr='')
            if 'campaign_toolkit.report_run' in args:
                directory = pathlib.Path(args[args.index('--run-dir') + 1])
                report_run.main(['--run-dir', str(directory)], root=self.root)
                return subprocess.CompletedProcess(args, 0, stdout='', stderr='')
            return subprocess.CompletedProcess(args, 0, stdout='', stderr='')

        argv = ['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', label,
                *([] if publish else ['--no-publish']), *extra_args]
        with contextlib.ExitStack() as stack, contextlib.redirect_stderr(io.StringIO()) as err:
            build_kwargs = ({'side_effect': build_side_effect} if build_side_effect is not None
                            else {'return_value': pin})
            stack.enter_context(mock.patch.object(record_run, 'build', **build_kwargs))
            stack.enter_context(mock.patch.object(record_run, 'boost_state', return_value={}))
            stack.enter_context(mock.patch.object(record_run.observer_audit, 'offenders', return_value=([], [], 0)))
            stack.enter_context(mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}))
            stack.enter_context(mock.patch.object(record_run, 'git', side_effect=lambda path, *args:
                                                  self.rev if args[0] == 'rev-parse' else ''))
            stack.enter_context(mock.patch.object(record_run, 'protocol_script',
                                                  return_value=descriptor.current().profiles_file))
            stack.enter_context(mock.patch.object(record_run, 'vendor_identity',
                                                  return_value={'vendor.name': 'openblas'}))
            stack.enter_context(mock.patch.object(record_run, 'host_info', return_value=original['host']))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            try:
                code = record_run.main(argv, root=self.root)
            except SystemExit as exc:
                code = exc
        runs = sorted((self.root / RUN_A_REL).parent.glob(f'*-{label}'))
        return code, (runs[-1] if runs else None), timing_calls, err.getvalue()

    def test_two_arms_agreeing_records_verification_validates_reports_and_publishes(self):
        ref_dir = self.root / 'verify/ref'
        self._write_arm_verify(ref_dir, 'ref', self._values_for, dump_below=32)
        self._configure_suite_verify({
            'full_tensor_below': 32,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': 'verify/ref'}],
        })
        self.assertEqual(declarations.check(self.root, out=io.StringIO()), [])

        seen_env = {}

        def write_own(run_dir, env):
            seen_env.update(env)
            self._write_arm_verify(run_dir, 'algo', self._values_for, dump_below=32)

        code, run, timing_calls, err = self._record_fixture('agree', write_own, publish=True)
        self.assertEqual(code, 0, err)
        self.assertEqual(seen_env.get('BENCH_FULL_TENSOR_BELOW'), '32')
        self.assertGreater(len(timing_calls), 0)

        manifest = campaign.load(run / 'run.yaml')
        ver = manifest['verification']
        self.assertEqual(ver['diagnostics'], ['sum', 'sum_sq', 'max_abs', 'weighted'])
        self.assertEqual(ver['tolerance'], 1e-9)
        self.assertEqual(ver['full_tensor_below'], 32)
        self.assertEqual(ver['full_tensor_rtol'], 1e-8)
        self.assertEqual(ver['full_tensor_atol'], 1e-10)
        self.assertEqual(ver['arms'], ['algo', 'ref'])
        self.assertIs(ver['ok'], True)
        self.assertEqual(ver['status'], 'clean')
        by_shape = {(c['key']['family'], c['key']['n']): c for c in ver['cells']}
        self.assertEqual(by_shape[('mul', '4')]['comparison'], 'full')
        self.assertEqual(by_shape[('mul', '4')]['elements'], 16)
        self.assertEqual(by_shape[('mul', '8')]['comparison'], 'scalars')
        self.assertEqual(by_shape[('mul', '8')]['elements'], 64)
        self.assertTrue(all(c['agreed'] and c['problems'] == [] for c in ver['cells']))

        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        report = (run / 'report.md').read_text()
        self.assertIn('independent implementation `ref` agreed with `algo` on the four diagnostics', report)
        self.assertIn('outputs below 32 elements also passed entry-wise full-tensor comparison', report)
        self.assertNotIn('verified against', report.lower())
        # Per-cell comparison appears in each row of the table, not a footnote.
        mul4_line = next(line for line in report.splitlines() if '`mul/n4/b1`' in line)
        mul8_line = next(line for line in report.splitlines() if '`mul/n8/b1`' in line)
        self.assertIn('| full tensor |', mul4_line)
        self.assertIn('| 4 scalars |', mul8_line)
        self.assertEqual(check_generated.main(['--run', str(run), '--no-index'], root=self.root), 0)

    def test_two_arms_differing_by_permutation_pass_sum_and_sum_sq_and_fail_weighted(self):
        ref_dir = self.root / 'verify/ref'

        def permuted(family, n):
            vals = list(self._values_for(family, n))
            if family == 'mul' and n == '8':
                vals[0], vals[1] = vals[1], vals[0]
            return vals

        self._write_arm_verify(ref_dir, 'ref', permuted, dump_below=0)
        self._configure_suite_verify({
            'full_tensor_below': 0,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': 'verify/ref'}],
        })

        code, run, timing_calls, _ = self._record_fixture(
            'perm', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for, dump_below=0))
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [], 'timing must not run after verify disagreement')
        msg = str(code)
        self.assertIn('weighted', msg)
        self.assertIn('mul', msg)
        self.assertIn('8x8', msg)
        self.assertNotIn('sum_sq', msg)

        saved = yaml.safe_load((run / 'verification.yaml').read_text())
        self.assertIs(saved['ok'], False)
        self.assertEqual(saved['status'], 'failed')
        by_shape = {(c['key']['family'], c['key']['n']): c for c in saved['cells']}
        self.assertIs(by_shape[('mul', '8')]['agreed'], False)
        self.assertEqual(by_shape[('mul', '8')]['problems'], ['weighted'])
        self.assertIs(by_shape[('mul', '4')]['agreed'], True)

        # A manifest carrying that failed verification validates structurally, warns on its page,
        # and is refused by publish_report.
        run_a = self.root / RUN_A_REL
        manifest = campaign.load(run_a / 'run.yaml')
        manifest['verification'] = saved
        (run_a / 'run.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(validate_run.validate(str(run_a / 'run.yaml')), [])
        self.assertEqual(report_run.main(['--run-dir', str(run_a)], root=self.root), 0)
        page = (run_a / 'report.md').read_text()
        self.assertIn('WARNING: cross-implementation diagnostics against `ref` FAILED', page)
        self.assertIn('FAIL (4 scalars): weighted', page)
        with self.assertRaises(SystemExit) as refused:
            publish_report.publish(run_a)
        self.assertIn('Nothing published', str(refused.exception))
        self.assertIn('weighted', str(refused.exception))

    def test_full_tensor_comparison_catches_error_that_preserves_all_four_scalars(self):
        base, perturbed = _same_four_scalars_different_entries()
        # Sanity check: the four scalars genuinely agree while entry-wise differs at index 0.
        self.assertEqual(diagnostics.compare(diagnostics.diagnostics(base),
                                             diagnostics.diagnostics(perturbed)), [])
        self.assertEqual(diagnostics.compare_full(base, perturbed), 0)

        ref_dir = self.root / 'verify/ref'
        self._write_arm_verify(
            ref_dir, 'ref',
            lambda f, n: perturbed if (f == 'mul' and n == '4') else self._values_for(f, n),
            dump_below=32)
        self._configure_suite_verify({
            'full_tensor_below': 32,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': 'verify/ref'}],
        })

        code, run, timing_calls, _ = self._record_fixture(
            'full-catch',
            lambda d, _env: self._write_arm_verify(
                d, 'algo',
                lambda f, n: base if (f == 'mul' and n == '4') else self._values_for(f, n),
                dump_below=32))
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('full_tensor:index=0', str(code))
        self.assertIn('mul', str(code))
        saved = yaml.safe_load((run / 'verification.yaml').read_text())
        cell = next(c for c in saved['cells'] if c['key']['family'] == 'mul' and c['key']['n'] == '4')
        self.assertEqual(cell['comparison'], 'full')
        self.assertEqual(cell['problems'], ['full_tensor:index=0'])

    def test_full_tensor_missing_or_unsafe_path_fails_verify(self):
        ref_dir = self.root / 'verify/ref'
        self._write_arm_verify(ref_dir, 'ref', self._values_for, dump_below=0)  # no dumps written
        self._configure_suite_verify({
            'full_tensor_below': 32,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': 'verify/ref'}],
        })
        code, _, timing_calls, _ = self._record_fixture(
            'missing-dump', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for, dump_below=32))
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('full_tensor:missing', str(code))

        # Traversal outside arm directory is rejected as unsafe_path.
        self._write_arm_verify(
            ref_dir, 'ref', self._values_for, dump_below=32,
            row_override=lambda f, n, r: {'tensor_file': '../escape.f64'} if n == '4' else {})
        code, _, _, _ = self._record_fixture(
            'unsafe-dump', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for, dump_below=32))
        self.assertIsInstance(code, SystemExit)
        self.assertIn('full_tensor:unsafe_path', str(code))

    def test_scalars_only_page_wording_never_claims_verified_against(self):
        ref_dir = self.root / 'verify/ref'
        self._write_arm_verify(ref_dir, 'ref', self._values_for, dump_below=0)
        self._configure_suite_verify({
            'full_tensor_below': 0,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': 'verify/ref'}],
        })
        code, run, _, err = self._record_fixture(
            'scalars-only', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for, dump_below=0))
        self.assertEqual(code, 0, err)
        report = (run / 'report.md').read_text()
        self.assertIn('independent implementation `ref` agreed with `algo` on the four diagnostics', report)
        self.assertIn('no full-tensor comparison applied', report)
        self.assertNotIn('verified against', report.lower())
        mul4_line = next(line for line in report.splitlines() if '`mul/n4/b1`' in line)
        self.assertIn('| 4 scalars |', mul4_line)

    def test_missing_or_blank_diagnostic_reported_as_malformed_not_raised(self):
        ref_dir = self.root / 'verify/ref'
        self._write_arm_verify(
            ref_dir, 'ref', self._values_for, dump_below=0,
            row_override=lambda f, n, r: {'sum': ''} if (f == 'mul' and n == '4') else {},
            drop_column='sum_sq')
        self._configure_suite_verify({
            'full_tensor_below': 0,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': 'verify/ref'}],
        })
        code, run, timing_calls, _ = self._record_fixture(
            'malformed', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for, dump_below=0))
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('malformed:sum', str(code))
        self.assertIn('malformed:sum_sq', str(code))
        saved = yaml.safe_load((run / 'verification.yaml').read_text())
        cell = next(c for c in saved['cells'] if c['key']['family'] == 'mul' and c['key']['n'] == '4')
        self.assertIn('malformed:sum', cell['problems'])
        self.assertIn('malformed:sum_sq', cell['problems'])

    def test_missing_key_column_or_duplicate_cell_row_is_refused(self):
        ref_dir = self.root / 'verify/ref'
        self._configure_suite_verify({
            'full_tensor_below': 0,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': 'verify/ref'}],
        })
        self._write_arm_verify(ref_dir, 'ref', self._values_for, drop_column='order')
        code, _, timing_calls, _ = self._record_fixture(
            'no-key', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for))
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('no key column order', str(code))

        self._write_arm_verify(ref_dir, 'ref', self._values_for, duplicate_first=True)
        code, _, timing_calls, _ = self._record_fixture(
            'dup-cell', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for))
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('a second row for cell', str(code))

    def test_single_arm_run_is_unchanged(self):
        for label, verify_block in (('no-arms', None), ('one-arm', {'arms': [{'name': 'algo'}]})):
            with self.subTest(label=label):
                self._configure_suite_verify(verify_block)
                code, run, timing_calls, err = self._record_fixture(
                    label, lambda d, _env: None)
                self.assertEqual(code, 0, err)
                self.assertGreater(len(timing_calls), 0)
                manifest = campaign.load(run / 'run.yaml')
                self.assertNotIn('verification', manifest)
                self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
                report = (run / 'report.md').read_text()
                self.assertNotIn('independent implementation', report)
                self.assertNotIn('verified against', report.lower())
                self.assertNotIn('| verify |', report)

    def test_cli_verify_arm_override_and_narrowed_grid_marks_timed_only_cells(self):
        ref_dir = pathlib.Path(self.tmp.name) / 'external-ref'
        self._write_arm_verify(ref_dir, 'ref', self._values_for, shapes=('4',), dump_below=32)
        self._configure_suite_verify({
            'n': ['4'],
            'full_tensor_below': 32,
            'arms': [{'name': 'algo'}, {'name': 'ref'}],
        })
        code, run, _, err = self._record_fixture(
            'cli-override',
            lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for, shapes=('4',), dump_below=32),
            extra_args=['--verify-arm', f'ref={ref_dir}'])
        self.assertEqual(code, 0, err)
        manifest = campaign.load(run / 'run.yaml')
        self.assertEqual(manifest['verification']['grid'], {'n': ['4']})
        self.assertEqual(manifest['verification']['diagnostics'], ['sum', 'sum_sq', 'max_abs', 'weighted'])
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        report = (run / 'report.md').read_text()
        mul4_line = next(line for line in report.splitlines() if '`mul/n4/b1`' in line)
        mul8_line = next(line for line in report.splitlines() if '`mul/n8/b1`' in line)
        self.assertIn('| full tensor |', mul4_line)
        self.assertIn('| timed only |', mul8_line)

    def test_validate_run_and_declarations_reject_inconsistent_verification(self):
        # Duplicate arm names refused by declarations.
        self._configure_suite_verify({'arms': [{'name': 'algo'}, {'name': 'algo', 'verify_dir': 'x'}]})
        self.assertTrue(any('more than once' in p for p in declarations.check(self.root, out=io.StringIO())))
        self._configure_suite_verify(None)

        run_a = self.root / RUN_A_REL
        base_manifest = campaign.load(run_a / 'run.yaml')
        good_ver = {
            'diagnostics': ['sum', 'sum_sq', 'max_abs', 'weighted'],
            'tolerance': 1e-9,
            'full_tensor_below': 32,
            'full_tensor_rtol': 1e-8,
            'full_tensor_atol': 1e-10,
            'arms': ['algo', 'ref'],
            'key': list(diagnostics.KEY),
            'ok': True,
            'status': 'clean',
            'cells': [{
                'cell': 'small/mul/f64/c/4x4/b1/1t',
                'key': {'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'order': 'c',
                        'm': '4', 'n': '4', 'k': '', 'batch': '1', 'threads': '1'},
                'elements': 16,
                'comparison': 'full',
                'agreed': True,
                'problems': [],
            }],
        }
        base_manifest['verification'] = copy.deepcopy(good_ver)
        (run_a / 'run.yaml').write_text(yaml.safe_dump(base_manifest, sort_keys=False))
        self.assertEqual(validate_run.validate(str(run_a / 'run.yaml')), [])

        mutations = [
            ('tolerance', lambda v: v.update(tolerance=1e-6), 'tolerance'),
            ('diagnostics', lambda v: v.update(diagnostics=['sum']), 'diagnostics'),
            ('missing-rtol', lambda v: v.pop('full_tensor_rtol'), 'full_tensor_rtol is required'),
            ('missing-atol', lambda v: v.pop('full_tensor_atol'), 'full_tensor_atol is required'),
            ('wrong-rtol', lambda v: v.update(full_tensor_rtol=1e-6), 'full_tensor_rtol'),
            ('wrong-atol', lambda v: v.update(full_tensor_atol=1e-6), 'full_tensor_atol'),
            ('ok-mismatch', lambda v: v.update(ok=False, status='failed'), 'verification.ok'),
            ('status-mismatch', lambda v: v.update(status='failed'), 'verification.status'),
            ('comparison-mismatch', lambda v: v['cells'][0].update(comparison='scalars'), "must be 'full'"),
            ('agreed-with-problems', lambda v: v['cells'][0].update(problems=['weighted']), 'lists problems'),
            ('disagreed-no-problems',
             lambda v: (v['cells'][0].update(agreed=False), v.update(ok=False, status='failed')),
             'lists no problem'),
            ('unknown-size-silent-downgrade',
             lambda v: v['cells'][0].update(elements=None, comparison='scalars', agreed=True, problems=[]),
             'full_tensor:unknown_size'),
            ('unknown-size-claimed-full',
             lambda v: (v['cells'][0].update(elements=None, comparison='full', agreed=False,
                                             problems=['full_tensor:unknown_size']),
                        v.update(ok=False, status='failed')),
             "comparison must be 'scalars'"),
            ('zero-threshold-claimed-full-no-rtol',
             lambda v: (v.update(full_tensor_below=0), v.pop('full_tensor_rtol'), v.pop('full_tensor_atol')),
             'full_tensor_rtol is required'),
        ]
        for name, mutate, needle in mutations:
            with self.subTest(name=name):
                broken = copy.deepcopy(base_manifest)
                mutate(broken['verification'])
                (run_a / 'run.yaml').write_text(yaml.safe_dump(broken, sort_keys=False))
                errs = validate_run.validate(str(run_a / 'run.yaml'))
                self.assertTrue(any(needle in e for e in errs), (name, errs))

        # A failed manifest that properly records full_tensor:unknown_size is structurally valid
        # and refused by publish_report.
        unknown_fail = copy.deepcopy(base_manifest)
        unknown_fail['verification']['ok'] = False
        unknown_fail['verification']['status'] = 'failed'
        unknown_fail['verification']['cells'][0].update(
            elements=None, comparison='scalars', agreed=False, problems=['full_tensor:unknown_size'])
        (run_a / 'run.yaml').write_text(yaml.safe_dump(unknown_fail, sort_keys=False))
        self.assertEqual(validate_run.validate(str(run_a / 'run.yaml')), [])
        with self.assertRaises(SystemExit) as refused:
            publish_report.publish(run_a)
        self.assertIn('full_tensor:unknown_size', str(refused.exception))

        # With full_tensor_below == 0 and scalars-only cells, omitting rtol/atol is valid.
        scalars_only = copy.deepcopy(base_manifest)
        scalars_only['verification']['full_tensor_below'] = 0
        scalars_only['verification'].pop('full_tensor_rtol')
        scalars_only['verification'].pop('full_tensor_atol')
        scalars_only['verification']['cells'][0]['comparison'] = 'scalars'
        (run_a / 'run.yaml').write_text(yaml.safe_dump(scalars_only, sort_keys=False))
        self.assertEqual(validate_run.validate(str(run_a / 'run.yaml')), [])

    def test_verify_arm_cli_errors_and_same_source_refusal_in_recorder(self):
        ref_dir = pathlib.Path(self.tmp.name) / 'external-ref'
        self._write_arm_verify(ref_dir, 'ref', self._values_for, dump_below=0)

        # 1. Unknown --verify-arm NAME against a two-arm suite is refused before timing.
        self._configure_suite_verify({
            'full_tensor_below': 0,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': str(ref_dir)}],
        })
        code, _, timing_calls, _ = self._record_fixture(
            'unknown-arm', lambda d, _env: None, extra_args=['--verify-arm', f'ghost={ref_dir}'])
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('ghost', str(code))
        self.assertIn('does not declare', str(code))

        # 2. Unknown --verify-arm NAME against a suite with no verify.arms is refused.
        self._configure_suite_verify(None)
        code, _, timing_calls, _ = self._record_fixture(
            'no-declared-arms', lambda d, _env: None, extra_args=['--verify-arm', f'ref={ref_dir}'])
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('does not declare', str(code))

        # 3. Single declared arm plus an override for that arm must be refused, never ignored.
        self._configure_suite_verify({'arms': [{'name': 'algo'}]})
        code, _, timing_calls, _ = self._record_fixture(
            'single-arm-override', lambda d, _env: None,
            extra_args=['--verify-arm', f'algo={ref_dir}'])
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('algo', str(code))
        self.assertIn('at least two declared arms', str(code))

        # 4. Two arms resolving to the same source are refused before build, verify, or timing.
        def fail_build(*_args, **_kwargs):
            raise AssertionError('build should not run')

        self._configure_suite_verify({
            'full_tensor_below': 0,
            'arms': [{'name': 'algo'}, {'name': 'ref'}],
        })
        code, _, timing_calls, _ = self._record_fixture(
            'same-source', lambda d, _env: self._write_arm_verify(d, 'algo', self._values_for),
            extra_args=['--verify-arm', f'algo={ref_dir}', '--verify-arm', f'ref={ref_dir}'],
            build_side_effect=fail_build)
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('resolve to the same verify CSV', str(code))

        # 4b. A typo'd/missing --verify-arm path or broken verify-*.csv symlink fails at plan
        # resolution before build, verify, or timing (#129(d)/(f)).
        missing_dir = pathlib.Path(self.tmp.name) / 'no-such-arm-dir'
        self._configure_suite_verify({
            'full_tensor_below': 0,
            'arms': [{'name': 'algo'}, {'name': 'ref'}],
        })
        code, _, timing_calls, _ = self._record_fixture(
            'missing-arm-path', lambda d, _env: None,
            extra_args=['--verify-arm', f'ref={missing_dir}'],
            build_side_effect=fail_build)
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('does not exist', str(code))

        broken_dir = pathlib.Path(self.tmp.name) / 'broken-arm-dir'
        broken_dir.mkdir()
        (broken_dir / 'verify-small-1t.csv').symlink_to(missing_dir / 'verify-small-1t.csv')
        code, _, timing_calls, _ = self._record_fixture(
            'broken-arm-symlink', lambda d, _env: None,
            extra_args=['--verify-arm', f'ref={broken_dir}'],
            build_side_effect=fail_build)
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('broken or missing verify CSV', str(code))

        # 5. Unknown element count under full_tensor_below > 0 fails verify before timing.
        self._write_arm_verify(
            ref_dir, 'ref', self._values_for, dump_below=0,
            row_override=lambda f, n, r: {'m': '', 'n': ''} if (f == 'mul' and n == '4') else {})
        self._configure_suite_verify({
            'full_tensor_below': 32,
            'arms': [{'name': 'algo'}, {'name': 'ref', 'verify_dir': str(ref_dir)}],
        })
        code, run, timing_calls, _ = self._record_fixture(
            'unknown-size',
            lambda d, _env: self._write_arm_verify(
                d, 'algo', self._values_for, dump_below=32,
                row_override=lambda f, n, r: {'m': '', 'n': ''} if (f == 'mul' and n == '4') else {}))
        self.assertIsInstance(code, SystemExit)
        self.assertEqual(timing_calls, [])
        self.assertIn('full_tensor:unknown_size', str(code))
        saved = yaml.safe_load((run / 'verification.yaml').read_text())
        self.assertIs(saved['ok'], False)
        unknown_cell = next(c for c in saved['cells'] if c['elements'] is None)
        self.assertEqual(unknown_cell['problems'], ['full_tensor:unknown_size'])

    def test_schema_documents_verification_files_v1_vs_v2_meaning(self):
        packaged = TOOLKIT / 'campaign_toolkit/schemas/benchmark-run.schema.json'
        top_level = TOOLKIT / 'schemas/benchmark-run.schema.json'
        self.assertEqual(packaged.read_bytes(), top_level.read_bytes())
        schema = json.loads(packaged.read_text())
        desc = schema['properties']['verification_files'].get('description', '')
        self.assertIn('timing_policy.version == 2', desc)
        self.assertIn('timing_policy.version == 1', desc)
        self.assertIn('not be read as a v2', desc)

    def test_v2_report_and_three_arms_comparison(self):
        # Three arms: ref_a agrees, ref_b permutes mul/8 -> disagreement names ref_b and weighted.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            self._write_arm_verify(tmp / 'a', 'algo', self._values_for, dump_below=32)
            self._write_arm_verify(tmp / 'b', 'ref_a', self._values_for, dump_below=32)

            def perm_b(family, n):
                vals = list(self._values_for(family, n))
                if family == 'mul' and n == '8':
                    vals[0], vals[1] = vals[1], vals[0]
                return vals

            self._write_arm_verify(tmp / 'c', 'ref_b', perm_b, dump_below=32)
            rec = diagnostics.compare_arms(
                {'algo': tmp / 'a', 'ref_a': tmp / 'b', 'ref_b': tmp / 'c'},
                full_tensor_below=32,
            )
            self.assertIs(rec['ok'], False)
            self.assertEqual(rec['arms'], ['algo', 'ref_a', 'ref_b'])
            cell = next(c for c in rec['cells'] if c['key']['family'] == 'mul' and c['key']['n'] == '8')
            self.assertEqual(cell['problems'], ['ref_b:weighted'])

        # V2 report table carries `verify` alongside verdicts and `notes` with matching column count.
        v2_dir = pathlib.Path(self.tmp.name) / 'v2-run'
        v2_dir.mkdir()
        engines = ['algo-lane', 'blas-openblas']
        census = []
        for shape in ('4', '8'):
            for engine in engines:
                census.append({
                    'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'order': 'c',
                    'm': shape, 'n': shape, 'k': '', 'batch': '1', 'row': engine, 'threads': '1',
                    'note': 'block', 'status': 'ok', 'samples_ms': '', 'total_ms': '',
                    'per_item_us': '', 'rayon_threads': '1', 'vendor_threads': '1',
                })
        with (v2_dir / 'verify-small-1t.csv').open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=list(census[0]))
            w.writeheader()
            w.writerows(census)
        for rep in range(2):
            order = engines[rep:] + engines[:rep]
            rows = []
            for engine in order:
                for row in census:
                    if row['row'] == engine:
                        rows.append(row | {'samples_ms': json.dumps([1.0 + rep, 3.0 + rep]),
                                           'total_ms': str(2.0 + rep),
                                           'per_item_us': str((2.0 + rep) * 1000)})
            with (v2_dir / f'run{rep}-small-1t.csv').open('w', newline='') as handle:
                w = csv.DictWriter(handle, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        manifest = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        manifest.update({
            'toolkit': {'commit': self.rev, 'dirty': False, 'measured_path': str(TOOLKIT)},
            'binary': {'path': '/synthetic/not-executed', 'sha256': '0' * 64},
            'timing_policy': {'version': 2, 'statistic': 'median', 'repetitions': 2,
                              'minimum_untimed_priming_ms': 3000, 'row_rotation_step': 1},
            'verification_files': ['verify-small-1t.csv'],
            'result_files': ['run0-small-1t.csv', 'run1-small-1t.csv'],
            'run_spec': {'aa': 2, 'dtypes': ['f64'], 'order': ['c'], 'engines': engines,
                         'populations': [{'regime': 'small', 'families': ['mul'],
                                          'n': ['4', '8'], 'batch': [1]}]},
            'verification': {
                'diagnostics': list(diagnostics.DIAGNOSTICS),
                'tolerance': diagnostics.TOLERANCE,
                'full_tensor_below': 32,
                'full_tensor_rtol': diagnostics.FULL_RTOL,
                'full_tensor_atol': diagnostics.FULL_ATOL,
                'arms': ['algo', 'ref'],
                'key': list(diagnostics.KEY),
                'ok': True,
                'status': 'clean',
                'cells': [
                    {'cell': 'small/mul/f64/c/4x4/b1/1t',
                     'key': {'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'order': 'c',
                             'm': '4', 'n': '4', 'k': '', 'batch': '1', 'threads': '1'},
                     'elements': 16, 'comparison': 'full', 'agreed': True, 'problems': []},
                    {'cell': 'small/mul/f64/c/8x8/b1/1t',
                     'key': {'regime': 'small', 'family': 'mul', 'dtype': 'f64', 'order': 'c',
                             'm': '8', 'n': '8', 'k': '', 'batch': '1', 'threads': '1'},
                     'elements': 64, 'comparison': 'scalars', 'agreed': True, 'problems': []},
                ],
            },
        })
        manifest['harness']['dirty'] = False
        suite = yaml.safe_load((self.root / SUITE_REL).read_text())
        v2_rows = report_run.read_rows([v2_dir / f for f in manifest['result_files']])
        # Put v2_dir inside self.root so relative_to(d.root) resolves cleanly.
        run_inside = self.root / 'data/results/fixture-cpu/fixture-kernels/v2-cross'
        shutil.copytree(v2_dir, run_inside)
        text = report_run.render(manifest, suite, v2_rows, run_inside)
        self.assertIn('independent implementation `ref` agreed with `algo` on the four diagnostics', text)
        self.assertNotIn('verified against', text.lower())
        header = next(line for line in text.splitlines() if line.startswith('| case |'))
        sep = next(line for line in text.splitlines() if line.startswith('|---|'))
        mul4 = next(line for line in text.splitlines() if '`mul/n4/b1 [block]`' in line)
        mul8 = next(line for line in text.splitlines() if '`mul/n8/b1 [block]`' in line)
        self.assertEqual(header.count('|'), sep.count('|'))
        self.assertEqual(header.count('|'), mul4.count('|'))
        self.assertIn('| verify | notes |', header)
        self.assertIn('| full tensor |', mul4)
        self.assertIn('| 4 scalars |', mul8)


if __name__ == '__main__':
    unittest.main()
