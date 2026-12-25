import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from campaign_toolkit import record_run, submit, submit_chain

REPO_ROOT = Path(__file__).resolve().parent.parent


class SubmitChainTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(directory))
        self.path = Path('chain.yaml')
        self.calls = []
        self.outcomes = []
        self.enterContext(patch.object(submit, 'resolve_target_paths', return_value={'entries': []}))
        for name in ('verify_target_paths', 'check_saved_runs'):
            self.enterContext(patch.object(submit, name, return_value=[]))
        for name in ('verify_boundary_protocol', 'verify_binary_dependencies', 'run_remote_link_preflight'):
            self.enterContext(patch.object(submit, name, return_value=None if name != 'run_remote_link_preflight' else {}))
        self.config('mkl')

    def config(self, vendor):
        def cell(shape):
            return {'shape': shape, 'dtype': 'f64', 'threads': 1}

        self.path.write_text(json.dumps({'record_args': ['profile', 'suite', '--vendor', vendor],
                                         'fixed': {'regime': 'warm', 'family': 'square', 'order': ''},
                                         'pilot': cell(4), 'cells': [cell(n) for n in (8, 16, 32, 64)]}))

    def sbatch(self, argv):
        self.calls.append(argv)
        self.assertIn('--wait', argv)
        self.assertIn('--parsable', argv)
        rc, measured, error = self.outcomes.pop(0)
        job = str(100 + len(self.calls))
        wrap = next(arg for arg in argv if arg.startswith('--wrap='))
        _, _, _, _, receipt, *record_args = shlex.split(wrap.removeprefix('--wrap='))
        self.assertIn('--vendor', record_args)
        self.assertTrue(record_args[-1].startswith('--cell='))

        def record(argv, *, on_row, on_post_measure_discard):
            self.assertFalse(json.loads(Path(receipt).read_text())['row'])
            if measured == 'discarded':
                on_post_measure_discard()
            elif measured:
                on_row()
                self.assertTrue(json.loads(Path(receipt).read_text())['row'])
            return rc

        if measured is not None:
            with patch.dict(os.environ, SLURM_JOB_ID=job), patch.object(record_run, 'main', record):
                self.assertEqual(submit_chain._worker(receipt, record_args), rc)
        Path(next(arg.split('=', 1)[1] for arg in argv if arg.startswith('--error='))).write_text(error)
        return submit.CommandResult(rc, job + '\n', '')

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        rc = submit.main(['--local', '--chain', str(self.path), '--submit', *args],
                         sbatch_runner=self.sbatch, stdout=out, stderr=err)
        return rc, out.getvalue() + err.getvalue()

    def pilot(self, outcome=(0, True, '')):
        self.outcomes.append(outcome)
        return self.cli('--run-pilot')

    def test_refuses_another_vendor_and_prints_pilot_command(self):
        self.assertEqual(self.pilot()[0], 0)
        self.config('none')
        rc, text = self.cli('--pilot-job-id=101')
        self.assertEqual(rc, 2)
        self.assertIn('campaign-submit --local --chain chain.yaml --run-pilot --submit', text)
        self.assertEqual(len(self.calls), 1)

    def test_pilot_requires_a_valid_row(self):
        self.assertNotEqual(self.pilot((0, False, ''))[0], 0)
        self.assertEqual(self.cli('--pilot-job-id', '101')[0], 2)
        self.assertEqual(len(self.calls), 1)

    def test_three_startup_errors_hold_fourth(self):
        self.assertEqual(self.pilot()[0], 0)
        self.outcomes = [(1, False, f'detail {i}\nstartup error\n\n') for i in range(3)]
        rc, text = self.cli('--pilot-job-id', '101')
        self.assertNotEqual(rc, 0)
        self.assertIn('held 1 remaining cell(s)', text)
        self.assertIn('startup error', text)
        self.assertEqual(len(self.calls), 4)
        self.assertIn('--dependency=afterok:101', self.calls[1])
        self.assertIn('--dependency=afterany:102', self.calls[2])
        self.assertIn('--dependency=afterany:103', self.calls[3])

    def test_valid_row_interrupts_startup_failures(self):
        self.assertEqual(self.pilot()[0], 0)
        failed = (1, False, 'startup error\n')
        self.outcomes = [failed, (0, True, ''), failed, failed]
        self.assertEqual(self.cli('--pilot-job-id', '101')[0], 0)
        self.assertEqual(len(self.calls), 5)

    def test_unrelated_session_env_does_not_invalidate_pilot(self):
        with patch.dict(os.environ, TERM='xterm-256color', EDITOR='vim', SSH_CONNECTION='client 123 host 22'):
            self.assertEqual(self.pilot()[0], 0)
        self.outcomes = [(0, True, '')] * 4
        with patch.dict(os.environ, TERM='dumb', EDITOR='nano', SSH_CONNECTION='client 456 host 22'):
            rc, text = self.cli('--pilot-job-id', '101')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(self.calls), 5)

    def test_measurement_env_change_invalidates_pilot(self):
        with patch.dict(os.environ, {'FBENCH_ALLOW_BOOST': '0'}):
            self.assertEqual(self.pilot()[0], 0)
        self.outcomes = [(0, True, '')] * 4
        with patch.dict(os.environ, {'FBENCH_ALLOW_BOOST': '1'}):
            rc, text = self.cli('--pilot-job-id', '101')
        self.assertEqual(rc, 2)
        self.assertIn('--run-pilot', text)
        self.assertEqual(len(self.calls), 1)

    def test_missing_receipts_do_not_hold_chain(self):
        self.assertEqual(self.pilot()[0], 0)
        self.outcomes = [(137, None, 'slurmstepd: error: Killed\n')] * 3 + [(0, True, '')]
        rc, text = self.cli('--pilot-job-id', '101')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(self.calls), 5)

    def test_post_measure_discards_do_not_hold_chain(self):
        self.assertEqual(self.pilot()[0], 0)
        self.outcomes = [(75, 'discarded', 'no valid run\n')] * 3 + [(0, True, '')]
        self.assertEqual(self.cli('--pilot-job-id', '101')[0], 0)
        self.assertEqual(len(self.calls), 5)

    def test_baseline_refusals_are_results(self):
        self.assertEqual(self.pilot()[0], 0)
        self.outcomes = [(79, True, 'baseline rejected\n')] * 3 + [(0, True, '')]
        self.assertEqual(self.cli('--pilot-job-id', '101')[0], 0)
        self.assertEqual(len(self.calls), 5)

    def test_real_subprocess_post_measure_discard_and_sigkill(self):
        shim_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (shim_dir / 'sitecustomize.py').write_text(
            'import os, sys\n'
            'mode = os.environ.get("CTK_TEST_WORKER_MODE")\n'
            'if mode:\n'
            '    from campaign_toolkit import record_run\n'
            '    def _fake_main(argv=None, root=None, *, on_row=None, on_post_measure_discard=None):\n'
            '        if mode == "ok":\n'
            '            if on_row:\n'
            '                on_row()\n'
            '            return 0\n'
            '        if mode == "discarded":\n'
            '            if on_post_measure_discard:\n'
            '                on_post_measure_discard()\n'
            '            sys.exit("ERROR: run refused (exit 75) for warm 1T (repeat 0): '
            'pinned.sh: no valid run on cpus 0")\n'
            '        raise AssertionError(f"unexpected mode: {mode}")\n'
            '    record_run.main = _fake_main\n',
            encoding='utf-8',
        )

        modes = []
        calls = []
        receipts = []

        def real_sbatch(argv):
            calls.append(argv)
            mode = modes.pop(0)
            job = str(200 + len(calls))
            wrap = next(arg for arg in argv if arg.startswith('--wrap=')).removeprefix('--wrap=')
            err_path = Path(next(arg.split('=', 1)[1] for arg in argv if arg.startswith('--error=')))
            _, _, _, _, receipt_path, *_ = shlex.split(wrap)
            receipts.append((mode, Path(receipt_path)))
            env = dict(os.environ, SLURM_JOB_ID=job, CTK_TEST_WORKER_MODE=mode)
            existing_pp = env.get('PYTHONPATH')
            env['PYTHONPATH'] = os.pathsep.join(
                [str(shim_dir), str(REPO_ROOT), *([existing_pp] if existing_pp else [])]
            )
            with err_path.open('wb') as err_fh:
                if mode == 'sigkill':
                    proc = subprocess.run(
                        [sys.executable, '-c',
                         'import os, signal, sys; '
                         'sys.stderr.write("slurmstepd: error: Killed\\n"); '
                         'sys.stderr.flush(); '
                         'os.kill(os.getpid(), signal.SIGKILL)'],
                        stderr=err_fh, stdout=subprocess.PIPE, env=env,
                    )
                    rc = 128 - proc.returncode if proc.returncode < 0 else proc.returncode
                else:
                    proc = subprocess.run(
                        ['bash', '-c', wrap],
                        stderr=err_fh, stdout=subprocess.PIPE, env=env,
                    )
                    rc = proc.returncode
            return submit.CommandResult(rc, job + '\n', '')

        def run_cli(*extra):
            out, err = io.StringIO(), io.StringIO()
            rc = submit.main(
                ['--local', '--python', sys.executable, '--chain', str(self.path), '--submit', *extra],
                sbatch_runner=real_sbatch, stdout=out, stderr=err,
            )
            return rc, out.getvalue() + err.getvalue()

        modes.append('ok')
        rc, text = run_cli('--run-pilot')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(calls), 1)

        # Three consecutive real-subprocess post-measure discards (exit-75 SystemExit) do not hold the 4th cell.
        modes.extend(['discarded', 'discarded', 'discarded', 'ok'])
        rc, text = run_cli('--pilot-job-id', '201')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(calls), 5)
        discarded_receipts = [json.loads(p.read_text()) for m, p in receipts if m == 'discarded']
        self.assertEqual(len(discarded_receipts), 3)
        self.assertTrue(all(r['row'] is False and r.get('measured') is True for r in discarded_receipts))

        # Three consecutive real-subprocess SIGKILL terminations (no receipt written) do not hold the 4th cell.
        modes.extend(['sigkill', 'sigkill', 'sigkill', 'ok'])
        rc, text = run_cli('--pilot-job-id', '201')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(calls), 9)
        sigkill_receipts = [p for m, p in receipts if m == 'sigkill']
        self.assertEqual(len(sigkill_receipts), 3)
        self.assertTrue(all(not p.exists() for p in sigkill_receipts))
