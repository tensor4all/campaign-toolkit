import contextlib
import hashlib
import io
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from campaign_toolkit import (campaign, descriptor, frequency, observer_audit, record_run, rehearsal,
                              run_state, submit, submit_chain)
from tests.frequency_fixture import patch_frequency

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
        self.enterContext(patch.object(submit, 'check_rehearsal', return_value={
            'ok': True, 'record': {'host': {'hostname': 'fixture-host'}, 'recorded_at': '2026-12-30T00:00:00+00:00'},
            'record_path': '/fixture/target/rehearsals/p/s/a.json', 'diffs': [], 'lines': [
                '[rehearsal] passed on fixture-host at 2026-12-30T00:00:00+00:00'],
            'override_reason': None,
        }))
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
        self.assertIn('--parsable', argv)
        job = str(100 + len(self.calls))
        wrap = next(arg for arg in argv if arg.startswith('--wrap='))
        if '--rehearse-only' in wrap:
            return submit.CommandResult(0, job + '\n', '')
        self.assertIn('--wait', argv)
        rc, measured, error = self.outcomes.pop(0)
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

    def cli(self, *args, cls='A'):
        out, err = io.StringIO(), io.StringIO()
        rc = submit.main(['--local', '--chain', str(self.path), '--submit', '--class', cls, *args],
                         sbatch_runner=self.sbatch, stdout=out, stderr=err)
        return rc, out.getvalue() + err.getvalue()

    def pilot(self, outcome=(0, True, '')):
        self.outcomes.append(outcome)
        return self.cli('--run-pilot')

    def test_class_c_chain_survives_time_window_boundaries(self):
        import datetime
        scenarios = (
            ("C", datetime.datetime(2026, 12, 31, 12, 0),
             [datetime.datetime(2026, 12, 31, 12, 30)] * 4),
            ("C", datetime.datetime(2026, 12, 31, 12, 0),
             [datetime.datetime(2026, 12, 31, 22, 10)] * 4),
            ("C", datetime.datetime(2026, 12, 31, 23, 0),
             [datetime.datetime(2026, 12, 31, 7, 50), datetime.datetime(2026, 12, 31, 8, 10),
              datetime.datetime(2026, 12, 31, 12, 0), datetime.datetime(2026, 12, 31, 23, 0)]),
            ("C", datetime.datetime(2026, 12, 31, 23, 0),
             [datetime.datetime(2026, 12, 31, 23, 30)] * 4),
            ("A", datetime.datetime(2026, 12, 31, 12, 0),
             [datetime.datetime(2026, 12, 31, 22, 10)] * 4),
        )
        for cls, pilot_time, cell_times in scenarios:
            with self.subTest(cls=cls, pilot=pilot_time, cells=[t.hour for t in cell_times]):
                shutil.rmtree(Path("target"), ignore_errors=True)
                self.calls.clear()
                self.outcomes.clear()
                times = iter([pilot_time, *cell_times])
                with patch.object(submit, "_local_now", side_effect=lambda: next(times)):
                    self.outcomes.append((0, True, ""))
                    rc, text = self.cli("--run-pilot", cls=cls)
                    self.assertEqual(rc, 0, text)
                    self.assertEqual(len(self.calls), 1)
                    self.outcomes.extend([(0, True, "")] * 4)
                    rc, text = self.cli("--pilot-job-id", "101", cls=cls)
                self.assertEqual(rc, 0, text)
                self.assertEqual(len(self.calls), 5)

    def test_after_foreign_requires_matching_dependency_and_waits_on_first_job(self):
        rc, text = self.cli("--run-pilot", "--after-foreign", "99", "--reason", "foreign")
        self.assertEqual(rc, 2, text)
        self.assertIn("matches no dependency", text)
        self.assertEqual(self.calls, [])

        rc, text = self.cli(
            "--run-pilot", "--dependency", "afterok:99", "--after-foreign", "99",
            "--reason", "foreign")
        self.assertEqual(rc, 2, text)
        self.assertIn("managed chains manage", text)
        self.assertEqual(self.calls, [])

        self.outcomes.append((0, True, ""))
        rc, text = self.cli(
            "--run-pilot", "--dependency", "after:99", "--after-foreign", "99",
            "--reason", "foreign")
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(self.calls), 1)
        self.assertIn("--dependency=after:99", self.calls[0])
        self.assertIn("[foreign] after 99: foreign", text)
        self.assertTrue(any("CAMPAIGN_AFTER_FOREIGN=" in arg for arg in self.calls[0]))

        self.outcomes.extend([(0, True, "")] * 4)
        rc, text = self.cli(
            "--pilot-job-id", "101", "--dependency", "after:99", "--after-foreign", "99",
            "--reason", "foreign")
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(self.calls), 5)
        self.assertIn("--dependency=afterok:101,after:99", self.calls[1])
        self.assertIn("--dependency=afterany:102", self.calls[2])
        self.assertFalse(any("CAMPAIGN_AFTER_FOREIGN=" in arg for arg in self.calls[2]))

    def test_chain_requires_a_rehearsal_record(self):
        with patch.object(submit, 'check_rehearsal', side_effect=submit.SubmitError(
                'no passed rehearsal record', exit_code=1)):
            rc, text = self.cli('--run-pilot')
        self.assertEqual(rc, 1)
        self.assertIn('no passed rehearsal record', text)
        self.assertEqual(self.calls, [])

    def test_chain_requires_a_class_and_uses_it_for_every_job(self):
        out, err = io.StringIO(), io.StringIO()
        rc = submit.main(['--local', '--chain', str(self.path), '--submit', '--run-pilot'],
                         sbatch_runner=self.sbatch, stdout=out, stderr=err)
        self.assertEqual(rc, 2, out.getvalue() + err.getvalue())
        self.assertIn('--class A|B|C is required', err.getvalue())
        self.assertIn('blocks a merge or a release', err.getvalue())
        self.assertEqual(self.calls, [])

        self.outcomes.append((0, True, ''))
        out, err = io.StringIO(), io.StringIO()
        rc = submit.main(['--local', '--chain', str(self.path), '--submit', '--class', 'B', '--run-pilot'],
                         sbatch_runner=self.sbatch, stdout=out, stderr=err)
        self.assertEqual(rc, 0, out.getvalue() + err.getvalue())
        self.assertEqual(len(self.calls), 1)
        call = self.calls[0]
        self.assertIn('--nice=23000', call)
        self.assertTrue(any(arg.startswith('--job-name=B-') for arg in call), call)

    def test_rehearsal_job_is_short_and_pilot_depends_on_it_afterok(self):
        self.outcomes.append((0, True, ''))
        rc, text = self.cli('--run-pilot', '--rehearsal-job')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(self.calls), 2)
        rehearsal_call, pilot_call = self.calls
        self.assertNotIn('--wait', rehearsal_call)
        self.assertIn('--time=00:15:00', rehearsal_call)
        wrap = next(arg for arg in rehearsal_call if arg.startswith('--wrap='))
        self.assertIn('campaign_toolkit.record_run', wrap)
        self.assertIn('--rehearse-only', wrap)
        self.assertIn('--dependency=afterok:101', pilot_call)
        self.assertIn('[pilot] use --pilot-job-id 102', text)

    def test_rehearsal_job_chain_refuses_a_revision_that_is_not_the_checkout_head(self):
        def saved(spec, resolved, *, ssh_runner, details=None):
            if details is not None:
                details["head"] = "b" * 40
            return []

        with patch.object(submit, 'check_saved_runs', side_effect=saved):
            rc, text = self.cli('--run-pilot', '--rehearsal-job', '--rev', 'a' * 40)
        self.assertEqual(rc, 1, text)
        self.assertIn('cannot rehearse --rev', text)
        self.assertEqual(self.calls, [])

    def test_refuses_another_vendor_and_prints_pilot_command(self):
        self.assertEqual(self.pilot()[0], 0)
        self.config('none')
        rc, text = self.cli('--pilot-job-id=101')
        self.assertEqual(rc, 2)
        self.assertIn('--class A', text)
        self.assertIn('campaign-submit --local --chain chain.yaml', text)
        self.assertIn('--run-pilot --submit', text)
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
                ['--local', '--python', sys.executable, '--chain', str(self.path), '--submit', '--class', 'A', *extra],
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

    def test_real_pinned_sh_exit_75_reaches_chain_worker(self):
        # Run the real recorder and real pinned.sh: the post-run idle check fails on the
        # timing attempt, pinned.sh exits 75, and the chain worker records a measured discard.
        patch_frequency(self)
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'campaign'
        shutil.copytree(REPO_ROOT / 'tests/fixture', root)
        checkout = root / 'extern/fixture-rs'
        checkout.mkdir(parents=True)

        def git(cwd, *args):
            env = dict(os.environ, GIT_AUTHOR_NAME='fixture', GIT_AUTHOR_EMAIL='fixture@example.invalid',
                       GIT_COMMITTER_NAME='fixture', GIT_COMMITTER_EMAIL='fixture@example.invalid')
            return subprocess.run(['git', *args], cwd=cwd, env=env, check=True,
                                  capture_output=True, text=True).stdout.strip()

        git(checkout, 'init', '-q')
        (checkout / 'README').write_text('fixture\n')
        git(checkout, 'add', 'README')
        git(checkout, 'commit', '-q', '-m', 'fixture')
        rev = git(checkout, 'rev-parse', 'HEAD')
        suite_path = root / 'benchmarks/suites/fixture-kernels.yaml'
        sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()
        for path in root.rglob('*'):
            if path.suffix in ('.yaml', '.rev'):
                path.write_text(path.read_text().replace('@COMMIT@', rev).replace('@SUITE_SHA@', sha))
        previous_descriptor = descriptor._current
        self.addCleanup(setattr, descriptor, '_current', previous_descriptor)
        descriptor.set_root(root)
        original = campaign.load(root / 'data/results/fixture-cpu/fixture-kernels/20260101T000000Z/run.yaml')

        scripts = checkout / 'benchmarks/scripts'
        scripts.mkdir(parents=True)
        shutil.copyfile(REPO_ROOT / 'benchmarks/scripts/pinned.sh', scripts / 'pinned.sh')
        (scripts / 'pinned.sh').chmod(0o755)
        checks = root / 'idle-checks'
        (scripts / 'idle_cpus.py').write_text(
            'import pathlib\n'
            f'p = pathlib.Path({str(checks)!r})\n'
            'n = int(p.read_text()) + 1 if p.exists() else 1\n'
            'p.write_text(str(n))\n'
            'raise SystemExit(1 if n >= 4 else 0)\n'
        )
        binary = root / 'fixturebench'
        binary.write_text(
            '#!/bin/sh\n'
            'family=mul\n'
            'while [ $# -gt 0 ]; do\n'
            '    case "$1" in\n'
            '        --family) family=$2; shift 2 ;;\n'
            '        *) shift ;;\n'
            '    esac\n'
            'done\n'
            'printf "%s: all comparisons within tolerance\\n" "$family"\n'
        )
        binary.chmod(0o755)
        bin_dir = root / 'bin'
        bin_dir.mkdir()
        taskset = bin_dir / 'taskset'
        taskset.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
        taskset.chmod(0o755)

        sysfs = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'sysfs'
        for cpu in range(8):
            cpufreq = sysfs / f'sys/devices/system/cpu/cpu{cpu}/cpufreq'
            cpufreq.mkdir(parents=True)
            (cpufreq / 'scaling_cur_freq').write_text(str(3_000_000 - cpu * 1000))
        pin = {'FIXTURE_REV': rev, 'FIXTURE_DIRTY': 'false', 'FIXTURE_DIR': str(checkout),
               'BUILD_FEATURES': '', 'BIN_DIR': str(root)}
        for patcher in (
            patch.object(record_run, 'ancestor_processes', return_value=[]),
            patch.object(record_run, 'l3_domain', return_value={0}),
            patch.object(record_run, 'host_info', return_value=original['host']),
            patch.object(frequency, 'SYSFS_ROOT', str(sysfs)),
            patch.object(record_run, 'build', return_value=pin),
            patch.object(record_run, 'boost_state', return_value={}),
            patch.object(observer_audit, 'offenders', return_value=([], [], 0)),
            patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}),
            patch.object(record_run, 'git', side_effect=lambda path, *args:
                         original['library']['commit'] if args[0] == 'rev-parse' else ''),
            patch.object(record_run, 'vendor_identity', return_value={'vendor.name': 'openblas'}),
            patch.object(descriptor, 'run_module', return_value=subprocess.CompletedProcess([], 0, '', '')),
        ):
            self.enterContext(patcher)
        pinned_returns = []
        run_pinned = frequency.run_pinned

        def capture(args, **kwargs):
            result = run_pinned(args, **kwargs)
            if 'run' in args:
                pinned_returns.append(result.returncode)
            return result

        self.enterContext(patch.object(frequency, 'run_pinned', side_effect=capture))
        receipt = root / 'receipt.json'
        env = dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}',
                   PINNED_WAIT='0', PINNED_RETRIES='1', SLURM_JOB_ID='501')
        argv = ['fixture-cpu', 'fixture-kernels', '--label', 'selected', '--allow-local-commits',
                '--no-publish', '--cells', 'small/mul/4/f64/-/1']
        with patch.dict(os.environ, env, clear=True), self.assertRaises(SystemExit) as caught:
            submit_chain._worker(str(receipt), argv)
        message = str(caught.exception.code)
        self.assertEqual(pinned_returns, [75])
        self.assertIn('ERROR: run refused (exit 75)', message)
        self.assertIn('pinned.sh: cpus 0 busy after run (attempt 1); discarding it', message)
        self.assertIn('pinned.sh: no valid run on cpus 0', message)
        self.assertEqual(json.loads(receipt.read_text()),
                         {'job': '501', 'row': False, 'measured': True})


class SubmitChainRealRehearsalTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(directory))
        self.root = Path(directory) / 'campaign'
        self.profile = 'fixture-cpu'
        self.suite = 'fixture-kernels'
        self.arm = 'mkl'
        (self.root / 'benchmarks' / 'suites').mkdir(parents=True)
        (self.root / 'benchmarks' / 'campaign.yaml').write_text(
            yaml.safe_dump({'measured': {'protocol': 'campaign'}}))
        (self.root / 'benchmarks' / 'suites' / f'{self.suite}.yaml').write_text(
            yaml.safe_dump({'schema_version': 1, 'id': self.suite}))
        self.library = self.root / 'extern' / 'fixture-rs'
        self.library.mkdir(parents=True)
        env = dict(os.environ, GIT_AUTHOR_NAME='fixture', GIT_AUTHOR_EMAIL='fixture@example.invalid',
                   GIT_COMMITTER_NAME='fixture', GIT_COMMITTER_EMAIL='fixture@example.invalid')
        subprocess.run(['git', 'init', '-q'], cwd=self.library, env=env, check=True)
        (self.library / 'README').write_text('fixture\n')
        subprocess.run(['git', 'add', 'README'], cwd=self.library, env=env, check=True)
        subprocess.run(['git', 'commit', '-q', '-m', 'fixture'], cwd=self.library, env=env, check=True)
        self.rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=self.library, env=env,
                                  check=True, capture_output=True, text=True).stdout.strip()
        self.host = {'hostname': socket.gethostname(), 'cpu': 'Fixture CPU', 'profile': self.profile}
        rehearsal.make_record(
            self.root, profile=self.profile, suite_id=self.suite, arm=self.arm,
            threads=[1, 2], revisions={'library': self.rev},
            toolkit_commit=run_state.toolkit_commit(), host=self.host)
        self.path = Path('chain.yaml')
        self.path.write_text(json.dumps({
            'record_args': [self.profile, self.suite, '--vendor', self.arm],
            'fixed': {'regime': 'warm', 'family': 'square', 'order': ''},
            'pilot': {'shape': '4', 'dtype': 'f64', 'threads': 1},
            'cells': [{'shape': '8', 'dtype': 'f64', 'threads': 2},
                      {'shape': '16', 'dtype': 'f64', 'threads': 1}],
        }))
        self.calls = []
        self.outcomes = []
        self.enterContext(patch.object(submit, 'resolve_target_paths', return_value={
            'entries': [], 'workdir': str(self.root), 'campaign_root': str(self.root),
            'toolkit_root': str(REPO_ROOT), 'library_dir': str(self.library), 'upstream_dir': None,
        }))
        for name in ('verify_target_paths', 'check_saved_runs'):
            self.enterContext(patch.object(submit, name, return_value=[]))
        for name in ('verify_boundary_protocol', 'verify_binary_dependencies'):
            self.enterContext(patch.object(submit, name, return_value=None))
        self.enterContext(patch.object(submit, 'run_remote_link_preflight', return_value={}))

    def ssh(self, cmd):
        if 'ctk-rehearsal' in ' '.join(cmd):
            done = subprocess.run(cmd, capture_output=True, text=True)
            return submit.CommandResult(done.returncode, done.stdout, done.stderr)
        raise AssertionError(f'unexpected ssh command in chain test: {cmd!r}')

    def sbatch(self, argv):
        self.calls.append(argv)
        self.assertIn('--parsable', argv)
        job = str(100 + len(self.calls))
        wrap = next(arg for arg in argv if arg.startswith('--wrap='))
        self.assertIn('--wait', argv)
        rc, measured, error = self.outcomes.pop(0)
        _, _, _, _, receipt, *record_args = shlex.split(wrap.removeprefix('--wrap='))
        self.assertTrue(record_args[-1].startswith('--cell='))

        def record(argv, *, on_row, on_post_measure_discard):
            if measured:
                on_row()
            return rc

        if measured is not None:
            with patch.dict(os.environ, SLURM_JOB_ID=job), patch.object(record_run, 'main', record):
                self.assertEqual(submit_chain._worker(receipt, record_args), rc)
        Path(next(arg.split('=', 1)[1] for arg in argv if arg.startswith('--error='))).write_text(error)
        return submit.CommandResult(rc, job + '\n', '')

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        rc = submit.main(['--local', '--chain', str(self.path), '--submit', '--class', 'A', *args],
                         ssh_runner=self.ssh, sbatch_runner=self.sbatch, stdout=out, stderr=err)
        return rc, out.getvalue() + err.getvalue()

    def test_chain_cells_pass_the_real_rehearsal_check_after_a_narrower_real_run_record(self):
        self.outcomes.append((0, True, ''))
        rc, text = self.cli('--run-pilot')
        self.assertEqual(rc, 0, text)

        # A real pilot run's nested rehearsal records only its own 1T row; the wider record must survive.
        narrow = self.root / 'narrow-run'
        narrow.mkdir()
        (narrow / 'run.yaml').write_text(yaml.safe_dump({
            'suite_id': self.suite,
            'target_profile': self.profile,
            'suite_file': f'benchmarks/suites/{self.suite}.yaml',
            'threads': {'counts': [1]},
            'library': {'commit': self.rev},
            'vendor': {'name': self.arm},
            'measured_toolkit_commit': run_state.toolkit_commit(),
            'host': {'hostname': self.host['hostname'], 'cpu': self.host['cpu']},
        }))
        path = rehearsal.record_passed(self.root, narrow)
        self.assertEqual(json.loads(path.read_text())['threads'], [1, 2])

        self.outcomes.extend([(0, True, ''), (0, True, '')])
        rc, text = self.cli('--pilot-job-id', '101')
        self.assertEqual(rc, 0, text)
        self.assertIn('[rehearsal] passed', text)
        self.assertEqual(len(self.calls), 3)

    def test_overridden_pilot_resumes_after_the_pilot_refreshes_its_record(self):
        self.outcomes.append((0, True, ''))
        rc, text = self.cli('--run-pilot', '--rehearsal-override', 'first smoke on the new host')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(self.calls), 1)

        # The pilot's own rehearsal refreshes the record's path, host and time.
        rehearsal.make_record(
            self.root, profile=self.profile, suite_id=self.suite, arm=self.arm,
            threads=[1, 2], revisions={'library': self.rev},
            toolkit_commit=run_state.toolkit_commit(), host=self.host,
            recorded_at='2026-12-30T00:01:00+00:00')

        self.outcomes.extend([(0, True, ''), (0, True, '')])
        rc, text = self.cli('--pilot-job-id', '101', '--rehearsal-override', 'first smoke on the new host')
        self.assertEqual(rc, 0, text)
        self.assertEqual(len(self.calls), 3)

        rc, text = self.cli('--pilot-job-id', '101', '--rehearsal-override', 'a different reason')
        self.assertEqual(rc, 2, text)
        self.assertIn('chain requires a completed matching pilot', text)
        self.assertEqual(len(self.calls), 3)
