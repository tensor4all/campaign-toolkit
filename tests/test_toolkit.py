"""Self-test for the toolkit, against a synthetic fixture campaign in tests/fixture.

It never builds or measures anything: it exercises the content paths only --
descriptor validation, manifest validation, the report, publication and the
generated index, and the run comparison. A throwaway git repository stands in for
the measured checkout so the recorded commit resolves the way it does in a real
campaign.
"""
import contextlib
import copy
import csv
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import tempfile
import unittest
import yaml
from unittest import mock

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import (  # noqa: E402
    allocation,
    campaign, check_generated, compare_runs, declarations, descriptor, frequency, gen_index,
    jsonschema_lite, pin_recorded, publish_report, record_run, report_run, timing_evidence,
    union_index, validate_run,
)

REAL_RUN_PINNED = frequency.run_pinned
REAL_SCRIPT_IDENTITY = frequency.script_identity

FIXTURE = TOOLKIT / "tests/fixture"
SUITE_REL = "benchmarks/suites/fixture-kernels.yaml"
RUN_A_REL = "data/results/fixture-cpu/fixture-kernels/20260101T000000Z"
RUN_B_REL = "data/results/fixture-cpu/fixture-kernels/20260102T000000Z"

# The toolkit must hold no campaign's specifics: everything comes from the
# descriptor. A campaign's name here would mean something leaked.
FORBIDDEN_IN_PACKAGE = ("tlinalg", "faer", "tlbench", "fbench")


def git(cwd, *args, **env):
    full = dict(os.environ, GIT_AUTHOR_NAME="fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
                GIT_COMMITTER_NAME="fixture", GIT_COMMITTER_EMAIL="fixture@example.invalid", **env)
    return subprocess.run(["git", *args], cwd=cwd, env=full, check=True,
                          capture_output=True, text=True).stdout.strip()


def _walk(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


class FixtureCampaignTest(unittest.TestCase):
    def setUp(self):
        from tests.frequency_fixture import patch_frequency
        patch_frequency(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name) / "campaign"
        shutil.copytree(FIXTURE, self.root)

        # A checkout the recorded commit can resolve in, standing in for the
        # measured project.
        self.checkout = self.root / "extern/fixture-rs"
        self.checkout.mkdir(parents=True)
        git(self.checkout, "init", "-q")
        (self.checkout / "README").write_text("fixture\n")
        git(self.checkout, "add", "README")
        git(self.checkout, "commit", "-q", "-m", "fixture")
        rev = git(self.checkout, "rev-parse", "HEAD")

        suite = self.root / SUITE_REL
        sha = hashlib.sha256(suite.read_bytes()).hexdigest()
        for path in self.root.rglob("*"):
            if path.suffix in (".yaml", ".rev"):
                text = path.read_text().replace("@COMMIT@", rev).replace("@SUITE_SHA@", sha)
                path.write_text(text)
        descriptor.set_root(self.root)
        # The fixture runs the recorder in-process, so the real test runner is one of its
        # ancestors with the whole machine in its affinity. The ancestor check is exercised by its
        # own test; here it is held at "nothing to see" so the fixture topology decides the flow.
        patcher = mock.patch.object(record_run, 'ancestor_processes', return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)
        # Keep the fixture host-topology-independent: on a single-L3 host with >=9 CPUs, CPU 0's
        # real L3 domain includes CPU 8 (the synthetic observer affinity used below). Tests that
        # exercise L3-domain rules explicitly override `l3_domain`.
        l3 = mock.patch.object(record_run, 'l3_domain', return_value={0})
        l3.start()
        self.addCleanup(l3.stop)
        # The fixture's checkouts have no remote; the remote-availability guard has its own tests
        # with real bare origins (RemoteCommitGuardTest), and is held at "passes" here.
        guard = mock.patch.object(record_run, 'require_commits_on_remote')
        self.remote_guard = guard.start()
        self.addCleanup(guard.stop)
        # #119: a record test must not read the host's real cpufreq/hwmon. A small fake tree with
        # fixed values stands in, so a recorded cell's manifest and sidecar are deterministic.
        self.sysfs = pathlib.Path(self.tmp.name) / 'sysfs'
        for cpu in range(8):
            cpufreq = self.sysfs / f'sys/devices/system/cpu/cpu{cpu}/cpufreq'
            cpufreq.mkdir(parents=True, exist_ok=True)
            (cpufreq / 'scaling_cur_freq').write_text(str(3_000_000 - cpu * 1000))
        hwmon = self.sysfs / 'sys/class/hwmon/hwmon0'
        hwmon.mkdir(parents=True, exist_ok=True)
        (hwmon / 'temp1_input').write_text('45500')
        (hwmon / 'temp2_input').write_text('47500')
        telemetry = mock.patch.object(frequency, 'SYSFS_ROOT', str(self.sysfs))
        telemetry.start()
        self.addCleanup(telemetry.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_allow_local_commits_is_recorded_skips_guard_and_never_publishes(self):
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        modules = []

        def child(module, args, **kwargs):
            modules.append(module)
            return subprocess.CompletedProcess(args, 0, stdout='', stderr='')

        def process(args, **kwargs):
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            elif 'campaign_toolkit.report_run' in args:
                directory = pathlib.Path(args[args.index('--run-dir') + 1])
                (directory / 'report.md').write_text('probe\n')
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

        waits = []
        sampler = mock.Mock(side_effect=[[{'pid': 42, 'comm': 'worker', 'affinity': {0},
                                           'cpu_fraction': 0.02}], []])
        check_ancestors = record_run.require_quiet_ancestors
        with (mock.patch.object(record_run, 'require_quiet_ancestors', side_effect=lambda cpu_sets:
                                check_ancestors(cpu_sets, sampler=sampler, clock=lambda: sum(waits),
                                                sleep=waits.append)),
              mock.patch.object(record_run, 'build', return_value=pin),
              mock.patch.object(record_run, 'boost_state', return_value={}),
              mock.patch.object(record_run.observer_audit, 'offenders', return_value=([], [], 0)),
              mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}),
              mock.patch.object(record_run, 'git', side_effect=lambda path, *args:
                                original['library']['commit'] if args[0] == 'rev-parse' else ''),
              mock.patch.object(record_run, 'protocol_script', return_value=descriptor.current().profiles_file),
              mock.patch.object(record_run, 'vendor_identity', return_value={'vendor.name': 'openblas'}),
              mock.patch.object(record_run, 'host_info', return_value=original['host']),
              mock.patch.object(record_run.subprocess, 'run', side_effect=process),
              mock.patch.object(descriptor, 'run_module', side_effect=child)):
            code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', 'probe',
                                    '--allow-local-commits'], root=self.root)
        self.assertEqual(code, 0)
        self.remote_guard.assert_not_called()
        self.assertNotIn('publish_report', modules)
        runs = sorted((self.root / RUN_A_REL).parent.glob('*-probe'))
        manifest = campaign.load(runs[-1] / 'run.yaml')
        self.assertIs(manifest['local_commits_allowed'], True)
        self.assertEqual(manifest['threads']['observer']['ancestor_sampling'],
                         {'sample_count': 2, 'last_busy_sample': 1})
        self.assertEqual(validate_run.validate(runs[-1] / 'run.yaml', check_git=False), [])
        self.assertNotIn('pre_release', manifest)

    def test_an_unpinned_profile_records_pinned_false_and_no_cpu_set(self):
        # macOS has no affinity interface (cpueinsum-benchmark#18): a pinned profile is refused
        # there, and a `pinned: false` profile records markers, never CPUs or an idle policy
        # the run did not have.
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}

        def process(args, **kwargs):
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

        def record():
            return record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', 'mac',
                                    '--allow-local-commits'], root=self.root)

        with contextlib.ExitStack() as stack:
            for p in self._record_patches(original, pin):
                stack.enter_context(p)
            stack.enter_context(mock.patch.object(record_run, 'can_pin', return_value=False))
            # an unpinned run reads no affinity at all
            stack.enter_context(mock.patch.object(record_run, 'observer_cpus', side_effect=AssertionError))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            stack.enter_context(mock.patch.object(descriptor, 'run_module',
                                                  return_value=subprocess.CompletedProcess([], 0, '', '')))
            with self.assertRaisesRegex(SystemExit, 'no CPU affinity'):
                record()
            profiles = self.root / 'benchmarks/profiles.yaml'
            declared = yaml.safe_load(profiles.read_text())
            declared['profiles'][0]['pinned'] = False
            profiles.write_text(yaml.safe_dump(declared))
            self.assertEqual(record(), 0)
        run = sorted((self.root / RUN_A_REL).parent.glob('*-mac'))[-1]
        manifest = campaign.load(run / 'run.yaml')
        self.assertIs(manifest['threads']['pinned'], False)
        self.assertEqual(manifest['threads']['cpu_sets'], {'1': 'unpinned'})
        self.assertNotIn('observer', manifest['threads'])
        self.assertNotIn('idle_window_seconds', manifest['guards'])
        self.assertIsNone(manifest['guards']['sibling_aware'])
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn('CPU affinity: **unpinned**', report)
        self.assertIn('guards: none', report)
        # The profile and the manifest must agree, in both directions.
        declared['profiles'][0].pop('pinned')
        profiles.write_text(yaml.safe_dump(declared))
        self.assertTrue(any('threads.pinned' in e for e in validate_run.validate(str(run / 'run.yaml'))))

    def _profile_with_frequency_row(self, min_freq=None, observer='1-7'):
        profiles = self.root / 'benchmarks/profiles.yaml'
        declared = yaml.safe_load(profiles.read_text())
        declared['profiles'][0]['thread_rows'] = [
            {'threads': 1, 'measured': '0', 'observer': observer}]
        if min_freq is not None:
            declared['profiles'][0]['min_freq_khz'] = min_freq
        profiles.write_text(yaml.safe_dump(declared))

    def _record_with_frequency(self, label, min_freq=None, observer='1-7', sysfs=None, aa=1,
                               regimes=None, mode_args=()):
        """Record one 1T cell with the profile above, and a fake topology so it is host-independent."""
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        self._profile_with_frequency_row(min_freq, observer)

        def process(args, **kwargs):
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance',
                                               stderr='')

        with contextlib.ExitStack() as stack:
            for patch in self._record_patches(original, pin):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(record_run, 'l3_domain', return_value={0}))
            stack.enter_context(mock.patch.object(record_run, 'online_cpus',
                                                  return_value=set(range(16))))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            if sysfs is not None:
                stack.enter_context(mock.patch.object(frequency, 'SYSFS_ROOT', str(sysfs)))
            code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1',
                                    '--label', label, '--allow-local-commits',
                                    *(['--aa', str(aa)] if aa != 1 else []),
                                    *(['--regimes', regimes] if regimes else []), *mode_args], root=self.root)
        run = sorted((self.root / RUN_A_REL).parent.glob(f'*-{label}'))[-1]
        return code, run

    def test_a_cell_records_frequency_and_temperature_beside_it_and_in_the_csv(self):
        # #119: the observer names where the samples come from, the row's manifest says what they
        # were, the CSV carries the campaign's declared columns, and the page states both.
        code, run = self._record_with_frequency('freq', min_freq=2_500_000)
        self.assertEqual(code, 0)
        manifest = campaign.load(run / 'run.yaml')
        record = manifest['threads']['frequency']
        self.assertEqual(record['interval_s'], frequency.DEFAULT_INTERVAL_S)
        self.assertTrue(record['ok'])
        self.assertIs(record['frequency_below_floor'], False)
        self.assertEqual(record['below_floor_cells'], [])
        row = record['rows']['1']
        self.assertEqual(row['cpus'], '0')
        self.assertEqual(row['observer_cpus'], '1-7')
        self.assertIs(row['unobserved'], False)
        self.assertEqual(row['min_freq_khz'], 2_500_000)
        self.assertEqual(row['freq_khz'], {'min': 3_000_000, 'median': 3_000_000.0, 'mean': 3_000_000.0})
        self.assertEqual(row['temp_max_c'], 47.5)
        self.assertEqual(row['sample_count'], 1)
        self.assertEqual(row['samples'], ['run0-small-1t.freq.csv'])
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['problems'], [])
        sidecar = run / 'run0-small-1t.freq.csv'
        self.assertTrue(sidecar.is_file())
        with open(sidecar, newline='') as handle:
            samples = list(csv.DictReader(handle))
        self.assertEqual([(s['sample'], s['cpu'], s['freq_khz'], s['temp_max_c'])
                          for s in samples], [('0', '0', '3000000', '47.5')])
        with open(run / 'run0-small-1t.csv', newline='') as handle:
            cells = list(csv.DictReader(handle))
        self.assertEqual({cell['freq_min_khz'] for cell in cells}, {'3000000'})
        self.assertEqual({cell['freq_mean_khz'] for cell in cells}, {'3000000.0'})
        self.assertEqual({cell['temp_c'] for cell in cells}, {'47.5'})
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn(f'CPU frequency / temperature: sampled every {frequency.DEFAULT_INTERVAL_S:g} s', report)
        self.assertIn('observer `1-7`', report)
        self.assertIn('min 3000000 kHz, mean 3000000.0 kHz, median 3000000.0 kHz', report)
        self.assertIn('max 47.5 °C', report)

    def test_legacy_protocol_is_refused_before_any_cell(self):
        with mock.patch.object(frequency, 'script_identity', side_effect=ValueError('requires boundary protocol b1')):
            with self.assertRaisesRegex(SystemExit, r'^ERROR: /.*profiles\.yaml: requires boundary protocol b1$'):
                self._record_with_frequency('legacy')
        frequency.run_pinned.assert_not_called()
        with mock.patch.object(frequency, 'script_identity', side_effect=REAL_SCRIPT_IDENTITY):
            with self.assertRaises(SystemExit) as raised:
                self._record_with_frequency('legacy-real')
        message = str(raised.exception)
        self.assertEqual(message.count('boundary protocol b1'), 1, message)
        self.assertEqual(message.count('profiles.yaml'), 1, message)

    def test_boundary_failure_aborts_with_a_cell_named_error(self):
        with mock.patch.object(frequency, 'run_pinned', side_effect=RuntimeError('no accepted window')):
            with self.assertRaisesRegex(SystemExit, r'ERROR: cell run0-small-1t, /.*no accepted window'):
                self._record_with_frequency('bad-boundary')

    def test_exec_oserror_exits_cleanly_through_record_run_error_path(self):
        real_run = subprocess.run
        missing = self.root / 'missing-pinned.sh'

        def run(args, *, sampler, env, **kwargs):
            with mock.patch.object(frequency.subprocess, 'run', real_run):
                return REAL_RUN_PINNED([str(missing)], sampler=sampler, env=env, **kwargs)

        with mock.patch.object(frequency, 'run_pinned', side_effect=run):
            with self.assertRaisesRegex(
                SystemExit, r'ERROR: cell run0-small-1t, /.*run aborted without publication'
            ):
                self._record_with_frequency('exec-oserror')

    def test_shell_protocol_failure_aborts_without_archiving_cells(self):
        real_run = subprocess.run
        script = self.root / 'broken-pinned.sh'
        cases = (
            (74, ()),
            (74, ('start', 'stop')),
            (74, ('start', 'stop', 'discard', 'start', 'stop')),
            (9, ()),
        )
        for index, (status, markers) in enumerate(cases):
            with self.subTest(status=status, markers=markers):
                script.write_text('#!/bin/bash\n# boundary-protocol: b1\n'
                                  + ''.join(f'printf "{marker}\\n" >&$PINNED_BOUNDARY_FD\n'
                                            'read -r ack <&$PINNED_BOUNDARY_FD\n'
                                            for marker in markers)
                                  + f'exit {status}\n')
                script.chmod(0o755)

                def run(args, *, sampler, env, **kwargs):
                    with mock.patch.object(frequency.subprocess, 'run', real_run):
                        return REAL_RUN_PINNED([str(script)], sampler=sampler, env=env, **kwargs)

                label = f'protocol-exit-{status}-{index}'
                with mock.patch.object(frequency, 'run_pinned', side_effect=run):
                    with mock.patch.object(record_run, 'failed_cell') as archive:
                        with self.assertRaisesRegex(
                            SystemExit,
                            rf'cell run0-small-1t, .*protocol b1 failed: exit {status} without accept/discard record',
                        ):
                            self._record_with_frequency(label)
                        archive.assert_not_called()
                runs = list((self.root / RUN_A_REL).parent.glob(f'*-{label}'))
                self.assertTrue(runs)
                for run_dir in runs:
                    self.assertFalse((run_dir / 'run.yaml').exists())
                    self.assertEqual(list(run_dir.glob('*.freq.csv')), [])

    def test_measured_command_nonzero_exit_archives_failed_cell_instead_of_aborting(self):
        real_run = subprocess.run
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        script = self.root / 'fake-pinned-exit9.sh'
        script.write_text(f'''#!/bin/bash
# boundary-protocol: b1
printf "start\\n" >&$PINNED_BOUNDARY_FD
read -r ack <&$PINNED_BOUNDARY_FD
if [[ "$(basename "$PINNED_CSV")" == "run0-small-1t.csv" ]]; then
    printf "stop\\n" >&$PINNED_BOUNDARY_FD
    read -r ack <&$PINNED_BOUNDARY_FD
    printf "discard\\n" >&$PINNED_BOUNDARY_FD
    read -r ack <&$PINNED_BOUNDARY_FD
    echo "harness cell error" >&2
    exit 9
fi
sleep 0.08
cp "{source_csv}" "$PINNED_CSV"
printf "stop\\n" >&$PINNED_BOUNDARY_FD
read -r ack <&$PINNED_BOUNDARY_FD
printf "accept\\n" >&$PINNED_BOUNDARY_FD
read -r ack <&$PINNED_BOUNDARY_FD
exit 0
''')
        script.chmod(0o755)

        def run(args, *, sampler, env, **kwargs):
            sampler.interval = 0.02
            with mock.patch.object(frequency.subprocess, 'run', real_run):
                return REAL_RUN_PINNED([str(script)], sampler=sampler, env=env, **kwargs)

        with mock.patch.object(frequency, 'run_pinned', side_effect=run):
            code, run_dir = self._record_with_frequency('cmd-exit-9', min_freq=2_500_000, aa=2)
        self.assertEqual(code, 0)
        manifest = campaign.load(run_dir / 'run.yaml')
        self.assertEqual(manifest['result_files'], ['run1-small-1t.csv'])
        (cell,) = manifest['failed_cells']
        self.assertEqual((cell['cell'], cell['repeat'], cell['threads'], cell['status'], cell['kind']),
                         ('run0-small-1t', 0, 1, 9, 'exit'))
        self.assertEqual(validate_run.validate(str(run_dir / 'run.yaml')), [])

    def test_measured_command_exit_74_refuses_run_as_guard_verdict_not_protocol_failure(self):
        real_run = subprocess.run
        script = self.root / 'fake-pinned-exit74.sh'
        script.write_text('''#!/bin/bash
# boundary-protocol: b1
printf "start\\n" >&$PINNED_BOUNDARY_FD
read -r ack <&$PINNED_BOUNDARY_FD
printf "stop\\n" >&$PINNED_BOUNDARY_FD
read -r ack <&$PINNED_BOUNDARY_FD
printf "discard\\n" >&$PINNED_BOUNDARY_FD
read -r ack <&$PINNED_BOUNDARY_FD
echo "harness io error" >&2
exit 74
''')
        script.chmod(0o755)

        def run(args, *, sampler, env, **kwargs):
            sampler.interval = 0.02
            with mock.patch.object(frequency.subprocess, 'run', real_run):
                return REAL_RUN_PINNED([str(script)], sampler=sampler, env=env, **kwargs)

        with mock.patch.object(frequency, 'run_pinned', side_effect=run):
            with mock.patch.object(record_run, 'failed_cell') as archive:
                with self.assertRaises(SystemExit) as ctx:
                    self._record_with_frequency('cmd-exit-74', min_freq=2_500_000, aa=2)
                archive.assert_not_called()
        msg = str(ctx.exception)
        self.assertIn('ERROR: run refused (exit 74)', msg)
        self.assertNotIn('protocol b1 failed', msg)
        self.assertNotIn('boundary evidence is invalid', msg)

    def test_zero_sample_cells_are_recorded_unmeasured_and_not_published(self):
        def no_samples(args, *, sampler, env, **kwargs):
            return subprocess.run(args, env=env, **kwargs)

        with mock.patch.object(frequency, 'run_pinned', side_effect=no_samples):
            code, run = self._record_with_frequency('zero-samples', min_freq=2_900_000)
        self.assertEqual(code, 79)  # measured-not-accepted (#186)
        manifest = campaign.load(run / 'run.yaml')
        row = manifest['threads']['frequency']['rows']['1']
        self.assertEqual(row['status'], 'unmeasured')
        self.assertEqual(row['sample_count'], 0)
        self.assertEqual(row['cell_measurements'][0]['status'], 'unmeasured')
        self.assertEqual(row['pinned_script']['protocol'], 'b1')
        self.assertTrue(pathlib.Path(row['pinned_script']['path']).is_absolute())
        self.assertEqual(len(row['pinned_script']['sha256']), 64)
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        self.assertIn('no measurement produced', '\n'.join(report_run.frequency_lines(manifest)))
        manifest.pop('local_commits_allowed', None)
        (run / 'run.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        with self.assertRaisesRegex(SystemExit, 'min_freq_khz'):
            publish_report.main([str(run)], root=self.root)

    def test_a_row_below_the_declared_min_freq_is_recorded_and_published(self):
        # #153: a frequency sample below the floor is recorded (not failed), emits one WARNING
        # line on stderr, exits 0, validates, and is allowed to publish.
        with contextlib.redirect_stderr(io.StringIO()) as err:
            code, run = self._record_with_frequency('slow', min_freq=3_100_000)
        self.assertEqual(code, 0)
        warning_lines = [line for line in err.getvalue().splitlines()
                         if line.startswith('WARNING: sampled CPU frequency fell below floor')]
        self.assertEqual(len(warning_lines), 1, err.getvalue())
        self.assertNotIn('ERROR: frequency evidence', err.getvalue())
        manifest = campaign.load(run / 'run.yaml')
        record = manifest['threads']['frequency']
        self.assertIs(record['ok'], True)
        self.assertIs(record['frequency_below_floor'], True)
        self.assertEqual(record['below_floor_count'], 1)
        self.assertEqual(record['min_freq_khz'], 3_100_000)
        self.assertEqual(record['freq_khz'], {'min': 3_000_000, 'median': 3_000_000.0, 'mean': 3_000_000.0})
        self.assertEqual(record['below_floor_cells'], [{
            'cell': 'run0-small-1t',
            'round': 0,
            'threads': 1,
            'min_freq_khz': 3_100_000,
            'below_floor_count': 1,
            'sample_count': 1,
            'freq_khz': {'min': 3_000_000, 'median': 3_000_000.0, 'mean': 3_000_000.0},
        }])
        row = record['rows']['1']
        self.assertEqual(row['status'], 'below_min_freq')
        self.assertIs(row['frequency_below_floor'], True)
        self.assertEqual(row['below_floor_count'], 1)
        self.assertIs(row['cell_measurements'][0]['frequency_below_floor'], True)
        self.assertEqual(row['cell_measurements'][0]['below_floor_count'], 1)
        self.assertTrue(row['problems'])
        self.assertIn('3100000', row['problems'][0])
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        # Removing local_commits_allowed verifies publish_report accepts recorded below_min_freq.
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn('recorded; run kept', report)
        self.assertNotIn('it is not published', report)
        manifest_path = run / 'run.yaml'
        probe = campaign.load(manifest_path)
        probe.pop('local_commits_allowed', None)
        manifest_path.write_text(yaml.safe_dump(probe, sort_keys=False))
        self.assertEqual(publish_report.main([str(run)], root=self.root), 0)

    def test_a_pin_error_is_recorded_once_per_row_not_once_per_cell(self):
        with mock.patch.object(frequency.os, 'sched_setaffinity',
                               side_effect=OSError('affinity not permitted')):
            code, run = self._record_with_frequency('pin', aa=2)
        self.assertEqual(code, 0)
        record = campaign.load(run / 'run.yaml')['threads']['frequency']
        row = record['rows']['1']
        self.assertEqual(row['cells'], 2)
        self.assertEqual(row['sample_count'], 2)
        self.assertEqual(row['observer_source'].count('could not be pinned'), 1)

    def test_the_recorded_interval_is_the_samplers_not_the_module_default(self):
        original = frequency.Sampler

        def fast_sampler(*args, **kwargs):
            kwargs['interval'] = 0.25
            return original(*args, **kwargs)

        with mock.patch.object(frequency, 'Sampler', side_effect=fast_sampler):
            code, run = self._record_with_frequency('interval')
        self.assertEqual(code, 0)
        record = campaign.load(run / 'run.yaml')['threads']['frequency']
        self.assertEqual(record['interval_s'], 0.25)

    def test_a_filter_that_leaves_no_cell_stops_before_a_run_is_recorded(self):
        with self.assertRaisesRegex(SystemExit, 'nothing would be measured'):
            self._record_with_frequency('empty', regimes='no-such-regime')

    def test_absent_cpufreq_requires_opt_in_and_marks_diagnostic_rows(self):
        empty = pathlib.Path(self.tmp.name) / 'no-cpufreq'
        with self.assertRaisesRegex(SystemExit, '^2$'):
            self._record_with_frequency('refused', sysfs=empty)
        self.assertFalse(list((self.root / RUN_A_REL).parent.glob('*-refused')))
        cpuinfo = empty / 'cpuinfo'
        empty.mkdir()
        cpuinfo.write_text('processor : 0\ncpu MHz : 1996.154\n')
        mode = 'unrecorded-cpufreq'
        with mock.patch.object(frequency, 'PROC_CPUINFO', cpuinfo):
            code, run = self._record_with_frequency('opt-in', sysfs=empty, mode_args=['--mode', mode])
        self.assertEqual(code, 0)
        manifest = campaign.load(run / 'run.yaml')
        self.assertEqual(manifest['mode'], mode)
        self.assertIs(manifest['diagnostic_only'], True)
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        with self.assertRaisesRegex(SystemExit, 'diagnostic_only'):
            publish_report.main([str(run)], root=self.root)
        for path in run.glob('run*.csv'):
            with path.open(newline='') as handle:
                for row in csv.DictReader(handle):
                    self.assertEqual(row['mode'], mode)
                    if path.name.endswith('.freq.csv'):
                        self.assertEqual(row['proc_cpuinfo_mhz'], '1996.154')
                        self.assertEqual(row['freq_khz'], '')

    def test_diagnostic_mode_refuses_boost_on_and_non_performance_governor(self):
        sysfs = pathlib.Path(self.tmp.name) / 'boost-on'
        no_turbo = sysfs / frequency.CPU / 'intel_pstate/no_turbo'
        no_turbo.parent.mkdir(parents=True)
        no_turbo.write_text('0\n')
        with self.assertRaisesRegex(SystemExit, 'boost/turbo is on'):
            self._record_with_frequency('boost-refused', sysfs=sysfs,
                                        mode_args=['--mode', 'unrecorded-cpufreq'])
        self.assertFalse(list((self.root / RUN_A_REL).parent.glob('*-boost-refused')))
        # A readable governor other than performance is refused; performance plus turbo off
        # needs neither refusal nor a diagnostic marker.
        gov_root = pathlib.Path(self.tmp.name) / 'governor'
        governor = gov_root / frequency.CPU / 'cpu0/cpufreq/scaling_governor'
        governor.parent.mkdir(parents=True)
        governor.write_text('powersave\n')
        no_turbo = gov_root / frequency.CPU / 'intel_pstate/no_turbo'
        no_turbo.parent.mkdir(parents=True)
        no_turbo.write_text('1\n')
        refusals, diagnostic = record_run.power_gate(gov_root)
        self.assertTrue(any("governor is 'powersave'" in reason for reason in refusals), refusals)
        self.assertEqual(diagnostic, [])
        governor.write_text('performance\n')
        self.assertEqual(record_run.power_gate(gov_root), ([], []))

    def test_missing_frequency_files_are_null_and_the_run_still_validates(self):
        empty = pathlib.Path(self.tmp.name) / 'no-sysfs'
        (empty / frequency.CPU / 'cpu0/cpufreq').mkdir(parents=True)
        code, run = self._record_with_frequency('nosysfs', sysfs=empty)
        self.assertEqual(code, 0)
        row = campaign.load(run / 'run.yaml')['threads']['frequency']['rows']['1']
        self.assertEqual(row['status'], 'ok')
        self.assertIsNone(row['freq_khz'])
        self.assertIsNone(row['temp_max_c'])
        self.assertEqual(row['sample_count'], 1)
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        with open(run / 'run0-small-1t.csv', newline='') as handle:
            cell = next(csv.DictReader(handle))
        self.assertEqual(cell['freq_min_khz'], '')
        self.assertEqual(cell['temp_c'], '')

    def test_ragged_cell_csv_warns_on_stderr_when_skipping_row_sample_annotation(self):
        # #131(3) / #132 note 6: a ragged cell CSV is skipped rather than crashing, and the warning
        # names the CSV once per run, not once per cell (two process sets print one line here).
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        self._profile_with_frequency_row()
        ragged_body = 'row,total_ms\nmul,1.5,extra\n'

        def process(args, **kwargs):
            if '--csv' in args:
                pathlib.Path(args[args.index('--csv') + 1]).write_text(ragged_body)
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance',
                                               stderr='')

        with contextlib.ExitStack() as stack, contextlib.redirect_stderr(io.StringIO()) as err:
            for patch in self._record_patches(original, pin):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(record_run, 'l3_domain', return_value={0}))
            stack.enter_context(mock.patch.object(record_run, 'online_cpus',
                                                  return_value=set(range(16))))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1',
                                    '--aa', '2',
                                    '--label', 'ragged', '--allow-local-commits'], root=self.root)
        self.assertEqual(code, 0)
        run = sorted((self.root / RUN_A_REL).parent.glob('*-ragged'))[-1]
        for rep in (0, 1):
            self.assertEqual((run / f'run{rep}-small-1t.csv').read_text(), ragged_body)
        stderr = err.getvalue()
        self.assertEqual(stderr.count('WARNING: skipped row-sample annotation'), 1, stderr)
        # The count is the number of distinct names the same line lists (#135 review 4).
        self.assertIn('WARNING: skipped row-sample annotation for 2 cell CSV(s) (empty or ragged); '
                      'declared row_samples.columns were not added: '
                      'run0-small-1t.csv, run1-small-1t.csv', stderr)
        self.assertIn('2 cell CSV(s)', stderr)
        self.assertIn('run0-small-1t.csv', stderr)
        self.assertIn('run1-small-1t.csv', stderr)

    def test_the_row_sample_warning_is_printed_once_before_a_source_abort(self):
        # #135 review 5: between process sets the recorder re-checks its sources; a moved source
        # aborts the run, and the aggregated warning is printed before that abort, once, and not
        # again after the loop. `sources_moved()` only reports anything under timing v2, so this
        # runs the fixture under a v2 declaration with the v2 admission (clean toolkit and
        # harness source, a hashable binary) held at "clean".
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        self._profile_with_frequency_row()
        (self.root / 'fixturebench').write_bytes(b'fixture binary\n')     # v2 hashes it
        ragged_body = 'row,total_ms\nmul,1.5,extra\n'

        def process(args, **kwargs):
            if '--csv' in args:
                pathlib.Path(args[args.index('--csv') + 1]).write_text(ragged_body)
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance',
                                               stderr='')

        class V2:
            """The fixture descriptor with a v2 timing declaration, everything else unchanged."""
            def __init__(self, inner):
                self._inner = inner

            def get(self, key, default=None):
                return {'version': 2} if key == 'timing' else self._inner.get(key, default)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        inner = descriptor.current()
        with contextlib.ExitStack() as stack, contextlib.redirect_stderr(io.StringIO()) as err:
            for patch in self._record_patches(original, pin):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(record_run.descriptor, 'current',
                                                  return_value=V2(inner)))
            stack.enter_context(mock.patch.object(record_run, 'toolkit_identity',
                                                  return_value={'commit': 'toolkit-commit',
                                                                'dirty': False,
                                                                'measured_path': str(self.root)}))
            stack.enter_context(mock.patch.object(record_run, 'sh', return_value=subprocess.CompletedProcess(
                [], 0, stdout='', stderr='')))
            stack.enter_context(mock.patch.object(record_run, 'online_cpus',
                                                  return_value=set(range(16))))
            stack.enter_context(mock.patch.object(record_run, 'source_changed', return_value=True))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            with self.assertRaises(SystemExit) as stop:
                record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1',
                                 '--aa', '3', '--reps', '2',
                                 '--label', 'moved', '--allow-local-commits'], root=self.root)
        self.assertEqual(stop.exception.code, 1)
        stderr = err.getvalue()
        self.assertEqual(stderr.count('WARNING: skipped row-sample annotation'), 1, stderr)
        # Only process set 0 ran, so the warning names its one CSV and counts one.
        self.assertIn('WARNING: skipped row-sample annotation for 1 cell CSV(s) (empty or ragged); '
                      'declared row_samples.columns were not added: run0-small-1t.csv', stderr)
        self.assertNotIn('run1-small-1t.csv', stderr)
        self.assertIn('ERROR: recording stopped after process set 0', stderr)
        self.assertLess(stderr.index('WARNING: skipped row-sample annotation'),
                        stderr.index('ERROR: recording stopped'))

    def test_a_row_whose_cells_all_failed_does_not_trip_min_freq_khz(self):
        # #126 item 6: when a row loses all its cells under a declared min_freq_khz, the failure
        # belongs to failed_cells, not to a spurious "did not hold the profile's frequency floor".
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        profiles = self.root / 'benchmarks/profiles.yaml'
        declared_profiles = yaml.safe_load(profiles.read_text())
        declared_profiles['profiles'][0]['thread_rows'] = [
            {'threads': 1, 'measured': '0', 'observer': '2-7'},
            {'threads': 2, 'measured': '0,1', 'observer': '2-7'},
        ]
        declared_profiles['profiles'][0]['min_freq_khz'] = 2_500_000
        profiles.write_text(yaml.safe_dump(declared_profiles))
        suite_path = self.root / SUITE_REL
        declared_suite = yaml.safe_load(suite_path.read_text())
        declared_suite['runs'][0]['threads'] = [1, 2]
        declared_suite['runs'][0]['cpu_sets'] = ['0', '0,1']
        suite_path.write_text(yaml.safe_dump(declared_suite))

        def process(args, **kwargs):
            if '--csv' in args:
                csv_path = pathlib.Path(args[args.index('--csv') + 1])
                if csv_path.name.endswith('-2t.csv'):
                    return subprocess.CompletedProcess(args, 1, stdout='', stderr='boom\n')
                shutil.copyfile(source_csv, csv_path)
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance',
                                               stderr='')

        with contextlib.ExitStack() as stack:
            for patch in self._record_patches(original, pin):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(record_run, 'l3_domain', return_value={0, 1}))
            stack.enter_context(mock.patch.object(record_run, 'online_cpus',
                                                  return_value=set(range(16))))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1,2',
                                    '--label', 'failrow', '--allow-local-commits'], root=self.root)
        run = sorted((self.root / RUN_A_REL).parent.glob('*-failrow'))[-1]
        self.assertEqual(code, 0)
        manifest = campaign.load(run / 'run.yaml')
        self.assertEqual([c['cell'] for c in manifest['failed_cells']], ['run0-small-2t'])
        record = manifest['threads']['frequency']
        self.assertTrue(record['ok'])
        row2 = record['rows']['2']
        self.assertEqual((row2['cells'], row2['sample_count'], row2['status'], row2['problems']),
                         (0, 0, 'ok', []))
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn('2T: no successful cell', report)
        self.assertNotIn("below its profile's `min_freq_khz`", report)
        # Contrast: a row whose cell succeeded on a host with unreadable sysfs still trips unmeasured.
        empty = pathlib.Path(self.tmp.name) / 'no-sysfs-guard'
        (empty / frequency.CPU / 'cpu0/cpufreq').mkdir(parents=True)
        code_unmeasured, run_unmeasured = self._record_with_frequency(
            'unmeasured', min_freq=2_500_000, sysfs=empty)
        self.assertEqual(code_unmeasured, 79)  # measured-not-accepted (#186)
        unmeasured_record = campaign.load(run_unmeasured / 'run.yaml')['threads']['frequency']
        self.assertIs(unmeasured_record['ok'], False)
        self.assertEqual(unmeasured_record['rows']['1']['status'], 'unmeasured')

    def test_a_manifest_recorded_before_frequency_is_absent_not_null_and_still_valid(self):
        run = self.root / RUN_A_REL
        manifest = campaign.load(run / 'run.yaml')
        self.assertNotIn('frequency', manifest['threads'])
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        self.assertNotIn('CPU frequency / temperature', (run / 'report.md').read_text())

    def test_coverage_is_judged_against_the_profiles_own_thread_rows(self):
        # `profile_threads` gives one profile its own budgets. The recorder writes
        # `covers_declared_suite` against those (threads_for), so the validator has to read the same
        # set: against the suite's common `threads` a complete run on that profile was told its
        # `covers_declared_suite` should be False, and failed validation after the measurement.
        run = self.root / RUN_A_REL
        manifest = campaign.load(run / 'run.yaml')
        suite = campaign.load(self.root / SUITE_REL)
        spec = suite['runs'][0]
        spec['threads'] = [1, 2, 4]
        spec['profile_threads'] = {manifest['target_profile']: list(manifest['threads']['counts'])}
        manifest['run_spec']['covers_declared_suite'] = True

        errors = []
        validate_run.check_declaration(manifest, suite, spec, errors)
        self.assertFalse([e for e in errors if 'covers_declared_suite' in e or 'threads.counts' in e], errors)

        # still a check, not a rubber stamp: a row the profile does not declare is refused, and a run
        # that omits one of the profile's rows no longer claims to cover the suite.
        wrong = copy.deepcopy(manifest)
        wrong['threads']['counts'] = [2]
        errors = []
        validate_run.check_declaration(wrong, suite, spec, errors)
        self.assertTrue(any('threads.counts contains 2' in e for e in errors), errors)
        spec['profile_threads'][manifest['target_profile']] = list(manifest['threads']['counts']) + [8]
        errors = []
        validate_run.check_declaration(manifest, suite, spec, errors)
        self.assertTrue(any('covers_declared_suite should be False' in e for e in errors), errors)

    def _record_with_cells(self, fail, *, marker=True, aa=2, status=1):
        """Record the fixture `aa` times, with the timing cells in `fail` (repeat numbers) failing.

        A failing cell behaves as `pinned.sh` does (#163): it exits 76 after archiving both streams
        and naming the archive on a `cell failed:` line (`marker=False` is a protocol script that
        predates that and leaves the recorder to archive). Returns (exit code or SystemExit, run dir).
        """
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        seen = []

        def process(args, **kwargs):
            if '--csv' in args:
                csv_path = pathlib.Path(args[args.index('--csv') + 1])
                seen.append(csv_path.name)
                repeat = int(csv_path.name[3])
                if repeat in fail:
                    stderr = 'guard: idle\nchild stderr: out of memory\n'
                    if marker:
                        archive = csv_path.parent / (csv_path.name + '.failed.AbC123')
                        archive.mkdir()
                        (archive / 'command.stdout').write_text('child stdout\n')
                        (archive / 'command.stderr').write_text('child stderr: out of memory\n')
                        kind = 'signal' if status > 128 else 'exit'
                        stderr += f'pinned.sh: cell failed: status={status} kind={kind} archive={archive}\n'
                    csv_path.write_text('partial,row\n')
                    return subprocess.CompletedProcess(args, 76 if marker else status, stdout='child stdout\n',
                                                       stderr=stderr)
                shutil.copyfile(source_csv, csv_path)
            elif 'campaign_toolkit.report_run' in args:
                (pathlib.Path(args[args.index('--run-dir') + 1]) / 'report.md').write_text('probe\n')
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

        with contextlib.ExitStack() as stack:
            for p in self._record_patches(original, pin):
                stack.enter_context(p)
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            stack.enter_context(mock.patch.object(descriptor, 'run_module',
                                                  return_value=subprocess.CompletedProcess([], 0, '', '')))
            try:
                code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', 'fail',
                                        '--aa', str(aa), '--allow-local-commits'], root=self.root)
            except SystemExit as exit_:
                code = exit_
        runs = sorted((self.root / RUN_A_REL).parent.glob('*-fail'))
        return code, (runs[-1] if runs else None), seen

    def test_a_failed_cell_is_recorded_and_the_run_continues(self):
        code, run, seen = self._record_with_cells({0})
        self.assertEqual(code, 0)
        self.assertEqual(seen, ['run0-small-1t.csv', 'run1-small-1t.csv'], 'the next cell still ran')
        manifest = campaign.load(run / 'run.yaml')
        self.assertEqual(manifest['result_files'], ['run1-small-1t.csv'])
        (cell,) = manifest['failed_cells']
        self.assertEqual((cell['cell'], cell['repeat'], cell['threads'], cell['status'], cell['kind']),
                         ('run0-small-1t', 0, 1, 1, 'exit'))
        archive = run / cell['archive']
        self.assertIn('child stdout', (archive / 'command.stdout').read_text())
        self.assertIn('out of memory', (archive / 'command.stderr').read_text())
        self.assertFalse((run / 'run0-small-1t.csv').exists(), 'a failed cell leaves no result file')
        self.assertEqual(len(list(run.glob('*.failed*'))), 1, 'one archive per failure, no hidden retry')
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn('FAILED cells', report)
        self.assertIn('run0-small-1t', report)
        self.assertIn('not `n/a`', report)
        self.assertIn('Incomplete: process set(s) 0', report)
        suite = campaign.load(self.root / SUITE_REL)
        self.assertNotEqual(campaign.coverage_of(suite, manifest), 'full', 'a failed cell is never full coverage')

    def test_a_recorder_archives_the_streams_itself_for_an_older_protocol_script(self):
        code, run, seen = self._record_with_cells({1}, marker=False)
        self.assertEqual(code, 0)
        manifest = campaign.load(run / 'run.yaml')
        (cell,) = manifest['failed_cells']
        archive = run / cell['archive']
        self.assertIn('child stdout', (archive / 'command.stdout').read_text())
        self.assertIn('out of memory', (archive / 'command.stderr').read_text())
        self.assertEqual(cell['status'], 1)

    def test_a_signal_death_is_told_apart_from_an_exit_status(self):
        code, run, seen = self._record_with_cells({0}, status=137)
        (cell,) = campaign.load(run / 'run.yaml')['failed_cells']
        self.assertEqual((cell['kind'], cell['status'], cell['signal'], cell['signal_name']), ('signal', 137, 9, 'SIGKILL'))
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        report_run.main(['--run-dir', str(run)], root=self.root)
        self.assertIn('killed by signal 9 (SIGKILL), status 137', (run / 'report.md').read_text())
        self.assertIn('OOM killer', (run / 'report.md').read_text())

    def test_a_negative_returncode_from_python_is_a_signal_too(self):
        # an exec'd command (the unpinned path) killed by SIGKILL reaches subprocess.run as -9
        code, run, seen = self._record_with_cells({0}, marker=False, status=-9)
        self.assertEqual(code, 0)
        (cell,) = campaign.load(run / 'run.yaml')['failed_cells']
        self.assertEqual((cell['status'], cell['kind'], cell['signal']), (137, 'signal', 9))
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])

    def test_a_failed_cell_archive_has_to_be_inside_the_run_directory(self):
        code, run, seen = self._record_with_cells({0})
        manifest = campaign.load(run / 'run.yaml')
        for archive in ('/etc', '../elsewhere', 'missing.failed'):
            broken = copy.deepcopy(manifest)
            broken['failed_cells'][0]['archive'] = archive
            (run / 'run.yaml').write_text(yaml.safe_dump(broken))
            self.assertTrue(any('archive' in e for e in validate_run.validate(str(run / 'run.yaml'))), archive)
        broken = copy.deepcopy(manifest)
        broken['failed_cells'].append(dict(broken['failed_cells'][0]))
        (run / 'run.yaml').write_text(yaml.safe_dump(broken))
        self.assertTrue(any('twice' in e for e in validate_run.validate(str(run / 'run.yaml'))))

    def test_trend_keeps_the_complete_groups_of_a_run_that_lost_a_cell(self):
        # review of #96: with aa == 1 a lost cell must not delete the points of groups that lost nothing
        from campaign_toolkit import trend
        run = self.root / RUN_A_REL
        manifest = campaign.load(run / 'run.yaml')
        self.assertGreater(len(trend.points_from_run(run)), 0)
        manifest['failed_cells'] = [{'cell': 'run0-other-1t', 'regime': 'other', 'threads': 1, 'repeat': 0,
                                     'status': 1, 'kind': 'exit', 'archive': 'run0-other-1t.failed'}]
        (run / 'run.yaml').write_text(yaml.safe_dump(manifest))
        self.assertGreater(len(trend.points_from_run(run)), 0)

    def test_every_cell_failing_stops_the_run(self):
        code, run, seen = self._record_with_cells({0, 1})
        self.assertIsInstance(code, SystemExit)
        self.assertRegex(str(code), r'all 2 timing cell\(s\) failed')
        self.assertEqual(seen, ['run0-small-1t.csv', 'run1-small-1t.csv'])
        self.assertTrue(run is None or not (run / 'run.yaml').exists(), 'nothing is recorded')

    def _record_with_allocation(self, sidecar, label, numa=None, profile_placement=None):
        """Record the fixture's 1T row with `measured.require_allocation` on, the harness writing
        `sidecar` (a dict, or None for none at all) beside every CSV. Returns (exit code, run dir)."""
        campaign_yaml = self.root / 'benchmarks/campaign.yaml'
        declared = yaml.safe_load(campaign_yaml.read_text())
        declared['measured']['require_allocation'] = True
        campaign_yaml.write_text(yaml.safe_dump(declared))
        if profile_placement:
            profiles_yaml = self.root / 'benchmarks/profiles.yaml'
            profiles = yaml.safe_load(profiles_yaml.read_text())
            for entry in profiles['profiles']:
                if isinstance(entry, dict) and entry.get('name') == 'fixture-cpu':
                    entry['placement'] = profile_placement
            profiles_yaml.write_text(yaml.safe_dump(profiles))
        descriptor.set_root(self.root)
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        published = []

        def process(args, **kwargs):
            if '--csv' in args:
                csv_path = args[args.index('--csv') + 1]
                shutil.copyfile(source_csv, csv_path)
                if sidecar is not None:
                    pathlib.Path(csv_path + '.affinity').write_text(
                        ''.join(f'{k}: {v}\n' for k, v in sidecar.items()))
            elif 'campaign_toolkit.report_run' in args:
                directory = pathlib.Path(args[args.index('--run-dir') + 1])
                report_run.main(['--run-dir', str(directory)], root=self.root)
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

        def module(name, args, **kwargs):
            if name == 'publish_report':
                published.append(args)
            return subprocess.CompletedProcess(args, 0, stdout='', stderr='')

        with contextlib.ExitStack() as stack, contextlib.redirect_stderr(io.StringIO()) as err:
            for patch in self._record_patches(original, pin):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(record_run.hostinfo, 'numa_layout', return_value=numa))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            stack.enter_context(mock.patch.object(descriptor, 'run_module', side_effect=module))
            # The repository's own publication path is the recorder's last step; calling it
            # without --no-publish shows whether the recorder reached it.
            code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', label],
                                   root=self.root)
        self.published = published
        self.stderr = err.getvalue()
        return code, sorted((self.root / RUN_A_REL).parent.glob(f'*-{label}'))[-1]

    def test_declared_rows_against_require_allocation_are_recorded_and_not_published(self):
        """colmat-benchmark#176: `require_allocation: true` with a profile that says nothing about placement
        means `allocated`; a sidecar that says `declared` fails the run and `publish_report` is never reached."""
        code, run = self._record_with_allocation(
            {'observed_cpus': '0', 'cpu_count': 1, 'threads': 1, 'placement': 'declared'}, 'alloc-declared')
        self.assertNotEqual(code, 0)
        self.assertEqual(self.published, [])
        manifest = campaign.load(run / 'run.yaml')
        record = manifest['threads']['allocation']
        self.assertEqual(record['required_placement'], 'allocated')
        self.assertIs(record['ok'], False)
        self.assertRegex(record['rows']['1']['problems'][0], r'requires `placement: allocated` but the cells say \[\'declared\'\]')
        with self.assertRaises(SystemExit) as refused:
            publish_report.publish(run)
        self.assertIn('Nothing published', str(refused.exception))

    def test_allocated_rows_against_require_allocation_publish(self):
        code, run = self._record_with_allocation(
            {'observed_cpus': '0', 'cpu_count': 1, 'threads': 1, 'placement': 'allocated'}, 'alloc-allocated')
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(len(self.published), 1)
        self.assertIn('(a) allocated', (run / 'report.md').read_text())
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])

    def test_a_profile_that_withdraws_the_guarantee_requires_declared_and_the_page_says_so(self):
        code, run = self._record_with_allocation(
            {'observed_cpus': '0', 'cpu_count': 1, 'threads': 1, 'placement': 'declared'}, 'alloc-withdrawn',
            profile_placement='declared')
        self.assertEqual(code, 0, self.stderr)
        self.assertIn('(b) declared set', (run / 'report.md').read_text())
        code, run = self._record_with_allocation(
            {'observed_cpus': '0', 'cpu_count': 1, 'threads': 1, 'placement': 'allocated'}, 'alloc-withdrawn-bad',
            profile_placement='declared')
        self.assertNotEqual(code, 0)

    def test_the_cpu_set_the_process_reported_is_recorded_and_printed_next_to_the_thread_count(self):
        code, run = self._record_with_allocation(
            {'observed_cpus': '0', 'cpu_count': 1, 'threads': 1, 'placement': 'allocated'}, 'alloc-ok')
        self.assertEqual(code, 0, self.stderr)
        manifest = campaign.load(run / 'run.yaml')
        row = manifest['threads']['allocation']['rows']['1']
        self.assertEqual((row['placement'], row['declared'], row['recorded'], row['matches_declaration'],
                          row['problems']), ('allocated', '0', '0', True, []))
        self.assertIs(manifest['threads']['allocation']['ok'], True)
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        report = (run / 'report.md').read_text()
        self.assertIn('- CPU allocation: read from Cpus_allowed_list of /proc/self/status', report)
        self.assertIn('1T: **allocated**, process allowed `0` (1 CPUs', report)
        self.assertIn('(CPU 0, allocated, verified in the measured process)', report)
        self.assertNotIn('WARNING', report)
        self.assertEqual(len(self.published), 1, 'a run that measured what it said is published')

    def test_a_row_whose_allocation_differs_from_its_declaration_warns_fails_and_is_not_published(self):
        code, run = self._record_with_allocation(
            {'observed_cpus': '0-3', 'cpu_count': 4, 'threads': 1, 'placement': 'allocated'}, 'alloc-bad')
        self.assertNotEqual(code, 0)
        self.assertEqual(self.published, [], 'a run measuring something other than its label is not published')
        self.assertIn('ERROR: the CPU set the measured processes were given is not the one the rows declare',
                      self.stderr)
        manifest = campaign.load(run / 'run.yaml')
        row = manifest['threads']['allocation']['rows']['1']
        self.assertEqual((row['placement'], row['recorded'], row['matches_declaration']),
                         ('allocated', '0-3', False))
        self.assertIs(manifest['threads']['allocation']['ok'], False)
        report = (run / 'report.md').read_text()
        self.assertIn('**WARNING: declared `0` but the measured process was allowed `0-3`', report)
        self.assertIn('(CPU 0, allocated - NOT AS DECLARED)', report)
        self.assertIn('This run measured something other than its labels; it is not published.', report)
        # A hand-run publication of that directory is refused too.
        with self.assertRaisesRegex(SystemExit, 'threads.allocation.ok is false'):
            publish_report.publish(run)

    def test_a_row_nobody_read_back_is_unverified_and_fails_the_run(self):
        code, run = self._record_with_allocation(None, 'alloc-none')
        self.assertNotEqual(code, 0)
        row = campaign.load(run / 'run.yaml')['threads']['allocation']['rows']['1']
        self.assertEqual((row['cells'], row['recorded'], row['placement']), (0, None, None))
        self.assertIn('unverified', (run / 'report.md').read_text())

    def test_a_campaign_that_does_not_ask_keeps_cpu_sets_as_claims_and_says_so(self):
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        self.assertNotIn('allocation', original['threads'])
        self.assertTrue(any('not recorded' in line for line in report_run.allocation_lines(original)))

    def test_an_older_manifest_is_scored_from_its_committed_affinity_sidecars(self):
        """#102: a run recorded before the judge has no `threads.allocation`, but the sidecars it
        committed are enough for the page to report the placement it actually got, without re-measuring."""
        code, run = self._record_with_allocation(
            {'observed_cpus': '0', 'cpu_count': 1, 'placement': 'allocated'}, 'alloc-sidecars')
        self.assertEqual(code, 0, self.stderr)
        manifest = campaign.load(run / 'run.yaml')
        self.assertIn('allocation', manifest['threads'])
        # The manifest the old recorder wrote: the sidecars are there, the judgement is not.
        del manifest['threads']['allocation']
        (run / 'run.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        self.assertNotIn('allocation', campaign.load(run / 'run.yaml')['threads'],
                         'reading the sidecars must not rewrite the manifest')
        report = (run / 'report.md').read_text()
        self.assertIn('- CPU allocation: read from Cpus_allowed_list of /proc/self/status', report)
        self.assertIn('1T: **allocated**, process allowed `0` (1 CPUs', report)
        self.assertIn('- CPU placement of this dataset: **(a) allocated**', report)
        self.assertIn('(CPU 0, allocated, verified in the measured process)', report)
        self.assertEqual(check_generated.main(['--run', str(run), '--no-index'], root=self.root), 0)

    def _record_patches(self, original, pin, build=None):
        return (mock.patch.object(record_run, 'build', build or mock.Mock(return_value=pin)),
                mock.patch.object(record_run, 'boost_state', return_value={}),
                mock.patch.object(record_run.observer_audit, 'offenders', return_value=([], [], 0)),
                mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}),
                mock.patch.object(record_run, 'git', side_effect=lambda path, *args:
                                  original['library']['commit'] if args[0] == 'rev-parse' else ''),
                mock.patch.object(record_run, 'protocol_script', return_value=descriptor.current().profiles_file),
                mock.patch.object(record_run, 'vendor_identity', return_value={'vendor.name': 'openblas'}),
                mock.patch.object(record_run, 'host_info', return_value=original['host']))

    @unittest.skipUnless(shutil.which('rustc') and shutil.which('cc'), 'the link preflight needs rustc and cc')
    def test_a_library_that_cannot_link_refuses_the_run_before_the_lock_and_the_build(self):
        (self.root / 'benchmarks/link-preflight.yaml').write_text(yaml.safe_dump({'arms': {
            'vendor': {'source': 'fixture', 'search': [], 'libs': ['no_such_library_for_the_fixture']}}}))
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        build = mock.Mock()
        err = io.StringIO()
        with contextlib.ExitStack() as stack, contextlib.redirect_stderr(err):
            for patch in self._record_patches(original, {}, build):
                stack.enter_context(patch)
            with self.assertRaises(SystemExit) as raised:
                record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', 'probe',
                                 '--allow-local-commits'], root=self.root)
        self.assertIn('link preflight failed', str(raised.exception.code))
        self.assertIn('the linker cannot find libno_such_library_for_the_fixture.so', err.getvalue())
        build.assert_not_called()
        self.assertFalse((self.root / 'target/campaign.lock').exists(), 'refused before the lock')

    def test_the_link_preflight_report_is_kept_with_the_run(self):
        (self.root / 'benchmarks/link-preflight.yaml').write_text(yaml.safe_dump({'arms': {
            'vendor': {'source': 'fixture', 'search': [], 'libs': ['c']}}}))
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}

        def process(args, **kwargs):
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            elif 'campaign_toolkit.report_run' in args:
                directory = pathlib.Path(args[args.index('--run-dir') + 1])
                (directory / 'report.md').write_text('probe\n')
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

        child = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout='', stderr=''))
        with contextlib.ExitStack() as stack:
            for patch in self._record_patches(original, pin):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            stack.enter_context(mock.patch('campaign_toolkit.link_preflight.shutil.which', return_value='/usr/bin/true'))
            stack.enter_context(mock.patch.object(descriptor, 'run_module', child))
            code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', 'probe',
                                    '--allow-local-commits'], root=self.root)
        self.assertEqual(code, 0)
        runs = sorted((self.root / RUN_A_REL).parent.glob('*-probe'))
        report = json.loads((runs[-1] / 'link-preflight.json').read_text())
        self.assertTrue(report['ok'])
        self.assertEqual([arm['arm'] for arm in report['arms']], ['vendor'])

    def test_pre_release_is_rejected_for_publication_but_valid_for_comparison(self):
        path = self.root / RUN_A_REL / 'run.yaml'
        manifest = yaml.safe_load(path.read_text())
        self.assertEqual(validate_run.validate(path, check_git=False), [])
        manifest['pre_release'] = True
        path.write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertTrue(any('pre_release: true' in error for error in
                            validate_run.validate(path, check_git=False)))
        self.assertEqual(validate_run.validate(path, check_git=False, allow_pre_release=True), [])
        manifest['pre_release'] = False
        path.write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(validate_run.validate(path, check_git=False), [])

    def test_publish_refuses_pre_release_without_changing_outputs(self):
        run_dir = self.root / RUN_A_REL
        manifest_path = run_dir / 'run.yaml'
        manifest = yaml.safe_load(manifest_path.read_text())
        manifest['pre_release'] = True
        manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
        page = publish_report.page_path(manifest)
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text('existing page')
        index = self.root / 'result/INDEX.md'
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text('existing index')
        with self.assertRaisesRegex(SystemExit, 'pre_release: true'):
            publish_report.publish(run_dir)
        self.assertEqual(page.read_text(), 'existing page')
        self.assertEqual(index.read_text(), 'existing index')

    def test_publish_refuses_a_local_commits_run(self):
        run_dir = self.root / RUN_A_REL
        manifest = yaml.safe_load((run_dir / 'run.yaml').read_text())
        manifest['local_commits_allowed'] = True
        (run_dir / 'run.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        with self.assertRaises(SystemExit) as raised:
            publish_report.publish(run_dir)
        self.assertIn('allow-local-commits', str(raised.exception))

    def test_descriptor_loads(self):
        d = descriptor.load_descriptor(self.root)
        self.assertEqual(d["id"], "fixture-campaign")
        self.assertEqual(d.identities, ["library"])
        self.assertEqual(d.engines["algo-lane"], "algo")
        self.assertEqual(d.vendor_providers, ("openblas",))
        self.assertEqual(d.measured_providers, ("algo",))
        self.assertEqual(len(d.csv_columns), 12)

    def test_v2_toolkit_identity_rejects_distributions_and_enclosing_repos(self):
        identity = record_run.toolkit_identity(self.checkout)
        self.assertEqual(identity['commit'], git(self.checkout, 'rev-parse', 'HEAD'))
        self.assertFalse(identity['dirty'])
        nested = self.checkout / '.venv/lib/site-packages'
        nested.mkdir(parents=True)
        # The old plain rev-parse silently reported the enclosing project's Git.
        self.assertEqual(git(nested, 'rev-parse', '--show-toplevel'), str(self.checkout))
        outside = pathlib.Path(self.tmp.name) / 'site-packages'
        outside.mkdir()
        for root in (nested, outside):
            with self.assertRaisesRegex(SystemExit, 'editable.*Git checkout'):
                record_run.toolkit_identity(root)
        (self.checkout / 'untracked-source').write_text('dirty\n')
        self.assertTrue(record_run.toolkit_identity(self.checkout)['dirty'])

    def _commit_campaign(self):
        (self.root / ".gitignore").write_text("extern/\ntarget/\n")
        (self.root / "Cargo.lock").write_text("# lock\n")
        (self.root / "result").mkdir(exist_ok=True)
        (self.root / "result/INDEX.md").write_text("index\n")
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "campaign")

    def test_recorders_own_outputs_are_not_harness_source(self):
        """A recipe's second recording must not be refused for the first one's published pages."""
        self._commit_campaign()
        d = descriptor.load_descriptor(self.root)
        clean = record_run.harness_source_state(d)
        self.assertEqual(clean, {'dirty': False, 'outputs_dirty': False,
                                 'excluded_outputs': ['data/results', 'result'],
                                 'excluded_sibling_outputs': []})
        # The previous recording: a modified index, a new page, a new run directory.
        (self.root / "result/INDEX.md").write_text("index, now with the first arm\n")
        (self.root / "result/fixture-cpu").mkdir()
        (self.root / "result/fixture-cpu/page.md").write_text("page\n")
        run = self.root / "data/results/fixture-cpu/fixture-kernels/20270101T000000Z"
        run.mkdir(parents=True)
        (run / "run.yaml").write_text("x: 1\n")
        state = record_run.harness_source_state(d)
        self.assertFalse(state['dirty'])
        self.assertTrue(state['outputs_dirty'])
        # A modified tracked output under data/ (not just new files) is an output too.
        git(self.root, "add", "-f", "data/results")
        git(self.root, "commit", "-q", "-m", "run")
        (run / "run.yaml").write_text("x: 2\n")
        self.assertFalse(record_run.harness_source_state(d)['dirty'])

    def test_harness_source_changes_are_still_dirty(self):
        self._commit_campaign()
        d = descriptor.load_descriptor(self.root)
        for rel in ("Cargo.lock", SUITE_REL):
            path = self.root / rel
            original = path.read_text()
            path.write_text(original + "# edited\n")
            self.assertTrue(record_run.harness_source_state(d)['dirty'], rel)
            path.write_text(original)
            self.assertFalse(record_run.harness_source_state(d)['dirty'], rel)
        # Edited source together with a dirty output is still dirty.
        (self.root / "result/INDEX.md").write_text("changed\n")
        (self.root / "Cargo.lock").write_text("# changed\n")
        state = record_run.harness_source_state(d)
        self.assertTrue(state['dirty'] and state['outputs_dirty'])

    def _add_sibling(self, data_dir="data/other", result_dir="result-other"):
        text = (self.root / "benchmarks/campaign.yaml").read_text()
        text = text.replace("data_dir: data/results", f"data_dir: {data_dir}")
        text = text.replace("result_dir: result", f"result_dir: {result_dir}")
        (self.root / "benchmarks/campaign-other.yaml").write_text(text)

    def test_sibling_campaign_outputs_are_not_harness_source(self):
        """A repo with two descriptors: recording one must not dirty the other's harness."""
        self._add_sibling()
        (self.root / "result-other").mkdir()
        (self.root / "result-other/INDEX.md").write_text("index\n")
        self._commit_campaign()
        d = descriptor.load_descriptor(self.root)
        clean = record_run.harness_source_state(d)
        self.assertEqual(clean['excluded_outputs'], ['data/results', 'result'])
        self.assertEqual(clean['excluded_sibling_outputs'], ['data/other', 'result-other'])
        (self.root / "result-other/INDEX.md").write_text("the sibling's recording\n")
        (self.root / "result-other/page.md").write_text("page\n")
        run = self.root / "data/other/run"
        run.mkdir(parents=True)
        (run / "run.yaml").write_text("x: 1\n")
        state = record_run.harness_source_state(d)
        self.assertFalse(state['dirty'])
        self.assertFalse(state['outputs_dirty'])  # this campaign's own outputs only
        (self.root / "Cargo.lock").write_text("# edited\n")
        self.assertTrue(record_run.harness_source_state(d)['dirty'])

    def test_sibling_output_over_own_source_is_not_excluded(self):
        """A sibling declaring this campaign's suites as output cannot hide a suite edit."""
        self._add_sibling(data_dir="benchmarks/suites")
        self._commit_campaign()
        d = descriptor.load_descriptor(self.root)
        self.assertNotIn('benchmarks/suites', record_run.sibling_output_paths(d))
        path = self.root / SUITE_REL
        path.write_text(path.read_text() + "# edited\n")
        self.assertTrue(record_run.harness_source_state(d)['dirty'])

    def test_moved_check_ignores_outputs_but_sees_source_edits(self):
        """Between process sets and at the end: outputs are not 'moved', a source edit is."""
        self._commit_campaign()
        d = descriptor.load_descriptor(self.root)
        head = git(self.root, "rev-parse", "HEAD")
        self.assertFalse(record_run.source_changed(self.root, head, d))
        # Outputs modified before the recording (the previous arm) and during it.
        (self.root / "result/INDEX.md").write_text("previous arm\n")
        self.assertFalse(record_run.source_changed(self.root, head, d))
        (self.root / "result/INDEX.md").write_text("during the recording\n")
        self.assertFalse(record_run.source_changed(self.root, head, d))
        # A source edit mid-run is moved.
        (self.root / "Cargo.lock").write_text("# edited mid-run\n")
        self.assertTrue(record_run.source_changed(self.root, head, d))
        git(self.root, "checkout", "Cargo.lock")
        self.assertFalse(record_run.source_changed(self.root, head, d))
        # Other checkouts are still judged over the whole tree, outputs-named paths included.
        (self.checkout / "README").write_text("edited\n")
        self.assertTrue(record_run.source_changed(
            self.checkout, git(self.checkout, "rev-parse", "HEAD"), d))

    def test_record_propagates_index_failure_and_honors_no_publish(self):
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        for no_publish in (False, True):
            modules = []

            def child(module, args, **kwargs):
                modules.append(module)
                code = (37 if module == 'gen_index' else
                        publish_report.main(args, root=self.root) if module == 'publish_report' else 0)
                return subprocess.CompletedProcess(args, code, stdout='', stderr='')

            def process(args, **kwargs):
                if '--csv' in args:
                    csv_path = args[args.index('--csv') + 1]
                    self.assertEqual(kwargs['env']['PINNED_CSV'], csv_path)
                    shutil.copyfile(source_csv, csv_path)
                elif 'campaign_toolkit.report_run' in args:
                    directory = pathlib.Path(args[args.index('--run-dir') + 1])
                    (directory / 'report.md').write_text('Synthetic failure-propagation test report.\n')
                return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

            with (mock.patch.object(record_run, 'build', return_value=pin),
                  # The fixture asserts the pipeline, not the host's power state: a CI runner with
                  # turbo enabled must not decide whether this test can run.
                  mock.patch.object(record_run, 'boost_state', return_value={}),
                  mock.patch.object(record_run.observer_audit, 'offenders', return_value=([], [], 0)),
                  mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}),
                  mock.patch.object(record_run, 'git', side_effect=lambda path, *args:
                                    original['library']['commit'] if args[0] == 'rev-parse' else ''),
                  mock.patch.object(record_run, 'protocol_script', return_value=descriptor.current().profiles_file),
                  mock.patch.object(record_run, 'vendor_identity', return_value={'vendor.name': 'openblas'}),
                  mock.patch.object(record_run, 'host_info', return_value=original['host']),
                  mock.patch.object(record_run.subprocess, 'run', side_effect=process),
                  mock.patch.object(descriptor, 'run_module', side_effect=child)):
                args = ['fixture-cpu', 'fixture-kernels', '--threads', '1', '--label', str(no_publish)]
                code = record_run.main(args + (['--no-publish'] if no_publish else []), root=self.root)
            self.assertEqual(code, 0 if no_publish else 79)  # measured-not-accepted (#186)
            self.assertEqual('gen_index' in modules, not no_publish)
            self.assertEqual('publish_report' in modules, not no_publish)

    def test_harness_args_reach_run_and_verify_but_not_info(self):
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        seen = []

        def process(args, **kwargs):
            seen.append(list(args))
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            elif 'campaign_toolkit.report_run' in args:
                directory = pathlib.Path(args[args.index('--run-dir') + 1])
                (directory / 'report.md').write_text('harness-args test report\n')
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

        # The fixture campaign is synthetic and must record on whatever machine runs the tests,
        # so the audit of the *real* machine is stubbed out here; it has its own tests.
        with (mock.patch.object(record_run, 'build', return_value=pin),
              mock.patch.object(record_run, 'boost_state', return_value={}),
              mock.patch.object(record_run.observer_audit, 'offenders', return_value=([], [], 0)),
              mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}),
              mock.patch.object(record_run, 'git', side_effect=lambda path, *a:
                                original['library']['commit'] if a[0] == 'rev-parse' else ''),
              mock.patch.object(record_run, 'protocol_script', return_value=descriptor.current().profiles_file),
              mock.patch.object(record_run, 'vendor_identity', return_value={'vendor.name': 'openblas'}),
              mock.patch.object(record_run, 'host_info', return_value=original['host']),
              mock.patch.object(record_run.subprocess, 'run', side_effect=process),
              mock.patch.object(descriptor, 'run_module',
                                side_effect=lambda *a, **k: subprocess.CompletedProcess([], 0, stdout='', stderr=''))):
            code = record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1', '--no-publish'],
                                   root=self.root)
        self.assertEqual(code, 0)
        harness = [a for a in seen if '--' in a and a[a.index('--') + 1].endswith('fixturebench')]
        self.assertTrue(harness, 'the recorder never invoked the measured binary')
        for argv in harness:
            self.assertIn(argv[argv.index('--') + 2], ('verify', 'run'))
            self.assertIn('--corpus', argv)
            self.assertIn('fixture-instances', argv)

    def test_pre_release_requires_no_publish_before_build(self):
        for extra in ([], ['--allow-local-commits']):
            with self.subTest(extra=extra), mock.patch.object(record_run, 'build') as build:
                with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()) as stderr:
                    record_run.main(['fixture-cpu', 'fixture-kernels', '--pre-release', *extra], root=self.root)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('--pre-release requires --no-publish', stderr.getvalue())
                build.assert_not_called()

    def test_record_pre_release_is_marked_and_cannot_be_published(self):
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        run = self._record('fixture-kernels', 'candidate', source_csv, extra=['--pre-release'],
                           identity={'vendor.name': 'openblas'})
        manifest = campaign.load(run / 'run.yaml')
        self.assertIs(manifest['pre_release'], True)
        self.assertTrue(any('pre_release: true' in error for error in validate_run.validate(run / 'run.yaml')))
        self.assertEqual(validate_run.validate(run / 'run.yaml', allow_pre_release=True), [])
        with self.assertRaisesRegex(SystemExit, 'pre_release: true'):
            publish_report.publish(run)

    def _record(self, suite_id, label, source_csv, extra=(), identity=None, external_json=None):
        """Record one run through the recorder with the build and measurement side mocked.

        The content path is exercised for real: `validate_run` runs in-process, so a manifest the
        recorder writes is checked by the same code CI checks it with.
        """
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}

        def process(args, **kwargs):
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            elif 'campaign_toolkit.report_run' in args:
                (pathlib.Path(args[args.index('--run-dir') + 1])
                 / 'report.md').write_text('placeholder\n')
            return subprocess.CompletedProcess(args, 0,
                                               stdout='all comparisons within tolerance', stderr='')

        def child(module, args, **kwargs):
            self.assertNotEqual(module, 'publish_report')
            if module == 'validate_run':
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    code = validate_run.main(args, root=self.root)
                return subprocess.CompletedProcess(args, code, stdout=output.getvalue(), stderr='')
            return subprocess.CompletedProcess(args, 0, stdout='', stderr='')

        argv = ['fixture-cpu', suite_id, '--threads', '1', '--label', label, '--no-publish', *extra]
        if external_json is not None:
            argv += ['--external-provider-json', str(external_json)]
        # The fixture campaign is synthetic and must record on whatever machine runs the tests,
        # so the audit of the *real* machine is stubbed out here; it has its own tests.
        with (mock.patch.object(record_run, 'build', return_value=pin),
              mock.patch.object(record_run, 'boost_state', return_value={}),
              mock.patch.object(record_run.observer_audit, 'offenders', return_value=([], [], 0)),
              mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}),
              mock.patch.object(record_run, 'git', side_effect=lambda path, *a:
                                original['library']['commit'] if a[0] == 'rev-parse' else ''),
              mock.patch.object(record_run, 'protocol_script',
                                return_value=descriptor.current().profiles_file),
              mock.patch.object(record_run, 'vendor_identity', return_value=identity or {}),
              mock.patch.object(record_run, 'host_info', return_value=original['host']),
              mock.patch.object(record_run.subprocess, 'run', side_effect=process),
              mock.patch.object(descriptor, 'run_module', side_effect=child)):
            self.assertEqual(record_run.main(argv, root=self.root), 0)
        runs = sorted((self.root / 'data/results/fixture-cpu' / suite_id).glob(f'*-{label}'))
        self.assertEqual(len(runs), 1, f'expected one {label} run under {suite_id}')
        return runs[0]

    def _record_capturing_env(self, suite_id, label, source_csv, extra=(), identity=None,
                              external_json=None):
        """Record one run with the *real* `build()`, whose `sh` writes the pin file, and capture
        the environment each child is given: the build's and the measured process's."""
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        build_envs, run_envs = [], []

        def fake_sh(cmd, **kwargs):
            build_envs.append(kwargs['env'])
            out = pathlib.Path(next(a for a in cmd if str(a).endswith('.env')))
            # Stand in for the campaign's build script: write the variable file the recorder reads
            # back, carrying the features it was invoked with the way a real build script does.
            out.write_text(f"FIXTURE_REV={original['library']['commit']}\n"
                           "FIXTURE_DIRTY=false\n"
                           f"FIXTURE_DIR={self.checkout}\n"
                           f"BUILD_FEATURES={kwargs['env'].get('BENCH_FEATURES', '')}\n"
                           f"BIN_DIR={self.root}\n")
            return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')

        def process(args, **kwargs):
            if 'verify' in args or 'run' in args:
                run_envs.append(kwargs.get('env') or {})
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            elif 'campaign_toolkit.report_run' in args:
                (pathlib.Path(args[args.index('--run-dir') + 1])
                 / 'report.md').write_text('placeholder\n')
            return subprocess.CompletedProcess(args, 0,
                                               stdout='all comparisons within tolerance', stderr='')

        def child(module, args, **kwargs):
            if module == 'validate_run':
                errors = validate_run.validate(args[0])
                return subprocess.CompletedProcess(args, 1 if errors else 0,
                                                   stdout='\n'.join(errors), stderr='')
            return subprocess.CompletedProcess(args, 0, stdout='', stderr='')

        argv = ['fixture-cpu', suite_id, '--threads', '1', '--label', label, '--no-publish', *extra]
        if external_json is not None:
            argv += ['--external-provider-json', str(external_json)]
        with (mock.patch.object(record_run, 'sh', side_effect=fake_sh),
              mock.patch.object(record_run, 'boost_state', return_value={}),
              mock.patch.object(record_run.observer_audit, 'offenders', return_value=([], [], 0)),
              mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8}),
              mock.patch.object(record_run, 'git', side_effect=lambda path, *a:
                                original['library']['commit'] if a[0] == 'rev-parse' else ''),
              mock.patch.object(record_run, 'protocol_script',
                                return_value=descriptor.current().profiles_file),
              mock.patch.object(record_run, 'vendor_identity', return_value=identity or {}),
              mock.patch.object(record_run, 'host_info', return_value=original['host']),
              mock.patch.object(record_run.subprocess, 'run', side_effect=process),
              mock.patch.object(descriptor, 'run_module', side_effect=child)):
            self.assertEqual(record_run.main(argv, root=self.root), 0)
        runs = sorted((self.root / 'data/results/fixture-cpu' / suite_id).glob(f'*-{label}'))
        self.assertEqual(len(runs), 1, f'expected one {label} run under {suite_id}')
        return runs[0], build_envs, run_envs

    def _external_source_csv(self):
        source = self.root / 'external-source.csv'
        source.write_text(
            "regime,family,dtype,m,n,batch,row,threads,total_ms,per_item_us,status,note\n"
            "small,mul,f64,4,4,1,algo-lane,1,0.4000,1.0000,ok,\n"
            "small,mul,f64,4,4,1,ext-baseline,1,0.5000,1.0000,ok,\n")
        return source

    def test_single_engine_suite_rejects_build_template_requiring_vendor(self):
        self._assert_single_engine_suite_rejects_build_template(['--vendor', '{vendor}'])

    def test_single_engine_suite_rejects_inline_vendor_build_argument(self):
        self._assert_single_engine_suite_rejects_build_template(['--vendor={vendor}'])

    def _assert_single_engine_suite_rejects_build_template(self, vendor_args):
        suite_path = self.root / 'benchmarks/suites/fixture-kernels.yaml'
        suite = campaign.load(suite_path)
        suite['runs'][0]['engines'] = ['algo-lane']
        suite_path.write_text(yaml.safe_dump(suite))
        config_path = self.root / 'benchmarks/campaign.yaml'
        config = campaign.load(config_path)
        config['measured']['build_argv'] = ['{build_script}', *vendor_args]
        config_path.write_text(yaml.safe_dump(config))
        label = 'missing-vendor'
        with mock.patch.object(record_run, 'build') as build:
            with self.assertRaisesRegex(SystemExit, r"fixture-kernels.*runs\[0\]\.engines.*no vendor entry"):
                record_run.main(['fixture-cpu', 'fixture-kernels', '--label', label, '--no-publish'],
                                root=self.root)
        build.assert_not_called()
        self.assertEqual(list((self.root / 'data/results/fixture-cpu/fixture-kernels').glob(f'*-{label}')), [])

    def test_vendorless_run_records_the_external_identity_and_omits_vendor(self):
        run_dir = self._record(
            'fixture-external', 'ext', self._external_source_csv(),
            external_json=self.root / 'pins/external-providers.json')
        manifest = campaign.load(run_dir / 'run.yaml')
        # A suite with no vendor engine records no vendor identity at all: absence, not null.
        self.assertNotIn('vendor', manifest)
        self.assertEqual(manifest['run_spec']['engines'], ['algo-lane', 'ext-baseline'])
        providers = {p['name']: p for p in manifest['providers']}
        self.assertEqual(providers['algo']['note'],
                         'the provider in the measured revision; see library above')
        self.assertEqual(providers['tblis']['commit'],
                         '3f2a1c0b9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f40')
        self.assertEqual(providers['tblis']['tag'], 'v1.4.0')
        self.assertEqual(providers['tblis']['sha256'],
                         '9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f9a8b')
        self.assertNotIn('the provider in the measured revision', providers['tblis']['note'])
        # The report prints the external revision from the manifest, independently of Cargo deps.
        self.assertEqual(report_run.main(['--run-dir', str(run_dir)], root=self.root), 0)
        report = (run_dir / 'report.md').read_text()
        self.assertIn('- external providers: `tblis` 1.4.0 @ `3f2a1c0b', report)
        self.assertIn('tag `v1.4.0`', report)
        self.assertIn('sha256 `9a8b7c6d5e4f3a2b', report)

    def test_external_provider_admission_refuses_an_absent_or_empty_commit(self):
        import json

        source = self._external_source_csv()
        # No collector output at all, a collector that omits the provider, and a provider entry
        # that states no revision are the same refusal: nothing is published from an arm whose
        # revision cannot be stated.
        with self.assertRaisesRegex(SystemExit, "external provider\\(s\\) 'tblis'"):
            self._record('fixture-external', 'nojson', source)
        empty = self.root / 'empty-providers.json'
        empty.write_text('[]')
        with self.assertRaisesRegex(SystemExit, 'revision cannot be stated'):
            self._record('fixture-external', 'empty', source, external_json=empty)
        blank = self.root / 'blank-providers.json'
        blank.write_text(json.dumps([{'name': 'tblis', 'version': None, 'commit': '',
                                      'path': None, 'note': None}]))
        with self.assertRaisesRegex(SystemExit, 'revision cannot be stated'):
            self._record('fixture-external', 'blank', source, external_json=blank)

    def test_vendor_backed_fixture_still_records_validates_and_reports(self):
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source = self.root / RUN_A_REL / original['result_files'][0]
        run_dir = self._record('fixture-kernels', 'vendor', source,
                               extra=['--vendor', 'openblas'],
                               identity={'vendor.name': 'openblas', 'vendor.linkage': 'static',
                                         'vendor.version': '0.3.99'})
        manifest = campaign.load(run_dir / 'run.yaml')
        self.assertEqual(manifest['vendor']['name'], 'openblas')
        self.assertTrue(any(p['name'] == 'openblas' for p in manifest['providers']))
        self.assertTrue(all('tag' not in p for p in manifest['providers']))
        self.assertEqual(report_run.main(['--run-dir', str(run_dir)], root=self.root), 0)
        self.assertNotIn('- external providers:', (run_dir / 'report.md').read_text())

    def test_suite_features_and_loader_paths_reach_the_child_processes(self):
        # The suite's `features` are what the build is invoked with, as `BENCH_FEATURES`, and the
        # descriptor's loader directories go on the measured process's `LD_LIBRARY_PATH` ahead of
        # whatever the recorder inherited. The fixture's external suite declares both.
        source = self._external_source_csv()
        with mock.patch.dict(os.environ, {'FIXTURE_EXT_ROOT': '/opt/fixture-ext',
                                          'LD_LIBRARY_PATH': '/inherited/lib'}):
            run_dir, build_envs, run_envs = self._record_capturing_env(
                'fixture-external', 'features', source,
                external_json=self.root / 'pins/external-providers.json')
        self.assertEqual(build_envs[0]['BENCH_FEATURES'], 'fixture-bench/link-tblis')
        self.assertTrue(run_envs)
        for env in run_envs:
            self.assertEqual(env['LD_LIBRARY_PATH'],
                             '/opt/fixture-ext/lib:/opt/fixture-ext/lib64:/inherited/lib')
        # The build round-trips the features into the manifest's library block.
        self.assertEqual(campaign.load(run_dir / 'run.yaml')['library']['features'],
                         ['fixture-bench/link-tblis'])

    def test_vendor_arm_feature_is_added_to_the_build_features(self):
        # `measured.features` is the descriptor's per-arm feature: the recorder reads it, so a
        # vendor-selected build is invoked with the feature that arm needs. The fixture's
        # kernels suite declares none of its own, so the arm's entry is the whole list.
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source = self.root / RUN_A_REL / original['result_files'][0]
        with mock.patch.dict(os.environ, {'FIXTURE_EXT_ROOT': '/opt/fixture-ext'}):
            _, build_envs, run_envs = self._record_capturing_env(
                'fixture-kernels', 'armfeature', source,
                extra=['--vendor', 'openblas'], identity={'vendor.name': 'openblas'})
        self.assertEqual(build_envs[0]['BENCH_FEATURES'], 'fixture-bench/link-openblas')
        self.assertEqual(run_envs[0]['LD_LIBRARY_PATH'].split(os.pathsep)[:2],
                         ['/opt/fixture-ext/lib', '/opt/fixture-ext/lib64'])

    def test_absent_loader_paths_leave_the_environment_alone(self):
        # A campaign that declares no loader directories behaves exactly as before: the recorder
        # does not touch the measured process's LD_LIBRARY_PATH.
        import yaml as _yaml
        path = self.root / 'benchmarks/campaign.yaml'
        data = _yaml.safe_load(path.read_text())
        data.pop('loader_paths')
        path.write_text(_yaml.safe_dump(data, sort_keys=False))
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source = self.root / RUN_A_REL / original['result_files'][0]
        with mock.patch.dict(os.environ, {'LD_LIBRARY_PATH': '/inherited/lib'}):
            _, _, run_envs = self._record_capturing_env(
                'fixture-kernels', 'noloader', source,
                extra=['--vendor', 'openblas'], identity={'vendor.name': 'openblas'})
        self.assertEqual(run_envs[0]['LD_LIBRARY_PATH'], '/inherited/lib')

    def test_observer_affinity_must_miss_the_measured_l3_domain(self):
        # CPU 7 is not measured when the cell runs on CPU 4, but it shares the cache: the observer
        # must be refused there too.
        with (mock.patch.object(record_run, 'l3_domain', return_value={4, 5, 6, 7, 16, 17, 18, 19}),
              mock.patch.object(record_run, 'online_cpus', return_value={0, 1, 2, 3, 4, 5, 6, 7})):
            with mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={0, 1, 2, 3}):
                record_run.require_observer_off_measured_cpus({'1': '4'})       # off the domain
            with mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={7}):
                with self.assertRaisesRegex(SystemExit, 'inside the measured L3 domain'):
                    record_run.require_observer_off_measured_cpus({'1': '4'})

    def test_a_declared_unobserved_row_warns_instead_of_refusing(self):
        # An SMT-off node measured whole has no CPU outside the measured domains. Only a profile that
        # declares `observer: ""` for that row relaxes the refusal; an undeclared row keeps it.
        online = set(range(8))
        profile = {'thread_rows': [{'threads': 8, 'measured': '0-7', 'observer': ''},
                                   {'threads': 4, 'measured': '0-3', 'observer': '4-7'}]}
        with (mock.patch.object(record_run, 'l3_domain', side_effect=lambda cpu: {0, 1, 2, 3} if cpu < 4 else {4, 5, 6, 7}),
              mock.patch.object(record_run, 'online_cpus', return_value=online),
              mock.patch.object(record_run.os, 'sched_getaffinity', return_value=online, create=True)):
            self.assertEqual(record_run.unobserved_rows(profile, {'8': '0-7'}), ['8'])
            self.assertEqual(record_run.unobserved_rows(profile, {'4': '0-3'}), [])
            self.assertEqual(record_run.unobserved_rows({'thread_rows': [{'threads': 8, 'measured': '0-7', 'observer': '0'}]},
                                                        {'8': '0-7'}), [])
            with mock.patch('sys.stderr', new_callable=io.StringIO) as err:
                record_run.require_observer_off_measured_cpus({'8': '0-7'}, unobserved=['8'])
                self.assertIn('observer unavailable', err.getvalue())
            with self.assertRaisesRegex(SystemExit, 'inside the measured L3 domain'):
                record_run.require_observer_off_measured_cpus({'8': '0-7'})   # undeclared: refused
            self.assertIn('observer unavailable', record_run.observer_affinity({'8': '0-7'})['caveat'])
            schema = json.loads((descriptor.schemas_dir() / 'benchmark-run.schema.json').read_text())
            observer = next(v for k, v in _walk(schema) if k == 'observer' and 'free_cpus' in v.get('properties', {}))
            self.assertIn('caveat', observer['properties'])   # the manifest schema admits what the recorder writes

    def test_a_whole_node_row_records_and_renders_the_observer_caveat(self):
        # Through main(), with the fixture profile whose only row takes every online CPU and declares
        # `observer: ""` (an SMT-off node measured whole): the recorder must pass the observer gate
        # with a warning instead of the refusal an undeclared row gets, record the caveat, and the
        # page must print it - without it the page reads exactly like a properly split run's.
        original = campaign.load(self.root / RUN_A_REL / 'run.yaml')
        source_csv = self.root / RUN_A_REL / original['result_files'][0]
        pin = {'FIXTURE_REV': original['library']['commit'], 'FIXTURE_DIRTY': 'false',
               'FIXTURE_DIR': str(self.checkout), 'BUILD_FEATURES': '', 'BIN_DIR': str(self.root)}
        suite = self.root / SUITE_REL
        text = suite.read_text()
        self.assertIn('cpu_sets: ["0"]', text)
        suite.write_text(text.replace('cpu_sets: ["0"]', 'cpu_sets:\n      fixture-cpu: ["0"]')
                         .replace('optional_profiles: []', 'optional_profiles:\n  - fixture-cpu-whole'))

        def process(args, **kwargs):
            if '--csv' in args:
                shutil.copyfile(source_csv, args[args.index('--csv') + 1])
            return subprocess.CompletedProcess(args, 0, stdout='all comparisons within tolerance', stderr='')

        with contextlib.ExitStack() as stack:
            for p in self._record_patches(original, pin):
                stack.enter_context(p)
            # the whole node: CPU 0 is online, measured, its own L3 domain, and the recorder's affinity
            stack.enter_context(mock.patch.object(record_run, 'online_cpus', return_value={0}))
            stack.enter_context(mock.patch.object(record_run, 'l3_domain', return_value={0}))
            stack.enter_context(mock.patch.object(record_run.os, 'sched_getaffinity', create=True,
                                                  return_value={0}))
            stack.enter_context(mock.patch.object(record_run.subprocess, 'run', side_effect=process))
            stack.enter_context(mock.patch.object(descriptor, 'run_module',
                                                  return_value=subprocess.CompletedProcess([], 0, '', '')))
            err = stack.enter_context(mock.patch('sys.stderr', new_callable=io.StringIO))
            # the same whole node under a profile that declares no thread_rows is still refused
            with self.assertRaisesRegex(SystemExit, 'inside the measured L3 domain'):
                record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1',
                                 '--label', 'undeclared', '--allow-local-commits'], root=self.root)
            code = record_run.main(['fixture-cpu-whole', 'fixture-kernels', '--threads', '1',
                                    '--label', 'whole', '--allow-local-commits'], root=self.root)
        self.assertEqual(code, 0)
        self.assertIn('cpu sets from the thread_rows of fixture-cpu-whole', err.getvalue())
        self.assertIn('observer unavailable for the 1T row', err.getvalue())
        run = sorted((self.root / 'data/results/fixture-cpu-whole/fixture-kernels').glob('*-whole'))[-1]
        manifest = campaign.load(run / 'run.yaml')
        self.assertIn('observer unavailable', manifest['threads']['observer']['caveat'])
        self.assertEqual(validate_run.validate(str(run / 'run.yaml')), [])
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn('- observer: **unavailable** (observer unavailable: no CPU lies outside', report)
        self.assertIn('the observer audit was not run', report)
        guards = next(line for line in report.splitlines() if line.startswith('- guards:'))
        self.assertIn('idle window', guards)          # the gate did run (pinned.sh), so it is stated
        self.assertIn('sampled on the measured cores the recorder shares', guards)
        # A run with an observer side prints neither.
        self.assertEqual(report_run.main(['--run-dir', str(self.root / RUN_A_REL)], root=self.root), 0)
        split = (self.root / RUN_A_REL / 'report.md').read_text()
        self.assertNotIn('observer: **unavailable**', split)
        self.assertNotIn('the recorder shares', split)

    def test_a_narrowed_verify_is_stated_on_a_v1_page(self):
        # The v1 verify note says every row passed verify "on the same grid"; a run that narrowed
        # the verify must not be published under that sentence alone.
        run = self.root / RUN_A_REL
        manifest = yaml.safe_load((run / 'run.yaml').read_text())
        manifest['verification'] = {'grid': {'n': [4]}}
        (run / 'run.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn('Verification was narrowed (`verification.grid`): only the shapes n = 4 were verified',
                      report)
        self.assertNotIn('on the same grid', report)      # the full-grid claim is not left standing
        self.assertIn('Every row below at a verified shape passed `fixturebench verify`', report)
        self.assertNotIn('had to succeed', report)        # v1 evidence admits skipped rows
        self.assertLess(report.index('Verification was narrowed'), report.index('Every row below'))
        # A grid naming every declared shape narrows nothing and changes nothing on the page.
        manifest['verification'] = {'grid': {'n': sorted({n for pop in manifest['run_spec']['populations']
                                                           for n in pop['n']})}}
        (run / 'run.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertNotIn('Verification was narrowed', report)
        self.assertIn('passed `fixturebench verify` on the same grid', report)

    def test_a_verify_at_one_budget_is_stated_on_the_page(self):
        # #28: the page must not say every row passed verify when only one budget was verified.
        run = self.root / RUN_A_REL
        manifest = yaml.safe_load((run / 'run.yaml').read_text())
        manifest['threads']['counts'] = [1, 2]
        manifest['threads']['cpu_sets'] = {'1': '0', '2': '0-1'}
        manifest['verification'] = {'grid': {'threads': 2}}
        (run / 'run.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(report_run.main(['--run-dir', str(run)], root=self.root), 0)
        report = (run / 'report.md').read_text()
        self.assertIn('Verification ran at 2T only', report)
        self.assertIn('cells at 1T were timed', report)
        self.assertNotIn('on the same grid', report)
        self.assertIn('Every row below at a verified budget passed', report)

    def test_spanning_domains_warns_instead_of_refusing(self):
        with mock.patch.object(record_run, 'l3_domain', return_value={4, 5, 6, 7, 16, 17, 18, 19}):
            with mock.patch('sys.stderr', new_callable=io.StringIO) as quiet:
                record_run.warn_if_measured_cpus_span_l3_domains({'4': '4-7'})   # one domain
                self.assertEqual(quiet.getvalue(), '')
        with mock.patch.object(record_run, 'l3_domain',
                               side_effect=lambda cpu: {0, 1} if cpu < 4 else {4, 5}):
            with mock.patch('sys.stderr', new_callable=io.StringIO) as loud:
                record_run.warn_if_measured_cpus_span_l3_domains({'8': '0-7'})
                self.assertIn('spans the L3 domains', loud.getvalue())           # warned, not refused

    def test_a_worker_ancestor_on_a_measured_cpu_refuses_before_the_build(self):
        # Pinning the recorder does nothing for the agent that launched it: the agent is a separate
        # long-lived process and keeps using the cores while the cells are timed.
        topo = (mock.patch.object(record_run, 'l3_domain', return_value={4, 5, 6, 7, 16, 17, 18, 19}),
                mock.patch.object(record_run, 'online_cpus',
                                  return_value={0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15}),
                mock.patch.object(record_run.os, 'sched_getaffinity', create=True,
                                  return_value={0, 1, 2, 3, 12, 13, 14, 15}))
        with topo[0], topo[1], topo[2]:
            busy = {'pid': 4242, 'comm': 'worker', 'affinity': set(range(24)), 'cpu_fraction': 0.02}
            waits = []
            sampler = mock.Mock(return_value=[busy])
            with self.assertRaisesRegex(SystemExit, 'observing side still overlaps') as refusal:
                record_run.require_quiet_ancestors({'1': '4'}, sampler=sampler,
                                                   clock=lambda: sum(waits), sleep=waits.append)
            self.assertIn('(worker)', str(refusal.exception))
            self.assertEqual(waits, [5] * 12)
            self.assertEqual(sampler.call_count, 13)

            for quiet in (dict(busy, cpu_fraction=0.0), dict(busy, affinity={0, 1})):
                waits.clear()
                sampler = mock.Mock(side_effect=[[busy], [quiet]])
                result = record_run.require_quiet_ancestors({'1': '4'}, sampler=sampler,
                                                            clock=lambda: sum(waits), sleep=waits.append)
                self.assertEqual(result, {'sample_count': 2, 'last_busy_sample': 1})
                self.assertEqual(waits, [5])
                self.assertEqual(sampler.call_count, 2)
            record_run.ancestor_processes.assert_not_called()

    def test_own_slurm_step_is_not_a_competing_observer(self):
        step = {'pid': 42, 'comm': 'slurmstepd', 'affinity': {4}, 'cpu_fraction': 0.02,
                'slurm_job_id': '12345'}
        child = dict(step, pid=43, comm='job-shell')
        competitor = dict(step, pid=41, comm='worker')
        waits = []

        def check(entries):
            return record_run.require_quiet_ancestors(
                {'1': '4'}, sampler=lambda: entries, clock=lambda: sum(waits), sleep=waits.append)

        with (mock.patch.object(record_run, 'l3_domain', return_value={4}),
              mock.patch.object(record_run, 'observer_cpus', return_value={0}),
              mock.patch.dict(os.environ, {'SLURM_JOB_ID': '12345'})):
            for entries in ([step], [child, step]):
                self.assertEqual(check(entries), {'sample_count': 1, 'last_busy_sample': None})
            self.assertEqual(waits, [])
            with self.assertRaisesRegex(SystemExit, r'pid 41 \(worker\)') as refusal:
                check([child, step, competitor])
            self.assertNotIn('slurmstepd', str(refusal.exception))
            self.assertNotIn('job-shell', str(refusal.exception))

        # An absent, empty or non-numeric own id never matches an unidentifiable daemon.
        for own in ('', None, 'abc'):
            with (mock.patch.object(record_run, 'own_slurm_job_id', return_value=own),
                  mock.patch.object(record_run, 'l3_domain', return_value={4}),
                  mock.patch.object(record_run, 'observer_cpus', return_value={0})):
                for job_id in ('', None):
                    with self.subTest(own=own, job_id=job_id):
                        waits.clear()
                        daemon = {'pid': 42, 'comm': 'slurmstepd', 'affinity': {4},
                                  'cpu_fraction': 0.02, 'slurm_job_id': job_id}
                        with self.assertRaisesRegex(SystemExit, 'observing side still overlaps'):
                            check([daemon])

    def test_foreign_slurm_step_remains_eligible_to_block(self):
        waits = []

        def check(entries):
            return record_run.require_quiet_ancestors(
                {'1': '4'}, sampler=lambda: entries, clock=lambda: sum(waits), sleep=waits.append)

        with (mock.patch.object(record_run, 'l3_domain', return_value={4}),
              mock.patch.object(record_run, 'observer_cpus', return_value={0}),
              mock.patch.dict(os.environ, {'SLURM_JOB_ID': '12345'})):
            for job_id in ('99999', None):
                with self.subTest(job_id=job_id):
                    foreign = {'pid': 42, 'comm': 'slurmstepd', 'affinity': {4},
                               'cpu_fraction': 0.02, 'slurm_job_id': job_id}
                    with self.assertRaisesRegex(SystemExit, r'pid 42 \(slurmstepd\)') as refusal:
                        check([foreign])
                    self.assertIn('slurmstepd', str(refusal.exception))
                    self.assertEqual(waits, [5] * 12)
                    waits.clear()

    def test_nearest_slurm_step_decides_the_ancestor_boundary(self):
        def step(pid, job_id):
            return {'pid': pid, 'comm': 'slurmstepd', 'affinity': {4},
                    'cpu_fraction': 0.02, 'slurm_job_id': job_id}

        shell = {'pid': 43, 'comm': 'job-shell', 'affinity': {4}, 'cpu_fraction': 0.02,
                 'slurm_job_id': None}
        own = step(42, '12345')
        foreign = step(41, '99999')
        quiet_foreign = dict(foreign, cpu_fraction=0.0)
        waits = []

        def check(entries):
            return record_run.require_quiet_ancestors(
                {'1': '4'}, sampler=lambda: entries, clock=lambda: sum(waits), sleep=waits.append)

        with (mock.patch.object(record_run, 'l3_domain', return_value={4}),
              mock.patch.object(record_run, 'observer_cpus', return_value={0}),
              mock.patch.dict(os.environ, {'SLURM_JOB_ID': '12345'})):
            # Own daemon skips itself and nearer descendants; a busy ancestor above still blocks.
            worker = dict(shell, pid=40, comm='worker')
            with self.assertRaisesRegex(SystemExit, r'pid 40 \(worker\)') as refusal:
                check([shell, own, worker])
            self.assertNotIn('job-shell', str(refusal.exception))
            self.assertNotIn('slurmstepd', str(refusal.exception))
            waits.clear()
            # A nearer foreign daemon is not skipped; an own daemon above it cannot hide it.
            with self.assertRaisesRegex(SystemExit, r'pid 41 \(slurmstepd\)'):
                check([shell, foreign, own])
            waits.clear()
            # A quiet foreign daemon still stops the walk: the busy own daemon above stays eligible.
            with self.assertRaisesRegex(SystemExit, r'pid 42 \(slurmstepd\)'):
                check([quiet_foreign, own])
            waits.clear()

    def test_proc_job_identity_requires_agreement_and_finds_late_environ_entry(self):
        def job_id(environ, cgroup, pid=42):
            class FakePath:
                def __init__(self, path):
                    self.path = str(path)

                def read_bytes(self):
                    if self.path == f'/proc/{pid}/environ':
                        return environ
                    raise FileNotFoundError(self.path)

                def read_text(self):
                    if self.path == f'/proc/{pid}/cgroup':
                        return cgroup
                    raise FileNotFoundError(self.path)

            with mock.patch.object(record_run.pathlib, 'Path', FakePath):
                return record_run.proc_slurm_job_id(pid)

        # SLURM_JOB_ID is not the first entry in /proc/<pid>/environ.
        self.assertEqual(job_id(b'HOME=/home/user\0SLURM_JOB_ID=12345\0PATH=/bin\0',
                                '0::/slurm/uid_1/job_12345/step_0\n'), '12345')
        # Two distinct job ids in the cgroup are ambiguous, not absent: fail closed.
        self.assertIsNone(job_id(b'SLURM_JOB_ID=12345\0',
                                 '0::/slurm/job_12345/step_0\n1::/slurm/job_99999/step_0\n'))
        # A conflicting environment and cgroup do not identify a job.
        self.assertIsNone(job_id(b'SLURM_JOB_ID=12345\0', '0::/slurm/job_99999/step_0\n'))

    def test_own_slurm_job_id_rejects_non_numeric_ids(self):
        with (mock.patch.dict(os.environ, {'SLURM_JOB_ID': 'abc'}),
              mock.patch.object(record_run, 'proc_slurm_job_id', return_value=None)):
            self.assertIsNone(record_run.own_slurm_job_id())
        with mock.patch.dict(os.environ, {'SLURM_JOB_ID': ' 12345 '}):
            self.assertEqual(record_run.own_slurm_job_id(), '12345')
        with (mock.patch.dict(os.environ, {'SLURM_JOB_ID': ''}),
              mock.patch.object(record_run, 'proc_slurm_job_id', return_value='67890')):
            self.assertEqual(record_run.own_slurm_job_id(), '67890')
        with (mock.patch.dict(os.environ, {'SLURM_JOB_ID': ''}),
              mock.patch.object(record_run, 'proc_slurm_job_id', return_value='abc')):
            self.assertIsNone(record_run.own_slurm_job_id())

    def test_ancestor_sampling_reaches_final_attempt_after_deadline(self):
        busy = {'pid': 4242, 'comm': 'worker', 'affinity': {4}, 'cpu_fraction': 0.02}
        for final_busy in (False, True):
            with (self.subTest(final_busy=final_busy),
                  mock.patch.object(record_run, 'l3_domain', return_value={4}),
                  mock.patch.object(record_run, 'observer_cpus', return_value={0})):
                now = 0.0
                starts = []

                def sleep(delay):
                    nonlocal now
                    now += delay + (4.75 if now + delay == 55 else 0)

                def sample():
                    nonlocal now
                    starts.append(now)
                    now += 0.5
                    return [busy] if len(starts) < 13 or final_busy else []

                def check():
                    return record_run.require_quiet_ancestors(
                        {'1': '4'}, sampler=sample, clock=lambda: now, sleep=sleep)

                if final_busy:
                    with self.assertRaisesRegex(SystemExit, 'observing side still overlaps'):
                        check()
                else:
                    self.assertEqual(check(), {'sample_count': 13, 'last_busy_sample': 12})
                self.assertEqual(starts, [*range(0, 55, 5), 59.75, 60.25])

    def test_observer_affinity_is_recorded_not_only_refused(self):
        # A refusal that admitted a run leaves no trace of what the observer was pinned to; the
        # record states both the process's own affinity and the CPUs free of the measurement.
        with (mock.patch.object(record_run, 'l3_domain', return_value={4, 5, 6, 7, 16, 17, 18, 19}),
              mock.patch.object(record_run, 'online_cpus',
                                return_value={0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15}),
              mock.patch.object(record_run.os, 'sched_getaffinity', create=True,
                                return_value={0, 1, 2, 3, 12, 13, 14, 15})):
            record = record_run.observer_affinity({'1': '4'})
        self.assertEqual(record['affinity'], '0-3, 12-15')
        self.assertEqual(record['free_cpus'], '0-3, 12-15')   # nothing outside the domain is left out
        self.assertIn('sched_getaffinity', record['source'])
        self.assertNotIn('caveat', record)    # a split run is never published as observer-unavailable

    def test_single_l3_domain_host_warns_instead_of_refusing(self):
        # A small CI runner has one L3 domain: nothing can be parked off the measured cache there,
        # so this is a recorded warning, while an observer that may land on a measured CPU still
        # refuses.
        with (mock.patch.object(record_run, 'l3_domain', return_value={4, 5}),
              mock.patch.object(record_run, 'online_cpus', return_value={4, 5}),
              mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={99}),
              mock.patch('sys.stderr', new_callable=io.StringIO) as loud):
            record_run.require_observer_off_measured_cpus({'1': '4'})
            self.assertIn('shares them with the measurement', loud.getvalue())

    def test_a_busy_task_outside_the_observing_side_refuses_before_the_build(self):
        # Through main(), not the helper: the point is that the gate is reached and that nothing
        # has been built by the time it refuses.
        busy = [{'pid': 1234, 'comm': 'dockerd', 'uid': os.geteuid(), 'cores': 0.5, 'tasks': 2,
                 'allowed': '0-23', 'unknown_tasks': 0}]
        built = []

        def explode(*args, **kwargs):
            built.append(args)
            raise AssertionError('build ran although the observing side was busy')

        with (mock.patch.object(record_run, 'build', side_effect=explode),
              mock.patch.object(record_run, 'boost_state', return_value={}),
              mock.patch.object(record_run.observer_audit, 'offenders', return_value=(busy, [], 0)),
              # The CI runner has one L3 domain, so the observing side is empty there and the
              # audit would correctly stand down; give it a side so the gate itself is tested.
              mock.patch.object(record_run, 'observer_cpus', return_value={0, 1}),
              mock.patch.object(record_run.os, 'sched_getaffinity', create=True, return_value={8})):
            with self.assertRaisesRegex(SystemExit, 'observer_audit --observer [0-9,-]+'):
                record_run.main(['fixture-cpu', 'fixture-kernels', '--threads', '1',
                                 '--no-publish'], root=self.root)
        self.assertEqual(built, [], 'the build ran before the observing side was checked')

    @unittest.skipUnless(hasattr(os, "sched_setaffinity"), "the observer audit reads Linux /proc affinity")
    def test_the_observer_audit_names_a_process_that_may_run_on_a_measured_core(self):
        # The rule is about masks, not ancestry: a daemon the recorder never spawned, or a
        # leftover of the operator's, is what actually spoiled windows. Two busy children, one
        # confined to the observing side and one not, must be told apart.
        from campaign_toolkit import observer_audit
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 2:
            self.skipTest("needs at least two CPUs to split observing side from measured")
        observer, measured = set(cpus[:-1]), cpus[-1]
        burn = ("import os, sys, time\n"
                "os.sched_setaffinity(0, {int(sys.argv[1])})\n"
                "end = time.time() + 5\n"
                "while time.time() < end: pass\n")
        away = subprocess.Popen([sys.executable, "-c", burn, str(measured)])
        home = subprocess.Popen([sys.executable, "-c", burn, str(cpus[0])])
        try:
            time.sleep(0.4)                       # let both reach the loop
            bad, foreign, _ = observer_audit.offenders(observer, seconds=0.4)
            named = {entry['pid']: entry for entry in bad}
            self.assertIn(away.pid, named, "a process allowed on a measured core was not reported")
            self.assertEqual(named[away.pid]['allowed'], str(measured))
            self.assertTrue(all('uid' not in entry for entry in bad + foreign))
            self.assertNotIn(home.pid, named, "a process confined to the observing side was reported")
            # A shared host may have another user's busy process on a measured core;
            # what must not happen is our own children being reported as foreign.
            foreign_pids = {entry["pid"] for entry in foreign}
            self.assertNotIn(away.pid, foreign_pids, "our child was reported as another user's")
            self.assertNotIn(home.pid, foreign_pids, "our child was reported as another user's")
        finally:
            for child in (away, home):
                child.kill()
                child.wait()

    def test_the_observer_audit_standalone_output_names_no_uid_or_user(self):
        from campaign_toolkit import observer_audit
        entry = {"pid": 4242, "comm": "worker", "uid": 12345, "cores": 0.25, "tasks": 1,
                 "allowed": "14", "unknown_tasks": 0}
        err = io.StringIO()
        with (mock.patch.object(observer_audit, "offenders", return_value=([], [entry], 0)),
              mock.patch.object(observer_audit, "namespaced", return_value=False),
              contextlib.redirect_stderr(err)):
            code = observer_audit.main(["--observer", "0"])
        self.assertEqual(code, 0)
        self.assertIn("pid 4242 25.0% worker 14", err.getvalue())
        for leaked in ("uid", "12345", "shinaoka"):
            self.assertNotIn(leaked, err.getvalue())

    def test_host_role_defaults_to_development_and_can_be_the_measurement_host(self):
        with (mock.patch.object(record_run.platform, 'node', return_value='x'),
              mock.patch.object(record_run, 'host_info', wraps=record_run.host_info)):
            profiles = [{'name': 'p', 'cpu': 'c', 'logical_cpus': 1, 'l3': 'l', 'role': 'measurement'}]
            self.assertEqual(record_run.host_info('p', profiles)['role'], 'measurement')
            profiles[0].pop('role')
            self.assertEqual(record_run.host_info('p', profiles)['role'], 'development')

    def test_boost_on_is_refused_and_can_be_recorded(self):
        record_run.require_boost_disabled({'cpufreq_boost': '0'})              # disabled: no exit
        record_run.require_boost_disabled({})                                  # not exposed: no exit
        with self.assertRaisesRegex(SystemExit, 'boost/turbo is enabled'):
            record_run.require_boost_disabled({'cpufreq_boost': '1'})
        with self.assertRaisesRegex(SystemExit, 'boost/turbo is enabled'):
            record_run.require_boost_disabled({'intel_no_turbo': '0'})
        with mock.patch.dict(os.environ, {'FBENCH_ALLOW_BOOST': '1'}), \
             mock.patch('sys.stderr', new_callable=io.StringIO) as loud:
            record_run.require_boost_disabled({'cpufreq_boost': '1'})
            self.assertIn('frequency level is not fixed', loud.getvalue())

    def test_descriptor_path_can_be_named(self):
        alt = self.root / "alt-campaign.yaml"
        shutil.copy(self.root / "benchmarks/campaign.yaml", alt)
        os.environ["CAMPAIGN_DESCRIPTOR"] = "alt-campaign.yaml"
        try:
            d = descriptor.load_descriptor(self.root)
        finally:
            del os.environ["CAMPAIGN_DESCRIPTOR"]
        self.assertEqual(d["id"], "fixture-campaign")
        self.assertEqual(d.path.resolve(), alt.resolve())

    def test_every_manifest_validates(self):
        manifests = sorted((self.root / "data/results").rglob("run.yaml"))
        self.assertEqual(len(manifests), 2)
        for manifest in manifests:
            self.assertEqual(validate_run.validate(str(manifest)), [], f"{manifest}")

    def test_report_publish_and_index(self):
        run_a = self.root / RUN_A_REL
        self.assertEqual(report_run.main(["--run-dir", str(run_a)], root=self.root), 0)
        self.assertTrue((run_a / "report.md").exists())

        self.assertEqual(publish_report.main([str(run_a)], root=self.root), 0)
        index = self.root / "result/INDEX.md"
        self.assertTrue(index.exists())
        self.assertIn("fixture-kernels", index.read_text())
        # The generator reproduces what publication just wrote, byte for byte.
        self.assertEqual(gen_index.main(["--check"], root=self.root), 0)

        # And rewriting it changes nothing.
        before = index.read_bytes()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        self.assertEqual(index.read_bytes(), before)

    def _publish_a(self):
        run_a = self.root / RUN_A_REL
        self.assertEqual(report_run.main(["--run-dir", str(run_a)], root=self.root), 0)
        self.assertEqual(publish_report.main([str(run_a)], root=self.root), 0)
        return run_a

    def _move_pin(self):
        """A new commit in the measured checkout and the pin moved to it, without re-measuring."""
        (self.checkout / "NEXT").write_text("next\n")
        git(self.checkout, "add", "NEXT")
        git(self.checkout, "commit", "-q", "-m", "next")
        rev = git(self.checkout, "rev-parse", "HEAD")
        (self.root / "pins/fixture-rs.rev").write_text(f"# moved\n{rev}\n")
        return rev

    def _links(self, path):
        import re
        return re.findall(r"\[(result/[^\]]+)\]", path.read_text())

    def test_index_is_centred_on_the_pin_and_older_pages_move_to_history(self):
        self._publish_a()
        index, history = self.root / "result/INDEX.md", self.root / "result/HISTORY.md"
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        self.assertEqual(len(self._links(index)), 1)
        self.assertEqual(self._links(history), [])
        self.assertIn("[HISTORY.md](HISTORY.md)", index.read_text())

        self._move_pin()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        text = index.read_text()
        # The page is no longer at the pin: the cell is missing in the index, the page is history.
        self.assertEqual(self._links(index), [])
        self.assertIn("| missing |", text)
        self.assertEqual(len(self._links(history)), 1)
        self.assertIn("### `", history.read_text())
        # Moving the pin before re-measuring fails the gate: the pin has no current recording, and
        # the message names the pin and both ways out.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(gen_index.main(["--check"], root=self.root), 1)
        self.assertIn("pins/fixture-rs.rev", err.getvalue())
        self.assertIn("no current recording", err.getvalue())
        self.assertIn("record a publication at the pin, or keep the pin at the last measured revision",
                      err.getvalue())
        # The standalone command says the same.
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(pin_recorded.main([], root=self.root), 1)

    def test_check_passes_only_with_the_newest_publication_at_the_pin(self):
        self._publish_a()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        self.assertEqual(gen_index.main(["--check"], root=self.root), 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pin_recorded.main([], root=self.root), 0)

    def test_a_profile_named_twice_lists_each_page_once(self):
        suite = self.root / SUITE_REL
        suite.write_text(suite.read_text().replace(
            "optional_profiles: []", "optional_profiles:\n  - fixture-cpu"))
        self._publish_a()
        self._move_pin()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        links = self._links(self.root / "result/INDEX.md") + self._links(self.root / "result/HISTORY.md")
        self.assertEqual(len(links), len(set(links)))
        self.assertEqual(len(links), 1)

    def test_a_page_on_a_profile_the_suite_no_longer_names_is_still_listed(self):
        # The suite drops the profile: its page is still read (not lost from the index), shown
        # while it is at the pin and moved to the history when the pin moves.
        self._publish_a()
        suite = self.root / SUITE_REL
        suite.write_text(suite.read_text().replace(
            "required_profiles:\n  - fixture-cpu\noptional_profiles: []",
            "required_profiles: []\noptional_profiles: []"))
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        self.assertEqual(len(self._links(self.root / "result/INDEX.md")), 1)
        kernels = [line for line in (self.root / "result/INDEX.md").read_text().splitlines()
                   if line.startswith("| `fixture-kernels`")]
        self.assertTrue(kernels and not any("| missing |" in line for line in kernels))
        self._move_pin()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        self.assertEqual(self._links(self.root / "result/INDEX.md"), [])
        self.assertEqual(len(self._links(self.root / "result/HISTORY.md")), 1)

    def test_an_unpinned_profile_is_marked_in_the_index(self):
        profiles = self.root / "benchmarks/profiles.yaml"
        data = yaml.safe_load(profiles.read_text())
        data["profiles"][0]["pinned"] = False
        profiles.write_text(yaml.safe_dump(data))
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        cells = [line for line in (self.root / "result/INDEX.md").read_text().splitlines()
                 if line.startswith("| `fixture-kernels`")]
        self.assertTrue(cells and all("`fixture-cpu` (unpinned)" in line for line in cells), cells)

    def _second_profile_run(self):
        """Run A again on a second declared profile, published."""
        import yaml as _yaml
        profiles = self.root / "benchmarks/profiles.yaml"
        data = _yaml.safe_load(profiles.read_text())
        second = dict(data["profiles"][0], name="fixture-cpu-2", description="A second synthetic profile.")
        data["profiles"].append(second)
        profiles.write_text(_yaml.safe_dump(data, sort_keys=False))
        suite = self.root / SUITE_REL
        suite.write_text(suite.read_text().replace(
            "optional_profiles: []", "optional_profiles:\n  - fixture-cpu-2"))
        src = self.root / RUN_A_REL
        dst = self.root / "data/results/fixture-cpu-2/fixture-kernels" / src.name
        shutil.copytree(src, dst)
        manifest = dst / "run.yaml"
        manifest.write_text(manifest.read_text().replace("target_profile: fixture-cpu\n",
                                                         "target_profile: fixture-cpu-2\n"))
        self.assertEqual(report_run.main(["--run-dir", str(dst)], root=self.root), 0)
        self.assertEqual(publish_report.main([str(dst)], root=self.root), 0)
        return dst

    def test_site_has_one_section_per_profile_and_agrees_with_the_history(self):
        import re
        from campaign_toolkit import site
        self._publish_a()
        self._second_profile_run()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        out = site.write_site(self.root / "result", root=self.root).read_text()
        self.assertIn('<h2 id="fixture-cpu">', out)
        self.assertIn('<h2 id="fixture-cpu-2">', out)
        self.assertLess(out.index('id="fixture-cpu"'), out.index('id="fixture-cpu-2"'))
        self.assertEqual(out.count('<p class="summary">pin: '), 2)
        self.assertIn("power: ", out)
        # Every page link on the landing is internal: the converted HTML beside the page.
        pages = re.findall(r'<li><a href="([^"]+)"', out)
        self.assertEqual(len(pages), 2)
        for href in pages:
            self.assertFalse(href.startswith("http"), href)
            self.assertTrue(href.endswith(".html"), href)
            self.assertIn("<table>", (self.root / "result" / href).read_text())

        # The pin moves: both pages become history, and the two history lists agree.
        self._move_pin()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        out = site.write_site(self.root / "result", root=self.root).read_text()
        self.assertNotIn('<li><a href=', out.split("<h2 id=")[1] + out.split("<h2 id=")[2])
        history = (self.root / "result/history.html").read_text()
        listed = set(re.findall(r'<ul class="older">(.*?)</ul>', history, re.S)[0].split("</li>"))
        listed = {re.sub(r".*>([^<]+\.md)</a>.*", r"\1", item, flags=re.S) for item in listed if ".md" in item}
        documented = {link.removeprefix("result/") for link in self._links(self.root / "result/HISTORY.md")}
        self.assertEqual(listed, documented)
        self.assertEqual(len(documented), 2)

    def test_at_pin_reads_every_identity_by_commit(self):
        row = dict(library_commit="a" * 40, upstream_commit="b" * 40, upstream_ref="v1.0")
        self.assertTrue(gen_index.at_pin(row, {"library": "a" * 40}))
        self.assertTrue(gen_index.at_pin(row, {"library": "a" * 12, "upstream": "b" * 40}))
        # An upstream-only pin move takes the page off the pin; an unresolved pin matches nothing.
        self.assertFalse(gen_index.at_pin(row, {"library": "a" * 40, "upstream": "c" * 40}))
        self.assertFalse(gen_index.at_pin(row, {"library": "a" * 40, "upstream": ""}))
        self.assertFalse(gen_index.at_pin(row, {"library": "c" * 40}))

    def test_a_tag_pin_is_compared_by_the_commit_it_names(self):
        # A recorder may write the nearest preceding tag as the ref, so a descendant of the
        # tag carries the tag's name; only the tagged commit is at the pin.
        tagged = git(self.checkout, "rev-parse", "HEAD")
        git(self.checkout, "tag", "v1.0")
        descendant = self._move_pin()
        self.assertEqual(gen_index.resolve_pin("v1.0", self.checkout), tagged)
        self.assertEqual(gen_index.resolve_pin(descendant, self.checkout), descendant)
        self.assertEqual(gen_index.resolve_pin("no-such-tag", self.checkout), "")
        resolved = {"library": "a" * 40, "upstream": gen_index.resolve_pin("v1.0", self.checkout)}
        on_tag = dict(library_commit="a" * 40, upstream_commit=tagged, upstream_ref="v1.0")
        after_tag = dict(library_commit="a" * 40, upstream_commit=descendant, upstream_ref="v1.0")
        self.assertTrue(gen_index.at_pin(on_tag, resolved))
        self.assertFalse(gen_index.at_pin(after_tag, resolved))

    def test_a_removed_suite_keeps_its_pages_in_the_history(self):
        self._publish_a()
        (self.root / SUITE_REL).unlink()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        self.assertEqual(self._links(self.root / "result/INDEX.md"), [])
        history = self.root / "result/HISTORY.md"
        self.assertEqual(len(self._links(history)), 1)
        self.assertIn("retired", history.read_text())

    def test_the_site_finds_its_campaign_without_an_explicit_root(self):
        from campaign_toolkit import site
        self._publish_a()
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        out = site.write_site(self.root / "result").read_text()
        self.assertIn('<p class="summary">pin: ', out)
        self.assertNotIn("pin: none", out)
        # A campaign that keeps its descriptor elsewhere names it through CAMPAIGN_DESCRIPTOR.
        alt = self.root / "alt-campaign.yaml"
        shutil.move(self.root / "benchmarks/campaign.yaml", alt)
        os.environ["CAMPAIGN_DESCRIPTOR"] = "alt-campaign.yaml"
        try:
            out = site.write_site(self.root / "result", root=self.root).read_text()
        finally:
            del os.environ["CAMPAIGN_DESCRIPTOR"]
        self.assertIn('<p class="summary">pin: ', out)
        self.assertNotIn("pin: none", out)

    def test_index_reports_absent_checkout_only_when_something_is_recorded(self):
        # A campaign that has measured nothing has no currency to compute, so an absent
        # checkout is a note rather than a failure; once a page exists it is the reason
        # the index cannot say whether that page is current. The check still fails on the pin:
        # nothing is recorded at it, which is the one thing the gate does not let pass.
        root = pathlib.Path(self.tmp.name) / "empty"
        shutil.copytree(FIXTURE, root)
        shutil.rmtree(root / "extern", ignore_errors=True)
        shutil.rmtree(root / "data", ignore_errors=True)
        suite = root / SUITE_REL
        suite.write_text(suite.read_text().replace(
            "required_profiles:\n  - fixture-cpu\noptional_profiles: []",
            "required_profiles: []\noptional_profiles:\n  - fixture-cpu"))
        self.assertEqual(gen_index.main(["--write"], root=root), 0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(gen_index.main(["--check"], root=root), 1)
        self.assertNotIn("absent", err.getvalue())
        self.assertIn("FAIL pins/fixture-rs.rev", err.getvalue())
        self.assertEqual(len(err.getvalue().strip().splitlines()), 1, err.getvalue())

    def test_dual_identity_index_names_both_revisions(self):
        # A campaign that records a baseline prints the fork identity in every line that
        # carries the revision identity, so two revisions cannot be read as one.
        import yaml as _yaml
        path = self.root / "benchmarks/campaign.yaml"
        data = _yaml.safe_load(path.read_text())
        data["identities"] = ["library", "upstream"]
        data["upstream"] = {
            "name": "fixture-upstream", "url": "https://example.invalid/upstream",
            "pin_file": "pins/fixture-rs.rev", "extern_dir": "extern/upstream",
            "pin_env": {"rev": "UP_REV", "dirty": "UP_DIRTY", "dir": "UP_DIR"},
        }
        data["page_name"] = "{library12}-{upstream12}{vendor}{dirty}"
        path.write_text(_yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)
        text = gen_index.render([], [], {"library": "a" * 40, "upstream": "b" * 40}, "none")
        self.assertIn("- Reference fork revision", text)
        self.assertIn("fork revision, upstream revision,", text)
        self.assertNotIn("library revision", text)

    def test_declared_case_axes_split_cells(self):
        # A campaign that declares an extra CSV axis must not pool two values of it: the cell
        # key carries the axis, so two orders are two cells, and a three-index shape keeps its
        # `k` rather than being read as a rectangle.
        import yaml as _yaml
        path = self.root / "benchmarks/campaign.yaml"
        data = _yaml.safe_load(path.read_text())
        data["case_axes"] = ["order"]
        data["case_label"] = "`{family}/{dims}/b{batch}` {order} {threads}T {row}"
        data["csv_columns"] = data["csv_columns"][:3] + ["order"] + data["csv_columns"][3:] + ["k"]
        path.write_text(_yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)
        row = dict(regime="r", family="f", dtype="f64", order="c", m="4", n="4", k="",
                   batch="1", row="algo-lane", threads="1")
        cell = campaign.cell_of(row)
        self.assertEqual(campaign.case_label(cell), "`f/n4/b1` c 1T algo-lane")
        self.assertNotEqual(cell, campaign.cell_of(dict(row, order="f")))
        gemm = campaign.cell_of(dict(row, m="4096", n="240", k="16"))
        self.assertEqual(campaign.case_dims(gemm.m, gemm.n, gemm.k), "4096x16x240")
        self.assertIn("4096x16x240", campaign.case_label(gemm))

    def test_run_schema_takes_a_declared_axis_and_a_three_index_shape(self):
        # The manifest schema has to accept what a dual-identity, order-axed campaign records:
        # an `order` on the run spec, and a three-index shape in a population's grid.
        import json
        import yaml as _yaml
        schema = json.loads((TOOLKIT / "campaign_toolkit/schemas/benchmark-run.schema.json")
                            .read_text())
        manifest = _yaml.safe_load((self.root / RUN_A_REL / "run.yaml").read_text())
        manifest["run_spec"]["order"] = ["c", "f"]
        manifest["run_spec"]["populations"][0]["n"] = ["4x4x4"]
        jsonschema_lite.validate(manifest, schema)

    def test_compare_runs(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = compare_runs.main([str(self.root / RUN_A_REL), str(self.root / RUN_B_REL)],
                                   root=self.root)
        self.assertEqual(rc, 0)
        out = buffer.getvalue()
        self.assertIn(" -> ", out)
        self.assertIn("- vendor arm: `openblas` on both sides", out)
        self.assertIn("## Per cell", out)
        self.assertIn("## Per family", out)

    def test_compare_refuses_two_vendor_arms(self):
        other = self.root / RUN_B_REL / "run.yaml"
        other.write_text(other.read_text().replace("name: openblas", "name: mkl", 1))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), self.assertRaises(SystemExit):
            compare_runs.main([str(self.root / RUN_A_REL), str(self.root / RUN_B_REL)], root=self.root)

    def test_bad_descriptor_is_refused(self):
        bad = pathlib.Path(self.tmp.name) / "bad"
        shutil.copytree(FIXTURE, bad)
        text = (bad / "benchmarks/campaign.yaml").read_text()
        text = "\n".join(line for line in text.splitlines() if not line.startswith("page_name:"))
        (bad / "benchmarks/campaign.yaml").write_text(text)
        with self.assertRaises(SystemExit):
            descriptor.load_descriptor(bad)


    def test_profile_reference_resolves_and_is_used(self):
        # A campaign opts into a shared profile by naming it; the body comes from
        # the toolkit, so a corrected profile reaches every campaign that measures it.
        (self.root / "benchmarks/profiles.yaml").write_text(
            "schema_version: 1\nprofiles:\n  - zen5-cpu\n")
        d = descriptor.load_descriptor(self.root)
        self.assertEqual(d.profile_names(), ["zen5-cpu"])
        self.assertEqual(d.profiles()[0]["cpu"], "AMD Ryzen AI 9 HX 470")

    def test_union_index_over_one_and_two_campaigns(self):
        def publish(root):
            run_a = root / RUN_A_REL
            self.assertEqual(report_run.main(["--run-dir", str(run_a)], root=root), 0)
            self.assertEqual(publish_report.main([str(run_a)], root=root), 0)
            self.assertEqual(gen_index.main(["--write"], root=root), 0)

        publish(self.root)
        second = pathlib.Path(self.tmp.name) / "campaign2"
        shutil.copytree(self.root, second)
        campaign = second / "benchmarks/campaign.yaml"
        campaign.write_text(campaign.read_text().replace("fixture-campaign", "second-campaign"))
        publish(second)

        out = pathlib.Path(self.tmp.name) / "union.md"
        # A campaign root and an already-published INDEX.md are both inputs.
        rc = union_index.main([str(self.root), str(second / "result/INDEX.md"),
                               "--out", str(out)])
        self.assertEqual(rc, 0)
        text = out.read_text()
        self.assertIn("| campaign | suite | profile |", text)
        self.assertIn("| `fixture-campaign` | `fixture-kernels` |", text)
        self.assertIn("| `second-campaign` | `fixture-kernels` |", text)

        # One campaign is the same code path, not a special case.
        single = pathlib.Path(self.tmp.name) / "single.md"
        self.assertEqual(union_index.main([str(self.root), "--out", str(single)]), 0)
        text = single.read_text()
        self.assertIn("| `fixture-campaign` |", text)
        self.assertNotIn("second-campaign", text)


class AllocationJudgeTest(unittest.TestCase):
    """allocation.judge: the declared-versus-recorded comparison and the #171 symmetry rule."""

    def cells(self, cpus, n=3, placement='allocated'):
        return [{'observed_cpus': cpus, 'placement': placement} for _ in range(n)]

    def numa(self):
        """ohtaka-fat: four nodes of 28 CPUs, CPU k on node k mod 4."""
        return {str(k): ','.join(str(c) for c in range(k, 112, 4)) for k in range(4)}

    def test_a_symmetric_recorded_set_equal_to_its_declaration_passes(self):
        declared = ','.join(str(c) for c in sorted(
            [k + 4 * i for k, n in zip((0, 1, 2), (6, 5, 5)) for i in range(n)]))
        record = allocation.judge({'16': declared}, {16: self.cells(declared)}, self.numa())
        row = record['rows']['16']
        self.assertTrue(record['ok'], row['problems'])
        self.assertEqual((row['nodes'], row['cells'], row['placement'], row['symmetric']),
                         ('6/5/5/0', 3, 'allocated', True))

    def test_the_old_32T_row_28_on_one_node_and_4_on_another_fails_the_symmetry_rule(self):
        cpus = [4 * i for i in range(28)] + [1, 5, 9, 13]
        declared = ','.join(map(str, cpus))
        record = allocation.judge({'32': declared}, {32: self.cells(declared)}, self.numa())
        self.assertFalse(record['ok'])
        self.assertEqual(record['rows']['32']['nodes'], '28/4/0/0')
        self.assertTrue(any('differ by more than one' in p for p in record['rows']['32']['problems']))
        self.assertTrue(record['rows']['32']['matches_declaration'], 'it matched; it was the declaration that was wrong')

    def test_an_empty_node_inside_the_span_of_a_row_fails(self):
        cpus = [0, 4, 8, 3, 7, 11]                      # nodes 0 and 3, nodes 1 and 2 empty
        declared = ','.join(map(str, sorted(cpus)))
        record = allocation.judge({'6': declared}, {6: self.cells(declared)}, self.numa())
        self.assertTrue(any('empty' in p for p in record['rows']['6']['problems']))

    def test_slurm_giving_fewer_cpus_than_the_label_fails_the_row(self):
        declared = '0,4,8,12'
        record = allocation.judge({'4': declared}, {4: self.cells('0,4')}, self.numa())
        self.assertFalse(record['ok'])
        self.assertIn('declared `0,4,8,12` but the measured process was allowed `0,4` (2 CPUs, not 4)',
                      record['rows']['4']['problems'][0])
        self.assertFalse(record['rows']['4']['matches_declaration'])

    def test_cells_that_disagree_or_do_not_say_who_placed_them_fail(self):
        cells = [{'observed_cpus': '0-3', 'placement': 'declared'},
                 {'observed_cpus': '4-7', 'placement': 'allocated'}, None, {'observed_cpus': '0-3'}]
        problems = allocation.judge({'4': '0-3'}, {4: cells}, None)['rows']['4']['problems']
        joined = ' | '.join(problems)
        for expect in ('1 of 4 cells reported no', 'ran on different CPU sets', 'disagree on who placed',
                       'did not say who placed it'):
            self.assertIn(expect, joined)

    def test_a_row_with_no_cell_is_unverified(self):
        record = allocation.judge({'8': '0-7'}, {}, None)
        self.assertFalse(record['ok'])
        self.assertIn('unverified', record['rows']['8']['problems'][0])

    def test_unreadable_and_stray_cpus_are_problems_not_crashes(self):
        bad = allocation.judge({'2': '0,1'}, {2: [{'observed_cpus': 'x', 'placement': 'declared'}]}, None)
        self.assertIn("unreadable observed_cpus 'x'", bad['rows']['2']['problems'][0])
        stray = allocation.judge({'2': '0,500'}, {2: self.cells('0,500')}, {'0': '0-3'})
        self.assertTrue(any('in no NUMA node' in p for p in stray['rows']['2']['problems']))

    def test_the_sidecar_is_read_beside_its_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = pathlib.Path(tmp) / 'run0.csv'
            self.assertIsNone(allocation.read_sidecar(csv_path))
            pathlib.Path(str(csv_path) + '.affinity').write_text(
                'observed_cpus: 0-3,8\ncpu_count: 5\nsource: Cpus_allowed_list of /proc/self/status\n')
            side = allocation.read_sidecar(csv_path)
            self.assertEqual((side['observed_cpus'], side['source']),
                             ('0-3,8', 'Cpus_allowed_list of /proc/self/status'))


class AllocationManifestCheckTest(unittest.TestCase):
    """validate_run.allocation_errors: `matches_declaration` compares CPU sets, not strings (#172).

    ohtaka-fat interleaves its rows over the nodes (CPU k on node k mod 4), so a declaration is
    neither ascending nor contiguous while the recorded side is its range-compressed form. The two
    sides of a row that reports matching really are the same set.
    """

    # The three rows job 3257241 wrote: declared as the suite interleaves them, recorded as the
    # harness prints its Cpus_allowed_list. Fixed strings, not built here, because these are the
    # exact values that were refused.
    INTERLEAVED = (
        (16, '0,4,8,12,16,20,1,5,9,13,17,2,6,10,14,18', '0-2,4-6,8-10,12-14,16-18,20'),
        (32, '0,4,8,12,16,20,24,28,1,5,9,13,17,21,25,29,2,6,10,14,18,22,26,30,3,7,11,15,19,23,27,31',
         '0-31'),
        (64, '0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,1,5,9,13,17,21,25,29,33,37,41,45,49,53,57,61,'
             '2,6,10,14,18,22,26,30,34,38,42,46,50,54,58,62,3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63',
         '0-63'),
    )

    def manifest(self, rows, recorded=None):
        """A manifest carrying only what allocation_errors reads; `recorded` overrides a row's set."""
        recorded = recorded or {}
        return {'threads': {
            'counts': [threads for threads, _, _ in rows],
            'cpu_sets': {str(threads): declared for threads, declared, _ in rows},
            'allocation': {
                'ok': True,
                'rows': {str(threads): {
                    'placement': 'allocated', 'declared': declared,
                    'recorded': recorded.get(threads, recording),
                    'matches_declaration': True, 'cells': 3, 'problems': []}
                    for threads, declared, recording in rows},
            }}}

    def test_the_three_interleaved_rows_validate(self):
        self.assertEqual(validate_run.allocation_errors(self.manifest(self.INTERLEAVED)), [])

    def test_a_recorded_set_missing_one_cpu_fails_and_names_it(self):
        errors = validate_run.allocation_errors(
            self.manifest(self.INTERLEAVED[:1], recorded={16: '0-2,4-6,8-10,12-14,16-17,20'}))
        self.assertEqual(len(errors), 1)
        self.assertIn('missing 18', errors[0])
        self.assertIn('unexpected none', errors[0])

    def test_a_recorded_set_with_one_cpu_too_many_fails_and_names_it(self):
        errors = validate_run.allocation_errors(
            self.manifest(self.INTERLEAVED[:1], recorded={16: '0-2,4-6,8-10,12-14,16-19,20'}))
        self.assertEqual(len(errors), 1)
        self.assertIn('missing none', errors[0])
        self.assertIn('unexpected 19', errors[0])

    def test_a_reversed_range_and_another_order_are_the_same_set(self):
        rows = ((16, '0-2,4-6,8-10,12-14,16-18,20', ' 20,18-16,14-12, 10-8,6-4,2-0'))
        self.assertEqual(validate_run.allocation_errors(self.manifest((rows,))), [])

    def test_a_different_cpu_set_still_fails(self):
        rows = ((16, '0-2,4-6', '0-2,4-7'),)
        errors = validate_run.allocation_errors(self.manifest(rows))
        self.assertEqual(len(errors), 1)
        self.assertIn('unexpected 7', errors[0])

    def test_a_list_that_is_not_cpu_ids_is_reported_not_a_crash(self):
        errors = validate_run.allocation_errors(self.manifest(((16, 'unpinned', '0-2'),)))
        self.assertIn('not a list of CPU ids', errors[0])


class CampaignSchemaTest(unittest.TestCase):
    """A descriptor without cargo features must load: some campaigns pick their vendor by environment."""

    def test_features_are_optional(self):
        import copy
        import json

        import yaml

        from campaign_toolkit import jsonschema_lite
        fixture = pathlib.Path(__file__).parent / 'fixture/benchmarks/campaign.yaml'
        schema = json.loads((pathlib.Path(__file__).parent.parent
                             / 'campaign_toolkit/schemas/campaign.schema.json').read_text())
        descriptor = yaml.safe_load(fixture.read_text())
        jsonschema_lite.validate(descriptor, schema)                    # the fixture, with features
        without = copy.deepcopy(descriptor)
        without['measured'].pop('features')
        jsonschema_lite.validate(without, schema)                       # accepted: vendor from the environment
        self.assertNotIn('features', schema['properties']['measured']['required'])


class VendorFamiliesTest(unittest.TestCase):
    """`vendor_families` narrows one arm's declared families; every other arm keeps the full set."""

    SUITE = {
        "family_groups": {"a": ["gemm", "lu"], "b": ["qr", "svd"]},
        "runs": [{"threads": [1], "dtypes": ["f64"], "engines": [],
                  "vendor_families": {"openblas": ["gemm", "lu"]},
                  "populations": [{"regime": "r-ab", "groups": ["a", "b"], "n": [8], "batch": [1]},
                                  {"regime": "r-b", "groups": ["b"], "n": [8], "batch": [1]}]}],
    }

    def test_a_named_arm_gets_only_its_families_and_loses_empty_populations(self):
        got = campaign.populations(self.SUITE, "openblas")
        self.assertEqual([(p["regime"], p["families"]) for p in got], [("r-ab", ["gemm", "lu"])])

    def test_other_arms_and_the_arm_less_view_keep_the_full_set(self):
        for vendor in ("mkl", None):
            got = campaign.populations(self.SUITE, vendor)
            self.assertEqual([(p["regime"], p["families"]) for p in got],
                             [("r-ab", ["gemm", "lu", "qr", "svd"]), ("r-b", ["qr", "svd"])])

    def test_a_suite_without_the_field_is_unchanged(self):
        suite = {**self.SUITE, "runs": [{k: v for k, v in self.SUITE["runs"][0].items()
                                         if k != "vendor_families"}]}
        self.assertEqual(campaign.populations(suite, "openblas"), campaign.populations(suite))

    def test_the_schema_accepts_the_field(self):
        schema = json.loads((TOOLKIT / "schemas/benchmark-suite.schema.json").read_text())
        run = schema["properties"]["runs"]["items"]["properties"]
        self.assertIn("vendor_families", run)


class CpuSetsTest(unittest.TestCase):
    """Which CPUs a thread row runs on: the suite's list, the suite's entry for a profile, or the
    profile's own `thread_rows` (tensor4all-meta#76 3.3: the zen2-cpu smoke ran on zen5 CPUs)."""

    # The sets the four recorded campaigns declare for zen5-cpu, and the threads they pair them with.
    RECORDED = {"faer-kernels": ([1, 4, 8], ["4", "4-7", "4-11"]),
                "faer-kernels-large": ([4, 8], ["4-7", "4-11"]),
                "tlinalg": ([8], ["4-11"]),
                "tcontract/cpueinsum": ([1, 4], ["4", "4-7"])}

    @staticmethod
    def suite(threads, cpu_sets, profiles=("zen5-cpu",)):
        return {"required_profiles": [], "optional_profiles": list(profiles),
                "runs": [{"threads": threads, "cpu_sets": cpu_sets}]}

    @staticmethod
    def before(suite, threads):
        """The resolution as it was before profiles could pin rows: the suite's list, by position."""
        spec = suite["runs"][0]
        return {str(t): spec["cpu_sets"][spec["threads"].index(t)] for t in threads}

    def test_a_recorded_zen5_list_keeps_its_cpus_on_the_shared_and_an_inline_profile(self):
        shared = descriptor.shared_profile("zen5-cpu")            # declares rows 0 / 0-3 / 4-11
        inline = {k: v for k, v in shared.items() if k not in ("thread_rows", "smt")}
        for name, (threads, sets) in self.RECORDED.items():
            suite = self.suite(threads, sets)
            for profile in (shared, inline):
                for chosen in [threads] + [[t] for t in threads]:
                    got, source = campaign.cpu_sets_for(suite, profile, chosen)
                    self.assertEqual(got, self.before(suite, chosen), name)
                    self.assertEqual(source, "the suite's cpu_sets")

    def test_naming_the_profile_keeps_the_same_cpus(self):
        for name, (threads, sets) in self.RECORDED.items():
            mapped = self.suite(threads, {"zen5-cpu": sets}, ("zen5-cpu", "zen2-cpu"))
            got, _ = campaign.cpu_sets_for(mapped, descriptor.shared_profile("zen5-cpu"), threads)
            self.assertEqual(got, self.before(self.suite(threads, sets), threads), name)

    def test_a_profile_the_mapping_does_not_name_takes_its_own_rows(self):
        zen2 = descriptor.shared_profile("zen2-cpu")
        suite = self.suite([1, 4, 8, 64], {"zen5-cpu": ["4", "4-7", "4-11", "0-63"]},
                           ("zen5-cpu", "zen2-cpu"))
        got, source = campaign.cpu_sets_for(suite, zen2, [1, 4, 8, 64])
        self.assertEqual(got, {"1": "0", "4": "0-3", "8": "0-7", "64": "0-63"})
        self.assertEqual(source, "the thread_rows of zen2-cpu")
        got, _ = campaign.cpu_sets_for(suite, zen2, [8])
        self.assertEqual(got, {"8": "0-7"})                            # one CCD, not zen5's 4-11

    def test_a_row_neither_side_declares_is_refused(self):
        zen2 = descriptor.shared_profile("zen2-cpu")
        suite = self.suite([1, 2], {"zen5-cpu": ["4", "4-5"]}, ("zen5-cpu", "zen2-cpu"))
        with self.assertRaises(SystemExit) as caught:
            campaign.cpu_sets_for(suite, zen2, [2])
        self.assertIn("not for [2]", str(caught.exception))
        rowless = {"name": "bare-cpu"}
        with self.assertRaises(SystemExit):
            campaign.cpu_sets_for(self.suite([1], {"zen5-cpu": ["4"]}), rowless, [1])

    def test_an_unpinned_profile_records_a_marker_not_a_borrowed_list(self):
        mac = descriptor.shared_profile("apple-m4max")
        for suite in (self.suite([1, 4], ["4", "4-7"]), self.suite([1, 4], {"zen5-cpu": ["4", "4-7"]})):
            got, source = campaign.cpu_sets_for(suite, mac, [1, 4])
            self.assertEqual(got, {"1": campaign.UNPINNED, "4": campaign.UNPINNED})
            self.assertIn("unpinned", source)

    def test_a_mapping_is_checked_list_by_list(self):
        campaign.check_cpu_sets(self.suite([1, 4], {"zen5-cpu": ["4", "4-7"]}))
        with self.assertRaises(SystemExit):
            campaign.check_cpu_sets(self.suite([1, 4], {"zen5-cpu": ["4", "4-5"]}))
        with self.assertRaises(SystemExit):
            campaign.check_cpu_sets(self.suite([1, 4], {"zen5-cpu": ["4"]}))

    def test_the_suite_schema_takes_a_list_or_a_mapping(self):
        import json
        schema = json.loads((TOOLKIT / "campaign_toolkit/schemas/benchmark-suite.schema.json").read_text())
        cpu_sets = schema["properties"]["runs"]["items"]["properties"]["cpu_sets"]
        jsonschema_lite.validate(["4", "4-7"], cpu_sets)
        jsonschema_lite.validate({"zen5-cpu": ["4", "4-7"]}, cpu_sets)
        for bad in ({}, {"zen5-cpu": "4"}, [""], "4"):
            with self.assertRaises(jsonschema_lite.ValidationError):
                jsonschema_lite.validate(bad, cpu_sets)

    def declare(self, cpu_sets, profiles, profile_threads=None):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        root = tmp / "campaign"
        shutil.copytree(FIXTURE, root)
        listing = root / "benchmarks/profiles.yaml"
        listing.write_text(listing.read_text() + "  - zen2-cpu\n")
        for path in (root / "benchmarks/suites").glob("*.yaml"):
            suite = yaml.safe_load(path.read_text())
            suite["required_profiles"], suite["optional_profiles"] = [], list(profiles)
            suite["runs"][0]["cpu_sets"] = cpu_sets
            if profile_threads is not None:
                suite["runs"][0]["profile_threads"] = profile_threads
            path.write_text(yaml.safe_dump(suite, sort_keys=False))
        out = io.StringIO()
        with mock.patch.dict(os.environ):
            os.environ.pop("CAMPAIGN_DESCRIPTOR", None)
            return declarations.check(root, out=out)

    def test_declarations_ask_a_shared_list_to_name_its_profile(self):
        self.assertEqual(self.declare(["0"], ["fixture-cpu"]), [])
        problems = self.declare(["0"], ["fixture-cpu", "zen2-cpu"])
        self.assertTrue(problems and all("name the profile" in p for p in problems), problems)
        self.assertEqual(self.declare({"fixture-cpu": ["0"]}, ["fixture-cpu", "zen2-cpu"]), [])
        problems = self.declare({"zen5-cpu": ["0"]}, ["fixture-cpu", "zen2-cpu"])
        self.assertTrue(problems and any("does not list" in p for p in problems), problems)

    # colmat-benchmark#137: evo2 measures 16T (one thread per physical core, cpus 0-15) beside the
    # 1/4/8T grid that zen5-cpu publishes, and zen5-cpu's rows must not move.
    def scoped(self, cpu_sets=None):
        suite = self.suite([1, 4, 8], cpu_sets or {"zen5-cpu": ["4", "4-7", "4-11"]},
                           ("zen5-cpu", "evo2-zen5-16c"))
        suite["runs"][0]["profile_threads"] = {"evo2-zen5-16c": [1, 4, 8, 16]}
        return suite

    def test_profile_threads_adds_a_row_for_one_profile_only(self):
        suite = self.scoped()
        evo2, zen5 = descriptor.shared_profile("evo2-zen5-16c"), descriptor.shared_profile("zen5-cpu")
        self.assertEqual(campaign.threads_for(suite, "evo2-zen5-16c"), [1, 4, 8, 16])
        self.assertEqual(campaign.threads_for(suite, "zen5-cpu"), [1, 4, 8])
        self.assertEqual(campaign.threads_for(suite, None), [1, 4, 8])
        got, source = campaign.cpu_sets_for(suite, evo2, [1, 4, 8, 16])
        self.assertEqual(got, {"1": "1", "4": "0-3", "8": "0-7", "16": "0-15"})
        self.assertEqual(source, "the thread_rows of evo2-zen5-16c")
        got, _ = campaign.cpu_sets_for(suite, zen5, [1, 4, 8])
        self.assertEqual(got, {"1": "4", "4": "4-7", "8": "4-11"})
        campaign.check_cpu_sets(suite)

    def test_a_profile_threads_entry_named_in_cpu_sets_pairs_with_its_own_list(self):
        suite = self.scoped({"zen5-cpu": ["4", "4-7", "4-11"],
                             "evo2-zen5-16c": ["0", "0-3", "0-7", "0-15"]})
        campaign.check_cpu_sets(suite)
        got, source = campaign.cpu_sets_for(suite, descriptor.shared_profile("evo2-zen5-16c"), [16])
        self.assertEqual((got, source), ({"16": "0-15"}, "the suite's cpu_sets for evo2-zen5-16c"))
        # a list paired with the shared 1/4/8 grid is refused for the profile's four budgets
        with self.assertRaises(SystemExit):
            campaign.check_cpu_sets(self.scoped({"evo2-zen5-16c": ["0", "0-3", "0-7"]}))

    def test_profile_threads_refuses_one_shared_cpu_list(self):
        with self.assertRaises(SystemExit) as caught:
            campaign.check_cpu_sets(self.scoped(["4", "4-7", "4-11"]))
        self.assertIn("mapping", str(caught.exception))

    def test_coverage_is_judged_against_the_profiles_own_grid(self):
        suite = self.scoped()
        suite["runs"][0].update(dtypes=["f64"], engines=["e"])

        def manifest(profile, counts):
            return {"target_profile": profile, "threads": {"counts": counts},
                    "run_spec": {"populations": [{"regime": "r"}], "dtypes": ["f64"], "engines": ["e"]}}

        with mock.patch.object(campaign, "vendor_of_engines", return_value=None), \
                mock.patch.object(campaign, "populations", return_value=[{"regime": "r"}]), \
                mock.patch.object(campaign, "population_covers", return_value=True), \
                mock.patch.object(campaign, "same_populations", return_value=True), \
                mock.patch.object(campaign, "engines_for_vendor", return_value=["e"]), \
                mock.patch.object(campaign, "canonical_engines", side_effect=list):
            self.assertEqual(campaign.coverage_of(suite, manifest("zen5-cpu", [1, 4, 8])), "full")
            self.assertEqual(campaign.coverage_of(suite, manifest("evo2-zen5-16c", [1, 4, 8, 16])), "full")
            # the 1/4/8T arms recorded before the row was declared stay, as a partial run
            self.assertEqual(campaign.coverage_of(suite, manifest("evo2-zen5-16c", [1, 4, 8])), "partial")
            self.assertEqual(campaign.coverage_of(suite, manifest("evo2-zen5-16c", [16])), "partial")
            # zen5-cpu does not gain the row
            self.assertEqual(campaign.coverage_of(suite, manifest("zen5-cpu", [16])), "declaration-changed")

    def test_a_population_may_scope_itself_to_a_profile_and_its_own_threads(self):
        from campaign_toolkit import cells
        suite = {
            "required_profiles": [],
            "optional_profiles": ["zen5-cpu", "evo2-zen5-16c"],
            "family_groups": {"g": ["householder_factor"]},
            "runs": [{
                "threads": [8],
                "cpu_sets": {"zen5-cpu": ["4-11"]},
                "dtypes": ["f64"],
                "engines": ["algo-lane"],
                "populations": [
                    {"regime": "all", "groups": ["g"], "n": ["8"], "batch": [1]},
                    {"regime": "evo-only", "groups": ["g"], "n": ["16x8"], "batch": [1],
                     "profiles": ["evo2-zen5-16c"], "threads": [1, 4, 8, 16]},
                ],
            }],
        }
        self.assertEqual([p["regime"] for p in campaign.populations(suite, None, "zen5-cpu")],
                         ["all"])
        self.assertEqual([p["regime"] for p in campaign.populations(suite, None, "evo2-zen5-16c")],
                         ["all", "evo-only"])
        self.assertEqual(campaign.threads_for(suite, "zen5-cpu"), [8])
        self.assertEqual(campaign.threads_for(suite, "evo2-zen5-16c"), [1, 4, 8, 16])
        zen = cells.declared_cells(suite, None, "zen5-cpu")
        self.assertEqual({(c["regime"], c["threads"]) for c in zen}, {("all", 8)})
        evo = cells.declared_cells(suite, None, "evo2-zen5-16c")
        self.assertEqual({(c["regime"], c["threads"]) for c in evo},
                         {("all", 8), ("evo-only", 1), ("evo-only", 4),
                          ("evo-only", 8), ("evo-only", 16)})

    def test_cpu_sets_pair_with_scoped_population_threads(self):
        suite = {
            "required_profiles": [],
            "optional_profiles": ["zen5-cpu", "evo2-zen5-16c"],
            "family_groups": {"g": ["householder_factor"]},
            "runs": [{
                "threads": [8],
                "cpu_sets": {"zen5-cpu": ["4-11"],
                             "evo2-zen5-16c": ["8", "0-3", "0-7", "0-15"]},
                "dtypes": ["f64"], "engines": ["algo-lane"],
                "populations": [
                    {"regime": "all", "groups": ["g"], "n": ["8"], "batch": [1]},
                    {"regime": "scoped", "groups": ["g"], "n": ["16x8"], "batch": [1],
                     "profiles": ["evo2-zen5-16c"], "threads": [1, 4, 8, 16]},
                ],
            }],
        }
        campaign.check_cpu_sets(suite)
        evo2 = descriptor.shared_profile("evo2-zen5-16c")
        zen5 = descriptor.shared_profile("zen5-cpu")
        got, source = campaign.cpu_sets_for(suite, evo2, [1, 4, 8, 16])
        self.assertEqual(got, {"1": "8", "4": "0-3", "8": "0-7", "16": "0-15"})
        self.assertEqual(source, "the suite's cpu_sets for evo2-zen5-16c")
        self.assertEqual(campaign.cpu_sets_for(suite, zen5, [8])[0], {"8": "4-11"})
        # A list paired with only the suite-wide grid is refused for the resolved four budgets.
        bad = copy.deepcopy(suite)
        bad["runs"][0]["cpu_sets"]["evo2-zen5-16c"] = ["0-7"]
        with self.assertRaises(SystemExit):
            campaign.check_cpu_sets(bad)
        # Both places use the same resolved order, so an 8T budget is never pinned to the
        # one-CPU set of a suite that lists its base budgets as [8, 1].
        swapped = copy.deepcopy(suite)
        swapped["runs"][0]["threads"] = [8, 1]
        swapped["runs"][0]["cpu_sets"] = {"zen5-cpu": ["4-11", "4"],
                                          "evo2-zen5-16c": ["0-7", "8"]}
        swapped["runs"][0]["populations"][-1]["threads"] = [1, 8]
        campaign.check_cpu_sets(swapped)
        got, _ = campaign.cpu_sets_for(swapped, evo2, [1, 8])
        self.assertEqual(got, {"1": "8", "8": "0-7"})
        # A single shared cpu_sets list cannot pair with budgets a population adds; refuse it
        # instead of pinning by position in the sorted union.
        flat = copy.deepcopy(suite)
        flat["runs"][0]["threads"] = [8, 1]
        flat["runs"][0]["cpu_sets"] = ["0-7", "8"]
        flat["runs"][0]["populations"][-1]["threads"] = [1, 4]
        with self.assertRaisesRegex(SystemExit, "mapping"):
            campaign.check_cpu_sets(flat)
        # A population whose budgets stay inside the shared grid does not change the pairing.
        subset = copy.deepcopy(suite)
        subset["runs"][0]["threads"] = [1, 4, 8]
        subset["runs"][0]["cpu_sets"] = ["0", "0-3", "0-7"]
        subset["runs"][0]["populations"][-1]["threads"] = [4, 8]
        campaign.check_cpu_sets(subset)
        got, _ = campaign.cpu_sets_for(subset, evo2, [4, 8])
        self.assertEqual(got, {"4": "0-3", "8": "0-7"})

    def test_old_manifest_validates_against_scoped_suite_without_population_threads(self):
        suite = {
            "required_profiles": [],
            "optional_profiles": ["zen5-cpu", "evo2-zen5-16c"],
            "family_groups": {"g": ["householder_factor"]},
            "runs": [{
                "threads": [8],
                "cpu_sets": {"zen5-cpu": ["4-11"], "evo2-zen5-16c": ["8", "0-3", "0-7", "0-15"]},
                "dtypes": ["f64"], "engines": ["algo-lane"],
                "populations": [
                    {"regime": "all", "groups": ["g"], "n": ["8"], "batch": [1]},
                    {"regime": "scoped", "groups": ["g"], "n": ["16x8"], "batch": [1],
                     "profiles": ["evo2-zen5-16c"], "threads": [1, 4, 8, 16]},
                ],
            }],
        }
        manifest = {
            "target_profile": "zen5-cpu",
            "threads": {"counts": [8], "cpu_sets": {"8": "4-11"}},
            "run_spec": {
                "populations": [{"regime": "all", "families": ["householder_factor"],
                                 "n": ["8"], "batch": [1]}],
                "dtypes": ["f64"], "engines": ["algo-lane"], "covers_declared_suite": True,
            },
        }
        errors = []
        with mock.patch.object(validate_run, "vendor_of_engines", return_value=None), \
                mock.patch.object(validate_run, "collector_of_engines", return_value=None), \
                mock.patch.object(validate_run, "engines_for_arm", return_value=["algo-lane"]), \
                mock.patch.object(validate_run, "canonical_engines", side_effect=list):
            validate_run.check_declaration(manifest, suite, campaign.run_spec(suite), errors)
        self.assertEqual(errors, [])

    def test_manifest_without_population_threads_keeps_its_coverage(self):
        suite = {
            "required_profiles": [],
            "optional_profiles": ["zen5-cpu", "evo2-zen5-16c"],
            "family_groups": {"g": ["householder_factor"]},
            "runs": [{
                "threads": [8],
                "cpu_sets": {"zen5-cpu": ["4-11"], "evo2-zen5-16c": ["8", "0-3", "0-7", "0-15"]},
                "dtypes": ["f64"], "engines": ["algo-lane"],
                "populations": [
                    {"regime": "all", "groups": ["g"], "n": ["8"], "batch": [1]},
                    {"regime": "scoped", "groups": ["g"], "n": ["16x8"], "batch": [1],
                     "profiles": ["evo2-zen5-16c"], "threads": [1, 4, 8, 16]},
                ],
            }],
        }
        old_manifest = {
            "target_profile": "zen5-cpu", "threads": {"counts": [8]},
            "run_spec": {
                "populations": [{"regime": "all", "families": ["householder_factor"],
                                 "n": ["8"], "batch": [1]}],
                "dtypes": ["f64"], "engines": ["algo-lane"],
            },
        }
        with mock.patch.object(campaign, "vendor_of_engines", return_value=None), \
                mock.patch.object(campaign, "collector_of_engines", return_value=None), \
                mock.patch.object(campaign, "engines_for_vendor", return_value=["algo-lane"]), \
                mock.patch.object(campaign, "canonical_engines", side_effect=list):
            self.assertEqual(campaign.coverage_of(suite, old_manifest), "full")

    def test_threads_for_drops_budgets_of_a_population_the_arm_dropped(self):
        suite = {
            "required_profiles": [],
            "optional_profiles": ["evo2-zen5-16c"],
            "family_groups": {"g": ["householder_factor"], "h": ["svd_full"]},
            "runs": [{
                "threads": [8],
                "cpu_sets": {"evo2-zen5-16c": ["8", "0-3", "0-7", "0-15"]},
                "dtypes": ["f64"], "engines": ["algo-lane"],
                "vendor_families": {"mkl": ["householder_factor"]},
                "populations": [
                    {"regime": "all", "groups": ["g"], "n": ["8"], "batch": [1]},
                    {"regime": "scoped", "groups": ["h"], "n": ["16x8"], "batch": [1],
                     "profiles": ["evo2-zen5-16c"], "threads": [1, 4, 8, 16]},
                ],
            }],
        }
        self.assertEqual(campaign.threads_for(suite, "evo2-zen5-16c", "mkl"), [8])
        self.assertEqual(campaign.threads_for(suite, "evo2-zen5-16c"), [1, 4, 8, 16])

    def test_exact_cell_shards_join_keeps_population_threads(self):
        from campaign_toolkit import cells
        suite = {
            "required_profiles": [],
            "optional_profiles": ["evo2-zen5-16c"],
            "family_groups": {"g": ["householder_factor"]},
            "runs": [{
                "threads": [8],
                "cpu_sets": {"evo2-zen5-16c": ["8", "0-3", "0-7", "0-15"]},
                "dtypes": ["f64"], "engines": ["algo-lane"],
                "populations": [
                    {"regime": "all", "groups": ["g"], "n": ["8"], "batch": [1]},
                    {"regime": "scoped", "groups": ["g"], "n": ["16x8"], "batch": [1],
                     "profiles": ["evo2-zen5-16c"], "threads": [1, 4, 8, 16]},
                ],
            }],
        }
        profile = "evo2-zen5-16c"
        spec = campaign.run_spec(suite)
        decl = campaign.populations(suite, None, profile)
        declared = cells.declared_cells(suite, None, profile)

        def manifest(pops, counts, chosen=None):
            rs = {"populations": pops, "dtypes": spec["dtypes"],
                  "engines": spec["engines"], "aa": 2}
            if chosen is not None:
                rs["cells"] = chosen
            return {"target_profile": profile, "threads": {"counts": counts}, "run_spec": rs}

        shards = []
        for t in campaign.threads_for(suite, profile):
            chosen = [cells.record_cell(c) for c in declared if c["threads"] == t]
            pops = []
            for p in decl:
                if any(c["regime"] == p["regime"] for c in chosen):
                    q = dict(p)
                    if "threads" in p:
                        q["threads"] = [t]
                    pops.append(q)
            shards.append(manifest(pops, [t], chosen))
        merged = publish_report._merge_populations_from_cells(shards)
        self.assertEqual(next(p for p in merged if p["regime"] == "scoped")["threads"],
                         [1, 4, 8, 16])
        joined = manifest(merged, campaign.threads_for(suite, profile),
                          [c for shard in shards for c in shard["run_spec"]["cells"]])
        one = manifest(decl, campaign.threads_for(suite, profile),
                       [cells.record_cell(c) for c in declared])
        with mock.patch.object(campaign, "vendor_of_engines", return_value=None), \
                mock.patch.object(campaign, "collector_of_engines", return_value=None), \
                mock.patch.object(campaign, "engines_for_vendor", return_value=spec["engines"]), \
                mock.patch.object(campaign, "canonical_engines", side_effect=list):
            self.assertEqual(campaign.coverage_of(suite, joined), "full")
            self.assertEqual(campaign.coverage_of(suite, one), "full")

    def test_the_suite_schema_takes_population_profiles_and_threads(self):
        import json
        schema = json.loads((TOOLKIT / "campaign_toolkit/schemas/benchmark-suite.schema.json").read_text())
        field = schema["properties"]["runs"]["items"]["properties"]["populations"]["items"]
        jsonschema_lite.validate(
            {"regime": "r", "groups": ["g"], "n": ["8"], "batch": [1],
             "profiles": ["zen5-cpu"], "threads": [1, 8]}, field)
        for bad in ({"profiles": []}, {"profiles": [""]}, {"threads": []}, {"threads": [0]}):
            with self.assertRaises(jsonschema_lite.ValidationError):
                jsonschema_lite.validate(
                    {"regime": "r", "groups": ["g"], "n": ["8"], "batch": [1], **bad}, field)

    def test_declarations_check_population_scope(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        root = tmp / "campaign"
        shutil.copytree(FIXTURE, root)
        listing = root / "benchmarks/profiles.yaml"
        listing.write_text(listing.read_text() + "  - zen2-cpu\n")
        path = root / "benchmarks/suites/fixture-kernels.yaml"
        suite = yaml.safe_load(path.read_text())
        suite["optional_profiles"] = ["fixture-cpu", "zen2-cpu"]
        suite["runs"][0]["cpu_sets"] = {"fixture-cpu": ["0"]}
        suite["runs"][0]["populations"].append(
            {"regime": "scoped", "groups": ["core"], "n": ["8"], "batch": [1],
             "profiles": ["zen2-cpu"], "threads": [1, 4, 8, 64]})
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        out = io.StringIO()
        with mock.patch.dict(os.environ):
            os.environ.pop("CAMPAIGN_DESCRIPTOR", None)
            self.assertEqual(declarations.check(root, out=out), [], out.getvalue())
        suite["verify"] = {"threads": 4}
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        out = io.StringIO()
        with mock.patch.dict(os.environ):
            os.environ.pop("CAMPAIGN_DESCRIPTOR", None)
            problems = declarations.check(root, out=out)
        self.assertTrue(any("verify.threads is 4" in p and "does not measure" in p
                            for p in problems), problems)
        suite.pop("verify")
        suite["runs"][0]["populations"][-1]["threads"] = [1, 16]
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        out = io.StringIO()
        with mock.patch.dict(os.environ):
            os.environ.pop("CAMPAIGN_DESCRIPTOR", None)
            problems = declarations.check(root, out=out)
        self.assertTrue(any("declare CPUs for [16]" in p for p in problems), problems)
        suite["runs"][0]["populations"][-1]["profiles"] = ["no-such-profile"]
        suite["runs"][0]["populations"][-1]["threads"] = [1]
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        out = io.StringIO()
        with mock.patch.dict(os.environ):
            os.environ.pop("CAMPAIGN_DESCRIPTOR", None)
            problems = declarations.check(root, out=out)
        self.assertTrue(any("does not list" in p for p in problems), problems)

    def test_the_suite_schema_takes_profile_threads_as_a_mapping_of_budgets(self):
        import json
        schema = json.loads((TOOLKIT / "campaign_toolkit/schemas/benchmark-suite.schema.json").read_text())
        field = schema["properties"]["runs"]["items"]["properties"]["profile_threads"]
        jsonschema_lite.validate({"evo2-zen5-16c": [1, 4, 8, 16]}, field)
        for bad in ({}, {"evo2-zen5-16c": []}, {"evo2-zen5-16c": [0]}, {"evo2-zen5-16c": 16}, [16]):
            with self.assertRaises(jsonschema_lite.ValidationError):
                jsonschema_lite.validate(bad, field)

    def test_declarations_check_profile_threads(self):
        listed = {"fixture-cpu": ["0"]}
        self.assertEqual(self.declare(listed, ["fixture-cpu", "zen2-cpu"],
                                      {"zen2-cpu": [1, 4, 8, 64]}), [])
        problems = self.declare(listed, ["fixture-cpu", "zen2-cpu"], {"zen2-cpu": [1, 16]})
        self.assertTrue(problems and all("declare CPUs for [16]" in p for p in problems), problems)
        problems = self.declare(listed, ["fixture-cpu", "zen2-cpu"], {"zen5-cpu": [1]})
        self.assertTrue(problems and all("does not list" in p for p in problems), problems)


class VerifyGridTest(unittest.TestCase):
    """The verify gate for an arm with no reference comparison (#28).

    Such an arm cannot print a tolerance verdict, so the v2 census is its evidence, checked against
    the canonical `timing_evidence.expected_cells` grid and skip/omission rules: every expected
    10-tuple cell present, no undeclared or duplicate `(base, note)` rows, finite diagnostics when
    diagnostic columns are carried, and every row either `ok` or a declared `skipped` row carrying
    its declared reason.
    """

    COLUMNS = ["regime", "family", "dtype", "order", "m", "n", "k", "batch", "row",
               "threads", "status", "note"]

    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.population = {"regime": "arm", "families": ["a", "b"], "n": ["4"], "batch": [1]}

    def expected(self, population=None, shapes=None, dtypes=None, engines=None, threads=1, order=None):
        pop = population or self.population
        return record_run.declared_verify_cells(
            pop, shapes or list(pop["n"]), dtypes or ["float64"],
            engines or ["opt_size"], threads, order=order)

    def census(self, rows, columns=None, name="verify.csv"):
        path = self.dir / name
        fields = columns or self.COLUMNS
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def row(self, family, status="ok", **overrides):
        return {"regime": "arm", "family": family, "dtype": "float64", "order": "",
                "m": "4", "n": "4", "k": "", "batch": "1", "row": "opt_size",
                "threads": "1", "status": status, "note": "", **overrides}

    def test_the_complete_all_ok_grid_is_accepted(self):
        path = self.census([self.row("a"), self.row("b")])
        self.assertIsNone(record_run.verify_grid_problem(path, self.expected()))

    def test_non_square_shape_matches_canonical_expected_cells(self):
        pop = {"regime": "lu", "families": ["lu"], "n": ["8192x512"], "batch": [1]}
        expected = self.expected(population=pop)
        self.assertEqual(expected, {("lu", "lu", "float64", "", "8192", "512", "", "1", "opt_size", "1")})
        self.assertEqual(expected, timing_evidence.expected_cells({
            "run_spec": {"populations": [pop], "dtypes": ["float64"], "engines": ["opt_size"]},
            "threads": {"counts": [1]},
        }))
        path = self.census([self.row("lu", regime="lu", m="8192", n="512")],
                           columns=["regime", "family", "dtype", "m", "n", "batch", "row", "threads", "status"])
        self.assertIsNone(record_run.verify_grid_problem(path, expected))

    def test_mxkxn_shape_and_wrongly_collapsed_row(self):
        pop = {"regime": "arm", "families": ["gemm"], "n": ["4x4x4"], "batch": [1]}
        expected = self.expected(population=pop)
        self.assertEqual(expected, {("arm", "gemm", "float64", "", "4", "4", "4", "1", "opt_size", "1")})
        # Complete 4x4x4@1T census passes.
        good = self.census([self.row("gemm", m="4", n="4", k="4", threads="1")])
        self.assertIsNone(record_run.verify_grid_problem(good, expected))
        # A row with m=2, n=4, k=7, threads=8 against declared 4x4x4@1T MUST be refused.
        wrong = self.census([self.row("gemm", m="2", n="4", k="7", threads="8")])
        self.assertIsNotNone(record_run.verify_grid_problem(wrong, expected))

        # Non-square MxKxN (8x16x32 -> m=8, k=16, n=32) passes and refuses swapped n/k.
        rect = {"regime": "arm", "families": ["gemm"], "n": ["8x16x32"], "batch": [1]}
        rect_expected = self.expected(population=rect)
        self.assertEqual(rect_expected, {("arm", "gemm", "float64", "", "8", "32", "16", "1", "opt_size", "1")})
        self.assertIsNone(record_run.verify_grid_problem(
            self.census([self.row("gemm", m="8", n="32", k="16")]), rect_expected))
        self.assertIsNotNone(record_run.verify_grid_problem(
            self.census([self.row("gemm", m="8", n="16", k="32")]), rect_expected))

    def test_order_axis_and_distinct_variant_notes(self):
        pop = {"regime": "arm", "families": ["a"], "n": ["4"], "batch": [1]}
        expected = self.expected(population=pop, order=["col", "row"])
        good = self.census([
            self.row("a", order="col", note="block"),
            self.row("a", order="col", note="sequence"),
            self.row("a", order="row", note=""),
        ])
        self.assertIsNone(record_run.verify_grid_problem(good, expected))
        missing_order = self.census([self.row("a", order="col")])
        self.assertIn("absent", record_run.verify_grid_problem(missing_order, expected))
        no_order_col = self.census(
            [self.row("a")],
            columns=["regime", "family", "dtype", "m", "n", "batch", "row", "threads", "status"])
        self.assertIn("no order column", record_run.verify_grid_problem(no_order_col, expected))

    def test_an_undeclared_skipped_row_and_disallowed_status_are_refused(self):
        path = self.census([self.row("a"), self.row("b", status="skipped")])
        self.assertIn("without a declared skip", record_run.verify_grid_problem(path, self.expected()))
        failed = self.census([self.row("a"), self.row("b", status="failed")])
        self.assertIn("disallowed status", record_run.verify_grid_problem(failed, self.expected()))

    def test_collector_skipped_family_is_accepted_only_with_declared_reason(self):
        skips = {"b": "collector has no b"}
        good = self.census([self.row("a"), self.row("b", status="skipped", note="collector has no b")])
        self.assertIsNone(record_run.verify_grid_problem(good, self.expected(), collector_skips=skips))
        missing_note = self.census([self.row("a"), self.row("b", status="skipped", note="")])
        self.assertIn("declared reason",
                      record_run.verify_grid_problem(missing_note, self.expected(), collector_skips=skips))
        not_skipped = self.census([self.row("a"), self.row("b", status="ok")])
        self.assertIn("must be skipped",
                      record_run.verify_grid_problem(not_skipped, self.expected(), collector_skips=skips))

    def test_declared_cell_omit_is_accepted_with_declared_reason(self):
        pop = {"regime": "lu", "families": ["lu"], "n": ["8192x512"], "batch": [1]}
        expected = self.expected(population=pop)
        harness_env = {"FBENCH_CELL_OMIT": "lu|8192x512|1|opt_size=oom on host"}
        skipped_ok = self.census([
            self.row("lu", regime="lu", m="8192", n="512", status="skipped",
                     note="omitted by declaration: oom on host"),
        ])
        self.assertIsNone(record_run.verify_grid_problem(skipped_ok, expected, harness_env=harness_env))
        wrong_note = self.census([
            self.row("lu", regime="lu", m="8192", n="512", status="skipped", note="other reason"),
        ])
        self.assertIn("does not carry the declared reason",
                      record_run.verify_grid_problem(wrong_note, expected, harness_env=harness_env))
        # A cell omitted in timing may still have been verified as `ok` in the verify census.
        verified_ok = self.census([self.row("lu", regime="lu", m="8192", n="512", status="ok")])
        self.assertIsNone(record_run.verify_grid_problem(verified_ok, expected, harness_env=harness_env))
        # Malformed *_CELL_OMIT fails closed.
        self.assertIn("malformed declared omission", record_run.verify_grid_problem(
            verified_ok, expected, harness_env={"FBENCH_CELL_OMIT": "bad-entry-without-equals"}))

    def test_nan_or_inf_diagnostics_on_ok_row_are_refused(self):
        cols = self.COLUMNS + ["sum", "sum_sq", "max_abs", "weighted"]
        finite = self.census([
            self.row("a", sum="1.5", sum_sq="2.25", max_abs="1.5", weighted="0.75"),
            self.row("b", sum="0.0", sum_sq="0.0", max_abs="0.0", weighted="0.0"),
        ], columns=cols)
        self.assertIsNone(record_run.verify_grid_problem(finite, self.expected()))
        nan_row = self.census([
            self.row("a", sum="NaN", sum_sq="2.25", max_abs="1.5", weighted="0.75"),
            self.row("b", sum="0.0", sum_sq="0.0", max_abs="0.0", weighted="0.0"),
        ], columns=cols)
        self.assertIn("non-finite diagnostic", record_run.verify_grid_problem(nan_row, self.expected()))
        inf_row = self.census([
            self.row("a", sum="1.5", sum_sq="2.25", max_abs="1.5", weighted="-inf"),
            self.row("b", sum="0.0", sum_sq="0.0", max_abs="0.0", weighted="0.0"),
        ], columns=cols)
        self.assertIn("non-finite diagnostic", record_run.verify_grid_problem(inf_row, self.expected()))
        # Blank diagnostics on a declared skipped row are fine.
        skipped_blank = self.census([
            self.row("a", sum="1.5", sum_sq="2.25", max_abs="1.5", weighted="0.75"),
            self.row("b", status="skipped", note="collector has no b",
                     sum="", sum_sq="", max_abs="", weighted=""),
        ], columns=cols)
        self.assertIsNone(record_run.verify_grid_problem(
            skipped_blank, self.expected(), collector_skips={"b": "collector has no b"}))

    def test_a_missing_cell_is_refused(self):
        path = self.census([self.row("a")])
        self.assertIn("absent", record_run.verify_grid_problem(path, self.expected()))

    def test_an_undeclared_cell_is_refused(self):
        path = self.census([self.row("a"), self.row("b"), self.row("c")])
        self.assertIn("not declared", record_run.verify_grid_problem(path, self.expected()))

    def test_a_duplicated_cell_is_refused(self):
        path = self.census([self.row("a"), self.row("a"), self.row("b")])
        self.assertIn("twice", record_run.verify_grid_problem(path, self.expected()))

    def test_a_census_without_a_key_column_is_refused(self):
        path = self.dir / "bad.csv"
        path.write_text("family,status\na,ok\n")
        problem = record_run.verify_grid_problem(path, self.expected())
        for col in ("regime", "dtype", "m", "n", "batch", "row", "threads"):
            self.assertIn(col, problem)

    def test_an_arm_that_wrote_no_census_is_refused(self):
        self.assertIn("no verify census", record_run.verify_grid_problem(None, self.expected()))

    def test_population_n_narrowing_keeps_unnamed_populations(self):
        self.assertEqual(
            record_run.verify_population_shapes({"regime": "main", "n": ["4", "8", "16"]}, {"4", "16"}),
            ["4", "16"])
        self.assertEqual(
            record_run.verify_population_shapes({"regime": "canary", "n": ["32"]}, {"4", "16"}),
            ["32"])

    def test_a_reference_comparison_is_recognised_in_every_spelling(self):
        # Which form the gate accepts turns on this: an arm handed a reference file has a verdict
        # to print, and `--reference-csv=PATH` is the same request as `--reference-csv PATH`.
        self.assertTrue(record_run.declares_reference_csv(["--reference-csv", "ref.csv"]))
        self.assertTrue(record_run.declares_reference_csv(["--reference-csv=ref.csv"]))
        self.assertFalse(record_run.declares_reference_csv(["--rows", "opt_size"]))
        # A campaign may put it in `measured.harness_args` or `recorded_env` instead of `verify_args`.
        self.assertTrue(record_run.declares_reference_csv(["--rows", "opt_size"],
                                                          ["--reference-csv", "ref.csv"]))
        self.assertTrue(record_run.declares_reference_csv(["--rows", "opt_size"],
                                                          ["--reference-csv=ref.csv"]))
        self.assertTrue(record_run.declares_reference_csv(
            [], [], recorded_env={"REFERENCE_CSV": "data/ref.csv"}))
        self.assertTrue(record_run.declares_reference_csv(
            [], [], recorded_env={"BENCH_REFERENCE_CSV": "data/ref.csv"}))
        self.assertTrue(record_run.declares_reference_csv(
            [], [], recorded_env={"VERIFY_FLAGS": "--reference-csv=data/ref.csv"}))
        self.assertFalse(record_run.declares_reference_csv(
            [], [], recorded_env={"BENCH_REFERENCE_CSV": "", "OTHER": None}))

    def test_the_verdict_line_is_accepted_whatever_the_census_looks_like(self):
        self.assertIsNone(record_run.verify_gate_problem(
            "all comparisons within tolerance\n", ["--reference-csv", "ref.csv"], [],
            self.census([self.row("a")]), self.expected()))

    def test_a_reference_arm_cannot_pass_on_its_census_alone(self):
        # #28's failure mode in reverse: an arm that declared a reference comparison and reported
        # no verdict has not shown that it compared anything, so a clean census is not enough.
        clean = self.census([self.row("a"), self.row("b")])
        for label, v_args, h_args, r_env in (
            ("verify_args separate", ["--reference-csv", "ref.csv"], [], None),
            ("verify_args equals", ["--reference-csv=ref.csv"], [], None),
            ("harness_args", [], ["--reference-csv=ref.csv"], None),
            ("recorded_env", [], [], {"BENCH_REFERENCE_CSV": "ref.csv"}),
        ):
            with self.subTest(case=label):
                problem = record_run.verify_gate_problem(
                    "verify: diagnostics written\n", v_args, h_args, clean, self.expected(),
                    recorded_env=r_env)
                self.assertIn("reported no verdict", problem)

    def test_an_arm_with_no_reference_passes_on_a_complete_census_and_only_that(self):
        self.assertIsNone(record_run.verify_gate_problem(
            "verify: diagnostics written\n", [], [],
            self.census([self.row("a"), self.row("b")]), self.expected()))
        self.assertIn("absent", record_run.verify_gate_problem(
            "verify: diagnostics written\n", [], [],
            self.census([self.row("a")]), self.expected()))


class VerifyGateWiringTest(unittest.TestCase):
    """End-to-end wiring of the verify gate inside `record_run.main`."""

    def setUp(self):
        from tests.frequency_fixture import patch_frequency
        patch_frequency(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name) / "campaign"
        shutil.copytree(FIXTURE, self.root)

        self.checkout = self.root / "extern/fixture-rs"
        self.checkout.mkdir(parents=True)
        git(self.checkout, "init", "-q")
        (self.checkout / "README").write_text("fixture\n")
        git(self.checkout, "add", "README")
        git(self.checkout, "commit", "-q", "-m", "fixture")
        rev = git(self.checkout, "rev-parse", "HEAD")

        suite = self.root / SUITE_REL
        sha = hashlib.sha256(suite.read_bytes()).hexdigest()
        for path in self.root.rglob("*"):
            if path.suffix in (".yaml", ".rev"):
                text = path.read_text().replace("@COMMIT@", rev).replace("@SUITE_SHA@", sha)
                path.write_text(text)
        descriptor.set_root(self.root)
        for patcher in (
            mock.patch.object(record_run, "ancestor_processes", return_value=[]),
            mock.patch.object(record_run, "l3_domain", return_value={0}),
            mock.patch.object(record_run, "require_commits_on_remote"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        self.sysfs = pathlib.Path(self.tmp.name) / "sysfs"
        for cpu in range(8):
            cpufreq = self.sysfs / f"sys/devices/system/cpu/cpu{cpu}/cpufreq"
            cpufreq.mkdir(parents=True, exist_ok=True)
            (cpufreq / "scaling_cur_freq").write_text(str(3_000_000 - cpu * 1000))
        hwmon = self.sysfs / "sys/class/hwmon/hwmon0"
        hwmon.mkdir(parents=True, exist_ok=True)
        (hwmon / "temp1_input").write_text("45500")
        (hwmon / "temp2_input").write_text("47500")
        telemetry = mock.patch.object(frequency, "SYSFS_ROOT", str(self.sysfs))
        telemetry.start()
        self.addCleanup(telemetry.stop)

    def _run_recorder(self, *, verify_stdout="verify: diagnostics written\n", verify_rc=0,
                      suite_updates=None, campaign_updates=None, extra_env=None,
                      v2=True, write_census=True, census_overrides=None, threads_arg="1"):
        original = campaign.load(self.root / RUN_A_REL / "run.yaml")
        source_csv = self.root / RUN_A_REL / original["result_files"][0]

        cpath = self.root / "benchmarks/campaign.yaml"
        cdata = campaign.load(cpath)
        if v2:
            cdata["timing"] = {"version": 2, "aa": 3, "reps": 2, "prime_ms": 1}
        if campaign_updates:
            for key, val in campaign_updates.items():
                if isinstance(val, dict) and isinstance(cdata.get(key), dict):
                    cdata[key].update(val)
                else:
                    cdata[key] = val
        cpath.write_text(yaml.safe_dump(cdata, sort_keys=False))

        if suite_updates:
            spath = self.root / SUITE_REL
            sdata = campaign.load(spath)
            for key, val in suite_updates.items():
                if key == "runs0":
                    sdata["runs"][0].update(val)
                else:
                    sdata[key] = val
            spath.write_text(yaml.safe_dump(sdata, sort_keys=False))

        fake_bin = self.root / "fixturebench"
        fake_bin.write_bytes(b"fake-binary")
        pin = {"FIXTURE_REV": original["library"]["commit"], "FIXTURE_DIRTY": "false",
               "FIXTURE_DIR": str(self.checkout), "BUILD_FEATURES": "", "BIN_DIR": str(self.root)}
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT)}
        recorded_cmds = []

        def fake_child(module, args, **kwargs):
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        def fake_process(args, **kwargs):
            if "campaign_toolkit.report_run" in args:
                directory = pathlib.Path(args[args.index("--run-dir") + 1])
                (directory / "report.md").write_text("probe\n")
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            recorded_cmds.append(list(args))
            if "verify" in args:
                if write_census and "--csv" in args:
                    csv_out = pathlib.Path(args[args.index("--csv") + 1])
                    regime = args[args.index("--regime") + 1]
                    shapes = args[args.index("--n") + 1].split(",")
                    batches = args[args.index("--batch") + 1].split(",")
                    dtypes = args[args.index("--dtype") + 1].split(",")
                    families = args[args.index("--family") + 1].split(",")
                    engines = args[args.index("--rows") + 1].split(",")
                    thr = args[args.index("--threads") + 1]
                    rows = []
                    for fam in families:
                        for dt in dtypes:
                            for shape in shapes:
                                dims = shape.split("x")
                                if len(dims) == 1:
                                    m = n = dims[0]
                                    k = m if fam == "gemm" else ""
                                elif len(dims) == 2:
                                    m, n, k = dims[0], dims[1], ""
                                else:
                                    m, k, n = dims
                                for b in batches:
                                    for eng in engines:
                                        r = {
                                            "regime": regime, "family": fam, "dtype": dt,
                                            "m": m, "n": n, "k": k, "batch": b, "row": eng,
                                            "threads": thr, "status": "ok", "note": "",
                                        }
                                        if census_overrides:
                                            r.update(census_overrides(r))
                                        rows.append(r)
                    with csv_out.open("w", newline="") as handle:
                        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows)
                return subprocess.CompletedProcess(args, verify_rc, stdout=verify_stdout, stderr="")
            if "--csv" in args:
                shutil.copyfile(source_csv, args[args.index("--csv") + 1])
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        cli = ["fixture-cpu", "fixture-kernels", "--threads", threads_arg, "--label", "gate",
               "--allow-local-commits", "--no-publish",
               "--aa", "3" if v2 else "1", "--reps", "2", "--prime-ms", "1"]
        with (mock.patch.object(record_run, "build", return_value=pin),
              mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
              mock.patch.object(record_run, "source_changed", return_value=False),
              mock.patch.object(record_run, "boost_state", return_value={}),
              mock.patch.object(record_run.observer_audit, "offenders", return_value=([], [], 0)),
              mock.patch.object(record_run.os, "sched_getaffinity", create=True, return_value={8}),
              mock.patch.object(record_run, "git", side_effect=lambda path, *args:
                                original["library"]["commit"] if args[0] == "rev-parse" else ""),
              mock.patch.object(record_run, "harness_source_state", return_value={"dirty": False}),
              mock.patch.object(record_run, "protocol_script", return_value=descriptor.current().profiles_file),
              mock.patch.object(record_run, "vendor_identity", return_value={"vendor.name": "openblas"}),
              mock.patch.object(record_run, "host_info", return_value=original["host"]),
              mock.patch.object(record_run.subprocess, "run", side_effect=fake_process),
              mock.patch.object(descriptor, "run_module", side_effect=fake_child),
              mock.patch.dict(os.environ, extra_env or {})):
            code = record_run.main(cli, root=self.root)
        return code, recorded_cmds

    def test_wiring_no_reference_uses_narrowed_population_n_and_expected_csv_stem(self):
        # Narrowing `verify.n` to ["4"] narrows the main population ["4", "8"] to ["4"] while
        # preserving a non-square population ["8192x512"] that `verify.n` does not name.
        code, cmds = self._run_recorder(
            suite_updates={
                "verify": {"n": ["4"]},
                "runs0": {"populations": [
                    {"regime": "small", "groups": ["core"], "n": ["4", "8"], "batch": [1]},
                    {"regime": "rect", "groups": ["core"], "n": ["8192x512"], "batch": [1]},
                ]},
            },
            campaign_updates={"measured": {"recorded_env": ["FBENCH_CELL_OMIT"]}},
            extra_env={"FBENCH_CELL_OMIT": "mul|8192x512|1|blas-openblas=too large on host"},
            census_overrides=lambda r: (
                {"status": "skipped", "note": "omitted: too large on host"}
                if r["regime"] == "rect" and r["family"] == "mul" and r["row"] == "blas-openblas"
                else {}
            ),
        )
        self.assertEqual(code, 0)
        verify_cmds = [c for c in cmds if "verify" in c]
        self.assertEqual(len(verify_cmds), 2)
        by_regime = {c[c.index("--regime") + 1]: c for c in verify_cmds}
        self.assertEqual(by_regime["small"][by_regime["small"].index("--n") + 1], "4")
        self.assertEqual(by_regime["rect"][by_regime["rect"].index("--n") + 1], "8192x512")
        self.assertTrue(by_regime["small"][by_regime["small"].index("--csv") + 1].endswith("verify-small-1t.csv"))
        self.assertTrue(by_regime["rect"][by_regime["rect"].index("--csv") + 1].endswith("verify-rect-1t.csv"))

    def test_wiring_verify_threads_outside_a_population_grid_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "verify\\.threads is 2, which population 'base' does not measure"):
            self._run_recorder(
                suite_updates={
                    "verify": {"threads": 2},
                    "runs0": {
                        "threads": [1, 2],
                        "cpu_sets": ["0", "0-1"],
                        "populations": [
                            {"regime": "base", "groups": ["core"], "n": ["4", "8"],
                             "batch": [1], "threads": [1]},
                            {"regime": "other", "groups": ["core"], "n": ["4"],
                             "batch": [1], "threads": [2]},
                        ],
                    },
                },
                threads_arg="1,2",
            )

    def test_wiring_declared_reference_requires_verdict_line_across_sources(self):
        cases = [
            ("verify_args separate", {"verify_args": ["--reference-csv", "ref.csv"]}, None, None),
            ("verify_args equals", {"verify_args": ["--reference-csv=ref.csv"]}, None, None),
            ("harness_args", None, {"measured": {"harness_args": ["--reference-csv=ref.csv"]}}, None),
            ("recorded_env", None, {"measured": {"recorded_env": ["BENCH_REFERENCE_CSV"]}},
             {"BENCH_REFERENCE_CSV": "ref.csv"}),
        ]
        for label, s_upd, c_upd, env_upd in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(SystemExit, "reported no verdict"):
                    self._run_recorder(
                        verify_stdout="verify: diagnostics written\n",
                        suite_updates=s_upd, campaign_updates=c_upd, extra_env=env_upd)

    def test_wiring_declared_reference_passes_when_verdict_is_printed(self):
        code, cmds = self._run_recorder(
            verify_stdout="all comparisons within tolerance\n",
            suite_updates={"verify_args": ["--reference-csv", "ref.csv"]},
        )
        self.assertEqual(code, 0)
        self.assertTrue(any("run" in c for c in cmds))

    def test_wiring_write_verify_csv_false_refuses_missing_verdict(self):
        # Under v1 without cross-arm verification, `write_verify_csv` is False so no census exists.
        with self.assertRaisesRegex(SystemExit, "wrote no verify census"):
            self._run_recorder(
                verify_stdout="verify: diagnostics written\n",
                v2=False,
            )

    def test_wiring_nonzero_returncode_and_mismatch_still_refuse(self):
        with self.assertRaisesRegex(SystemExit, "verify failed"):
            self._run_recorder(verify_stdout="all comparisons within tolerance\n", verify_rc=1)
        with self.assertRaisesRegex(SystemExit, "verify failed"):
            self._run_recorder(
                verify_stdout="MISMATCH cell 0\nall comparisons within tolerance\n", verify_rc=0)


class VendorIdentityTest(unittest.TestCase):
    def test_vendor_identity_falls_back_to_plain_info(self):
        """A harness whose `info` takes no arguments is still usable (older campaign CLIs)."""
        calls = []

        def fake_run(command, **kwargs):
            calls.append(list(command))
            ok = command == ['/bin/b', 'info']
            return subprocess.CompletedProcess(command, 0 if ok else 2, stdout='vendor.name=mkl\n' if ok else '',
                                               stderr='' if ok else 'usage')

        with mock.patch.object(record_run.subprocess, 'run', side_effect=fake_run):
            fields = record_run.vendor_identity('/bin/b', {}, threads=4)
        self.assertEqual(fields, {'vendor.name': 'mkl'})
        self.assertEqual(calls, [['/bin/b', 'info', '--threads', '4'], ['/bin/b', 'info']])

    def test_vendor_identity_still_fails_when_neither_form_works(self):
        def fake_run(command, **kwargs):
            return subprocess.CompletedProcess(command, 2, stdout='', stderr='usage')

        with mock.patch.object(record_run.subprocess, 'run', side_effect=fake_run):
            with self.assertRaisesRegex(SystemExit, 'info failed'):
                record_run.vendor_identity('/bin/b', {}, threads=4)


class ToolkitRepositoryTest(unittest.TestCase):
    def test_shared_profile_library(self):
        profile = descriptor.shared_profile("zen5-cpu")
        self.assertEqual(profile["name"], "zen5-cpu")
        self.assertEqual(profile["logical_cpus"], 24)
        self.assertTrue(descriptor.profiles_dir().is_dir())
        with self.assertRaises(SystemExit):
            descriptor.shared_profile("no-such-profile")

    def test_union_index_reads_cells_and_history_and_the_old_format(self):
        # A regenerated campaign (Cells + HISTORY.md) and one still publishing `All pages`
        # are read together; an optional profile keeps its name, a missing cell is no row, and
        # two pages with the same revision and arm (two timing contracts) are both kept.
        base = pathlib.Path(tempfile.mkdtemp())
        head = ("| suite | profile | vendor | revision | version | date | coverage | status | page |\n"
                "|---|---|---|---|---|---|---|---|---|\n")
        new = base / "new/result"
        new.mkdir(parents=True)
        (new / "INDEX.md").write_text(
            "# Result index\n\n- Reference revision (`pins/x.rev`): `aaaaaaaaaaaa`\n\n## Cells\n\n" + head +
            "| `k` | `cpu` (optional) | `mkl` | `aaaaaaaaaaaa` | 1 | 2026-01-02 | full | current "
            "| [result/cpu/k/a-mkl.md](cpu/k/a-mkl.md) |\n"
            "| `k` | `cpu` (optional) | `openblas` | - | - | - | - | missing | - |\n")
        (new / "HISTORY.md").write_text(
            "# Result history\n\n## Older pages\n\n### `bbbbbbbbbbbb`: version 0\n\n" + head +
            "| `k` | `cpu` | `mkl` | `bbbbbbbbbbbb` | 0 | 2026-01-01 | full | stale "
            "| [result/cpu/k/b-mkl.md](cpu/k/b-mkl.md) |\n"
            "| `k` | `cpu` | `mkl` | `bbbbbbbbbbbb` | 0 | 2026-01-01 | full | stale "
            "| [result/cpu/k/b-mkl-timing-v2.md](cpu/k/b-mkl-timing-v2.md) |\n")
        old = base / "old/result"
        old.mkdir(parents=True)
        (old / "INDEX.md").write_text(
            "# Result index\n\n- Reference revision (`pins/x.rev`): `cccccccccccc`\n\n## All pages\n\n" + head +
            "| `k` | `cpu` | - | `cccccccccccc` | 2 | 2026-01-03 | full | current "
            "| [result/cpu/k/c.md](cpu/k/c.md) |\n")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = union_index.main([str(new / "INDEX.md"), str(old / "INDEX.md")])
        self.assertEqual(rc, 0)
        text = buffer.getvalue()
        for page in ("cpu/k/a-mkl.md", "cpu/k/b-mkl.md", "cpu/k/b-mkl-timing-v2.md", "cpu/k/c.md"):
            self.assertIn(page, text)
        self.assertNotIn("(optional)", text)
        self.assertNotIn("missing", text)
        self.assertEqual(text.count("| `new` | `k` |"), 3)

    def test_union_index_keeps_both_identities_of_a_dual_page(self):
        # A dual-identity campaign names a page by `fork/upstream`; two pages that
        # share the fork and the vendor differ only by upstream, so the whole string
        # is the identity and neither page may be dropped.
        root = pathlib.Path(tempfile.mkdtemp()) / "dual"
        index = root / "result/INDEX.md"
        index.parent.mkdir(parents=True)
        index.write_text(
            "# Result index\n\n"
            "- Reference fork revision (`pins/fork.rev`): `aaaaaaaaaaaa`\n"
            "- Reference upstream revision (`pins/up.rev`): `v1`\n"
            "- Newest recorded run: `2026-01-01`\n\n"
            "## All pages\n\n"
            "| suite | profile | vendor | fork/upstream | version | date | coverage | status | page |\n"
            "|---|---|---|---|---|---|---|---|---|\n"
            "| `kernels` | `cpu` | `mkl` | `aaaaaaaaaaaa/bbbbbbbbbbbb` | - | 2026-01-01 "
            "| full | current | [result/cpu/kernels/a-b-mkl.md](cpu/kernels/a-b-mkl.md) |\n"
            "| `kernels` | `cpu` | `mkl` | `aaaaaaaaaaaa/cccccccccccc` | - | 2026-01-01 "
            "| full | current | [result/cpu/kernels/a-c-mkl.md](cpu/kernels/a-c-mkl.md) |\n")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = union_index.main([str(index)])
        self.assertEqual(rc, 0)
        text = buffer.getvalue()
        self.assertIn("reference `aaaaaaaaaaaa`, upstream `v1`", text)
        self.assertIn("aaaaaaaaaaaa/bbbbbbbbbbbb", text)
        self.assertIn("aaaaaaaaaaaa/cccccccccccc", text)

    def test_package_holds_no_campaign_names(self):
        for path in sorted((TOOLKIT / "campaign_toolkit").rglob("*")):
            if path.suffix not in (".py", ".json"):
                continue
            text = path.read_text()
            for name in FORBIDDEN_IN_PACKAGE:
                self.assertNotIn(name, text, f"{path} mentions {name!r}")

    def test_top_level_schemas_match_the_packaged_copies(self):
        for packaged in sorted((TOOLKIT / "campaign_toolkit/schemas").glob("*.json")):
            top = TOOLKIT / "schemas" / packaged.name
            self.assertTrue(top.exists(), f"{top} is missing")
            self.assertEqual(top.read_bytes(), packaged.read_bytes(),
                             f"{top} has drifted from {packaged}")

    def test_schemas_are_valid_documents(self):
        from campaign_toolkit import jsonschema_lite
        for path in sorted((TOOLKIT / "campaign_toolkit/schemas").glob("*.json")):
            import json
            jsonschema_lite.check_schema(json.loads(path.read_text()))


class PublishPinGuardTest(unittest.TestCase):
    """preflight refuses a campaign whose pinned toolkit differs from the checkout's HEAD."""
    HEAD = 'a' * 40

    def setUp(self):
        from campaign_toolkit import publish
        self.publish = publish
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        for name, value in (('check_remote', None), ('dirty', False), ('toolkit_head', self.HEAD)):
            p = mock.patch.object(publish, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(publish, 'out', return_value=(0, ''))
        p.start()
        self.addCleanup(p.stop)

    def campaign(self, requirements):
        root = self.tmp / 'demo'
        root.mkdir(exist_ok=True)
        req = root / 'requirements.txt'
        if requirements is None:
            req.unlink(missing_ok=True)
        else:
            req.write_text(requirements)
        return {'name': 'demo', 'root': str(root)}

    def refused(self, requirements):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit):
                self.publish.preflight([self.campaign(requirements)], self.tmp)
        return err.getvalue()

    def test_matching_pin_passes_in_both_forms(self):
        url = 'git+https://github.com/tensor4all/campaign-toolkit@' + self.HEAD
        for text in (f'pyyaml\ncampaign-toolkit @ {url}\n', f'-e {url}#egg=campaign-toolkit\n'):
            with contextlib.redirect_stdout(io.StringIO()):
                self.publish.preflight([self.campaign(text)], self.tmp)

    def test_stale_pin_names_both_shas(self):
        old = 'b' * 40
        msg = self.refused(f'campaign-toolkit @ git+https://github.com/tensor4all/campaign-toolkit@{old}\n')
        self.assertIn(old, msg)
        self.assertIn(self.HEAD, msg)
        self.assertIn('Bump the pin', msg)

    def test_missing_pin_or_file_is_refused(self):
        self.assertIn('no campaign-toolkit pin', self.refused('pyyaml\n# campaign-toolkit @ git+https://x/campaign-toolkit@' + 'c' * 40 + '\n'))
        self.assertIn('no campaign-toolkit pin', self.refused(None))


class PublishPrFlowTest(unittest.TestCase):
    """The publish driver reaches main through a pull request; subprocess is mocked."""

    def setUp(self):
        from campaign_toolkit import publish
        self.publish = publish
        self.calls = []
        self.state = dict(branch='main', counts='0\t0', commits=1, checks=[(0, 'ok')], gh_auth=0)
        p = mock.patch.object(publish.time, 'sleep')
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(publish.subprocess, 'run', side_effect=self.fake_run)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(publish, 'dirty', return_value=False)
        p.start()
        self.addCleanup(p.stop)
        for name, value in (('pinned_toolkit_sha', 'a' * 40), ('toolkit_head', 'a' * 40)):
            p = mock.patch.object(publish, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def fake_run(self, cmd, cwd=None, capture_output=False, text=False, shell=False):
        if isinstance(cmd, str):
            return subprocess.CompletedProcess(cmd, 0, '', '')
        self.calls.append(list(cmd))
        out, code = '', 0
        if cmd[0] == 'gh':
            sub = cmd[1:3]
            if sub == ['auth', 'status']:
                code = self.state['gh_auth']
            elif sub == ['pr', 'create']:
                out = 'https://github.com/o/r/pull/7\n'
            elif sub == ['pr', 'checks']:
                checks = self.state['checks']
                code, out = checks.pop(0) if len(checks) > 1 else checks[0]
            elif sub == ['pr', 'view']:
                out = 'MERGED\n'
        elif cmd[0] == 'git':
            args = cmd[3:]
            if args[:2] == ['branch', '--show-current']:
                out = self.state['branch'] + '\n'
            elif args[:1] == ['rev-list'] and '--left-right' in args:
                out = self.state['counts'] + '\n'
            elif args[:1] == ['rev-list']:
                out = f"{self.state['commits']}\n"
            elif args[:1] == ['log']:
                out = 'publish: refresh\nsite: regenerate\n'
        return subprocess.CompletedProcess(cmd, code, out, '')

    def gh_calls(self):
        return [c for c in self.calls if c[0] == 'gh']

    def git_args(self):
        return [c[3:] for c in self.calls if c[0] == 'git']

    def campaign(self):
        return {'name': 'demo', 'root': '/nonexistent/demo'}

    def run_plan(self, *extra):
        import yaml
        plan = pathlib.Path(tempfile.mkdtemp()) / 'plan.yaml'
        plan.write_text(yaml.safe_dump({'toolkit': '/nonexistent/tk', 'campaigns': [
            {'name': 'demo', 'root': '/nonexistent/demo', 'publish': 'true'}]}))
        return self.publish.main(['--plan', str(plan), *extra])

    def test_preflight_refuses_behind_ahead_wrong_branch_and_missing_gh(self):
        cases = [dict(counts='0\t3'), dict(counts='2\t0'), dict(branch='feature'), dict(gh_auth=1)]
        for change in cases:
            self.state.update(dict(branch='main', counts='0\t0', gh_auth=0))
            self.state.update(change)
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    self.publish.preflight([self.campaign()], pathlib.Path('/nonexistent/tk'))
            self.assertEqual(cm.exception.code, 1, change)
        self.state.update(dict(branch='main', counts='0\t0', gh_auth=0))
        with contextlib.redirect_stdout(io.StringIO()):
            self.publish.preflight([self.campaign()], pathlib.Path('/nonexistent/tk'))

    def test_run_branches_pushes_and_merges_with_merge_commit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run_plan(), 0)
        git = self.git_args()
        switch = [a for a in git if a[:3] == ['switch', '-q', '-c']]
        self.assertEqual(len(switch), 1)
        branch = switch[0][3]
        self.assertRegex(branch, r'^publish/demo-\d{8}T\d{6}Z$')
        self.assertIn(['push', '-q', '-u', 'origin', branch], git)
        gh = self.gh_calls()
        create = next(c for c in gh if c[1:3] == ['pr', 'create'])
        self.assertIn('--base', create)
        self.assertEqual(create[create.index('--title') + 1], 'publish: refresh')
        body = create[create.index('--body') + 1]
        self.assertTrue(body.endswith('\U0001F916 Generated with [Claude Code](https://claude.com/claude-code)'))
        self.assertIn('campaign_toolkit.publish', body)
        self.assertTrue(any(c[1:3] == ['pr', 'checks'] and '--watch' in c and '--fail-fast' in c for c in gh))
        merge = next(c for c in gh if c[1:3] == ['pr', 'merge'])
        self.assertIn('--merge', merge)
        self.assertIn('--delete-branch', merge)
        flat = [x for c in gh for x in c]
        for banned in ('--admin', '--squash', '--rebase'):
            self.assertNotIn(banned, flat)
        self.assertIn(['pull', '-q', '--ff-only', 'origin', 'main'], git)
        self.assertFalse(any(a[0] == 'push' and 'main' in a for a in git))

    def test_nothing_new_deletes_branch(self):
        self.state['commits'] = 0
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(self.run_plan(), 0)
        self.assertIn('nothing new to publish', buf.getvalue())
        git = self.git_args()
        self.assertTrue(any(a[:1] == ['branch'] and '-D' in a for a in git))
        self.assertIn(['switch', '-q', 'main'], git)
        self.assertFalse(any(a[:1] == ['push'] for a in git))
        self.assertFalse(any(c[1:3] == ['pr', 'create'] for c in self.gh_calls()))

    def test_failing_checks_exit_without_merging(self):
        self.state['checks'] = [(1, 'index fail')]
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                self.run_plan()
        self.assertIn('https://github.com/o/r/pull/7', str(cm.exception.code))
        self.assertFalse(any(c[1:3] == ['pr', 'merge'] for c in self.gh_calls()))

    def test_no_checks_reported_retries_then_proceeds(self):
        self.state['checks'] = [(1, 'no checks reported on the branch')]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run_plan(), 0)
        checks = [c for c in self.gh_calls() if c[1:3] == ['pr', 'checks']]
        self.assertGreater(len(checks), 1)
        self.assertTrue(any(c[1:3] == ['pr', 'merge'] for c in self.gh_calls()))

    def test_no_merge_stops_after_create(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(self.run_plan('--no-merge'), 0)
        gh = self.gh_calls()
        self.assertTrue(any(c[1:3] == ['pr', 'create'] for c in gh))
        self.assertFalse(any(c[1:3] == ['pr', 'checks'] for c in gh))
        self.assertFalse(any(c[1:3] == ['pr', 'merge'] for c in gh))
        self.assertIn('https://github.com/o/r/pull/7', buf.getvalue())
        self.assertEqual(self.git_args()[-1], ['switch', '-q', 'main'])

    def test_dry_run_mentions_pr_flow(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(self.run_plan('--dry-run'), 0)
        self.assertIn('PR to main', buf.getvalue())


if __name__ == "__main__":
    unittest.main()


class RemoteCommitGuardTest(unittest.TestCase):
    """The recorder refuses a source commit its remote cannot supply, using local bare origins."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = pathlib.Path(self.tmp.name)
        self.origin = base / "origin.git"
        git(base, "init", "-q", "--bare", "-b", "main", str(self.origin))
        self.work = base / "work"
        git(base, "clone", "-q", str(self.origin), str(self.work))
        git(self.work, "checkout", "-q", "-b", "main")
        (self.work / "f").write_text("1\n")
        git(self.work, "add", "f")
        git(self.work, "commit", "-q", "-m", "one")
        git(self.work, "push", "-q", "origin", "main")

    def commit_local(self, text="2\n"):
        (self.work / "f").write_text(text)
        git(self.work, "commit", "-q", "-am", "local")
        return git(self.work, "rev-parse", "HEAD")

    def check(self, identity="library"):
        record_run.require_commits_on_remote([("library", self.work, identity)], "probe")

    def test_pushed_commit_passes(self):
        self.check()

    def test_unpushed_commit_is_refused_naming_checkout_commit_and_fix(self):
        commit = self.commit_local()
        with self.assertRaises(SystemExit) as raised:
            self.check()
        message = str(raised.exception)
        self.assertIn(commit, message)
        self.assertIn(str(self.work), message)
        self.assertIn("evidence/probe", message)

    def test_commit_reachable_only_through_a_pushed_tag_passes(self):
        self.commit_local()
        git(self.work, "tag", "evidence/probe")
        with self.assertRaises(SystemExit):
            self.check()                        # a local-only tag is not on the remote
        git(self.work, "push", "-q", "origin", "evidence/probe")
        self.check()

    def test_a_branch_reset_away_after_push_is_refused(self):
        self.commit_local()
        git(self.work, "push", "-q", "origin", "main")
        self.check()
        git(self.work, "push", "-q", "--force", "origin", "HEAD~1:main")
        with self.assertRaises(SystemExit):
            self.check()

    def test_checkout_without_origin_is_refused_but_upstream_with_a_release_tag_passes(self):
        git(self.work, "remote", "remove", "origin")
        with self.assertRaises(SystemExit) as raised:
            self.check()
        self.assertIn("origin", str(raised.exception))
        git(self.work, "remote", "add", "up", str(self.origin))
        git(self.work, "tag", "v1")
        git(self.work, "push", "-q", "up", "v1")
        self.check("upstream")

    def test_fetch_failure_is_refused(self):
        git(self.work, "remote", "set-url", "origin", str(self.origin) + ".gone")
        with self.assertRaises(SystemExit) as raised:
            self.check()
        self.assertIn("fetch", str(raised.exception))
