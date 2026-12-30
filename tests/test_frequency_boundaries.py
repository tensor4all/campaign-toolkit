"""b1 boundaries against fake sysfs, never the host's clocks or CPU affinity."""
import copy
import hashlib
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campaign_toolkit import frequency, report_run, validate_run  # noqa: E402


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.freq = self.root / 'sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'
        self.freq.parent.mkdir(parents=True)
        self.freq.write_text('2000000')

    def _write_freq(self, value):
        tmp = self.freq.with_suffix('.tmp')
        tmp.write_text(str(value))
        os.replace(tmp, self.freq)

    def run_window(self, values, *, discarded=(), interval=0.01, observer=None):
        cond = threading.Condition()
        reads = []

        def sample(root, cpus, now):
            result = frequency.sample_once(root, cpus, now)
            val = result['freq_khz']['0']
            with cond:
                reads.append(val)
                cond.notify_all()
            return result

        sampler = frequency.Sampler({0}, observer=observer, root=self.root, interval=interval, sample=sample)

        def process(args, *, env, pass_fds, **kwargs):
            self.assertEqual(pass_fds, (int(env['PINNED_BOUNDARY_FD']),))
            with socket.socket(fileno=os.dup(pass_fds[0])) as channel:
                channel.settimeout(2)

                def marker(name):
                    channel.sendall((name + '\n').encode())
                    self.assertEqual(channel.recv(100), b'ok\n')

                def wait_no_sample(label):
                    with cond:
                        before = len(reads)
                        self.assertFalse(cond.wait_for(lambda: len(reads) > before, timeout=0.03), label)
                        self.assertEqual(len(reads), before)

                def window(sequence, verdict):
                    if sequence:
                        self._write_freq(sequence[0])
                    marker('start')
                    for value in sequence:
                        with cond:
                            self._write_freq(value)
                            min_len = len(reads) + 1
                            ok = cond.wait_for(lambda: len(reads) >= min_len and reads[-1] == value, timeout=2)
                            self.assertTrue(ok, 'sampler did not read inside the window')
                    marker('stop')
                    self._write_freq(2000000)
                    wait_no_sample('sample during post-idle gate')
                    marker(verdict)

                wait_no_sample('sample during pre-idle gate')
                if discarded:
                    window(discarded, 'discard')
                    wait_no_sample('sample during retry wait')
                window(values, 'accept')
            return subprocess.CompletedProcess(args, 0, 'output', 'diagnostics')

        with mock.patch.object(frequency.subprocess, 'run', side_effect=process):
            result = frequency.run_pinned(['fixture'], sampler=sampler, env={},
                                          capture_output=True, text=True)
        self.assertEqual((result.stdout, result.stderr), ('output', 'diagnostics'))
        return sampler, reads

    def test_idle_2000000_in_cell_2954000_to_2993000_is_ok(self):
        sampler, reads = self.run_window([2954000, 2993000])
        stats = frequency.summarise(sampler.samples)
        self.assertNotIn(2000000, reads)
        self.assertEqual(stats['freq_khz']['min'], 2954000)
        self.assertEqual(frequency.guard(2900000, stats, cells=1), ('ok', []))

    def test_real_in_cell_2400000_dip_is_below_min_freq(self):
        sampler, _ = self.run_window([2993000, 2400000, 2954000])
        stats = frequency.summarise(sampler.samples)
        self.assertEqual(stats['freq_khz']['min'], 2400000)
        self.assertEqual(frequency.guard(2900000, stats, cells=1)[0], 'below_min_freq')

    def test_no_in_cell_samples_is_unmeasured(self):
        sampler, reads = self.run_window([], interval=60)
        self.assertEqual(reads, [])
        stats = frequency.summarise(sampler.samples)
        for floor in (None, 2900000):
            status, problems = frequency.guard(floor, stats, cells=1)
            self.assertEqual(status, 'unmeasured')
            self.assertIn('no measurement produced', problems[0])

    def test_discarded_attempt_does_not_contribute_to_accepted_cell(self):
        sampler, reads = self.run_window([2954000], discarded=[2400000])
        self.assertIn(2400000, reads)
        self.assertEqual(frequency.summarise(sampler.samples)['freq_khz']['min'], 2954000)

    def test_runner_pins_the_observer_and_records_a_pin_error(self):
        with mock.patch.object(frequency.os, 'sched_setaffinity',
                               side_effect=OSError('affinity not permitted')) as pin:
            sampler, _ = self.run_window([2954000], observer={1, 2})
        pin.assert_called_once_with(0, {1, 2})
        self.assertEqual(sampler.pin_error, 'affinity not permitted')
        self.assertIsNone(sampler._thread)
        self.assertTrue(sampler.samples)

    def test_missing_markers_fail_closed(self):
        sampler = frequency.Sampler({0}, root=self.root)
        with mock.patch.object(frequency.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(RuntimeError, 'no accepted window'):
                frequency.run_pinned(['fixture'], sampler=sampler, env={})
        self.assertEqual(sampler.samples, [])

    def test_bad_marker_and_sampling_exception_fail_closed(self):
        for marker in ('accept', 'start'):
            with self.subTest(marker=marker):
                def fail(*args):
                    raise ValueError('fake sysfs failure')

                sampler = frequency.Sampler({0}, root=self.root, interval=0.001, sample=fail)

                def process(args, *, pass_fds, **kwargs):
                    with socket.socket(fileno=os.dup(pass_fds[0])) as channel:
                        channel.settimeout(2)
                        channel.sendall((marker + '\n').encode())
                        if marker == 'start':
                            self.assertEqual(channel.recv(100), b'ok\n')
                        self.assertEqual(channel.recv(100), b'')
                    return subprocess.CompletedProcess(args, 74)

                with mock.patch.object(frequency.subprocess, 'run', side_effect=process):
                    with self.assertRaisesRegex(RuntimeError, 'protocol failed'):
                        frequency.run_pinned(['fixture'], sampler=sampler, env={})
                self.assertEqual(sampler.samples, [])

    def test_stalled_read_has_bounded_shutdown_and_cannot_append_later(self):
        entered, release = threading.Event(), threading.Event()

        def sample(root, cpus, now):
            entered.set()
            release.wait(5)
            return frequency.sample_once(root, cpus, now)

        sampler = frequency.Sampler({0}, root=self.root, interval=0.001, sample=sample)

        def process(args, *, pass_fds, **kwargs):
            with socket.socket(fileno=os.dup(pass_fds[0])) as channel:
                channel.settimeout(2)
                channel.sendall(b'start\n')
                self.assertEqual(channel.recv(100), b'ok\n')
                self.assertTrue(entered.wait(2))
            return subprocess.CompletedProcess(args, 74)

        try:
            with mock.patch.object(frequency.subprocess, 'run', side_effect=process):
                with self.assertRaisesRegex(RuntimeError, 'sampler did not stop'):
                    frequency.run_pinned(['fixture'], sampler=sampler, env={})
        finally:
            release.set()
            sampler._thread.join(2)
        self.assertEqual(sampler.samples, [])

    def test_subprocess_oserror_and_keyboard_interrupt_are_not_masked_by_stalled_sampler(self):
        for exc_type in (OSError, KeyboardInterrupt):
            with self.subTest(exc_type=exc_type.__name__):
                entered, release = threading.Event(), threading.Event()

                def sample(root, cpus, now):
                    entered.set()
                    release.wait(5)
                    return frequency.sample_once(root, cpus, now)

                sampler = frequency.Sampler({0}, root=self.root, interval=0.001, sample=sample)

                def process(args, *, pass_fds, **kwargs):
                    with socket.socket(fileno=os.dup(pass_fds[0])) as channel:
                        channel.settimeout(2)
                        channel.sendall(b'start\n')
                        self.assertEqual(channel.recv(100), b'ok\n')
                        self.assertTrue(entered.wait(2))
                    raise exc_type('subprocess interrupted')

                try:
                    with mock.patch.object(frequency.subprocess, 'run', side_effect=process):
                        with self.assertRaises(exc_type):
                            frequency.run_pinned(['fixture'], sampler=sampler, env={})
                finally:
                    release.set()
                    sampler._thread.join(2)
                self.assertEqual(sampler.samples, [])

    def test_selected_legacy_script_is_refused_and_identity_is_exact(self):
        script = self.root / 'pinned.sh'
        script.write_text('#!/bin/sh\nexit 0\n')
        with self.assertRaisesRegex(ValueError, f'{script}.*requires boundary protocol b1'):
            frequency.script_identity(script)
        shutil.copyfile(ROOT / 'benchmarks/scripts/pinned.sh', script)
        self.assertEqual(frequency.script_identity(script), {
            'path': str(script.resolve()), 'sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
            'protocol': 'b1'})

    def test_real_shell_gates_retry_and_command_failure(self):
        script = self.root / 'pinned.sh'
        shutil.copyfile(ROOT / 'benchmarks/scripts/pinned.sh', script)
        script.chmod(0o755)
        # No real idle/affinity probe: both protocol dependencies are local stubs.
        (self.root / 'idle_cpus.py').write_text('''import os, pathlib, time
root = pathlib.Path(os.environ['FAKE_ROOT'])
p = root / 'checks'
n = int(p.read_text()) + 1 if p.exists() else 1
p.write_text(str(n))
freq = pathlib.Path(os.environ['FAKE_FREQ'])
freq.write_text('2000000')
time.sleep(0.08)
raise SystemExit(1 if n == 2 else 0)
''')
        taskset = self.root / 'taskset'
        taskset.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
        taskset.chmod(0o755)
        env = {**os.environ, 'PATH': f'{self.root}:{os.environ["PATH"]}',
               'FAKE_ROOT': str(self.root), 'FAKE_FREQ': str(self.freq),
               'PINNED_WAIT': '0', 'PINNED_RETRIES': '2'}
        command = ['bash', '-c', '''test -z "${PINNED_BOUNDARY_FD:-}" || exit 90
if [ "$(cat "$FAKE_ROOT/checks")" = 1 ]; then value=2400000; else value=2954000; fi
printf '%s' "$value" > "$FAKE_FREQ"
sleep 0.2
''']
        reads = []

        def sample(root, cpus, now):
            result = frequency.sample_once(root, cpus, now)
            reads.append(result['freq_khz']['0'])
            return result

        sampler = frequency.Sampler({0}, root=self.root, interval=0.05, sample=sample)
        result = frequency.run_pinned([str(script), '0', '--', *command], sampler=sampler,
                                      env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(2400000, reads)
        self.assertNotIn(2000000, reads)
        self.assertEqual(frequency.summarise(sampler.samples)['freq_khz']['min'], 2954000)
        for exit_code in (9, 74):
            with self.subTest(exit_code=exit_code):
                failed = frequency.Sampler({0}, root=self.root, interval=0.01)
                result = frequency.run_pinned([str(script), '0', '--', 'bash', '-c', f'exit {exit_code}'],
                                              sampler=failed, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, exit_code)
                self.assertEqual(failed.samples, [])

    def test_missing_command_is_one_failed_cell_and_does_not_abort(self):
        script = self.root / 'pinned.sh'
        shutil.copyfile(ROOT / 'benchmarks/scripts/pinned.sh', script)
        script.chmod(0o755)
        (self.root / 'idle_cpus.py').write_text('raise SystemExit(0)\n')
        taskset = self.root / 'taskset'
        taskset.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
        taskset.chmod(0o755)
        env = {**os.environ, 'PATH': f'{self.root}:{os.environ["PATH"]}',
               'PINNED_WAIT': '0', 'PINNED_RETRIES': '1'}
        missing = self.root / 'private' / 'no-such-bench'
        sampler = frequency.Sampler({0}, root=self.root, interval=0.01)
        result = frequency.run_pinned([str(script), '0', '--', str(missing)], sampler=sampler,
                                      env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 127)
        self.assertIn('pinned.sh: cannot execute no-such-bench: not found or not executable',
                      result.stderr)
        self.assertNotIn(str(self.root), result.stderr)
        self.assertEqual(sampler.samples, [])

    def manifest(self, counts):
        cells = []
        for index, count in enumerate(counts):
            stats = {'sample_count': count, 'freq_khz': {'min': 2954000, 'mean': 2954000} if count else None,
                     'temp_max_c': None}
            status, problems = frequency.guard(2900000, stats, cells=1)
            cells.append({'sample_file': f'{index}.freq.csv', **stats, 'status': status, 'problems': problems})
        status, problems = frequency.cell_verdict(cells)
        row = {'cpus': '0', 'observer_cpus': None, 'unobserved': True,
               'min_freq_khz': 2900000, 'cells': len(cells), 'sample_count': sum(counts),
               'samples': [c['sample_file'] for c in cells], 'cell_measurements': cells,
               'pinned_script': frequency.script_identity(ROOT / 'benchmarks/scripts/pinned.sh'),
               'freq_khz': next((c['freq_khz'] for c in cells if c['freq_khz']), None),
               'temp_max_c': None, 'status': status, 'problems': problems}
        return {'threads': {'counts': [1], 'cpu_sets': {'1': '0'}, 'frequency': {
            'interval_s': 10, 'source': frequency.SOURCE, 'rows': {'1': row}, 'ok': not problems}}}

    def test_per_cell_validation_does_not_hide_missing_evidence(self):
        for counts in ([0], [0, 1], [1, 1]):
            manifest = self.manifest(counts)
            self.assertEqual(validate_run.frequency_errors(manifest), [])
        manifest = self.manifest([0, 1])
        broken = copy.deepcopy(manifest)
        broken['threads']['frequency']['rows']['1']['cell_measurements'][0]['freq_khz'] = {'min': 2954000, 'mean': 2954000}
        self.assertTrue(any('zero samples' in e for e in validate_run.frequency_errors(broken)))
        manifest = self.manifest([0])
        self.assertIn('no measurement produced', '\n'.join(report_run.frequency_lines(manifest)))
        self.assertFalse(manifest['threads']['frequency']['ok'])
        cell = manifest['threads']['frequency']['rows']['1']['cell_measurements'][0]
        cell['status'], cell['problems'] = 'ok', []
        self.assertTrue(validate_run.frequency_errors(manifest))

    def test_raw_sidecar_count_is_checked_per_cell(self):
        manifest = self.manifest([1, 0])
        for name in ('0.freq.csv', '1.freq.csv'):
            frequency.write_samples(self.root / name, [])
        errors = validate_run.frequency_errors(manifest, self.root)
        self.assertTrue(any('sample_count disagrees with its raw sidecar' in e for e in errors))


if __name__ == '__main__':
    unittest.main()
