"""Unit tests for `record_run.sh`: a failed command must surface its captured output."""
import contextlib
import io
import pathlib
import subprocess
import sys
import unittest

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import record_run  # noqa: E402


def run_sh(cmd):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        record_run.sh(cmd)
    return err.getvalue()


class ShFailureOutputTest(unittest.TestCase):
    def test_non_zero_exit_prints_captured_stderr_and_raises(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                record_run.sh([sys.executable, "-c",
                               "import sys; sys.stderr.write('--vendor needs a name\\n'); sys.exit(2)"])
        self.assertEqual(raised.exception.returncode, 2)
        self.assertIn("--vendor needs a name", raised.exception.stderr)
        self.assertIn("--vendor needs a name", err.getvalue())

    def test_non_zero_exit_prints_captured_stdout(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(subprocess.CalledProcessError):
                record_run.sh([sys.executable, "-c",
                               "print('build failed: missing tool'); raise SystemExit(1)"])
        self.assertIn("build failed: missing tool", err.getvalue())

    def test_non_zero_exit_prints_the_tail_of_long_output(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(subprocess.CalledProcessError):
                record_run.sh([sys.executable, "-c",
                               "print('HEAD' + '_MARKER' + 'x' * 5000 + 'TAIL' + '_MARKER'); "
                               "raise SystemExit(1)"])
        printed = err.getvalue()
        self.assertIn("TAIL_MARKER", printed)
        self.assertNotIn("HEAD_MARKER", printed)

    def test_success_is_unchanged_and_quiet(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            result = record_run.sh([sys.executable, "-c", "print('o' + 'k')"])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "ok\n")
        self.assertEqual(result.stderr, "")
        lines = err.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("+ "))


if __name__ == "__main__":
    unittest.main()
