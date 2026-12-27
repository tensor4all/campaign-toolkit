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


class ShFailureOutputTest(unittest.TestCase):
    def test_non_zero_exit_prints_captured_stderr_and_raises(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                record_run.sh([sys.executable, "-c",
                               "import sys; sys.stderr.write('--vendor' + ' needs a name' + chr(10)); "
                               "sys.exit(2)"])
        self.assertEqual(raised.exception.returncode, 2)
        self.assertEqual(raised.exception.stderr, "--vendor needs a name\n")
        self.assertEqual(err.getvalue().split("\n", 1)[1],
                         "--- stderr (tail) ---\n--vendor needs a name\n")

    def test_non_zero_exit_prints_captured_stdout(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(subprocess.CalledProcessError):
                record_run.sh([sys.executable, "-c",
                               "print('build failed: ' + 'missing tool'); raise SystemExit(1)"])
        self.assertEqual(err.getvalue().split("\n", 1)[1],
                         "--- stdout (tail) ---\nbuild failed: missing tool\n")

    def test_tail_limit_keeps_exactly_4000_characters(self):
        text = "H" + "m" * 3998 + "T"
        self.assertEqual(len(text), 4000)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(subprocess.CalledProcessError):
                record_run.sh([sys.executable, "-c",
                               "import sys; sys.stdout.write('H' + 'm' * 3998 + 'T'); sys.exit(1)"])
        self.assertEqual(err.getvalue().split("\n", 1)[1],
                         "--- stdout (tail) ---\n" + text + "\n")

    def test_tail_limit_drops_the_character_before_the_last_4000(self):
        text = "H" + "m" * 3999 + "T"
        self.assertEqual(len(text), 4001)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(subprocess.CalledProcessError):
                record_run.sh([sys.executable, "-c",
                               "import sys; sys.stdout.write('H' + 'm' * 3999 + 'T'); sys.exit(1)"])
        self.assertEqual(err.getvalue().split("\n", 1)[1],
                         "--- stdout (tail) ---\n" + text[1:] + "\n")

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
