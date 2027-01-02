"""Output directories are created before a job's long step, and checked by the rehearsal."""
from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest

from campaign_toolkit import outputs


class OutputsTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.tmp = pathlib.Path(directory)

    def test_ensure_creates_nested_directories_and_returns_them(self):
        logs = self.tmp / "logs" / "build"
        results = self.tmp / "results" / "cell"
        made = outputs.ensure_output_dirs([logs, results])
        self.assertEqual(made, [logs, results])
        self.assertTrue(logs.is_dir())
        self.assertTrue(results.is_dir())

    def test_ensure_fails_naming_the_directory_it_cannot_create(self):
        (self.tmp / "logs").write_text("not a directory\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = outputs.main([str(self.tmp / "logs"), str(self.tmp / "results")])
        self.assertEqual(code, 1)
        self.assertIn("output directory", err.getvalue())
        self.assertIn("logs", err.getvalue())

    def test_require_fails_when_a_directory_does_not_exist(self):
        with self.assertRaises(outputs.OutputDirError) as raised:
            outputs.require_output_dirs([self.tmp / "absent"])
        self.assertIn("absent", str(raised.exception))

    def test_cli_creates_and_prints_absolute_paths(self):
        with contextlib.chdir(self.tmp):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = outputs.main(["relative/logs", "relative/results"])
        self.assertEqual(code, 0)
        printed = out.getvalue().splitlines()
        expected = [str((self.tmp / "relative" / name).resolve()) for name in ("logs", "results")]
        self.assertEqual(printed, expected)
        self.assertTrue(all(pathlib.Path(line).is_absolute() for line in printed))
        self.assertTrue((self.tmp / "relative" / "logs").is_dir())


if __name__ == "__main__":
    unittest.main()
