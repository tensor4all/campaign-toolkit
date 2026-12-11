"""Offline unit tests for the Slurm job-side quiet-cell harness (evo2 16T).

Every test uses fake directories and a fake `systemctl` executable — nothing here
touches `/bench-ram`, real systemd units, or host settings.
"""
import json
import os
import pathlib
import signal
import stat
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import (  # noqa: E402
    descriptor,
    jsonschema_lite,
    quiet_cell,
    record_run,
    report_run,
    validate_run,
)

BENCH_RAM_SH = TOOLKIT / "scripts/bench_ram.sh"


def make_fake_systemctl(directory: pathlib.Path, *, fail_calls=()):
    """Create an executable fake `systemctl` that logs every invocation and optionally fails."""
    log_path = directory / "systemctl.log"
    script = directory / "fake-systemctl"
    fail_list = json.dumps(list(fail_calls))
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        f"fails = set(tuple(x) for x in json.loads({fail_list!r}))\n"
        "args = sys.argv[1:]\n"
        "with log.open('a') as handle:\n"
        "    handle.write(json.dumps(args) + '\\n')\n"
        "if tuple(args) in fails:\n"
        "    sys.stderr.write(f'fake failure for {\" \".join(args)}\\n')\n"
        "    sys.exit(1)\n"
        "sys.exit(0)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script, log_path


def read_systemctl_log(log_path: pathlib.Path) -> list[list[str]]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]


class QuietCellUnitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.ram_root = self.root / "bench-ram"
        self.ram_root.mkdir()

    def test_job_id_and_stage_root_resolution(self):
        self.assertEqual(quiet_cell.DEFAULT_MAX_BYTES, 8 * 1024**3)
        self.assertEqual(quiet_cell.resolve_job_id(env={"SLURM_JOB_ID": "4201"}), "4201")
        self.assertEqual(
            quiet_cell.resolve_job_id("manual-9", env={"SLURM_JOB_ID": "4201"}),
            "manual-9",
        )
        stage = quiet_cell.resolve_stage_root(
            ram_root=self.ram_root, env={"SLURM_JOB_ID": "4201"}
        )
        self.assertEqual(stage, self.ram_root / "4201")

        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.resolve_job_id(env={})
        for bad in ("", "   ", ".", "..", "../escape", "a/b", "a\\b", "-bad"):
            with self.assertRaises(quiet_cell.QuietCellError, msg=f"accepted {bad!r}"):
                quiet_cell.resolve_job_id(bad, env={})

    def test_ram_budget_missing_root_and_over_limit_fail_closed(self):
        missing = self.root / "no-such-bench-ram"
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.check_ram_budget(missing)

        stage = self.ram_root / "job1"
        stage.mkdir()
        (stage / "big.csv").write_bytes(b"x" * 200)
        ok = quiet_cell.check_ram_budget(self.ram_root, stage, max_bytes=200)
        self.assertEqual(ok["stage_bytes"], 200)

        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.check_ram_budget(self.ram_root, stage, max_bytes=199)

        zero_free = lambda _p: types.SimpleNamespace(f_blocks=100, f_bavail=0, f_frsize=4096)  # noqa: E731
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.check_ram_budget(self.ram_root, stage, max_bytes=1024, statvfs=zero_free)

        tight_fs = lambda _p: types.SimpleNamespace(f_blocks=100, f_bavail=1, f_frsize=4096)  # noqa: E731
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.check_ram_budget(
                self.ram_root, stage, max_bytes=1024 * 1024, required_free_bytes=8192, statvfs=tight_fs
            )

    def test_copy_stage_and_guarded_cleanup(self):
        stage = self.ram_root / "job7"
        (stage / "nested").mkdir(parents=True)
        (stage / "run0-small-16t.csv").write_text("col1,col2\n1,2\n")
        (stage / "nested" / "note.txt").write_text("ok\n")
        dest = self.root / "data/results/evo2/suite/run1"

        res = quiet_cell.copy_stage_to_dest(stage, dest, ram_root=self.ram_root, max_bytes=4096)
        self.assertEqual(res["files_copied"], 2)
        self.assertEqual((dest / "run0-small-16t.csv").read_text(), "col1,col2\n1,2\n")
        self.assertEqual((dest / "nested" / "note.txt").read_text(), "ok\n")

        # Refuses to remove the ram_root itself or a directory outside ram_root.
        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.cleanup_stage_dir(self.ram_root, ram_root=self.ram_root)
        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.cleanup_stage_dir(dest, ram_root=self.ram_root)

        self.assertTrue(quiet_cell.cleanup_stage_dir(stage, ram_root=self.ram_root))
        self.assertFalse(stage.exists())
        self.assertTrue(self.ram_root.exists())

    def test_forbidden_system_units_are_refused(self):
        for unit in ("containerd", "containerd.service", "tailscaled", "tailscaled.service"):
            with self.assertRaises(ValueError, msg=f"allowed forbidden unit {unit}"):
                quiet_cell.validate_units([unit])
            with self.assertRaises(ValueError):
                quiet_cell.ServiceController([unit])

    def test_service_controller_stops_user_units_and_always_attempts_restore(self):
        ctl_bin, log_path = make_fake_systemctl(
            self.root,
            fail_calls=[["--user", "stop", "kache.service"]],
        )
        ctrl = quiet_cell.ServiceController(systemctl=str(ctl_bin), env={})
        stopped = ctrl.stop_all()
        self.assertEqual(len(stopped), 2)
        self.assertEqual(stopped[0]["unit"], "kache.service")
        self.assertEqual(stopped[0]["stop_status"], "failed")
        self.assertIn("fake failure", stopped[0]["stop_error"])
        self.assertEqual(stopped[1]["unit"], "docker.service")
        self.assertEqual(stopped[1]["stop_status"], "stopped")
        self.assertIsNone(stopped[1]["stop_error"])

        # Even though kache.service failed to stop, restore attempts BOTH units and is idempotent.
        restored = ctrl.restore_all()
        restored_again = ctrl.restore_all()
        self.assertEqual(restored, restored_again)
        self.assertEqual([r["restore_status"] for r in restored], ["restored", "restored"])

        calls = read_systemctl_log(log_path)
        self.assertEqual(
            calls,
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

    def test_session_restores_services_and_cleans_ram_on_exception(self):
        ctl_bin, log_path = make_fake_systemctl(self.root)
        stage_path = None
        with self.assertRaises(RuntimeError):
            with quiet_cell.QuietCellSession(
                job_id="err99",
                ram_root=self.ram_root,
                max_bytes=4096,
                enable_ram=True,
                manage_services=True,
                systemctl=str(ctl_bin),
                env={},
            ) as session:
                stage_path = session.stage_root
                self.assertTrue(stage_path.is_dir())
                (session.stage_work_dir / "partial.csv").write_text("a,b\n")
                raise RuntimeError("boom inside cell")

        self.assertFalse(stage_path.exists())
        self.assertEqual(
            read_systemctl_log(log_path),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

    def test_session_enter_budget_failure_does_not_touch_services_or_preexisting_dir(self):
        ctl_bin, log_path = make_fake_systemctl(self.root)
        preexisting = self.ram_root / "pre77"
        preexisting.mkdir()
        (preexisting / "existing.bin").write_bytes(b"x" * 200)

        with self.assertRaises(quiet_cell.RamBudgetError):
            with quiet_cell.QuietCellSession(
                job_id="pre77",
                ram_root=self.ram_root,
                max_bytes=64,
                enable_ram=True,
                manage_services=True,
                systemctl=str(ctl_bin),
                env={},
            ):
                self.fail("must not enter body when budget check fails")

        self.assertTrue((preexisting / "existing.bin").is_file())
        self.assertEqual(read_systemctl_log(log_path), [])

    def test_session_close_ignores_reentrant_signal(self):
        ctl_bin, log_path = make_fake_systemctl(self.root)
        session = quiet_cell.QuietCellSession(
            job_id="sig77",
            ram_root=self.ram_root,
            max_bytes=4096,
            enable_ram=True,
            manage_services=True,
            systemctl=str(ctl_bin),
            env={},
            install_signal_handlers=False,
        )
        with session:
            session._closing = True
            # Must not raise SystemExit while cleanup/restore is already in progress.
            session._on_signal(signal.SIGTERM, None)
            session._closing = False
        self.assertFalse((self.ram_root / "sig77").exists())
        self.assertEqual(
            read_systemctl_log(log_path),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

    def test_includes_16t_helper(self):
        self.assertTrue(quiet_cell.includes_16t("1,4,8,16"))
        self.assertTrue(quiet_cell.includes_16t("16"))
        self.assertTrue(quiet_cell.includes_16t([1, 4, 8, 16]))
        self.assertFalse(quiet_cell.includes_16t("1,4,8"))
        self.assertFalse(quiet_cell.includes_16t([1, 4, 8]))
        self.assertFalse(quiet_cell.includes_16t(None))

    def test_format_report_line_covers_success_failure_and_non_16t(self):
        rec = {
            "job_id": "55",
            "ram_stage": {
                "enabled": True,
                "ram_root": "/bench-ram",
                "stage_dir": "/bench-ram/55",
                "max_bytes": 8 * 1024**3,
                "peak_bytes": 2 * 1024**2,
                "copied_to": "data/results/evo2/suite/run",
                "cleaned": True,
            },
            "services_requested": True,
            "services": [
                {
                    "unit": "kache.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                },
                {
                    "unit": "docker.service",
                    "scope": "user",
                    "stop_status": "failed",
                    "stop_error": "bus unavailable",
                    "restore_status": "restored",
                    "restore_error": None,
                },
            ],
        }
        line = quiet_cell.format_report_line(rec)
        self.assertTrue(line.startswith("- quiet cell: "))
        self.assertEqual(len(line.splitlines()), 1)
        self.assertIn("/bench-ram/55", line)
        self.assertIn("2 MiB / 8 GiB, cleaned", line)
        self.assertIn("`kache.service` (stopped -> restored)", line)
        self.assertIn("`docker.service` (stop failed: bus unavailable -> restored)", line)

        rec_no_16t = dict(rec, services_requested=False, services=[])
        line_no_16t = quiet_cell.format_report_line(rec_no_16t)
        self.assertIn("user services not stopped (no 16T row)", line_no_16t)


class BenchRamShellTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.ram_root = self.root / "bench-ram"
        self.ram_root.mkdir()
        self.dest = self.root / "data/results/cell1"
        self.ctl_bin, self.ctl_log = make_fake_systemctl(self.root)

    def _run_wrapper(self, extra_args, cmd, *, env=None):
        run_env = dict(os.environ)
        run_env.pop("SLURM_JOB_ID", None)
        run_env.pop("CAMPAIGN_BENCH_RAM_JOB_ID", None)
        if env:
            run_env.update(env)
        return subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--ram-root", str(self.ram_root),
                "--systemctl", str(self.ctl_bin),
                "--python", sys.executable,
                *extra_args,
                "--",
                *cmd,
            ],
            capture_output=True,
            text=True,
            env=run_env,
        )

    def test_success_stages_in_ram_copies_after_cell_and_cleans_up(self):
        # The inner command verifies dest does not exist yet and writes into $BENCH_RAM_OUT.
        probe = (
            "import os, pathlib, sys; "
            f"assert not pathlib.Path({str(self.dest)!r}).exists(), 'dest written during cell!'; "
            "out = pathlib.Path(os.environ['BENCH_RAM_OUT']); "
            "(out / 'run0-small-16t.csv').write_text('family,ms\\ngemm,1.23\\n'); "
            "(out / 'run0-small-16t.freq.csv').write_text('cpu,freq\\n0,3000000\\n'); "
            "assert pathlib.Path(os.environ['TMPDIR']).is_relative_to(pathlib.Path(os.environ['BENCH_RAM_DIR']))"
        )
        r = self._run_wrapper(
            ["--dest", str(self.dest), "--threads", "1,4,8,16"],
            [sys.executable, "-c", probe],
            env={"SLURM_JOB_ID": "777"},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.ram_root / "777").exists())
        self.assertEqual((self.dest / "run0-small-16t.csv").read_text(), "family,ms\ngemm,1.23\n")
        self.assertTrue((self.dest / "run0-small-16t.freq.csv").is_file())

        sidecar = json.loads((self.dest / "quiet.json").read_text())
        self.assertEqual(sidecar["job_id"], "777")
        self.assertTrue(sidecar["ram_stage"]["enabled"])
        self.assertTrue(sidecar["ram_stage"]["cleaned"])
        self.assertTrue(sidecar["services_requested"])
        self.assertEqual(
            [(s["unit"], s["stop_status"], s["restore_status"]) for s in sidecar["services"]],
            [("kache.service", "stopped", "restored"), ("docker.service", "stopped", "restored")],
        )
        self.assertEqual(
            read_systemctl_log(self.ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

    def test_command_failure_still_restores_services_and_cleans_stage(self):
        r = self._run_wrapper(
            ["--job-id", "fail42", "--quiet-services", "--quiet-json", str(self.root / "quiet.json")],
            [sys.executable, "-c", "import sys; sys.exit(17)"],
        )
        self.assertEqual(r.returncode, 17, r.stderr)
        self.assertFalse((self.ram_root / "fail42").exists())
        self.assertEqual(
            read_systemctl_log(self.ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )
        sidecar = json.loads((self.root / "quiet.json").read_text())
        self.assertEqual([s["restore_status"] for s in sidecar["services"]], ["restored", "restored"])

    def test_sigterm_timeout_trap_restores_services_and_cleans_stage(self):
        ready_file = self.root / "ready"
        proc = subprocess.Popen(
            [
                str(BENCH_RAM_SH),
                "--job-id", "term88",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(self.ctl_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--",
                sys.executable, "-c",
                f"import pathlib, time; pathlib.Path({str(ready_file)!r}).write_text('go'); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(ready_file.exists(), "child did not start in time")
        self.assertTrue((self.ram_root / "term88").is_dir())
        proc.send_signal(signal.SIGTERM)
        _out, err = proc.communicate(timeout=10.0)
        self.assertEqual(proc.returncode, 143, err)
        self.assertFalse((self.ram_root / "term88").exists())
        self.assertEqual(
            read_systemctl_log(self.ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

    def test_duplicate_sigterm_during_restore_still_restores_all_units(self):
        slow_dir = self.root / "slow-ctl"
        slow_dir.mkdir()
        ctl_log = slow_dir / "systemctl.log"
        restore_started = slow_dir / "restore-started"
        ready_file = slow_dir / "ready"
        ctl_bin = slow_dir / "fake-systemctl"
        ctl_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys, time\n"
            f"log = pathlib.Path({str(ctl_log)!r})\n"
            f"flag = pathlib.Path({str(restore_started)!r})\n"
            "args = sys.argv[1:]\n"
            "with log.open('a') as handle:\n"
            "    handle.write(json.dumps(args) + '\\n')\n"
            "if args == ['--user', 'start', 'kache.service']:\n"
            "    flag.write_text('started')\n"
            "    time.sleep(0.3)\n"
            "sys.exit(0)\n"
        )
        ctl_bin.chmod(0o755)
        proc = subprocess.Popen(
            [
                str(BENCH_RAM_SH),
                "--job-id", "termdup89",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--",
                sys.executable, "-c",
                f"import pathlib, time; pathlib.Path({str(ready_file)!r}).write_text('go'); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(ready_file.exists(), "child did not start in time")
        proc.send_signal(signal.SIGTERM)
        while not restore_started.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(restore_started.exists(), "restore did not start in time")
        # Duplicate SIGTERM during teardown must not abort restoring docker.service or RAM cleanup.
        proc.send_signal(signal.SIGTERM)
        _out, err = proc.communicate(timeout=10.0)
        self.assertEqual(proc.returncode, 143, err)
        self.assertFalse((self.ram_root / "termdup89").exists())
        self.assertEqual(
            read_systemctl_log(ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

    def test_over_budget_fails_closed_without_copying_and_cleans_stage(self):
        r = self._run_wrapper(
            [
                "--job-id", "big99",
                "--max-bytes", "64",
                "--dest", str(self.dest),
                "--quiet-services",
            ],
            [
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'huge.csv').write_bytes(b'x' * 256)",
            ],
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("tmpfs limit", r.stderr)
        self.assertFalse((self.ram_root / "big99").exists())
        self.assertFalse(self.dest.exists())
        self.assertEqual(
            read_systemctl_log(self.ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

    def test_non_16t_job_does_not_stop_services(self):
        r = self._run_wrapper(
            ["--job-id", "small8", "--threads", "1,4,8", "--dest", str(self.dest)],
            [
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'a.csv').write_text('x\\n')",
            ],
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(read_systemctl_log(self.ctl_log), [])
        sidecar = json.loads((self.dest / "quiet.json").read_text())
        self.assertFalse(sidecar["services_requested"])
        self.assertEqual(sidecar["services"], [])

    def test_forbidden_system_unit_is_rejected_by_wrapper(self):
        r = self._run_wrapper(
            ["--job-id", "badu", "--unit", "tailscaled.service", "--quiet-services"],
            [sys.executable, "-c", "pass"],
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(read_systemctl_log(self.ctl_log), [])

    def test_stop_failure_still_attempts_start_for_every_unit_and_records_reason(self):
        fail_dir = self.root / "fail-stop"
        fail_dir.mkdir()
        ctl_bin, ctl_log = make_fake_systemctl(
            fail_dir,
            fail_calls=[["--user", "stop", "kache.service"]],
        )
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "stopfail1",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(self.dest),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'ok.csv').write_text('a\\n')",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.ram_root / "stopfail1").exists())
        self.assertEqual(
            read_systemctl_log(ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )
        sidecar = json.loads((self.dest / "quiet.json").read_text())
        self.assertEqual(sidecar["services"][0]["stop_status"], "failed")
        self.assertIn("fake failure", sidecar["services"][0]["stop_error"])
        self.assertEqual(sidecar["services"][0]["restore_status"], "restored")
        self.assertEqual(sidecar["services"][1]["stop_status"], "stopped")
        self.assertEqual(sidecar["services"][1]["restore_status"], "restored")

    def test_python_cli_run_and_format_line(self):
        r = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                "--job-id", "pyrun1",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(self.ctl_bin),
                "--threads", "16",
                "--dest", str(self.dest),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'x.csv').write_text('1\\n')",
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(TOOLKIT)},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.ram_root / "pyrun1").exists())
        self.assertTrue((self.dest / "x.csv").is_file())
        self.assertTrue((self.dest / "quiet.json").is_file())

        fmt = subprocess.run(
            [sys.executable, "-m", "campaign_toolkit.quiet_cell", "format-line", str(self.dest)],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(TOOLKIT)},
        )
        self.assertEqual(fmt.returncode, 0, fmt.stderr)
        self.assertTrue(fmt.stdout.strip().startswith("- quiet cell: RAM stage `"))
        self.assertIn("`kache.service` (stopped -> restored)", fmt.stdout)

        # Missing /bench-ram root fails closed (exit 2), never silently falls back to disk.
        bad = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                "--job-id", "pyrun2",
                "--ram-root", str(self.root / "does-not-exist"),
                "--",
                sys.executable, "-c", "pass",
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(TOOLKIT)},
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("refusing to fall back to disk", bad.stderr)


class QuietCellSchemaAndIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)

    def test_schema_and_validator_enforce_quiet_cell_invariants(self):
        packaged = TOOLKIT / "campaign_toolkit/schemas/benchmark-run.schema.json"
        top_level = TOOLKIT / "schemas/benchmark-run.schema.json"
        self.assertEqual(packaged.read_bytes(), top_level.read_bytes())
        schema = json.loads(packaged.read_text())
        self.assertIn("quiet_cell", schema["properties"])

        base_manifest = {
            "quiet_cell": {
                "job_id": "101",
                "ram_stage": {
                    "enabled": True,
                    "ram_root": "/bench-ram",
                    "stage_dir": "/bench-ram/101",
                    "max_bytes": 8 * 1024**3,
                    "peak_bytes": 1024,
                    "copied_to": "data/results/p/s/r",
                    "cleaned": True,
                },
                "services_requested": True,
                "services": [
                    {
                        "unit": "kache.service",
                        "scope": "user",
                        "stop_status": "stopped",
                        "stop_error": None,
                        "restore_status": "restored",
                        "restore_error": None,
                    }
                ],
            }
        }
        # Validate sub-schema directly and semantic validator.
        jsonschema_lite.validate(base_manifest["quiet_cell"], schema["properties"]["quiet_cell"])
        self.assertEqual(validate_run.quiet_cell_errors(base_manifest), [])

        bad_unit = json.loads(json.dumps(base_manifest))
        bad_unit["quiet_cell"]["services"][0]["unit"] = "tailscaled.service"
        self.assertTrue(validate_run.quiet_cell_errors(bad_unit))

        bad_peak = json.loads(json.dumps(base_manifest))
        bad_peak["quiet_cell"]["ram_stage"]["peak_bytes"] = 8 * 1024**3 + 1
        self.assertTrue(validate_run.quiet_cell_errors(bad_peak))

        bad_err = json.loads(json.dumps(base_manifest))
        bad_err["quiet_cell"]["services"][0]["stop_status"] = "failed"
        bad_err["quiet_cell"]["services"][0]["stop_error"] = None
        self.assertTrue(validate_run.quiet_cell_errors(bad_err))

    def test_report_run_renders_quiet_cell_line_from_manifest_or_sidecar(self):
        run_dir = self.root / "run"
        run_dir.mkdir()
        record = {
            "job_id": "202",
            "ram_stage": {
                "enabled": True,
                "ram_root": "/bench-ram",
                "stage_dir": "/bench-ram/202",
                "max_bytes": 8 * 1024**3,
                "peak_bytes": 4096,
                "copied_to": "data/results/p/s/r",
                "cleaned": True,
            },
            "services_requested": True,
            "services": [
                {
                    "unit": "kache.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                },
                {
                    "unit": "docker.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "failed",
                    "restore_error": "unit masked",
                },
            ],
        }
        self.assertEqual(report_run.quiet_cell_lines({}, run_dir), [])
        lines_manifest = report_run.quiet_cell_lines({"quiet_cell": record}, run_dir)
        self.assertEqual(len(lines_manifest), 1)
        self.assertIn("`kache.service` (stopped -> restored)", lines_manifest[0])
        self.assertIn("`docker.service` (stopped -> restore failed: unit masked)", lines_manifest[0])

        quiet_cell.write_sidecar(run_dir, record)
        lines_sidecar = report_run.quiet_cell_lines({}, run_dir)
        self.assertEqual(lines_sidecar, lines_manifest)

    def _build_fake_16t_campaign(self, data_root_check_dir: pathlib.Path):
        """Build a minimal campaign checkout with a 16T unobserved profile and fake harness."""
        camp = self.root / "campaign"
        lib = self.root / "measured-lib"
        for repo in (camp, lib):
            repo.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)

        (lib / "README.md").write_text("lib\n")
        subprocess.run(["git", "-C", str(lib), "add", "."], check=True)
        subprocess.run(["git", "-C", str(lib), "commit", "-q", "-m", "init"], check=True)
        lib_rev = subprocess.run(
            ["git", "-C", str(lib), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

        (camp / "pins").mkdir()
        (camp / "pins/lib.rev").write_text(f"{lib_rev}\n")
        (camp / "benchmarks/suites").mkdir(parents=True)
        (camp / "benchmarks/scripts").mkdir(parents=True)
        (camp / "scripts").mkdir(parents=True)

        (camp / "benchmarks/profiles.yaml").write_text(yaml.safe_dump({
            "schema_version": 1,
            "profiles": [{
                "name": "evo2-fake-16c",
                "role": "measurement",
                "placement": "declared",
                "cpu": "Fake Zen5 16C",
                "logical_cpus": 16,
                "l3": "0-7: 32 MiB; 8-15: 32 MiB",
                "thread_rows": [
                    {"threads": 16, "measured": "0-15", "observer": ""},
                ],
            }],
        }, sort_keys=False))

        (camp / "benchmarks/suites/tiny.yaml").write_text(yaml.safe_dump({
            "schema_version": 1,
            "id": "tiny",
            "description": "tiny 16T suite",
            "required_profiles": ["evo2-fake-16c"],
            "family_groups": {"gemm": ["gemm"]},
            "workloads": {"name": "tiny", "description": "tiny", "source": "fake"},
            "runs": [{
                "threads": [16],
                "cpu_sets": {"evo2-fake-16c": ["0-15"]},
                "dtypes": ["f64"],
                "engines": ["fork"],
                "populations": [{
                    "regime": "small",
                    "groups": ["gemm"],
                    "n": ["32"],
                    "batch": [1],
                }],
            }],
        }, sort_keys=False))

        (camp / "benchmarks/campaign.yaml").write_text(yaml.safe_dump({
            "schema_version": 1,
            "id": "tiny-campaign",
            "repository": "https://example.invalid/tiny",
            "identities": ["library"],
            "measured": {
                "name": "fork",
                "url": "https://example.invalid/lib",
                "pin_file": "pins/lib.rev",
                "extern_dir": str(lib),
                "build_script": "scripts/build.sh",
                "binary": "fake-harness",
                "protocol": "campaign",
                "pin_env": {
                    "rev": "LIB_REV",
                    "dirty": "LIB_DIRTY",
                    "dir": "LIB_DIR",
                    "features": "BUILD_FEATURES",
                    "bin_dir": "BIN_DIR",
                },
            },
            "profiles_file": "benchmarks/profiles.yaml",
            "suites_dir": "benchmarks/suites",
            "data_dir": "data/results",
            "result_dir": "result",
            "engines": {"fork": "fork"},
            "vendor_providers": [],
            "page_name": "{library12}{dirty}",
            "default_invalidated_by": ["src/**"],
            "vendor_env": ["OMP_NUM_THREADS"],
            "csv_columns": ["regime", "family", "m", "n", "batch", "dtype", "threads", "row", "status", "total_ms", "note"],
            "report": {
                "library_label": "library",
                "harness_label": "harness",
                "provider_label": "provider",
                "index_generator": "scripts/gen_index.py",
                "setup_script": "scripts/setup.sh",
            },
        }, sort_keys=False))

        # Fake harness asserts data/results does NOT exist while measuring (zero disk writes during cell).
        harness = camp / "scripts/fake-harness"
        harness.write_text(
            "#!/usr/bin/env python3\n"
            "import csv, os, pathlib, sys\n"
            "cmd = sys.argv[1]\n"
            "if cmd == 'info':\n"
            "    print('vendor.name=none')\n"
            "    sys.exit(0)\n"
            f"results_root = pathlib.Path({str(data_root_check_dir)!r})\n"
            "if results_root.exists() and any(results_root.rglob('*')):\n"
            "    sys.stderr.write('ERROR: disk data/results already populated during measurement!\\n')\n"
            "    sys.exit(9)\n"
            "if cmd == 'verify':\n"
            "    print('all comparisons within tolerance')\n"
            "    sys.exit(0)\n"
            "if cmd == 'run':\n"
            "    stage = os.environ.get('CAMPAIGN_BENCH_RAM_ROOT')\n"
            "    if stage:\n"
            "        for var in ('TMPDIR', 'PINNED_EVIDENCE_DIR'):\n"
            "            val = os.environ.get(var, '')\n"
            "            if not pathlib.Path(val).is_relative_to(pathlib.Path(stage)):\n"
            "                sys.stderr.write(f'ERROR: {var}={val!r} escaped RAM stage {stage!r}\\n')\n"
            "                sys.exit(8)\n"
            "    csv_path = pathlib.Path(sys.argv[sys.argv.index('--csv') + 1])\n"
            "    with csv_path.open('w', newline='') as handle:\n"
            "        w = csv.writer(handle)\n"
            "        w.writerow(['regime','family','m','n','batch','dtype','threads','row','status','total_ms','note'])\n"
            "        w.writerow(['small','gemm','32','32','1','f64','16','fork','ok','1.25',''])\n"
            "    sys.exit(0)\n"
        )
        harness.chmod(0o755)

        build_sh = camp / "scripts/build.sh"
        build_sh.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "checkout=$1; out=$2\n"
            "rev=$(git -C \"$checkout\" rev-parse HEAD)\n"
            "cat > \"$out\" <<EOF\n"
            "LIB_REV=$rev\n"
            "LIB_DIRTY=false\n"
            "LIB_DIR=$checkout\n"
            "BUILD_FEATURES=\n"
            f"BIN_DIR={camp / 'scripts'}\n"
            "EOF\n"
        )
        build_sh.chmod(0o755)

        pinned = camp / "benchmarks/scripts/pinned.sh"
        pinned.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "shift\n"
            "[[ ${1:-} == -- ]] && shift\n"
            "exec \"$@\"\n"
        )
        pinned.chmod(0o755)
        (camp / "benchmarks/scripts/idle_cpus.py").write_text("# fake\n")

        subprocess.run(["git", "-C", str(camp), "add", "."], check=True)
        subprocess.run(["git", "-C", str(camp), "commit", "-q", "-m", "init"], check=True)
        return camp, lib

    def test_record_run_quiet_cell_16t_ram_stage_services_and_preserves_unobserved_freq(self):
        ram_root = self.root / "bench-ram"
        ram_root.mkdir()
        ctl_bin, ctl_log = make_fake_systemctl(self.root)
        camp, lib = self._build_fake_16t_campaign(self.root / "campaign/data/results")

        env_patch = {
            "SLURM_JOB_ID": "9001",
            "CAMPAIGN_QUIET_CELL": "1",
            "CAMPAIGN_BENCH_RAM_ROOT": str(ram_root),
            "CAMPAIGN_QUIET_SYSTEMCTL": str(ctl_bin),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(record_run, "online_cpus", return_value=set(range(16))), \
             mock.patch.object(record_run, "l3_domain", side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \
             mock.patch.object(record_run, "require_boost_disabled", return_value=None):
            rc = record_run.main(
                ["evo2-fake-16c", "tiny", "--checkout", str(lib), "--allow-local-commits", "--no-publish", "--label", "qtest"],
                root=camp,
            )
        self.assertEqual(rc, 0)

        # Stage directory must be completely cleaned up after cell.
        self.assertFalse((ram_root / "9001").exists())

        # Final output directory under data/results/... has all expected artifacts.
        runs = list((camp / "data/results/evo2-fake-16c/tiny").iterdir())
        self.assertEqual(len(runs), 1)
        run_dir = runs[0]
        self.assertTrue(run_dir.name.endswith("-qtest"))
        self.assertTrue((run_dir / "run0-small-16t.csv").is_file())
        self.assertTrue((run_dir / "run0-small-16t.freq.csv").is_file())
        self.assertTrue((run_dir / "quiet.json").is_file())
        self.assertTrue((run_dir / "run.yaml").is_file())
        self.assertTrue((run_dir / "report.md").is_file())

        manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        # Requirement 3: 16T stays unobserved and frequency recording is intact.
        self.assertIn("observer unavailable", manifest["threads"]["observer"]["caveat"])
        self.assertTrue(manifest["threads"]["frequency"]["rows"]["16"]["unobserved"])
        self.assertEqual(manifest["threads"]["frequency"]["rows"]["16"]["samples"], ["run0-small-16t.freq.csv"])

        # Requirement 1 & 2: quiet_cell recorded in manifest and sidecar, services stopped and restored.
        qc = manifest["quiet_cell"]
        self.assertEqual(qc["job_id"], "9001")
        self.assertTrue(qc["ram_stage"]["enabled"])
        self.assertTrue(qc["ram_stage"]["cleaned"])
        self.assertGreater(qc["ram_stage"]["peak_bytes"], 0)
        self.assertEqual(
            [(s["unit"], s["stop_status"], s["restore_status"]) for s in qc["services"]],
            [("kache.service", "stopped", "restored"), ("docker.service", "stopped", "restored")],
        )
        self.assertEqual(json.loads((run_dir / "quiet.json").read_text()), qc)
        self.assertEqual(
            read_systemctl_log(ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )

        # Report page carries the 1-line quiet-cell summary and points raw data at data/results/...
        report_text = (run_dir / "report.md").read_text()
        self.assertIn("- quiet cell: RAM stage `", report_text)
        self.assertIn("`kache.service` (stopped -> restored)", report_text)
        self.assertIn("`docker.service` (stopped -> restored)", report_text)
        self.assertIn(f"- raw data: `data/results/evo2-fake-16c/tiny/{run_dir.name}/`", report_text)

        # Manifest validates cleanly.
        descriptor.set_root(camp)
        self.assertEqual(validate_run.validate(run_dir / "run.yaml", check_git=False), [])

    def test_record_run_over_8gib_budget_fails_closed_restores_and_cleans_ram(self):
        ram_root = self.root / "bench-ram"
        ram_root.mkdir()
        ctl_bin, ctl_log = make_fake_systemctl(self.root)
        camp, lib = self._build_fake_16t_campaign(self.root / "campaign/data/results")

        env_patch = {
            "SLURM_JOB_ID": "9002",
            "CAMPAIGN_QUIET_CELL": "1",
            "CAMPAIGN_BENCH_RAM_ROOT": str(ram_root),
            "CAMPAIGN_BENCH_RAM_MAX_BYTES": "64",
            "CAMPAIGN_QUIET_SYSTEMCTL": str(ctl_bin),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(record_run, "online_cpus", return_value=set(range(16))), \
             mock.patch.object(record_run, "l3_domain", side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \
             mock.patch.object(record_run, "require_boost_disabled", return_value=None):
            with self.assertRaises(SystemExit) as ctx:
                record_run.main(
                    ["evo2-fake-16c", "tiny", "--checkout", str(lib), "--allow-local-commits", "--no-publish"],
                    root=camp,
                )
        self.assertIn("tmpfs limit", str(ctx.exception))
        self.assertFalse((ram_root / "9002").exists())
        self.assertFalse((camp / "data/results").exists())
        self.assertEqual(
            read_systemctl_log(ctl_log),
            [
                ["--user", "stop", "kache.service"],
                ["--user", "stop", "docker.service"],
                ["--user", "start", "kache.service"],
                ["--user", "start", "docker.service"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
