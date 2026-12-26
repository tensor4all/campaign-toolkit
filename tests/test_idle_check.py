"""Fixed-input tests for the post-window neighbour verdict of idle_cpus.py."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shlex
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("idle_cpus", ROOT / "benchmarks/scripts/idle_cpus.py")
idle_cpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(idle_cpus)


def stat_line(cpu, user, idle):
    return f"cpu{cpu} {user} 0 0 {idle} 0 0 0 0 0 0\n"


def write_proc_stat(root, cpus):
    proc = root / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "stat").write_text("".join(cpus), encoding="utf-8")


def write_pid_stat(root, pid, ppid, cpu):
    proc = root / "proc" / str(pid)
    proc.mkdir(parents=True, exist_ok=True)
    after = f"S {ppid} " + "0 " * 9 + f"{cpu} 0 0 0"
    (proc / "stat").write_text(f"{pid} (fake) {after}\n", encoding="utf-8")


def write_pid_tree(root, cpus):
    write_pid_stat(root, 100, 1, cpus.get(100, 1000))
    write_pid_stat(root, 101, 100, cpus.get(101, 1000))


def make_script(path, fixture):
    path.write_text("#!/bin/sh\ncat " + shlex.quote(str(fixture)) + "\n", encoding="utf-8")
    path.chmod(0o755)


def make_fixture(root, name, text):
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


class IdleCheckPostWindowTest(unittest.TestCase):
    def run_case(self, *, busy_pct, squeue_lines, sacct_lines, own_cpu_jiffies=0,
                 slurm_job_id="4309", seconds=1.0):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        proc_root = tmp / "fake_root"
        write_proc_stat(proc_root, [stat_line(c, 1000, 1000) for c in range(4)])
        write_pid_tree(proc_root, {100: 1000, 101: 1000})
        busy = int(round(busy_pct))
        after = [
            stat_line(c, 1000 + (busy if c == 1 else 0), 1000 + (100 - busy if c == 1 else 100))
            for c in range(4)
        ]
        stat_after = "".join(after)

        def sleeper(_secs):
            (proc_root / "proc" / "stat").write_text(stat_after, encoding="utf-8")
            write_pid_tree(proc_root, {100: 1000 + own_cpu_jiffies, 101: 1000})

        squeue_fixture = make_fixture(tmp, "squeue.txt", "\n".join(squeue_lines))
        sacct_fixture = make_fixture(tmp, "sacct.txt", "\n".join(sacct_lines))
        squeue_cmd = tmp / "fake-squeue"
        sacct_cmd = tmp / "fake-sacct"
        make_script(squeue_cmd, squeue_fixture)
        make_script(sacct_cmd, sacct_fixture)

        record_path = tmp / "cell.json"
        record_path.write_text('{"existing": true}\n', encoding="utf-8")
        argv = [
            "check", "0,1",
            "--phase", "post",
            "--seconds", str(seconds),
            "--max-busy", "0.05",
            "--slurm-job-id", slurm_job_id,
            "--pid-tree-root", "100",
            "--record-json", str(record_path),
            "--squeue-cmd", str(squeue_cmd),
            "--sacct-cmd", str(sacct_cmd),
        ]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = idle_cpus.main(argv, root=proc_root, sleep=sleeper)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        return rc, err.getvalue(), record, tmp

    def time_window(self, start_offset=-60, end_offset=60):
        now = time.time()
        fmt = "%Y-%m-%dT%H:%M:%S"
        start = datetime.fromtimestamp(now + start_offset).strftime(fmt)
        end = datetime.fromtimestamp(now + end_offset).strftime(fmt)
        return start, end

    def test_quiet_post_is_ok(self):
        rc, err, record, _ = self.run_case(busy_pct=0, squeue_lines=[], sacct_lines=[])
        self.assertEqual(rc, 0)
        self.assertIn("idle_check(post):", err)
        self.assertIn("post=ok", err)
        self.assertEqual(record["post"], "ok")
        self.assertEqual(record["post_window"]["post"], "ok")
        self.assertTrue(record["existing"])

    def test_neighbour_overlap_after_our_job_exits_is_excluded_with_job_id(self):
        start, end = self.time_window(-120, -30)
        neighbour_start, _ = self.time_window(-30, 60)
        rc, err, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[f"999|other|RUNNING|{neighbour_start}|N/A"],
            sacct_lines=[f"4309.batch|me|COMPLETED|{start}|{end}"],
            own_cpu_jiffies=0,
        )
        self.assertEqual(rc, 0)
        self.assertIn("post=excluded", err)
        self.assertIn("neighbour_job_id=999", err)
        self.assertIn("own_pid_tree_cpu_pct=", err)
        self.assertEqual(record["post"], "excluded")
        pw = record["post_window"]
        self.assertEqual(pw["neighbour_job_id"], "999")
        self.assertEqual(pw["neighbour_user"], "other")
        self.assertEqual(pw["neighbour_state"], "RUNNING")
        self.assertIn("own_pid_tree_cpu_pct", pw)
        self.assertTrue(record["existing"])

    def test_own_cell_overlap_and_own_load_stay_failed(self):
        start, end = self.time_window(-120, -30)
        rc, err, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[f"4309|me|RUNNING|{start}|N/A"],
            sacct_lines=[],
            own_cpu_jiffies=0,
        )
        self.assertEqual(rc, 1)
        self.assertIn("post=failed", err)
        self.assertIn("reason=own_cell_overlap", err)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(record["post_window"]["reason"], "own_cell_overlap")

        # Our own PID tree using more than the ceiling over the window also fails,
        # even when an identified neighbour job is present.
        neighbour_start, _ = self.time_window(-30, 60)
        rc2, err2, record2, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[f"999|other|RUNNING|{neighbour_start}|N/A"],
            sacct_lines=[f"4309.batch|me|COMPLETED|{start}|{end}"],
            own_cpu_jiffies=10,
        )
        self.assertEqual(rc2, 1)
        self.assertIn("reason=own_cell_overlap", err2)
        self.assertEqual(record2["post"], "failed")
        self.assertEqual(record2["post_window"]["reason"], "own_cell_overlap")

    def test_unidentified_neighbour_stays_failed(self):
        start, _ = self.time_window()
        rc, err, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[f"999||RUNNING|{start}|N/A"],
            sacct_lines=[],
            own_cpu_jiffies=0,
        )
        self.assertEqual(rc, 1)
        self.assertIn("post=failed", err)
        self.assertIn("reason=neighbour_unidentified", err)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(record["post_window"]["reason"], "neighbour_unidentified")

    def test_bare_excluded_record_is_refused(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bare = tmp / "bare.json"
        bare.write_text('{"post": "excluded"}\n', encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = idle_cpus.main(["validate-record", str(bare)])
        self.assertEqual(rc, 1)
        self.assertIn("POST_RECORD_REFUSED", err.getvalue())
        ok, reason = idle_cpus.validate_record({"post": "excluded", "neighbour_job_id": "999",
                                                "own_pid_tree_cpu_pct": 0.0})
        self.assertEqual((ok, reason), (True, None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
