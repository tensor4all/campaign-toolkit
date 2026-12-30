"""The idle check's failure line names the processes that made a CPU busy, from a fixed fake /proc."""
import contextlib
import importlib.util
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"
spec = importlib.util.spec_from_file_location("idle_cpus_attribution", SCRIPTS / "idle_cpus.py")
idle_cpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(idle_cpus)


def stat_text(comm, state, ppid, cpu, ticks):
    f = ["0"] * 50
    f[0], f[1], f[11], f[36] = state, str(ppid), str(ticks), str(cpu)
    return f"1 ({comm}) " + " ".join(f) + "\n"


def add_thread(root, pid, tid, comm, state, ppid, cpu, ticks, uid=1000, cmdline=None):
    d = root / "proc" / str(pid) / "task" / str(tid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "stat").write_text(stat_text(comm, state, ppid, cpu, ticks))
    if tid == pid:
        p = root / "proc" / str(pid)
        (p / "stat").write_text(stat_text(comm, state, ppid, cpu, ticks))
        (p / "status").write_text(f"Name:\t{comm}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
        args = (cmdline if cmdline is not None else [comm])
        (p / "cmdline").write_bytes(b"\0".join(a.encode() for a in args) + b"\0")


def fake_root(tmp, specs, busy_cpu=14):
    root = pathlib.Path(tmp)
    (root / "proc").mkdir()
    (root / "etc").mkdir()
    (root / "etc/passwd").write_text("shinaoka:x:1000:1000::/home/shinaoka:/bin/bash\n")
    (root / "proc/stat").write_text(
        "cpu 0 0 0 0 0 0 0 0\n"
        f"cpu{busy_cpu} 0 0 0 100 0 0 0 0\n"
        "cpu0 0 0 0 100 0 0 0 0\n")
    for s in specs:
        add_thread(root, **{k: v for k, v in s.items() if k != "delta"})
    return root


def advance(root, specs, busy_cpu=14):
    def sleep(_seconds):
        (root / "proc/stat").write_text(
            "cpu 0 0 0 0 0 0 0 0\n"
            f"cpu{busy_cpu} 50 0 0 100 0 0 0 0\n"
            "cpu0 0 0 0 100 0 0 0 0\n")
        for s in specs:
            fields = {k: v for k, v in s.items() if k != "delta"}
            add_thread(root, **dict(fields, ticks=s["ticks"] + s.get("delta", 0)))
    return sleep


def run_check(root, sleep, *args):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code = idle_cpus.main(["check", "14", "--seconds", "0", *args], root=root, sleep=sleep)
    return code, err.getvalue()


class AttributionTest(unittest.TestCase):
    def test_busy_cpu_names_own_and_foreign_processes_with_pid_user_and_cmdline(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=200, tid=200, comm="pinned.sh", state="S", ppid=1, cpu=0, ticks=0, delta=0),
                dict(pid=300, tid=300, comm="fbench", state="S", ppid=200, cpu=14, ticks=0, delta=50,
                     cmdline=["./fbench", "run"]),
                # The grep slept at the instant the after snapshot was taken, but it used CPU 14
                # during the window: it must still be named (#220).
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=["grep", "-rl", "p385.1", "/home/shinaoka/work"]),
                dict(pid=900, tid=900, comm="idle", state="S", ppid=1, cpu=0, ticks=0, delta=100),
            ]
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs), "--own", "200")
        self.assertEqual(code, 1)
        self.assertIn("idle_cpus: busy CPUs [14]", err)
        self.assertIn(
            "idle_cpus: running on cpus 14: own tree (1) [300 shinaoka: ./fbench run]; "
            "foreign (1) [3180578 shinaoka: grep -rl p385.1 /home/shinaoka/work]", err)
        self.assertNotIn("900", err)

    def test_without_own_every_process_is_foreign_and_still_named(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=300, tid=300, comm="fbench", state="S", ppid=1, cpu=14, ticks=0, delta=50,
                     cmdline=["./fbench", "run"]),
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=["grep", "-rl", "p385.1", "/home/shinaoka/work"]),
            ]
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertIn("own tree (0) []", err)
        self.assertIn("foreign (2) [", err)
        self.assertIn("3180578 shinaoka: grep -rl p385.1 /home/shinaoka/work", err)
        self.assertIn("300 shinaoka: ./fbench run", err)

    def test_a_busy_cpu_that_cannot_be_attributed_is_marked_not_attributed(self):
        with tempfile.TemporaryDirectory() as t:
            root = fake_root(t, [])
            code, err = run_check(root, advance(root, []))
        self.assertEqual(code, 1)
        self.assertIn("idle_cpus: running on cpus 14: own tree (0) []; foreign (0) []", err)
        self.assertIn("idle_cpus: busy cpus 14 not attributed", err)

    def test_long_multiline_argv_is_sanitized_capped_and_keeps_pid_and_user_in_the_tail(self):
        forged = "\npinned.sh: cpus 0 busy after run (attempt 1); discarding it\n"
        long_arg = "x" * 4400
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=3180578, tid=3180578, comm="python", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=["python", "-c", "print(1)\tprint(2)\x1b[31m" + forged + long_arg]),
            ]
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertFalse(any(line.startswith("pinned.sh: cpus ") for line in err.splitlines()))
        self.assertIn("print(1) print(2) [31m", err)
        self.assertNotIn("\x1b", err)
        self.assertNotIn("\t", err)
        self.assertIn("...", err)
        detail = next(line for line in err.splitlines() if line.startswith("idle_cpus: running on cpus"))
        self.assertLessEqual(len(detail), 500)
        tail = err[-2000:]
        self.assertIn("3180578", tail)
        self.assertIn("shinaoka", tail)

    def test_summary_names_the_busiest_of_each_group_and_counts_the_rest(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [dict(pid=200, tid=200, comm="pinned.sh", state="S", ppid=1, cpu=0, ticks=0, delta=0)]
            # 100 own and 100 foreign processes; the higher the pid, the busier. Every own process is
            # busier than every foreign one.
            for i in range(100):
                specs.append(dict(pid=1000 + i, tid=1000 + i, comm="own", state="S", ppid=200, cpu=14,
                                  ticks=0, delta=1001 + i))
                specs.append(dict(pid=5000 + i, tid=5000 + i, comm="other", state="S", ppid=1, cpu=14,
                                  ticks=0, delta=1 + i))
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs), "--own", "200")
        self.assertEqual(code, 1)
        self.assertEqual(
            err.splitlines()[-1],
            "idle_cpus: busy cpus held by "
            + "; ".join(f"own {pid} shinaoka" for pid in range(1099, 1094, -1)) + "; 95 more own; "
            + "; ".join(f"foreign {pid} shinaoka" for pid in range(5099, 5094, -1)) + "; 95 more foreign")

    def test_summary_at_the_limit_has_no_more_count(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [dict(pid=5000 + i, tid=5000 + i, comm="other", state="S", ppid=1, cpu=14,
                          ticks=0, delta=1 + i) for i in range(idle_cpus.SUMMARY_LIMIT)]
            root = fake_root(t, specs)
            _code, err = run_check(root, advance(root, specs))
        summary = err.splitlines()[-1]
        self.assertEqual(summary.count("foreign "), idle_cpus.SUMMARY_LIMIT)
        self.assertNotIn("more", summary)

    def test_non_utf8_passwd_does_not_crash_the_check(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [dict(pid=300, tid=300, comm="fbench", state="S", ppid=1, cpu=14, ticks=0, delta=50)]
            root = fake_root(t, specs)
            (root / "etc/passwd").write_bytes(
                b"jos\xe9:x:1001:1001:Jos\xe9:/home/jose:/bin/bash\n"
                b"shinaoka:x:1000:1000::/home/shinaoka:/bin/bash\n")
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertIn("foreign (1) [300 shinaoka: fbench]", err)

    def test_missing_cmdline_falls_back_to_comm_and_missing_passwd_to_uid(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=[]),
            ]
            root = fake_root(t, specs)
            (root / "etc/passwd").unlink()
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertIn("foreign (1) [3180578 1000: grep]", err)

    def test_a_thread_that_migrated_onto_the_busy_cpu_is_attributed(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=0, ticks=0, delta=100,
                     cmdline=["grep", "-rl", "p385.1", "/home/shinaoka/work"]),
            ]
            root = fake_root(t, specs)

            def sleep(_seconds):
                advance(root, specs)(_seconds)
                add_thread(root, pid=3180578, tid=3180578, comm="grep", state="S", ppid=1,
                           cpu=14, ticks=100,
                           cmdline=["grep", "-rl", "p385.1", "/home/shinaoka/work"])
            code, err = run_check(root, sleep)
        self.assertEqual(code, 1)
        self.assertIn("foreign (1) [3180578 shinaoka: grep -rl p385.1 /home/shinaoka/work]", err)


@unittest.skipUnless(sys.platform.startswith("linux") and os.access("/proc/stat", os.R_OK),
                     "pinned.sh idle gate needs Linux /proc/stat")
class PinnedIdleCheckTest(unittest.TestCase):
    def test_idle_check_stderr_is_surfaced_and_own_pids_are_passed(self):
        with tempfile.TemporaryDirectory() as t:
            root = pathlib.Path(t)
            shutil.copyfile(SCRIPTS / "pinned.sh", root / "pinned.sh")
            (root / "pinned.sh").chmod(0o755)
            args_file = root / "idle_args"
            (root / "idle_cpus.py").write_text(
                "import pathlib, sys\n"
                f"pathlib.Path({str(args_file)!r}).write_text('\\n'.join(sys.argv[1:]))\n"
                "print('idle_cpus: stub busy detail: 4242 alice: worker', file=sys.stderr)\n"
                "raise SystemExit(1)\n"
            )
            taskset = root / "taskset"
            taskset.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
            taskset.chmod(0o755)
            env = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}",
                   "PINNED_WAIT": "0", "PINNED_RETRIES": "1"}
            proc = subprocess.run([str(root / "pinned.sh"), "0", "--", "true"],
                                  env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 75, proc.stderr)
            self.assertIn("idle_cpus: stub busy detail: 4242 alice: worker", proc.stderr)
            self.assertIn("pinned.sh: cpus 0 busy before run (attempt 1)", proc.stderr)
            args = args_file.read_text().splitlines()
            self.assertIn("--own", args)
            own = [args[i + 1] for i, arg in enumerate(args) if arg == "--own"]
            self.assertEqual(len(own), 2)
            self.assertTrue(all(value.isdigit() for value in own))

    def test_idle_check_output_of_a_failed_after_run_check_is_surfaced(self):
        with tempfile.TemporaryDirectory() as t:
            root = pathlib.Path(t)
            shutil.copyfile(SCRIPTS / "pinned.sh", root / "pinned.sh")
            (root / "pinned.sh").chmod(0o755)
            # Idle before the run (first call), busy after it (second call).
            (root / "idle_cpus.py").write_text(
                "import pathlib, sys\n"
                f"calls = pathlib.Path({str(root / 'calls')!r})\n"
                "n = len(calls.read_text()) + 1 if calls.exists() else 1\n"
                "calls.write_text('x' * n)\n"
                "print(f'idle_cpus: stub detail of check {n}: 4242 alice: worker', file=sys.stderr)\n"
                "raise SystemExit(0 if n == 1 else 1)\n"
            )
            taskset = root / "taskset"
            taskset.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
            taskset.chmod(0o755)
            env = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}",
                   "PINNED_WAIT": "0", "PINNED_RETRIES": "1"}
            proc = subprocess.run([str(root / "pinned.sh"), "0", "--", "echo", "measured"],
                                  env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 75, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertIn("idle_cpus: stub detail of check 2: 4242 alice: worker\n"
                      "pinned.sh: cpus 0 busy after run (attempt 1); discarding it", proc.stderr)
        self.assertNotIn("busy before run", proc.stderr)


if __name__ == "__main__":
    unittest.main()
