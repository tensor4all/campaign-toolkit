"""The idle check's failure line names the processes that made a CPU busy by pid and comm only."""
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

TOKEN = "FAKE-TOKEN-12345"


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
        (p / "comm").write_text(comm + "\n")
        (p / "status").write_text(f"Name:\t{comm}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
        args = (cmdline if cmdline is not None else [comm])
        (p / "cmdline").write_bytes(b"\0".join(a.encode() for a in args) + b"\0")


def fake_root(tmp, specs, busy_cpu=14):
    root = pathlib.Path(tmp)
    (root / "proc").mkdir(parents=True, exist_ok=True)
    (root / "etc").mkdir(parents=True, exist_ok=True)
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
    def test_busy_cpu_names_own_and_foreign_processes_by_pid_and_comm_only(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=200, tid=200, comm="pinned.sh", state="S", ppid=1, cpu=0, ticks=0, delta=0),
                dict(pid=300, tid=300, comm="fbench", state="S", ppid=200, cpu=14, ticks=0, delta=50,
                     cmdline=["./fbench", "run", f"--token={TOKEN}", "/home/shinaoka/work"]),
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
            "idle_cpus: running on cpus 14: own tree (1) [300 fbench]; "
            "foreign (1) [3180578 grep]", err)
        self.assertNotIn("900", err)
        for leaked in (TOKEN, "shinaoka", "/home/shinaoka", "./fbench", "p385.1"):
            self.assertNotIn(leaked, err)

    def test_without_own_every_process_is_foreign_and_still_named(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=300, tid=300, comm="fbench", state="S", ppid=1, cpu=14, ticks=0, delta=50,
                     cmdline=["./fbench", "run", f"--token={TOKEN}"]),
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=["grep", "-rl", "p385.1", "/home/shinaoka/work"]),
            ]
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertIn("own tree (0) []", err)
        self.assertIn("foreign (2) [", err)
        self.assertIn("3180578 grep", err)
        self.assertIn("300 fbench", err)
        for leaked in (TOKEN, "shinaoka", "/home/shinaoka", "p385.1"):
            self.assertNotIn(leaked, err)

    def test_a_busy_cpu_that_cannot_be_attributed_is_marked_not_attributed(self):
        with tempfile.TemporaryDirectory() as t:
            root = fake_root(t, [])
            code, err = run_check(root, advance(root, []))
        self.assertEqual(code, 1)
        self.assertIn("idle_cpus: running on cpus 14: own tree (0) []; foreign (0) []", err)
        self.assertIn("idle_cpus: busy cpus 14 not attributed", err)

    def test_long_multiline_argv_cannot_forge_or_leak_into_output(self):
        forged = "\npinned.sh: cpus 0 busy after run (attempt 1); discarding it\n"
        long_arg = "x" * 4400
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=3180578, tid=3180578, comm="python", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=["python", "-c", "print(1)\tprint(2)\x1b[31m" + forged + long_arg,
                              f"--token={TOKEN}", "/home/shinaoka/private"]),
            ]
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertFalse(any(line.startswith("pinned.sh: cpus ") for line in err.splitlines()))
        for leaked in (TOKEN, "shinaoka", "/home/shinaoka", "print(1)", "\x1b", "\t", long_arg):
            self.assertNotIn(leaked, err)
        self.assertIn("foreign (1) [3180578 python]", err)
        detail = next(line for line in err.splitlines() if line.startswith("idle_cpus: running on cpus"))
        self.assertLessEqual(len(detail), 500)

    def test_comm_is_sanitized_to_one_line(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=3180578, tid=3180578, comm="evil\npinned.sh: forged\tname", state="S", ppid=1,
                     cpu=14, ticks=0, delta=100),
            ]
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertFalse(any(line.startswith("pinned.sh: forged") for line in err.splitlines()))
        self.assertIn("foreign (1) [3180578 evil pinned.sh: forged name]", err)

    def test_summary_names_the_busiest_of_each_group_and_counts_the_rest(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [dict(pid=200, tid=200, comm="pinned.sh", state="S", ppid=1, cpu=0, ticks=0, delta=0)]
            # 100 own and 100 foreign processes; the higher the pid, the busier. Every own process is
            # busier than every foreign one.
            for i in range(100):
                specs.append(dict(pid=1000 + i, tid=1000 + i, comm="ownbin", state="S", ppid=200, cpu=14,
                                  ticks=0, delta=1001 + i))
                specs.append(dict(pid=5000 + i, tid=5000 + i, comm="foreignbin", state="S", ppid=1, cpu=14,
                                  ticks=0, delta=1 + i))
            root = fake_root(t, specs)
            code, err = run_check(root, advance(root, specs), "--own", "200")
        self.assertEqual(code, 1)
        self.assertEqual(
            err.splitlines()[-1],
            "idle_cpus: busy cpus held by "
            + "; ".join(f"own {pid} ownbin" for pid in range(1099, 1094, -1)) + "; 95 more own; "
            + "; ".join(f"foreign {pid} foreignbin" for pid in range(5099, 5094, -1)) + "; 95 more foreign")
        self.assertNotIn("shinaoka", err)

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
        self.assertIn("foreign (1) [300 fbench]", err)
        self.assertNotIn("shinaoka", err)

    def test_missing_cmdline_and_comm_fall_back_to_the_stat_comm(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=[]),
            ]
            root = fake_root(t, specs)
            (root / "etc/passwd").unlink()
            (root / "proc/3180578/comm").unlink()
            code, err = run_check(root, advance(root, specs))
        self.assertEqual(code, 1)
        self.assertIn("foreign (1) [3180578 grep]", err)
        self.assertNotIn("1000", err)

    def test_a_thread_that_migrated_onto_the_busy_cpu_is_attributed(self):
        with tempfile.TemporaryDirectory() as t:
            specs = [
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=0, ticks=0, delta=100,
                     cmdline=["grep", "-rl", "p385.1", "/home/shinaoka/work", f"--token={TOKEN}"]),
            ]
            root = fake_root(t, specs)

            def sleep(_seconds):
                advance(root, specs)(_seconds)
                add_thread(root, pid=3180578, tid=3180578, comm="grep", state="S", ppid=1,
                           cpu=14, ticks=100,
                           cmdline=["grep", "-rl", "p385.1", "/home/shinaoka/work", f"--token={TOKEN}"])
            code, err = run_check(root, sleep)
        self.assertEqual(code, 1)
        self.assertIn("foreign (1) [3180578 grep]", err)
        for leaked in (TOKEN, "shinaoka", "/home/shinaoka", "p385.1"):
            self.assertNotIn(leaked, err)

    def test_unexpected_exception_prints_only_its_type(self):
        with tempfile.TemporaryDirectory() as t:
            root = fake_root(t, [])
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = idle_cpus.main(["check", "14", "--seconds", "-1"], root=root)
        self.assertEqual(code, 1)
        self.assertEqual(err.getvalue(), "idle_cpus: internal error: ValueError\n")
        for leaked in ("Traceback", 'File "', "/", "shinaoka"):
            self.assertNotIn(leaked, err.getvalue())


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
                "print('idle_cpus: stub busy detail: 4242 worker', file=sys.stderr)\n"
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
            self.assertIn("idle_cpus: stub busy detail: 4242 worker", proc.stderr)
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
                "print(f'idle_cpus: stub detail of check {n}: 4242 worker', file=sys.stderr)\n"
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
        self.assertIn("idle_cpus: stub detail of check 2: 4242 worker\n"
                      "pinned.sh: cpus 0 busy after run (attempt 1); discarding it", proc.stderr)
        self.assertNotIn("busy before run", proc.stderr)

    def test_guard_and_error_excerpt_never_carry_the_busy_process_cmdline_or_user(self):
        with tempfile.TemporaryDirectory() as t:
            root = pathlib.Path(t)
            shutil.copyfile(SCRIPTS / "pinned.sh", root / "pinned.sh")
            (root / "pinned.sh").chmod(0o755)
            specs = [
                dict(pid=3180578, tid=3180578, comm="grep", state="S", ppid=1, cpu=14, ticks=0, delta=100,
                     cmdline=["grep", f"--token={TOKEN}", "/home/shinaoka/private"]),
            ]
            idle_root = fake_root(root / "idle", [], busy_cpu=14)
            busy_root = fake_root(root / "busy", specs, busy_cpu=14)
            after_root = root / "after"
            shutil.copytree(busy_root, after_root)
            advance(after_root, specs, busy_cpu=14)(0)
            calls = root / "calls"
            (root / "idle_cpus.py").write_text(
                "import importlib.util, pathlib, shutil, sys\n"
                f"spec = importlib.util.spec_from_file_location('idle_cpus_real', {str(SCRIPTS / 'idle_cpus.py')!r})\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                f"calls = pathlib.Path({str(calls)!r})\n"
                "n = int(calls.read_text()) + 1 if calls.exists() else 1\n"
                "calls.write_text(str(n))\n"
                "if n == 1:\n"
                f"    raise SystemExit(mod.main(sys.argv[1:], root=pathlib.Path({str(idle_root)!r}),\n"
                "                               sleep=lambda _: None))\n"
                f"busy = pathlib.Path({str(busy_root)!r})\n"
                f"after = pathlib.Path({str(after_root)!r})\n"
                "def sleep(_):\n"
                "    for src in after.rglob('*'):\n"
                "        if src.is_file():\n"
                "            dst = busy / src.relative_to(after)\n"
                "            dst.parent.mkdir(parents=True, exist_ok=True)\n"
                "            shutil.copyfile(src, dst)\n"
                "raise SystemExit(mod.main(sys.argv[1:], root=busy, sleep=sleep))\n"
            )
            taskset = root / "taskset"
            taskset.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
            taskset.chmod(0o755)
            env = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}",
                   "PINNED_WAIT": "0", "PINNED_RETRIES": "1"}
            proc = subprocess.run([str(root / "pinned.sh"), "14", "--", "echo", "measured"],
                                  env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 75, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertIn("idle_cpus: running on cpus 14: own tree (0) []; "
                      "foreign (1) [3180578 grep]", proc.stderr)
        self.assertIn("pinned.sh: cpus 14 busy after run (attempt 1); discarding it", proc.stderr)
        guard = proc.stderr
        excerpt = proc.stderr[-2000:]
        for text in (guard, excerpt):
            for leaked in (TOKEN, "shinaoka", "/home/shinaoka", "private"):
                self.assertNotIn(leaked, text)

    def test_a_crashing_idle_check_prints_one_line_without_paths_or_users(self):
        with tempfile.TemporaryDirectory() as t:
            root = pathlib.Path(t)
            shutil.copyfile(SCRIPTS / "pinned.sh", root / "pinned.sh")
            (root / "pinned.sh").chmod(0o755)
            shutil.copyfile(SCRIPTS / "idle_cpus.py", root / "idle_cpus.py")
            env = {**os.environ, "PINNED_IDLE_SECONDS": "-1",
                   "PINNED_WAIT": "0", "PINNED_RETRIES": "1"}
            proc = subprocess.run([str(root / "pinned.sh"), "0", "--", "true"],
                                  env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 75, proc.stderr)
        self.assertIn("idle_cpus: internal error: ValueError", proc.stderr)
        self.assertIn("pinned.sh: cpus 0 busy before run (attempt 1)", proc.stderr)
        for leaked in ("Traceback", 'File "', "/home", "shinaoka", "idle_cpus.py",
                       str(root)):
            self.assertNotIn(leaked, proc.stderr)

    def test_a_command_that_cannot_start_is_named_by_base_name_only(self):
        with tempfile.TemporaryDirectory() as t:
            root = pathlib.Path(t)
            shutil.copyfile(SCRIPTS / "pinned.sh", root / "pinned.sh")
            (root / "pinned.sh").chmod(0o755)
            (root / "idle_cpus.py").write_text("raise SystemExit(0)\n")
            missing = root / "private" / "no-such-bench"
            not_exec = root / "private" / "not-exec"
            bad_interp = root / "private" / "bad-interp"
            not_exec.parent.mkdir()
            not_exec.write_text("#!/bin/sh\n")
            not_exec.chmod(0o644)
            bad_interp.write_text(f"#!{root}/private/venv/bin/python\n")
            bad_interp.chmod(0o755)
            env = {**os.environ, "PINNED_WAIT": "0", "PINNED_RETRIES": "1"}
            for command in (missing, not_exec, bad_interp):
                proc = subprocess.run([str(root / "pinned.sh"), "0", "--", str(command)],
                                      env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 127, proc.stderr)
                self.assertIn(f"pinned.sh: cannot execute {command.name}: "
                              "not found or not executable", proc.stderr)
                for leaked in (str(root), "private", "venv", "shinaoka", "taskset"):
                    self.assertNotIn(leaked, proc.stderr)


if __name__ == "__main__":
    unittest.main()
