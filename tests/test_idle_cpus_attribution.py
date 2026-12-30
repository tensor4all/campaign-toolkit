"""The idle check's failure line names the processes that made a CPU busy, from a fixed fake /proc."""
import contextlib
import importlib.util
import io
import pathlib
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

    def test_a_busy_cpu_that_cannot_be_attributed_keeps_the_empty_foreign_list(self):
        with tempfile.TemporaryDirectory() as t:
            root = fake_root(t, [])
            code, err = run_check(root, advance(root, []))
        self.assertEqual(code, 1)
        self.assertIn("idle_cpus: running on cpus 14: own tree (0) []; foreign (0) []", err)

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


if __name__ == "__main__":
    unittest.main()
