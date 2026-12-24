"""Offline unit tests for the Slurm job-side quiet-cell harness.

Every test uses fake directories and fake `systemctl` / `sbatch` / `ssh` executables —
nothing here touches real host paths, real systemd units, or host settings.
"""
import json
import os
import pathlib
import shlex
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
    declarations,
    descriptor,
    jsonschema_lite,
    publish_report,
    quiet_cell,
    record_run,
    report_run,
    run_state,
    validate_run,
)

BENCH_RAM_SH = TOOLKIT / "scripts/bench_ram.sh"
KACHE_REPRO_FIXTURES = TOOLKIT / "tests/fixtures/quiet_cell_kache_false_negative"


def make_fake_systemctl(
    directory: pathlib.Path,
    *,
    fail_calls=(),
    initial_states: dict[str, str] | None = None,
    post_start_states: dict[str, str] | None = None,
):
    """Create a stateful executable fake `systemctl` supporting stop/start/is-active."""
    log_path = directory / "systemctl.log"
    state_path = directory / "systemctl.state.json"
    init_map = {"kache.service": "active", "docker.service": "active"}
    if initial_states:
        init_map.update(initial_states)
    state_path.write_text(json.dumps(init_map))
    post_map = json.dumps(post_start_states or {})
    script = directory / "fake-systemctl"
    fail_list = json.dumps(list(fail_calls))
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        f"state_file = pathlib.Path({str(state_path)!r})\n"
        f"fails = set(tuple(x) for x in json.loads({fail_list!r}))\n"
        f"post_states = json.loads({post_map!r})\n"
        "args = sys.argv[1:]\n"
        "with log.open('a') as handle:\n"
        "    handle.write(json.dumps(args) + '\\n')\n"
        "state = json.loads(state_file.read_text()) if state_file.exists() else {}\n"
        "if tuple(args) in fails:\n"
        "    if len(args) >= 3 and args[1] == 'is-active':\n"
        "        sys.stdout.write('failed\\n')\n"
        "        sys.exit(3)\n"
        "    sys.stderr.write(f'fake failure for {\" \".join(args)}\\n')\n"
        "    sys.exit(1)\n"
        "if len(args) == 3 and args[0] == '--user':\n"
        "    action, unit = args[1], args[2]\n"
        "    if action == 'stop':\n"
        "        state[unit] = 'inactive'\n"
        "        state_file.write_text(json.dumps(state))\n"
        "        sys.exit(0)\n"
        "    if action == 'start':\n"
        "        state[unit] = post_states.get(unit, 'active')\n"
        "        state_file.write_text(json.dumps(state))\n"
        "        sys.exit(0)\n"
        "    if action == 'is-active':\n"
        "        cur = state.get(unit, 'inactive')\n"
        "        sys.stdout.write(cur + '\\n')\n"
        "        sys.exit(0 if cur == 'active' else 3)\n"
        "sys.exit(0)\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script, log_path


def read_systemctl_log(log_path: pathlib.Path) -> list[list[str]]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]


ORIG_DEFAULT_MOUNTS_FILE = quiet_cell.DEFAULT_MOUNTS_FILE


def install_fake_mounts(testcase: unittest.TestCase) -> pathlib.Path:
    """Install a deterministic synthetic mounts table in `testcase.root` for in-process and subprocess runs."""
    mounts_file = testcase.root / "_test_mounts"
    mounts_file.write_text("/dev/fake0 / ext4 rw,relatime 0 0\n")
    site_dir = testcase.root / "_test_site"
    site_dir.mkdir(exist_ok=True)
    (site_dir / "sitecustomize.py").write_text(
        "import os, pathlib\n"
        "_mounts = os.environ.get('_TEST_QUIET_CELL_MOUNTS_FILE')\n"
        "if _mounts:\n"
        "    _orig_read_text = pathlib.Path.read_text\n"
        "    def _patched_read_text(self, *args, **kwargs):\n"
        "        if str(self) == '/proc/mounts':\n"
        "            return _orig_read_text(pathlib.Path(_mounts), *args, **kwargs)\n"
        "        return _orig_read_text(self, *args, **kwargs)\n"
        "    pathlib.Path.read_text = _patched_read_text\n"
    )
    testcase.mounts_file = mounts_file
    testcase.site_dir = site_dir
    testcase.pythonpath = f"{TOOLKIT}{os.pathsep}{site_dir}"

    patch_mounts = mock.patch.object(quiet_cell, "DEFAULT_MOUNTS_FILE", str(mounts_file))
    patch_mounts.start()
    testcase.addCleanup(patch_mounts.stop)

    existing_pp = os.environ.get("PYTHONPATH")
    full_pp = f"{testcase.pythonpath}{os.pathsep}{existing_pp}" if existing_pp else testcase.pythonpath
    patch_env = mock.patch.dict(
        os.environ,
        {
            "_TEST_QUIET_CELL_MOUNTS_FILE": str(mounts_file),
            "PYTHONPATH": full_pp,
        },
        clear=False,
    )
    patch_env.start()
    testcase.addCleanup(patch_env.stop)
    return mounts_file


def make_test_ram_root(testcase: unittest.TestCase, name: str = "bench-ram") -> pathlib.Path:
    """Create a temp RAM root under `testcase.root` and mount it as `tmpfs` in `testcase.mounts_file`."""
    ram_root = testcase.root / name
    ram_root.mkdir(parents=True, exist_ok=True)
    escaped = str(ram_root.resolve()).replace(" ", r"\040")
    with testcase.mounts_file.open("a") as handle:
        handle.write(f"tmpfs {escaped} tmpfs rw,size=8G 0 0\n")
    return ram_root


EXPECTED_STOP_RESTORE_VERIFY = [
    ["--user", "stop", "kache.service"],
    ["--user", "stop", "docker.service"],
    ["--user", "start", "kache.service"],
    ["--user", "is-active", "kache.service"],
    ["--user", "start", "docker.service"],
    ["--user", "is-active", "docker.service"],
]


class QuietCellUnitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        install_fake_mounts(self)
        self.ram_root = make_test_ram_root(self)

    def test_no_hardcoded_bench_ram_outside_profile(self):
        # Without --ram-root, CAMPAIGN_BENCH_RAM_ROOT, or profile.quiet_cell.ram_root, fail closed.
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.resolve_ram_root(env={})

        # Shared evo2-zen5-16c profile is the single place declaring /bench-ram.
        evo2 = descriptor.shared_profile("evo2-zen5-16c")
        self.assertEqual(declarations.check_profile(evo2), [])
        self.assertEqual(evo2["quiet_cell"]["ram_root"], "/bench-ram")
        self.assertEqual(evo2["quiet_cell"]["max_bytes"], 8 * 1024**3)
        self.assertEqual(evo2["quiet_cell"]["user_units"], ["kache.service", "docker.service"])
        self.assertEqual(
            quiet_cell.resolve_ram_root(profile="evo2-zen5-16c", env={}),
            pathlib.Path("/bench-ram"),
        )
        # Explicit flag or env overrides profile.
        self.assertEqual(
            quiet_cell.resolve_ram_root(
                profile="evo2-zen5-16c",
                env={"CAMPAIGN_BENCH_RAM_ROOT": str(self.ram_root)},
            ),
            self.ram_root,
        )
        self.assertEqual(
            quiet_cell.resolve_ram_root(
                self.ram_root,
                profile="evo2-zen5-16c",
                env={"CAMPAIGN_BENCH_RAM_ROOT": "/ignored"},
            ),
            self.ram_root,
        )

        # Forbidden system units declared in a profile are rejected by declarations.check_profile.
        bad_prof = dict(evo2, quiet_cell={"ram_root": "/tmp/x", "user_units": ["tailscaled.service"]})
        self.assertTrue(declarations.check_profile(bad_prof))

        # Static check: no Python or shell source file in toolkit/scripts hard-codes "/bench-ram".
        for directory in (TOOLKIT / "campaign_toolkit", TOOLKIT / "scripts"):
            for path in sorted(directory.glob("*")):
                if path.suffix in (".py", ".sh") and path.is_file():
                    self.assertNotIn(
                        "/bench-ram",
                        path.read_text(),
                        f"hard-coded /bench-ram found in {path.relative_to(TOOLKIT)}",
                    )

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

    def test_ram_budget_verifies_tmpfs_and_fails_closed_on_plain_dir_or_unknown_fs(self):
        self.assertEqual(ORIG_DEFAULT_MOUNTS_FILE, "/proc/mounts")

        # 1. Plain directory on non-tmpfs filesystem fails closed via check_ram_budget and CLI.
        plain_dir = self.root / "plain-not-tmpfs"
        plain_dir.mkdir()
        plain_fs = quiet_cell.filesystem_type(plain_dir)
        self.assertEqual(plain_fs, "ext4")
        with self.assertRaises(quiet_cell.RamBudgetError) as ctx:
            quiet_cell.check_ram_budget(plain_dir, max_bytes=4096)
        self.assertIn("not tmpfs", str(ctx.exception))
        self.assertIn("ext4", str(ctx.exception))

        cli = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "check-budget",
                "--ram-root", str(plain_dir),
                "--max-bytes", "4096",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(cli.returncode, 2)
        self.assertIn("not tmpfs", cli.stderr)

        # Symlink inside tmpfs pointing to a non-tmpfs directory must also fail closed.
        sneaky_link = self.ram_root / "link-to-disk"
        sneaky_link.symlink_to(plain_dir)
        with self.assertRaises(quiet_cell.RamBudgetError) as link_ctx:
            quiet_cell.check_ram_budget(sneaky_link, max_bytes=4096)
        self.assertIn("not tmpfs", str(link_ctx.exception))

        # 2. Synthetic /proc/mounts parsing: ext4 fails, tmpfs passes, stacked mounts take last,
        # prefix boundary (/ram2 vs /ram) is respected, octal escapes work, and unreadable/empty
        # mount tables fail closed instead of silently passing.
        sub_ram = self.root / "ram"
        sub_ram2 = self.root / "ram2"
        spaced = self.root / "ram disk"
        for d in (sub_ram, sub_ram2, spaced):
            d.mkdir()
        escaped_spaced = str(spaced.resolve()).replace(" ", r"\040")
        mounts = self.root / "fake-mounts"
        mounts.write_text(
            "rootfs / rootfs rw 0 0\n"
            "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
            f"systemd-1 {sub_ram.resolve()} autofs rw 0 0\n"
            f"tmpfs {sub_ram.resolve()} tmpfs rw,size=8G 0 0\n"
            f"tmpfs {escaped_spaced} tmpfs rw,size=8G 0 0\n"
        )
        self.assertEqual(quiet_cell.filesystem_type(sub_ram, mounts_file=mounts), "tmpfs")
        self.assertEqual(quiet_cell.filesystem_type(spaced, mounts_file=mounts), "tmpfs")
        self.assertEqual(quiet_cell.filesystem_type(sub_ram2, mounts_file=mounts), "ext4")
        self.assertEqual(quiet_cell.filesystem_type(plain_dir, mounts_file=mounts), "ext4")

        ok = quiet_cell.check_ram_budget(
            sub_ram,
            max_bytes=4096,
            fs_type=lambda p: quiet_cell.filesystem_type(p, mounts_file=mounts),
        )
        self.assertEqual(ok["fs_type"], "tmpfs")

        with self.assertRaises(quiet_cell.RamBudgetError) as ext4_ctx:
            quiet_cell.check_ram_budget(
                sub_ram2,
                max_bytes=4096,
                fs_type=lambda p: quiet_cell.filesystem_type(p, mounts_file=mounts),
            )
        self.assertIn("ext4", str(ext4_ctx.exception))
        self.assertIn("not tmpfs", str(ext4_ctx.exception))

        # Stacked disk mount over tmpfs fails closed (later mount wins).
        mounts_stacked = self.root / "fake-mounts-stacked"
        mounts_stacked.write_text(
            "/dev/sda1 / ext4 rw 0 0\n"
            f"tmpfs {sub_ram.resolve()} tmpfs rw 0 0\n"
            f"/dev/sdb1 {sub_ram.resolve()} xfs rw 0 0\n"
        )
        self.assertEqual(quiet_cell.filesystem_type(sub_ram, mounts_file=mounts_stacked), "xfs")

        # Missing or empty mounts file, or empty/None fs_type result, must fail closed.
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.filesystem_type(sub_ram, mounts_file=self.root / "no-such-mounts")
        empty_mounts = self.root / "empty-mounts"
        empty_mounts.write_text("")
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.filesystem_type(sub_ram, mounts_file=empty_mounts)
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.check_ram_budget(self.ram_root, max_bytes=4096, fs_type=lambda _p: "")
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.check_ram_budget(self.ram_root, max_bytes=4096, fs_type=lambda _p: None)

        # 3. stage_dir symlink, empty stage_dir, stage_dir outside ram_root (existing or not),
        # nested non-tmpfs mount at stage_dir, or negative required_free_bytes fails closed.
        self.assertEqual(quiet_cell.filesystem_type(self.ram_root), "tmpfs")
        outside_stage = self.root / "outside-stage"
        outside_stage.mkdir()
        with self.assertRaises(quiet_cell.RamBudgetError) as outside_ctx:
            quiet_cell.check_ram_budget(self.ram_root, outside_stage, max_bytes=4096)
        self.assertIn("outside RAM root", str(outside_ctx.exception))
        with self.assertRaises(quiet_cell.RamBudgetError) as outside_missing_ctx:
            quiet_cell.check_ram_budget(self.ram_root, self.root / "nonexistent-outside", max_bytes=4096)
        self.assertIn("outside RAM root", str(outside_missing_ctx.exception))
        with self.assertRaises(quiet_cell.RamBudgetError) as empty_stage_ctx:
            quiet_cell.check_ram_budget(self.ram_root, "   ", max_bytes=4096)
        self.assertIn("stage_dir must not be empty", str(empty_stage_ctx.exception))
        link_stage = self.ram_root / "link-stage"
        link_stage.symlink_to(outside_stage)
        with self.assertRaises(quiet_cell.RamBudgetError) as symlink_ctx:
            quiet_cell.check_ram_budget(self.ram_root, link_stage, max_bytes=4096)
        self.assertIn("must not be a symlink", str(symlink_ctx.exception))
        broken_link_stage = self.ram_root / "broken-stage"
        broken_link_stage.symlink_to(self.root / "missing-target")
        with self.assertRaises(quiet_cell.RamBudgetError) as broken_symlink_ctx:
            quiet_cell.check_ram_budget(self.ram_root, broken_link_stage, max_bytes=4096)
        self.assertIn("must not be a symlink", str(broken_symlink_ctx.exception))
        nested_stage = sub_ram / "nested-disk"
        nested_stage.mkdir()
        mounts_nested = self.root / "fake-mounts-nested"
        mounts_nested.write_text(
            "/dev/sda1 / ext4 rw 0 0\n"
            f"tmpfs {sub_ram.resolve()} tmpfs rw 0 0\n"
            f"/dev/sdb1 {nested_stage.resolve()} ext4 rw 0 0\n"
        )
        with self.assertRaises(quiet_cell.RamBudgetError) as nested_ctx:
            quiet_cell.check_ram_budget(
                sub_ram,
                nested_stage,
                max_bytes=4096,
                fs_type=lambda p: quiet_cell.filesystem_type(p, mounts_file=mounts_nested),
            )
        self.assertIn("not tmpfs", str(nested_ctx.exception))
        # Even a not-yet-created stage_dir under a nested non-tmpfs submount must fail closed.
        with self.assertRaises(quiet_cell.RamBudgetError) as nested_child_ctx:
            quiet_cell.check_ram_budget(
                sub_ram,
                nested_stage / "job1",
                max_bytes=4096,
                fs_type=lambda p: quiet_cell.filesystem_type(p, mounts_file=mounts_nested),
            )
        self.assertIn("not tmpfs", str(nested_child_ctx.exception))
        # Empty/whitespace ram_root must never resolve to CWD (even when CWD is on tmpfs).
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.filesystem_type("   ")
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.check_ram_budget("   ", max_bytes=4096)
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.resolve_ram_root(
                "   ",
                profile="evo2-zen5-16c",
                env={"CAMPAIGN_BENCH_RAM_ROOT": str(self.ram_root)},
            )
        # Unwritable non-tmpfs mountpoint still reports the clear "not tmpfs" root cause.
        ro_plain = self.root / "ro-plain-mountpoint"
        ro_plain.mkdir()
        ro_plain.chmod(0o555)
        self.addCleanup(lambda: ro_plain.chmod(0o755) if ro_plain.exists() else None)
        with mock.patch.object(os, "access", return_value=False):
            with self.assertRaises(quiet_cell.RamBudgetError) as ro_ctx:
                quiet_cell.check_ram_budget(ro_plain, max_bytes=4096)
        self.assertIn("not tmpfs", str(ro_ctx.exception))
        ro_plain.chmod(0o755)
        with self.assertRaises(quiet_cell.RamBudgetError) as neg_free_ctx:
            quiet_cell.check_ram_budget(self.ram_root, max_bytes=4096, required_free_bytes=-1)
        self.assertIn("required_free_bytes must be non-negative", str(neg_free_ctx.exception))

        # 4. Unreadable subdirectory inside stage_dir must fail closed rather than undercounting 0.
        unreadable_stage = self.ram_root / "unreadable-stage"
        secret = unreadable_stage / "locked"
        secret.mkdir(parents=True)
        (secret / "big.bin").write_bytes(b"x" * 1024)
        if os.geteuid() != 0:
            secret.chmod(0o000)
            self.addCleanup(lambda: secret.chmod(0o700) if secret.exists() else None)
            with self.assertRaises(quiet_cell.RamBudgetError) as unread_ctx:
                quiet_cell.check_ram_budget(self.ram_root, unreadable_stage, max_bytes=4096)
            self.assertIn("cannot measure RAM stage size", str(unread_ctx.exception))
            secret.chmod(0o700)
        else:
            def _fail_walk(_root, followlinks=False, onerror=None):
                if onerror is not None:
                    onerror(PermissionError(13, "Permission denied", str(secret)))
                return iter(())

            with mock.patch.object(os, "walk", side_effect=_fail_walk):
                with self.assertRaises(quiet_cell.RamBudgetError) as unread_ctx:
                    quiet_cell.check_ram_budget(self.ram_root, unreadable_stage, max_bytes=4096)
            self.assertIn("cannot measure RAM stage size", str(unread_ctx.exception))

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

        # Refuses empty paths, symlinks, the ram_root itself, or a directory outside ram_root.
        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.cleanup_stage_dir("", ram_root=self.ram_root)
        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.cleanup_stage_dir(stage, ram_root="")
        broken_clean = self.ram_root / "broken-clean-link"
        broken_clean.symlink_to(self.ram_root / "missing-target")
        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.cleanup_stage_dir(broken_clean, ram_root=self.ram_root)
        broken_clean.unlink()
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

    def test_service_controller_stops_restores_and_verifies_user_units(self):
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

        # Even though kache.service failed to stop, restore attempts BOTH units, verifies is-active,
        # and is idempotent.
        restored = ctrl.restore_all()
        restored_again = ctrl.restore_all()
        self.assertEqual(restored, restored_again)
        self.assertTrue(ctrl.restored_ok())
        self.assertEqual([r["restore_status"] for r in restored], ["restored", "restored"])
        self.assertEqual([r["post_state"] for r in restored], ["active", "active"])
        self.assertEqual([r["restore_verified"] for r in restored], [True, True])
        self.assertEqual(read_systemctl_log(log_path), EXPECTED_STOP_RESTORE_VERIFY)

    def test_service_controller_fails_closed_when_post_start_is_active_fails(self):
        ctl_bin, _log_path = make_fake_systemctl(
            self.root,
            post_start_states={"docker.service": "failed"},
        )
        ctrl = quiet_cell.ServiceController(systemctl=str(ctl_bin), env={})
        ctrl.stop_all()
        restored = ctrl.restore_all()
        self.assertFalse(ctrl.restored_ok())
        self.assertEqual(restored[0]["restore_status"], "restored")
        self.assertTrue(restored[0]["restore_verified"])
        self.assertEqual(restored[1]["restore_status"], "failed")
        self.assertFalse(restored[1]["restore_verified"])
        self.assertEqual(restored[1]["post_state"], "failed")
        self.assertIn("post-restore check failed", restored[1]["restore_error"])

    def test_interrupted_stop_still_restores_and_verifies_all_units(self):
        calls = []

        def interrupting_runner(cmd, **kwargs):
            calls.append(cmd[1:])
            if cmd[1:] == ["--user", "stop", "docker.service"]:
                raise SystemExit(143)
            if cmd[1] == "--user" and cmd[2] == "is-active":
                return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with self.assertRaises(SystemExit) as ctx:
            with quiet_cell.QuietCellSession(
                job_id="midstop1",
                ram_root=self.ram_root,
                max_bytes=4096,
                enable_ram=True,
                manage_services=True,
                runner=interrupting_runner,
                env={},
                install_signal_handlers=False,
            ):
                self.fail("must not enter body on interrupted stop")
        self.assertEqual(ctx.exception.code, 143)
        self.assertFalse((self.ram_root / "midstop1").exists())
        self.assertEqual(calls, EXPECTED_STOP_RESTORE_VERIFY)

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
        self.assertEqual(read_systemctl_log(log_path), EXPECTED_STOP_RESTORE_VERIFY)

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
        self.assertEqual(read_systemctl_log(log_path), EXPECTED_STOP_RESTORE_VERIFY)

    def test_includes_16t_helper_and_exit_classification(self):
        self.assertTrue(quiet_cell.includes_16t("1,4,8,16"))
        self.assertTrue(quiet_cell.includes_16t("1, 4, 8, 16"))
        self.assertTrue(quiet_cell.includes_16t("1 4 8 16"))
        self.assertTrue(quiet_cell.includes_16t("16"))
        self.assertTrue(quiet_cell.includes_16t([1, 4, 8, 16]))
        self.assertFalse(quiet_cell.includes_16t("1,4,8"))
        self.assertFalse(quiet_cell.includes_16t([1, 4, 8]))
        self.assertFalse(quiet_cell.includes_16t(None))

        for bad in ("", "   ", "abc", "1,foo,16", "1,,16", ",16", "16,", ",", "0", "-16", "+16", "1.5", [True], [16.5], ["16.5"], [0], [-4]):
            with self.assertRaises(ValueError, msg=f"accepted malformed threads {bad!r}"):
                quiet_cell.parse_threads_spec(bad)
            with self.assertRaises(ValueError, msg=f"includes_16t accepted malformed threads {bad!r}"):
                quiet_cell.includes_16t(bad)

        self.assertEqual(quiet_cell.classify_cell_exit(0), (0, "accepted"))
        self.assertEqual(quiet_cell.classify_cell_exit(1), (1, "failed"))
        self.assertEqual(quiet_cell.classify_cell_exit(74), (74, "refused"))
        self.assertEqual(quiet_cell.classify_cell_exit(75), (75, "refused"))
        self.assertEqual(quiet_cell.classify_cell_exit(-9), (137, "killed"))
        self.assertEqual(quiet_cell.classify_cell_exit(143), (143, "killed"))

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
            "restored_ok": True,
            "services": [
                {
                    "unit": "kache.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
                {
                    "unit": "docker.service",
                    "scope": "user",
                    "stop_status": "failed",
                    "stop_error": "bus unavailable",
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
            ],
        }
        line = quiet_cell.format_report_line(rec)
        self.assertTrue(line.startswith("- quiet cell: "))
        self.assertEqual(len(line.splitlines()), 1)
        self.assertIn("/bench-ram/55", line)
        self.assertIn("2 MiB / 8 GiB, cleaned", line)
        self.assertIn("`kache.service` (stopped -> restored, verified active)", line)
        self.assertIn(
            "`docker.service` (stop failed: bus unavailable -> restored, verified active)",
            line,
        )

        rec_no_16t = dict(rec, services_requested=False, services=[])
        line_no_16t = quiet_cell.format_report_line(rec_no_16t)
        self.assertIn("user services not stopped (no 16T row)", line_no_16t)

    def test_verify_cli_checks_live_units_stage_absence_and_quiet_json(self):
        ctl_bin, _log = make_fake_systemctl(self.root)
        prof_file = self.root / "fake-profile.yaml"
        prof_file.write_text(yaml.safe_dump({
            "name": "fake-host",
            "cpu": "Fake CPU",
            "logical_cpus": 16,
            "quiet_cell": {
                "ram_root": str(self.ram_root),
                "max_bytes": 4096,
                "user_units": ["kache.service", "docker.service"],
            },
        }))
        qjson = self.root / "quiet.json"
        qjson.write_text(json.dumps({
            "job_id": "v100",
            "ram_stage": {
                "enabled": True,
                "ram_root": str(self.ram_root),
                "stage_dir": str(self.ram_root / "v100"),
                "max_bytes": 4096,
                "peak_bytes": 100,
                "copied_to": "data/results/r",
                "cleaned": True,
            },
            "services_requested": True,
            "restored_ok": True,
            "services": [
                {
                    "unit": "kache.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
                {
                    "unit": "docker.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
            ],
        }))

        # 1. Clean state -> exit 0.
        ok = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_file),
                "--job-id", "v100",
                "--quiet-json", str(qjson),
                "--systemctl", str(ctl_bin),
                "--json",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        data = json.loads(ok.stdout)
        self.assertTrue(data["ok"])
        self.assertTrue(data["stage_absent"])

        # 2. Leftover RAM stage dir -> exit 1.
        leftover = self.ram_root / "v100"
        leftover.mkdir()
        bad_stage = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_file),
                "--job-id", "v100",
                "--systemctl", str(ctl_bin),
                "--json",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(bad_stage.returncode, 1)
        self.assertFalse(json.loads(bad_stage.stdout)["stage_absent"])
        leftover.rmdir()

        # 3. Inactive docker.service -> exit 1.
        down_dir = self.root / "down-ctl"
        down_dir.mkdir()
        down_ctl, _ = make_fake_systemctl(
            down_dir,
            initial_states={"kache.service": "active", "docker.service": "inactive"},
        )
        bad_unit = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_file),
                "--job-id", "v100",
                "--systemctl", str(down_ctl),
                "--json",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(bad_unit.returncode, 1)
        self.assertTrue(any("docker.service" in p for p in json.loads(bad_unit.stdout)["problems"]))

        # 4. quiet.json with restored_ok=False -> exit 1.
        bad_qjson = self.root / "bad-quiet.json"
        rec = json.loads(qjson.read_text())
        rec["restored_ok"] = False
        bad_qjson.write_text(json.dumps(rec))
        bad_rec = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_file),
                "--quiet-json", str(bad_qjson),
                "--systemctl", str(ctl_bin),
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(bad_rec.returncode, 1)
        self.assertIn("restored_ok is false", bad_rec.stderr)

        # 5. quiet.json with nonzero exit and missing discard outcome -> exit 1.
        no_outcome_qjson = self.root / "no-outcome-quiet.json"
        rec2 = json.loads(qjson.read_text())
        rec2["cell_exit_code"] = 74
        rec2["accepted"] = False
        rec2["ram_stage"]["copied_to"] = None
        no_outcome_qjson.write_text(json.dumps(rec2))
        bad_outcome = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_file),
                "--quiet-json", str(no_outcome_qjson),
                "--systemctl", str(ctl_bin),
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(bad_outcome.returncode, 1)
        self.assertIn("cell_outcome", bad_outcome.stderr)

    def test_verify_and_checks_never_silently_pass_when_inputs_cannot_be_resolved(self):
        ctl_bin, _log = make_fake_systemctl(self.root)
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in (
                "SLURM_JOB_ID",
                "CAMPAIGN_BENCH_RAM_JOB_ID",
                "CAMPAIGN_BENCH_RAM_ROOT",
                "CAMPAIGN_QUIET_PROFILE",
            )
        }
        clean_env["PYTHONPATH"] = self.pythonpath

        # 0. Omitting every RAM-stage target (no --stage-dir, --job-id, --ram-root, --quiet-json)
        # MUST fail closed both via API and CLI, with or without a profile.
        res_omitted = quiet_cell.verify_restored_state(
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_omitted["ok"])
        self.assertIsNone(res_omitted["stage_dir"])
        self.assertIsNone(res_omitted["stage_absent"])
        self.assertTrue(
            any("stage target is omitted" in p for p in res_omitted["problems"]),
            res_omitted["problems"],
        )

        omitted_prof = self.root / "omitted-prof.yaml"
        omitted_prof.write_text(yaml.safe_dump({
            "name": "omitted-host",
            "cpu": "Fake CPU",
            "logical_cpus": 16,
            "quiet_cell": {
                "ram_root": str(self.ram_root),
                "max_bytes": 4096,
                "user_units": ["kache.service", "docker.service"],
            },
        }))
        res_omitted_prof = quiet_cell.verify_restored_state(
            profile=omitted_prof,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_omitted_prof["ok"])
        self.assertTrue(
            any("stage target is omitted" in p for p in res_omitted_prof["problems"]),
            res_omitted_prof["problems"],
        )

        cli_omitted = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--systemctl", str(ctl_bin),
                "--json",
            ],
            capture_output=True, text=True, env=clean_env,
        )
        self.assertEqual(cli_omitted.returncode, 1, cli_omitted.stdout + cli_omitted.stderr)
        self.assertFalse(json.loads(cli_omitted.stdout)["ok"])

        # A valid quiet.json that explicitly disabled RAM staging (enabled: false) is allowed.
        disabled_ram_qjson = self.root / "disabled-ram-quiet.json"
        disabled_ram_qjson.write_text(json.dumps({
            "job_id": None,
            "ram_stage": {
                "enabled": False,
                "ram_root": None,
                "stage_dir": None,
                "max_bytes": 4096,
                "peak_bytes": 0,
                "copied_to": None,
                "cleaned": True,
            },
            "services_requested": False,
            "restored_ok": True,
            "services": [],
        }))
        res_disabled_ram = quiet_cell.verify_restored_state(
            quiet_json=disabled_ram_qjson,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertTrue(res_disabled_ram["ok"], res_disabled_ram["problems"])

        # 1. verify --job-id <id> with neither --ram-root nor --profile MUST fail (exit 1),
        # never silently skipping the stage check while <ram_root>/<job_id> still exists.
        leftover = self.ram_root / "unres42"
        leftover.mkdir()
        res_cli = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--job-id", "unres42",
                "--systemctl", str(ctl_bin),
                "--json",
            ],
            capture_output=True, text=True, env=clean_env,
        )
        self.assertEqual(res_cli.returncode, 1, res_cli.stdout + res_cli.stderr)
        payload = json.loads(res_cli.stdout)
        self.assertFalse(payload["ok"])
        self.assertIsNone(payload["stage_dir"])
        self.assertIsNone(payload["stage_absent"])
        self.assertTrue(
            any("RAM stage root is not configured" in p for p in payload["problems"]),
            payload["problems"],
        )
        leftover.rmdir()

        # 2. Same via ambient SLURM_JOB_ID or CAMPAIGN_BENCH_RAM_JOB_ID with no ram_root/profile.
        for env_key in ("SLURM_JOB_ID", "CAMPAIGN_BENCH_RAM_JOB_ID"):
            res_env = quiet_cell.verify_restored_state(
                systemctl=str(ctl_bin),
                env={env_key: "amb77"},
            )
            self.assertFalse(res_env["ok"], f"{env_key} silently passed")
            self.assertTrue(
                any("RAM stage root is not configured" in p for p in res_env["problems"]),
                res_env["problems"],
            )

        # 3. Profile that exists but declares no quiet_cell.ram_root + known job_id -> fails closed.
        no_ram_prof = self.root / "no-ram-profile.yaml"
        no_ram_prof.write_text(yaml.safe_dump({
            "name": "no-ram-host",
            "cpu": "Fake CPU",
            "logical_cpus": 16,
        }))
        res_prof = quiet_cell.verify_restored_state(
            job_id="prof42",
            profile=no_ram_prof,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_prof["ok"])
        self.assertTrue(
            any("RAM stage root is not configured" in p for p in res_prof["problems"]),
            res_prof["problems"],
        )

        # 4. Explicit --ram-root without job_id / SLURM_JOB_ID / stage_dir -> fails closed.
        res_no_jid = quiet_cell.verify_restored_state(
            ram_root=self.ram_root,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_no_jid["ok"])
        self.assertTrue(
            any("job id is required" in p for p in res_no_jid["problems"]),
            res_no_jid["problems"],
        )

        # 5. Empty stage_dir, broken symlink leftover, or unreadable parent (PermissionError) -> fail closed.
        res_empty_stage = quiet_cell.verify_restored_state(
            stage_dir="   ",
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_empty_stage["ok"])

        broken_stage = self.ram_root / "broken-link-job"
        broken_stage.symlink_to(self.ram_root / "nonexistent-target")
        res_broken = quiet_cell.verify_restored_state(
            ram_root=self.ram_root,
            job_id="broken-link-job",
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_broken["ok"])
        self.assertFalse(res_broken["stage_absent"])
        broken_stage.unlink()

        locked_parent = self.ram_root / "locked-parent"
        locked_parent.mkdir()
        (locked_parent / "job1").mkdir()
        if os.geteuid() != 0:
            locked_parent.chmod(0o000)
            self.addCleanup(lambda: locked_parent.chmod(0o700) if locked_parent.exists() else None)
            res_perm = quiet_cell.verify_restored_state(
                ram_root=locked_parent,
                job_id="job1",
                systemctl=str(ctl_bin),
                env={},
            )
            locked_parent.chmod(0o700)
        else:
            with mock.patch.object(os, "lstat", side_effect=PermissionError(13, "Permission denied")):
                res_perm = quiet_cell.verify_restored_state(
                    ram_root=locked_parent,
                    job_id="job1",
                    systemctl=str(ctl_bin),
                    env={},
                )
        self.assertFalse(res_perm["ok"])
        self.assertIsNone(res_perm["stage_absent"])
        self.assertTrue(
            any("cannot determine whether RAM stage directory exists" in p for p in res_perm["problems"]),
            res_perm["problems"],
        )

        # 6. query_user_unit_active must NOT treat exit-0 with empty stdout as active.
        empty_runner = lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")  # noqa: E731
        active_ok, state, detail = quiet_cell.query_user_unit_active(
            "kache.service", runner=empty_runner, env={}
        )
        self.assertFalse(active_ok)
        self.assertEqual(state, "unknown")
        self.assertIn("empty output", detail)

        # 7. services_restored_ok must NOT pass when restore_verified is missing/None.
        unverified_svcs = [{"unit": "kache.service", "restore_status": "restored"}]
        self.assertFalse(quiet_cell.services_restored_ok(unverified_svcs, services_requested=True))
        self.assertFalse(
            quiet_cell.services_restored_ok(
                [{"unit": "kache.service", "restore_status": "restored", "restore_verified": None}],
                services_requested=True,
            )
        )

        # 8. verify_restored_state with empty/incomplete quiet.json must fail closed.
        for name, body in (
            ("empty.json", "{}"),
            ("invalid.json", "{not-json"),
            ("missing-restored-ok.json", json.dumps({
                "job_id": "x1",
                "ram_stage": {"enabled": False, "cleaned": True},
                "services_requested": False,
                "services": [],
            })),
            ("missing-restore-verified.json", json.dumps({
                "job_id": "x2",
                "ram_stage": {"enabled": False, "cleaned": True},
                "services_requested": True,
                "restored_ok": True,
                "services": [{"unit": "kache.service", "restore_status": "restored"}],
            })),
            ("empty-requested-services.json", json.dumps({
                "job_id": "x3",
                "ram_stage": {"enabled": False, "cleaned": True},
                "services_requested": True,
                "restored_ok": True,
                "services": [],
            })),
            ("enabled-ram-missing-stage-dir.json", json.dumps({
                "job_id": "x4",
                "ram_stage": {"enabled": True, "cleaned": True},
                "services_requested": False,
                "restored_ok": True,
                "services": [],
            })),
            ("enabled-ram-with-root-but-missing-stage-dir.json", json.dumps({
                "job_id": "x4b",
                "ram_stage": {"enabled": True, "ram_root": str(self.ram_root), "stage_dir": None, "cleaned": True},
                "services_requested": False,
                "restored_ok": True,
                "services": [],
            })),
            ("verified-without-active-post-state.json", json.dumps({
                "job_id": "x5",
                "ram_stage": {"enabled": False, "cleaned": True},
                "services_requested": True,
                "restored_ok": True,
                "services": [{"unit": "kache.service", "restore_status": "restored", "restore_verified": True, "post_state": None}],
            })),
            ("missing-ram-stage-and-services.json", json.dumps({
                "restored_ok": True,
            })),
            ("missing-ram-stage-enabled.json", json.dumps({
                "ram_stage": {"cleaned": True},
                "services_requested": False,
                "restored_ok": True,
                "services": [],
            })),
        ):
            bad_file = self.root / name
            bad_file.write_text(body)
            res_bad = quiet_cell.verify_restored_state(
                quiet_json=bad_file,
                systemctl=str(ctl_bin),
                env={},
            )
            self.assertFalse(res_bad["ok"], f"{name} unexpectedly passed verify")

        # 8b. Empty quiet_json path must fail closed rather than resolving to cwd.
        res_empty_qjson = quiet_cell.verify_restored_state(
            quiet_json="   ",
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_empty_qjson["ok"])

        # 8c. Explicit --job-id / --ram-root alongside --quiet-json must not be silently shadowed
        # by quiet.json's stage_dir when the explicit job still exists or cannot be resolved.
        valid_qjson = self.root / "valid-quiet.json"
        valid_qjson.write_text(json.dumps({
            "job_id": "old10",
            "ram_stage": {
                "enabled": True,
                "ram_root": str(self.ram_root),
                "stage_dir": str(self.ram_root / "old10"),
                "max_bytes": 4096,
                "peak_bytes": 0,
                "copied_to": None,
                "cleaned": True,
            },
            "services_requested": False,
            "restored_ok": True,
            "services": [],
        }))
        other_leftover = self.ram_root / "new20"
        other_leftover.mkdir()
        res_explicit_job = quiet_cell.verify_restored_state(
            job_id="new20",
            quiet_json=valid_qjson,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_explicit_job["ok"])
        self.assertFalse(res_explicit_job["stage_absent"])
        self.assertTrue(
            any("new20" in p for p in res_explicit_job["problems"]),
            res_explicit_job["problems"],
        )
        other_leftover.rmdir()

        no_root_qjson = self.root / "no-root-quiet.json"
        no_root_qjson.write_text(json.dumps({
            "job_id": "old10",
            "ram_stage": {
                "enabled": True,
                "stage_dir": str(self.ram_root / "old10"),
                "max_bytes": 4096,
                "peak_bytes": 0,
                "copied_to": None,
                "cleaned": True,
            },
            "services_requested": False,
            "restored_ok": True,
            "services": [],
        }))
        res_unresolvable_explicit = quiet_cell.verify_restored_state(
            job_id="new20",
            quiet_json=no_root_qjson,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_unresolvable_explicit["ok"])
        self.assertTrue(
            any("RAM stage root is not configured" in p for p in res_unresolvable_explicit["problems"]),
            res_unresolvable_explicit["problems"],
        )

        # 9. QuietCellSession(enable_ram=False, env={}) must not leak ambient SLURM_JOB_ID.
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "leaked999"}, clear=False):
            sess = quiet_cell.QuietCellSession(
                enable_ram=False,
                manage_services=False,
                env={},
                install_signal_handlers=False,
            )
            self.assertIsNone(sess.job_id)

        # 10. profile_quiet_config rejects non-mapping quiet_cell, and explicit empty profile
        # specification fails closed instead of silently returning None.
        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.profile_quiet_config({"quiet_cell": "invalid"})
        with self.assertRaises(quiet_cell.QuietCellError):
            quiet_cell.load_profile("   ", env={})
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.resolve_max_bytes(profile={"quiet_cell": {"max_bytes": "not-an-int"}}, env={})
        with self.assertRaises(quiet_cell.RamBudgetError):
            quiet_cell.resolve_max_bytes(max_bytes=True, env={})
        with self.assertRaises(ValueError):
            quiet_cell.validate_units("kache.service")
        res_empty_root = quiet_cell.verify_restored_state(
            job_id="j1",
            ram_root="   ",
            profile="evo2-zen5-16c",
            systemctl=str(ctl_bin),
            env={"CAMPAIGN_BENCH_RAM_ROOT": str(self.ram_root)},
        )
        self.assertFalse(res_empty_root["ok"])

    def test_verify_collects_validate_units_value_error_into_problems(self):
        ctl_dir = self.root / "forbidden-verify-ctl"
        ctl_dir.mkdir()
        ctl_bin, ctl_log = make_fake_systemctl(
            ctl_dir,
            initial_states={"kache.service": "inactive"},
        )
        # 1. Recorded forbidden unit alongside a valid unit: must not raise ValueError;
        # collects the validation error into problems, skips systemctl on containerd,
        # and still verifies the remaining valid unit.
        qjson = self.root / "forbidden-unit-quiet.json"
        qjson.write_text(json.dumps({
            "job_id": "v-forbid",
            "ram_stage": {
                "enabled": True,
                "ram_root": str(self.ram_root),
                "stage_dir": str(self.ram_root / "v-forbid"),
                "max_bytes": 4096,
                "peak_bytes": 0,
                "copied_to": None,
                "cleaned": True,
            },
            "services_requested": True,
            "restored_ok": True,
            "services": [
                {
                    "unit": "containerd.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
                {
                    "unit": "kache.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
            ],
        }))
        res = quiet_cell.verify_restored_state(
            quiet_json=qjson,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("forbidden system unit" in p and "containerd.service" in p for p in res["problems"]),
            res["problems"],
        )
        self.assertTrue(
            any("kache.service" in p and "not active" in p for p in res["problems"]),
            res["problems"],
        )
        calls = read_systemctl_log(ctl_log)
        self.assertEqual(calls, [["--user", "is-active", "kache.service"]])

        # CLI verify --json exits 1 with structured problems (not exit 2 / traceback).
        cli = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--quiet-json", str(qjson),
                "--systemctl", str(ctl_bin),
                "--json",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(cli.returncode, 1, cli.stderr)
        payload = json.loads(cli.stdout)
        self.assertFalse(payload["ok"])
        self.assertTrue(
            any("forbidden system unit" in p for p in payload["problems"]),
            payload["problems"],
        )

        # 2. Explicit forbidden unit or string units argument also collects into problems.
        ctl_log.unlink()
        res_explicit = quiet_cell.verify_restored_state(
            stage_dir=self.ram_root / "absent-job",
            units=["tailscaled.service"],
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_explicit["ok"])
        self.assertTrue(
            any("tailscaled.service" in p for p in res_explicit["problems"]),
            res_explicit["problems"],
        )
        self.assertEqual(read_systemctl_log(ctl_log), [])

        res_str_units = quiet_cell.verify_restored_state(
            stage_dir=self.ram_root / "absent-job",
            units="kache.service",
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_str_units["ok"])
        self.assertTrue(
            any("sequence of unit names" in p for p in res_str_units["problems"]),
            res_str_units["problems"],
        )

        # 3. Profile declaring a forbidden unit collects into problems without raising.
        bad_profile = {
            "id": "bad-units-prof",
            "quiet_cell": {
                "ram_root": str(self.ram_root),
                "user_units": ["tailscaled.service"],
            },
        }
        res_prof = quiet_cell.verify_restored_state(
            job_id="v-bad-prof",
            profile=bad_profile,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_prof["ok"])
        self.assertTrue(
            any("tailscaled.service" in p for p in res_prof["problems"]),
            res_prof["problems"],
        )


class BenchRamShellTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        install_fake_mounts(self)
        self.ram_root = make_test_ram_root(self)
        self.dest = self.root / "data/results/cell1"
        self.ctl_bin, self.ctl_log = make_fake_systemctl(self.root)

    def _run_wrapper(self, extra_args, cmd, *, env=None, include_ram_root=True):
        run_env = dict(os.environ)
        for key in ("SLURM_JOB_ID", "CAMPAIGN_BENCH_RAM_JOB_ID", "CAMPAIGN_BENCH_RAM_ROOT", "CAMPAIGN_QUIET_PROFILE"):
            run_env.pop(key, None)
        if env:
            run_env.update(env)
        base = [str(BENCH_RAM_SH)]
        if include_ram_root:
            base += ["--ram-root", str(self.ram_root)]
        base += [
            "--systemctl", str(self.ctl_bin),
            "--python", sys.executable,
            *extra_args,
            "--",
            *cmd,
        ]
        return subprocess.run(
            base,
            capture_output=True,
            text=True,
            env=run_env,
        )

    def test_unconfigured_ram_root_fails_closed_and_profile_configures_root(self):
        # Without --ram-root, env, or --profile, bench_ram.sh must fail closed (no hard-coded /bench-ram).
        unconfigured = self._run_wrapper(
            ["--job-id", "noroot1"],
            [sys.executable, "-c", "pass"],
            include_ram_root=False,
        )
        self.assertEqual(unconfigured.returncode, 2)
        self.assertIn("RAM stage root is not configured", unconfigured.stderr)

        # Plain non-tmpfs directory must fail closed in bench_ram.sh (child never runs).
        plain_ram = self.root / "plain-ram"
        plain_ram.mkdir()
        self.assertEqual(quiet_cell.filesystem_type(plain_ram), "ext4")
        sentinel = self.root / "plain-child-ran"
        non_tmpfs = self._run_wrapper(
            ["--ram-root", str(plain_ram), "--job-id", "plain1", "--quiet-services"],
            [sys.executable, "-c", f"import pathlib; pathlib.Path({str(sentinel)!r}).touch()"],
            include_ram_root=False,
        )
        self.assertEqual(non_tmpfs.returncode, 2)
        self.assertIn("not tmpfs", non_tmpfs.stderr)
        self.assertFalse(sentinel.exists())
        self.assertEqual(read_systemctl_log(self.ctl_log), [])

        # Profile YAML supplies quiet_cell.ram_root, max_bytes, and user_units.
        prof_ram = make_test_ram_root(self, "profile-ram")
        prof_yaml = self.root / "evo2-fake.yaml"
        prof_yaml.write_text(yaml.safe_dump({
            "name": "evo2-fake",
            "cpu": "Fake CPU",
            "logical_cpus": 16,
            "quiet_cell": {
                "ram_root": str(prof_ram),
                "max_bytes": 4096,
                "user_units": ["kache.service", "docker.service"],
            },
        }))
        ok = self._run_wrapper(
            ["--profile", str(prof_yaml), "--job-id", "prof7", "--threads", "16", "--dest", str(self.dest)],
            [
                sys.executable, "-c",
                "import os, pathlib; "
                f"assert os.environ['CAMPAIGN_BENCH_RAM_ROOT'] == {str(prof_ram)!r}; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'p.csv').write_text('x\\n')",
            ],
            include_ram_root=False,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertFalse((prof_ram / "prof7").exists())
        self.assertTrue((self.dest / "p.csv").is_file())
        sidecar = json.loads((self.dest / "quiet.json").read_text())
        self.assertEqual(sidecar["ram_stage"]["ram_root"], str(prof_ram))
        self.assertTrue(sidecar["accepted"])
        self.assertTrue(sidecar["restored_ok"])

    def test_a_measured_not_accepted_child_keeps_its_outputs_and_its_exit_status(self):
        # #186: exit 79 means the measurement is complete; it is copied back and stays accepted.
        done = self._run_wrapper(
            ["--job-id", "mna1", "--dest", str(self.dest)],
            [sys.executable, "-c",
             "import os, pathlib, sys; "
             "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'p.csv').write_text('x\\n'); sys.exit(79)"],
        )
        self.assertEqual(done.returncode, 79, done.stderr)
        self.assertEqual((self.dest / "p.csv").read_text(), "x\n")
        self.assertTrue(json.loads((self.dest / "quiet.json").read_text())["accepted"])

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
        self.assertTrue(sidecar["accepted"])
        self.assertEqual(sidecar["cell_exit_code"], 0)
        self.assertEqual(sidecar["cell_outcome"], "accepted")
        self.assertTrue(sidecar["restored_ok"])
        self.assertTrue(sidecar["ram_stage"]["enabled"])
        self.assertTrue(sidecar["ram_stage"]["cleaned"])
        self.assertTrue(sidecar["services_requested"])
        self.assertEqual(
            [(s["unit"], s["stop_status"], s["restore_status"], s["post_state"], s["restore_verified"])
             for s in sidecar["services"]],
            [
                ("kache.service", "stopped", "restored", "active", True),
                ("docker.service", "stopped", "restored", "active", True),
            ],
        )
        self.assertEqual(read_systemctl_log(self.ctl_log), EXPECTED_STOP_RESTORE_VERIFY)

    def test_command_failure_restores_cleans_and_never_copies_to_dest(self):
        # Cell writes partial CSV into $BENCH_RAM_OUT and exits 17: must NOT copy to --dest.
        r = self._run_wrapper(
            [
                "--job-id", "fail42",
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(self.root / "quiet.json"),
            ],
            [
                sys.executable, "-c",
                "import os, pathlib, sys; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'partial.csv').write_text('bad\\n'); "
                "sys.exit(17)",
            ],
        )
        self.assertEqual(r.returncode, 17, r.stderr)
        self.assertFalse((self.ram_root / "fail42").exists())
        self.assertFalse(self.dest.exists(), "failed cell must never populate --dest")
        self.assertEqual(read_systemctl_log(self.ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        sidecar = json.loads((self.root / "quiet.json").read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertEqual(sidecar["cell_exit_code"], 17)
        self.assertEqual(sidecar["cell_outcome"], "failed")
        self.assertIsNone(sidecar["ram_stage"]["copied_to"])
        self.assertTrue(sidecar["ram_stage"]["cleaned"])
        self.assertTrue(sidecar["restored_ok"])
        self.assertEqual([s["restore_status"] for s in sidecar["services"]], ["restored", "restored"])
        self.assertEqual(validate_run.quiet_cell_errors({"quiet_cell": sidecar}), [])

    def test_killed_cell_sigkill_fails_closed_restores_and_leaves_no_dest(self):
        qjson = self.root / "killed-quiet.json"
        r = self._run_wrapper(
            [
                "--job-id", "kill9",
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(qjson),
            ],
            [
                sys.executable, "-c",
                "import os, pathlib, signal; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'partial.csv').write_text('x\\n'); "
                "os.kill(os.getpid(), signal.SIGKILL)",
            ],
        )
        self.assertEqual(r.returncode, 137, r.stderr)
        self.assertFalse((self.ram_root / "kill9").exists())
        self.assertFalse(self.dest.exists(), "SIGKILL cell must never populate --dest")
        self.assertEqual(read_systemctl_log(self.ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        sidecar = json.loads(qjson.read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertEqual(sidecar["cell_exit_code"], 137)
        self.assertEqual(sidecar["cell_outcome"], "killed")
        self.assertIsNone(sidecar["ram_stage"]["copied_to"])
        self.assertTrue(sidecar["ram_stage"]["cleaned"])
        self.assertTrue(sidecar["restored_ok"])

        # Same invariant in Python CLI `campaign-quiet-cell run`.
        py_dest = self.root / "py-dest-kill"
        py_qjson = self.root / "py-killed.json"
        py_r = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                "--job-id", "pykill9",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(self.ctl_bin),
                "--quiet-services",
                "--dest", str(py_dest),
                "--quiet-json", str(py_qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib, signal; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'partial.csv').write_text('x\\n'); "
                "os.kill(os.getpid(), signal.SIGKILL)",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(py_r.returncode, 137, py_r.stderr)
        self.assertFalse((self.ram_root / "pykill9").exists())
        self.assertFalse(py_dest.exists())
        py_sidecar = json.loads(py_qjson.read_text())
        self.assertFalse(py_sidecar["accepted"])
        self.assertEqual(py_sidecar["cell_exit_code"], 137)
        self.assertEqual(py_sidecar["cell_outcome"], "killed")

    def test_exit_74_fails_closed_in_shell_and_python_cli(self):
        qjson = self.root / "exit74.json"
        r = self._run_wrapper(
            [
                "--job-id", "ref74",
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(qjson),
            ],
            [
                sys.executable, "-c",
                "import os, pathlib, sys; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('x\\n'); "
                "sys.exit(74)",
            ],
        )
        self.assertEqual(r.returncode, 74, r.stderr)
        self.assertFalse((self.ram_root / "ref74").exists())
        self.assertFalse(self.dest.exists(), "exit 74 must never copy staged output to --dest")
        self.assertEqual(read_systemctl_log(self.ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        sidecar = json.loads(qjson.read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertEqual(sidecar["cell_exit_code"], 74)
        self.assertEqual(sidecar["cell_outcome"], "refused")
        self.assertIsNone(sidecar["ram_stage"]["copied_to"])
        self.assertTrue(sidecar["ram_stage"]["cleaned"])
        self.assertTrue(sidecar["restored_ok"])

        # Same invariant in Python CLI `campaign-quiet-cell run`.
        py_dest = self.root / "py-dest-74"
        py_qjson = self.root / "py-74.json"
        py_r = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                "--job-id", "pyref74",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(self.ctl_bin),
                "--quiet-services",
                "--dest", str(py_dest),
                "--quiet-json", str(py_qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib, sys; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('x\\n'); "
                "sys.exit(74)",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(py_r.returncode, 74, py_r.stderr)
        self.assertFalse((self.ram_root / "pyref74").exists())
        self.assertFalse(py_dest.exists())
        py_sidecar = json.loads(py_qjson.read_text())
        self.assertFalse(py_sidecar["accepted"])
        self.assertEqual(py_sidecar["cell_exit_code"], 74)
        self.assertEqual(py_sidecar["cell_outcome"], "refused")

    def test_restore_failure_and_unverified_post_state_fail_closed(self):
        # Case 1: start exits 0, but is-active reports failed (daemon crashed after start).
        crash_dir = self.root / "crash-ctl"
        crash_dir.mkdir()
        crash_ctl, _ = make_fake_systemctl(
            crash_dir,
            post_start_states={"docker.service": "failed"},
        )
        qjson = self.root / "unverified.json"
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "unver1",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(crash_ctl),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'a.csv').write_text('1\\n')",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertFalse((self.ram_root / "unver1").exists())
        self.assertFalse(self.dest.exists(), "unverified restore must fail closed and not copy to --dest")
        sidecar = json.loads(qjson.read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertFalse(sidecar["restored_ok"])
        self.assertEqual(sidecar["services"][1]["restore_status"], "failed")
        self.assertEqual(sidecar["services"][1]["post_state"], "failed")
        self.assertFalse(sidecar["services"][1]["restore_verified"])

        # Case 2: Python CLI `run` fails closed on the same unverified post-state.
        py_qjson = self.root / "py-unverified.json"
        py_r = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                "--job-id", "pyunver1",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(crash_ctl),
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(py_qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'a.csv').write_text('1\\n')",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(py_r.returncode, 3, py_r.stderr)
        self.assertFalse(self.dest.exists())
        py_sidecar = json.loads(py_qjson.read_text())
        self.assertFalse(py_sidecar["accepted"])
        self.assertFalse(py_sidecar["restored_ok"])

        # Case 3: `is-active` exiting 0 with empty stdout must fail closed in bench_ram.sh too.
        silent_ctl = self.root / "silent-systemctl"
        silent_ctl.write_text("#!/usr/bin/env bash\nexit 0\n")
        silent_ctl.chmod(0o755)
        silent_qjson = self.root / "silent-unverified.json"
        sh_silent = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "silent1",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(silent_ctl),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(silent_qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'a.csv').write_text('1\\n')",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(sh_silent.returncode, 3, sh_silent.stderr)
        self.assertFalse(self.dest.exists())
        silent_sidecar = json.loads(silent_qjson.read_text())
        self.assertFalse(silent_sidecar["accepted"])
        self.assertFalse(silent_sidecar["restored_ok"])
        self.assertEqual(silent_sidecar["services"][0]["post_state"], "unknown")
        self.assertFalse(silent_sidecar["services"][0]["restore_verified"])

    def test_sigterm_timeout_trap_restores_services_cleans_stage_and_writes_discard_record(self):
        ready_file = self.root / "ready"
        qjson = self.root / "term88.json"
        proc = subprocess.Popen(
            [
                str(BENCH_RAM_SH),
                "--job-id", "term88",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(self.ctl_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib, time; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'partial.csv').write_text('x\\n'); "
                f"pathlib.Path({str(ready_file)!r}).write_text('go'); time.sleep(30)",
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
        self.assertFalse(self.dest.exists(), "SIGTERM teardown must never copy staged output to --dest")
        self.assertEqual(read_systemctl_log(self.ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        sidecar = json.loads(qjson.read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertEqual(sidecar["cell_exit_code"], 143)
        self.assertEqual(sidecar["cell_outcome"], "killed")
        self.assertTrue(sidecar["ram_stage"]["cleaned"])
        self.assertTrue(sidecar["restored_ok"])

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
            "if len(args) == 3 and args[1] == 'is-active':\n"
            "    sys.stdout.write('active\\n')\n"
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
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)

    @unittest.skipUnless(sys.platform == "linux", "Slurm process-group teardown uses Linux")
    def test_cancellation_kills_descendants_even_when_leader_exits(self):
        for entrypoint in ("shell", "python"):
            for ignore_term in (False, True):
                with self.subTest(entrypoint=entrypoint, ignore_term=ignore_term):
                    case = self.root / f"{entrypoint}-{ignore_term}"
                    case.mkdir()
                    ctl, log = make_fake_systemctl(case)
                    leader = case / "leader"
                    descendant = case / "descendant"
                    dest = case / "dest"
                    qjson = case / "quiet.json"
                    command = ([str(BENCH_RAM_SH)] if entrypoint == "shell" else
                               [sys.executable, "-m", "campaign_toolkit.quiet_cell", "run"])
                    child = (
                        "import os, pathlib, signal, time\n"
                        f"pathlib.Path({str(leader)!r}).write_text(str(os.getpid()))\n"
                        f"signal.signal(signal.SIGTERM, signal.SIG_IGN if {ignore_term!r} else signal.SIG_DFL)\n"
                        "if os.fork() == 0:\n"
                        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                        f"    pathlib.Path({str(descendant)!r}).write_text(str(os.getpid()))\n"
                        "time.sleep(60)\n"
                    )
                    proc = subprocess.Popen(
                        command + ["--job-id", case.name, "--ram-root", str(self.ram_root),
                                   "--systemctl", str(ctl), "--quiet-services", "--dest", str(dest),
                                   "--quiet-json", str(qjson), "--", sys.executable, "-c", child],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                        env={**os.environ, "PYTHONPATH": self.pythonpath},
                    )
                    try:
                        deadline = time.monotonic() + 5
                        while not descendant.exists() and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertTrue(descendant.exists(), "descendant did not start")
                        proc.send_signal(signal.SIGTERM)
                        _, err = proc.communicate(timeout=5)
                        self.assertEqual(proc.returncode, 143, err)
                        # An orphan can remain a zombie until init reaps it, but
                        # must no longer execute or write into the removed stage.
                        status = pathlib.Path(f"/proc/{descendant.read_text()}/stat")
                        self.assertTrue(not status.exists() or status.read_text().split()[2] == "Z")
                        self.assertEqual(read_systemctl_log(log), EXPECTED_STOP_RESTORE_VERIFY)
                        self.assertFalse((self.ram_root / case.name).exists())
                        self.assertFalse(dest.exists())
                        record = json.loads(qjson.read_text())
                        self.assertFalse(record["accepted"])
                        self.assertEqual(record["cell_outcome"], "killed")
                        self.assertTrue(record["restored_ok"])
                    finally:
                        if leader.exists():
                            try:
                                os.killpg(int(leader.read_text()), signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        for pidfile in (descendant, leader):
                            if pidfile.exists():
                                try:
                                    os.kill(int(pidfile.read_text()), signal.SIGKILL)
                                except ProcessLookupError:
                                    pass
                        if proc.poll() is None:
                            proc.kill()
                        proc.communicate(timeout=5)

    @unittest.skipUnless(sys.platform == "linux", "Slurm process-group teardown uses Linux")
    def test_cancellation_during_normal_restore_is_latched_and_rejected(self):
        for entrypoint in ("shell", "python"):
            with self.subTest(entrypoint=entrypoint):
                case = self.root / entrypoint
                case.mkdir()
                ctl, log = make_fake_systemctl(case)
                # Synchronize the signal with restoration, without real systemd.
                started = case / "restoring"
                release = case / "release"
                ctl.write_text(ctl.read_text().replace(
                    "    if action == 'start':\n",
                    "    if action == 'start':\n"
                    "        if unit == 'kache.service':\n"
                    "            import time\n"
                    f"            pathlib.Path({str(started)!r}).touch()\n"
                    "            deadline = time.monotonic() + 5\n"
                    f"            while not pathlib.Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
                    "                time.sleep(0.01)\n",
                ))
                dest = case / "dest"
                qjson = case / "quiet.json"
                descendant = case / "descendant"
                # Leader exits before restoration; its child still belongs to
                # the cell and must be stopped if restoration is cancelled.
                child = (
                    "import os, pathlib, signal, time\n"
                    "if os.fork() == 0:\n"
                    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    f"    pathlib.Path({str(descendant)!r}).write_text(str(os.getpid()))\n"
                    "    time.sleep(60)\n"
                    "else:\n"
                    f"    while not pathlib.Path({str(descendant)!r}).exists():\n"
                    "        time.sleep(0.01)\n"
                )
                command = ([str(BENCH_RAM_SH)] if entrypoint == "shell" else
                           [sys.executable, "-m", "campaign_toolkit.quiet_cell", "run"])
                proc = subprocess.Popen(
                    command + ["--job-id", entrypoint, "--ram-root", str(self.ram_root),
                               "--systemctl", str(ctl), "--quiet-services", "--dest", str(dest),
                               "--quiet-json", str(qjson), "--", sys.executable, "-c", child],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    env={**os.environ, "PYTHONPATH": self.pythonpath},
                )
                try:
                    deadline = time.monotonic() + 5
                    while not started.exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue(started.exists(), "restore did not start")
                    proc.send_signal(signal.SIGTERM)
                    time.sleep(0.05)
                    proc.send_signal(signal.SIGTERM)
                    release.touch()
                    _, err = proc.communicate(timeout=5)
                    self.assertEqual(proc.returncode, 143, err)
                    status = pathlib.Path(f"/proc/{descendant.read_text()}/stat")
                    self.assertTrue(not status.exists() or status.read_text().split()[2] == "Z")
                    self.assertEqual(read_systemctl_log(log), EXPECTED_STOP_RESTORE_VERIFY)
                    self.assertFalse(dest.exists())
                    self.assertFalse((self.ram_root / entrypoint).exists())
                    record = json.loads(qjson.read_text())
                    self.assertFalse(record["accepted"])
                    self.assertEqual(record["cell_exit_code"], 143)
                    self.assertTrue(record["restored_ok"])
                finally:
                    release.touch()
                    if descendant.exists():
                        try:
                            os.kill(int(descendant.read_text()), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    if proc.poll() is None:
                        proc.kill()
                    proc.communicate(timeout=5)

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
        self.assertEqual(read_systemctl_log(self.ctl_log), EXPECTED_STOP_RESTORE_VERIFY)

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
        self.assertTrue(sidecar["restored_ok"])
        self.assertTrue(sidecar["accepted"])

    def test_malformed_threads_fails_closed_without_skipping_quieting(self):
        sentinel = self.root / "child-should-not-run"
        for idx, bad_threads in enumerate(("abc", "1,foo,16", "1,,16", ",16", "16,", "", "   ", "0", "-16")):
            with self.subTest(bad_threads=bad_threads):
                r = self._run_wrapper(
                    ["--job-id", f"badt{idx}", "--threads", bad_threads, "--dest", str(self.dest)],
                    [sys.executable, "-c", f"import pathlib; pathlib.Path({str(sentinel)!r}).touch()"],
                )
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertIn("invalid --threads", r.stderr)
                self.assertFalse(sentinel.exists(), f"child ran despite malformed --threads {bad_threads!r}")
                self.assertFalse(self.dest.exists())
                self.assertEqual(read_systemctl_log(self.ctl_log), [])

        # Even with --quiet-services also set, malformed --threads must still fail closed.
        r_both = self._run_wrapper(
            ["--job-id", "badtboth", "--quiet-services", "--threads", "1,bad,16"],
            [sys.executable, "-c", f"import pathlib; pathlib.Path({str(sentinel)!r}).touch()"],
        )
        self.assertEqual(r_both.returncode, 2, r_both.stdout + r_both.stderr)
        self.assertIn("invalid --threads", r_both.stderr)
        self.assertFalse(sentinel.exists())
        self.assertEqual(read_systemctl_log(self.ctl_log), [])

        # Python CLI `quiet_cell run --threads` must also reject malformed thread lists.
        for extra in ([], ["--quiet-services"]):
            py_r = subprocess.run(
                [
                    sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                    "--job-id", "pybadt",
                    "--ram-root", str(self.ram_root),
                    "--systemctl", str(self.ctl_bin),
                    *extra,
                    "--threads", "1,foo,16",
                    "--",
                    sys.executable, "-c", f"import pathlib; pathlib.Path({str(sentinel)!r}).touch()",
                ],
                capture_output=True, text=True,
                env={**os.environ, "PYTHONPATH": self.pythonpath},
            )
            self.assertEqual(py_r.returncode, 2, py_r.stdout + py_r.stderr)
            self.assertIn("invalid thread count", py_r.stderr)
            self.assertFalse(sentinel.exists())
            self.assertEqual(read_systemctl_log(self.ctl_log), [])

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
        sentinel = self.root / "child-started"
        qjson = self.root / "stop-failed.json"
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "stopfail1",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(self.dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, "-c",
                f"import pathlib; pathlib.Path({str(sentinel)!r}).touch()",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertFalse(sentinel.exists())
        self.assertFalse(self.dest.exists())
        self.assertFalse((self.ram_root / "stopfail1").exists())
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        sidecar = json.loads(qjson.read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertEqual(sidecar["cell_outcome"], "failed")
        self.assertEqual(sidecar["services"][0]["stop_status"], "failed")
        self.assertIn("fake failure", sidecar["services"][0]["stop_error"])
        self.assertEqual(sidecar["services"][0]["restore_status"], "restored")
        self.assertTrue(sidecar["services"][0]["restore_verified"])
        self.assertEqual(sidecar["services"][1]["stop_status"], "stopped")
        self.assertEqual(sidecar["services"][1]["restore_status"], "restored")
        self.assertTrue(sidecar["services"][1]["restore_verified"])
        self.assertTrue(sidecar["restored_ok"])

    def test_python_cli_stop_failure_refuses_child_and_records_restore(self):
        ctl_bin, ctl_log = make_fake_systemctl(
            self.root,
            fail_calls=[["--user", "stop", "kache.service"]],
        )
        sentinel = self.root / "child-started"
        qjson = self.root / "stop-failed.json"
        r = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                "--job-id", "stopfailpy",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(ctl_bin),
                "--quiet-services", "--dest", str(self.dest),
                "--quiet-json", str(qjson), "--",
                sys.executable, "-c",
                f"import pathlib; pathlib.Path({str(sentinel)!r}).touch()",
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("kache.service: fake failure", r.stderr)
        self.assertFalse(sentinel.exists())
        self.assertFalse(self.dest.exists())
        self.assertFalse((self.ram_root / "stopfailpy").exists())
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        record = json.loads(qjson.read_text())
        self.assertFalse(record["accepted"])
        self.assertEqual(record["cell_outcome"], "failed")
        self.assertEqual(record["services"][0]["stop_status"], "failed")
        self.assertTrue(record["restored_ok"])
        self.assertTrue(record["ram_stage"]["cleaned"])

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
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.ram_root / "pyrun1").exists())
        self.assertTrue((self.dest / "x.csv").is_file())
        self.assertTrue((self.dest / "quiet.json").is_file())

        fmt = subprocess.run(
            [sys.executable, "-m", "campaign_toolkit.quiet_cell", "format-line", str(self.dest)],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(fmt.returncode, 0, fmt.stderr)
        self.assertTrue(fmt.stdout.strip().startswith("- quiet cell: RAM stage `"))
        self.assertIn("`kache.service` (stopped -> restored, verified active)", fmt.stdout)

        # Missing RAM root fails closed (exit 2), never silently falls back to disk.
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
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("refusing to fall back to disk", bad.stderr)

    def test_python_cli_run_sigterm_writes_discard_record_and_restores(self):
        ready_file = self.root / "py-ready"
        py_dest = self.root / "py-term-dest"
        py_qjson = self.root / "py-term-quiet.json"
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "run",
                "--job-id", "pyterm88",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(self.ctl_bin),
                "--quiet-services",
                "--dest", str(py_dest),
                "--quiet-json", str(py_qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib, time; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'partial.csv').write_text('x\\n'); "
                f"pathlib.Path({str(ready_file)!r}).write_text('go'); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(ready_file.exists(), "child did not start in time")
        proc.send_signal(signal.SIGTERM)
        _out, err = proc.communicate(timeout=10.0)
        self.assertEqual(proc.returncode, 143, err)
        self.assertFalse((self.ram_root / "pyterm88").exists())
        self.assertFalse(py_dest.exists())
        self.assertEqual(read_systemctl_log(self.ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        sidecar = json.loads(py_qjson.read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertEqual(sidecar["cell_exit_code"], 143)
        self.assertEqual(sidecar["cell_outcome"], "killed")
        self.assertTrue(sidecar["ram_stage"]["cleaned"])
        self.assertTrue(sidecar["restored_ok"])

    def test_bench_ram_registered_inner_run_marks_unaccepted_when_outer_restore_fails(self):
        fail_dir = self.root / "outer-fail-ctl"
        fail_dir.mkdir()
        fail_ctl, _ = make_fake_systemctl(
            fail_dir,
            post_start_states={"docker.service": "failed"},
        )
        inner_run = self.root / "inner-run"
        inner_run.mkdir()
        base_qc = {
            "job_id": "reg1",
            "accepted": True,
            "cell_exit_code": 0,
            "cell_outcome": "accepted",
            "restored_ok": True,
            "ram_stage": {
                "enabled": True,
                "ram_root": str(self.ram_root),
                "stage_dir": str(self.ram_root / "reg1"),
                "max_bytes": 1024 * 1024,
                "peak_bytes": 16,
                "copied_to": str(inner_run),
                "cleaned": False,
            },
            "services_requested": True,
            "services": [],
        }
        (inner_run / "quiet.json").write_text(json.dumps(base_qc, indent=2) + "\n")
        (inner_run / "run.yaml").write_text(yaml.safe_dump({"quiet_cell": base_qc}, sort_keys=False))
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "reg1",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(fail_ctl),
                "--python", sys.executable,
                "--quiet-services",
                "--",
                sys.executable, "-c",
                f"import os; open(os.environ['CAMPAIGN_QUIET_RUN_DIRS_FILE'], 'a').write('\\t{inner_run}\\n')",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        updated_q = json.loads((inner_run / "quiet.json").read_text())
        updated_m = yaml.safe_load((inner_run / "run.yaml").read_text())["quiet_cell"]
        for rec in (updated_q, updated_m):
            self.assertFalse(rec["restored_ok"])
            self.assertFalse(rec["accepted"])
            self.assertEqual(rec["cell_outcome"], "failed")
            self.assertTrue(rec["ram_stage"]["cleaned"])

    def test_fake_ssh_sbatch_submission_accept_and_exit_74_discard(self):
        fake_bin = self.root / "fake-bin"
        fake_bin.mkdir()
        sbatch_log = self.root / "sbatch.log"
        # Fake sbatch assigns a fixed SLURM_JOB_ID and executes the `--wrap=...` payload locally.
        fake_sbatch = fake_bin / "sbatch"
        fake_sbatch.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, subprocess, sys\n"
            f"log = pathlib.Path({str(sbatch_log)!r})\n"
            "args = sys.argv[1:]\n"
            "with log.open('a') as h:\n"
            "    h.write(json.dumps(args) + '\\n')\n"
            "wrap = None\n"
            "for i, a in enumerate(args):\n"
            "    if a.startswith('--wrap='):\n"
            "        wrap = a.split('=', 1)[1]\n"
            "    elif a == '--wrap' and i + 1 < len(args):\n"
            "        wrap = args[i + 1]\n"
            "assert wrap is not None, f'missing --wrap in {args}'\n"
            "env = dict(os.environ, SLURM_JOB_ID='55123')\n"
            "proc = subprocess.run(['bash', '-c', wrap], env=env)\n"
            "print('55123')\n"
            "sys.exit(proc.returncode)\n"
        )
        fake_sbatch.chmod(0o755)

        # Fake ssh runs the remote command string locally with fake-bin on PATH (no network).
        fake_ssh = fake_bin / "ssh"
        fake_ssh.write_text(
            "#!/usr/bin/env python3\n"
            "import os, subprocess, sys\n"
            "host, cmd = sys.argv[1], sys.argv[2]\n"
            "assert host == 'fake-evo2', f'unexpected host {host}'\n"
            "proc = subprocess.run(['bash', '-c', cmd], env=os.environ)\n"
            "sys.exit(proc.returncode)\n"
        )
        fake_ssh.chmod(0o755)

        prof_yaml = self.root / "fake-evo2-profile.yaml"
        prof_yaml.write_text(yaml.safe_dump({
            "name": "fake-evo2-16c",
            "cpu": "Fake Zen5 16C",
            "logical_cpus": 16,
            "quiet_cell": {
                "ram_root": str(self.ram_root),
                "max_bytes": 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        }))

        env = dict(os.environ)
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        for k in ("SLURM_JOB_ID", "CAMPAIGN_BENCH_RAM_ROOT", "CAMPAIGN_BENCH_RAM_JOB_ID", "CAMPAIGN_QUIET_PROFILE"):
            env.pop(k, None)

        # 1. Accepted cell over fake ssh -> fake sbatch -> bench_ram.sh --profile ...
        ok_dest = self.root / "sbatch-ok-dest"
        ok_wrap = " ".join([
            shlex.quote(str(BENCH_RAM_SH)),
            "--profile", shlex.quote(str(prof_yaml)),
            "--threads", "16",
            "--systemctl", shlex.quote(str(self.ctl_bin)),
            "--python", shlex.quote(sys.executable),
            "--dest", shlex.quote(str(ok_dest)),
            "--",
            shlex.quote(sys.executable), "-c",
            shlex.quote(
                "import os, pathlib; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'cell-16t.csv').write_text('m,ms\\n32,1.5\\n')"
            ),
        ])
        r_ok = subprocess.run(
            [str(fake_ssh), "fake-evo2", f"sbatch --parsable --wrap={shlex.quote(ok_wrap)}"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        self.assertEqual((ok_dest / "cell-16t.csv").read_text(), "m,ms\n32,1.5\n")
        self.assertFalse((self.ram_root / "55123").exists())
        ver = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_yaml),
                "--job-id", "55123",
                "--quiet-json", str(ok_dest / "quiet.json"),
                "--systemctl", str(self.ctl_bin),
            ],
            capture_output=True, text=True,
            env={**env, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(ver.returncode, 0, ver.stderr)

        # 2. Exit 74 over fake ssh -> fake sbatch -> bench_ram.sh must fail closed with zero files in dest.
        ref_dest = self.root / "sbatch-74-dest"
        ref_qjson = self.root / "sbatch-74-quiet.json"
        ref_wrap = " ".join([
            shlex.quote(str(BENCH_RAM_SH)),
            "--profile", shlex.quote(str(prof_yaml)),
            "--threads", "16",
            "--systemctl", shlex.quote(str(self.ctl_bin)),
            "--python", shlex.quote(sys.executable),
            "--dest", shlex.quote(str(ref_dest)),
            "--quiet-json", shlex.quote(str(ref_qjson)),
            "--",
            shlex.quote(sys.executable), "-c",
            shlex.quote(
                "import os, pathlib, sys; "
                "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'cell-16t.csv').write_text('m,ms\\n32,9.9\\n'); "
                "sys.exit(74)"
            ),
        ])
        r_74 = subprocess.run(
            [str(fake_ssh), "fake-evo2", f"sbatch --parsable --wrap={shlex.quote(ref_wrap)}"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(r_74.returncode, 74, r_74.stderr)
        self.assertFalse(ref_dest.exists())
        self.assertFalse((self.ram_root / "55123").exists())
        ref_rec = json.loads(ref_qjson.read_text())
        self.assertFalse(ref_rec["accepted"])
        self.assertEqual(ref_rec["cell_outcome"], "refused")
        self.assertTrue(ref_rec["restored_ok"])
        ver2 = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_yaml),
                "--job-id", "55123",
                "--systemctl", str(self.ctl_bin),
            ],
            capture_output=True, text=True,
            env={**env, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(ver2.returncode, 0, ver2.stderr)

    def test_bench_ram_fails_loudly_on_empty_or_failed_unit_resolution(self):
        # 1. Empty resolved unit list must fail closed instead of silently passing with zero units.
        empty_py = self.root / "fake-python-empty-units.sh"
        empty_py.write_text(
            "#!/usr/bin/env bash\n"
            "if [[ \"$1\" == \"-m\" && \"$2\" == \"campaign_toolkit.quiet_cell\" && \"$3\" == \"resolve-config\" ]]; then\n"
            f"  printf '{{\"ram_root\": \"%s\", \"max_bytes\": 67108864, \"units\": []}}\\n' {shlex.quote(str(self.ram_root))}\n"
            "  exit 0\n"
            "fi\n"
            f"exec {shlex.quote(sys.executable)} \"$@\"\n"
        )
        empty_py.chmod(0o755)
        ran_marker = self.root / "child-ran-empty"
        dest_empty = self.root / "dest-empty"
        proc_empty = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "empty-units-1",
                "--ram-root", str(self.ram_root),
                "--dest", str(dest_empty),
                "--systemctl", str(self.ctl_bin),
                "--python", str(empty_py),
                "--quiet-services",
                "--",
                sys.executable, "-c",
                f"import pathlib; pathlib.Path({str(ran_marker)!r}).write_text('ran')",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(proc_empty.returncode, 2, proc_empty.stderr)
        self.assertIn("unit list is empty", proc_empty.stderr)
        self.assertFalse(ran_marker.exists())
        self.assertFalse(dest_empty.exists())

        # 2. A failure while extracting units from CONFIG_JSON must abort rather than silently emptying UNITS.
        fail_py = self.root / "fake-python-fail-units.sh"
        fail_py.write_text(
            "#!/usr/bin/env bash\n"
            "if [[ \"$1\" == \"-c\" && \"$2\" == *'[\"units\"]'* ]]; then\n"
            "  echo 'simulated unit parse failure' >&2\n"
            "  exit 1\n"
            "fi\n"
            f"exec {shlex.quote(sys.executable)} \"$@\"\n"
        )
        fail_py.chmod(0o755)
        ran_marker2 = self.root / "child-ran-fail"
        dest_fail = self.root / "dest-fail"
        proc_fail = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "fail-units-1",
                "--ram-root", str(self.ram_root),
                "--dest", str(dest_fail),
                "--systemctl", str(self.ctl_bin),
                "--python", str(fail_py),
                "--quiet-services",
                "--",
                sys.executable, "-c",
                f"import pathlib; pathlib.Path({str(ran_marker2)!r}).write_text('ran')",
            ],
            capture_output=True, text=True,
        )
        self.assertNotEqual(proc_fail.returncode, 0, proc_fail.stderr)
        self.assertFalse(ran_marker2.exists())
        self.assertFalse(dest_fail.exists())

    def test_bench_ram_finalize_rejects_non_mapping_ram_stage(self):
        for case_name, target_kind, bad_value in (
            ("quiet-json-str", "quiet_json", "not-a-mapping"),
            ("quiet-json-null", "quiet_json", None),
            ("quiet-json-list", "quiet_json", ["bad"]),
            ("run-yaml-str", "run_yaml", "not-a-mapping"),
            ("run-yaml-null", "run_yaml", None),
        ):
            with self.subTest(case=case_name):
                case_dir = self.root / case_name
                case_dir.mkdir()
                inner_run_dir = case_dir / "inner-run"
                inner_run_dir.mkdir()
                ctl_bin, ctl_log = make_fake_systemctl(case_dir)
                if target_kind == "quiet_json":
                    (inner_run_dir / "quiet.json").write_text(
                        json.dumps({"job_id": f"j-{case_name}", "ram_stage": bad_value})
                    )
                else:
                    (inner_run_dir / "run.yaml").write_text(
                        yaml.safe_dump(
                            {"quiet_cell": {"job_id": f"j-{case_name}", "ram_stage": bad_value}},
                            sort_keys=False,
                        )
                    )
                child = (
                    "import os, pathlib\n"
                    "reg = pathlib.Path(os.environ['CAMPAIGN_QUIET_RUN_DIRS_FILE'])\n"
                    f"reg.write_text({str(inner_run_dir)!r} + '\\n')\n"
                )
                proc = subprocess.run(
                    [
                        str(BENCH_RAM_SH),
                        "--job-id", f"badram-{case_name}",
                        "--ram-root", str(self.ram_root),
                        "--systemctl", str(ctl_bin),
                        "--python", sys.executable,
                        "--quiet-services",
                        "--",
                        sys.executable, "-c", child,
                    ],
                    capture_output=True, text=True,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("ram_stage", proc.stderr)
                self.assertNotIn("TypeError", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)
                self.assertFalse((self.ram_root / f"badram-{case_name}").exists())
                self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)


class QuietCellSchemaAndIntegrationTest(unittest.TestCase):
    def setUp(self):
        from tests.frequency_fixture import patch_frequency
        patch_frequency(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        install_fake_mounts(self)

    def test_schema_and_validator_enforce_quiet_cell_invariants(self):
        for name in ("benchmark-run.schema.json", "profile.schema.json"):
            packaged = TOOLKIT / "campaign_toolkit/schemas" / name
            top_level = TOOLKIT / "schemas" / name
            self.assertEqual(packaged.read_bytes(), top_level.read_bytes())

        schema = json.loads((TOOLKIT / "campaign_toolkit/schemas/benchmark-run.schema.json").read_text())
        self.assertIn("quiet_cell", schema["properties"])

        base_manifest = {
            "quiet_cell": {
                "job_id": "101",
                "accepted": True,
                "cell_exit_code": 0,
                "cell_outcome": "accepted",
                "restored_ok": True,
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
                        "post_state": "active",
                        "restore_verified": True,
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

        bad_verify = json.loads(json.dumps(base_manifest))
        bad_verify["quiet_cell"]["services"][0]["post_state"] = "inactive"
        bad_verify["quiet_cell"]["services"][0]["restore_verified"] = True
        self.assertTrue(validate_run.quiet_cell_errors(bad_verify))

        bad_restored_ok = json.loads(json.dumps(base_manifest))
        bad_restored_ok["quiet_cell"]["restored_ok"] = False
        self.assertTrue(validate_run.quiet_cell_errors(bad_restored_ok))

        bad_exit_accepted = json.loads(json.dumps(base_manifest))
        bad_exit_accepted["quiet_cell"]["cell_exit_code"] = 74
        bad_exit_accepted["quiet_cell"]["accepted"] = True
        self.assertTrue(validate_run.quiet_cell_errors(bad_exit_accepted))

        bad_exit_copied = json.loads(json.dumps(base_manifest))
        bad_exit_copied["quiet_cell"]["cell_exit_code"] = 1
        bad_exit_copied["quiet_cell"]["accepted"] = False
        bad_exit_copied["quiet_cell"]["cell_outcome"] = "failed"
        bad_exit_copied["quiet_cell"]["ram_stage"]["copied_to"] = "data/results/p/s/r"
        self.assertTrue(validate_run.quiet_cell_errors(bad_exit_copied))

        # Nonzero exit without an explicit accept/discard record must fail closed.
        missing_discard = json.loads(json.dumps(base_manifest))
        missing_discard["quiet_cell"]["cell_exit_code"] = 74
        missing_discard["quiet_cell"].pop("accepted", None)
        missing_discard["quiet_cell"].pop("cell_outcome", None)
        missing_discard["quiet_cell"]["ram_stage"]["copied_to"] = None
        errs = validate_run.quiet_cell_errors(missing_discard)
        self.assertTrue(any("accepted" in e for e in errs), errs)
        self.assertTrue(any("cell_outcome" in e for e in errs), errs)

        # Discard outcome without accepted: false must fail closed.
        missing_accepted = json.loads(json.dumps(base_manifest))
        missing_accepted["quiet_cell"]["cell_exit_code"] = 0
        missing_accepted["quiet_cell"]["cell_outcome"] = "failed"
        missing_accepted["quiet_cell"].pop("accepted", None)
        self.assertTrue(validate_run.quiet_cell_errors(missing_accepted))

        # Unverified restore with accepted: true must fail closed.
        bad_restore_accepted = json.loads(json.dumps(base_manifest))
        bad_restore_accepted["quiet_cell"]["services"][0]["restore_status"] = "failed"
        bad_restore_accepted["quiet_cell"]["services"][0]["restore_error"] = "failed"
        bad_restore_accepted["quiet_cell"]["services"][0]["restore_verified"] = False
        bad_restore_accepted["quiet_cell"]["services"][0]["post_state"] = "failed"
        bad_restore_accepted["quiet_cell"]["restored_ok"] = False
        bad_restore_accepted["quiet_cell"]["accepted"] = True
        self.assertTrue(validate_run.quiet_cell_errors(bad_restore_accepted))

        # Omitted RAM-stage target (ram_root / stage_dir) when enabled=true must fail closed.
        for field in ("ram_root", "stage_dir"):
            for bad_val in (None, "", "   "):
                omitted_target = json.loads(json.dumps(base_manifest))
                omitted_target["quiet_cell"]["ram_stage"][field] = bad_val
                errs = validate_run.quiet_cell_errors(omitted_target)
                self.assertTrue(any(field in e for e in errs), f"{field}={bad_val!r}: {errs}")

        # Omitted restored_ok or omitted restore_verified must fail both schema and validator.
        missing_restored_ok = json.loads(json.dumps(base_manifest))
        missing_restored_ok["quiet_cell"].pop("restored_ok")
        with self.assertRaises(jsonschema_lite.ValidationError):
            jsonschema_lite.validate(missing_restored_ok["quiet_cell"], schema["properties"]["quiet_cell"])
        self.assertTrue(
            any("restored_ok" in e for e in validate_run.quiet_cell_errors(missing_restored_ok))
        )

        missing_restore_verified = json.loads(json.dumps(base_manifest))
        missing_restore_verified["quiet_cell"]["services"][0].pop("restore_verified")
        with self.assertRaises(jsonschema_lite.ValidationError):
            jsonschema_lite.validate(missing_restore_verified["quiet_cell"], schema["properties"]["quiet_cell"])
        self.assertTrue(
            any("restore_verified" in e for e in validate_run.quiet_cell_errors(missing_restore_verified))
        )

        # restore_verified=true with post_state=None must fail closed.
        missing_post_state = json.loads(json.dumps(base_manifest))
        missing_post_state["quiet_cell"]["services"][0]["post_state"] = None
        self.assertTrue(
            any("post_state" in e for e in validate_run.quiet_cell_errors(missing_post_state))
        )

        # Sidecar validation in quiet_cell_errors(manifest, run_dir): missing, corrupt, or mismatched fails.
        sidecar_dir = self.root / "sidecar-check"
        sidecar_dir.mkdir()
        self.assertTrue(
            any("missing quiet.json" in e for e in validate_run.quiet_cell_errors(base_manifest, sidecar_dir))
        )
        quiet_cell.write_sidecar(sidecar_dir, base_manifest["quiet_cell"])
        self.assertEqual(validate_run.quiet_cell_errors(base_manifest, sidecar_dir), [])
        (sidecar_dir / "quiet.json").write_text("{not-json")
        self.assertTrue(
            any("quiet.json" in e for e in validate_run.quiet_cell_errors(base_manifest, sidecar_dir))
        )
        self.assertTrue(
            any("quiet.json" in e for e in validate_run.quiet_cell_errors({}, sidecar_dir))
        )
        (sidecar_dir / "quiet.json").write_text("{}\n")
        self.assertTrue(validate_run.quiet_cell_errors({}, sidecar_dir))
        drifted = json.loads(json.dumps(base_manifest["quiet_cell"]))
        drifted["job_id"] = "other"
        quiet_cell.write_sidecar(sidecar_dir, drifted)
        self.assertTrue(
            any("disagrees" in e for e in validate_run.quiet_cell_errors(base_manifest, sidecar_dir))
        )

    def test_report_run_renders_quiet_cell_line_from_manifest_or_sidecar(self):
        run_dir = self.root / "run"
        run_dir.mkdir()
        record = {
            "job_id": "202",
            "restored_ok": False,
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
                    "post_state": "active",
                    "restore_verified": True,
                },
                {
                    "unit": "docker.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "failed",
                    "restore_error": "unit masked",
                    "post_state": "inactive",
                    "restore_verified": False,
                },
            ],
        }
        self.assertEqual(report_run.quiet_cell_lines({}, run_dir), [])
        lines_manifest = report_run.quiet_cell_lines({"quiet_cell": record}, run_dir)
        self.assertEqual(len(lines_manifest), 1)
        self.assertIn("`kache.service` (stopped -> restored, verified active)", lines_manifest[0])
        self.assertIn(
            "`docker.service` (stopped -> restore failed: unit masked, state: inactive)",
            lines_manifest[0],
        )

        quiet_cell.write_sidecar(run_dir, record)
        lines_sidecar = report_run.quiet_cell_lines({}, run_dir)
        self.assertEqual(lines_sidecar, lines_manifest)

    def _build_fake_16t_campaign(
        self,
        data_root_check_dir: pathlib.Path,
        *,
        profile_quiet_cell: dict | None = None,
        pinned_exit_code: int | None = None,
    ):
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

        profile_entry = {
            "name": "evo2-fake-16c",
            "role": "measurement",
            "placement": "declared",
            "cpu": "Fake Zen5 16C",
            "logical_cpus": 16,
            "l3": "0-7: 32 MiB; 8-15: 32 MiB",
            "thread_rows": [
                {"threads": 16, "measured": "0-15", "observer": ""},
            ],
        }
        if profile_quiet_cell is not None:
            profile_entry["quiet_cell"] = profile_quiet_cell

        (camp / "benchmarks/profiles.yaml").write_text(yaml.safe_dump({
            "schema_version": 1,
            "profiles": [profile_entry],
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
        if pinned_exit_code is not None:
            pinned.write_text(
                "#!/usr/bin/env bash\n"
                "# boundary-protocol: b1\n"
                "set -euo pipefail\n"
                "shift\n"
                "[[ ${1:-} == -- ]] && shift\n"
                "for a in \"$@\"; do\n"
                "  if [[ \"$a\" == \"verify\" ]]; then exec \"$@\"; fi\n"
                "done\n"
                f"echo 'pinned.sh: refused cell (exit {pinned_exit_code})' >&2\n"
                f"exit {pinned_exit_code}\n"
            )
        else:
            pinned.write_text(
                "#!/usr/bin/env bash\n"
                "# boundary-protocol: b1\n"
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
        ram_root = make_test_ram_root(self)
        ctl_bin, ctl_log = make_fake_systemctl(self.root)
        # Declare quiet_cell.ram_root directly in the profile (NO CAMPAIGN_BENCH_RAM_ROOT env!).
        camp, lib = self._build_fake_16t_campaign(
            self.root / "campaign/data/results",
            profile_quiet_cell={
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        )

        env_patch = {
            "SLURM_JOB_ID": "9001",
            "CAMPAIGN_QUIET_CELL": "1",
            "CAMPAIGN_QUIET_SYSTEMCTL": str(ctl_bin),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(record_run, "online_cpus", return_value=set(range(16))), \
             mock.patch.object(record_run, "l3_domain", side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \
             mock.patch.object(record_run, "require_boost_disabled", return_value=None):
            os.environ.pop("CAMPAIGN_BENCH_RAM_ROOT", None)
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

        # Requirement 1 & 2: quiet_cell recorded in manifest and sidecar, services stopped, restored & verified.
        qc = manifest["quiet_cell"]
        self.assertEqual(qc["job_id"], "9001")
        self.assertTrue(qc["accepted"])
        self.assertTrue(qc["restored_ok"])
        self.assertTrue(qc["ram_stage"]["enabled"])
        self.assertEqual(qc["ram_stage"]["ram_root"], str(ram_root))
        self.assertTrue(qc["ram_stage"]["cleaned"])
        self.assertGreater(qc["ram_stage"]["peak_bytes"], 0)
        self.assertEqual(
            [(s["unit"], s["stop_status"], s["restore_status"], s["post_state"], s["restore_verified"])
             for s in qc["services"]],
            [
                ("kache.service", "stopped", "restored", "active", True),
                ("docker.service", "stopped", "restored", "active", True),
            ],
        )
        self.assertEqual(json.loads((run_dir / "quiet.json").read_text()), qc)
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)

        # Report page carries the 1-line quiet-cell summary and points raw data at data/results/...
        report_text = (run_dir / "report.md").read_text()
        self.assertIn("- quiet cell: RAM stage `", report_text)
        self.assertIn("`kache.service` (stopped -> restored, verified active)", report_text)
        self.assertIn("`docker.service` (stopped -> restored, verified active)", report_text)
        self.assertIn(f"- raw data: `data/results/evo2-fake-16c/tiny/{run_dir.name}/`", report_text)

        # Manifest validates cleanly.
        descriptor.set_root(camp)
        self.assertEqual(validate_run.validate(run_dir / "run.yaml", check_git=False), [])

    def test_record_run_exit_74_fails_closed_restores_and_cleans_ram(self):
        ram_root = make_test_ram_root(self)
        ctl_bin, ctl_log = make_fake_systemctl(self.root)
        camp, lib = self._build_fake_16t_campaign(
            self.root / "campaign/data/results",
            pinned_exit_code=74,
        )

        env_patch = {
            "SLURM_JOB_ID": "9074",
            "CAMPAIGN_QUIET_CELL": "1",
            "CAMPAIGN_BENCH_RAM_ROOT": str(ram_root),
            "CAMPAIGN_QUIET_SYSTEMCTL": str(ctl_bin),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(record_run, "online_cpus", return_value=set(range(16))), \
             mock.patch.object(record_run, "l3_domain", side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \
             mock.patch.object(record_run, "require_boost_disabled", return_value=None):
            with self.assertRaises(SystemExit) as ctx:
                record_run.main(
                    ["evo2-fake-16c", "tiny", "--checkout", str(lib), "--allow-local-commits", "--no-publish", "--aa", "2"],
                    root=camp,
                )
        self.assertIn("exit 74", str(ctx.exception))
        self.assertFalse((ram_root / "9074").exists())
        self.assertFalse((camp / "data/results").exists())
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)

    def test_record_run_unverified_restore_exits_nonzero_and_publish_refuses(self):
        ram_root = make_test_ram_root(self)
        ctl_bin, _ctl_log = make_fake_systemctl(
            self.root,
            post_start_states={"docker.service": "failed"},
        )
        camp, lib = self._build_fake_16t_campaign(self.root / "campaign/data/results")

        env_patch = {
            "SLURM_JOB_ID": "9099",
            "CAMPAIGN_QUIET_CELL": "1",
            "CAMPAIGN_BENCH_RAM_ROOT": str(ram_root),
            "CAMPAIGN_QUIET_SYSTEMCTL": str(ctl_bin),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(record_run, "online_cpus", return_value=set(range(16))), \
             mock.patch.object(record_run, "l3_domain", side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \
             mock.patch.object(record_run, "require_boost_disabled", return_value=None):
            rc = record_run.main(
                ["evo2-fake-16c", "tiny", "--checkout", str(lib), "--allow-local-commits", "--no-publish"],
                root=camp,
            )
        self.assertEqual(rc, 79)  # measured-not-accepted (#186)
        self.assertFalse((ram_root / "9099").exists())
        runs = list((camp / "data/results/evo2-fake-16c/tiny").iterdir())
        self.assertEqual(len(runs), 1)
        run_dir = runs[0]
        manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        self.assertFalse(manifest["quiet_cell"]["restored_ok"])
        self.assertFalse(manifest["quiet_cell"]["accepted"])
        # Remove local_commits_allowed so publish_report reaches the quiet_cell gate specifically.
        manifest.pop("local_commits_allowed", None)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        descriptor.set_root(camp)
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("quiet_cell", str(ctx.exception))

        # Nonzero cell_exit_code WITHOUT an accepted/cell_outcome field must also fail closed.
        no_discard = yaml.safe_load((run_dir / "run.yaml").read_text())
        no_discard["quiet_cell"]["restored_ok"] = True
        no_discard["quiet_cell"]["cell_exit_code"] = 1
        no_discard["quiet_cell"].pop("accepted", None)
        no_discard["quiet_cell"].pop("cell_outcome", None)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(no_discard, sort_keys=False))
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("non-accepted quiet_cell", str(ctx.exception))

        # Uncleaned RAM stage must also fail closed in publish_report.
        uncleaned = yaml.safe_load((run_dir / "run.yaml").read_text())
        uncleaned["quiet_cell"]["cell_exit_code"] = 0
        uncleaned["quiet_cell"]["accepted"] = True
        uncleaned["quiet_cell"]["cell_outcome"] = "accepted"
        uncleaned["quiet_cell"]["ram_stage"]["cleaned"] = False
        (run_dir / "run.yaml").write_text(yaml.safe_dump(uncleaned, sort_keys=False))
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("ram_stage.cleaned is false", str(ctx.exception))

    def test_record_run_over_8gib_budget_fails_closed_restores_and_cleans_ram(self):
        ram_root = make_test_ram_root(self)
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
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)

    def test_bench_ram_wrapping_record_run_finalizes_manifest_and_fail_closes_on_restore_error(self):
        ram_root = make_test_ram_root(self)
        ctl_bin, ctl_log = make_fake_systemctl(self.root)
        camp, lib = self._build_fake_16t_campaign(
            self.root / "campaign/data/results",
            profile_quiet_cell={
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        )
        prof_yaml = self.root / "outer-profile.yaml"
        prof_yaml.write_text(yaml.safe_dump({
            "name": "evo2-fake-16c",
            "cpu": "Fake Zen5 16C",
            "logical_cpus": 16,
            "quiet_cell": {
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        }))
        runner_py = self.root / "run_record.py"
        runner_py.write_text(
            "import os, pathlib, subprocess, sys\n"
            "from unittest import mock\n"
            "from campaign_toolkit import frequency, record_run\n"
            "camp, lib = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
            "def _run_pinned(args, *, sampler, env, **kwargs):\n"
            "    result = subprocess.run(args, env=env, **kwargs)\n"
            "    if sampler is not None and result.returncode == 0:\n"
            "        sampler._pin_thread()\n"
            "        sampler.take()\n"
            "    return result\n"
            "with mock.patch.object(record_run, 'online_cpus', return_value=set(range(16))), \\\n"
            "     mock.patch.object(record_run, 'l3_domain', side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \\\n"
            "     mock.patch.object(record_run, 'require_boost_disabled', return_value=None), \\\n"
            "     mock.patch.object(frequency, 'run_pinned', side_effect=_run_pinned):\n"
            "    rc = record_run.main(['evo2-fake-16c', 'tiny', '--checkout', str(lib), '--allow-local-commits', '--no-publish', '--label', 'outer'], root=camp)\n"
            "sys.exit(rc)\n"
        )

        # 1. Happy path: bench_ram.sh wraps record_run (outer_services=True); record_run validates
        # cleanly while restore is pending, and bench_ram.sh finalizes accepted=True & restored_ok=True.
        ok = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--profile", str(prof_yaml),
                "--job-id", "outer1",
                "--threads", "16",
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--",
                sys.executable, str(runner_py), str(camp), str(lib),
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertFalse((ram_root / "outer1").exists())
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        runs = sorted((camp / "data/results/evo2-fake-16c/tiny").iterdir())
        self.assertEqual(len(runs), 1)
        run_dir = runs[0]
        manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        qc = manifest["quiet_cell"]
        self.assertTrue(qc["restored_ok"])
        self.assertTrue(qc["accepted"])
        self.assertEqual(qc["cell_outcome"], "accepted")
        self.assertTrue(qc["ram_stage"]["cleaned"])
        self.assertEqual(json.loads((run_dir / "quiet.json").read_text()), qc)
        self.assertIn("`kache.service` (stopped -> restored, verified active)", (run_dir / "report.md").read_text())
        descriptor.set_root(camp)
        self.assertEqual(validate_run.validate(run_dir / "run.yaml", check_git=False), [])

        ver = subprocess.run(
            [
                sys.executable, "-m", "campaign_toolkit.quiet_cell", "verify",
                "--profile", str(prof_yaml),
                "--job-id", "outer1",
                "--quiet-json", str(run_dir),
                "--systemctl", str(ctl_bin),
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(ver.returncode, 0, ver.stderr)

        # 2. Sidecar-only quiet.json failure: even if manifest["quiet_cell"] is absent,
        # publish_report must still refuse an unaccepted/unrestored quiet.json sidecar.
        manifest_no_qc = dict(manifest)
        manifest_no_qc.pop("quiet_cell", None)
        manifest_no_qc.pop("local_commits_allowed", None)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest_no_qc, sort_keys=False))
        bad_sidecar = dict(qc, accepted=False, cell_outcome="failed", restored_ok=False)
        quiet_cell.write_sidecar(run_dir, bad_sidecar)
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("quiet_cell", str(ctx.exception))

        # 3. Outer restore failure: bench_ram.sh marks the saved run measured-not-accepted and exits 79.
        fail_dir = self.root / "outer-bad-ctl"
        fail_dir.mkdir()
        fail_ctl, _ = make_fake_systemctl(fail_dir, post_start_states={"docker.service": "failed"})
        # Clean previous run dir so fake-harness zero-disk-write check stays green.
        for old in (camp / "data/results/evo2-fake-16c/tiny").iterdir():
            for child in sorted(old.rglob("*"), reverse=True):
                child.unlink() if child.is_file() else child.rmdir()
            old.rmdir()
        (camp / "data/results/evo2-fake-16c/tiny").rmdir()
        (camp / "data/results/evo2-fake-16c").rmdir()
        (camp / "data/results").rmdir()
        bad = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--profile", str(prof_yaml),
                "--job-id", "outer2",
                "--threads", "16",
                "--systemctl", str(fail_ctl),
                "--python", sys.executable,
                "--",
                sys.executable, str(runner_py), str(camp), str(lib),
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(bad.returncode, run_state.EXIT_MEASURED_NOT_ACCEPTED, bad.stderr)
        self.assertFalse((ram_root / "outer2").exists())
        runs2 = sorted((camp / "data/results/evo2-fake-16c/tiny").iterdir())
        self.assertEqual(len(runs2), 1)
        state_file = runs2[0] / run_state.STATE_FILE
        self.assertTrue(state_file.is_file(), "outer restore failure must mark STATE for discovery")
        self.assertEqual(state_file.read_text().splitlines()[0], "STATE: measured-not-accepted")
        state = run_state.read_state(runs2[0])
        self.assertEqual(state["step"], "publication")
        self.assertFalse(state["publish"])
        self.assertIn("restored_ok", state["error"])
        m2 = yaml.safe_load((runs2[0] / "run.yaml").read_text())
        self.assertFalse(m2["quiet_cell"]["restored_ok"])
        self.assertFalse(m2["quiet_cell"]["accepted"])
        self.assertEqual(m2["quiet_cell"]["cell_outcome"], "failed")
        m2.pop("local_commits_allowed", None)
        (runs2[0] / "run.yaml").write_text(yaml.safe_dump(m2, sort_keys=False))
        with self.assertRaises(SystemExit) as ctx2:
            publish_report.publish(runs2[0])
        self.assertIn("quiet_cell", str(ctx2.exception))

    def test_bench_ram_wrapping_record_run_defers_publish_until_after_restore(self):
        # Fixed-input repro: bench_ram.sh wraps record_run.py with publishing enabled
        # (no --no-publish / --allow-local-commits). Previously record_run.py called
        # publish_report before bench_ram.sh restored kache.service/docker.service,
        # causing publish_report to abort with non-accepted quiet_cell and bench_ram.sh
        # to mark the succeeded cell FAILED.
        ram_root = make_test_ram_root(self)
        ctl_bin, ctl_log = make_fake_systemctl(self.root)
        camp, lib = self._build_fake_16t_campaign(
            self.root / "campaign/data/results",
            profile_quiet_cell={
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        )
        prof_yaml = self.root / "outer-pub-profile.yaml"
        suite_path = camp / "benchmarks/suites/tiny.yaml"
        suite_doc = yaml.safe_load(suite_path.read_text())
        suite_doc["invalidated_by"] = ["src/**"]
        suite_doc["stale_after"] = 10
        suite_path.write_text(yaml.safe_dump(suite_doc, sort_keys=False))
        subprocess.run(["git", "-C", str(camp), "add", "benchmarks/suites/tiny.yaml"], check=True)
        subprocess.run(["git", "-C", str(camp), "commit", "-q", "-m", "add invalidated_by"], check=True)
        prof_yaml.write_text(yaml.safe_dump({
            "name": "evo2-fake-16c",
            "cpu": "Fake Zen5 16C",
            "logical_cpus": 16,
            "quiet_cell": {
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        }))
        runner_py = self.root / "run_record_pub.py"
        runner_py.write_text(
            "import pathlib, subprocess, sys\n"
            "from unittest import mock\n"
            "from campaign_toolkit import frequency, record_run\n"
            "camp, lib = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
            "def _run_pinned(args, *, sampler, env, **kwargs):\n"
            "    result = subprocess.run(args, env=env, **kwargs)\n"
            "    if sampler is not None and result.returncode == 0:\n"
            "        sampler._pin_thread()\n"
            "        sampler.take()\n"
            "    return result\n"
            "with mock.patch.object(record_run, 'online_cpus', return_value=set(range(16))), \\\n"
            "     mock.patch.object(record_run, 'l3_domain', side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \\\n"
            "     mock.patch.object(record_run, 'require_boost_disabled', return_value=None), \\\n"
            "     mock.patch.object(record_run, 'require_commits_on_remote', return_value=None), \\\n"
            "     mock.patch.object(frequency, 'run_pinned', side_effect=_run_pinned):\n"
            "    rc = record_run.main(['evo2-fake-16c', 'tiny', '--checkout', str(lib), '--label', 'outerpub'], root=camp)\n"
            "sys.exit(rc)\n"
        )
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--profile", str(prof_yaml),
                "--job-id", "outerpub1",
                "--threads", "16",
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--",
                sys.executable, str(runner_py), str(camp), str(lib),
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        runs = sorted((camp / "data/results/evo2-fake-16c/tiny").iterdir())
        self.assertEqual(len(runs), 1)
        run_dir = runs[0]
        manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        self.assertTrue(manifest["quiet_cell"]["accepted"])
        self.assertTrue(manifest["quiet_cell"]["restored_ok"])
        self.assertEqual(manifest["quiet_cell"]["cell_outcome"], "accepted")
        # Published page exists under result/...
        published = list((camp / "result").rglob("*.md"))
        self.assertTrue(published, "deferred outer publish did not write published report")

    def _bench_ram_with_failing_final_report(self, label, after_record, break_report=True):
        """bench_ram.sh around a recording whose final report_run fails; `after_record` edits the runs first."""
        ram_root = make_test_ram_root(self)
        ctl_bin, ctl_log = make_fake_systemctl(self.root)
        camp, lib = self._build_fake_16t_campaign(
            self.root / "campaign/data/results",
            profile_quiet_cell={
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        )
        prof_yaml = self.root / "outer-pub-report-fail.yaml"
        suite_path = camp / "benchmarks/suites/tiny.yaml"
        suite_doc = yaml.safe_load(suite_path.read_text())
        suite_doc["invalidated_by"] = ["src/**"]
        suite_doc["stale_after"] = 10
        suite_path.write_text(yaml.safe_dump(suite_doc, sort_keys=False))
        subprocess.run(["git", "-C", str(camp), "add", "benchmarks/suites/tiny.yaml"], check=True)
        subprocess.run(["git", "-C", str(camp), "commit", "-q", "-m", "add invalidated_by"], check=True)
        prof_yaml.write_text(yaml.safe_dump({
            "name": "evo2-fake-16c",
            "cpu": "Fake Zen5 16C",
            "logical_cpus": 16,
            "quiet_cell": {
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        }))
        runner_py = self.root / "run_record_pub_report_fail.py"
        runner_py.write_text(
            "import pathlib, subprocess, sys\n"
            "from unittest import mock\n"
            "from campaign_toolkit import frequency, record_run\n"
            "camp, lib = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
            "def _run_pinned(args, *, sampler, env, **kwargs):\n"
            "    result = subprocess.run(args, env=env, **kwargs)\n"
            "    if sampler is not None and result.returncode == 0:\n"
            "        sampler._pin_thread()\n"
            "        sampler.take()\n"
            "    return result\n"
            "with mock.patch.object(record_run, 'online_cpus', return_value=set(range(16))), \\\n"
            "     mock.patch.object(record_run, 'l3_domain', side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \\\n"
            "     mock.patch.object(record_run, 'require_boost_disabled', return_value=None), \\\n"
            "     mock.patch.object(record_run, 'require_commits_on_remote', return_value=None), \\\n"
            "     mock.patch.object(frequency, 'run_pinned', side_effect=_run_pinned):\n"
            "    rc = record_run.main(['evo2-fake-16c', 'tiny', '--checkout', str(lib), '--label', '" + label + "'], root=camp)\n"
            + after_record +
            ("# Break the saved CSV after record_run succeeds so bench_ram.sh's final report_run fails.\n"
               "for csv_file in (camp / 'data/results/evo2-fake-16c/tiny').rglob('run*.csv'):\n"
               "    csv_file.unlink()\n" if break_report else "sys.exit(1)\n")
            + "sys.exit(rc)\n"
        )
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--profile", str(prof_yaml),
                "--job-id", "outerrepfail1",
                "--threads", "16",
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--",
                sys.executable, str(runner_py), str(camp), str(lib),
            ],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": self.pythonpath},
        )
        return r, ctl_log, camp

    def test_bench_ram_never_marks_a_partial_run_measured_when_final_report_run_fails(self):
        r, _, camp = self._bench_ram_with_failing_final_report("partfail", (
            "import yaml\n"
            "for path in (camp / 'data/results/evo2-fake-16c/tiny').rglob('run.yaml'):\n"
            "    manifest = yaml.safe_load(path.read_text())\n"
            "    manifest['failed_cells'] = [{'cell': 'run1-small-16t'}]\n"
            "    path.write_text(yaml.safe_dump(manifest, sort_keys=False))\n"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("the measurement is incomplete", r.stderr)
        (run_dir,) = (camp / "data/results/evo2-fake-16c/tiny").iterdir()
        self.assertFalse((run_dir / run_state.STATE_FILE).exists())

    def test_bench_ram_marks_measured_not_accepted_and_skips_publish_when_final_report_run_fails(self):
        r, ctl_log, camp = self._bench_ram_with_failing_final_report("repfail", "")
        self.assertEqual(r.returncode, run_state.EXIT_MEASURED_NOT_ACCEPTED, r.stdout + r.stderr)
        self.assertEqual(read_systemctl_log(ctl_log), EXPECTED_STOP_RESTORE_VERIFY)
        runs = sorted((camp / "data/results/evo2-fake-16c/tiny").iterdir())
        self.assertEqual(len(runs), 1)
        run_dir = runs[0]
        state_file = run_dir / run_state.STATE_FILE
        self.assertTrue(state_file.is_file(), "failed final report_run must mark STATE")
        self.assertEqual(state_file.read_text().splitlines()[0], "STATE: measured-not-accepted")
        state = run_state.read_state(run_dir)
        self.assertEqual(state["step"], "report_run")
        self.assertTrue(state["publish"])
        self.assertEqual(state["suite_id"], "tiny")
        # The stale pre-restore report.md must not be published when final report_run failed.
        published = list((camp / "result").rglob("*.md")) if (camp / "result").exists() else []
        self.assertEqual(published, [], f"stale report was published after report_run failure: {published}")

    def test_bench_ram_finalizes_a_completed_arm_although_a_later_arm_fails(self):
        # Arm "arma" completes; the command then records arm "armb", which fails, and exits nonzero.
        r, _, camp = self._bench_ram_with_failing_final_report("arma", (
            "assert rc == 0, rc\n"
            "with mock.patch.object(record_run, 'online_cpus', return_value=set(range(16))), \\\n"
            "     mock.patch.object(record_run, 'require_boost_disabled', return_value=None), \\\n"
            "     mock.patch.object(record_run, 'require_commits_on_remote', return_value=None), \\\n"
            "     mock.patch.object(record_run, 'build', side_effect=SystemExit('arm b build failed')):\n"
            "    record_run.main(['evo2-fake-16c', 'tiny', '--checkout', str(lib), '--label', 'armb'], root=camp)\n"),
            break_report=False)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("arm b build failed", r.stderr)
        (run_dir,) = (camp / "data/results/evo2-fake-16c/tiny").glob("*-arma")
        manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        self.assertTrue(manifest["quiet_cell"]["accepted"], r.stderr)
        self.assertEqual(manifest["quiet_cell"]["cell_outcome"], "accepted")
        self.assertFalse((run_dir / run_state.STATE_FILE).exists())
        self.assertTrue(list((camp / "result").rglob("*.md")), "the completed arm was not published")

    def test_bench_ram_keeps_the_state_of_a_refused_arm_although_a_later_arm_fails(self):
        r, _, camp = self._bench_ram_with_failing_final_report("arma", "rc = 1  # a later arm failed\n")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        (run_dir,) = (camp / "data/results/evo2-fake-16c/tiny").iterdir()
        self.assertEqual(run_state.read_state(run_dir)["step"], "report_run")

    def test_validate_and_publish_fail_closed_on_incomplete_quiet_cell_and_sidecar(self):
        ram_root = make_test_ram_root(self)
        ctl_bin, _ctl_log = make_fake_systemctl(self.root)
        camp, lib = self._build_fake_16t_campaign(
            self.root / "campaign/data/results",
            profile_quiet_cell={
                "ram_root": str(ram_root),
                "max_bytes": 10 * 1024 * 1024,
                "user_units": ["kache.service", "docker.service"],
            },
        )
        env_patch = {
            "SLURM_JOB_ID": "9123",
            "CAMPAIGN_QUIET_CELL": "1",
            "CAMPAIGN_QUIET_SYSTEMCTL": str(ctl_bin),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(record_run, "online_cpus", return_value=set(range(16))), \
             mock.patch.object(record_run, "l3_domain", side_effect=lambda c: set(range(8)) if c < 8 else set(range(8, 16))), \
             mock.patch.object(record_run, "require_boost_disabled", return_value=None):
            os.environ.pop("CAMPAIGN_BENCH_RAM_ROOT", None)
            rc = record_run.main(
                ["evo2-fake-16c", "tiny", "--checkout", str(lib), "--allow-local-commits", "--no-publish", "--label", "failclosed"],
                root=camp,
            )
        self.assertEqual(rc, 0)
        run_dir = next((camp / "data/results/evo2-fake-16c/tiny").iterdir())
        orig_manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        orig_manifest.pop("local_commits_allowed", None)
        orig_qc = json.loads(json.dumps(orig_manifest["quiet_cell"]))

        def reset():
            (run_dir / "run.yaml").write_text(yaml.safe_dump(orig_manifest, sort_keys=False))
            quiet_cell.write_sidecar(run_dir, orig_qc)

        reset()
        descriptor.set_root(camp)
        self.assertEqual(validate_run.validate(run_dir / "run.yaml", check_git=False), [])

        # 1. Omitted RAM-stage target (ram_root / stage_dir) fails both validate_run and publish_report.
        for field in ("ram_root", "stage_dir"):
            reset()
            m = json.loads(json.dumps(orig_manifest))
            m["quiet_cell"]["ram_stage"][field] = None
            (run_dir / "run.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
            quiet_cell.write_sidecar(run_dir, m["quiet_cell"])
            self.assertTrue(validate_run.validate(run_dir / "run.yaml", check_git=False))
            with self.assertRaises(SystemExit) as ctx:
                publish_report.publish(run_dir)
            self.assertIn("omitted RAM-stage", str(ctx.exception))

        # 2. Omitted restored_ok or restore_verified fails both validate_run and publish_report.
        reset()
        m = json.loads(json.dumps(orig_manifest))
        m["quiet_cell"].pop("restored_ok")
        (run_dir / "run.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
        quiet_cell.write_sidecar(run_dir, m["quiet_cell"])
        self.assertTrue(validate_run.validate(run_dir / "run.yaml", check_git=False))
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("restored_ok", str(ctx.exception))

        reset()
        m = json.loads(json.dumps(orig_manifest))
        m["quiet_cell"]["services"][0].pop("restore_verified")
        (run_dir / "run.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
        quiet_cell.write_sidecar(run_dir, m["quiet_cell"])
        self.assertTrue(validate_run.validate(run_dir / "run.yaml", check_git=False))
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("unverified quiet-cell", str(ctx.exception))

        # 3. Omitted accepted / cell_exit_code / cell_outcome fails publish_report.
        for key in ("accepted", "cell_exit_code", "cell_outcome"):
            reset()
            m = json.loads(json.dumps(orig_manifest))
            m["quiet_cell"].pop(key)
            (run_dir / "run.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
            quiet_cell.write_sidecar(run_dir, m["quiet_cell"])
            with self.assertRaises(SystemExit) as ctx:
                publish_report.publish(run_dir)
            self.assertIn("non-accepted quiet_cell", str(ctx.exception))

        # 4. Missing quiet.json sidecar when run.yaml has quiet_cell fails validate, publish, and verify.
        reset()
        (run_dir / "quiet.json").unlink()
        self.assertTrue(
            any("missing quiet.json" in e for e in validate_run.validate(run_dir / "run.yaml", check_git=False))
        )
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("quiet.json is missing", str(ctx.exception))
        ver_missing = quiet_cell.verify_restored_state(
            quiet_json=run_dir,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(ver_missing["ok"])
        self.assertTrue(
            any("missing quiet.json" in p for p in ver_missing["problems"]),
            ver_missing["problems"],
        )

        # 5. Sidecar-only incomplete/empty/corrupt/invalid quiet.json fails both validate and publish.
        for label, payload in (
            ("empty-object", "{}\n"),
            ("non-object", "[]\n"),
            ("missing-restored-ok", json.dumps({k: v for k, v in orig_qc.items() if k != "restored_ok"})),
            ("missing-stage-dir", json.dumps({
                **orig_qc,
                "ram_stage": {**orig_qc["ram_stage"], "stage_dir": ""},
            })),
            ("invalid-outcome", json.dumps({**orig_qc, "cell_outcome": "bogus"})),
            ("accepted-uncleaned", json.dumps({
                **orig_qc,
                "ram_stage": {**orig_qc["ram_stage"], "cleaned": False},
            })),
        ):
            with self.subTest(sidecar_case=label):
                reset()
                m = json.loads(json.dumps(orig_manifest))
                m.pop("quiet_cell")
                (run_dir / "run.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
                (run_dir / "quiet.json").write_text(payload)
                self.assertTrue(validate_run.validate(run_dir / "run.yaml", check_git=False))
                with self.assertRaises(SystemExit):
                    publish_report.publish(run_dir)

        # 6. Mismatched quiet.json vs run.yaml quiet_cell fails validate, publish, and verify.
        reset()
        mismatched = json.loads(json.dumps(orig_qc))
        mismatched["job_id"] = "different-job"
        quiet_cell.write_sidecar(run_dir, mismatched)
        self.assertTrue(
            any("disagrees" in e for e in validate_run.validate(run_dir / "run.yaml", check_git=False))
        )
        with self.assertRaises(SystemExit) as ctx:
            publish_report.publish(run_dir)
        self.assertIn("disagrees", str(ctx.exception))
        ver_mismatch = quiet_cell.verify_restored_state(
            quiet_json=run_dir,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(ver_mismatch["ok"])
        self.assertTrue(
            any("disagrees" in p for p in ver_mismatch["problems"]),
            ver_mismatch["problems"],
        )


class QuietCellKacheFalseNegativeRegressionTest(unittest.TestCase):
    """Fixed-input regression tests for issue #149 (false kache FAILED verdict on succeeded cells)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        install_fake_mounts(self)
        self.ram_root = make_test_ram_root(self)

    def _write_saved_16t_quiet_json(self, job_id: str = "481516") -> pathlib.Path:
        qjson = self.root / f"quiet-{job_id}.json"
        qjson.write_text(json.dumps({
            "job_id": job_id,
            "accepted": True,
            "cell_exit_code": 0,
            "cell_outcome": "accepted",
            "ram_stage": {
                "enabled": True,
                "ram_root": str(self.ram_root),
                "stage_dir": str(self.ram_root / job_id),
                "max_bytes": 8 * 1024**3,
                "peak_bytes": 4096,
                "copied_to": "data/results/evo2-zen5-16c/suite/run1",
                "cleaned": True,
            },
            "services_requested": True,
            "restored_ok": True,
            "services": [
                {
                    "unit": "kache.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
                {
                    "unit": "docker.service",
                    "scope": "user",
                    "stop_status": "stopped",
                    "stop_error": None,
                    "restore_status": "restored",
                    "restore_error": None,
                    "post_state": "active",
                    "restore_verified": True,
                },
            ],
        }, indent=2) + "\n")
        return qjson

    def test_verify_populates_slurm_systemd_user_env_for_kache_check(self):
        # Fixed-input repro: Slurm shell omits (or empties) XDG_RUNTIME_DIR / DBUS_SESSION_BUS_ADDRESS.
        # Real `systemctl --user is-active kache.service` fails with "Failed to connect to bus" unless
        # systemd_user_env() fills them, which verify_restored_state() previously skipped.
        fake_runtime = self.root / "run-user-1000"
        fake_runtime.mkdir()
        fake_bus = fake_runtime / "bus"
        fake_bus.write_text("")
        seen_envs = []

        def strict_dbus_runner(cmd, **kwargs):
            env = kwargs.get("env") or {}
            seen_envs.append(dict(env))
            if not env.get("XDG_RUNTIME_DIR") or not env.get("DBUS_SESSION_BUS_ADDRESS"):
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Failed to connect to bus: No medium found\n"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")

        qjson = self._write_saved_16t_quiet_json("481516")
        orig_path = quiet_cell.pathlib.Path

        def fake_path(value, *args):
            if str(value) == f"/run/user/{os.getuid()}" and not args:
                return fake_runtime
            return orig_path(value, *args)

        for label, base_env in (
            ("missing_both", {}),
            ("empty_xdg", {"XDG_RUNTIME_DIR": "", "DBUS_SESSION_BUS_ADDRESS": ""}),
            ("xdg_without_dbus", {"XDG_RUNTIME_DIR": str(fake_runtime)}),
        ):
            with self.subTest(slurm_env=label):
                seen_envs.clear()
                with mock.patch.object(quiet_cell.pathlib, "Path", side_effect=fake_path):
                    res = quiet_cell.verify_restored_state(
                        quiet_json=qjson,
                        runner=strict_dbus_runner,
                        env=base_env,
                    )
                self.assertTrue(res["ok"], res["problems"])
                self.assertEqual([u["unit"] for u in res["units"]], ["kache.service", "docker.service"])
                self.assertTrue(all(u["active"] for u in res["units"]))
                self.assertEqual(len(seen_envs), 2)
                for call_env in seen_envs:
                    self.assertEqual(call_env["XDG_RUNTIME_DIR"], str(fake_runtime))
                    self.assertEqual(call_env["DBUS_SESSION_BUS_ADDRESS"], f"unix:path={fake_bus}")

    def test_bench_ram_ignores_systemctl_stderr_warning_when_kache_is_active(self):
        # Fixed-input repro: `systemctl --user is-active kache.service` prints a daemon-reload
        # warning on stderr alongside `active` on stdout (rc=0). Merging 2>&1 previously parsed
        # `state="warning:"` and marked a succeeded cell FAILED.
        ctl_bin = self.root / "warn-systemctl"
        ctl_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if len(args) == 3 and args[0] == '--user' and args[1] == 'is-active':\n"
            "    if args[2] == 'kache.service':\n"
            "        sys.stderr.write(\n"
            "            'Warning: The unit file, source configuration file or drop-ins of '\n"
            "            'kache.service changed on disk. Run systemctl --user daemon-reload.\\n'\n"
            "        )\n"
            "    sys.stdout.write('active\\n')\n"
            "    sys.exit(0)\n"
            "sys.exit(0)\n"
        )
        ctl_bin.chmod(0o755)
        dest = self.root / "dest-warn"
        qjson = self.root / "warn-quiet.json"
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "warn42",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('ok\\n')",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((dest / "run0.csv").is_file())
        sidecar = json.loads(qjson.read_text())
        self.assertTrue(sidecar["accepted"])
        self.assertEqual(sidecar["cell_outcome"], "accepted")
        self.assertTrue(sidecar["restored_ok"])
        self.assertEqual(sidecar["services"][0]["unit"], "kache.service")
        self.assertEqual(sidecar["services"][0]["restore_status"], "restored")
        self.assertEqual(sidecar["services"][0]["post_state"], "active")
        self.assertTrue(sidecar["services"][0]["restore_verified"])

        # Fail-closed check: stderr warning with EMPTY stdout (even exit 0) must still fail.
        empty_stdout_ctl = self.root / "warn-empty-systemctl"
        empty_stdout_ctl.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if len(sys.argv) >= 3 and sys.argv[2] == 'is-active':\n"
            "    sys.stderr.write('Warning: unit file changed\\n')\n"
            "sys.exit(0)\n"
        )
        empty_stdout_ctl.chmod(0o755)
        bad_dest = self.root / "dest-warn-empty"
        bad_qjson = self.root / "warn-empty-quiet.json"
        r_bad = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "warn43",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(empty_stdout_ctl),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(bad_dest),
                "--quiet-json", str(bad_qjson),
                "--",
                sys.executable, "-c", "pass",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r_bad.returncode, 3, r_bad.stderr)
        self.assertFalse(bad_dest.exists())
        bad_sidecar = json.loads(bad_qjson.read_text())
        self.assertFalse(bad_sidecar["accepted"])
        self.assertFalse(bad_sidecar["restored_ok"])
        self.assertEqual(bad_sidecar["services"][0]["post_state"], "unknown")

    def test_transient_activating_kache_settles_to_active_and_stuck_activating_fails_closed(self):
        # 1. Python ServiceController: kache.service reports `activating` twice after `start`,
        # then `active` on the third probe (e.g. startup/Restart=on-failure recovery).
        now = [0.0]
        sleeps = []

        def fake_monotonic():
            return now[0]

        def fake_sleep(dt):
            sleeps.append(dt)
            now[0] += dt

        kache_probes = iter([
            (3, "activating\n", ""),
            (3, "activating\n", ""),
            (0, "active\n", ""),
        ])

        def runner_recovers(cmd, **_kwargs):
            if cmd[1:] == ["--user", "is-active", "kache.service"]:
                rc, out, err = next(kache_probes)
                return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)
            if cmd[1:] == ["--user", "is-active", "docker.service"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        ctrl = quiet_cell.ServiceController(
            runner=runner_recovers,
            env={},
            restore_wait_seconds=2.0,
            restore_poll_seconds=0.25,
            sleep=fake_sleep,
            monotonic=fake_monotonic,
        )
        ctrl.stop_all()
        restored = ctrl.restore_all()
        self.assertTrue(ctrl.restored_ok())
        self.assertEqual(restored[0]["unit"], "kache.service")
        self.assertEqual(restored[0]["restore_status"], "restored")
        self.assertEqual(restored[0]["post_state"], "active")
        self.assertTrue(restored[0]["restore_verified"])
        self.assertEqual(len(sleeps), 2)

        # 2. Fail-closed: if kache.service stays `activating` past timeout, it still fails closed.
        now[0] = 0.0
        sleeps.clear()

        def runner_stuck(cmd, **_kwargs):
            if cmd[1:] == ["--user", "is-active", "kache.service"]:
                return subprocess.CompletedProcess(cmd, 3, stdout="activating\n", stderr="")
            if cmd[1:] == ["--user", "is-active", "docker.service"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        stuck_ctrl = quiet_cell.ServiceController(
            runner=runner_stuck,
            env={},
            restore_wait_seconds=0.5,
            restore_poll_seconds=0.25,
            sleep=fake_sleep,
            monotonic=fake_monotonic,
        )
        stuck_ctrl.stop_all()
        stuck_restored = stuck_ctrl.restore_all()
        self.assertFalse(stuck_ctrl.restored_ok())
        self.assertEqual(stuck_restored[0]["restore_status"], "failed")
        self.assertEqual(stuck_restored[0]["post_state"], "activating")
        self.assertFalse(stuck_restored[0]["restore_verified"])

        # 3. Shell bench_ram.sh: transient `activating` -> `active` settles cleanly without false FAILED.
        count_file = self.root / "kache-probes.count"
        ctl_bin = self.root / "activating-systemctl"
        ctl_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"cf = pathlib.Path({str(count_file)!r})\n"
            "args = sys.argv[1:]\n"
            "if len(args) == 3 and args[0] == '--user' and args[1] == 'is-active':\n"
            "    if args[2] == 'kache.service':\n"
            "        n = int(cf.read_text()) if cf.exists() else 0\n"
            "        n += 1\n"
            "        cf.write_text(str(n))\n"
            "        if n < 3:\n"
            "            sys.stdout.write('activating\\n')\n"
            "            sys.exit(3)\n"
            "    sys.stdout.write('active\\n')\n"
            "    sys.exit(0)\n"
            "sys.exit(0)\n"
        )
        ctl_bin.chmod(0o755)
        dest = self.root / "dest-activating"
        qjson = self.root / "activating-quiet.json"
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "act44",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(ctl_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('ok\\n')",
            ],
            capture_output=True, text=True,
            env={
                **os.environ,
                "CAMPAIGN_QUIET_RESTORE_WAIT_S": "1.0",
                "CAMPAIGN_QUIET_RESTORE_POLL_S": "0.01",
            },
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((dest / "run0.csv").is_file())
        sidecar = json.loads(qjson.read_text())
        self.assertTrue(sidecar["accepted"])
        self.assertTrue(sidecar["restored_ok"])
        self.assertEqual(sidecar["services"][0]["post_state"], "active")
        self.assertTrue(sidecar["services"][0]["restore_verified"])
        self.assertEqual(int(count_file.read_text()), 3)

    def test_kache_run_lock_holder_does_not_fail_a_succeeded_cell(self):
        # Fixed-input repro of issue #166: kache keeps a daemon run lock. A daemon started
        # outside the unit (the rustc wrapper starts one on first use, so any other build on the
        # host does it) holds that lock, so the unit's own daemon exits with "another daemon holds
        # the run lock, exiting" and systemd keeps the unit in `activating` while Restart=on-failure
        # retries it against the lock holder. `systemctl --user start` returned 0 and the
        # measurement succeeded, yet the restore was judged failed (harness exit 3) and the cell
        # was recorded FAILED: the retry only fired for a settled `inactive` unit, not for the
        # auto-restarting one a lock conflict actually produces. The harness must clear the lock
        # holder, start the unit again, and only then record a verdict; a kache that never comes
        # back still fails.
        for entrypoint in ("shell", "python"):
            for stuck in (False, True):
                with self.subTest(entrypoint=entrypoint, stuck=stuck):
                    case = self.root / f"kache-lock-{entrypoint}-{'stuck' if stuck else 'clear'}"
                    case.mkdir()
                    lock = case / "kache-run-lock"
                    starts = case / "kache-starts"
                    ctl_log = case / "systemctl.log"
                    ctl_bin = case / "fake-systemctl"
                    ctl_bin.write_text(
                        "#!/usr/bin/env python3\n"
                        "import json, pathlib, sys\n"
                        f"log = pathlib.Path({str(ctl_log)!r})\n"
                        f"lock = pathlib.Path({str(lock)!r})\n"
                        f"starts = pathlib.Path({str(starts)!r})\n"
                        "args = sys.argv[1:]\n"
                        "with log.open('a') as handle:\n"
                        "    handle.write(json.dumps(args) + '\\n')\n"
                        "if len(args) == 3 and args[0] == '--user':\n"
                        "    action, unit = args[1], args[2]\n"
                        "    if action == 'stop':\n"
                        "        sys.exit(0)\n"
                        "    if action == 'start':\n"
                        "        if unit == 'kache.service':\n"
                        "            n = int(starts.read_text()) if starts.exists() else 0\n"
                        "            starts.write_text(str(n + 1))\n"
                        "            if n == 0:\n"
                        "                lock.write_text('held by an unmanaged daemon')\n"
                        "        sys.exit(0)\n"
                        "    if action == 'is-active':\n"
                        "        if unit != 'kache.service':\n"
                        "            sys.stdout.write('active\\n')\n"
                        "            sys.exit(0)\n"
                        "        if lock.exists():\n"
                        "            sys.stdout.write('activating\\n')\n"
                        "            sys.exit(3)\n"
                        "        sys.stdout.write('active\\n')\n"
                        "        sys.exit(0)\n"
                        "sys.exit(0)\n"
                    )
                    ctl_bin.chmod(0o755)
                    kache_bin = case / "fake-kache"
                    kache_bin.write_text(
                        "#!/usr/bin/env python3\n"
                        "import json, pathlib, sys\n"
                        f"lock = pathlib.Path({str(lock)!r})\n"
                        f"release = {not stuck!r}\n"
                        "args = sys.argv[1:]\n"
                        "if args[:2] == ['daemon', 'status']:\n"
                        "    print(json.dumps({'daemon_running': lock.exists()}))\n"
                        "    sys.exit(0)\n"
                        "if args[:2] == ['daemon', 'stop']:\n"
                        "    if release and lock.exists():\n"
                        "        lock.unlink()\n"
                        "    sys.exit(0)\n"
                        "sys.exit(2)\n"
                    )
                    kache_bin.chmod(0o755)
                    dest = case / "dest"
                    qjson = case / "quiet.json"
                    command = (
                        [str(BENCH_RAM_SH), "--kache", str(kache_bin)] if entrypoint == "shell"
                        else [sys.executable, "-m", "campaign_toolkit.quiet_cell", "run"]
                    )
                    r = subprocess.run(
                        command + [
                            "--job-id", case.name,
                            "--ram-root", str(self.ram_root),
                            "--systemctl", str(ctl_bin),
                            "--quiet-services",
                            "--dest", str(dest),
                            "--quiet-json", str(qjson),
                            "--",
                            sys.executable, "-c",
                            "import os, pathlib; "
                            "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('ok\\n')",
                        ],
                        capture_output=True, text=True,
                        env={
                            **os.environ,
                            "PYTHONPATH": self.pythonpath,
                            "CAMPAIGN_QUIET_KACHE_BIN": str(kache_bin),
                            "CAMPAIGN_QUIET_RESTORE_WAIT_S": "0.5",
                            "CAMPAIGN_QUIET_RESTORE_POLL_S": "0.01",
                        },
                    )
                    sidecar = json.loads(qjson.read_text())
                    kache = sidecar["services"][0]
                    self.assertEqual(kache["unit"], "kache.service")
                    starts_count = int(starts.read_text()) if starts.exists() else 0
                    if stuck:
                        # A lock holder that never goes away is still a failed restore.
                        self.assertEqual(r.returncode, 3, r.stderr)
                        self.assertFalse(dest.exists())
                        self.assertFalse(sidecar["accepted"])
                        self.assertFalse(sidecar["restored_ok"])
                        self.assertEqual(kache["restore_status"], "failed")
                        self.assertEqual(kache["post_state"], "activating")
                        self.assertFalse(kache["restore_verified"])
                        self.assertGreater(starts_count, 1)
                    else:
                        self.assertEqual(r.returncode, 0, r.stderr)
                        self.assertTrue((dest / "run0.csv").is_file())
                        self.assertTrue(sidecar["accepted"])
                        self.assertTrue(sidecar["restored_ok"])
                        self.assertEqual(kache["restore_status"], "restored")
                        self.assertEqual(kache["post_state"], "active")
                        self.assertTrue(kache["restore_verified"])
                        self.assertEqual(starts_count, 2)
                        self.assertFalse(lock.exists(), "the lock holder must be cleared")

    def test_verify_does_not_fail_non_16t_record_over_unrelated_inactive_kache(self):
        # Fixed-input repro: non-16T cell recorded services_requested=False, services=[]
        # (never stopped kache.service). Verifying against evo2-zen5-16c must not fail
        # when kache.service is inactive unless the caller explicitly passes --unit.
        ctl_dir = self.root / "inactive-kache-ctl"
        ctl_dir.mkdir()
        ctl_bin, ctl_log = make_fake_systemctl(
            ctl_dir,
            initial_states={"kache.service": "inactive", "docker.service": "active"},
        )
        qjson = self.root / "non16t-quiet.json"
        qjson.write_text(json.dumps({
            "job_id": "non16t-7",
            "accepted": True,
            "cell_exit_code": 0,
            "cell_outcome": "accepted",
            "ram_stage": {
                "enabled": True,
                "ram_root": str(self.ram_root),
                "stage_dir": str(self.ram_root / "non16t-7"),
                "max_bytes": 8 * 1024**3,
                "peak_bytes": 512,
                "copied_to": "data/results/evo2-zen5-16c/suite/run-8t",
                "cleaned": True,
            },
            "services_requested": False,
            "restored_ok": True,
            "services": [],
        }, indent=2) + "\n")

        res = quiet_cell.verify_restored_state(
            profile="evo2-zen5-16c",
            quiet_json=qjson,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertTrue(res["ok"], res["problems"])
        self.assertEqual(res["units"], [])
        self.assertEqual(read_systemctl_log(ctl_log), [])

        # Explicit --unit still checks live kache.service and fails closed.
        res_explicit = quiet_cell.verify_restored_state(
            profile="evo2-zen5-16c",
            quiet_json=qjson,
            units=["kache.service"],
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertFalse(res_explicit["ok"])
        self.assertTrue(any("kache.service" in p for p in res_explicit["problems"]))

    def test_committed_captured_fixtures_reproduce_and_pass(self):
        # Fixed-input regression backed by committed records/logs under
        # tests/fixtures/quiet_cell_kache_false_negative/ (no ssh, no live evo2, no live kache).
        fixture_16t = KACHE_REPRO_FIXTURES / "quiet_16t.json"
        fixture_non16t = KACHE_REPRO_FIXTURES / "quiet_non16t.json"
        warning_log = KACHE_REPRO_FIXTURES / "systemctl_kache_warning.log"
        for path in (fixture_16t, fixture_non16t, warning_log):
            self.assertTrue(path.is_file(), f"missing committed fixture: {path}")

        # 1. Both captured records validate cleanly via validate_run.quiet_cell_errors.
        for path in (fixture_16t, fixture_non16t):
            rec = json.loads(path.read_text())
            self.assertEqual(validate_run.quiet_cell_errors({"quiet_cell": rec}), [])

        # 2. Captured 16T record verified in Slurm env (no XDG_RUNTIME_DIR / DBUS):
        #    fails on pre-fix code ("Failed to connect to bus"), passes with systemd_user_env().
        fake_runtime = self.root / "fixture-run-user"
        fake_runtime.mkdir()
        (fake_runtime / "bus").write_text("")
        orig_path = quiet_cell.pathlib.Path

        def fake_path(value, *args):
            if str(value) == f"/run/user/{os.getuid()}" and not args:
                return fake_runtime
            return orig_path(value, *args)

        def strict_dbus_runner(cmd, **kwargs):
            env = kwargs.get("env") or {}
            if not env.get("XDG_RUNTIME_DIR") or not env.get("DBUS_SESSION_BUS_ADDRESS"):
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Failed to connect to bus: No medium found\n"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")

        with mock.patch.object(quiet_cell.pathlib, "Path", side_effect=fake_path):
            res_16t = quiet_cell.verify_restored_state(
                quiet_json=fixture_16t,
                runner=strict_dbus_runner,
                env={},
            )
        self.assertTrue(res_16t["ok"], res_16t["problems"])
        self.assertEqual([u["unit"] for u in res_16t["units"]], ["kache.service", "docker.service"])

        # 3. Captured non-16T record verified against evo2-zen5-16c with inactive kache.service:
        #    fails on pre-fix code (checks profile units despite services_requested=False), passes now.
        ctl_dir = self.root / "fixture-non16t-ctl"
        ctl_dir.mkdir()
        ctl_bin, ctl_log = make_fake_systemctl(
            ctl_dir,
            initial_states={"kache.service": "inactive", "docker.service": "active"},
        )
        res_non16t = quiet_cell.verify_restored_state(
            profile="evo2-zen5-16c",
            quiet_json=fixture_non16t,
            systemctl=str(ctl_bin),
            env={},
        )
        self.assertTrue(res_non16t["ok"], res_non16t["problems"])
        self.assertEqual(res_non16t["units"], [])
        self.assertEqual(read_systemctl_log(ctl_log), [])

        # 4. Captured systemctl stderr warning log alongside `active` on stdout:
        #    fails on pre-fix bench_ram.sh (2>&1 parsed "warning:"), passes now.
        warn_ctl = self.root / "fixture-warn-systemctl"
        warn_ctl.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if len(args) == 3 and args[0] == '--user' and args[1] == 'is-active':\n"
            "    if args[2] == 'kache.service':\n"
            f"        sys.stderr.write(pathlib.Path({str(warning_log)!r}).read_text())\n"
            "    sys.stdout.write('active\\n')\n"
            "    sys.exit(0)\n"
            "sys.exit(0)\n"
        )
        warn_ctl.chmod(0o755)
        dest = self.root / "fixture-warn-dest"
        qjson = self.root / "fixture-warn-quiet.json"
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "fix149",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(warn_ctl),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('ok\\n')",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        sidecar = json.loads(qjson.read_text())
        self.assertTrue(sidecar["accepted"])
        self.assertTrue(sidecar["restored_ok"])
        self.assertEqual(sidecar["services"][0]["unit"], "kache.service")
        self.assertEqual(sidecar["services"][0]["post_state"], "active")
        self.assertTrue(sidecar["services"][0]["restore_verified"])

    def test_bench_ram_genuinely_failed_kache_unit_is_still_failed(self):
        # Negative regression: a genuinely failed kache.service (rc=3, stdout="failed",
        # even alongside a stderr warning) must still fail closed and never populate --dest.
        fail_ctl = self.root / "failed-kache-systemctl"
        fail_ctl.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if len(args) == 3 and args[0] == '--user' and args[1] == 'is-active':\n"
            "    if args[2] == 'kache.service':\n"
            "        sys.stderr.write('Warning: unit file changed on disk\\n')\n"
            "        sys.stdout.write('failed\\n')\n"
            "        sys.exit(3)\n"
            "    sys.stdout.write('active\\n')\n"
            "    sys.exit(0)\n"
            "sys.exit(0)\n"
        )
        fail_ctl.chmod(0o755)
        dest = self.root / "dest-genuinely-failed"
        qjson = self.root / "genuinely-failed-quiet.json"
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "fail45",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(fail_ctl),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, "-c",
                "import os, pathlib; (pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('ok\\n')",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertFalse(dest.exists(), "genuinely failed unit must never populate --dest")
        sidecar = json.loads(qjson.read_text())
        self.assertFalse(sidecar["accepted"])
        self.assertEqual(sidecar["cell_outcome"], "failed")
        self.assertFalse(sidecar["restored_ok"])
        self.assertEqual(sidecar["services"][0]["unit"], "kache.service")
        self.assertEqual(sidecar["services"][0]["restore_status"], "failed")
        self.assertEqual(sidecar["services"][0]["post_state"], "failed")
        self.assertFalse(sidecar["services"][0]["restore_verified"])

    def test_bench_ram_clears_unmanaged_kache_daemon_lock_before_restore(self):
        # Live evo2 repro (jobs 133/137/138/140/145/146/147): an unmanaged kache-engine
        # process holds the kache run lock outside kache.service (either pre-existing or
        # auto-spawned mid-cell). `systemctl --user start kache.service` exits 0 (Type=simple),
        # `kache daemon run` exits 0 ("another daemon holds the run lock, exiting"), and
        # `systemctl --user is-active kache.service` returns `inactive` (rc=3).
        state_file = self.root / "kache-lock-state.json"
        state_file.write_text(json.dumps({
            "unit_kache": "inactive",
            "unit_docker": "active",
            "unmanaged_kache": True,
            "kache_stops": 0,
        }))
        ctl_bin = self.root / "lock-systemctl"
        ctl_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            f"sf = pathlib.Path({str(state_file)!r})\n"
            "st = json.loads(sf.read_text())\n"
            "args = sys.argv[1:]\n"
            "action, unit = args[1], args[2]\n"
            "if action == 'stop':\n"
            "    if unit == 'kache.service':\n"
            "        st['unit_kache'] = 'inactive'\n"
            "    elif unit == 'docker.service':\n"
            "        st['unit_docker'] = 'inactive'\n"
            "    sf.write_text(json.dumps(st))\n"
            "    sys.exit(0)\n"
            "if action == 'start':\n"
            "    if unit == 'kache.service':\n"
            "        # Real Type=simple behavior: if unmanaged kache holds run lock,\n"
            "        # start exits 0 but unit immediately drops back to inactive.\n"
            "        st['unit_kache'] = 'inactive' if st['unmanaged_kache'] else 'active'\n"
            "    elif unit == 'docker.service':\n"
            "        st['unit_docker'] = 'active'\n"
            "    sf.write_text(json.dumps(st))\n"
            "    sys.exit(0)\n"
            "if action == 'is-active':\n"
            "    val = st['unit_kache'] if unit == 'kache.service' else st['unit_docker']\n"
            "    sys.stdout.write(val + '\\n')\n"
            "    sys.exit(0 if val == 'active' else 3)\n"
            "sys.exit(0)\n"
        )
        ctl_bin.chmod(0o755)
        kache_bin = self.root / "fake-kache"
        kache_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            f"sf = pathlib.Path({str(state_file)!r})\n"
            "st = json.loads(sf.read_text())\n"
            "args = sys.argv[1:]\n"
            "if args == ['daemon', 'status', '--json']:\n"
            "    running = bool(st['unmanaged_kache'] or st['unit_kache'] == 'active')\n"
            "    sys.stdout.write(json.dumps({'daemon_running': running}) + '\\n')\n"
            "    sys.exit(0)\n"
            "if args == ['daemon', 'stop']:\n"
            "    st['unmanaged_kache'] = False\n"
            "    st['unit_kache'] = 'inactive'\n"
            "    st['kache_stops'] += 1\n"
            "    sf.write_text(json.dumps(st))\n"
            "    sys.stdout.write('daemon stopped\\n')\n"
            "    sys.exit(0)\n"
            "sys.exit(2)\n"
        )
        kache_bin.chmod(0o755)

        # Cell verifies the pre-existing unmanaged kache was stopped during stop phase,
        # then simulates an external session auto-spawning unmanaged kache mid-cell.
        cell_py = self.root / "mid_cell_spawn.py"
        cell_py.write_text(
            "import json, os, pathlib, sys\n"
            f"sf = pathlib.Path({str(state_file)!r})\n"
            "st = json.loads(sf.read_text())\n"
            "assert st['unmanaged_kache'] is False, f'expected unmanaged kache stopped before cell: {st}'\n"
            "st['unmanaged_kache'] = True\n"
            "sf.write_text(json.dumps(st))\n"
            "(pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'run0.csv').write_text('ok\\n')\n"
        )
        dest = self.root / "dest-lock-fixed"
        qjson = self.root / "lock-fixed-quiet.json"
        r = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "lock146",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(ctl_bin),
                "--kache", str(kache_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(dest),
                "--quiet-json", str(qjson),
                "--",
                sys.executable, str(cell_py),
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((dest / "run0.csv").is_file())
        sidecar = json.loads(qjson.read_text())
        self.assertTrue(sidecar["accepted"])
        self.assertEqual(sidecar["cell_outcome"], "accepted")
        self.assertTrue(sidecar["restored_ok"])
        self.assertEqual(sidecar["services"][0]["unit"], "kache.service")
        self.assertEqual(sidecar["services"][0]["post_state"], "active")
        self.assertTrue(sidecar["services"][0]["restore_verified"])
        final_st = json.loads(state_file.read_text())
        self.assertEqual(final_st["unit_kache"], "active")
        self.assertFalse(final_st["unmanaged_kache"])
        self.assertEqual(final_st["kache_stops"], 2)

        # Negative control: if kache.service stays inactive with daemon_running=false,
        # bench_ram.sh must still fail closed (rc=3, no --dest).
        dead_ctl = self.root / "dead-kache-systemctl"
        dead_ctl.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if len(args) == 3 and args[1] == 'is-active':\n"
            "    if args[2] == 'kache.service':\n"
            "        sys.stdout.write('inactive\\n')\n"
            "        sys.exit(3)\n"
            "    sys.stdout.write('active\\n')\n"
            "    sys.exit(0)\n"
            "sys.exit(0)\n"
        )
        dead_ctl.chmod(0o755)
        state_file.write_text(json.dumps({
            "unit_kache": "inactive",
            "unit_docker": "active",
            "unmanaged_kache": False,
            "kache_stops": 0,
        }))
        bad_dest = self.root / "dest-dead-kache"
        bad_qjson = self.root / "dead-kache-quiet.json"
        r_bad = subprocess.run(
            [
                str(BENCH_RAM_SH),
                "--job-id", "lock147",
                "--ram-root", str(self.ram_root),
                "--systemctl", str(dead_ctl),
                "--kache", str(kache_bin),
                "--python", sys.executable,
                "--quiet-services",
                "--dest", str(bad_dest),
                "--quiet-json", str(bad_qjson),
                "--",
                sys.executable, "-c", "pass",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r_bad.returncode, 3, r_bad.stderr)
        self.assertFalse(bad_dest.exists())
        bad_sidecar = json.loads(bad_qjson.read_text())
        self.assertFalse(bad_sidecar["accepted"])
        self.assertFalse(bad_sidecar["restored_ok"])
        self.assertEqual(bad_sidecar["services"][0]["post_state"], "inactive")

    def test_service_controller_clears_unmanaged_kache_daemon_lock_on_stop_and_restore(self):
        state = {"unit_kache": "inactive", "unit_docker": "active", "unmanaged_kache": True, "stops": 0}

        def runner(cmd, **_kwargs):
            if cmd[0] == "fake-kache":
                if cmd[1:] == ["daemon", "status", "--json"]:
                    running = bool(state["unmanaged_kache"] or state["unit_kache"] == "active")
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"daemon_running": running}), stderr="")
                if cmd[1:] == ["daemon", "stop"]:
                    state["unmanaged_kache"] = False
                    state["unit_kache"] = "inactive"
                    state["stops"] += 1
                    return subprocess.CompletedProcess(cmd, 0, stdout="daemon stopped\n", stderr="")
                return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="bad args")
            action, unit = cmd[2], cmd[3]
            if action == "stop":
                if unit == "kache.service":
                    state["unit_kache"] = "inactive"
                else:
                    state["unit_docker"] = "inactive"
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if action == "start":
                if unit == "kache.service":
                    state["unit_kache"] = "inactive" if state["unmanaged_kache"] else "active"
                else:
                    state["unit_docker"] = "active"
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if action == "is-active":
                val = state["unit_kache"] if unit == "kache.service" else state["unit_docker"]
                return subprocess.CompletedProcess(cmd, 0 if val == "active" else 3, stdout=val + "\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        ctrl = quiet_cell.ServiceController(kache="fake-kache", runner=runner, env={})
        ctrl.stop_all()
        self.assertFalse(state["unmanaged_kache"])
        # Simulate unmanaged kache daemon auto-spawning mid-cell.
        state["unmanaged_kache"] = True
        restored = ctrl.restore_all()
        self.assertTrue(ctrl.restored_ok())
        self.assertEqual(restored[0]["unit"], "kache.service")
        self.assertEqual(restored[0]["post_state"], "active")
        self.assertTrue(restored[0]["restore_verified"])
        self.assertEqual(state["stops"], 2)


if __name__ == "__main__":
    unittest.main()
