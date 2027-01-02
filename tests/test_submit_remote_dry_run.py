"""End-to-end dry run from a slot that is not the measuring host.

A fake ``ssh`` executable on PATH stands in for the target route, and a fake
benchmark binary/``ldd`` stand in for the target toolchain: no network, no
Slurm, and no toolchain on the calling host.
"""
from __future__ import annotations

import json
import os
import pathlib
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import rehearsal, run_state  # noqa: E402


class RemoteDryRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-remote-dry-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.home = self.tmp / "home"
        self.caller_home = self.tmp / "caller-home"
        self.caller_home.mkdir()
        self.workdir = self.home / "work" / "camp"
        self.toolkit = self.home / "work" / "campaign-toolkit"
        self.repo = self.tmp / "repo"
        self.target_bin = self.tmp / "target_bin"
        for d in (
            self.workdir / "bin",
            self.workdir / "benchmarks" / "scripts",
            self.toolkit / "campaign_toolkit" / "profiles",
            self.repo / "benchmarks",
            self.target_bin,
        ):
            d.mkdir(parents=True)

        self.binary = self.workdir / "bin" / "bench"
        self.binary.write_text(
            "#!/bin/sh\nif [ \"$1\" = '--version' ]; then echo 'bench 1.2.3'; exit 0; fi\nexit 0\n"
        )
        self.binary.chmod(0o755)
        (self.workdir / "benchmarks" / "scripts" / "pinned.sh").write_text(
            "#!/usr/bin/env bash\n# boundary-protocol: b1\n"
        )
        (self.workdir / "run.sbatch").write_text("#!/bin/sh\n")
        (self.workdir / "scripts").mkdir()
        (self.workdir / "scripts" / "build.sh").write_text("#!/bin/sh\n")
        (self.workdir / "benchmarks" / "suites").mkdir()
        (self.workdir / "benchmarks" / "suites" / "fixture-kernels.yaml").write_text(
            "schema_version: 1\nid: fixture-kernels\n"
        )
        library = self.workdir / "extern" / "fixture-rs"
        library.mkdir(parents=True)
        env = dict(os.environ, GIT_AUTHOR_NAME="fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
                   GIT_COMMITTER_NAME="fixture", GIT_COMMITTER_EMAIL="fixture@example.invalid")
        subprocess.run(["git", "init", "-q"], cwd=library, env=env, check=True)
        (library / "README").write_text("fixture\n")
        subprocess.run(["git", "add", "README"], cwd=library, env=env, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "fixture"], cwd=library, env=env, check=True)
        library_rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=library, env=env,
                                     check=True, capture_output=True, text=True).stdout.strip()
        (self.workdir / "benchmarks" / "campaign.yaml").write_text(yaml.safe_dump({
            "measured": {"extern_dir": "extern/fixture-rs", "protocol": "campaign"},
        }))
        (self.toolkit / "campaign_toolkit" / "profiles" / "evo2-zen5-16c.yaml").write_text(
            "name: evo2-zen5-16c\n"
        )
        rehearsal.make_record(
            self.workdir, profile="evo2-zen5-16c", suite_id="fixture-kernels",
            threads=[1], revisions={"library": library_rev},
            toolkit_commit=run_state.toolkit_commit(),
            host={"hostname": platform.node(), "cpu": "Fixture CPU", "profile": "evo2-zen5-16c"},
        )
        # The repository's own job/route config (no local environment/hostname involved).
        (self.repo / "benchmarks" / "submit.yaml").write_text(yaml.safe_dump({
            "campaign": "camp",
            "ssh_route": "evo2",
            "toolkit_root": "$HOME/work/campaign-toolkit",
            "python": "python3",
            "binary": "bin/bench",
            "profile": "evo2-zen5-16c",
            "suite": "fixture-kernels",
            "threads": [1],
            "check_mkl": False,
            "time": "00:30:00",
            "job_name": "remote-dry-run",
            "nodes": 1,
            "ntasks": 1,
            "cpus_per_task": 4,
            "gres": "gpu:1",
            "output": "out-%j.log",
            "error": "err-%j.log",
            "script": "run.sbatch",
        }))

        target_python = self.target_bin / "python3"
        target_python.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n")
        target_python.chmod(0o755)
        self.ssh_log = self.tmp / "ssh.jsonl"
        self.sbatch_log = self.tmp / "sbatch.log"
        self._write_fake_ldd()
        self._write_fake_sbatch()
        self._write_fake_ssh()

    def _write_fake_ldd(self):
        path = self.target_bin / "ldd"
        path.write_text(textwrap.dedent("""\
            #!/bin/sh
            if [ "$FAKE_LDD_MISSING" = "1" ]; then
                echo "libmkl_rt.so => not found"
            else
                echo "libmkl_rt.so => /target/opt/mkl/lib/libmkl_rt.so (0x00007f)"
            fi
            echo "libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f)"
            exit 0
        """))
        path.chmod(0o755)

    def _write_fake_sbatch(self):
        path = self.target_bin / "sbatch"
        path.write_text(textwrap.dedent(f"""\
            #!/bin/sh
            printf '%s\\n' "$*" >> {shlex.quote(str(self.sbatch_log))}
            echo 999999
            exit 0
        """))
        path.chmod(0o755)

    def _write_fake_ssh(self):
        path = self.target_bin / "ssh"
        path.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, os, shlex, subprocess, sys

            args = sys.argv[1:]
            i = 0
            while i < len(args):
                if args[i] in ("-o", "-i"):
                    i += 2
                elif args[i].startswith("-"):
                    i += 1
                else:
                    break
            host = args[i]
            rest = args[i + 1:]
            with open({str(self.ssh_log)!r}, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({{"host": host, "argv": args}}) + "\\n")
            if os.environ.get("FAKE_SSH_UNREACHABLE") == "1":
                sys.stderr.write("ssh: connect to host %s port 22: Connection refused\\n" % host)
                sys.exit(255)
            if len(rest) == 3 and rest[0] == "test" and rest[1] == "-e":
                path = shlex.split(rest[2])[0]
                sys.exit(0 if os.path.exists(path) else 1)
            if len(rest) == 3 and rest[0] == "cat" and rest[1] == "--":
                path = shlex.split(rest[2])[0]
                try:
                    sys.stdout.write(open(path, encoding="utf-8").read())
                except OSError as exc:
                    sys.stderr.write(str(exc) + "\\n")
                    sys.exit(1)
                sys.exit(0)
            if len(rest) == 1 and rest[0].startswith("bash -lc "):
                shell_argv = shlex.split(rest[0])
                env = dict(os.environ)
                target_bin = {str(self.target_bin)!r}
                env["PATH"] = target_bin + ":/usr/bin:/bin"
                env["HOME"] = {str(self.home)!r}
                proc = subprocess.run(shell_argv, env=env, text=True,
                                      capture_output=True)
                out = proc.stdout
                if out.startswith("{{") and '"profile_data"' in out and '"resolved"' in out:
                    data = json.loads(out)
                    data["hostname"] = "EVO-X2"
                    out = json.dumps(data) + "\\n"
                sys.stdout.write(out)
                sys.stderr.write(proc.stderr)
                sys.exit(proc.returncode)
            sys.stderr.write("fake ssh: unsupported command %r\\n" % (rest,))
            sys.exit(2)
        """))
        path.chmod(0o755)

    def _run_dry_run(self, extra_env=None):
        env = dict(os.environ)
        env.pop("CAMPAIGN_SUBMIT_SSH_ROUTE", None)
        env.pop("CAMPAIGN_SUBMIT_HOST", None)
        env.pop("CAMPAIGN_SUBMIT_SSH_KEY", None)
        # The calling slot has only the fake ssh on PATH and an empty HOME:
        # every target path/toolchain lives only inside the fake ssh target.
        env["PATH"] = str(self.target_bin)
        env["HOME"] = str(self.caller_home)
        env["FAKE_LDD_MISSING"] = "0"
        env["FAKE_SSH_UNREACHABLE"] = "0"
        env.update(extra_env or {})
        return subprocess.run(
            [sys.executable, str(TOOLKIT / "scripts" / "submit.py"), "--dry-run", "--class", "A"],
            cwd=str(self.repo),
            env=env,
            text=True,
            capture_output=True,
        )

    def test_all_present_prints_exact_sbatch_and_never_submits(self):
        # A hostile local env variable must not choose the target route.
        proc = self._run_dry_run({"CAMPAIGN_SUBMIT_SSH_ROUTE": "not-the-target"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[ssh evo2] existence: all 6 paths present", proc.stdout)
        self.assertIn("[protocol] ", proc.stdout)
        self.assertIn("b1 (required b1)  ok", proc.stdout)
        would_line = next(line for line in proc.stdout.splitlines() if line.startswith("[would submit] "))
        self.assertIn("--time=00:30:00", would_line)
        self.assertIn("--job-name=A-remote-dry-run", would_line)
        self.assertIn("--nice=13000", would_line)
        self.assertIn("--nodes=1", would_line)
        self.assertIn("--ntasks=1", would_line)
        self.assertIn("--cpus-per-task=4", would_line)
        self.assertIn("--gres=gpu:1", would_line)
        self.assertIn("--output=out-%j.log", would_line)
        self.assertIn("--error=err-%j.log", would_line)
        self.assertIn(str(self.workdir / "run.sbatch"), would_line)
        self.assertIn(f"PYTHONPATH={self.toolkit}", would_line)
        self.assertNotIn("[submitted]", proc.stdout)
        self.assertIn("[dry run] nothing submitted", proc.stdout)
        self.assertFalse(self.sbatch_log.exists(), "dry run must never call sbatch")

        calls = [json.loads(line) for line in self.ssh_log.read_text().splitlines()]
        self.assertTrue(all(call["host"] == "evo2" for call in calls))
        joined = "\n".join(" ".join(call["argv"]) for call in calls)
        self.assertIn("ldd", joined)
        self.assertIn(str(self.binary), joined)
        self.assertIn("--version", joined)

    def test_library_missing_fails_naming_binary_and_library(self):
        proc = self._run_dry_run({"FAKE_LDD_MISSING": "1"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")
        self.assertIn("libmkl_rt.so", proc.stderr)
        self.assertIn(str(self.binary), proc.stderr)
        self.assertIn("evo2", proc.stderr)
        self.assertFalse(self.sbatch_log.exists(), "dry run must never call sbatch")

    def test_host_unreachable_fails_naming_route(self):
        proc = self._run_dry_run({"FAKE_SSH_UNREACHABLE": "1"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")
        self.assertIn("evo2", proc.stderr)
        self.assertIn("Connection refused", proc.stderr)
        self.assertFalse(self.sbatch_log.exists(), "dry run must never call sbatch")


if __name__ == "__main__":
    unittest.main()
