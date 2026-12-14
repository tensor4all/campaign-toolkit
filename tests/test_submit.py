"""Offline unit tests for campaign_toolkit.submit (--dry-run and real submission).

Every test uses injected fake ssh/sbatch runners and fixed synthetic inputs —
no real ssh, no real sbatch, no wall-clock or machine-dependent assertions.
"""
from __future__ import annotations

import base64
import io
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import submit  # noqa: E402


SYNTHETIC_PATHS = {
    "workdir": "/target/work/campaign",
    "toolkit_root": "/target/work/campaign-toolkit",
    "python": "/target/usr/bin/python3",
    "mkl": "/target/opt/oneapi/mkl/2026.2",
    "mkl_threading_lib": "/target/opt/oneapi/compiler/2026.2/lib/libiomp5.so",
    "binary": "/target/work/campaign/bin/benchbin",
    "ld_dir": "/target/opt/oneapi/mkl/2026.2/lib",
    "profile": "/target/work/campaign-toolkit/campaign_toolkit/profiles/evo2-zen5-16c.yaml",
    "link_preflight": "/target/work/campaign/benchmarks/link-preflight.yaml",
    "script": "/target/work/campaign/scripts/evo2/run.sbatch",
}


def make_resolve_payload(overrides: dict | None = None, *, extra_resolved: list[dict] | None = None) -> dict:
    p = dict(SYNTHETIC_PATHS)
    if overrides:
        p.update(overrides)
    resolved = [
        {"role": "workdir", "path": p["workdir"], "source": "--workdir '$HOME/work/campaign'", "raw": "$HOME/work/campaign"},
        {"role": "toolkit_root", "path": p["toolkit_root"], "source": "--toolkit-root '$HOME/work/campaign-toolkit'", "raw": "$HOME/work/campaign-toolkit"},
        {"role": "python", "path": p["python"], "source": "--python 'python3' (target PATH)", "raw": "python3"},
        {"role": "link_preflight_config", "path": p["link_preflight"], "source": "target default benchmarks/link-preflight.yaml", "raw": "benchmarks/link-preflight.yaml"},
        {"role": "mkl", "path": p["mkl"], "source": "target link-preflight arm 'mkl' MKLROOT default_glob '/opt/intel/oneapi/mkl/*'", "raw": "/opt/intel/oneapi/mkl/*"},
        {"role": "binary", "path": p["binary"], "source": "--binary 'bin/benchbin'", "raw": "bin/benchbin"},
        {"role": "ld_library_path", "path": p["ld_dir"], "source": "--ld-library-path '$MKLROOT/lib'", "raw": "$MKLROOT/lib"},
        {"role": "profile", "path": p["profile"], "source": "--profile 'evo2-zen5-16c' (target toolkit profiles)", "raw": "evo2-zen5-16c"},
        {"role": "script", "path": p["script"], "source": "--script 'scripts/evo2/run.sbatch'", "raw": "scripts/evo2/run.sbatch"},
    ]
    if extra_resolved:
        resolved.extend(extra_resolved)
    return {
        "workdir": p["workdir"],
        "toolkit_root": p["toolkit_root"],
        "mkl_root": p["mkl"],
        "ld_library_path": [p["ld_dir"]],
        "link_preflight_config": p["link_preflight"],
        "env_overrides": {},
        "resolved": resolved,
        "errors": [],
    }


class FakeCluster:
    """Deterministic fake ssh + sbatch harness recording every invocation."""

    def __init__(
        self,
        *,
        resolve_payload: dict | None = None,
        missing_paths: set[str] | None = None,
        ssh_fail_paths: set[str] | None = None,
        link_preflight_rc: int = 0,
        link_preflight_stdout: str = (
            "link preflight on target-host (evo2-zen5-16c): /target/work/campaign/benchmarks/link-preflight.yaml\n"
            "  OK   mkl  [harness/build.rs (feature link-mkl)]  (0.05 s)\n"
            "LINK PREFLIGHT OK\n"
        ),
        link_preflight_stderr: str = "",
        sbatch_stdout: str = "424242\n",
    ):
        self.resolve_payload = resolve_payload if resolve_payload is not None else make_resolve_payload()
        self.missing_paths = set(missing_paths or ())
        self.ssh_fail_paths = set(ssh_fail_paths or ())
        self.link_preflight_rc = link_preflight_rc
        self.link_preflight_stdout = link_preflight_stdout
        self.link_preflight_stderr = link_preflight_stderr
        self.sbatch_stdout = sbatch_stdout
        self.ssh_calls: list[list[str]] = []
        self.test_e_paths: list[str] = []
        self.link_preflight_calls: list[list[str]] = []
        self.sbatch_calls: list[list[str]] = []

    def ssh_runner(self, cmd: list[str]) -> submit.CommandResult:
        self.ssh_calls.append(list(cmd))
        # Remote `test -e <path>` form: [ssh, *opts, host, "test", "-e", path]
        if len(cmd) >= 3 and cmd[-3] == "test" and cmd[-2] == "-e":
            path = cmd[-1].strip("'")
            self.test_e_paths.append(path)
            if path in self.ssh_fail_paths:
                return submit.CommandResult(returncode=255, stderr="ssh: connect to host evo2: Connection refused")
            if path in self.missing_paths:
                return submit.CommandResult(returncode=1)
            return submit.CommandResult(returncode=0)
        joined = " ".join(cmd)
        if "campaign_toolkit.link_preflight" in joined:
            self.link_preflight_calls.append(list(cmd))
            return submit.CommandResult(
                returncode=self.link_preflight_rc,
                stdout=self.link_preflight_stdout,
                stderr=self.link_preflight_stderr,
            )
        if "__ctk_py=" in joined:
            return submit.CommandResult(returncode=0, stdout=json.dumps(self.resolve_payload) + "\n")
        raise AssertionError(f"unexpected ssh command in test: {cmd!r}")

    def sbatch_runner(self, cmd: list[str]) -> submit.CommandResult:
        self.sbatch_calls.append(list(cmd))
        return submit.CommandResult(returncode=0, stdout=self.sbatch_stdout)


def base_cli_args(*extra: str) -> list[str]:
    return [
        "--host", "evo2",
        "--workdir", "$HOME/work/campaign",
        "--toolkit-root", "$HOME/work/campaign-toolkit",
        "--python", "python3",
        "--binary", "bin/benchbin",
        "--ld-library-path", "$MKLROOT/lib",
        "--profile", "evo2-zen5-16c",
        "--arm", "mkl",
        "--time", "00:30:00",
        "--script", "scripts/evo2/run.sbatch",
        *extra,
        "--", "small", "mkl",
    ]


class SubmitDryRunTest(unittest.TestCase):
    def test_dry_run_normal_prints_resolved_paths_and_sbatch_line_and_never_submits(self):
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        text = out.getvalue()

        # Every required resolved path is printed.
        for key in ("workdir", "python", "mkl", "binary", "ld_dir", "profile", "script", "link_preflight"):
            self.assertIn(SYNTHETIC_PATHS[key], text)

        # Exact sbatch line is printed with --time and WITHOUT --partition (<= 30 min -> default perf).
        sbatch_lines = [line for line in text.splitlines() if line.startswith("sbatch: ")]
        self.assertEqual(len(sbatch_lines), 1, text)
        sbatch_line = sbatch_lines[0]
        self.assertIn("sbatch --parsable", sbatch_line)
        self.assertIn("--time=00:30:00", sbatch_line)
        self.assertNotIn("--partition", sbatch_line)
        self.assertNotIn(" -p ", sbatch_line)
        self.assertIn(f"--chdir={SYNTHETIC_PATHS['workdir']}", sbatch_line)
        self.assertIn(SYNTHETIC_PATHS["script"], sbatch_line)
        self.assertIn("small mkl", sbatch_line)
        self.assertIn("dry-run: nothing submitted", text)

        # Link preflight ran on target host.
        self.assertEqual(len(fake.link_preflight_calls), 1)
        self.assertIn("--arm mkl", " ".join(fake.link_preflight_calls[0]))

        # Every unique resolved path was verified once via `ssh evo2 test -e <path>`.
        self.assertEqual(len(fake.test_e_paths), len(set(fake.test_e_paths)))
        self.assertIn(SYNTHETIC_PATHS["python"], fake.test_e_paths)
        self.assertIn(SYNTHETIC_PATHS["mkl"], fake.test_e_paths)
        self.assertIn(SYNTHETIC_PATHS["binary"], fake.test_e_paths)
        self.assertIn(SYNTHETIC_PATHS["ld_dir"], fake.test_e_paths)
        self.assertIn(SYNTHETIC_PATHS["profile"], fake.test_e_paths)

        # CRITICAL: zero submission calls happened via sbatch_runner OR ssh_runner.
        self.assertEqual(fake.sbatch_calls, [])
        for ssh_cmd in fake.ssh_calls:
            self.assertNotRegex(" ".join(ssh_cmd), r"(?:^|\s|&&)sbatch(?:\s|$)")

    def test_dry_run_missing_path_fails_and_names_path_and_source(self):
        missing = SYNTHETIC_PATHS["binary"]
        fake = FakeCluster(missing_paths={missing})
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out.getvalue(), "")
        err_text = err.getvalue()
        self.assertIn(missing, err_text)
        self.assertIn("binary", err_text)
        self.assertIn("--binary 'bin/benchbin'", err_text)
        # Stopped at the missing path before link preflight and never submitted.
        self.assertEqual(fake.link_preflight_calls, [])
        self.assertEqual(fake.sbatch_calls, [])

    def test_dry_run_link_preflight_failure_fails_and_names_link(self):
        failure_output = (
            "link preflight on target-host (evo2-zen5-16c): /target/work/campaign/benchmarks/link-preflight.yaml\n"
            "  FAIL mkl  [harness/build.rs (feature link-mkl)]  (0.041 s)\n"
            "       searched: /target/opt/oneapi/mkl/2026.2/lib ($MKLROOT/lib); LIBRARY_PATH=(unset)\n"
            "       missing:  the linker cannot find libiomp5.so (-liomp5)\n"
            "       fix:      export MKL_THREADING_LIB=/target/opt/oneapi/compiler/2026.2/lib/libiomp5.so\n"
            "LINK PREFLIGHT FAILED: a required library cannot be linked or loaded\n"
        )
        fake = FakeCluster(link_preflight_rc=1, link_preflight_stdout=failure_output)
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out.getvalue(), "")
        err_text = err.getvalue()
        self.assertIn("libiomp5.so", err_text)
        self.assertIn("-liomp5", err_text)
        self.assertIn("LINK PREFLIGHT FAILED", err_text)
        self.assertEqual(len(fake.link_preflight_calls), 1)
        self.assertEqual(fake.sbatch_calls, [])

    def test_dry_run_long_job_includes_partition_and_never_submits(self):
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", *base_cli_args("--time", "01:00:00")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        sbatch_line = next(line for line in out.getvalue().splitlines() if line.startswith("sbatch: "))
        self.assertIn("--partition=bench", sbatch_line)
        self.assertIn("--time=01:00:00", sbatch_line)
        self.assertEqual(fake.sbatch_calls, [])

    def test_dry_run_deduplicates_identical_paths_for_test_e(self):
        payload = make_resolve_payload(
            extra_resolved=[
                {"role": "ld_library_path", "path": SYNTHETIC_PATHS["ld_dir"], "source": "--env LD_LIBRARY_PATH", "raw": "$MKLROOT/lib"},
            ]
        )
        fake = FakeCluster(resolve_payload=payload)
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(fake.test_e_paths.count(SYNTHETIC_PATHS["ld_dir"]), 1)
        self.assertEqual(fake.sbatch_calls, [])

    def test_dry_run_ssh_transport_error_is_reported_distinctly(self):
        fake = FakeCluster(ssh_fail_paths={SYNTHETIC_PATHS["python"]})
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("ssh verification failed", err.getvalue())
        self.assertIn(SYNTHETIC_PATHS["python"], err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_without_dry_run_submits_through_same_cli_entry_point(self):
        fake = FakeCluster(sbatch_stdout="987654\n")
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            [
                "--host", "evo2",
                "--workdir", "/target/work/campaign",
                "--time", "00:30:00",
                "--script", "/target/work/campaign/scripts/evo2/run.sbatch",
                "--", "small", "mkl",
            ],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(out.getvalue().strip(), "987654")
        self.assertEqual(fake.ssh_calls, [])
        self.assertEqual(len(fake.sbatch_calls), 1)
        submitted = " ".join(fake.sbatch_calls[0])
        self.assertIn("sbatch --parsable --time=00:30:00", submitted)
        self.assertNotIn("--partition", submitted)

    def test_time_parsing_and_partition_policy(self):
        for short_t in ("1", "15", "30", "30:00", "29:59", "00:30:00", "0:30:00"):
            self.assertIsNone(submit.partition_for_time(short_t), short_t)
            self.assertIsNone(submit.partition_for_time(short_t, "bench"), short_t)
        for long_t in ("31", "30:01", "00:30:01", "01:00:00", "12:00:00", "1-00:00:00", "1-0"):
            self.assertEqual(submit.partition_for_time(long_t), "bench", long_t)
            self.assertEqual(submit.partition_for_time(long_t, "custom"), "custom", long_t)
        for bad_t in ("", "0", "00:00:00", "abc", "00:60:00", "-5"):
            with self.assertRaises(submit.SubmitError) as ctx:
                submit.parse_slurm_time(bad_t)
            self.assertEqual(ctx.exception.exit_code, 2)

    def test_config_file_route_and_cli_override(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-cfg-"))
        self.addCleanup(shutil.rmtree, tmp)
        cfg_path = tmp / "submit.yaml"
        cfg_path.write_text(yaml.safe_dump({
            "host": "evo2",
            "ssh_options": ["-o", "BatchMode=yes"],
            "workdir": "$HOME/work/campaign",
            "toolkit_root": "$HOME/work/campaign-toolkit",
            "binary": "bin/benchbin",
            "ld_library_path": ["$MKLROOT/lib"],
            "profile": "evo2-zen5-16c",
            "arms": ["mkl"],
            "time": "02:00:00",
            "partition": "bench",
            "script": "scripts/evo2/run.sbatch",
            "script_args": ["small", "mkl"],
        }))
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        # CLI --time 00:20:00 overrides config's 02:00:00 -> omits --partition.
        code = submit.main(
            ["--config", str(cfg_path), "--time", "00:20:00", "--dry-run"],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertTrue(all(cmd[:4] == ["ssh", "-o", "BatchMode=yes", "evo2"] for cmd in fake.ssh_calls))
        sbatch_line = next(line for line in out.getvalue().splitlines() if line.startswith("sbatch: "))
        self.assertIn("--time=00:20:00", sbatch_line)
        self.assertNotIn("--partition", sbatch_line)
        self.assertEqual(fake.sbatch_calls, [])

    def test_remote_probe_resolves_in_isolated_target_environment(self):
        """Run the remote resolution script against a synthetic isolated filesystem & env."""
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-target-"))
        self.addCleanup(shutil.rmtree, tmp)
        home = tmp / "fakehome"
        workdir = home / "work" / "camp"
        toolkit = home / "work" / "toolkit"
        fake_bin = tmp / "target_bin"
        mkl_2025 = tmp / "opt" / "mkl" / "2025.9"
        mkl_2026 = tmp / "opt" / "mkl" / "2026.2"
        for d in (
            workdir / "bin",
            workdir / "benchmarks",
            workdir / "scripts",
            toolkit / "campaign_toolkit" / "profiles",
            fake_bin,
            mkl_2025 / "lib",
            mkl_2026 / "lib",
        ):
            d.mkdir(parents=True)
        (tmp / "opt" / "mkl" / "latest").symlink_to(mkl_2025)
        fake_py = fake_bin / "python3"
        fake_py.write_text("#!/bin/sh\nexit 0\n")
        fake_py.chmod(0o755)
        (workdir / "bin" / "benchbin").write_text("")
        (workdir / "scripts" / "job.sbatch").write_text("#!/bin/sh\n")
        (toolkit / "campaign_toolkit" / "profiles" / "evo2-zen5-16c.yaml").write_text("name: evo2-zen5-16c\n")
        (workdir / "benchmarks" / "link-preflight.yaml").write_text(yaml.safe_dump({
            "arms": {
                "mkl": {
                    "env": {"MKLROOT": {"required": True, "default_glob": str(tmp / "opt" / "mkl" / "*")}},
                    "search": ["$MKLROOT/lib"],
                    "libs": ["mkl_core"],
                }
            }
        }))

        req = {
            "workdir": "$HOME/work/camp",
            "toolkit_root": "$HOME/work/toolkit",
            "python": "python3",
            "mkl_root": None,
            "mkl_glob": str(tmp / "opt" / "mkl" / "*"),
            "check_mkl": True,
            "binary": "bin/benchbin",
            "ld_library_path": ["$MKLROOT/lib"],
            "inherit_ld_library_path": False,
            "profile": "evo2-zen5-16c",
            "link_preflight_config": None,
            "arms": ["mkl"],
            "vendor": None,
            "env": [],
            "script": "scripts/job.sbatch",
        }
        req_b64 = base64.b64encode(json.dumps(req).encode("utf-8")).decode("ascii")
        # Isolated env: submit-host HOME/MKLROOT cannot leak in.
        iso_env = {
            "HOME": str(home),
            "PATH": str(fake_bin),
        }
        proc = subprocess.run(
            [sys.executable, "-c", submit._REMOTE_RESOLVE_SCRIPT, req_b64],
            env=iso_env,
            cwd=str(tmp),
            text=True,
            capture_output=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["errors"], [])
        by_role = {item["role"]: item["path"] for item in data["resolved"]}
        self.assertEqual(by_role["workdir"], str(workdir))
        self.assertEqual(by_role["python"], str(fake_py))
        # Skipped /latest symlink pointing at 2025.9 and chose newest 2026.2.
        self.assertEqual(by_role["mkl"], str(mkl_2026))
        self.assertEqual(by_role["binary"], str(workdir / "bin" / "benchbin"))
        self.assertEqual(by_role["ld_library_path"], str(mkl_2026 / "lib"))
        self.assertEqual(by_role["profile"], str(toolkit / "campaign_toolkit" / "profiles" / "evo2-zen5-16c.yaml"))
        self.assertEqual(by_role["script"], str(workdir / "scripts" / "job.sbatch"))

    def test_resolve_target_paths_bootstrap_wrapper_executes_cleanly(self):
        """Exercise the exact base64 bootstrap command built by resolve_target_paths (local, no ssh)."""
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-boot-"))
        self.addCleanup(shutil.rmtree, tmp)
        workdir = tmp / "work"
        (workdir / "bin").mkdir(parents=True)
        (workdir / "bin" / "bench").write_text("")
        (workdir / "run.sbatch").write_text("#!/bin/sh\n")
        profile_file = workdir / "profile.yaml"
        profile_file.write_text("name: synth-profile\n")

        spec = submit.JobSpec(
            host=None,
            workdir=str(workdir),
            python=sys.executable,
            check_mkl=False,
            binary="bin/bench",
            profile=str(profile_file),
            time="00:15:00",
            script="run.sbatch",
        )
        # Inject an isolated local runner so no ssh is ever invoked.
        def local_runner(cmd: list[str]) -> submit.CommandResult:
            proc = subprocess.run(cmd, text=True, capture_output=True)
            return submit.CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        resolved = submit.resolve_target_paths(spec, ssh_runner=local_runner)
        by_role = {e.role: e.path for e in resolved["entries"]}
        self.assertEqual(by_role["workdir"], str(workdir))
        self.assertEqual(by_role["python"], sys.executable)
        self.assertEqual(by_role["binary"], str(workdir / "bin" / "bench"))
        self.assertEqual(by_role["profile"], str(profile_file))
        self.assertEqual(by_role["script"], str(workdir / "run.sbatch"))

    def test_dry_run_wrap_mode_prints_wrap_and_never_submits(self):
        payload = make_resolve_payload()
        payload["resolved"] = [item for item in payload["resolved"] if item["role"] != "script"]
        fake = FakeCluster(resolve_payload=payload)
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            [
                "--dry-run",
                "--host", "evo2",
                "--workdir", "$HOME/work/campaign",
                "--toolkit-root", "$HOME/work/campaign-toolkit",
                "--binary", "bin/benchbin",
                "--ld-library-path", "$MKLROOT/lib",
                "--profile", "evo2-zen5-16c",
                "--arm", "mkl",
                "--time", "00:25:00",
                "--wrap", "echo measure",
            ],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        sbatch_line = next(line for line in out.getvalue().splitlines() if line.startswith("sbatch: "))
        self.assertIn("--time=00:25:00", sbatch_line)
        self.assertNotIn("--partition", sbatch_line)
        self.assertIn("'--wrap=echo measure'", sbatch_line)
        self.assertEqual(fake.sbatch_calls, [])


if __name__ == "__main__":
    unittest.main()
