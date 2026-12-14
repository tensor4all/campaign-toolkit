"""Offline fixture-based unit tests for campaign_toolkit.submit.

Every test uses injected fake ssh/sbatch runners and fixed synthetic inputs —
no ssh, no network, no Slurm, no wall-clock or machine-dependent assertions.
"""
from __future__ import annotations

import base64
import contextlib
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
    "workdir": "/target/work/campaign-152",
    "toolkit_root": "/target/work/campaign-toolkit",
    "python": "/target/usr/bin/python3.12",
    "mkl": "/target/opt/oneapi/mkl/2026.2",
    "binary": "/target/work/campaign-152/target/release/gemm_bench",
    "ld_dir": "/target/opt/oneapi/mkl/2026.2/lib",
    "profile": "/target/work/campaign-toolkit/campaign_toolkit/profiles/evo2-zen5-16c.yaml",
    "record_dir": "/target/work/campaign-152/data/results",
    "link_preflight": "/target/work/campaign-152/benchmarks/link-preflight.yaml",
    "script": "/target/work/campaign-152/measure-152.sbatch",
}


def make_resolve_payload(overrides: dict | None = None, *, extra_resolved: list[dict] | None = None) -> dict:
    p = dict(SYNTHETIC_PATHS)
    if overrides:
        p.update(overrides)
    resolved = [
        {"role": "python", "path": p["python"], "source": "--python 'python3' (target PATH)", "raw": "python3"},
        {"role": "mkl", "path": p["mkl"], "source": "target link-preflight arm 'mkl' MKLROOT default_glob '/opt/intel/oneapi/mkl/*'", "raw": "/opt/intel/oneapi/mkl/*"},
        {"role": "binary", "path": p["binary"], "source": "--binary 'target/release/gemm_bench'", "raw": "target/release/gemm_bench"},
        {"role": "ld_library_path", "path": p["ld_dir"], "source": "--ld-library-path '$MKLROOT/lib'", "raw": "$MKLROOT/lib"},
        {"role": "profile", "path": p["profile"], "source": "--profile 'evo2-zen5-16c' (target toolkit profiles)", "raw": "evo2-zen5-16c"},
        {"role": "record_dir", "path": p["record_dir"], "source": "--record-dir 'data/results'", "raw": "data/results"},
        {"role": "script", "path": p["script"], "source": "--script 'measure-152.sbatch'", "raw": "measure-152.sbatch"},
    ]
    if extra_resolved:
        resolved.extend(extra_resolved)
    return {
        "workdir": p["workdir"],
        "toolkit_root": p["toolkit_root"],
        "mkl_root": p["mkl"],
        "ld_library_path": [p["ld_dir"]],
        "link_preflight_config": p["link_preflight"],
        "env_overrides": {"CARGO_BUILD_JOBS": "4"},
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
            "link preflight on target-host (evo2-zen5-16c): /target/work/campaign-152/benchmarks/link-preflight.yaml\n"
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
        if len(cmd) >= 3 and cmd[-3] == "test" and cmd[-2] == "-e":
            path = cmd[-1].strip("'")
            self.test_e_paths.append(path)
            if path in self.ssh_fail_paths:
                return submit.CommandResult(returncode=255, stderr="ssh: connect to host evo2_vpn: Connection refused")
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
        "--campaign", "campaign-152",
        "--host", "evo2",
        "--toolkit-root", "$HOME/work/campaign-toolkit",
        "--python", "python3",
        "--binary", "target/release/gemm_bench",
        "--ld-library-path", "$MKLROOT/lib",
        "--profile", "evo2-zen5-16c",
        "--record-dir", "data/results",
        "--arm", "mkl",
        "--time", "00:30:00",
        "--job-name", "gemm-152",
        "--dependency", "afterok:141",
        "--env", "CARGO_BUILD_JOBS=4",
        "--script", "measure-152.sbatch",
        *extra,
    ]


class SubmitDryRunTest(unittest.TestCase):
    def test_all_paths_present_exact_output_and_never_submits(self):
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
        self.assertEqual(err.getvalue(), "")

        width = max(
            len(SYNTHETIC_PATHS[k])
            for k in ("python", "mkl", "binary", "ld_dir", "profile", "record_dir", "script")
        )
        expected = "\n".join([
            f"[resolve] {'python':<9} {SYNTHETIC_PATHS['python']:<{width}}  ok",
            f"[resolve] {'mkl':<9} {SYNTHETIC_PATHS['mkl']:<{width}}  ok",
            f"[resolve] {'binary':<9} {SYNTHETIC_PATHS['binary']:<{width}}  ok",
            f"[resolve] {'library':<9} {SYNTHETIC_PATHS['ld_dir']:<{width}}  ok",
            f"[resolve] {'profile':<9} {SYNTHETIC_PATHS['profile']:<{width}}  ok",
            f"[resolve] {'record':<9} {SYNTHETIC_PATHS['record_dir']:<{width}}  ok",
            f"[resolve] {'script':<9} {SYNTHETIC_PATHS['script']:<{width}}  ok",
            "[ssh evo2] existence: all 7 paths present",
            "[link] link preflight on target-host (evo2-zen5-16c): /target/work/campaign-152/benchmarks/link-preflight.yaml",
            "[link]   OK   mkl  [harness/build.rs (feature link-mkl)]  (0.05 s)",
            "[link] LINK PREFLIGHT OK",
            "[link] preflight PASS (0 missing)",
            (
                "[would submit] sbatch --time=00:30:00 --job-name=gemm-152 --dependency=afterok:141 "
                f"--chdir={SYNTHETIC_PATHS['workdir']} "
                f"--export=ALL,PYTHONPATH={SYNTHETIC_PATHS['toolkit_root']},"
                f"LD_LIBRARY_PATH={SYNTHETIC_PATHS['ld_dir']},CARGO_BUILD_JOBS=4 "
                f"{SYNTHETIC_PATHS['script']}"
            ),
            "[dry run] nothing submitted — re-run with --submit to enqueue.",
            "",
        ])
        self.assertEqual(out.getvalue(), expected)

        # Every ssh call uses BatchMode=yes.
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2"])
            self.assertNotRegex(" ".join(ssh_cmd), r"(?:^|\s|&&)sbatch(?:\s|$)")

        # Every unique resolved path was checked once via `test -e`.
        self.assertEqual(len(fake.test_e_paths), 7)
        self.assertEqual(len(fake.test_e_paths), len(set(fake.test_e_paths)))

        # Link preflight ran on target host.
        self.assertEqual(len(fake.link_preflight_calls), 1)
        self.assertIn("--arm mkl", " ".join(fake.link_preflight_calls[0]))

        # Zero submission calls happened.
        self.assertEqual(fake.sbatch_calls, [])

    def test_plain_call_without_flags_is_dry_by_default_and_never_submits(self):
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            base_cli_args(),
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("[dry run] nothing submitted — re-run with --submit to enqueue.", out.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_missing_path_fails_at_once_no_partial_ok_exact_output(self):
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
        self.assertEqual(code, 1)
        # No partial OK output on stdout.
        self.assertEqual(out.getvalue(), "")
        expected_err = (
            f"ERROR: [resolve] {'binary':<8} {missing}  MISSING (from --binary 'target/release/gemm_bench')\n"
            f"missing binary path on evo2: {missing} (resolved from --binary 'target/release/gemm_bench')\n"
        )
        self.assertEqual(err.getvalue(), expected_err)
        # Stopped at the missing path before remaining paths, link preflight, or submission.
        self.assertEqual(fake.test_e_paths, [SYNTHETIC_PATHS["python"], SYNTHETIC_PATHS["mkl"], missing])
        self.assertEqual(fake.link_preflight_calls, [])
        self.assertEqual(fake.sbatch_calls, [])

    def test_link_preflight_failure_fails_and_names_link(self):
        failure_output = (
            "link preflight on target-host (evo2-zen5-16c): /target/work/campaign-152/benchmarks/link-preflight.yaml\n"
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
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        err_text = err.getvalue()
        self.assertIn("[link] preflight FAIL (1 missing):", err_text)
        self.assertIn("libiomp5.so", err_text)
        self.assertIn("-liomp5", err_text)
        self.assertIn("LINK PREFLIGHT FAILED", err_text)
        self.assertEqual(len(fake.link_preflight_calls), 1)
        self.assertEqual(fake.sbatch_calls, [])

    def test_explicit_submit_runs_dry_run_preflight_then_submits(self):
        fake = FakeCluster(sbatch_stdout="987654\n")
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(len(fake.test_e_paths), 7)
        self.assertEqual(len(fake.link_preflight_calls), 1)
        self.assertEqual(len(fake.sbatch_calls), 1)
        submitted_cmd = fake.sbatch_calls[0]
        self.assertEqual(submitted_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2"])
        self.assertIn("sbatch --time=00:30:00", submitted_cmd[-1])
        self.assertNotIn("--partition", submitted_cmd[-1])
        self.assertIn("[submitted] 987654", out.getvalue())
        self.assertNotIn("[dry run] nothing submitted", out.getvalue())

    def test_explicit_submit_refuses_to_enqueue_when_preflight_fails(self):
        fake = FakeCluster(missing_paths={SYNTHETIC_PATHS["binary"]})
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("MISSING", err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_dry_run_and_submit_are_mutually_exclusive(self):
        fake = FakeCluster()
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            submit.main(
                ["--dry-run", "--submit", *base_cli_args()],
                ssh_runner=fake.ssh_runner,
                sbatch_runner=fake.sbatch_runner,
                stderr=err,
            )
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("not allowed with argument --dry-run", err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_long_job_includes_partition_and_never_submits_in_dry_run(self):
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
        would_line = next(line for line in out.getvalue().splitlines() if line.startswith("[would submit] "))
        self.assertIn("--partition=bench", would_line)
        self.assertIn("--time=01:00:00", would_line)
        self.assertEqual(fake.sbatch_calls, [])

    def test_ssh_route_and_identity_key_passed_with_batch_mode(self):
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            [
                "--dry-run",
                "--ssh-route", "evo2_vpn",
                "--ssh-identity", "/keys/synthetic_key",
                *base_cli_args(),
            ],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        # Note: base_cli_args passes --host evo2 after --ssh-route; test explicit override after base_cli_args.
        self.assertEqual(fake.sbatch_calls, [])

        fake2 = FakeCluster()
        out2, err2 = io.StringIO(), io.StringIO()
        code2 = submit.main(
            [
                *base_cli_args(),
                "--ssh-route", "evo2_vpn",
                "--ssh-identity", "/keys/synthetic_key",
                "--dry-run",
            ],
            ssh_runner=fake2.ssh_runner,
            sbatch_runner=fake2.sbatch_runner,
            stdout=out2,
            stderr=err2,
        )
        self.assertEqual(code2, 0, err2.getvalue())
        for ssh_cmd in fake2.ssh_calls:
            self.assertEqual(
                ssh_cmd[:6],
                ["ssh", "-o", "BatchMode=yes", "-i", "/keys/synthetic_key", "evo2_vpn"],
            )
        self.assertIn("[ssh evo2_vpn] existence: all 7 paths present", out2.getvalue())
        self.assertEqual(fake2.sbatch_calls, [])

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

    def test_ssh_transport_error_is_reported_distinctly(self):
        fake = FakeCluster(ssh_fail_paths={SYNTHETIC_PATHS["python"]})
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("ssh verification failed", err.getvalue())
        self.assertIn(SYNTHETIC_PATHS["python"], err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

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
            "campaign": "campaign-152",
            "ssh_route": "evo2_vpn",
            "ssh_options": ["-o", "ConnectTimeout=5"],
            "toolkit_root": "$HOME/work/campaign-toolkit",
            "binary": "target/release/gemm_bench",
            "ld_library_path": ["$MKLROOT/lib"],
            "profile": "evo2-zen5-16c",
            "arms": ["mkl"],
            "time": "02:00:00",
            "partition": "bench",
            "script": "measure-152.sbatch",
        }))
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--config", str(cfg_path), "--time", "00:20:00"],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertTrue(
            all(cmd[:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "evo2_vpn"] for cmd in fake.ssh_calls)
        )
        would_line = next(line for line in out.getvalue().splitlines() if line.startswith("[would submit] "))
        self.assertIn("--time=00:20:00", would_line)
        self.assertNotIn("--partition", would_line)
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
            workdir / "data" / "results",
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
            "workdir_source": "--campaign 'camp' (~/work/camp)",
            "toolkit_root": "$HOME/work/toolkit",
            "python": "python3",
            "mkl_root": None,
            "mkl_glob": str(tmp / "opt" / "mkl" / "*"),
            "check_mkl": True,
            "binary": "bin/benchbin",
            "ld_library_path": ["$MKLROOT/lib"],
            "inherit_ld_library_path": False,
            "profile": "evo2-zen5-16c",
            "record_dir": "data/results",
            "link_preflight_config": None,
            "arms": ["mkl"],
            "vendor": None,
            "env": [],
            "script": "scripts/job.sbatch",
        }
        req_b64 = base64.b64encode(json.dumps(req).encode("utf-8")).decode("ascii")
        iso_env = {"HOME": str(home), "PATH": str(fake_bin)}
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
        self.assertEqual(by_role["mkl"], str(mkl_2026))
        self.assertEqual(by_role["binary"], str(workdir / "bin" / "benchbin"))
        self.assertEqual(by_role["ld_library_path"], str(mkl_2026 / "lib"))
        self.assertEqual(by_role["profile"], str(toolkit / "campaign_toolkit" / "profiles" / "evo2-zen5-16c.yaml"))
        self.assertEqual(by_role["record_dir"], str(workdir / "data" / "results"))
        self.assertEqual(by_role["script"], str(workdir / "scripts" / "job.sbatch"))

    def test_resolve_target_paths_bootstrap_wrapper_executes_cleanly(self):
        """Exercise the exact base64 bootstrap command built by resolve_target_paths (local, no ssh)."""
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-boot-"))
        self.addCleanup(shutil.rmtree, tmp)
        workdir = tmp / "work"
        (workdir / "bin").mkdir(parents=True)
        (workdir / "bin" / "bench").write_text("")
        (workdir / "run.sbatch").write_text("#!/bin/sh\n")
        profile_file = workdir / "profile.toml"
        profile_file.write_text("name = 'synth-profile'\n")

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

    def test_scripts_submit_py_shim_local_dry_run_fixture(self):
        """Invoke scripts/submit.py directly against a local temp fixture (no ssh, no Slurm)."""
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-shim-"))
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "bin").mkdir()
        (tmp / "bin" / "bench").write_text("")
        (tmp / "profile.toml").write_text("name = 'fixture'\n")
        (tmp / "job.sbatch").write_text("#!/bin/sh\n")

        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLKIT / "scripts" / "submit.py"),
                "--local",
                "--workdir", str(tmp),
                "--python", sys.executable,
                "--no-mkl",
                "--binary", "bin/bench",
                "--profile", "profile.toml",
                "--time", "00:30:00",
                "--script", "job.sbatch",
                "--dry-run",
            ],
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[local] existence: all 5 paths present", proc.stdout)
        self.assertIn("[would submit] sbatch --time=00:30:00", proc.stdout)
        self.assertNotIn("--partition", proc.stdout)
        self.assertIn("[dry run] nothing submitted — re-run with --submit to enqueue.", proc.stdout)

    def test_vendor_selects_matching_link_preflight_arms_and_merges_ld_paths(self):
        payload = make_resolve_payload()
        payload["selected_arms"] = ["intel_mkl_arm"]
        payload["ld_library_path"] = [SYNTHETIC_PATHS["ld_dir"], "/target/opt/extra/lib"]
        payload["env_overrides"] = {"LD_LIBRARY_PATH": "/target/opt/extra/lib", "CARGO_BUILD_JOBS": "4"}
        fake = FakeCluster(resolve_payload=payload)
        out, err = io.StringIO(), io.StringIO()
        args = [a for a in base_cli_args() if a not in ("--arm", "mkl")]
        code = submit.main(
            ["--dry-run", *args, "--vendor", "mkl", "--env", "LD_LIBRARY_PATH=/target/opt/extra/lib"],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        lp_cmd = " ".join(fake.link_preflight_calls[0])
        self.assertIn("--arm intel_mkl_arm", lp_cmd)
        self.assertIn(f"{SYNTHETIC_PATHS['ld_dir']}:/target/opt/extra/lib", lp_cmd)
        would_line = next(line for line in out.getvalue().splitlines() if line.startswith("[would submit] "))
        self.assertIn(f"LD_LIBRARY_PATH={SYNTHETIC_PATHS['ld_dir']}:/target/opt/extra/lib", would_line)
        self.assertEqual(fake.sbatch_calls, [])


if __name__ == "__main__":
    unittest.main()
