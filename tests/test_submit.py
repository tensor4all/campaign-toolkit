"""Offline fixture-based unit tests for campaign_toolkit.submit.

Every test uses injected fake ssh/sbatch runners and fixed synthetic inputs —
no ssh, no network, no Slurm, no wall-clock or machine-dependent assertions.
"""
from __future__ import annotations

import base64
import contextlib
import datetime
import io
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import rehearsal, run_state, submit  # noqa: E402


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
    "pinned_script": "/target/work/campaign-152/benchmarks/scripts/pinned.sh",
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
        "hostname": p.get("hostname", "EVO-X2"),
        "workdir": p["workdir"],
        "toolkit_root": p["toolkit_root"],
        "mkl_root": p["mkl"],
        "ld_library_path": [p["ld_dir"]],
        "link_preflight_config": p["link_preflight"],
        "env_overrides": {"CARGO_BUILD_JOBS": "4"},
        "resolved": resolved,
        "errors": [],
    }


def make_rehearsal_payload(*, profile="evo2-zen5-16c", revision="a" * 40,
                            suite_id="fixture-kernels", arms=("mkl",), threads=(1, 4),
                            toolkit_commit=None, hostname="fixture-host"):
    commit = toolkit_commit if toolkit_commit is not None else run_state.toolkit_commit()
    record = {
        "schema_version": 1,
        "suite_id": suite_id,
        "profile": profile,
        "suite_file": f"benchmarks/suites/{suite_id}.yaml",
        "suite_sha256": "1" * 64,
        "descriptor_sha256": "2" * 64,
        "scripts_sha256": {"scripts/job.sbatch": "3" * 64},
        "toolkit_commit": commit,
        "revisions": {"library": revision},
        "arms": list(arms),
        "threads": list(threads),
        "host": {"hostname": hostname, "cpu": "Fixture CPU", "profile": profile},
        "recorded_at": "2026-12-30T00:00:00+00:00",
    }
    current = {
        "suite_file": record["suite_file"],
        "suite_sha256": record["suite_sha256"],
        "descriptor_sha256": record["descriptor_sha256"],
        "scripts_sha256": dict(record["scripts_sha256"]),
        "toolkit_commit": commit,
        "revisions": dict(record["revisions"]),
        "host": {"hostname": hostname, "profile": profile},
    }
    revision = record["revisions"].get("library") or "no-revision"
    return {
        "records": [{
            "path": (f"/target/work/campaign-152/target/rehearsals/{profile}/{suite_id}/"
                     f"{arms[0] if arms else 'none'}/{revision}.json"),
            "record": record,
            "current": current,
        }],
        "declared": {suite_id: {"arms": list(arms), "threads": list(threads)}},
    }


def _rehearsal_request(cmd):
    """Decode the base64 request our remote rehearsal script was given, when present."""
    joined = " ".join(cmd)
    if "ctk-rehearsal" not in joined:
        return None
    try:
        script = shlex.split(cmd[-1])[-1]
        token = script.rsplit(" ", 1)[-1]
        return json.loads(base64.b64decode(token).decode("utf-8"))
    except Exception:
        return None


def install_local_rehearsal(root, *, profile, arm=None, suite_id="fixture-kernels"):
    """Write a valid record for a local temp campaign that has no measured revision."""
    root = pathlib.Path(root)
    descriptor = root / "benchmarks" / "campaign.yaml"
    if not descriptor.exists():
        descriptor.parent.mkdir(parents=True, exist_ok=True)
        descriptor.write_text(yaml.safe_dump({"measured": {"protocol": "campaign"}}))
    suite = root / "benchmarks" / "suites" / f"{suite_id}.yaml"
    suite.parent.mkdir(parents=True, exist_ok=True)
    suite.write_text(yaml.safe_dump({"schema_version": 1, "id": suite_id}))
    return rehearsal.make_record(
        root, profile=profile, suite_id=suite_id, arm=arm, threads=[1], revisions={},
        toolkit_commit=run_state.toolkit_commit(),
    )


class FakeCluster:
    """Deterministic fake ssh + sbatch harness recording every invocation."""

    def __init__(
        self,
        *,
        resolve_payload: dict | None = None,
        missing_paths: set[str] | None = None,
        ssh_fail_paths: set[str] | None = None,
        pinned_script_content: str = "#!/usr/bin/env bash\n# boundary-protocol: b1\n",
        pinned_script_rc: int = 0,
        pinned_script_stderr: str = "",
        script_content: str = "#!/usr/bin/env bash\n#SBATCH --time=00:30:00\n",
        script_rc: int = 0,
        script_stderr: str = "",
        link_preflight_rc: int = 0,
        link_preflight_stdout: str = (
            "link preflight on target-host (evo2-zen5-16c): /target/work/campaign-152/benchmarks/link-preflight.yaml\n"
            "  OK   mkl  [harness/build.rs (feature link-mkl)]  (0.05 s)\n"
            "LINK PREFLIGHT OK\n"
        ),
        link_preflight_stderr: str = "",
        sbatch_rc: int = 0,
        sbatch_stdout: str = "424242\n",
        sbatch_stderr: str = "",
        saved_runs: dict | None = None,
        rehearsal_payload: dict | None = None,
        rehearsal_declared: dict | None = None,
    ):
        self.resolve_payload = resolve_payload if resolve_payload is not None else make_resolve_payload()
        self.missing_paths = set(missing_paths or ())
        self.ssh_fail_paths = set(ssh_fail_paths or ())
        self.pinned_script_content = pinned_script_content
        self.pinned_script_rc = pinned_script_rc
        self.pinned_script_stderr = pinned_script_stderr
        self.script_content = script_content
        self.script_rc = script_rc
        self.script_stderr = script_stderr
        self.link_preflight_rc = link_preflight_rc
        self.link_preflight_stdout = link_preflight_stdout
        self.link_preflight_stderr = link_preflight_stderr
        self.sbatch_rc = sbatch_rc
        self.sbatch_stdout = sbatch_stdout
        self.sbatch_stderr = sbatch_stderr
        self.saved_runs = saved_runs or {"states": [], "runs": [], "head": None}
        self.rehearsal_payload = rehearsal_payload
        self.rehearsal_declared = rehearsal_declared
        self.ssh_calls: list[list[str]] = []
        self.test_e_paths: list[str] = []
        self.pinned_script_calls: list[list[str]] = []
        self.script_calls: list[list[str]] = []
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
        if len(cmd) >= 3 and cmd[-3] == "cat" and cmd[-2] == "--":
            path = cmd[-1].strip("'")
            if path.endswith("pinned.sh"):
                self.pinned_script_calls.append(list(cmd))
                return submit.CommandResult(
                    returncode=self.pinned_script_rc,
                    stdout=self.pinned_script_content if self.pinned_script_rc == 0 else "",
                    stderr=self.pinned_script_stderr,
                )
            self.script_calls.append(list(cmd))
            return submit.CommandResult(
                returncode=self.script_rc,
                stdout=self.script_content if self.script_rc == 0 else "",
                stderr=self.script_stderr,
            )
        joined = " ".join(cmd)
        if "ctk-rehearsal" in joined:
            request = _rehearsal_request(cmd) or {}
            arms = list(request.get("arms") or ())
            if request.get("vendor") and request["vendor"] not in arms:
                arms.append(request["vendor"])
            if not arms:
                arms = ["mkl"]
            suites = list(request.get("suites") or ())
            if request.get("declarations_only"):
                if self.rehearsal_declared is not None:
                    declared = self.rehearsal_declared
                elif self.rehearsal_payload is not None:
                    declared = self.rehearsal_payload.get("declared") or {}
                else:
                    declared = {
                        suite_id: {
                            "arms": arms,
                            "arm_kinds": {arm: "vendor" for arm in arms},
                            "threads": list(request.get("threads") or (1, 4)),
                        }
                        for suite_id in suites
                    }
                return submit.CommandResult(
                    returncode=0, stdout=json.dumps({"records": [], "declared": declared}) + "\n")
            payload = self.rehearsal_payload
            if payload is None:
                payload = make_rehearsal_payload(
                    profile=request.get("profile") or "evo2-zen5-16c",
                    revision=request.get("rev") or "a" * 40,
                    suite_id=suites[0] if suites else "fixture-kernels",
                    arms=arms,
                    threads=list(request.get("threads") or (1, 4)),
                )
            return submit.CommandResult(returncode=0, stdout=json.dumps(payload) + "\n")
        if "ctk-saved-runs" in joined:
            return submit.CommandResult(returncode=0, stdout=json.dumps(self.saved_runs) + "\n")
        if "links=$(LC_ALL=C ldd " in joined:
            return submit.CommandResult(returncode=0)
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
        return submit.CommandResult(returncode=self.sbatch_rc, stdout=self.sbatch_stdout, stderr=self.sbatch_stderr)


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
        "--suite", "fixture-kernels",
        "--time", "00:30:00",
        "--class", "A",
        "--job-name", "gemm-152",
        "--dependency", "after:141",
        "--after-foreign", "141",
        "--reason", "fixture foreign dependency",
        "--env", "CARGO_BUILD_JOBS=4",
        "--script", "measure-152.sbatch",
        *extra,
    ]


class SubmitDryRunTest(unittest.TestCase):
    def test_unmanaged_chain_dependencies_are_refused(self):
        config = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())) / "submit.yaml"
        config.write_text("dependency: afterok:141\n")
        env_config = config.with_name("env.yaml")
        env_config.write_text("env: {SBATCH_DEPENDENCY: 'afterany:141'}\n")
        for option in ("--dependency=afterok:141", "--dependency=afterany:141", f"--config={config}",
                       "--sbatch-arg=--dependency=afterok:141", "--sbatch-arg=-dafterany:141",
                       "--env=SBATCH_DEPENDENCY=afterok:141", f"--config={env_config}"):
            err = io.StringIO()
            self.assertEqual(submit.main(["--local", "--submit", "--class", "A", "--wrap", "true", option],
                                         sbatch_runner=mock.Mock(side_effect=AssertionError), stderr=err), 2)
            self.assertIn("use --chain", err.getvalue())

    def test_batch_script_sbatch_dependency_directives_are_refused(self):
        tmpdir = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        pinned = tmpdir / "benchmarks" / "scripts" / "pinned.sh"
        pinned.parent.mkdir(parents=True, exist_ok=True)
        pinned.write_text("#!/usr/bin/env bash\n# boundary-protocol: b1\n", encoding="utf-8")
        directives = (
            "#SBATCH --dependency=afterany:141",
            "#SBATCH --dependency afterok:141",
            "#SBATCH--dependency=afterok:141",
            "#SLURM --dependency=afterany:141",
            "#SLURM --dependency afterany:141",
            "#SLURM--dependency=afterok:141",
            "#SBATCH --dep=afterany:141",
            "#SBATCH -d afterany:141",
            "#SBATCH -dafterok:141",
            "#SBATCH -Qd afterany:141",
            "#SBATCH -t 00:30:00 --dependency=afterany:141 # inline comment",
        )
        for idx, directive in enumerate(directives):
            script = tmpdir / f"bad-{idx}.sbatch"
            script.write_text(f"#!/usr/bin/env bash\n# comment\n\n{directive}\necho hi\n", encoding="utf-8")
            config = tmpdir / f"submit-{idx}.yaml"
            config.write_text(f"script: {script}\nworkdir: {tmpdir}\ncheck_mkl: false\n", encoding="utf-8")
            for label, argv in (
                ("cli", ["--local", "--submit", "--class", "A", "--no-mkl", "--workdir", str(tmpdir), "--script", str(script)]),
                ("yaml", ["--local", "--submit", "--class", "A", f"--config={config}"]),
                ("positional", ["--local", "--submit", "--class", "A", "--no-mkl", "--workdir", str(tmpdir), str(script)]),
            ):
                with self.subTest(directive=directive, via=label):
                    err = io.StringIO()
                    code = submit.main(
                        argv,
                        sbatch_runner=mock.Mock(side_effect=AssertionError),
                        stderr=err,
                    )
                    self.assertEqual(code, 2, err.getvalue())
                    self.assertIn("line 4", err.getvalue())
                    self.assertIn(directive, err.getvalue())
                    self.assertIn("use --chain", err.getvalue())

        # Remote SSH script with #SBATCH --dependency and fail-closed on unreadable or unparseable script.
        fake_dep = FakeCluster(script_content="#!/usr/bin/env bash\n#SBATCH --dependency=afterany:141\n")
        err = io.StringIO()
        code = submit.main(["--dry-run", "--class", "A", *base_cli_args()], ssh_runner=fake_dep.ssh_runner,
                           sbatch_runner=fake_dep.sbatch_runner, stdout=io.StringIO(), stderr=err)
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("line 2", err.getvalue())
        self.assertIn("#SBATCH --dependency=afterany:141", err.getvalue())
        self.assertEqual(fake_dep.sbatch_calls, [])

        fake_unreadable = FakeCluster(script_rc=1, script_stderr="cat: permission denied\n")
        err = io.StringIO()
        code = submit.main(["--submit", *base_cli_args()], ssh_runner=fake_unreadable.ssh_runner,
                           sbatch_runner=fake_unreadable.sbatch_runner, stdout=io.StringIO(), stderr=err)
        self.assertEqual(code, 1, err.getvalue())
        self.assertIn("failed to read batch script", err.getvalue())
        self.assertEqual(fake_unreadable.sbatch_calls, [])

        fake_unparseable = FakeCluster(script_content="#!/usr/bin/env bash\n#SBATCH --job-name='unterminated\n")
        err = io.StringIO()
        code = submit.main(["--dry-run", *base_cli_args()], ssh_runner=fake_unparseable.ssh_runner,
                           sbatch_runner=fake_unparseable.sbatch_runner, stdout=io.StringIO(), stderr=err)
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("line 2", err.getvalue())
        self.assertIn("unparseable #SBATCH directive", err.getvalue())
        self.assertEqual(fake_unparseable.sbatch_calls, [])

    def test_batch_script_self_location_is_refused(self):
        bad_scripts = {
            "dirname-double-quoted": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                '. "$(dirname "$0")/common.sh"\n'
            ),
            "dirname-unquoted": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                '. "$(dirname $0)/common.sh"\n'
            ),
            "bash-source": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            ),
            "readlink": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                'ROOT="$(readlink -f $0)"\n'
            ),
            "realpath": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                'ROOT="$(realpath "$0")"\n'
            ),
            "dirname-braced": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                '. "$(dirname "${0}")/common.sh"\n'
            ),
            "brace-percent-sibling": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                '. "${0%/*}/common.sh"\n'
            ),
        }
        for label, content in bad_scripts.items():
            with self.subTest(script=label):
                fake = FakeCluster(script_content=content)
                err = io.StringIO()
                code = submit.main(["--dry-run", *base_cli_args()],
                                   ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                                   stdout=io.StringIO(), stderr=err)
                self.assertEqual(code, 2, err.getvalue())
                self.assertIn("line 3", err.getvalue())
                self.assertIn(content.splitlines()[2], err.getvalue())
                self.assertIn('cd "$SLURM_SUBMIT_DIR"', err.getvalue())
                self.assertEqual(fake.sbatch_calls, [])

        accepted = {
            "submit-dir": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                'cd "$SLURM_SUBMIT_DIR"\n'
                '. ./common.sh\n'
            ),
            "comment-and-logging": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                '# dirname "$0" / BASH_SOURCE / readlink -f $0 point into the spool\n'
                'JOB_LABEL="$0"\n'
                'echo "started $JOB_LABEL"\n'
            ),
            "awk-dollar-zero": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                'LAST=$(awk \'END{print $0}\' log.txt)\n'
            ),
            "awk-dollar-zero-match": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                "awk '$0~/ok/' log.txt\n"
            ),
            "basename-name-only": (
                '#!/usr/bin/env bash\n'
                '#SBATCH --time=00:30:00\n'
                'echo "job $(basename "$0")"\n'
                'echo "job ${0##*/}"\n'
            ),
        }
        for label, content in accepted.items():
            with self.subTest(script=label):
                fake = FakeCluster(script_content=content)
                out, err = io.StringIO(), io.StringIO()
                code = submit.main(["--dry-run", *base_cli_args()],
                                   ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                                   stdout=out, stderr=err)
                self.assertEqual(code, 0, err.getvalue())
                self.assertIn("[would submit]", out.getvalue())
                self.assertEqual(fake.sbatch_calls, [])

    def test_wrap_self_location_is_refused(self):
        args = base_cli_args()
        script_idx = args.index("--script")
        del args[script_idx:script_idx + 2]
        fake = FakeCluster()
        err = io.StringIO()
        code = submit.main(
            ["--dry-run", *args, "--wrap", '. "$(dirname "$0")/common.sh"'],
            ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
            stdout=io.StringIO(), stderr=err,
        )
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("--wrap payload line 1", err.getvalue())
        self.assertIn('cd "$SLURM_SUBMIT_DIR"', err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_missing_host_uses_default_evo2_host_not_local_fallback(self):
        args = base_cli_args()
        idx = args.index("--host")
        del args[idx:idx + 2]
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True):
            code = submit.main(["--dry-run", *args],
                               ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                               stdout=out, stderr=err)
        self.assertEqual(code, 0, err.getvalue())
        self.assertTrue(fake.ssh_calls)
        for cmd in fake.ssh_calls:
            self.assertEqual(cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2"])
        self.assertIn("[ssh evo2] existence", out.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_actual_binary_preflight_on_target(self):
        for failure in (None, "libmkl_rt.so", "host unreachable"):
            with self.subTest(failure=failure):
                fake = FakeCluster()
                probe_calls = []

                def ssh_runner(cmd):
                    command = " ".join(cmd)
                    if failure == "host unreachable":
                        return submit.CommandResult(255, stderr=failure)
                    if "links=$(LC_ALL=C ldd " in command:
                        probe_calls.append(command)
                        script = shlex.split(cmd[-1])[-1]
                        script = script.replace(shlex.quote(SYNTHETIC_PATHS["binary"]), "/bin/true")
                        script = script.replace(shlex.quote(SYNTHETIC_PATHS["python"]), shlex.quote(sys.executable))
                        script = " && ".join(script.split(" && ")[1:])  # skip the synthetic target cwd
                        ldd_output = f"{failure} => not found" if failure else "libc.so.6 => /lib/libc.so.6"
                        return submit.default_runner([
                            "bash", "-c", f"ldd() {{ printf '%s\\n' {shlex.quote(ldd_output)}; }}; {script}",
                        ])
                    return fake.ssh_runner(cmd)

                out, err = io.StringIO(), io.StringIO()
                code = submit.main(["--dry-run", *base_cli_args()], ssh_runner=ssh_runner,
                                   sbatch_runner=fake.sbatch_runner, stdout=out, stderr=err)
                self.assertEqual(fake.sbatch_calls, [])
                if failure != "host unreachable":
                    self.assertEqual(len(probe_calls), 1)
                    self.assertIn(SYNTHETIC_PATHS["binary"] + " --version", probe_calls[0])
                if failure:
                    self.assertNotEqual(code, 0)
                    self.assertIn(failure, err.getvalue())
                    self.assertIn("evo2", err.getvalue())
                    self.assertNotIn("[would submit]", out.getvalue())
                else:
                    self.assertEqual(code, 0, err.getvalue())
                    self.assertIn("sbatch --time=00:30:00", out.getvalue())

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
            "[rehearsal] passed on fixture-host at 2026-12-30T00:00:00+00:00 "
            f"(/target/work/campaign-152/target/rehearsals/evo2-zen5-16c/fixture-kernels/mkl/{'a' * 40}.json)",
            "[foreign] after 141: fixture foreign dependency",
            f"[resolve] {'python':<9} {SYNTHETIC_PATHS['python']:<{width}}  ok",
            f"[resolve] {'mkl':<9} {SYNTHETIC_PATHS['mkl']:<{width}}  ok",
            f"[resolve] {'binary':<9} {SYNTHETIC_PATHS['binary']:<{width}}  ok",
            f"[resolve] {'library':<9} {SYNTHETIC_PATHS['ld_dir']:<{width}}  ok",
            f"[resolve] {'profile':<9} {SYNTHETIC_PATHS['profile']:<{width}}  ok",
            f"[resolve] {'record':<9} {SYNTHETIC_PATHS['record_dir']:<{width}}  ok",
            f"[resolve] {'script':<9} {SYNTHETIC_PATHS['script']:<{width}}  ok",
            "[ssh evo2] existence: all 7 paths present",
            f"[protocol] {SYNTHETIC_PATHS['pinned_script']}  b1 (required b1)  ok",
            "[link] link preflight on target-host (evo2-zen5-16c): /target/work/campaign-152/benchmarks/link-preflight.yaml",
            "[link]   OK   mkl  [harness/build.rs (feature link-mkl)]  (0.05 s)",
            "[link] LINK PREFLIGHT OK",
            "[link] preflight PASS (0 missing)",
            (
                "[would submit] env "
                f"PYTHONPATH={SYNTHETIC_PATHS['toolkit_root']} "
                f"MKLROOT={SYNTHETIC_PATHS['mkl']} "
                f"LD_LIBRARY_PATH={SYNTHETIC_PATHS['ld_dir']} "
                "CARGO_BUILD_JOBS=4 "
                "CAMPAIGN_JOB_CLASS=A "
                "CAMPAIGN_AFTER_FOREIGN=W3siam9iIjogIjE0MSIsICJyZWFzb24iOiAiZml4dHVyZSBmb3JlaWduIGRlcGVuZGVuY3kifV0= "
                "sbatch --time=00:30:00 --kill-on-invalid-dep=yes --nice=13000 --job-name=A-gemm-152 "
                "--dependency=after:141 "
                f"--chdir={SYNTHETIC_PATHS['workdir']} "
                f"--export=ALL,PYTHONPATH={SYNTHETIC_PATHS['toolkit_root']},"
                f"MKLROOT={SYNTHETIC_PATHS['mkl']},"
                f"LD_LIBRARY_PATH={SYNTHETIC_PATHS['ld_dir']},CARGO_BUILD_JOBS=4,"
                "CAMPAIGN_JOB_CLASS=A,"
                "CAMPAIGN_AFTER_FOREIGN=W3siam9iIjogIjE0MSIsICJyZWFzb24iOiAiZml4dHVyZSBmb3JlaWduIGRlcGVuZGVuY3kifV0= "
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

        # Boundary protocol was checked on target host via BatchMode SSH.
        self.assertEqual(len(fake.pinned_script_calls), 1)
        self.assertEqual(fake.pinned_script_calls[0][-1].strip("'"), SYNTHETIC_PATHS["pinned_script"])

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
            ["--dry-run", *base_cli_args("--time", "01:00:01")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        would_line = next(line for line in out.getvalue().splitlines() if line.startswith("[would submit] "))
        self.assertIn("--partition=bench", would_line)
        self.assertIn("--time=01:00:01", would_line)
        self.assertEqual(fake.sbatch_calls, [])

    def test_boundary_job_omits_partition_in_dry_run(self):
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
        self.assertNotIn("--partition", would_line)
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
        for short_t in (
            "1", "15", "30", "30:00", "29:59", "00:30:00", "0:30:00",
            "31", "30:01", "00:30:01", "59:59", "60", "60:00", "01:00:00", "1:00:00",
        ):
            self.assertIsNone(submit.partition_for_time(short_t), short_t)
            self.assertIsNone(submit.partition_for_time(short_t, "bench"), short_t)
        for long_t in ("60:01", "01:00:01", "01:30:00", "02:00:00", "12:00:00", "1-00:00:00", "1-0"):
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
            "suite": "fixture-kernels",
            "time": "02:00:00",
            "partition": "bench",
            "script": "measure-152.sbatch",
        }))
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--class", "A", "--config", str(cfg_path), "--time", "00:20:00"],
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
        (tmp / "benchmarks" / "scripts").mkdir(parents=True)
        (tmp / "benchmarks" / "scripts" / "pinned.sh").write_text("#!/usr/bin/env bash\n# boundary-protocol: b0\n")
        measured = tmp / "measured checkout"
        (measured / "benchmarks" / "scripts").mkdir(parents=True)
        (measured / "benchmarks" / "scripts" / "pinned.sh").write_text(
            "#!/usr/bin/env bash\n# boundary-protocol: b1\n"
        )
        (tmp / "benchmarks" / "campaign.yaml").write_text(
            yaml.safe_dump({"measured": {"extern_dir": "bin/../measured checkout"}})
        )
        shutil.copy2("/bin/true", tmp / "bin" / "bench")
        (tmp / "profile.toml").write_text("name = 'fixture'\n")
        (tmp / "job.sbatch").write_text("#!/bin/sh\n")
        install_local_rehearsal(tmp, profile="profile.toml")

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
                "--suite", "fixture-kernels",
                "--threads", "1",
                "--time", "00:30:00",
                "--class", "A",
                "--script", "job.sbatch",
                "--dry-run",
            ],
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[local] existence: all 5 paths present", proc.stdout)
        self.assertIn(f"[protocol] {measured / 'benchmarks' / 'scripts' / 'pinned.sh'}  b1 (required b1)  ok", proc.stdout)
        self.assertIn("sbatch --time=00:30:00", proc.stdout)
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

    def test_ld_library_path_and_pythonpath_preflight_parity_with_sbatch(self):
        payload = make_resolve_payload()
        payload["ld_library_path"] = [SYNTHETIC_PATHS["ld_dir"], "/target/opt/extra/lib"]
        payload["env_overrides"] = {
            "LD_LIBRARY_PATH": "/target/opt/extra/lib",
            "PYTHONPATH": "/target/extra/py",
            "CARGO_BUILD_JOBS": "4",
        }
        fake = FakeCluster(resolve_payload=payload)
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            [
                "--dry-run",
                *base_cli_args(),
                "--env", "LD_LIBRARY_PATH=/target/opt/extra/lib",
                "--env", "PYTHONPATH=/target/extra/py",
            ],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        lp_cmd = fake.link_preflight_calls[0][-1]
        expected_ld = f"{SYNTHETIC_PATHS['ld_dir']}:/target/opt/extra/lib"
        expected_py = f"{SYNTHETIC_PATHS['toolkit_root']}:/target/extra/py"
        self.assertIn(f"export LD_LIBRARY_PATH={expected_ld}", lp_cmd)
        self.assertNotIn("${LD_LIBRARY_PATH", lp_cmd)
        self.assertIn(f"export PYTHONPATH={expected_py}", lp_cmd)
        self.assertNotIn("${PYTHONPATH", lp_cmd)
        would_line = next(line for line in out.getvalue().splitlines() if line.startswith("[would submit] "))
        self.assertIn(f"LD_LIBRARY_PATH={expected_ld}", would_line)
        self.assertIn(f"PYTHONPATH={expected_py}", would_line)
        self.assertEqual(fake.sbatch_calls, [])

    def test_remote_submit_uses_login_shell_and_exports_resolved_mkl_root(self):
        fake = FakeCluster(sbatch_stdout="555123\n")
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(len(fake.sbatch_calls), 1)
        submitted_cmd = fake.sbatch_calls[0]
        self.assertEqual(submitted_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2"])
        self.assertTrue(submitted_cmd[-1].startswith("bash -lc "), submitted_cmd[-1])
        self.assertIn(f"MKLROOT={SYNTHETIC_PATHS['mkl']}", submitted_cmd[-1])
        self.assertIn(f"export MKLROOT={SYNTHETIC_PATHS['mkl']}", fake.link_preflight_calls[0][-1])
        self.assertIn("[submitted] 555123", out.getvalue())

    def test_resolve_target_paths_prefers_expanded_python_and_falls_back(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-pypick-"))
        self.addCleanup(shutil.rmtree, tmp)
        home = tmp / "fakehome"
        venv_bin = home / "venv" / "bin"
        poison_bin = tmp / "poison_bin"
        workdir = home / "work" / "camp"
        for d in (venv_bin, poison_bin, workdir / "bin"):
            d.mkdir(parents=True)
        (workdir / "bin" / "bench").write_text("")
        (workdir / "job.sbatch").write_text("#!/bin/sh\n")
        marker = tmp / "used_venv_py.txt"
        venv_py = venv_bin / "python3"
        venv_py.write_text(
            f"#!/bin/sh\necho used > {marker}\nexec {sys.executable} \"$@\"\n"
        )
        venv_py.chmod(0o755)
        poison_py = poison_bin / "python3"
        poison_py.write_text("#!/bin/sh\necho poison >&2\nexit 99\n")
        poison_py.chmod(0o755)

        spec = submit.JobSpec(
            host=None,
            workdir="$HOME/work/camp",
            python="$HOME/venv/bin/python3",
            check_mkl=False,
            binary="bin/bench",
            time="00:15:00",
            script="job.sbatch",
        )
        iso_env = {
            **os.environ,
            "HOME": str(home),
            "PATH": f"{poison_bin}:{os.environ.get('PATH', '')}",
        }

        def local_runner(cmd: list[str]) -> submit.CommandResult:
            proc = subprocess.run(cmd, env=iso_env, text=True, capture_output=True)
            return submit.CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        resolved = submit.resolve_target_paths(spec, ssh_runner=local_runner)
        self.assertTrue(marker.is_file(), "expected expanded --python to run instead of PATH python3")
        by_role = {e.role: e.path for e in resolved["entries"]}
        self.assertEqual(by_role["python"], str(venv_py))

        # When --python does not exist, resolve_target_paths falls back to python3 on PATH
        # so resolution succeeds and verify_target_paths reports the missing interpreter.
        fallback_spec = submit.JobSpec(
            host=None,
            workdir=str(workdir),
            python=str(home / "missing_venv" / "bin" / "python3"),
            check_mkl=False,
            binary="bin/bench",
            time="00:15:00",
            script="job.sbatch",
        )
        fallback_env = {
            **os.environ,
            "HOME": str(home),
            "PATH": f"{pathlib.Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
        }

        def fallback_runner(cmd: list[str]) -> submit.CommandResult:
            proc = subprocess.run(cmd, env=fallback_env, text=True, capture_output=True)
            return submit.CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        fb_resolved = submit.resolve_target_paths(fallback_spec, ssh_runner=fallback_runner)
        fb_by_role = {e.role: e.path for e in fb_resolved["entries"]}
        self.assertEqual(fb_by_role["python"], str(home / "missing_venv" / "bin" / "python3"))
        with self.assertRaises(submit.SubmitError) as ctx:
            submit.verify_target_paths(fallback_spec, fb_resolved["entries"], ssh_runner=fallback_runner)
        self.assertIn("MISSING", ctx.exception.message)

    def test_unparseable_or_missing_pyyaml_link_preflight_yaml_fails_closed(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-badyaml-"))
        self.addCleanup(shutil.rmtree, tmp)
        workdir = tmp / "work"
        (workdir / "benchmarks").mkdir(parents=True)
        (workdir / "job.sbatch").write_text("#!/bin/sh\n")

        def local_runner(cmd: list[str]) -> submit.CommandResult:
            proc = subprocess.run(cmd, text=True, capture_output=True)
            return submit.CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        # 1. Malformed YAML in benchmarks/link-preflight.yaml must fail closed.
        (workdir / "benchmarks" / "link-preflight.yaml").write_text("arms: [unclosed\n")
        bad_yaml_spec = submit.JobSpec(
            host=None,
            workdir=str(workdir),
            python=sys.executable,
            check_mkl=False,
            time="00:15:00",
            script="job.sbatch",
        )
        with self.assertRaises(submit.SubmitError) as ctx:
            submit.resolve_target_paths(bad_yaml_spec, ssh_runner=local_runner)
        self.assertEqual(ctx.exception.exit_code, 1)
        self.assertIn("failed to parse YAML", ctx.exception.message)

        # 2. Valid YAML when probe interpreter lacks PyYAML must also fail closed (no silent loader_paths omission).
        (workdir / "benchmarks" / "link-preflight.yaml").write_text(yaml.safe_dump({
            "arms": {"aocl": {"loader_paths": ["/opt/aocl/lib"], "libs": ["blis-mt"]}}
        }))
        no_yaml_dir = tmp / "no_yaml_pkg"
        no_yaml_dir.mkdir()
        (no_yaml_dir / "yaml.py").write_text("raise ModuleNotFoundError('No module named yaml')\n")
        no_yaml_py = tmp / "python_no_yaml"
        no_yaml_py.write_text(
            f"#!/bin/sh\nPYTHONPATH={no_yaml_dir} exec {sys.executable} \"$@\"\n"
        )
        no_yaml_py.chmod(0o755)

        no_yaml_spec = submit.JobSpec(
            host=None,
            workdir=str(workdir),
            python=str(no_yaml_py),
            check_mkl=False,
            time="00:15:00",
            script="job.sbatch",
        )
        with self.assertRaises(submit.SubmitError) as ctx2:
            submit.resolve_target_paths(no_yaml_spec, ssh_runner=local_runner)
        self.assertEqual(ctx2.exception.exit_code, 1)
        self.assertIn("PyYAML is unavailable", ctx2.exception.message)

    def test_submit_propagates_nonzero_sbatch_exit(self):
        fake = FakeCluster(
            sbatch_rc=17,
            sbatch_stdout="",
            sbatch_stderr="sbatch: error: Invalid partition name specified\n",
        )
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *base_cli_args()],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 17)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("sbatch submission failed", err.getvalue())
        self.assertIn("Invalid partition name specified", err.getvalue())
        self.assertEqual(len(fake.sbatch_calls), 1)

    @staticmethod
    def _write_slurm_precedence_fake_sbatch(path: pathlib.Path) -> None:
        """Write an offline fake sbatch implementing Slurm's --export=ALL,K=V precedence.

        In Slurm, variables already present in sbatch's submitting environment take
        precedence over K=V assignments listed after ALL.
        """
        path.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "export_arg = None\n"
            "for i, arg in enumerate(sys.argv[1:]):\n"
            "    if arg.startswith('--export='):\n"
            "        export_arg = arg.split('=', 1)[1]\n"
            "    elif arg == '--export' and i + 2 < len(sys.argv):\n"
            "        export_arg = sys.argv[i + 2]\n"
            "if export_arg is None:\n"
            "    job_env = dict(os.environ)\n"
            "else:\n"
            "    tokens = export_arg.split(',')\n"
            "    if tokens[0] == 'ALL':\n"
            "        job_env = dict(os.environ)\n"
            "        for item in tokens[1:]:\n"
            "            if '=' in item:\n"
            "                k, v = item.split('=', 1)\n"
            "                job_env.setdefault(k, v)\n"
            "            elif item in os.environ:\n"
            "                job_env[item] = os.environ[item]\n"
            "    elif tokens[0] == 'NONE':\n"
            "        job_env = {}\n"
            "        for item in tokens[1:]:\n"
            "            if '=' in item:\n"
            "                k, v = item.split('=', 1)\n"
            "                job_env[k] = v\n"
            "            elif item in os.environ:\n"
            "                job_env[item] = os.environ[item]\n"
            "    else:\n"
            "        job_env = {}\n"
            "        for item in tokens:\n"
            "            if '=' in item:\n"
            "                k, v = item.split('=', 1)\n"
            "                job_env[k] = v\n"
            "            elif item in os.environ:\n"
            "                job_env[item] = os.environ[item]\n"
            "with open(os.environ['FAKE_SBATCH_DUMP'], 'w', encoding='utf-8') as fh:\n"
            "    json.dump({'submit_env': dict(os.environ), 'job_env': job_env, 'argv': sys.argv}, fh)\n"
            "print('777001')\n",
            encoding="utf-8",
        )
        path.chmod(0o755)

    def test_remote_submit_overrides_conflicting_inherited_env_under_slurm_export_all(self):
        """Offline regression: login shell with conflicting LD_LIBRARY_PATH/MKLROOT/PYTHONPATH
        must not defeat resolved overrides under Slurm's --export=ALL precedence.
        """
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-env-remote-"))
        self.addCleanup(shutil.rmtree, tmp)
        home = tmp / "fakehome"
        workdir = home / "work" / "camp"
        req_toolkit = tmp / "required" / "toolkit"
        req_mkl = tmp / "required" / "mkl"
        req_lib = tmp / "required" / "lib"
        for d in (
            home,
            workdir / "bin",
            workdir / "benchmarks" / "scripts",
            req_toolkit / "campaign_toolkit",
            req_mkl / "lib",
            req_lib,
        ):
            d.mkdir(parents=True)
        shutil.copy2("/bin/true", workdir / "bin" / "bench")
        (workdir / "benchmarks" / "scripts" / "pinned.sh").write_text(
            "#!/usr/bin/env bash\n# boundary-protocol: b1\n",
            encoding="utf-8",
        )
        (workdir / "job.sbatch").write_text("#!/bin/sh\n")
        (workdir / "benchmarks" / "link-preflight.yaml").write_text(
            yaml.safe_dump({"arms": {"custom": {"loader_paths": [str(req_lib)], "libs": ["m"]}}}),
            encoding="utf-8",
        )
        preflight_dump = tmp / "preflight_env.json"
        (req_toolkit / "campaign_toolkit" / "__init__.py").write_text("", encoding="utf-8")
        (req_toolkit / "campaign_toolkit" / "link_preflight.py").write_text(
            "import json, os\n"
            "with open(os.environ['FAKE_PREFLIGHT_DUMP'], 'w', encoding='utf-8') as fh:\n"
            "    json.dump(dict(os.environ), fh)\n"
            "print('LINK PREFLIGHT OK')\n",
            encoding="utf-8",
        )
        fake_sbatch = tmp / "fake_sbatch"
        self._write_slurm_precedence_fake_sbatch(fake_sbatch)
        dump_file = tmp / "sbatch_env.json"

        # Simulate a target login shell exporting conflicting inherited values.
        (home / ".bash_profile").write_text(
            "export LD_LIBRARY_PATH=/old/lib\n"
            "export MKLROOT=/old/mkl\n"
            "export PYTHONPATH=/old/py\n"
            "export UNRELATED_LOGIN_VAR=from-login-shell\n",
            encoding="utf-8",
        )

        conflicting_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "LD_LIBRARY_PATH": "/old/lib",
            "MKLROOT": "/old/mkl",
            "PYTHONPATH": "/old/py",
            "FAKE_PREFLIGHT_DUMP": str(preflight_dump),
            "FAKE_SBATCH_DUMP": str(dump_file),
        }

        recorded_sbatch_cmds: list[list[str]] = []

        def local_ssh_emulator(cmd: list[str]) -> submit.CommandResult:
            self.assertEqual(cmd[:4], ["ssh", "-o", "BatchMode=yes", "synthetic-target"])
            remote_args = cmd[4:]
            if len(remote_args) == 3 and remote_args[0] == "test" and remote_args[1] == "-e":
                path = shlex.split(remote_args[2])[0]
                return submit.CommandResult(returncode=0 if os.path.exists(path) else 1)
            if len(remote_args) == 3 and remote_args[0] == "cat" and remote_args[1] == "--":
                path = shlex.split(remote_args[2])[0]
                proc = subprocess.run(["cat", "--", path], text=True, capture_output=True)
                return submit.CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
            self.assertEqual(len(remote_args), 1)
            self.assertTrue(remote_args[0].startswith("bash -lc "), remote_args[0])
            argv = shlex.split(remote_args[0])
            proc = subprocess.run(argv, env=conflicting_env, text=True, capture_output=True)
            return submit.CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        def local_sbatch_emulator(cmd: list[str]) -> submit.CommandResult:
            recorded_sbatch_cmds.append(list(cmd))
            return local_ssh_emulator(cmd)

        profiles = req_toolkit / "campaign_toolkit" / "profiles"
        profiles.mkdir(parents=True, exist_ok=True)
        (profiles / "fixture.yaml").write_text("name: fixture\n")
        install_local_rehearsal(workdir, profile="fixture")
        spec = submit.JobSpec(
            host="synthetic-target",
            workdir=str(workdir),
            toolkit_root=str(req_toolkit),
            python=sys.executable,
            profile="fixture",
            mkl_root=str(req_mkl),
            binary="bin/bench",
            ld_library_path=("$MKLROOT/lib", str(req_lib)),
            inherit_ld_library_path=False,
            env=(("CARGO_BUILD_JOBS", "4"),),
            suites=("fixture-kernels",),
            threads=(1,),
            time="00:15:00",
            job_class="A",
            sbatch_bin=str(fake_sbatch),
            script="job.sbatch",
        )

        res = submit.run_submit(
            spec,
            submit=True,
            ssh_runner=local_ssh_emulator,
            sbatch_runner=local_sbatch_emulator,
        )
        self.assertTrue(res["submitted"])
        self.assertEqual(res["job_id"], "777001")
        self.assertEqual(len(recorded_sbatch_cmds), 1)
        self.assertTrue(recorded_sbatch_cmds[0][-1].startswith("bash -lc "))

        captured = json.loads(dump_file.read_text(encoding="utf-8"))
        preflight_env = json.loads(preflight_dump.read_text(encoding="utf-8"))
        job_env = captured["job_env"]
        expected_ld = f"{req_mkl / 'lib'}:{req_lib}"
        self.assertEqual(job_env["LD_LIBRARY_PATH"], expected_ld)
        self.assertNotIn("/old/lib", job_env["LD_LIBRARY_PATH"])
        self.assertEqual(job_env["MKLROOT"], str(req_mkl))
        self.assertEqual(job_env["PYTHONPATH"], str(req_toolkit))
        self.assertEqual(job_env["CARGO_BUILD_JOBS"], "4")
        self.assertEqual(job_env["UNRELATED_LOGIN_VAR"], "from-login-shell")
        for key in ("LD_LIBRARY_PATH", "MKLROOT", "PYTHONPATH", "CARGO_BUILD_JOBS"):
            self.assertEqual(job_env[key], preflight_env[key], key)

    def test_local_submit_overrides_conflicting_inherited_env_under_slurm_export_all(self):
        """Offline regression: local submission with conflicting LD_LIBRARY_PATH/MKLROOT/PYTHONPATH
        also sets canonical overrides in sbatch's execution environment.
        """
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-env-local-"))
        self.addCleanup(shutil.rmtree, tmp)
        home = tmp / "fakehome"
        workdir = home / "work" / "camp"
        req_toolkit = tmp / "required" / "toolkit"
        req_mkl = tmp / "required" / "mkl"
        req_lib = tmp / "required" / "lib"
        for d in (home, workdir / "bin", workdir / "benchmarks" / "scripts", req_toolkit, req_mkl, req_lib):
            d.mkdir(parents=True)
        shutil.copy2("/bin/true", workdir / "bin" / "bench")
        (workdir / "benchmarks" / "scripts" / "pinned.sh").write_text(
            "#!/usr/bin/env bash\n# boundary-protocol: b1\n",
            encoding="utf-8",
        )
        (workdir / "job.sbatch").write_text("#!/bin/sh\n")
        fake_sbatch = tmp / "fake_sbatch"
        self._write_slurm_precedence_fake_sbatch(fake_sbatch)
        dump_file = tmp / "sbatch_env.json"

        conflicting_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "LD_LIBRARY_PATH": "/old/lib",
            "MKLROOT": "/old/mkl",
            "PYTHONPATH": "/old/py",
            "UNRELATED_LOCAL_VAR": "keep-local",
            "FAKE_SBATCH_DUMP": str(dump_file),
        }

        recorded_sbatch_cmds: list[list[str]] = []

        def local_runner(cmd: list[str]) -> submit.CommandResult:
            proc = subprocess.run(cmd, env=conflicting_env, text=True, capture_output=True)
            return submit.CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        def local_sbatch_runner(cmd: list[str]) -> submit.CommandResult:
            recorded_sbatch_cmds.append(list(cmd))
            return local_runner(cmd)

        profiles = req_toolkit / "campaign_toolkit" / "profiles"
        profiles.mkdir(parents=True, exist_ok=True)
        (profiles / "fixture.yaml").write_text("name: fixture\n")
        install_local_rehearsal(workdir, profile="fixture")
        spec = submit.JobSpec(
            host=None,
            workdir=str(workdir),
            toolkit_root=str(req_toolkit),
            python=sys.executable,
            profile="fixture",
            mkl_root=str(req_mkl),
            binary="bin/bench",
            ld_library_path=(str(req_lib),),
            inherit_ld_library_path=False,
            env=(("PYTHONPATH", str(tmp / "required" / "extra_py")),),
            suites=("fixture-kernels",),
            threads=(1,),
            time="00:15:00",
            job_class="A",
            sbatch_bin=str(fake_sbatch),
            script="job.sbatch",
        )

        res = submit.run_submit(
            spec,
            submit=True,
            ssh_runner=local_runner,
            sbatch_runner=local_sbatch_runner,
        )
        self.assertTrue(res["submitted"])
        self.assertEqual(res["job_id"], "777001")
        self.assertEqual(len(recorded_sbatch_cmds), 1)
        self.assertEqual(recorded_sbatch_cmds[0][0], "env")

        captured = json.loads(dump_file.read_text(encoding="utf-8"))
        job_env = captured["job_env"]
        self.assertEqual(job_env["LD_LIBRARY_PATH"], str(req_lib))
        self.assertNotIn("/old/lib", job_env["LD_LIBRARY_PATH"])
        self.assertEqual(job_env["MKLROOT"], str(req_mkl))
        self.assertEqual(job_env["PYTHONPATH"], f"{req_toolkit}:{tmp / 'required' / 'extra_py'}")
        self.assertNotIn("/old/py", job_env["PYTHONPATH"])
        self.assertEqual(job_env["UNRELATED_LOCAL_VAR"], "keep-local")

    def test_boundary_protocol_missing_header_is_deferred_in_dry_run_and_fails_submit(self):
        expected_err = (
            f"ERROR: {SYNTHETIC_PATHS['pinned_script']}: requires boundary protocol b1; "
            "update this script in its owning repository before measuring "
            f"(found missing, required b1; checkout {SYNTHETIC_PATHS['workdir']})\n"
        )
        for mode_args in ([], ["--dry-run"]):
            with self.subTest(mode=mode_args):
                fake = FakeCluster(pinned_script_content="#!/usr/bin/env bash\nset -euo pipefail\n")
                out, err = io.StringIO(), io.StringIO()
                code = submit.main(
                    [*mode_args, *base_cli_args()],
                    ssh_runner=fake.ssh_runner,
                    sbatch_runner=fake.sbatch_runner,
                    stdout=out,
                    stderr=err,
                )
                self.assertEqual(code, 0, err.getvalue())
                self.assertEqual(err.getvalue(), "")
                self.assertIn(
                    f"[protocol] {SYNTHETIC_PATHS['pinned_script']}  missing "
                    "(required b1)  deferred to record time",
                    out.getvalue(),
                )
                self.assertIn("[would submit] ", out.getvalue())
                self.assertEqual(len(fake.pinned_script_calls), 1)
                self.assertEqual(fake.pinned_script_calls[0][:4], ["ssh", "-o", "BatchMode=yes", "evo2"])
                self.assertEqual(fake.sbatch_calls, [])
        fake = FakeCluster(pinned_script_content="#!/usr/bin/env bash\nset -euo pipefail\n")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(
            submit,
            "build_sbatch_argv",
            side_effect=AssertionError("build_sbatch_argv must not be called on protocol failure"),
        ):
            code = submit.main(
                ["--submit", *base_cli_args()],
                ssh_runner=fake.ssh_runner,
                sbatch_runner=fake.sbatch_runner,
                stdout=out,
                stderr=err,
            )
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), expected_err)
        self.assertEqual(fake.link_preflight_calls, [])
        self.assertEqual(fake.sbatch_calls, [])

    def test_boundary_protocol_stale_b0_fixture_does_not_fail_dry_run(self):
        # Regression: a stale target pinned.sh (b0) is the pre-record state; the dry run
        # must still resolve, check the link and print the sbatch line without submitting.
        fake = FakeCluster(pinned_script_content="#!/usr/bin/env bash\n# boundary-protocol: b0\n")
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
        self.assertIn(
            f"[protocol] {SYNTHETIC_PATHS['pinned_script']}  b0 (required b1)  deferred to record time",
            out.getvalue(),
        )
        self.assertIn("sbatch --time=00:30:00", out.getvalue())
        self.assertEqual(fake.sbatch_calls, [])
        self.assertEqual(len(fake.link_preflight_calls), 1)

        # The explicit --submit gate still fails closed on the stale protocol.
        expected_err = (
            f"ERROR: {SYNTHETIC_PATHS['pinned_script']}: requires boundary protocol b1; "
            "update this script in its owning repository before measuring "
            f"(found b0, required b1; checkout {SYNTHETIC_PATHS['workdir']})\n"
        )
        fake = FakeCluster(pinned_script_content="#!/usr/bin/env bash\n# boundary-protocol: b0\n")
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
        self.assertEqual(err.getvalue(), expected_err)
        self.assertEqual(fake.link_preflight_calls, [])
        self.assertEqual(fake.sbatch_calls, [])

    def test_boundary_protocol_missing_file_fails_before_sbatch_argv(self):
        for mode_args in (["--dry-run"], ["--submit"]):
            with self.subTest(mode=mode_args):
                fake = FakeCluster(
                    pinned_script_rc=1,
                    pinned_script_stderr=f"cat: {SYNTHETIC_PATHS['pinned_script']}: No such file or directory\n",
                )
                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(
                    submit,
                    "build_sbatch_argv",
                    side_effect=AssertionError("build_sbatch_argv must not be called on missing pinned.sh"),
                ):
                    code = submit.main(
                        [*mode_args, *base_cli_args()],
                        ssh_runner=fake.ssh_runner,
                        sbatch_runner=fake.sbatch_runner,
                        stdout=out,
                        stderr=err,
                    )
                self.assertEqual(code, 1)
                self.assertEqual(out.getvalue(), "")
                self.assertIn(
                    f"{SYNTHETIC_PATHS['pinned_script']}: requires boundary protocol b1; "
                    "update this script in its owning repository before measuring",
                    err.getvalue(),
                )
                self.assertIn(f"found missing, required b1; checkout {SYNTHETIC_PATHS['workdir']}", err.getvalue())
                self.assertIn("No such file or directory", err.getvalue())
                self.assertEqual(fake.link_preflight_calls, [])
                self.assertEqual(fake.sbatch_calls, [])

    def test_boundary_protocol_b1_passes_in_plain_dry_run_and_submit(self):
        for mode_args, expect_submit in (([], False), (["--dry-run"], False), (["--submit"], True)):
            with self.subTest(mode=mode_args):
                fake = FakeCluster(pinned_script_content="#!/usr/bin/env bash\n# boundary-protocol: b1\n")
                out, err = io.StringIO(), io.StringIO()
                code = submit.main(
                    [*mode_args, *base_cli_args()],
                    ssh_runner=fake.ssh_runner,
                    sbatch_runner=fake.sbatch_runner,
                    stdout=out,
                    stderr=err,
                )
                self.assertEqual(code, 0, err.getvalue())
                self.assertEqual(err.getvalue(), "")
                self.assertIn(
                    f"[protocol] {SYNTHETIC_PATHS['pinned_script']}  b1 (required b1)  ok",
                    out.getvalue(),
                )
                self.assertEqual(len(fake.pinned_script_calls), 1)
                self.assertEqual(len(fake.sbatch_calls), 1 if expect_submit else 0)

    def test_boundary_protocol_ssh_transport_error_reported_distinctly(self):
        fake = FakeCluster(
            pinned_script_rc=255,
            pinned_script_stderr="ssh: connect to host evo2: Connection refused",
        )
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(
            submit,
            "build_sbatch_argv",
            side_effect=AssertionError("build_sbatch_argv must not be called on ssh error"),
        ):
            code = submit.main(
                ["--dry-run", *base_cli_args()],
                ssh_runner=fake.ssh_runner,
                sbatch_runner=fake.sbatch_runner,
                stdout=out,
                stderr=err,
            )
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("ssh verification failed on evo2", err.getvalue())
        self.assertIn(SYNTHETIC_PATHS["pinned_script"], err.getvalue())
        self.assertIn(SYNTHETIC_PATHS["workdir"], err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_boundary_protocol_parser_and_toolkit_header(self):
        self.assertEqual(submit.toolkit_boundary_protocol(), ("b1", 1))
        self.assertEqual(submit.parse_boundary_protocol("#!/usr/bin/env bash\n# boundary-protocol: b1\n"), ("b1", 1))
        self.assertEqual(submit.parse_boundary_protocol("#!/usr/bin/env bash\r\n# boundary-protocol: b0\r\n"), ("b0", 0))
        self.assertEqual(submit.parse_boundary_protocol("#!/usr/bin/env bash\n# boundary-protocol: b2\n"), ("b2", 2))
        self.assertIsNone(submit.parse_boundary_protocol("#!/usr/bin/env bash\n"))
        self.assertIsNone(submit.parse_boundary_protocol("# note: requires # boundary-protocol: b1\n"))
        self.assertIsNone(submit.parse_boundary_protocol("# boundary-protocol: v1\n"))
        self.assertEqual(submit.parse_boundary_protocol(
            "#!/bin/sh\n  # comment\n\n# boundary-protocol: b1\n"
        ), ("b1", 1))
        for text in (
            "#!/bin/sh\necho body\n# boundary-protocol: b1\n",
            "#!/bin/sh\ncat <<'EOF'\n# boundary-protocol: b1\nEOF\n",
            "# boundary-protocol: b1 \n",
            "# boundary-protocol: b1\t\n",
            "# boundary-protocol: b1\v\n",
            "# boundary-protocol: b1\f\n",
            "# boundary-protocol: b01\n",
            "# boundary-protocol: b1٢\n",
        ):
            with self.subTest(text=text):
                self.assertIsNone(submit.parse_boundary_protocol(text))

    def test_unresolved_checkout_fails_before_sbatch_in_all_modes(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-unset-"))
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "benchmarks" / "scripts").mkdir(parents=True)
        (tmp / "benchmarks" / "scripts" / "pinned.sh").write_text(
            "#!/bin/sh\n# boundary-protocol: b1\n"
        )
        (tmp / "job.sbatch").write_text("#!/bin/sh\n")
        descriptor = tmp / "benchmarks" / "campaign.yaml"
        clean_env = dict(os.environ)
        clean_env.pop("UNSET_VAR", None)
        clean_env.pop("CAMPAIGN_DESCRIPTOR", None)
        for mode in ([], ["--dry-run"], ["--submit"]):
            for checkout in ("extern", "descriptor", "workdir", "missing-descriptor"):
                with self.subTest(mode=mode, checkout=checkout):
                    descriptor.write_text(yaml.safe_dump({"measured": {
                        "extern_dir": "$UNSET_VAR/measured-rs"
                    }} if checkout == "extern" else {}))
                    target_env = dict(clean_env)
                    workdir = str(tmp)
                    expected = "$UNSET_VAR/measured-rs"
                    if checkout == "descriptor":
                        expected = "$UNSET_VAR/campaign.yaml"
                        target_env["CAMPAIGN_DESCRIPTOR"] = expected
                    elif checkout == "workdir":
                        workdir = expected = "$UNSET_VAR/camp"
                    elif checkout == "missing-descriptor":
                        expected = str(tmp / "missing.yaml")
                        target_env["CAMPAIGN_DESCRIPTOR"] = expected
                    out, err = io.StringIO(), io.StringIO()
                    with mock.patch.dict(os.environ, target_env, clear=True), mock.patch.object(
                        submit, "build_sbatch_argv"
                    ) as build:
                        code = submit.main(
                            ["--local", "--class", "A", "--workdir", workdir, "--python", sys.executable,
                             "--no-mkl", "--script", str(tmp / "job.sbatch"), *mode],
                            stdout=out, stderr=err,
                        )
                    self.assertNotEqual(code, 0)
                    self.assertEqual(out.getvalue(), "")
                    self.assertIn(expected, err.getvalue())
                    self.assertIn("does not exist" if checkout == "missing-descriptor"
                                  else "unset target environment variable", err.getvalue())
                    build.assert_not_called()

    def test_remote_probe_resolves_protocol_checkout_from_campaign_descriptor(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-proto-"))
        self.addCleanup(shutil.rmtree, tmp)
        workdir = tmp / "camp"
        (workdir / "benchmarks").mkdir(parents=True)
        (workdir / "job.sbatch").write_text("#!/bin/sh\n")

        def run_probe():
            req = {
                "workdir": str(workdir),
                "workdir_source": f"--workdir {str(workdir)!r}",
                "toolkit_root": None,
                "python": sys.executable,
                "mkl_root": None,
                "mkl_glob": "/nonexistent/*",
                "check_mkl": False,
                "binary": None,
                "ld_library_path": [],
                "inherit_ld_library_path": False,
                "profile": None,
                "record_dir": None,
                "link_preflight_config": None,
                "arms": [],
                "vendor": None,
                "env": [],
                "script": "job.sbatch",
            }
            req_b64 = base64.b64encode(json.dumps(req).encode("utf-8")).decode("ascii")
            proc = subprocess.run(
                [sys.executable, "-c", submit._REMOTE_RESOLVE_SCRIPT, req_b64],
                cwd=str(tmp),
                text=True,
                capture_output=True,
                check=True,
            )
            return json.loads(proc.stdout)

        # 1. No campaign.yaml -> protocol lives in workdir.
        data = run_probe()
        self.assertEqual(data["protocol_checkout"], str(workdir))
        self.assertEqual(data["pinned_script"], str(workdir / "benchmarks" / "scripts" / "pinned.sh"))

        # 2. protocol: campaign -> protocol lives in workdir even when extern_dir is declared.
        (workdir / "benchmarks" / "campaign.yaml").write_text(
            yaml.safe_dump({"measured": {"protocol": "campaign", "extern_dir": "extern/measured-rs"}}),
            encoding="utf-8",
        )
        data = run_probe()
        self.assertEqual(data["protocol_checkout"], str(workdir))
        self.assertEqual(data["pinned_script"], str(workdir / "benchmarks" / "scripts" / "pinned.sh"))

        # 3. protocol: measured (default) -> protocol lives in extern_dir checkout.
        (workdir / "benchmarks" / "campaign.yaml").write_text(
            yaml.safe_dump({"measured": {"extern_dir": "extern/measured-rs"}}),
            encoding="utf-8",
        )
        data = run_probe()
        self.assertEqual(data["protocol_checkout"], str(workdir / "extern" / "measured-rs"))
        self.assertEqual(
            data["pinned_script"],
            str(workdir / "extern" / "measured-rs" / "benchmarks" / "scripts" / "pinned.sh"),
        )


class BinaryDependencyProbeTest(unittest.TestCase):
    """`--version` is the probe; a binary without that flag falls back to `info`."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="submit-dep-probe-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        ldd = self.tmp / "ldd"
        ldd.write_text("#!/bin/sh\necho 'libc.so.6 => /lib/libc.so.6'\n")
        ldd.chmod(0o755)
        self._path = mock.patch.dict(os.environ, {"PATH": f"{self.tmp}:{os.environ['PATH']}"})
        self._path.start()
        self.addCleanup(self._path.stop)

    def _binary(self, name, body):
        path = self.tmp / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
        return path

    def _verify(self, binary):
        resolved = {
            "entries": [
                submit.ResolvedPath("binary", str(binary), "--binary"),
                submit.ResolvedPath("python", sys.executable, "--python"),
            ],
            "workdir": None,
        }
        submit.verify_binary_dependencies(submit.JobSpec(), resolved, ssh_runner=submit.default_runner)

    def test_unsupported_version_flag_falls_back_to_info(self):
        binary = self._binary(
            "fbench",
            "case \"$1\" in\n"
            "  info) exit 0;;\n"
            "  --version) echo 'error: unrecognized argument --version' >&2; "
            "echo 'usage: fbench info|verify|run' >&2; exit 2;;\n"
            "esac\nexit 2",
        )
        self._verify(binary)

    def test_supported_version_failing_nonzero_still_fails(self):
        binary = self._binary(
            "bench",
            "case \"$1\" in\n"
            "  info) exit 0;;\n"
            "  --version) echo 'error: invalid state' >&2; exit 3;;\n"
            "esac\nexit 1",
        )
        with self.assertRaisesRegex(submit.SubmitError, "version check failed"):
            self._verify(binary)

    def test_exit_2_without_unsupported_flag_marker_still_fails(self):
        binary = self._binary(
            "bench",
            "case \"$1\" in\n"
            "  info) exit 0;;\n"
            "  --version) echo 'internal error' >&2; exit 2;;\n"
            "esac\nexit 1",
        )
        with self.assertRaisesRegex(submit.SubmitError, "internal error"):
            self._verify(binary)

    def test_missing_binary_still_fails(self):
        with self.assertRaisesRegex(submit.SubmitError, "version check failed"):
            self._verify(self.tmp / "missing-bench")


class SubmitClassTest(unittest.TestCase):
    """Class-based submission rules (#237)."""

    def _without(self, args, *flags):
        out = list(args)
        for flag in flags:
            if flag in out:
                i = out.index(flag)
                del out[i:i + 2]
        return out

    def test_missing_class_is_refused_with_the_table_and_no_remote_call(self):
        fake = FakeCluster()
        args = self._without(base_cli_args(), "--class")
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(["--dry-run", *args], ssh_runner=fake.ssh_runner,
                           sbatch_runner=fake.sbatch_runner, stdout=out, stderr=err)
        self.assertEqual(code, 2)
        self.assertIn("--class A|B|C is required", err.getvalue())
        for line in ("blocks a merge or a release", "decides what is built next",
                     "everything else", "--nice=<10000 + 100 * minutes",
                     "--nice=<30000 + 100 * minutes> --begin=22:00"):
            self.assertIn(line, err.getvalue())
        self.assertEqual(fake.ssh_calls, [])
        self.assertEqual(fake.sbatch_calls, [])

    def test_class_sets_nice_job_name_and_class_in_the_run_record(self):
        cases = (
            ("A", "13000", False),
            ("B", "23000", False),
            ("C", "33000", True),
        )
        for cls, nice, has_begin in cases:
            with self.subTest(cls=cls):
                fake = FakeCluster()
                args = self._without(base_cli_args(), "--class")
                args += ["--class", cls]
                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(submit, "_local_now",
                                       return_value=datetime.datetime(2026, 12, 31, 12, 0, 0)):
                    code = submit.main(["--dry-run", "--json", *args], ssh_runner=fake.ssh_runner,
                                       sbatch_runner=fake.sbatch_runner, stdout=out, stderr=err)
                self.assertEqual(code, 0, err.getvalue())
                result = json.loads(out.getvalue())
                argv = result["sbatch_argv"]
                self.assertIn(f"--nice={nice}", argv)
                self.assertIn(f"--job-name={cls}-gemm-152", argv)
                self.assertEqual(any(arg.startswith("--begin=") for arg in argv), has_begin)
                if has_begin:
                    self.assertIn("--begin=22:00", argv)
                self.assertEqual(result["job_class"], cls)
                self.assertIn(f"CAMPAIGN_JOB_CLASS={cls}", result["sbatch_exec_argv"])
                self.assertEqual(fake.sbatch_calls, [])

    def test_class_c_has_no_begin_inside_the_2200_to_0800_window(self):
        for hour, minute, expected in ((22, 0, False), (23, 30, False), (7, 59, False),
                                       (8, 0, True), (21, 59, True)):
            with self.subTest(hour=hour, minute=minute):
                spec = submit.JobSpec(
                    job_name="x", time="00:10:00", script="job.sbatch", job_class="C",
                    sbatch_args=(),
                )
                argv = submit.build_sbatch_argv(
                    spec, {"entries": [], "workdir": "/w"},
                    now=datetime.datetime(2026, 12, 31, hour, minute, 0),
                )
                self.assertIn("--nice=31000", argv)
                self.assertEqual("--begin=22:00" in argv, expected)
                self.assertIn("--job-name=C-x", argv)

    def test_profile_slurm_settings_override_class_bases_and_c_window(self):
        payload = make_resolve_payload()
        payload["profile_data"] = {
            "name": "evo2-zen5-16c",
            "slurm": {
                "class_bases": {"A": 12000, "B": 22000, "C": 32000},
                "c_begin": "21:30",
                "c_end": "07:00",
            },
        }
        fake = FakeCluster(resolve_payload=payload)
        args = self._without(base_cli_args(), "--class") + ["--class", "C"]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(submit, "_local_now",
                               return_value=datetime.datetime(2026, 12, 31, 12, 0, 0)):
            code = submit.main(["--dry-run", *args], ssh_runner=fake.ssh_runner,
                               sbatch_runner=fake.sbatch_runner, stdout=out, stderr=err)
        self.assertEqual(code, 0, err.getvalue())
        line = next(row for row in out.getvalue().splitlines() if row.startswith("[would submit] "))
        self.assertIn("--nice=35000", line)
        self.assertIn("--begin=21:30", line)

    def test_caller_nice_below_10000_and_comment_first_are_refused(self):
        for option, needle in (
            ("--sbatch-arg=--nice=9999", "--nice"),
            ("--sbatch-arg=--nice", "--nice"),
            ("--sbatch-arg=--comment=first", "--comment=first"),
        ):
            with self.subTest(option=option):
                fake = FakeCluster()
                args = base_cli_args(option)
                if option == "--sbatch-arg=--nice":
                    args = base_cli_args("--sbatch-arg=--nice", "--sbatch-arg=9999")
                err = io.StringIO()
                code = submit.main(["--dry-run", *args], ssh_runner=fake.ssh_runner,
                                   sbatch_runner=fake.sbatch_runner, stderr=err)
                self.assertEqual(code, 2, err.getvalue())
                self.assertIn(needle, err.getvalue())
                self.assertEqual(fake.ssh_calls, [])
                self.assertEqual(fake.sbatch_calls, [])

        # A caller nice at or above 10000 is not refused by this rule.
        fake = FakeCluster()
        code = submit.main(["--dry-run", *base_cli_args("--sbatch-arg=--nice=10000")],
                           ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                           stdout=io.StringIO(), stderr=io.StringIO())
        self.assertEqual(code, 0)

    def test_script_sbatch_directives_nice_below_10000_and_comment_first_are_refused(self):
        for directive, needle in (
            ("#SBATCH --nice=500", "--nice"),
            ("#SBATCH --comment=first", "--comment=first"),
            ("#SBATCH --comment first", "--comment=first"),
        ):
            with self.subTest(directive=directive):
                fake = FakeCluster(script_content=f"#!/usr/bin/env bash\n{directive}\n")
                err = io.StringIO()
                code = submit.main(["--dry-run", *base_cli_args()], ssh_runner=fake.ssh_runner,
                                   sbatch_runner=fake.sbatch_runner, stderr=err)
                self.assertEqual(code, 2, err.getvalue())
                self.assertIn("line 2", err.getvalue())
                self.assertIn(needle, err.getvalue())
                self.assertEqual(fake.sbatch_calls, [])

    def test_after_foreign_allows_an_afterok_dependency_on_that_job(self):
        args = self._without(base_cli_args(), "--after-foreign", "--reason")
        i = args.index("--dependency")
        args[i + 1] = "afterok:141"
        err = io.StringIO()
        code = submit.main(["--dry-run", *args], ssh_runner=FakeCluster().ssh_runner,
                           sbatch_runner=FakeCluster().sbatch_runner, stderr=err)
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("use --chain for afterok/afterany", err.getvalue())

        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(["--dry-run", *args, "--after-foreign", "141",
                            "--reason", "depends on the foreign chain's last job"],
                           ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                           stdout=out, stderr=err)
        self.assertEqual(code, 0, err.getvalue())
        line = next(row for row in out.getvalue().splitlines() if row.startswith("[would submit] "))
        self.assertIn("--dependency=afterok:141", line)
        self.assertIn("--kill-on-invalid-dep=yes", line)
        self.assertIn("[foreign] after 141: depends on the foreign chain's last job", out.getvalue())

    def test_dependency_on_a_foreign_job_is_refused_unless_after_foreign_with_reason(self):
        args = self._without(base_cli_args(), "--after-foreign", "--reason")
        fake = FakeCluster()
        err = io.StringIO()
        code = submit.main(["--dry-run", *args], ssh_runner=fake.ssh_runner,
                           sbatch_runner=fake.sbatch_runner, stderr=err)
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("does not belong to the same chain", err.getvalue())
        self.assertIn("--after-foreign 141 --reason", err.getvalue())
        self.assertEqual(fake.ssh_calls, [])
        self.assertEqual(fake.sbatch_calls, [])

        # --after-foreign without a written reason is refused.
        fake = FakeCluster()
        err = io.StringIO()
        code = submit.main(["--dry-run", *args, "--after-foreign", "141"], ssh_runner=fake.ssh_runner,
                           sbatch_runner=fake.sbatch_runner, stderr=err)
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("requires a written --reason", err.getvalue())

        # Allowed with a written reason, which is written into the report, result and job env.
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(["--dry-run", "--json", *args,
                            "--after-foreign", "141", "--reason", "the chain from another campaign"],
                           ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                           stdout=out, stderr=err)
        self.assertEqual(code, 0, err.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result["foreign_dependencies"],
                         [{"job": "141", "reason": "the chain from another campaign"}])
        self.assertIn("[foreign] after 141: the chain from another campaign", result["text"])
        self.assertTrue(any(arg.startswith("CAMPAIGN_AFTER_FOREIGN=")
                            for arg in result["sbatch_exec_argv"]))


    def test_job_spec_without_class_is_refused_and_config_class_is_accepted(self):
        spec = submit.JobSpec(job_name="x", time="00:10:00", script="job.sbatch")
        with self.assertRaisesRegex(submit.SubmitError, "--class A\\|B\\|C is required"):
            submit.build_sbatch_argv(spec, {"entries": [], "workdir": "/w"})

        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "submit.yaml"
        cfg.write_text("class: B\n")
        args = submit.build_parser().parse_args(
            ["--config", str(cfg), "--local", "--wrap", "true", "--no-mkl"])
        self.assertEqual(submit.spec_from_args(args).job_class, "B")

    def test_restricted_option_abbreviations_two_token_nice_and_reserved_args(self):
        cases = (
            (("--sbatch-arg=--nic=0",), "--nice"),
            (("--sbatch-arg=--ni=0",), "--nice"),
            (("--sbatch-arg=--comm=first",), "--comment=first"),
            (("--sbatch-arg=--nice", "--sbatch-arg=20000"), "two-token --nice"),
            (("--sbatch-arg=--job-name=x",), "--job-name"),
            (("--sbatch-arg=--job-name", "--sbatch-arg=x"), "--job-name"),
            (("--sbatch-arg=--time=00:10:00",), "--time"),
            (("--sbatch-arg=--time", "--sbatch-arg=00:10:00"), "--time"),
            (("--sbatch-arg=--ti=00:10:00",), "--time"),
            (("--sbatch-arg=-Jx",), "--job-name"),
            (("--sbatch-arg=-t00:10:00",), "--time"),
        )
        for options, needle in cases:
            with self.subTest(options=options):
                fake = FakeCluster()
                err = io.StringIO()
                code = submit.main(["--dry-run", *base_cli_args(*options)],
                                   ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                                   stderr=err)
                self.assertEqual(code, 2, err.getvalue())
                self.assertIn(needle, err.getvalue())
                self.assertEqual(fake.ssh_calls, [])
                self.assertEqual(fake.sbatch_calls, [])

    def test_reserved_sbatch_arg_check_ignores_short_option_values(self):
        for option in ("--sbatch-arg=-D/tmp/work", "--sbatch-arg=-oout.txt",
                       "--sbatch-arg=-vQ", "--sbatch-arg=--time-min=00:05:00"):
            with self.subTest(option=option):
                fake = FakeCluster()
                err = io.StringIO()
                code = submit.main(["--dry-run", *base_cli_args(option)],
                                   ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                                   stdout=io.StringIO(), stderr=err)
                self.assertEqual(code, 0, err.getvalue())

    def test_wrap_payload_sbatch_directives_are_checked(self):
        args = self._without(base_cli_args(), "--script")
        for payload, needle in (
            ("#SBATCH --comment=first\necho hi", "--comment=first"),
            ("#SBATCH --comm=first\necho hi", "--comment=first"),
            ("#SBATCH --nice=500\necho hi", "--nice"),
            ("#SBATCH --nice 20000\necho hi", "--nice"),
            ("#SBATCH --dependency=afterany:141\necho hi", "use --chain"),
        ):
            with self.subTest(payload=payload):
                fake = FakeCluster()
                err = io.StringIO()
                code = submit.main(
                    ["--dry-run", *args, "--wrap", payload],
                    ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
                    stdout=io.StringIO(), stderr=err)
                self.assertEqual(code, 2, err.getvalue())
                self.assertIn("--wrap payload line 1", err.getvalue())
                self.assertIn(needle, err.getvalue())
                self.assertEqual(fake.sbatch_calls, [])

    def test_profile_path_slurm_settings_are_used_and_bad_profile_fails(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        workdir = tmp / "work"
        (workdir / "bin").mkdir(parents=True)
        (workdir / "bin" / "bench").write_text("")
        (workdir / "job.sbatch").write_text("#!/bin/sh\n")
        profile_file = workdir / "myhost.yaml"
        profile_file.write_text(yaml.safe_dump({
            "name": "myhost",
            "slurm": {"class_bases": {"A": 12000}},
        }))
        spec = submit.JobSpec(
            host=None, workdir=str(workdir), python=sys.executable, check_mkl=False,
            binary="bin/bench", profile=str(profile_file), time="00:10:00",
            script="job.sbatch", job_class="A",
        )

        def local_runner(cmd):
            proc = subprocess.run(cmd, text=True, capture_output=True)
            return submit.CommandResult(returncode=proc.returncode,
                                        stdout=proc.stdout, stderr=proc.stderr)

        resolved = submit.resolve_target_paths(spec, ssh_runner=local_runner)
        self.assertEqual(resolved["profile_data"]["slurm"]["class_bases"]["A"], 12000)
        argv = submit.build_sbatch_argv(
            spec, resolved, now=datetime.datetime(2026, 12, 31, 12, 0, 0))
        self.assertIn("--nice=13000", argv)

        profile_file.write_text("slurm: [unclosed\n")
        with self.assertRaises(submit.SubmitError) as caught:
            submit.resolve_target_paths(spec, ssh_runner=local_runner)
        self.assertEqual(caught.exception.exit_code, 1)
        self.assertIn("failed to parse YAML profile", caught.exception.message)

        profile_file.write_text(yaml.safe_dump({"name": "myhost"}))
        (workdir / "benchmarks").mkdir()
        (workdir / "benchmarks" / "profiles.yaml").write_text("overrides: [bad\n")
        with self.assertRaises(submit.SubmitError) as caught2:
            submit.resolve_target_paths(spec, ssh_runner=local_runner)
        self.assertEqual(caught2.exception.exit_code, 1)
        self.assertIn("failed to parse YAML profile", caught2.exception.message)

    def test_slurm_dependency_suffix_and_or_syntax_are_parsed(self):
        args = self._without(base_cli_args(), "--dependency", "--after-foreign", "--reason")
        fake = FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--dry-run", "--json", *args, "--dependency", "after:141+5",
             "--after-foreign", "141", "--reason", "foreign"],
            ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
            stdout=out, stderr=err)
        self.assertEqual(code, 0, err.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result["foreign_dependencies"], [{"job": "141", "reason": "foreign"}])
        self.assertIn("--dependency=after:141+5", result["sbatch_argv"])

        fake2 = FakeCluster()
        out2, err2 = io.StringIO(), io.StringIO()
        code2 = submit.main(
            ["--dry-run", "--json", *args, "--dependency", "afterok:1?afterok:2",
             "--after-foreign", "1", "--after-foreign", "2", "--reason", "foreign"],
            ssh_runner=fake2.ssh_runner, sbatch_runner=fake2.sbatch_runner,
            stdout=out2, stderr=err2)
        self.assertEqual(code2, 0, err2.getvalue())
        result2 = json.loads(out2.getvalue())
        self.assertEqual([item["job"] for item in result2["foreign_dependencies"]], ["1", "2"])

    def test_after_foreign_matching_no_dependency_is_refused(self):
        args = self._without(base_cli_args(), "--dependency", "--after-foreign", "--reason")
        fake = FakeCluster()
        err = io.StringIO()
        code = submit.main(
            ["--dry-run", *args, "--after-foreign", "99", "--reason", "foreign"],
            ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner, stderr=err)
        self.assertEqual(code, 2, err.getvalue())
        self.assertIn("matches no dependency", err.getvalue())
        self.assertEqual(fake.ssh_calls, [])

        fake2 = FakeCluster()
        err2 = io.StringIO()
        code2 = submit.main(
            ["--dry-run", *args, "--dependency", "after:141",
             "--after-foreign", "99", "--reason", "foreign"],
            ssh_runner=fake2.ssh_runner, sbatch_runner=fake2.sbatch_runner, stderr=err2)
        self.assertEqual(code2, 2, err2.getvalue())
        self.assertIn("matches no dependency", err2.getvalue())
        self.assertEqual(fake2.ssh_calls, [])


if __name__ == "__main__":
    unittest.main()
