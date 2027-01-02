"""The bench host table: default evo2 identity, a second host, and host checks."""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shlex
import shutil
import tempfile
import unittest
from unittest import mock

import yaml

from campaign_toolkit import compare_runs, hosts, new_host_smoke, submit
from tests import test_submit


def _second_host():
    return hosts.Host(
        name="evo3",
        ssh_route="evo3",
        ssh_route_env="EVO3_SSH",
        hostname="EVO-X3",
        hardware_profile="evo2-zen5-16c-smt-off",
        work_root="$HOME/bench-work",
        notes="made-up second host for tests",
    )


def _without(args, flag):
    out = list(args)
    idx = out.index(flag)
    del out[idx:idx + 2]
    return out


def _run_submit(args, *, env=None, fake=None):
    fake = fake or test_submit.FakeCluster()
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.dict(os.environ, env or {}, clear=False):
        code = submit.main(["--dry-run", *args], ssh_runner=fake.ssh_runner,
                           sbatch_runner=fake.sbatch_runner, stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue(), fake


def _resolve_request(cmd):
    script = shlex.split(cmd[-1])[-1]
    token = script.split()[-1]
    import base64
    return json.loads(base64.b64decode(token).decode("utf-8"))


class HostTableTest(unittest.TestCase):
    def test_evo2_is_the_default_entry_and_has_no_network_address(self):
        self.assertEqual(hosts.DEFAULT_HOST, "evo2")
        host = hosts.default_host()
        self.assertEqual(host.name, "evo2")
        self.assertEqual(host.hostname, "EVO-X2")
        self.assertEqual(host.hardware_profile, "evo2-zen5-16c-smt-off")
        self.assertEqual(host.work_root, "$HOME/work")
        self.assertEqual(hosts.ssh_route(host, env={}), "evo2")
        self.assertEqual(hosts.ssh_route(host, env={"EVO2_SSH": "evo2_vpn"}), "evo2_vpn")
        self.assertNotRegex(host.ssh_route, r"\d+\.\d+\.\d+\.\d+")

    def test_hostname_check_and_cli(self):
        host = _second_host()
        hosts.check_hostname(host, "EVO-X3")
        with self.assertRaises(hosts.HostError) as ctx:
            hosts.check_hostname(host, "EVO-X2")
        self.assertIn("expected 'EVO-X3'", str(ctx.exception))
        self.assertIn("observed 'EVO-X2'", str(ctx.exception))
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(hosts.HOSTS, {"evo3": host}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(hosts.main(["--host", "evo3", "work_root"]), 0)
            self.assertEqual(out.getvalue().strip(), "$HOME/bench-work")
            self.assertEqual(hosts.main(["--host", "evo3", "--check-hostname", "EVO-X3"]), 0)
            self.assertEqual(hosts.main(["--host", "evo3", "--check-hostname", "EVO-X2"]), 2)
        self.assertIn("hostname mismatch", err.getvalue())


class DefaultEvo2IdentityTest(unittest.TestCase):
    def test_default_commands_and_generated_text_match_the_evo2_baseline(self):
        args = _without(test_submit.base_cli_args(), "--host")
        code_default, text_default, fake_default = _run_submit(args)
        self.assertEqual(code_default, 0, text_default)
        code_named, text_named, fake_named = _run_submit(test_submit.base_cli_args())
        self.assertEqual(code_named, 0, text_named)
        # The default host entry produces the same generated report and job line as --host evo2.
        self.assertEqual(text_default, text_named)
        self.assertEqual(fake_default.sbatch_calls, [])
        for ssh_cmd in fake_default.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2"])
        for ssh_cmd in fake_named.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2"])
        # The generated sbatch line is the pre-host-table text, character for character.
        would = next(line for line in text_default.splitlines() if line.startswith("[would submit] "))
        self.assertEqual(
            would,
            "[would submit] env PYTHONPATH=/target/work/campaign-toolkit "
            "MKLROOT=/target/opt/oneapi/mkl/2026.2 "
            "LD_LIBRARY_PATH=/target/opt/oneapi/mkl/2026.2/lib "
            "CARGO_BUILD_JOBS=4 CAMPAIGN_JOB_CLASS=A "
            "CAMPAIGN_AFTER_FOREIGN=W3siam9iIjogIjE0MSIsICJyZWFzb24iOiAiZml4dHVyZSBmb3JlaWduIGRlcGVuZGVuY3kifV0= "
            "sbatch --time=00:30:00 --kill-on-invalid-dep=yes --nice=13000 --job-name=A-gemm-152 "
            "--dependency=after:141 --chdir=/target/work/campaign-152 "
            "--export=ALL,PYTHONPATH=/target/work/campaign-toolkit,"
            "MKLROOT=/target/opt/oneapi/mkl/2026.2,"
            "LD_LIBRARY_PATH=/target/opt/oneapi/mkl/2026.2/lib,CARGO_BUILD_JOBS=4,"
            "CAMPAIGN_JOB_CLASS=A,"
            "CAMPAIGN_AFTER_FOREIGN=W3siam9iIjogIjE0MSIsICJyZWFzb24iOiAiZml4dHVyZSBmb3JlaWduIGRlcGVuZGVuY3kifV0= "
            "/target/work/campaign-152/measure-152.sbatch",
        )
        # The generated rehearsal job command is unchanged too.
        spec = submit.spec_from_args(submit.build_parser().parse_args(
            ["--class", "A", *args]))
        rehearsal_specs = submit._rehearsal_job_specs(
            spec, {"fixture-kernels": {"arms": ["mkl"], "arm_kinds": {"mkl": "vendor"},
                                       "threads": [1, 4]}})
        self.assertEqual(
            rehearsal_specs[0].wrap,
            "exec python3 -m campaign_toolkit.record_run evo2-zen5-16c fixture-kernels "
            "--vendor mkl --rehearse-only",
        )

    def test_evo2_ssh_environment_override_changes_only_the_route(self):
        code, text, fake = _run_submit(test_submit.base_cli_args(),
                                       env={"EVO2_SSH": "evo2_vpn"})
        self.assertEqual(code, 0, text)
        self.assertTrue(fake.ssh_calls)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2_vpn"])
        self.assertIn("[ssh evo2_vpn] existence", text)


class SecondHostTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(hosts.HOSTS, {"evo3": _second_host()}))

    def test_submission_uses_the_second_host_route_profile_and_work_folder(self):
        args = test_submit.base_cli_args()
        args = _without(args, "--host")
        args = _without(args, "--profile")
        args = [*args, "--host", "evo3"]
        code, text, fake = _run_submit(args)
        self.assertEqual(code, 0, text)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3"])
        self.assertIn("[ssh evo3] existence", text)
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertEqual(spec.host_name, "evo3")
        self.assertEqual(spec.profile, "evo2-zen5-16c-smt-off")

        seen = {}

        def fake_ssh(cmd):
            req = _resolve_request(cmd)
            seen.update(req)
            return submit.CommandResult(
                0, json.dumps({"workdir": req["workdir"], "resolved": [], "errors": []}) + "\n", "")

        resolved = submit.resolve_target_paths(spec, ssh_runner=fake_ssh)
        self.assertEqual(seen["workdir"], "$HOME/bench-work/campaign-152")
        self.assertEqual(seen["workdir_source"], "--campaign 'campaign-152' (~/bench-work/campaign-152)")
        self.assertEqual(resolved["workdir"], "$HOME/bench-work/campaign-152")

    def test_second_host_ssh_environment_override(self):
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3"]
        code, text, fake = _run_submit(args, env={"EVO3_SSH": "evo3_vpn"})
        self.assertEqual(code, 0, text)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3_vpn"])
        self.assertIn("[ssh evo3_vpn] existence", text)

    def test_second_host_hostname_check_refuses_a_mismatched_target(self):
        payload = test_submit.make_rehearsal_payload(
            profile="evo2-zen5-16c", hostname="EVO-X3")
        payload["hostname"] = "EVO-X2"
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3"]
        code, text, _ = _run_submit(args, fake=test_submit.FakeCluster(rehearsal_payload=payload))
        self.assertEqual(code, 1, text)
        self.assertIn("hostname mismatch on 'evo3'", text)
        self.assertIn("expected 'EVO-X3'", text)
        self.assertIn("observed 'EVO-X2'", text)

        payload["hostname"] = "EVO-X3"
        code, text, _ = _run_submit(args, fake=test_submit.FakeCluster(rehearsal_payload=payload))
        self.assertEqual(code, 0, text)

    def test_rehearsal_record_from_another_host_is_refused_on_the_second_host(self):
        payload = test_submit.make_rehearsal_payload(
            profile="evo2-zen5-16c", hostname="EVO-X2")
        payload["hostname"] = "EVO-X3"
        payload["records"][0]["current"]["host"]["hostname"] = "EVO-X3"
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3"]
        code, text, _ = _run_submit(args, fake=test_submit.FakeCluster(rehearsal_payload=payload))
        self.assertEqual(code, 1, text)
        self.assertIn("host changed", text)
        self.assertIn("EVO-X2", text)
        self.assertIn("EVO-X3", text)
        self.assertNotIn("[would submit]", text)


class MixedHostComparisonTest(unittest.TestCase):
    def test_compare_runs_refuses_before_and_after_from_different_hosts(self):
        source = pathlib.Path(__file__).resolve().parent / "fixture"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "campaign"
            shutil.copytree(source, root)
            before = root / "data/results/fixture-cpu/fixture-kernels/20260101T000000Z"
            after = root / "data/results/fixture-cpu/fixture-kernels/20260102T000000Z"
            for run, hostname in ((before, "EVO-X2"), (after, "EVO-X3")):
                path = run / "run.yaml"
                manifest = yaml.safe_load(path.read_text())
                manifest["host"]["hostname"] = hostname
                path.write_text(yaml.safe_dump(manifest, sort_keys=False))
            with self.assertRaises(SystemExit) as ctx:
                compare_runs.main([str(before), str(after)], root=root)
            message = str(ctx.exception)
            self.assertIn("different hosts", message)
            self.assertIn("EVO-X2", message)
            self.assertIn("EVO-X3", message)
            # Same host still compares.
            manifest = yaml.safe_load((after / "run.yaml").read_text())
            manifest["host"]["hostname"] = "EVO-X2"
            (after / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = compare_runs.main([str(before), str(after)], root=root)
            self.assertEqual(rc, 0)
            self.assertIn("## Per cell", out.getvalue())


class NewHostSmokeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(hosts.HOSTS, {"evo3": _second_host()}))

    def _fake_runner(self, times):
        calls = []

        def runner(cmd):
            calls.append(cmd)
            route = cmd[3]
            if cmd[-1] == "hostname":
                return new_host_smoke.SmokeResult(0, "EVO-X2\n" if route == "evo2" else "EVO-X3\n")
            lines = []
            factor = times[route]
            for cell in new_host_smoke.DEFAULT_CELLS:
                for threads in new_host_smoke.DEFAULT_THREADS:
                    for launch in range(1, 3):
                        lines.append(f"{cell},{threads},{launch},{factor * threads:.3f}")
            return new_host_smoke.SmokeResult(0, "\n".join(lines) + "\n")
        return runner, calls

    def test_smoke_runs_both_hosts_and_prints_ratio_per_cell(self):
        runner, calls = self._fake_runner({"evo2": 10.0, "evo3": 20.0})
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = new_host_smoke.main(
                ["--host-a", "evo2", "--host-b", "evo3", "--launches", "2"], runner=runner)
        self.assertEqual(code, 0, err.getvalue())
        text = out.getvalue()
        self.assertIn("# new-host smoke: evo2 vs evo3", text)
        self.assertIn("| gemm | 1 | 10.000 | 20.000 | 2.000 |", text)
        self.assertIn("| qr | 16 | 160.000 | 320.000 | 2.000 |", text)
        self.assertIn("| small_ops | 8 | 80.000 | 160.000 | 2.000 |", text)
        self.assertEqual(len(calls), 4)
        self.assertEqual([c[-1] == "hostname" for c in calls], [True, True, False, False])
        self.assertEqual([c[3] for c in calls], ["evo2", "evo3", "evo2", "evo3"])

    def test_smoke_refuses_a_hostname_mismatch_before_running_cells(self):
        calls = []

        def runner(cmd):
            calls.append(cmd)
            if cmd[-1] == "hostname":
                return new_host_smoke.SmokeResult(0, "EVO-X2\n")
            raise AssertionError("cells must not run after a hostname mismatch")

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = new_host_smoke.main(
                ["--host-a", "evo2", "--host-b", "evo3"], runner=runner)
        self.assertEqual(code, 1)
        self.assertIn("hostname mismatch on 'evo3'", err.getvalue())
        self.assertEqual(len(calls), 2)

    def test_dry_run_contacts_no_host(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = new_host_smoke.main(["--host-a", "evo2", "--host-b", "evo3", "--dry-run"],
                                       runner=mock.Mock(side_effect=AssertionError))
        self.assertEqual(code, 0)
        self.assertIn("dry run: evo2 vs evo3", out.getvalue())
        self.assertIn("expect hostname EVO-X3", out.getvalue())

    def test_local_rehearsal_runs_the_cells(self):
        if shutil.which("cc") is None:
            self.skipTest("no C compiler for the local rehearsal")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = new_host_smoke.main(
                ["--rehearse", "--cells", "small_ops", "--threads", "1", "--launches", "1"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("| small_ops | 1 |", out.getvalue())


if __name__ == "__main__":
    unittest.main()
