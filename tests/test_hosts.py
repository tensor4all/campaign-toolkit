"""The bench host table: default evo2 identity, a second host, and host checks."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import yaml

from campaign_toolkit import compare_runs, hosts, new_host_smoke, submit, submit_chain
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


def _cluster_for(hostname="EVO-X2", **kwargs):
    return test_submit.FakeCluster(
        resolve_payload=test_submit.make_resolve_payload({"hostname": hostname}), **kwargs)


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
            self.assertEqual(hosts.main(["--host", "evo3", "--check-hostname", ""]), 2)
        self.assertIn("hostname mismatch", err.getvalue())
        self.assertIn("cannot determine the hostname", err.getvalue())

    def test_unknown_host_error_names_ssh_route(self):
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo2_vpn"]
        code, text, _ = _run_submit(args)
        self.assertEqual(code, 2, text)
        self.assertIn("unknown bench host 'evo2_vpn'", text)
        self.assertIn("--ssh-route", text)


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

    def test_no_profile_on_evo2_does_not_inject_the_host_hardware_profile(self):
        args = [*_without(test_submit.base_cli_args(), "--profile"),
                "--rehearsal-override", "no profile requested"]
        code, text, fake = _run_submit(args)
        self.assertEqual(code, 0, text)
        self.assertNotIn("evo2-zen5-16c-smt-off", text)
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertIsNone(spec.profile)
        resolve_calls = [cmd for cmd in fake.ssh_calls if "__ctk_py=" in " ".join(cmd)]
        self.assertTrue(resolve_calls)
        self.assertIsNone(_resolve_request(resolve_calls[0])["profile"])

    def test_evo2_ssh_environment_override_changes_only_the_route(self):
        code, text, fake = _run_submit(test_submit.base_cli_args(),
                                       env={"EVO2_SSH": "evo2_vpn"})
        self.assertEqual(code, 0, text)
        self.assertTrue(fake.ssh_calls)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo2_vpn"])
        self.assertIn("[ssh evo2_vpn] existence", text)

    def test_route_only_config_is_checked_against_the_host_table(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "submit.yaml"
        cfg.write_text(yaml.safe_dump({"ssh_route": "evo2"}))
        args = [*_without(test_submit.base_cli_args(), "--host"), "--config", str(cfg)]
        code, text, _ = _run_submit(args, fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 1, text)
        self.assertIn("hostname mismatch on 'evo2'", text)
        self.assertIn("expected 'EVO-X2'", text)
        self.assertIn("observed 'EVO-X3'", text)

    def test_route_only_ssh_route_is_checked_against_the_host_table(self):
        args = [*_without(test_submit.base_cli_args(), "--host"), "--ssh-route", "evo2"]
        code, text, _ = _run_submit(args, fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 1, text)
        self.assertIn("hostname mismatch on 'evo2'", text)


class SecondHostTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(hosts.HOSTS, {"evo3": _second_host()}))

    def test_submission_uses_the_second_host_route_work_folder_and_no_implicit_profile(self):
        args = test_submit.base_cli_args()
        args = _without(args, "--host")
        args = _without(args, "--profile")
        args = [*args, "--host", "evo3", "--rehearsal-override", "no profile requested"]
        code, text, fake = _run_submit(args, fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 0, text)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3"])
        self.assertIn("[ssh evo3] existence", text)
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertEqual(spec.host_name, "evo3")
        self.assertIsNone(spec.profile)

        seen = {}

        def fake_ssh(cmd):
            req = _resolve_request(cmd)
            seen.update(req)
            return submit.CommandResult(
                0, json.dumps({"hostname": "EVO-X3", "workdir": req["workdir"], "resolved": [], "errors": []}) + "\n", "")

        resolved = submit.resolve_target_paths(spec, ssh_runner=fake_ssh)
        self.assertEqual(seen["workdir"], "$HOME/bench-work/campaign-152")
        self.assertEqual(seen["workdir_source"], "--campaign 'campaign-152' (~/bench-work/campaign-152)")
        self.assertEqual(resolved["workdir"], "$HOME/bench-work/campaign-152")

    def test_second_host_ssh_environment_override(self):
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3"]
        code, text, fake = _run_submit(args, env={"EVO3_SSH": "evo3_vpn"},
                                       fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 0, text)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3_vpn"])
        self.assertIn("[ssh evo3_vpn] existence", text)

    def test_config_ssh_route_does_not_override_cli_host(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "submit.yaml"
        cfg.write_text(yaml.safe_dump({"ssh_route": "evo2"}))
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3", "--config", str(cfg)]
        code, text, fake = _run_submit(args, fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 0, text)
        self.assertTrue(fake.ssh_calls)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3"])
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertEqual(spec.host, "evo3")
        self.assertEqual(spec.host_name, "evo3")

    def test_config_host_survives_an_unmatched_config_ssh_route(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "submit.yaml"
        cfg.write_text(yaml.safe_dump({"host": "evo3", "ssh_route": "evo3_vpn"}))
        args = [*_without(test_submit.base_cli_args(), "--host"), "--config", str(cfg)]
        code, text, fake = _run_submit(args, env={"EVO3_SSH": ""}, fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 0, text)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3_vpn"])
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertEqual(spec.host, "evo3_vpn")
        self.assertEqual(spec.host_name, "evo3")
        seen = {}

        def fake_ssh(cmd):
            req = _resolve_request(cmd)
            seen.update(req)
            return submit.CommandResult(
                0, json.dumps({"hostname": "EVO-X3", "workdir": req["workdir"], "resolved": [],
                               "errors": []}) + "\n", "")

        with mock.patch.dict(os.environ, {"EVO3_SSH": ""}):
            submit.resolve_target_paths(spec, ssh_runner=fake_ssh)
        self.assertEqual(seen["workdir"], "$HOME/bench-work/campaign-152")
        code, text, _ = _run_submit(args, env={"EVO3_SSH": ""}, fake=_cluster_for("EVO-X2"))
        self.assertEqual(code, 1, text)
        self.assertIn("hostname mismatch on 'evo3'", text)

    def test_config_host_survives_an_unmatched_cli_ssh_route(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "submit.yaml"
        cfg.write_text(yaml.safe_dump({"host": "evo3"}))
        args = [*_without(test_submit.base_cli_args(), "--host"), "--ssh-route", "evo3_vpn",
                "--config", str(cfg)]
        code, text, fake = _run_submit(args, env={"EVO3_SSH": ""}, fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 0, text)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3_vpn"])
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertEqual(spec.host, "evo3_vpn")
        self.assertEqual(spec.host_name, "evo3")
        seen = {}

        def fake_ssh(cmd):
            req = _resolve_request(cmd)
            seen.update(req)
            return submit.CommandResult(
                0, json.dumps({"hostname": "EVO-X3", "workdir": req["workdir"], "resolved": [],
                               "errors": []}) + "\n", "")

        with mock.patch.dict(os.environ, {"EVO3_SSH": ""}):
            submit.resolve_target_paths(spec, ssh_runner=fake_ssh)
        self.assertEqual(seen["workdir"], "$HOME/bench-work/campaign-152")

    def test_cli_ssh_route_overrides_cli_host_and_config_route(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "submit.yaml"
        cfg.write_text(yaml.safe_dump({"ssh_route": "evo2"}))
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3",
                "--ssh-route", "evo3_vpn", "--config", str(cfg)]
        code, text, fake = _run_submit(args, fake=_cluster_for("EVO-X3"))
        self.assertEqual(code, 0, text)
        for ssh_cmd in fake.ssh_calls:
            self.assertEqual(ssh_cmd[:4], ["ssh", "-o", "BatchMode=yes", "evo3_vpn"])
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertEqual(spec.host, "evo3_vpn")
        self.assertEqual(spec.host_name, "evo3")

    def test_second_host_hostname_check_refuses_a_mismatched_target(self):
        payload = test_submit.make_rehearsal_payload(
            profile="evo2-zen5-16c", hostname="EVO-X3")
        payload["hostname"] = "EVO-X2"
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3"]
        code, text, _ = _run_submit(
            args, fake=_cluster_for("EVO-X2", rehearsal_payload=payload))
        self.assertEqual(code, 1, text)
        self.assertIn("hostname mismatch on 'evo3'", text)
        self.assertIn("expected 'EVO-X3'", text)
        self.assertIn("observed 'EVO-X2'", text)

        payload["hostname"] = "EVO-X3"
        code, text, _ = _run_submit(
            args, fake=_cluster_for("EVO-X3", rehearsal_payload=payload))
        self.assertEqual(code, 0, text)

    def test_rehearsal_record_from_another_host_is_refused_on_the_second_host(self):
        payload = test_submit.make_rehearsal_payload(
            profile="evo2-zen5-16c", hostname="EVO-X2")
        payload["hostname"] = "EVO-X3"
        payload["records"][0]["current"]["host"]["hostname"] = "EVO-X3"
        args = [*_without(test_submit.base_cli_args(), "--host"), "--host", "evo3"]
        code, text, _ = _run_submit(
            args, fake=_cluster_for("EVO-X3", rehearsal_payload=payload))
        self.assertEqual(code, 1, text)
        self.assertIn("host changed", text)
        self.assertIn("EVO-X2", text)
        self.assertIn("EVO-X3", text)
        self.assertNotIn("[would submit]", text)

    def test_preflight_checks_hostname_even_when_no_rehearsal_read_runs(self):
        spec = submit.JobSpec(
            campaign="campaign-152", host="evo3", host_name="evo3",
            rehearsal_job=True, wrap="true", job_class="A",
        )
        with mock.patch.object(submit, "resolve_target_paths", return_value={
                "hostname": "EVO-X2", "entries": [], "workdir": "/target/work/campaign-152"}), \
                mock.patch.object(submit, "verify_target_paths", return_value=[]), \
                mock.patch.object(submit, "verify_script_directives"), \
                mock.patch.object(submit, "verify_boundary_protocol", return_value={}), \
                mock.patch.object(submit, "check_saved_runs", return_value=[]), \
                mock.patch.object(submit, "run_remote_link_preflight", return_value={}):
            with self.assertRaises(submit.SubmitError) as ctx:
                submit.preflight_submit(spec, is_submit=False, require_rehearsal=False,
                                        require_binary=False)
        self.assertIn("hostname mismatch on 'evo3'", str(ctx.exception))
        self.assertIn("expected 'EVO-X3'", str(ctx.exception))

    def test_chain_yaml_profile_is_used_when_cli_and_host_omit_it(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        chain_path = tmp / "chain.yaml"
        data = {
            "kind": "before_after",
            "profile": "chain-profile",
            "revisions": {"before": "a" * 40, "after": "b" * 40},
            "rounds": 3,
            "build": {"command": ["echo", "build"]},
            "cell": {"command": ["echo", "{side}"]},
            "jobs": [1],
        }
        chain_path.write_text(yaml.safe_dump(data, sort_keys=False))
        args = test_submit.base_cli_args()
        args = _without(args, "--host")
        args = _without(args, "--profile")
        args = [*args, "--host", "evo3"]
        spec = submit.spec_from_args(submit.build_parser().parse_args(["--class", "A", *args]))
        self.assertIsNone(spec.profile)
        cfg = submit_chain._load_before_after(
            chain_path, data, spec, argparse.Namespace(time=None))
        self.assertEqual(cfg["profile"], "chain-profile")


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

    def _fake_runner(self, times, launches=2):
        calls = []
        sbatch_calls = []
        outputs = {}
        hostnames = {"evo2": "EVO-X2", "evo3": "EVO-X3"}

        def runner(cmd):
            calls.append(cmd)
            joined = " ".join(cmd)
            route = cmd[3] if len(cmd) > 3 else None
            if len(cmd) >= 5 and cmd[4] == "hostname":
                return new_host_smoke.SmokeResult(0, hostnames[route] + "\n")
            if "sbatch" in joined:
                sbatch_calls.append(cmd)
                match = re.search(r"SMOKE_OUT=([^,\s']+)", joined)
                outputs[match.group(1)] = route
                return new_host_smoke.SmokeResult(0, "501\n")
            if len(cmd) >= 4 and cmd[-3] == "cat" and cmd[-2] == "--":
                path = shlex.split(cmd[-1])[0]
                route = outputs[path]
                lines = []
                factor = times[route]
                for cell in new_host_smoke.DEFAULT_CELLS:
                    for threads in new_host_smoke.DEFAULT_THREADS:
                        for launch in range(1, launches + 1):
                            lines.append(
                                f"{cell},{threads},{launch},{factor * threads:.3f},"
                                f"{hostnames[route]},3200,32,0,performance")
                return new_host_smoke.SmokeResult(0, "\n".join(lines) + "\n")
            if "rm -f" in joined:
                return new_host_smoke.SmokeResult(0)
            raise AssertionError(f"unexpected smoke command: {cmd!r}")
        return runner, calls, sbatch_calls

    def test_smoke_runs_both_hosts_through_slurm_and_prints_metadata_and_ratio(self):
        runner, calls, sbatch_calls = self._fake_runner({"evo2": 10.0, "evo3": 20.0}, launches=2)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = new_host_smoke.main(
                ["--host-a", "evo2", "--host-b", "evo3", "--launches", "2"], runner=runner)
        self.assertEqual(code, 0, err.getvalue())
        text = out.getvalue()
        self.assertIn("# new-host smoke: evo2 vs evo3", text)
        self.assertIn("# evo2: hostname=EVO-X2 mhz=3200 nproc=32 boost=0 governor=performance", text)
        self.assertIn("# evo3: hostname=EVO-X3 mhz=3200 nproc=32 boost=0 governor=performance", text)
        self.assertIn("| gemm | 1 | 10.000 | 20.000 | 2.000 |", text)
        self.assertIn("| qr | 16 | 160.000 | 320.000 | 2.000 |", text)
        self.assertIn("| small_ops | 8 | 80.000 | 160.000 | 2.000 |", text)
        self.assertEqual(len(sbatch_calls), 2)
        self.assertEqual([cmd[3] for cmd in sbatch_calls], ["evo2", "evo3"])
        for cmd in sbatch_calls:
            joined = " ".join(cmd)
            self.assertIn("--exclusive", joined)
            self.assertIn("--wait", joined)
            self.assertNotIn("--partition=", joined)
            self.assertIn("taskset -c", joined)
            self.assertIn("for launch in $(seq 1 2)", joined)
            self.assertIn("SMOKE_OUT", joined)
        self.assertEqual([c[-1] == "hostname" for c in calls[:2]], [True, True])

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
            code = new_host_smoke.main(
                ["--host-a", "evo2", "--host-b", "evo3", "--launches", "2", "--dry-run"],
                runner=mock.Mock(side_effect=AssertionError))
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("dry run: evo2 vs evo3", text)
        self.assertIn("expect hostname EVO-X3", text)
        self.assertIn("default perf partition, 2 separate launches", text)
        self.assertNotIn("5 separate launches", text)

    def test_remote_script_launches_five_separate_processes(self):
        script = new_host_smoke._remote_script("int main(void) { return 0; }", ("gemm",), (1,), 5)
        self.assertIn("for launch in $(seq 1 5)", script)
        self.assertIn("taskset -c", script)
        self.assertIn("|| launch_rc=$?", script)
        self.assertIn("exit 76", script)
        self.assertIn("/proc/stat", new_host_smoke._CPUS_HELPER)
        self.assertIn("meta_mhz", script)
        self.assertIn("meta_boost", script)
        self.assertIn("meta_governor", script)
        source = new_host_smoke._source()
        self.assertNotIn("int launches", source)
        self.assertNotIn("launch < launches", source)

    def test_remote_script_reports_a_failed_launch_under_bin_sh(self):
        script = new_host_smoke._remote_script("int main(void) { return 0; }", ("gemm",), (1,), 1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            stubs = {
                "base64": "exit 0\n",
                "cc": "exit 0\n",
                "sleep": "exit 0\n",
                "python3": "echo 0\nexit 0\n",
                "taskset": "echo launch failed >&2\nexit 3\n",
            }
            for name, body in stubs.items():
                stub = bin_dir / name
                stub.write_text("#!/bin/sh\n" + body)
                stub.chmod(0o755)
            out_path = tmp / "rows.csv"
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}",
                       SMOKE_OUT=str(out_path), TMPDIR=str(tmp))
            done = subprocess.run(["/bin/sh", "-c", script], env=env, text=True,
                                  capture_output=True)
        self.assertEqual(done.returncode, 76, done.stderr)
        self.assertIn("smoke launch failed for gemm at 1T launch 1: rc=3", done.stderr)

    def test_two_entries_with_the_same_hostname_are_refused(self):
        alias = hosts.Host(
            name="evo2_vpn",
            ssh_route="evo2_vpn",
            ssh_route_env=None,
            hostname="EVO-X2",
            hardware_profile="evo2-zen5-16c-smt-off",
            work_root="$HOME/work",
            notes="alias of evo2",
        )
        with mock.patch.dict(hosts.HOSTS, {"evo2_vpn": alias}):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = new_host_smoke.main(
                    ["--host-a", "evo2", "--host-b", "evo2_vpn", "--dry-run"],
                    runner=mock.Mock(side_effect=AssertionError))
        self.assertEqual(code, 2)
        self.assertIn("same hostname", err.getvalue())

    def test_remote_script_runs_under_bin_sh(self):
        script = new_host_smoke._remote_script("int main(void) { return 0; }", (), (), 1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            for name in ("base64", "cc"):
                stub = bin_dir / name
                stub.write_text("#!/bin/sh\nexit 0\n")
                stub.chmod(0o755)
            out_path = tmp / "rows.csv"
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}",
                       SMOKE_OUT=str(out_path), TMPDIR=str(tmp))
            done = subprocess.run(["/bin/sh", "-c", script], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(out_path.exists())

    def test_smoke_failure_names_the_slurm_output_file(self):
        def runner(cmd):
            if cmd[-1] == "hostname":
                route = cmd[3]
                return new_host_smoke.SmokeResult(0, {"evo2": "EVO-X2", "evo3": "EVO-X3"}[route] + "\n")
            if "sbatch" in " ".join(cmd):
                return new_host_smoke.SmokeResult(1, "501\n", "")
            raise AssertionError(f"unexpected command: {cmd!r}")

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = new_host_smoke.main(
                ["--host-a", "evo2", "--host-b", "evo3", "--launches", "1"], runner=runner)
        self.assertEqual(code, 1)
        self.assertIn("slurm-501.out", err.getvalue())

    def test_local_rehearsal_runs_the_cells(self):
        if shutil.which("cc") is None:
            self.skipTest("no C compiler for the local rehearsal")
        probe = subprocess.run(
            ["cc", "-fopenmp", "-x", "c", "-", "-o", os.devnull],
            input="int main(void) { return 0; }\n", text=True, capture_output=True)
        if probe.returncode != 0:
            self.skipTest("cc lacks -fopenmp (macOS clang): local rehearsal skipped")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = new_host_smoke.main(
                ["--rehearse", "--cells", "small_ops", "--threads", "1", "--launches", "1"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("| small_ops | 1 |", out.getvalue())


if __name__ == "__main__":
    unittest.main()
