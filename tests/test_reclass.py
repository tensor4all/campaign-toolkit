"""Tests for `reclass <job id> <class>` (campaign-toolkit#237)."""
from __future__ import annotations

import datetime
import io
import pathlib
import tempfile
import unittest

import yaml

from campaign_toolkit import reclass, submit

SHOW_PENDING = (
    "JobId=4242 JobName=A-job UserId=fixture(1000) JobState=PENDING "
    "TimeLimit=00:30:00 StartTime=Unknown Nice=0 Dependency=(null)\n"
)


class ReclassTest(unittest.TestCase):
    def runner(self, show_output=SHOW_PENDING, show_rc=0, update_rc=0):
        calls = []

        def run(cmd):
            calls.append(list(cmd))
            if cmd[1] == "show":
                return submit.CommandResult(show_rc, show_output, "" if show_rc == 0 else "no such job\n")
            if cmd[1] == "update":
                return submit.CommandResult(update_rc, "", "" if update_rc == 0 else "update refused\n")
            raise AssertionError(cmd)

        return run, calls

    def test_reclass_a_recomputes_nice_from_time_limit_and_sets_start_now(self):
        runner, calls = self.runner()
        now = datetime.datetime(2026, 12, 31, 12, 0, 0)
        result = reclass.reclass_job(
            "4242", "A", scontrol_runner=runner, now=now, user="fixture", uid=1000)
        self.assertEqual(result["nice"], 13000)
        self.assertEqual(result["starttime"], "now")
        self.assertEqual(calls[0], ["scontrol", "show", "job", "4242"])
        self.assertEqual(calls[1], ["scontrol", "update", "jobid=4242", "nice=13000", "starttime=now"])

    def test_reclass_b_uses_b_base(self):
        runner, calls = self.runner(SHOW_PENDING.replace("00:30:00", "01:00:00"))
        result = reclass.reclass_job(
            "4242", "B", scontrol_runner=runner,
            now=datetime.datetime(2026, 12, 31, 12, 0, 0), user="fixture", uid=1000)
        self.assertEqual(result["nice"], 26000)
        self.assertEqual(calls[1][2:], ["jobid=4242", "nice=26000", "starttime=now"])

    def test_reclass_c_defers_to_next_begin_outside_window_and_not_inside(self):
        runner, calls = self.runner()
        result = reclass.reclass_job(
            "4242", "C", scontrol_runner=runner,
            now=datetime.datetime(2026, 12, 31, 12, 0, 0), user="fixture", uid=1000)
        self.assertEqual(result["nice"], 33000)
        self.assertEqual(result["starttime"], "2026-12-31T22:00:00")
        self.assertEqual(calls[1][3:], ["nice=33000", "starttime=2026-12-31T22:00:00"])

        runner2, calls2 = self.runner()
        inside = reclass.reclass_job(
            "4242", "C", scontrol_runner=runner2,
            now=datetime.datetime(2026, 12, 31, 23, 30, 0), user="fixture", uid=1000)
        self.assertEqual(inside["starttime"], "now")
        self.assertEqual(calls2[1][3:], ["nice=33000", "starttime=now"])

    def test_reclass_uses_profile_settings(self):
        runner, calls = self.runner()
        profile = {"name": "p", "slurm": {
            "class_bases": {"A": 12000, "B": 22000, "C": 32000},
            "c_begin": "21:30", "c_end": "07:00",
        }}
        result = reclass.reclass_job(
            "4242", "C", scontrol_runner=runner, profile_data=profile,
            now=datetime.datetime(2026, 12, 31, 12, 0, 0), user="fixture", uid=1000)
        self.assertEqual(result["nice"], 35000)
        self.assertEqual(result["starttime"], "2026-12-31T21:30:00")
        self.assertEqual(calls[1][3:], ["nice=35000", "starttime=2026-12-31T21:30:00"])

    def test_refuses_a_job_that_is_not_waiting_or_not_owned_by_caller(self):
        runner, calls = self.runner(SHOW_PENDING.replace("JobState=PENDING", "JobState=RUNNING"))
        with self.assertRaisesRegex(submit.SubmitError, "not waiting"):
            reclass.reclass_job("4242", "A", scontrol_runner=runner, user="fixture", uid=1000)
        self.assertEqual(len(calls), 1)

        runner, calls = self.runner(SHOW_PENDING.replace("fixture(1000)", "other(2000)"))
        with self.assertRaisesRegex(submit.SubmitError, "belongs to other"):
            reclass.reclass_job("4242", "A", scontrol_runner=runner, user="fixture", uid=1000)
        self.assertEqual(len(calls), 1)

    def test_refuses_show_and_update_failures_and_invalid_arguments(self):
        runner, _ = self.runner(show_rc=1)
        with self.assertRaisesRegex(submit.SubmitError, "scontrol show job 4242 failed"):
            reclass.reclass_job("4242", "A", scontrol_runner=runner, user="fixture", uid=1000)
        runner, _ = self.runner(update_rc=1)
        with self.assertRaisesRegex(submit.SubmitError, "scontrol update job 4242 failed"):
            reclass.reclass_job("4242", "A", scontrol_runner=runner, user="fixture", uid=1000)
        with self.assertRaisesRegex(submit.SubmitError, "--class"):
            reclass.reclass_job("4242", "D", scontrol_runner=runner, user="fixture", uid=1000)
        with self.assertRaisesRegex(submit.SubmitError, "invalid job id"):
            reclass.reclass_job("bad", "A", scontrol_runner=runner, user="fixture", uid=1000)

    def test_cli_prints_result_and_refuses_with_error_exit(self):
        runner, _ = self.runner()
        out, err = io.StringIO(), io.StringIO()
        code = reclass.main(
            ["4242", "A"], scontrol_runner=runner, stdout=out, stderr=err,
            now=datetime.datetime(2026, 12, 31, 12, 0, 0), user="fixture", uid=1000, profile_data={})
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("job 4242: class A nice=13000 starttime=now", out.getvalue())

        runner, _ = self.runner(show_rc=1)
        out, err = io.StringIO(), io.StringIO()
        code = reclass.main(
            ["4242", "A"], scontrol_runner=runner, stdout=out, stderr=err,
            user="fixture", uid=1000, profile_data={})
        self.assertEqual(code, 1)
        self.assertIn("ERROR:", err.getvalue())


    def test_load_profile_uses_campaign_override_and_inline_profiles(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = tmp / "campaign"
        (root / "benchmarks").mkdir(parents=True)
        (root / "benchmarks" / "submit.yaml").write_text(yaml.safe_dump({"profile": "inline-host"}))
        (root / "benchmarks" / "profiles.yaml").write_text(yaml.safe_dump({
            "schema_version": 1,
            "profiles": [
                {"name": "inline-host", "cpu": "Fixture CPU", "logical_cpus": 8},
                {"name": "inline-plain", "cpu": "Fixture CPU", "logical_cpus": 8,
                 "slurm": {"class_bases": {"A": 14000}}},
            ],
            "overrides": {
                "inline-host": {"slurm": {"class_bases": {"A": 15000}}},
            },
        }))
        data = reclass.load_profile(None, cwd=root)
        self.assertEqual(data["slurm"]["class_bases"]["A"], 15000)
        plain = reclass.load_profile("inline-plain", cwd=root)
        self.assertEqual(plain["slurm"]["class_bases"]["A"], 14000)

        runner, _ = self.runner(SHOW_PENDING.replace("00:30:00", "00:10:00"))
        result = reclass.reclass_job(
            "4242", "A", scontrol_runner=runner, profile_data=data,
            now=datetime.datetime(2026, 12, 31, 12, 0, 0), user="fixture", uid=1000)
        self.assertEqual(result["nice"], 16000)

        host_file = root / "host.yaml"
        host_file.write_text(yaml.safe_dump({
            "name": "host",
            "slurm": {"class_bases": {"A": 12000}},
        }))
        loaded = reclass.load_profile(str(host_file), cwd=root)
        self.assertEqual(loaded["slurm"]["class_bases"]["A"], 12000)

    def test_load_profile_read_errors_fail_instead_of_falling_back(self):
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = tmp / "campaign"
        (root / "benchmarks").mkdir(parents=True)
        (root / "benchmarks" / "profiles.yaml").write_text("overrides: [bad\n")
        with self.assertRaisesRegex(submit.SubmitError, "failed to parse YAML profile"):
            reclass.load_profile("anything", cwd=root)

        bad_profile = root / "bad.yaml"
        bad_profile.write_text("slurm: [bad\n")
        with self.assertRaisesRegex(submit.SubmitError, "failed to parse YAML profile"):
            reclass.load_profile(str(bad_profile), cwd=root)

        (root / "benchmarks" / "submit.yaml").write_text("profile: [bad\n")
        with self.assertRaisesRegex(submit.SubmitError, "failed to read submission config"):
            reclass.load_profile(None, cwd=root)


if __name__ == "__main__":
    unittest.main()
