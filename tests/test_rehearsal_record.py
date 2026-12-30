"""A passed rehearsal is recorded and required before submission (#214 part 2)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from campaign_toolkit import rehearsal, run_state, submit
from tests import test_submit


def run_submit_cli(fake, *extra):
    out, err = io.StringIO(), io.StringIO()
    code = submit.main(
        ["--dry-run", *test_submit.base_cli_args(*extra)],
        ssh_runner=fake.ssh_runner,
        sbatch_runner=fake.sbatch_runner,
        stdout=out,
        stderr=err,
    )
    return code, out.getvalue() + err.getvalue()


class RehearsalRecordSubmitTest(unittest.TestCase):
    def test_valid_record_is_accepted_and_names_its_host_and_time(self):
        fake = test_submit.FakeCluster()
        code, text = run_submit_cli(fake, "--suite", "fixture-kernels")
        self.assertEqual(code, 0, text)
        self.assertIn("[rehearsal] passed on fixture-host at 2026-12-30T00:00:00+00:00", text)
        self.assertIn("[would submit]", text)

    def test_a_suite_changed_after_the_rehearsal_is_refused(self):
        payload = test_submit.make_rehearsal_payload(suite_id="fixture-kernels")
        payload["records"][0]["current"]["suite_sha256"] = "9" * 64
        fake = test_submit.FakeCluster(rehearsal_payload=payload)
        code, text = run_submit_cli(fake, "--suite", "fixture-kernels")
        self.assertEqual(code, 1)
        self.assertIn("suite changed", text)
        self.assertIn("fixture-kernels.yaml", text)
        self.assertNotIn("[would submit]", text)

    def test_another_measured_revision_is_refused(self):
        payload = test_submit.make_rehearsal_payload(revision="a" * 40)
        payload["records"][0]["current"]["revisions"]["library"] = "b" * 40
        fake = test_submit.FakeCluster(rehearsal_payload=payload)
        code, text = run_submit_cli(fake)
        self.assertEqual(code, 1)
        self.assertIn("measured revision 'library' changed", text)
        self.assertNotIn("[would submit]", text)

    def test_another_toolkit_revision_is_refused(self):
        payload = test_submit.make_rehearsal_payload(toolkit_commit="a" * 40)
        payload["records"][0]["current"]["toolkit_commit"] = "b" * 40
        fake = test_submit.FakeCluster(rehearsal_payload=payload)
        code, text = run_submit_cli(fake)
        self.assertEqual(code, 1)
        self.assertIn("toolkit revision changed", text)
        self.assertNotIn("[would submit]", text)

    def test_a_record_from_another_host_is_refused(self):
        payload = test_submit.make_rehearsal_payload()
        payload["records"][0]["current"]["host"]["hostname"] = "other-host"
        fake = test_submit.FakeCluster(rehearsal_payload=payload)
        code, text = run_submit_cli(fake)
        self.assertEqual(code, 1)
        self.assertIn("host changed", text)
        self.assertIn("fixture-host", text)
        self.assertIn("other-host", text)

    def test_missing_record_is_refused_unless_overridden_with_a_reason(self):
        fake = test_submit.FakeCluster(rehearsal_payload={"records": []})
        code, text = run_submit_cli(fake)
        self.assertEqual(code, 1)
        self.assertIn("no passed rehearsal record found", text)
        code, text = run_submit_cli(fake, "--rehearsal-override", "first smoke on the new host")
        self.assertEqual(code, 0, text)
        self.assertIn("[rehearsal] override: first smoke on the new host", text)

    def test_a_changed_script_and_descriptor_are_named(self):
        payload = test_submit.make_rehearsal_payload()
        payload["records"][0]["current"]["scripts_sha256"]["scripts/job.sbatch"] = "9" * 64
        payload["records"][0]["current"]["scripts_sha256"]["scripts/added.sh"] = "8" * 64
        payload["records"][0]["current"]["descriptor_sha256"] = "7" * 64
        fake = test_submit.FakeCluster(rehearsal_payload=payload)
        code, text = run_submit_cli(fake)
        self.assertEqual(code, 1)
        self.assertIn("scripts changed: scripts/job.sbatch", text)
        self.assertIn("scripts changed: scripts/added.sh added", text)
        self.assertIn("descriptor changed", text)

    def test_override_without_a_written_reason_is_refused(self):
        payload = test_submit.make_rehearsal_payload()
        payload["records"][0]["current"]["suite_sha256"] = "9" * 64
        fake = test_submit.FakeCluster(rehearsal_payload=payload)
        for reason in ("", "   "):
            with self.subTest(reason=reason):
                code, text = run_submit_cli(fake, "--suite", "fixture-kernels",
                                            "--rehearsal-override", reason)
                self.assertEqual(code, 2, text)
                self.assertIn("requires a written reason", text)
                self.assertEqual(fake.sbatch_calls, [])

    def test_override_with_a_written_reason_is_accepted_and_exported_with_the_job(self):
        payload = test_submit.make_rehearsal_payload()
        payload["records"][0]["current"]["suite_sha256"] = "9" * 64
        fake = test_submit.FakeCluster(rehearsal_payload=payload)
        code, text = run_submit_cli(fake, "--suite", "fixture-kernels",
                                    "--rehearsal-override", "the suite comment changed only")
        self.assertEqual(code, 0, text)
        self.assertIn("[rehearsal] override: the suite comment changed only", text)
        self.assertIn(rehearsal.OVERRIDE_ENV, text)

    def test_single_submit_rehearsal_job_is_submitted_first_and_real_job_depends_afterok(self):
        fake = test_submit.FakeCluster()
        ids = iter(["111", "222"])
        calls = []

        def sbatch(cmd):
            calls.append(cmd)
            return submit.CommandResult(0, next(ids) + "\n", "")

        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *test_submit.base_cli_args("--suite", "fixture-kernels", "--rehearsal-job")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=sbatch,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, out.getvalue() + err.getvalue())
        self.assertEqual(len(calls), 2)
        rehearsal_call, real_call = calls
        rehearsal_text = " ".join(rehearsal_call)
        self.assertIn("--time=00:15:00", rehearsal_text)
        self.assertIn("campaign_toolkit.record_run", rehearsal_text)
        self.assertIn("--rehearse-only", rehearsal_text)
        self.assertIn("afterok:111", " ".join(real_call))
        self.assertIn("[submitted] 222", out.getvalue())

    def test_override_reason_is_stored_with_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "run"
            run_dir.mkdir()
            info = rehearsal.encode_override({
                "reason": "the suite comment changed only",
                "record_path": "/target/rehearsals/p/s/a.json",
                "record_host": "fixture-host",
                "record_time": "2026-12-30T00:00:00+00:00",
            })
            failed = mock.Mock(returncode=1, stdout="", stderr="refused")
            with mock.patch.dict(os.environ, {rehearsal.OVERRIDE_ENV: info}), \
                    mock.patch.object(run_state.descriptor, "run_module", return_value=failed):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(run_state.NotAccepted):
                        run_state.accept_artifacts(run_dir, tmp, publish=False)
            stored = json.loads((run_dir / "rehearsal-override.json").read_text())
            self.assertEqual(stored["reason"], "the suite comment changed only")
            self.assertEqual(stored["record_host"], "fixture-host")
            self.assertEqual(stored["record_time"], "2026-12-30T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
