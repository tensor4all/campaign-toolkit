"""A passed rehearsal is recorded and required before submission (#214 part 2)."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import pathlib
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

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
        self.assertIn("--vendor mkl", rehearsal_text)
        self.assertIn("afterok:111", " ".join(real_call))
        self.assertIn("--kill-on-invalid-dep=yes", " ".join(real_call))
        self.assertIn("[submitted] 222", out.getvalue())

    def test_rehearsal_job_rehearses_every_requested_suite_and_arm(self):
        fake = test_submit.FakeCluster()
        ids = iter(str(100 + i) for i in range(1, 10))
        calls = []

        def sbatch(cmd):
            calls.append(cmd)
            return submit.CommandResult(0, next(ids) + "\n", "")

        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *test_submit.base_cli_args(
                "--suite", "other-suite", "--arm", "aocl", "--rehearsal-job")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=sbatch,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, out.getvalue() + err.getvalue())
        self.assertEqual(len(calls), 5)
        rehearsal_texts = [" ".join(call) for call in calls[:4]]
        for suite in ("fixture-kernels", "other-suite"):
            for arm in ("mkl", "aocl"):
                expected = (f"record_run evo2-zen5-16c {suite} --vendor {arm} --rehearse-only")
                self.assertTrue(any(expected in text for text in rehearsal_texts),
                                (suite, arm, rehearsal_texts))
        real_call = " ".join(calls[4])
        for job_id in ("101", "102", "103", "104"):
            self.assertIn(job_id, real_call)
        self.assertIn("--kill-on-invalid-dep=yes", real_call)

    def test_rehearsal_job_resolves_unnamed_arms_and_uses_collector_flags(self):
        args = test_submit.base_cli_args("--rehearsal-job")
        del args[args.index("--arm"):args.index("--arm") + 2]
        declared = {"fixture-kernels": {
            "arms": ["openblas", "torch"],
            "arm_kinds": {"openblas": "vendor", "torch": "collector"},
            "threads": [1, 4],
        }}
        fake = test_submit.FakeCluster(rehearsal_declared=declared)
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *args],
            ssh_runner=fake.ssh_runner, sbatch_runner=fake.sbatch_runner,
            stdout=out, stderr=err,
        )
        self.assertEqual(code, 2, out.getvalue() + err.getvalue())
        self.assertIn("--external-provider-json", err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

        ids = iter(str(100 + i) for i in range(1, 10))
        calls = []

        def sbatch(cmd):
            calls.append(cmd)
            return submit.CommandResult(0, next(ids) + "\n", "")

        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *args, "--external-provider-json", "/target/providers.json"],
            ssh_runner=fake.ssh_runner, sbatch_runner=sbatch,
            stdout=out, stderr=err,
        )
        self.assertEqual(code, 0, out.getvalue() + err.getvalue())
        self.assertEqual(len(calls), 3)
        rehearsal_texts = [" ".join(call) for call in calls[:2]]
        self.assertTrue(any(
            "--vendor openblas --external-provider-json /target/providers.json --rehearse-only" in text
            for text in rehearsal_texts), rehearsal_texts)
        self.assertTrue(any(
            "--collector torch --external-provider-json /target/providers.json --rehearse-only" in text
            for text in rehearsal_texts), rehearsal_texts)
        self.assertIn("afterok:101:102", " ".join(calls[2]))

    def test_rehearsal_job_refuses_a_revision_that_is_not_the_checkout_head(self):
        fake = test_submit.FakeCluster(saved_runs={"states": [], "runs": [], "head": "b" * 40})
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *test_submit.base_cli_args("--rev", "a" * 40, "--rehearsal-job")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 1, out.getvalue() + err.getvalue())
        self.assertIn("cannot rehearse --rev", err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_rehearsal_job_accepts_a_revision_that_is_the_checkout_head(self):
        fake = test_submit.FakeCluster(saved_runs={"states": [], "runs": [], "head": "a" * 40})
        ids = iter(["111", "222"])
        calls = []

        def sbatch(cmd):
            calls.append(cmd)
            return submit.CommandResult(0, next(ids) + "\n", "")

        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *test_submit.base_cli_args("--rev", "a" * 40, "--rehearsal-job")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=sbatch,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, out.getvalue() + err.getvalue())
        self.assertEqual(len(calls), 2)

    def test_rehearsal_job_refuses_a_blank_override_before_submitting(self):
        fake = test_submit.FakeCluster()
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *test_submit.base_cli_args("--rehearsal-job", "--rehearsal-override", "  ")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=fake.sbatch_runner,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 2, out.getvalue() + err.getvalue())
        self.assertIn("requires a written reason", err.getvalue())
        self.assertEqual(fake.sbatch_calls, [])

    def test_rehearsal_job_keeps_the_submitted_thread_selection_for_the_saved_run_check(self):
        saved = {
            "states": [],
            "head": "a" * 40,
            "runs": [{
                "run_dir": "/target/work/campaign-152/data/results/evo2-zen5-16c/fixture-kernels/old",
                "suite_id": "fixture-kernels",
                "arm": "mkl",
                "profile": "evo2-zen5-16c",
                "rev": "a" * 40,
                "rows": [["small", "mul", "f64", "", "4", "4", "1", "1"]],
            }],
        }
        fake = test_submit.FakeCluster(saved_runs=saved)
        ids = iter(["111", "222"])
        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            ["--submit", *test_submit.base_cli_args("--threads", "4", "--rehearsal-job")],
            ssh_runner=fake.ssh_runner,
            sbatch_runner=lambda cmd: submit.CommandResult(0, next(ids) + "\n", ""),
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, out.getvalue() + err.getvalue())
        self.assertIn("[submitted] 222", out.getvalue())

    def test_a_real_overridden_run_is_not_validated_as_a_rehearsal_and_writes_no_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run_dir = root / "run"
            run_dir.mkdir()
            (run_dir / "run.yaml").write_text("schema_version: 1\n")
            info = rehearsal.encode_override({"reason": "the suite comment changed only"})
            calls = []

            def run_module(name, args, **kwargs):
                calls.append((name, args))
                return submit.CommandResult(0, "", "")

            with mock.patch.dict(os.environ, {rehearsal.OVERRIDE_ENV: info}), \
                    mock.patch.object(run_state.descriptor, "run_module", side_effect=run_module), \
                    mock.patch.object(run_state.subprocess, "run",
                                      return_value=submit.CommandResult(0, "", "")), \
                    mock.patch.object(rehearsal, "record_passed") as recorded, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                run_state.accept_artifacts(run_dir, tmp, publish=False)
            validate_args = next(args for name, args in calls if name == "validate_run")
            self.assertNotIn("--rehearsal", validate_args)
            recorded.assert_not_called()
            self.assertTrue((run_dir / "rehearsal-override.json").exists())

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


def _entry(suite_id="fixture-kernels", arm="mkl", threads=(1, 4), revision="a" * 40,
           current_revision=None):
    payload = test_submit.make_rehearsal_payload(
        suite_id=suite_id, arms=(arm,) if arm else (), threads=threads, revision=revision)
    entry = payload["records"][0]
    if current_revision is not None:
        entry["current"]["revisions"]["library"] = current_revision
    return entry


def _remote(*entries, declared=None):
    return {"records": list(entries), "declared": declared or {}}


class RehearsalCoverageTest(unittest.TestCase):
    def spec(self, **overrides):
        values = dict(profile="evo2-zen5-16c", suites=("fixture-kernels",), arms=("mkl",), threads=(1, 4))
        values.update(overrides)
        return submit.JobSpec(**values)

    def test_missing_profile_or_suite_is_refused(self):
        verdict = rehearsal.evaluate(self.spec(profile=None), _remote(_entry()))
        self.assertFalse(verdict["ok"])
        self.assertIn("no --profile", "\n".join(verdict["diffs"]))
        verdict = rehearsal.evaluate(self.spec(suites=()), _remote(_entry()))
        self.assertFalse(verdict["ok"])
        self.assertIn("no --suite", "\n".join(verdict["diffs"]))

    def test_every_suite_and_arm_needs_its_own_record(self):
        spec = self.spec(suites=("fixture-kernels", "other-suite"), arms=("mkl", "aocl"))
        entries = [_entry(suite, arm) for suite in ("fixture-kernels", "other-suite")
                   for arm in ("mkl", "aocl")]
        self.assertTrue(rehearsal.evaluate(spec, _remote(*entries))["ok"])
        partial = [_entry("fixture-kernels", "mkl"), _entry("fixture-kernels", "aocl"),
                   _entry("other-suite", "mkl")]
        verdict = rehearsal.evaluate(spec, _remote(*partial))
        self.assertFalse(verdict["ok"])
        text = "\n".join(verdict["diffs"])
        self.assertIn("other-suite", text)
        self.assertIn("aocl", text)

    def test_unnamed_arm_resolves_to_the_suite_declaration_or_is_refused(self):
        spec = self.spec(arms=())
        entry = _entry("fixture-kernels", "mkl")
        declared = {"fixture-kernels": {"arms": ["mkl"], "threads": [1, 4]}}
        self.assertTrue(rehearsal.evaluate(spec, _remote(entry, declared=declared))["ok"])
        verdict = rehearsal.evaluate(spec, _remote(entry))
        self.assertFalse(verdict["ok"])
        self.assertIn("no arm", "\n".join(verdict["diffs"]))

    def test_unnamed_threads_resolve_to_declared_rows_and_reject_a_narrow_record(self):
        spec = self.spec(threads=())
        declared = {"fixture-kernels": {"arms": ["mkl"], "threads": [1, 4]}}
        narrow = _entry(threads=(1,))
        verdict = rehearsal.evaluate(spec, _remote(narrow, declared=declared))
        self.assertFalse(verdict["ok"])
        self.assertIn("thread rows changed", "\n".join(verdict["diffs"]))
        wide = _entry(threads=(1, 4))
        self.assertTrue(rehearsal.evaluate(spec, _remote(wide, declared=declared))["ok"])
        verdict = rehearsal.evaluate(spec, _remote(wide))
        self.assertFalse(verdict["ok"])
        self.assertIn("no --threads", "\n".join(verdict["diffs"]))

    def test_before_and_after_revisions_keep_separate_records_and_both_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "benchmarks" / "suites").mkdir(parents=True)
            (root / "benchmarks" / "campaign.yaml").write_text(
                yaml.safe_dump({"measured": {"protocol": "campaign"}}))
            (root / "benchmarks" / "suites" / "fixture-kernels.yaml").write_text(
                yaml.safe_dump({"schema_version": 1, "id": "fixture-kernels"}))
            before, after = "a" * 40, "b" * 40
            first = rehearsal.make_record(
                root, profile="p", suite_id="fixture-kernels", arm="mkl", threads=[1, 4],
                revisions={"library": before}, toolkit_commit="t" * 40)
            second = rehearsal.make_record(
                root, profile="p", suite_id="fixture-kernels", arm="mkl", threads=[1, 4],
                revisions={"library": after}, toolkit_commit="t" * 40)
            self.assertNotEqual(first, second)
            self.assertIn(before, str(first))
            self.assertIn(after, str(second))
            self.assertTrue(first.is_file() and second.is_file())

            def entry(path, current_revision):
                record = json.loads(path.read_text())
                current = {key: record[key] for key in (
                    "suite_file", "suite_sha256", "descriptor_sha256", "scripts_sha256",
                    "toolkit_commit", "host")}
                current["revisions"] = {"library": current_revision}
                return {"path": str(path), "record": record, "current": current}

            spec = self.spec(profile="p")
            for wanted, revision in (("before", before), ("after", after)):
                entries = [entry(first, revision), entry(second, revision)]
                verdict = rehearsal.evaluate(spec, _remote(*entries))
                self.assertTrue(verdict["ok"], (wanted, verdict["diffs"]))
                self.assertEqual(verdict["record"]["revisions"]["library"], revision)

    def test_a_narrower_real_run_does_not_replace_a_wider_rehearsal_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "benchmarks" / "suites").mkdir(parents=True)
            (root / "benchmarks" / "campaign.yaml").write_text(
                yaml.safe_dump({"measured": {"protocol": "campaign"}}))
            (root / "benchmarks" / "suites" / "fixture-kernels.yaml").write_text(
                yaml.safe_dump({"schema_version": 1, "id": "fixture-kernels"}))
            base_manifest = {
                "suite_id": "fixture-kernels",
                "target_profile": "p",
                "suite_file": "benchmarks/suites/fixture-kernels.yaml",
                "threads": {"counts": [1, 2]},
                "library": {"commit": "a" * 40},
                "vendor": {"name": "mkl"},
                "measured_toolkit_commit": "t" * 40,
            }
            wide = root / "wide"
            wide.mkdir()
            (wide / "run.yaml").write_text(yaml.safe_dump(base_manifest))
            path = rehearsal.record_passed(root, wide)
            narrow = root / "narrow"
            narrow.mkdir()
            (narrow / "run.yaml").write_text(
                yaml.safe_dump(dict(base_manifest, threads={"counts": [1]})))
            rehearsal.record_passed(root, narrow)
            record = json.loads(path.read_text())
            self.assertEqual(record["threads"], [1, 2])

    def test_newest_recorded_at_wins_even_when_an_older_timestamp_is_longer(self):
        older = _entry()
        older["path"] = "/old.json"
        older["record"]["recorded_at"] = "2026-12-29T00:00:00.000000+00:00"
        newer = _entry()
        newer["path"] = "/new.json"
        newer["record"]["recorded_at"] = "2026-12-30T00:00:00+00:00"
        verdict = rehearsal.evaluate(self.spec(), _remote(older, newer))
        self.assertTrue(verdict["ok"], verdict["diffs"])
        self.assertEqual(verdict["record_path"], "/new.json")
        self.assertEqual(verdict["recorded_at"], "2026-12-30T00:00:00+00:00")

    def test_remote_declarations_use_per_arm_thread_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "benchmarks" / "suites").mkdir(parents=True)
            (root / "benchmarks" / "campaign.yaml").write_text(yaml.safe_dump({
                "measured": {"protocol": "campaign"},
                "engines": {"algo": "algo", "blas-openblas": "openblas", "torch": "torch"},
                "vendor_providers": ["openblas"],
                "external_providers": ["torch"],
                "external_collectors": {"torch": {"command": ["{python}", "scripts/torch.py"]}},
            }))
            (root / "benchmarks" / "suites" / "narrow.yaml").write_text(yaml.safe_dump({
                "schema_version": 1,
                "id": "narrow",
                "family_groups": {"core": ["mul"], "extra": ["solve"]},
                "runs": [{
                    "threads": [1],
                    "engines": ["algo", "blas-openblas", "torch"],
                    "vendor_families": {"openblas": ["mul"]},
                    "populations": [
                        {"regime": "small", "groups": ["core"], "n": ["4"], "batch": [1],
                         "threads": [1]},
                        {"regime": "wide", "groups": ["extra"], "n": ["4"], "batch": [1],
                         "threads": [1, 2]},
                    ],
                }],
            }))
            revision = "a" * 40
            toolkit_root = pathlib.Path(__file__).resolve().parent.parent
            for arm, threads in (("openblas", [1]), ("torch", [1, 2])):
                rehearsal.make_record(
                    root, profile="p", suite_id="narrow", arm=arm, threads=threads,
                    revisions={"library": revision}, toolkit_commit=run_state.toolkit_commit())
            request = {
                "campaign_root": str(root),
                "profile": "p",
                "suites": ["narrow"],
                "arms": [],
                "threads": [],
                "rev": revision,
                "toolkit_root": str(toolkit_root),
            }
            encoded = base64.b64encode(json.dumps(request).encode()).decode()
            done = subprocess.run(
                [sys.executable, "-c", submit._REMOTE_REHEARSAL_SCRIPT, encoded],
                capture_output=True, text=True, check=True)
            remote = json.loads(done.stdout)
            declared = remote["declared"]["narrow"]
            self.assertEqual(declared["arms"], ["openblas", "torch"])
            self.assertEqual(declared["arm_kinds"], {"openblas": "vendor", "torch": "collector"})
            self.assertEqual(declared["arm_threads"], {"openblas": [1], "torch": [1, 2]})
            spec = self.spec(profile="p", suites=("narrow",), arms=(), threads=())
            verdict = rehearsal.evaluate(spec, remote)
            self.assertTrue(verdict["ok"], verdict["diffs"])

    def test_rehearsal_job_refuses_collector_without_external_provider_json(self):
        declared = {"narrow": {
            "arms": ["openblas", "torch"],
            "arm_kinds": {"openblas": "vendor", "torch": "collector"},
        }}
        spec = self.spec(suites=("narrow",), arms=(), threads=())
        with self.assertRaisesRegex(submit.SubmitError, "--external-provider-json"):
            submit._rehearsal_job_specs(spec, declared)
        with_json = submit.JobSpec(
            profile="p", suites=("narrow",), external_provider_json="/target/providers.json")
        specs = submit._rehearsal_job_specs(with_json, declared)
        commands = [" ".join(shlex.split(item.wrap)) for item in specs]
        self.assertTrue(any(
            "--vendor openblas --external-provider-json /target/providers.json --rehearse-only" in cmd
            for cmd in commands), commands)
        self.assertTrue(any(
            "--collector torch --external-provider-json /target/providers.json --rehearse-only" in cmd
            for cmd in commands), commands)

    def test_rehearsal_job_passes_external_provider_json_for_non_collector_arms(self):
        declared = {"fixture-external": {"arms": [], "arm_kinds": {}, "threads": [1]}}
        spec = self.spec(profile="fixture-cpu", suites=("fixture-external",), arms=(), threads=(),
                         external_provider_json="/target/providers.json")
        specs = submit._rehearsal_job_specs(spec, declared)
        self.assertEqual(len(specs), 1)
        command = " ".join(shlex.split(specs[0].wrap))
        self.assertIn("--external-provider-json /target/providers.json --rehearse-only", command)
        self.assertNotIn("--vendor", command)
        self.assertNotIn("--collector", command)

        declared_vendor = {"fixture-kernels": {
            "arms": ["mkl"], "arm_kinds": {"mkl": "vendor"}, "threads": [1]}}
        vendor_spec = self.spec(
            profile="fixture-cpu", suites=("fixture-kernels",), arms=("mkl",), threads=(),
            external_provider_json="/target/providers.json")
        vendor_specs = submit._rehearsal_job_specs(vendor_spec, declared_vendor)
        self.assertIn("--vendor mkl --external-provider-json /target/providers.json --rehearse-only",
                      " ".join(shlex.split(vendor_specs[0].wrap)))

        with self.assertRaisesRegex(submit.SubmitError, "cannot determine the kind"):
            submit._rehearsal_job_specs(
                self.spec(profile="fixture-cpu", suites=("fixture-kernels",),
                          arms=("torch",), threads=()),
                {"fixture-kernels": {"arms": ["torch"], "arm_kinds": {}}})

    def test_rehearsal_job_resolves_unnamed_arms_from_the_declaration(self):
        declared = {"narrow": {
            "arms": ["openblas", "mkl"],
            "arm_kinds": {"openblas": "vendor", "mkl": "vendor"},
        }}
        spec = self.spec(suites=("narrow",), arms=(), threads=())
        specs = submit._rehearsal_job_specs(spec, declared)
        commands = [" ".join(shlex.split(item.wrap)) for item in specs]
        self.assertEqual(len(commands), 2, commands)
        self.assertTrue(any("--vendor openblas --rehearse-only" in cmd for cmd in commands), commands)
        self.assertTrue(any("--vendor mkl --rehearse-only" in cmd for cmd in commands), commands)
        with self.assertRaisesRegex(submit.SubmitError, "cannot read the suite declaration"):
            submit._rehearsal_job_specs(spec, {})

    def test_record_path_rejects_dot_components(self):
        for bad in (".", ".."):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    rehearsal.record_path(".", "p", "s", bad)
                with self.assertRaises(ValueError):
                    rehearsal.record_path(".", "p", bad)
                with self.assertRaises(ValueError):
                    rehearsal.record_path(".", "p", "s", "mkl", bad)

    def test_scripts_snapshot_ignores_python_cache_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "scripts" / "__pycache__").mkdir(parents=True)
            (root / "scripts" / "a.py").write_text("x = 1\n")
            (root / "scripts" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"cache")
            (root / "scripts" / "b.pyc").write_bytes(b"cache")
            snapshot = rehearsal.scripts_snapshot(root, {"measured": {"protocol": "campaign"}})
            self.assertEqual(list(snapshot), ["scripts/a.py"])


if __name__ == "__main__":
    unittest.main()
