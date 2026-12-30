"""The static suite check (`check-suites`) and the functions `record_run` shares with it."""
import contextlib
import io
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = TOOLKIT / "tests/fixture"
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import check_suites, declarations, record_run  # noqa: E402

SUITE_REL = "benchmarks/suites/fixture-kernels.yaml"
DESCRIPTOR_REL = "benchmarks/campaign.yaml"


class CheckSuitesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root = self.tmp / "campaign"
        shutil.copytree(FIXTURE, self.root)
        self.suite_path = self.root / SUITE_REL
        self.descriptor_path = self.root / DESCRIPTOR_REL

    def load(self, path):
        return yaml.safe_load(path.read_text())

    def write(self, path, data):
        path.write_text(yaml.safe_dump(data, sort_keys=False))

    def suite(self):
        return self.load(self.suite_path)

    def descriptor(self):
        return self.load(self.descriptor_path)

    def run_check(self, *paths):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check_suites.main([str(p) for p in (paths or [self.root])])
        return code, out.getvalue()

    def test_the_2026_12_30_suite_is_found_without_a_build(self):
        # A suite whose engines name no vendor, under a build template that requires one.
        suite = self.suite()
        suite["runs"][0]["engines"] = ["algo-lane"]
        self.write(self.suite_path, suite)
        descriptor = self.descriptor()
        descriptor["measured"]["build_argv"] = ["{build_script}", "--vendor", "{vendor}"]
        self.write(self.descriptor_path, descriptor)

        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn(str(self.suite_path), text)
        self.assertIn("runs[0].engines", text)
        self.assertIn("no vendor entry", text)

        # The recorder calls the same check and refuses before any build.
        with mock.patch.object(record_run, "build") as build:
            with self.assertRaises(SystemExit) as raised:
                record_run.main(["fixture-cpu", "fixture-kernels", "--label", "static",
                                 "--no-publish", "--allow-local-commits"], root=self.root)
        self.assertIn("runs[0].engines", str(raised.exception.code))
        self.assertIn("no vendor entry", str(raised.exception.code))
        build.assert_not_called()

    def test_check_suites_takes_suite_files_and_reports_every_problem_of_every_suite(self):
        suite = self.suite()
        suite["runs"][0]["dtypes"] = ["f64", "f64"]
        suite["runs"][0]["populations"][0]["n"] = ["0", "8"]
        self.write(self.suite_path, suite)
        other_path = self.root / "benchmarks/suites/fixture-external.yaml"
        other = self.load(other_path)
        other["runs"][0]["engines"] = ["ghost"]
        other["runs"][0]["order"] = []
        self.write(other_path, other)

        code, text = self.run_check(self.suite_path, other_path)
        self.assertEqual(code, 1)
        for needle in ("fixture-kernels.yaml", "runs[0].dtypes", "duplicate",
                       "runs[0].populations[0].n", "shape '0'",
                       "fixture-external.yaml", "runs[0].engines", "ghost",
                       "runs[0].order", "empty order axis"):
            self.assertIn(needle, text)
        self.assertIn("fixture-kernels.yaml", text)
        self.assertIn("fixture-external.yaml", text)

    def test_schema_profile_engine_and_feature_problems_are_reported_with_file_and_key(self):
        suite = self.suite()
        suite["runs"][0]["engines"].append("ghost")
        suite["features"] = ["bad,name"]
        self.write(self.suite_path, suite)
        descriptor = self.descriptor()
        descriptor["measured"]["features"]["ghost"] = "x"
        descriptor["measured"]["features"]["openblas"] = "bad name"
        self.write(self.descriptor_path, descriptor)
        profiles_path = self.root / "benchmarks/profiles.yaml"
        profiles = self.load(profiles_path)
        profiles["profiles"][0]["thread_rows"] = [
            {"threads": 1, "measured": "0", "observer": "0-7"},
        ]
        self.write(profiles_path, profiles)

        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("profiles.yaml", text)
        self.assertIn("observer shares CPUs", text)
        self.assertIn("measured.features", text)
        self.assertIn("ghost", text)
        self.assertIn("runs[0].engines", text)
        self.assertIn("not declared by the descriptor", text)
        self.assertIn("features[0]", text)
        self.assertIn("bad,name", text)

    def test_a_suite_schema_problem_is_reported_with_file_and_key(self):
        suite = self.suite()
        del suite["engines_doc"]
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn(str(self.suite_path), text)
        self.assertIn("engines_doc", text)
        with mock.patch.object(record_run, "build") as build:
            with self.assertRaises(SystemExit) as raised:
                record_run.main(["fixture-cpu", "fixture-kernels", "--label", "static",
                                 "--no-publish", "--allow-local-commits"], root=self.root)
        self.assertIn("engines_doc", str(raised.exception.code))
        build.assert_not_called()

    def test_populations_regimes_shapes_dtypes_orders_and_threads_are_checked(self):
        suite = self.suite()
        spec = suite["runs"][0]
        spec["populations"] = [
            {"regime": "small", "groups": ["core"], "n": ["4"], "batch": [1]},
            {"regime": "small", "groups": ["core"], "n": ["8"], "batch": [1]},
        ]
        spec["dtypes"] = []
        spec["threads"] = []
        spec["order"] = ["c", "c"]
        self.write(self.suite_path, suite)

        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("regime label(s) ['small']", text)
        self.assertIn("runs[0].dtypes", text)
        self.assertIn("declares no dtype", text)
        self.assertIn("runs[0].threads", text)
        self.assertIn("declares no thread budget", text)
        self.assertIn("runs[0].order", text)
        self.assertIn("duplicate value(s) ['c']", text)

    def test_paths_that_must_exist_are_checked(self):
        (self.root / "scripts/build_fixture_rev.sh").unlink()
        (self.root / "pins/fixture-rs.rev").unlink()
        descriptor = self.descriptor()
        descriptor["measured"]["protocol"] = "campaign"
        descriptor["external_providers"].append("pyfake")
        descriptor["external_collectors"] = {
            "pyfake": {"command": ["{python}", "scripts/missing.py"]},
        }
        self.write(self.descriptor_path, descriptor)
        suite = self.suite()
        suite["verify"] = {"arms": [{"name": "a"}, {"name": "b", "verify_dir": "missing-ref"}]}
        self.write(self.suite_path, suite)

        code, text = self.run_check()
        self.assertEqual(code, 1)
        for needle in ("measured.build_script", "does not exist",
                       "library.pin_file", "benchmarks/scripts/pinned.sh",
                       "benchmarks/scripts/idle_cpus.py",
                       "external_collectors['pyfake'].command[1]",
                       "verify.arms", "missing-ref"):
            self.assertIn(needle, text)

    def test_verify_n_must_be_declared_and_collector_families_checked(self):
        suite = self.suite()
        suite["verify"] = {"n": ["999"]}
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("verify.n", text)
        self.assertIn("999", text)

        suite["verify"] = None
        del suite["verify"]
        self.write(self.suite_path, suite)
        descriptor = self.descriptor()
        descriptor["measured"]["protocol"] = "campaign"
        (self.root / "benchmarks/scripts").mkdir()
        (self.root / "benchmarks/scripts/pinned.sh").write_text("#!/bin/sh\n")
        (self.root / "benchmarks/scripts/idle_cpus.py").write_text("# fake\n")
        descriptor["external_providers"].append("pyfake")
        descriptor["external_collectors"] = {
            "pyfake": {"command": ["{python}", "scripts/build_fixture_rev.sh"]},
        }
        self.write(self.descriptor_path, descriptor)
        code, text = self.run_check()
        self.assertEqual(code, 0, text)

    def test_record_run_refuses_static_problems_before_the_build(self):
        cases = []

        suite = self.suite()
        suite["runs"][0]["populations"][0]["n"] = ["0"]
        cases.append(("shape", suite, None))

        descriptor = self.descriptor()
        descriptor["measured"]["build_argv"] = ["{build_script}", "--vendor", "{vendor}"]
        suite = self.suite()
        suite["runs"][0]["engines"] = ["algo-lane"]
        cases.append(("vendor", suite, descriptor))

        for label, suite_doc, descriptor_doc in cases:
            with self.subTest(label=label):
                self.write(self.suite_path, self.suite())
                self.write(self.descriptor_path, self.descriptor())
                self.write(self.suite_path, suite_doc)
                if descriptor_doc is not None:
                    self.write(self.descriptor_path, descriptor_doc)
                with mock.patch.object(record_run, "build") as build:
                    with self.assertRaises(SystemExit):
                        record_run.main(["fixture-cpu", "fixture-kernels", "--label", "static",
                                         "--no-publish", "--allow-local-commits"], root=self.root)
                build.assert_not_called()

    def test_shared_helpers_live_in_declarations(self):
        self.assertIs(record_run.resolve_verify_arm_plan, declarations.resolve_verify_arm_plan)
        self.assertIs(record_run.resolve_collector_command, declarations.resolve_collector_command)
        self.assertIs(record_run.collector_hash_target, declarations.collector_hash_target)


if __name__ == "__main__":
    unittest.main()
