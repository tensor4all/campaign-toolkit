"""The static suite check (`check-suites`) and the functions `record_run` shares with it."""
import contextlib
import copy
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

    def run_record(self, profile, suite_id, *extra):
        """Run record_run up to the point after its static checks, without a build."""
        with mock.patch.object(record_run, "build") as build, \
                mock.patch.object(record_run, "measuring_toolkit_commit", return_value=None):
            with self.assertRaises(SystemExit) as raised:
                record_run.main([profile, suite_id, "--label", "static",
                                 "--no-publish", "--allow-local-commits", *extra], root=self.root)
        return str(raised.exception.code), build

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
        descriptor["engines"]["pyfake"] = "pyfake"
        descriptor["external_providers"].append("pyfake")
        descriptor["external_collectors"] = {
            "pyfake": {"command": ["{python}", "scripts/missing.py"]},
        }
        self.write(self.descriptor_path, descriptor)
        suite = self.suite()
        suite["runs"][0]["engines"].append("pyfake")
        suite["engines_doc"]["pyfake"] = {"provider": "pyfake", "summary": "fake", "identity": "fake"}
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

    def test_b1_suite_threads_are_checked_against_the_profile_rows(self):
        profiles_path = self.root / "benchmarks/profiles.yaml"
        profiles = self.load(profiles_path)
        profiles["profiles"].append("minisforum-p-core")
        self.write(profiles_path, profiles)
        suite = self.suite()
        spec = suite["runs"][0]
        suite["optional_profiles"] = ["minisforum-p-core"]
        spec["threads"] = [1, 4, 8]
        spec["cpu_sets"] = {"fixture-cpu": ["0", "0-3", "0-7"]}
        self.write(self.suite_path, suite)

        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("runs[0].threads", text)
        self.assertIn("minisforum-p-core", text)
        self.assertIn("declare CPUs for [4]", text)

        # The recorder refuses the full grid on that profile, but keeps --threads 1,8 recordable.
        code, _ = self.run_record("minisforum-p-core", "fixture-kernels")
        self.assertIn("declare CPUs for [4]", code)
        code, _ = self.run_record("minisforum-p-core", "fixture-kernels", "--threads", "1,8")
        self.assertIn("requires campaign-toolkit", code)
        self.assertNotIn("declare CPUs for", code)

    def test_b2_vendor_rule_ignores_collector_records_and_collector_only_suites(self):
        descriptor = self.descriptor()
        descriptor["measured"]["build_argv"] = ["{build_script}", "--vendor", "{vendor}"]
        descriptor["engines"]["pyfake"] = "pyfake"
        descriptor["external_providers"].append("pyfake")
        descriptor["external_collectors"] = {
            "pyfake": {"command": ["{python}", "scripts/build_fixture_rev.sh"]},
        }
        self.write(self.descriptor_path, descriptor)
        for engines in (["algo-lane", "pyfake"], ["pyfake"]):
            with self.subTest(engines=engines):
                suite = self.suite()
                suite["runs"][0]["engines"] = list(engines)
                suite["engines_doc"]["pyfake"] = {
                    "provider": "pyfake", "summary": "fake", "identity": "fake"}
                self.write(self.suite_path, suite)
                code, text = self.run_check(self.suite_path)
                self.assertEqual(code, 0, text)
                code, _ = self.run_record("fixture-cpu", "fixture-kernels", "--collector", "pyfake")
                self.assertIn("requires campaign-toolkit", code)
                self.assertNotIn("no vendor entry", code)
                if engines == ["pyfake"]:
                    # A collector-only suite auto-selects its collector without --collector.
                    code, _ = self.run_record("fixture-cpu", "fixture-kernels")
                    self.assertIn("requires campaign-toolkit", code)
                else:
                    # A default non-collector run of a vendorless suite is still refused.
                    code, _ = self.run_record("fixture-cpu", "fixture-kernels")
                    self.assertIn("requires a vendor", code)
                    self.assertIn("no vendor entry", code)

    def test_b3_collector_command_dirs_absolute_paths_and_unused_collectors(self):
        descriptor = self.descriptor()
        descriptor["engines"]["pyfake"] = "pyfake"
        descriptor["external_providers"].append("pyfake")
        descriptor["external_collectors"] = {
            "pyfake": {
                "command": ["{python}", "/other-host/bin/python", "./scripts",
                            "scripts/build_fixture_rev.sh"],
            },
        }
        self.write(self.descriptor_path, descriptor)
        suite = self.suite()
        suite["runs"][0]["engines"].append("pyfake")
        suite["engines_doc"]["pyfake"] = {"provider": "pyfake", "summary": "fake", "identity": "fake"}
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 0, text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels", "--collector", "pyfake")
        self.assertIn("requires campaign-toolkit", code)

        # An unused collector with a missing relative path or another host's absolute path does
        # not fail check-suites or an unrelated record.
        self.write(self.suite_path, self.load(FIXTURE / SUITE_REL))
        descriptor = self.descriptor()
        descriptor["engines"].pop("pyfake", None)
        descriptor["external_providers"] = ["tblis", "unused"]
        descriptor["external_collectors"] = {
            "unused": {"command": ["/other-host/bin/collector", "scripts/missing.py"]},
        }
        self.write(self.descriptor_path, descriptor)
        code, text = self.run_check()
        self.assertEqual(code, 0, text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("requires campaign-toolkit", code)

    def test_b4_unrecorded_arms_and_profiles_may_be_empty_or_narrow_verify_n(self):
        original_suite = self.suite()
        # A profile that no population names is a legal narrowing.
        suite = copy.deepcopy(original_suite)
        spec = suite["runs"][0]
        suite["optional_profiles"] = ["fixture-cpu-whole"]
        spec["cpu_sets"] = {"fixture-cpu": ["0"], "fixture-cpu-whole": ["0"]}
        spec["populations"] = [
            {"regime": "small", "groups": ["core"], "n": ["4"], "batch": [1],
             "profiles": ["fixture-cpu"]},
        ]
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 0, text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("requires campaign-toolkit", code)
        code, _ = self.run_record("fixture-cpu-whole", "fixture-kernels")
        self.assertIn("leaves no population", code)

        # verify.n only has to be covered by the arm/profile being recorded.
        suite["verify"] = {"n": ["4"]}
        spec["populations"] = [
            {"regime": "small", "groups": ["core"], "n": ["8"], "batch": [1],
             "profiles": ["fixture-cpu"]},
            {"regime": "whole", "groups": ["core"], "n": ["4"], "batch": [1],
             "profiles": ["fixture-cpu-whole"]},
        ]
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 0, text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("verify.n", code)
        self.assertIn("4", code)
        code, _ = self.run_record("fixture-cpu-whole", "fixture-kernels")
        self.assertIn("requires campaign-toolkit", code)

        # A collector arm narrowed to no population is legal until that arm is recorded.
        descriptor = self.descriptor()
        descriptor["engines"]["pyfake"] = "pyfake"
        descriptor["external_providers"].append("pyfake")
        descriptor["external_collectors"] = {
            "pyfake": {"command": ["{python}", "scripts/build_fixture_rev.sh"]},
        }
        self.write(self.descriptor_path, descriptor)
        suite = copy.deepcopy(original_suite)
        spec = suite["runs"][0]
        suite["family_groups"]["spare"] = ["extra"]
        spec["engines"] = ["algo-lane", "pyfake"]
        suite["engines_doc"]["pyfake"] = {
            "provider": "pyfake", "summary": "fake", "identity": "fake"}
        spec["collector_families"] = {"pyfake": ["extra"]}
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 0, text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("requires campaign-toolkit", code)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels", "--collector", "pyfake")
        self.assertIn("leaves no population", code)

    def test_b5_all_schema_errors_and_invalid_profiles_do_not_abort(self):
        original_suite = self.suite()
        profiles_path = self.root / "benchmarks/profiles.yaml"
        original_profiles = self.load(profiles_path)
        other_path = self.root / "benchmarks/suites/fixture-external.yaml"
        original_other = self.load(other_path)

        # Every schema error of a suite is reported, not only the first.
        suite = copy.deepcopy(original_suite)
        del suite["engines_doc"]
        del suite["workloads"]
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("engines_doc", text)
        self.assertIn("workloads", text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("engines_doc", code)
        self.assertIn("workloads", code)

        # An unknown shared profile reports the profile error and still checks every suite.
        self.write(self.suite_path, copy.deepcopy(original_suite))
        profiles = copy.deepcopy(original_profiles)
        profiles["profiles"].append("no-such-profile")
        self.write(profiles_path, profiles)
        suite = copy.deepcopy(original_suite)
        suite["runs"][0]["dtypes"] = ["f64", "f64"]
        self.write(self.suite_path, suite)
        other = copy.deepcopy(original_other)
        other["runs"][0]["engines"] = ["ghost"]
        self.write(other_path, other)
        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("no shared profile", text)
        self.assertIn("fixture-kernels.yaml", text)
        self.assertIn("duplicate value(s) ['f64']", text)
        self.assertIn("fixture-external.yaml", text)
        self.assertIn("ghost", text)
        self.assertNotIn("Traceback", text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("no shared profile", code)
        self.assertNotIn("Traceback", code)

        # A profile without a name is a schema error, not a KeyError aborting the check.
        profiles = copy.deepcopy(original_profiles)
        profiles["profiles"].append({"cpu": "No Name", "logical_cpus": 8})
        self.write(profiles_path, profiles)
        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("profiles.yaml", text)
        self.assertIn("name", text)
        self.assertIn("fixture-kernels.yaml", text)
        self.assertIn("fixture-external.yaml", text)
        self.assertIn("ghost", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("KeyError", text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("profiles.yaml", code)
        self.assertNotIn("Traceback", code)

    def test_b6_unknown_population_group_does_not_abort_other_suites(self):
        suite = self.suite()
        suite["runs"][0]["populations"][0]["groups"] = ["no-such-group"]
        suite["runs"][0]["populations"][0]["profiles"] = ["fixture-cpu"]
        suite["runs"][0]["dtypes"] = ["f64", "f64"]
        suite["verify"] = {"n": ["0"]}
        self.write(self.suite_path, suite)
        other_path = self.root / "benchmarks/suites/fixture-external.yaml"
        other = self.load(other_path)
        other["runs"][0]["engines"] = ["ghost"]
        self.write(other_path, other)

        code, text = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("unknown groups ['no-such-group']", text)
        self.assertIn("duplicate value(s) ['f64']", text)
        self.assertIn("verify.n", text)
        self.assertIn("shape '0'", text)
        self.assertIn("fixture-external.yaml", text)
        self.assertIn("ghost", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("KeyError", text)
        code, _ = self.run_record("fixture-cpu", "fixture-kernels")
        self.assertIn("unknown groups ['no-such-group']", code)
        self.assertNotIn("Traceback", code)

    def test_b7_selected_budgets_only_need_profile_rows(self):
        profiles_path = self.root / "benchmarks/profiles.yaml"
        profiles = self.load(profiles_path)
        profiles["profiles"].append("minisforum-p-core")
        self.write(profiles_path, profiles)

        # a) --cells selecting only the 1T and 8T cells of a [1,4,8] suite.
        suite = self.suite()
        suite["optional_profiles"] = ["minisforum-p-core"]
        spec = suite["runs"][0]
        spec["threads"] = [1, 4, 8]
        spec["cpu_sets"] = {"fixture-cpu": ["0", "0-3", "0-7"]}
        self.write(self.suite_path, suite)
        for cell in ("small/mul/4/f64/-/1", "small/mul/4/f64/-/8"):
            with self.subTest(cells=cell):
                code, _ = self.run_record("minisforum-p-core", "fixture-kernels",
                                          "--vendor", "openblas", "--cells", cell)
                self.assertIn("requires campaign-toolkit", code)
                self.assertNotIn("declare CPUs for", code)
        code, _ = self.run_record("minisforum-p-core", "fixture-kernels", "--vendor", "openblas")
        self.assertIn("declare CPUs for [4]", code)

        # b) --regimes selecting the population that declares [1, 8].
        suite = self.suite()
        suite["optional_profiles"] = ["minisforum-p-core"]
        spec = suite["runs"][0]
        spec["threads"] = [1, 4, 8]
        spec["cpu_sets"] = {"fixture-cpu": ["0", "0-3", "0-7"]}
        spec["populations"] = [
            {"regime": "narrow", "groups": ["core"], "n": ["4"], "batch": [1], "threads": [1, 8]},
            {"regime": "wide", "groups": ["core"], "n": ["8"], "batch": [1]},
        ]
        self.write(self.suite_path, suite)
        code, _ = self.run_record("minisforum-p-core", "fixture-kernels",
                                  "--vendor", "openblas", "--regimes", "narrow")
        self.assertIn("requires campaign-toolkit", code)
        self.assertNotIn("declare CPUs for", code)
        code, _ = self.run_record("minisforum-p-core", "fixture-kernels", "--vendor", "openblas")
        self.assertIn("declare CPUs for [4]", code)

        # c) no selector, when every population declares [1, 8].
        suite = self.suite()
        suite["optional_profiles"] = ["minisforum-p-core"]
        spec = suite["runs"][0]
        spec["threads"] = [1, 4, 8]
        spec["cpu_sets"] = {"fixture-cpu": ["0", "0-3", "0-7"]}
        spec["populations"] = [
            {"regime": "small", "groups": ["core"], "n": ["4", "8"], "batch": [1], "threads": [1, 8]},
        ]
        self.write(self.suite_path, suite)
        code, text = self.run_check()
        self.assertEqual(code, 0, text)
        code, _ = self.run_record("minisforum-p-core", "fixture-kernels", "--vendor", "openblas")
        self.assertIn("requires campaign-toolkit", code)
        self.assertNotIn("declare CPUs for", code)

    def test_b8_schema_invalid_profiles_do_not_abort_other_suites(self):
        profiles_path = self.root / "benchmarks/profiles.yaml"
        original_profiles = self.load(profiles_path)
        other_path = self.root / "benchmarks/suites/fixture-external.yaml"
        other = self.load(other_path)
        other["runs"][0]["engines"] = ["ghost"]
        self.write(other_path, other)

        def row_without_threads(doc):
            doc["profiles"][0]["thread_rows"] = [{"measured": "0", "observer": "0-7"}]

        def thread_rows_string(doc):
            doc["profiles"][0]["thread_rows"] = "oops"

        def profile_entry_number(doc):
            doc["profiles"].append(5)

        for label, mutate in (
            ("row-without-threads", row_without_threads),
            ("thread-rows-string", thread_rows_string),
            ("profile-entry-number", profile_entry_number),
        ):
            with self.subTest(label=label):
                profiles = copy.deepcopy(original_profiles)
                mutate(profiles)
                self.write(profiles_path, profiles)
                code, text = self.run_check()
                self.assertEqual(code, 1)
                self.assertIn("profiles.yaml", text)
                self.assertIn("fixture-external.yaml", text)
                self.assertIn("ghost", text)
                for needle in ("Traceback", "KeyError", "TypeError", "AttributeError"):
                    self.assertNotIn(needle, text)
                code, _ = self.run_record("fixture-cpu", "fixture-kernels")
                self.assertIn("profiles.yaml", code)
                self.assertNotIn("Traceback", code)

    def test_shared_helpers_live_in_declarations(self):
        self.assertIs(record_run.resolve_verify_arm_plan, declarations.resolve_verify_arm_plan)
        self.assertIs(record_run.resolve_collector_command, declarations.resolve_collector_command)
        self.assertIs(record_run.collector_hash_target, declarations.collector_hash_target)


if __name__ == "__main__":
    unittest.main()
