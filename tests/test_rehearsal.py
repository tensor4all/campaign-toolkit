"""The rehearsal, the measured-not-accepted state, `accept_run` and the repeat guard (#186).

The recorder runs in-process against the fixture campaign with a stand-in harness: nothing is built
or measured. The stand-in writes the CSV rows its command line asks for, so the rehearsal's narrowed
grid and the real grid each produce their own evidence, and `validate_run`, `report_run`,
`publish_report` and `gen_index` run for real.
"""
import contextlib
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import yaml

from campaign_toolkit import (
    accept_run, descriptor, gen_index, publish_report, record_run, report_run, run_state, submit, validate_run,
)
from tests import test_submit, test_toolkit

REAL_REHEARSE = record_run.rehearse
REAL_MEASURING_COMMIT = record_run.measuring_toolkit_commit
REAL_SUBPROCESS_RUN = subprocess.run

# ohtaka job 3257241: the declared 16T row and the same CPUs as the measured process reported them.
DECLARED_16T = "0,4,8,12,16,20,1,5,9,13,17,2,6,10,14,18"
RECORDED_16T = "0-2,4-6,8-10,12-14,16-18,20"


class RehearsalTest(unittest.TestCase):
    tearDown = test_toolkit.FixtureCampaignTest.tearDown

    def setUp(self):
        test_toolkit.FixtureCampaignTest.setUp(self)
        # macOS spells its temporary directory /var/... and resolves it to /private/var/...
        self.root, self.checkout = self.root.resolve(), self.checkout.resolve()
        descriptor.set_root(self.root)
        self.patch(record_run, "rehearse", REAL_REHEARSE)
        self.patch(record_run, "measuring_toolkit_commit", REAL_MEASURING_COMMIT)
        self.original = yaml.safe_load((self.root / test_toolkit.RUN_A_REL / "run.yaml").read_text())
        self.calls = []  # ("verify", threads, shapes) and ("run", is_rehearsal, threads, shapes)
        pin = {"FIXTURE_REV": self.original["library"]["commit"], "FIXTURE_DIRTY": "false",
               "FIXTURE_DIR": str(self.checkout), "BUILD_FEATURES": "", "BIN_DIR": str(self.root)}
        self.patch(record_run, "build", mock.Mock(return_value=pin))
        self.patch(record_run, "boost_state", mock.Mock(return_value={}))
        self.patch(record_run.observer_audit, "offenders", mock.Mock(return_value=([], [], 0)))
        self.patch(record_run.os, "sched_getaffinity", mock.Mock(return_value={64}))
        self.patch(record_run, "can_pin", mock.Mock(return_value=True))
        self.patch(record_run, "online_cpus", mock.Mock(return_value=set(range(96))))
        self.patch(record_run, "git", lambda path, *args:
                   self.original["library"]["commit"] if args[0] == "rev-parse" else "")
        self.patch(record_run, "protocol_script", mock.Mock(return_value=descriptor.current().profiles_file))
        self.patch(record_run, "vendor_identity", mock.Mock(return_value={"vendor.name": "openblas"}))
        self.patch(record_run, "host_info", mock.Mock(return_value=self.original["host"]))
        # The allocation check reads the host's NUMA nodes: fixed to a fat node's (CPU k on node k mod 4),
        # or a test host with fewer CPUs than the declared row refuses it.
        self.patch(record_run.hostinfo, "numa_layout", mock.Mock(return_value={
            "nodes": 4, "cpulists": {str(n): ",".join(map(str, range(n, 128, 4))) for n in range(4)}}))
        self.patch(subprocess, "run", self.process)
        self.patch(descriptor, "run_module", self.child)

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def process(self, args, **kwargs):
        """`subprocess.run`: git is real, `report_run` runs in-process, the rest is the stand-in harness."""
        if args[0] == "git":
            return REAL_SUBPROCESS_RUN(args, **kwargs)
        if "campaign_toolkit.report_run" in args:
            return self.in_process(report_run.main, args[args.index("campaign_toolkit.report_run") + 1:])
        def option(name):
            return args[args.index(name) + 1].split(",")

        if "verify" in args:
            # A v1 verify writes no CSV; the rehearsal's is the one narrowed to the smallest shape.
            self.calls.append(("verify", int(option("--threads")[0]), option("--n")))
        if "--csv" in args and "verify" in args:  # the v2 verification census
            path = pathlib.Path(args[args.index("--csv") + 1])
            self.write_csv(path, option("--family"), option("--n"),
                           option("--rows"), option("--threads")[0], 2,
                           dtypes=option("--dtype"),
                           regime=option("--regime")[0] if "--regime" in args else "small",
                           batch=option("--batch")[0] if "--batch" in args else "1")
            self.write_affinity(path, args[1])
        if "--csv" in args and "verify" not in args:
            path = pathlib.Path(args[args.index("--csv") + 1])
            threads, shapes = option("--threads")[0], option("--n")
            self.calls.append(("run", "rehearsal-" in str(path), int(threads), shapes))
            rows = option("--rows")
            turn = int(option("--rotate-rows")[0]) if "--rotate-rows" in args else 0
            self.write_csv(path, option("--family"), shapes, rows[turn:] + rows[:turn], threads,
                           int(option("--reps")[0]),
                           dtypes=option("--dtype"),
                           regime=option("--regime")[0] if "--regime" in args else "small",
                           batch=option("--batch")[0] if "--batch" in args else "1")
            self.write_affinity(path, args[1])
        return subprocess.CompletedProcess(args, 0, stdout="all comparisons within tolerance", stderr="")

    def write_affinity(self, path, cpu_spec):
        """The CPUs the "measured process" was allowed, in the range-compressed spelling."""
        cpus = record_run.parse_cpu_list(cpu_spec)
        pathlib.Path(f"{path}.affinity").write_text(
            f"observed_cpus: {record_run.format_cpu_list(cpus).replace(' ', '')}\nplacement: declared\n")

    def write_csv(self, path, families, shapes, rows, threads, reps, dtypes=("f64",), regime="small", batch="1"):
        samples = json.dumps([0.4] * reps).replace(",", ";")
        lines = [f'{regime},{family},{dtype},{n},{n},{batch},{row},{threads},0.4000,400.0000,ok,,'
                 f'"{samples.replace(";", ",")}",{threads},{threads}'
                 for family in families for dtype in dtypes for n in shapes for row in rows]
        path.write_text("regime,family,dtype,m,n,batch,row,threads,total_ms,per_item_us,status,note,samples_ms,"
                        "pool_threads,vendor_threads\n" + "\n".join(lines) + "\n")

    def in_process(self, main, args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = main(args, root=self.root)
            except SystemExit as exc:
                print(exc)
                code = 1
        return subprocess.CompletedProcess(args, code, stdout=out.getvalue(), stderr="")

    def child(self, module, args, **kwargs):
        modules = {"validate_run": validate_run, "publish_report": publish_report, "gen_index": gen_index}
        return self.in_process(modules[module].main, args)

    def declare(self, threads, cpu_sets):
        path = self.root / test_toolkit.SUITE_REL
        suite = yaml.safe_load(path.read_text())
        suite["runs"][0].update(threads=threads, cpu_sets=cpu_sets)
        path.write_text(yaml.safe_dump(suite, sort_keys=False))

    def record(self, *extra):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                code = record_run.main(["fixture-cpu", "fixture-kernels", "--label", "r", *extra], root=self.root)
            except SystemExit as exc:
                code = str(exc.code)
        return code, err.getvalue()

    def runs(self):
        return sorted((self.root / test_toolkit.RUN_A_REL).parent.glob("*-r"))

    def timed_calls(self):
        return [c for c in self.calls if c[0] == "run" and not c[1]]

    def declare_the_fat_row(self):
        self.declare([16], [DECLARED_16T])
        campaign = self.root / "benchmarks/campaign.yaml"
        data = yaml.safe_load(campaign.read_text())
        data["measured"]["require_allocation"] = True
        campaign.write_text(yaml.safe_dump(data, sort_keys=False))
        profiles = self.root / "benchmarks/profiles.yaml"
        data = yaml.safe_load(profiles.read_text())
        data["profiles"][0]["placement"] = "declared"
        profiles.write_text(yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)

    def test_the_text_comparison_of_job_3257241_stops_at_the_rehearsal_with_no_timed_cell(self):
        self.declare_the_fat_row()
        # The defect fixed by #162 put back: a CPU list is compared by its spelling.
        self.patch(validate_run, "cpu_ids", lambda text: {zlib.crc32(str(text).encode())})
        code, _ = self.record()
        self.assertIn("rehearsal failed at step 'validate_run'", code)
        self.assertIn(f"recorded '{RECORDED_16T}', declared '{DECLARED_16T}'", code)
        self.assertEqual(self.timed_calls(), [])
        (run,) = self.runs()  # the real run's verify outputs; nothing of the rehearsal
        self.assertEqual([p.name for p in run.glob("run*")], [])

    def test_the_same_strings_pass_the_current_validator_and_the_run_records_its_rehearsal(self):
        self.declare_the_fat_row()
        code, err = self.record("--no-publish")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.calls, [("verify", 16, ["4", "8"]), ("verify", 16, ["4"]),
                                      ("run", True, 16, ["4"]), ("run", False, 16, ["4", "8"])])
        (run,) = self.runs()
        rehearsal = yaml.safe_load((run / "run.yaml").read_text())["rehearsal"]
        self.assertGreaterEqual(rehearsal.pop("duration_seconds"), 0)
        self.assertEqual(rehearsal, {"toolkit_commit": run_state.toolkit_commit(), "suite_id": "fixture-kernels",
                                     "arm": "openblas", "profile": "fixture-cpu", "rows": [16]})
        self.assertEqual(list((self.root / "target").glob("rehearsal-*")), [])
        self.assertFalse((run / "STATE").exists())

    def test_rehearse_only_times_and_records_nothing(self):
        code, err = self.record("--rehearse-only")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.calls, [("verify", 1, ["4"]), ("run", True, 1, ["4"])])
        self.assertEqual(self.runs(), [])

    def test_rehearse_only_creates_output_dirs_before_building(self):
        code, err = self.record("--rehearse-only")
        self.assertEqual(code, 0, err)
        self.assertTrue((self.root / "logs").is_dir())
        self.assertTrue((self.root / "result").is_dir())
        self.assertTrue((self.root / "data" / "results").is_dir())

    def test_an_output_directory_that_cannot_be_created_stops_the_rehearsal_before_the_build(self):
        (self.root / "logs").write_text("not a directory\n")
        code, err = self.record("--rehearse-only")
        self.assertIn("rehearsal failed at step 'outputs'", code)
        self.assertIn("output directory", code)
        self.assertIn("logs", code)
        record_run.build.assert_not_called()
        self.assertEqual(self.calls, [])
        self.assertEqual(list((self.root / "target" / "rehearsals").rglob("*.json")), [])

    def test_a_real_run_directory_that_cannot_be_created_stops_the_rehearsal(self):
        suite_dir = self.root / "data" / "results" / "fixture-cpu" / "fixture-kernels"
        shutil.rmtree(suite_dir)
        suite_dir.write_text("not a directory\n")
        code, err = self.record("--rehearse-only")
        self.assertIn("rehearsal failed at step 'outputs'", code)
        self.assertIn("output directory", code)
        self.assertIn("fixture-kernels", code)
        record_run.build.assert_not_called()
        self.assertEqual(self.calls, [])
        self.assertEqual(list((self.root / "target" / "rehearsals").rglob("*.json")), [])

    def test_a_failed_build_leaves_no_empty_run_directory(self):
        self.patch(record_run, "build", mock.Mock(side_effect=RuntimeError("build failed")))
        with self.assertRaises(RuntimeError):
            self.record("--no-publish")
        self.assertEqual(self.runs(), [])

    def test_rehearse_only_writes_the_rehearsal_record(self):
        import json as _json
        script = self.root / "scripts" / "build_fixture_rev.sh"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("#!/bin/sh\n")
        code, err = self.record("--rehearse-only")
        self.assertEqual(code, 0, err)
        records = sorted((self.root / "target" / "rehearsals").rglob("*.json"))
        self.assertEqual(len(records), 1, records)
        record = _json.loads(records[0].read_text())
        self.assertEqual(record["suite_id"], "fixture-kernels")
        self.assertEqual(record["profile"], "fixture-cpu")
        self.assertEqual(record["suite_sha256"], self.original["suite_sha256"])
        self.assertEqual(record["revisions"], {"library": self.original["library"]["commit"]})
        self.assertEqual(record["arms"], ["openblas"])
        self.assertEqual(record["threads"], [1])
        self.assertEqual(record["toolkit_commit"], run_state.toolkit_commit())
        self.assertIn("scripts/build_fixture_rev.sh", record["scripts_sha256"])
        self.assertEqual(record["host"]["hostname"], self.original["host"]["hostname"])
        self.assertTrue(record["descriptor_sha256"])
        self.assertTrue(record["recorded_at"])

    def test_a_real_narrower_run_does_not_narrow_the_rehearsal_record(self):
        self.declare([1, 2], ["0", "0-1"])
        code, err = self.record("--rehearse-only")
        self.assertEqual(code, 0, err)
        records = sorted((self.root / "target" / "rehearsals").rglob("*.json"))
        self.assertEqual(len(records), 1, records)
        self.assertEqual(json.loads(records[0].read_text())["threads"], [1, 2])
        code, err = self.record("--threads", "1", "--no-publish")
        self.assertEqual(code, 0, err)
        records = sorted((self.root / "target" / "rehearsals").rglob("*.json"))
        self.assertEqual(len(records), 1, records)
        self.assertEqual(json.loads(records[0].read_text())["threads"], [1, 2])

    def test_an_exact_selection_is_rehearsed_on_its_own_smallest_shape(self):
        seen_families = []

        def process(args, **kwargs):
            done = self.process(args, **kwargs)
            if "run" in args and "--family" in args:
                seen_families.append(args[args.index("--family") + 1].split(","))
            return done

        with mock.patch.object(subprocess, "run", process):
            code, err = self.record("--rehearse-only", "--cells", "small/mul/8/f64/-/1",
                                    "--cells", "small/solve/8/f64/-/1")
        self.assertEqual(code, 0, err)
        self.assertEqual([c[3] for c in self.calls if c[0] == "run"], [["8"]])
        self.assertEqual(seen_families, [["mul", "solve"]])

    def test_a_v2_campaign_rehearses_with_the_least_its_validator_accepts(self):
        campaign = self.root / "benchmarks/campaign.yaml"
        data = yaml.safe_load(campaign.read_text())
        data["timing"] = {"version": 2, "reps": 5, "aa": 3, "prime_ms": 500}
        campaign.write_text(yaml.safe_dump(data, sort_keys=False))
        descriptor.set_root(self.root)
        (self.root / "fixturebench").write_text("binary\n")
        self.patch(record_run, "toolkit_identity", mock.Mock(return_value={
            "commit": self.original["library"]["commit"], "dirty": False, "measured_path": str(test_toolkit.TOOLKIT)}))
        code, err = self.record("--rehearse-only")
        self.assertEqual(code, 0, err)
        self.assertEqual([c[:2] for c in self.calls if c[0] == "run"], [("run", True)] * 3)

    def test_a_v2_rehearsal_consolidates_verify_sidecars_for_the_allocation_check(self):
        self.declare_the_fat_row()
        campaign = self.root / "benchmarks/campaign.yaml"
        data = yaml.safe_load(campaign.read_text())
        data["timing"] = {"version": 2, "reps": 5, "aa": 3, "prime_ms": 500}
        campaign.write_text(yaml.safe_dump(data, sort_keys=False))
        path = self.root / test_toolkit.SUITE_REL
        suite = yaml.safe_load(path.read_text())
        suite["runs"][0]["dtypes"] = ["f64", "c64"]
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        descriptor.set_root(self.root)
        (self.root / "fixturebench").write_text("binary\n")
        self.patch(record_run, "toolkit_identity", mock.Mock(return_value={
            "commit": self.original["library"]["commit"], "dirty": False,
            "measured_path": str(test_toolkit.TOOLKIT)}))
        code, err = self.record("--no-publish")
        self.assertEqual(code, 0, err)
        self.assertNotIn("reported no Cpus_allowed_list", err)
        (run,) = self.runs()
        manifest = yaml.safe_load((run / "run.yaml").read_text())
        self.assertTrue(manifest["threads"]["allocation"]["ok"])

    def test_a_validator_refusing_one_of_four_thread_rows_is_found_by_the_rehearsal(self):
        self.declare([1, 2, 4, 8], ["0", "0-1", "0-3", "0-7"])
        self.patch(validate_run, "allocation_errors", lambda manifest:
                   ["the 8T row is refused"] if "8" in manifest["threads"]["cpu_sets"] else [])
        code, _ = self.record()
        self.assertIn("rehearsal failed at step 'validate_run'", code)
        self.assertIn("the 8T row is refused", code)
        self.assertEqual([c[2] for c in self.calls if c[0] == "run"], [1, 2, 4, 8])
        self.assertEqual(self.timed_calls(), [])

    def declare_two_vendor_arms(self, verify=None):
        campaign = self.root / "benchmarks/campaign.yaml"
        data = yaml.safe_load(campaign.read_text())
        data["vendor_providers"].append("mkl")
        data["engines"]["blas-mkl"] = "mkl"
        campaign.write_text(yaml.safe_dump(data, sort_keys=False))
        path = self.root / test_toolkit.SUITE_REL
        suite = yaml.safe_load(path.read_text())
        suite["runs"][0]["engines"].append("blas-mkl")
        suite["engines_doc"]["blas-mkl"] = dict(suite["engines_doc"]["blas-openblas"], provider="mkl")
        if verify:
            suite["verify"] = verify
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        descriptor.set_root(self.root)
        # The stand-in binary reports the vendor of the last build, as one binary links one library.
        build = record_run.build

        def built(checkout, vendor, *args):
            self.calls.append(("build", vendor))
            record_run.vendor_identity.return_value = {"vendor.name": vendor}
            return build.return_value

        self.patch(record_run, "build", mock.Mock(side_effect=built, return_value=build.return_value))
        self.patch(record_run.link_preflight, "for_run", mock.Mock(return_value=None))

    def test_a_later_arm_that_mismatches_on_the_full_grid_leaves_no_arm_timed(self):
        self.declare_two_vendor_arms()

        def process(args, **kwargs):
            done = self.process(args, **kwargs)
            # Only the full grid (shape 8) of the second arm is wrong: a narrowed rehearsal passes it.
            if ("verify" in args and record_run.vendor_identity.return_value["vendor.name"] == "mkl"
                    and "8" in args[args.index("--n") + 1].split(",")):
                done.stdout = "MISMATCH mul n=8"
            return done

        with mock.patch.object(subprocess, "run", process):
            code, err = self.record("--vendor", "openblas")
        self.assertIn("preflight of arm 'mkl' failed", code, err)
        self.assertIn("verify failed", code)
        self.assertEqual([c for c in self.calls if c[0] == "run"], [], "no cell of any arm was timed")
        self.assertEqual(self.runs(), [])

    def test_every_arm_of_the_job_is_preflighted_before_the_first_timed_cell(self):
        self.declare_two_vendor_arms()
        code, err = self.record("--vendor", "openblas", "--no-publish")
        self.assertEqual(code, 0, err)
        self.assertEqual([c[1] for c in self.calls if c[0] == "build"], ["mkl", "openblas"])
        first_timed = self.calls.index(self.timed_calls()[0])
        self.assertLess(self.calls.index(("build", "mkl")), first_timed)
        self.assertEqual(len([c for c in self.calls[:first_timed] if c[0] == "run" and c[1]]), 2)
        self.assertEqual(list((self.root / "target").glob("preflight-*")), [])
        self.assertRegex(err, r"preflight: arm 'mkl' passed in \d+\.\d s")
        self.assertRegex(err, r"preflight: 1 other arm\(s\) took \d+\.\d s in total")

        self.calls.clear()
        code, err = self.record("--vendor", "openblas", "--job-arms", "openblas", "--no-publish", "--label", "r")
        self.assertEqual(code, 0, err)
        self.assertEqual([c[1] for c in self.calls if c[0] == "build"], ["openblas"])

    def test_a_large_population_is_not_verified_in_full_for_another_arm(self):
        self.declare_two_vendor_arms()
        self.patch(record_run, "PREFLIGHT_FULL_VERIFY_CELLS", 0)
        code, err = self.record("--vendor", "openblas", "--no-publish")
        self.assertEqual(code, 0, err)
        self.assertIn("preflight: full-grid verify of small 1T skipped", err)
        first_own = self.calls.index(("build", "openblas"))
        others = [c[2] for c in self.calls[:first_own] if c[0] == "verify"]
        self.assertEqual(others, [["4"]], "the other arm is verified on the rehearsal's grid only")
        self.assertIn(["4", "8"], [c[2] for c in self.calls[first_own:] if c[0] == "verify"],
                      "this arm's own verify stays full")

    def test_the_rehearsal_covers_both_axes_once_per_thread_row(self):
        self.declare([1, 2], ["0", "0-1"])
        campaign = self.root / "benchmarks/campaign.yaml"
        data = yaml.safe_load(campaign.read_text())
        data["measured"]["order_env"] = "FIXTURE_ORDER"
        campaign.write_text(yaml.safe_dump(data, sort_keys=False))
        path = self.root / test_toolkit.SUITE_REL
        suite = yaml.safe_load(path.read_text())
        suite["runs"][0].update(dtypes=["f64", "c64"], order=["c", "f"])
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        descriptor.set_root(self.root)
        seen = []

        def process(args, **kwargs):
            done = self.process(args, **kwargs)
            if "--dtype" in args:
                order = kwargs["env"].get("FIXTURE_ORDER")
                if "run" in args:
                    seen.append(tuple(args[args.index(flag) + 1]
                                      for flag in ("--threads", "--family", "--dtype")) + (order,))
                if "--csv" in args:
                    csv_path = pathlib.Path(args[args.index("--csv") + 1])
                    header, *rows = csv_path.read_text().splitlines()
                    csv_path.write_text("\n".join([f"{header},order", *(f"{row},{order}" for row in rows)]) + "\n")
            return done

        with mock.patch.object(subprocess, "run", process):
            code, err = self.record("--rehearse-only")
        self.assertEqual(code, 0, err)
        self.assertCountEqual(seen, [(t, f, d, "c") for t in ("1", "2")
                                     for f, d in (("mul", "f64"), ("solve", "c64"))])

    def test_an_exact_selection_covers_every_family_and_dtype(self):
        cells = [{"regime": "r", "family": family, "dtype": dtype, "order": order, "shape": "4", "threads": 1}
                 for family, dtypes in (("a", ("f64", "c64")), ("b", ("c64",)))
                 for dtype in dtypes for order in ("c", "f")]
        kept = {(c["family"], c["dtype"], c["order"]) for c in record_run.rehearsal_cells(cells)}
        self.assertEqual(kept, {("a", "f64", "c"), ("a", "f64", "f"), ("b", "c64", "c"), ("b", "c64", "f")})

    def test_repeated_regime_with_two_dtypes_stops_at_rehearsal_not_after_timing(self):
        campaign = self.root / "benchmarks/campaign.yaml"
        data = yaml.safe_load(campaign.read_text())
        data["timing"] = {"version": 2, "reps": 5, "aa": 3, "prime_ms": 500}
        campaign.write_text(yaml.safe_dump(data, sort_keys=False))
        path = self.root / test_toolkit.SUITE_REL
        suite = yaml.safe_load(path.read_text())
        suite["family_groups"] = {"g1": ["mul"], "g2": ["solve"]}
        suite["runs"][0]["dtypes"] = ["f64", "c64"]
        suite["runs"][0]["populations"] = [
            {"regime": "small", "groups": ["g1"], "n": ["4", "8"], "batch": [1]},
            {"regime": "small", "groups": ["g2"], "n": ["4", "8"], "batch": [1]},
        ]
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        descriptor.set_root(self.root)
        (self.root / "fixturebench").write_text("binary\n")
        self.patch(record_run, "toolkit_identity", mock.Mock(return_value={
            "commit": self.original["library"]["commit"], "dirty": False,
            "measured_path": str(test_toolkit.TOOLKIT)}))
        code, err = self.record("--no-publish")
        self.assertIsInstance(code, str, f"expected rehearsal refusal, got code={code!r}\n{err}")
        self.assertIn("rehearsal failed at step 'validate_run'", code)
        # Verify files no longer collide, but v2 still expects a full regime/thread group per timing CSV.
        self.assertIn("v2 timing evidence: run0-small-1t-p0.csv: missing, unexpected or status-changed timed cells",
                      code)
        self.assertEqual(self.timed_calls(), [], "no real cell should be timed before rehearsal fails")

    def test_rehearsal_groups_families_sharing_dtype_batch_and_shape_into_one_process(self):
        campaign = self.root / "benchmarks/campaign.yaml"
        data = yaml.safe_load(campaign.read_text())
        data["measured"]["order_env"] = "FIXTURE_ORDER"
        campaign.write_text(yaml.safe_dump(data, sort_keys=False))
        path = self.root / test_toolkit.SUITE_REL
        suite = yaml.safe_load(path.read_text())
        suite["family_groups"] = {
            "wide": ["f1", "f2", "f3", "f4", "f5", "f6"],
            "mid": ["f1", "f2", "f3", "f4"],
            "one": ["f1"],
        }
        suite["runs"][0]["dtypes"] = ["f64", "c64"]
        suite["runs"][0]["order"] = ["c", "f"]
        suite["runs"][0]["populations"] = [
            {"regime": "small", "groups": ["wide"], "n": ["4", "8"], "batch": [1]},
            {"regime": "medium", "groups": ["mid"], "n": ["16", "32"], "batch": [1]},
            {"regime": "single", "groups": ["one"], "n": ["4", "8"], "batch": [4]},
        ]
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        descriptor.set_root(self.root)
        verify_invocations = []
        run_invocations = []

        def process(args, **kwargs):
            done = self.process(args, **kwargs)
            if "--dtype" in args:
                order = kwargs["env"].get("FIXTURE_ORDER")
                entry = (
                    args[args.index("--regime") + 1] if "--regime" in args else None,
                    args[args.index("--family") + 1].split(","),
                    args[args.index("--dtype") + 1].split(","),
                    args[args.index("--n") + 1].split(","),
                    args[args.index("--batch") + 1],
                    order,
                )
                if "verify" in args:
                    verify_invocations.append(entry)
                elif "run" in args:
                    run_invocations.append(entry)
                if "--csv" in args:
                    csv_path = pathlib.Path(args[args.index("--csv") + 1])
                    header, *rows = csv_path.read_text().splitlines()
                    csv_path.write_text("\n".join([f"{header},order", *(f"{row},{order}" for row in rows)]) + "\n")
            return done

        with mock.patch.object(subprocess, "run", process):
            code, err = self.record("--rehearse-only")
        self.assertEqual(code, 0, err)
        # Rehearsal process counts per pass:
        # small (6 families, 2 dtypes) -> 2 processes (5 families in f64, 1 in c64)
        # medium (4 families, 2 dtypes) -> 2 processes (3 families in f64, 1 in c64)
        # single (1 family, 2 dtypes) -> 1 process (1 family, f64+c64)
        # Total: 5 processes per pass instead of 12 (6 + 4 + 2).
        self.assertEqual(len(run_invocations), 5, run_invocations)
        self.assertEqual(len(verify_invocations), 5, verify_invocations)
        # Every population still covers all of its families and both dtypes on its smallest shape/batch.
        by_regime = {}
        for regime, families, dtypes_used, shapes, batch, order in run_invocations:
            by_regime.setdefault(regime, []).append((families, dtypes_used, shapes, batch, order))
        self.assertEqual(len(by_regime["small"]), 2)
        self.assertEqual({f for fams, *_ in by_regime["small"] for f in fams},
                         {"f1", "f2", "f3", "f4", "f5", "f6"})
        self.assertEqual({d for _, ds, *_ in by_regime["small"] for d in ds}, {"f64", "c64"})
        self.assertEqual(len(by_regime["medium"]), 2)
        self.assertEqual({f for fams, *_ in by_regime["medium"] for f in fams}, {"f1", "f2", "f3", "f4"})
        self.assertEqual({d for _, ds, *_ in by_regime["medium"] for d in ds}, {"f64", "c64"})
        self.assertEqual(len(by_regime["single"]), 1)
        self.assertEqual(by_regime["single"][0], (["f1"], ["f64", "c64"], ["4"], "4", "c"))

    def test_rehearsal_job_commands_for_unnamed_vendor_arms_pass_the_real_recorder(self):
        self.declare_two_vendor_arms()
        spec = submit.JobSpec(profile="fixture-cpu", suites=("fixture-kernels",),
                              rehearsal_job=True)
        declared = {"fixture-kernels": {
            "arms": ["openblas", "mkl"],
            "arm_kinds": {"openblas": "vendor", "mkl": "vendor"},
            "arm_threads": {"openblas": [1], "mkl": [1]},
            "threads": [1],
        }}
        specs = submit._rehearsal_job_specs(spec, declared)
        self.assertEqual(len(specs), 2)
        commands = [" ".join(shlex.split(item.wrap)) for item in specs]
        self.assertTrue(any("--vendor openblas --rehearse-only" in cmd for cmd in commands), commands)
        self.assertTrue(any("--vendor mkl --rehearse-only" in cmd for cmd in commands), commands)
        for item in specs:
            argv = shlex.split(item.wrap)
            args = argv[argv.index("campaign_toolkit.record_run") + 1:]
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = record_run.main(args, root=self.root)
            self.assertEqual(code, 0, err.getvalue())
        arms = sorted(path.parent.name for path in
                      (self.root / "target" / "rehearsals").rglob("*.json"))
        self.assertEqual(arms, ["mkl", "openblas"])

    def test_rehearsal_job_command_for_fixture_external_passes_the_real_recorder(self):
        provider_json = self.root / "pins" / "external-providers.json"
        spec = submit.JobSpec(profile="fixture-cpu", suites=("fixture-external",),
                              external_provider_json=str(provider_json), rehearsal_job=True)
        declared = {"fixture-external": {"arms": [], "arm_kinds": {}, "threads": [1]}}
        specs = submit._rehearsal_job_specs(spec, declared)
        self.assertEqual(len(specs), 1)
        command = " ".join(shlex.split(specs[0].wrap))
        self.assertIn(f"--external-provider-json {provider_json}", command)
        argv = shlex.split(specs[0].wrap)
        args = argv[argv.index("campaign_toolkit.record_run") + 1:]
        err = io.StringIO()
        with (mock.patch.dict(os.environ, {"FIXTURE_EXT_ROOT": "/opt/fixture-ext"}),
              contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO())):
            code = record_run.main(args, root=self.root)
        self.assertEqual(code, 0, err.getvalue())
        records = sorted((self.root / "target" / "rehearsals").rglob("*.json"))
        self.assertEqual(len(records), 1, records)
        record = json.loads(records[0].read_text())
        self.assertEqual(record["suite_id"], "fixture-external")
        self.assertEqual(record["arms"], [])
        self.assertEqual(record["threads"], [1])

    def test_a_later_arm_disagreeing_across_implementations_leaves_no_arm_timed(self):
        reference = self.root / "reference"
        reference.mkdir()
        (reference / "verify-small-1t.csv").write_text("regime\n")
        self.declare_two_vendor_arms(verify={"arms": [{"name": "this"}, {"name": "ref", "verify_dir": "reference"}]})
        self.patch(record_run.diagnostics, "compare_arms", mock.Mock(return_value={"ok": False}))
        self.patch(record_run.diagnostics, "format_failures", mock.Mock(return_value="mkl disagrees with ref"))
        for extra in (("--vendor", "openblas"), ("--vendor", "mkl", "--rehearse-only")):
            with self.subTest(extra=extra):
                code, err = self.record(*extra)
                self.assertIn("mkl disagrees with ref", code, err)
                self.assertEqual([c for c in self.calls if c[0] == "run"], [])

    def test_a_partial_measurement_that_is_refused_is_never_marked_measured(self):
        self.declare([1, 2], ["0", "0-1"])

        def process(args, **kwargs):
            done = self.process(args, **kwargs)
            if ("run" in args and "--csv" in args and "rehearsal-" not in args[args.index("--csv") + 1]
                    and args[args.index("--threads") + 1] == "2"):
                done.returncode = 1
            return done

        def broken(path, manifest, errors):
            if "8" in manifest["run_spec"]["populations"][0]["n"]:
                errors.append("broken validator")

        with mock.patch.object(validate_run, "check_result_rows", broken):
            with mock.patch.object(subprocess, "run", process):
                code, err = self.record()
            self.assertEqual(code, 1, err)
            self.assertIn("the measurement is incomplete", err)
            self.assertNotIn("accept_run", err)
            (run,) = self.runs()
            self.assertEqual(len(yaml.safe_load((run / "run.yaml").read_text())["failed_cells"]), 1)
            self.assertFalse((run / "STATE").exists())
            self.assertEqual(self.dry_run("--suite", "fixture-kernels", "--threads", "2")[0], 0,
                             "a retry of the failed row is not blocked")
            self.assertEqual(self.dry_run("--suite", "fixture-kernels", "--threads", "1")[0], 1,
                             "the row that was measured is")
            # Neither a later acceptance nor bench_ram.sh's marking turns it into a complete one.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(accept_run.main([str(run)], root=self.root), 1)
                self.assertEqual(run_state.main([str(run), "publish_report", "refused"]), 1)
        self.assertFalse((run / "STATE").exists())
        self.assertFalse((run / "acceptance.json").exists())

    def test_accept_run_refuses_a_run_that_names_no_measuring_commit(self):
        run = self._record_not_accepted()
        manifest = yaml.safe_load((run / "run.yaml").read_text())
        self.assertEqual(manifest.pop("measured_toolkit_commit"), run_state.toolkit_commit())
        del manifest["rehearsal"]["toolkit_commit"]
        (run / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        state = run_state.read_state(run)
        run_state.write_state(run, dict(state, toolkit_commit=None))
        self.assertIsNotNone(run_state.toolkit_commit())  # the accepting commit is not the missing one
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(accept_run.main([str(run)], root=self.root), 1)
        self.assertIn("measured_toolkit_commit", err.getvalue())
        self.assertTrue((run / "STATE").exists())
        self.assertFalse((run / "acceptance.json").exists())

    def test_recording_without_a_toolkit_revision_stops_before_anything_is_built_or_timed(self):
        self.patch(run_state, "toolkit_commit", mock.Mock(return_value=None))
        code, _ = self.record()
        self.assertIn("nothing was built or timed", code)
        self.assertEqual(self.calls, [])
        record_run.build.assert_not_called()

    def age_fixture_runs(self):
        """Move the campaign's two committed runs to another revision, so only this test's runs repeat."""
        for rel in (test_toolkit.RUN_A_REL, test_toolkit.RUN_B_REL):
            path = self.root / rel / "run.yaml"
            manifest = yaml.safe_load(path.read_text())
            manifest["library"]["commit"] = "f" * 40
            path.write_text(yaml.safe_dump(manifest, sort_keys=False))

    def dry_run(self, *extra):
        """`campaign-submit --dry-run` with its scan of saved runs really executed on this campaign."""
        self.age_fixture_runs()
        payload = test_submit.make_resolve_payload({"workdir": str(self.root), "python": sys.executable})
        payload["library_dir"] = str(self.checkout)
        cluster = test_submit.FakeCluster(resolve_payload=payload)

        def ssh(cmd):
            if "ctk-saved-runs" not in cmd[-1]:
                return cluster.ssh_runner(cmd)
            done = REAL_SUBPROCESS_RUN(cmd[-1], shell=True, capture_output=True, text=True)
            return submit.CommandResult(done.returncode, done.stdout, done.stderr)

        out, err = io.StringIO(), io.StringIO()
        args = test_submit.base_cli_args()
        for option in ("--suite", "--threads", "--rev"):
            if option in extra and option in args:
                i = args.index(option)
                del args[i:i + 2]
        args.extend(extra)
        args[args.index("--profile") + 1] = "fixture-cpu"
        args[args.index("--arm") + 1] = "openblas"
        code = submit.main(["--dry-run", *args], ssh_runner=ssh, sbatch_runner=cluster.sbatch_runner,
                           stdout=out, stderr=err)
        self.assertEqual(cluster.sbatch_calls, [])
        return code, out.getvalue() + err.getvalue()

    def test_a_refusal_after_timing_keeps_everything_blocks_a_repeat_and_is_accepted_later(self):
        # A defect only the full grid shows (shape 8), so the rehearsal (shape 4) cannot find it.
        def broken(path, manifest, errors):
            if "8" in manifest["run_spec"]["populations"][0]["n"]:
                errors.append("broken validator")

        with mock.patch.object(validate_run, "check_result_rows", broken):
            code, err = self.record()
        self.assertEqual(code, 79)
        (run,) = self.runs()
        self.assertEqual((run / "STATE").read_text().splitlines()[0], "STATE: measured-not-accepted")
        state = run_state.read_state(run)
        self.assertEqual((state["step"], state["suite_id"], state["arm"], state["profile"], state["threads"]),
                         ("validate_run", "fixture-kernels", "openblas", "fixture-cpu", [1]))
        self.assertIn("broken validator", state["error"])
        self.assertIn(f"-m campaign_toolkit.accept_run {run}", err)
        self.assertIn("the measurement is kept", err)
        self.assertNotIn("re-run", err.lower())
        self.assertNotIn("remeasure", err.lower())
        for name in ("run.yaml", "run0-small-1t.csv", "verify-small-1t.txt", "run0-small-1t.freq.csv"):
            self.assertTrue((run / name).is_file(), name)
        measured = {p.name: p.read_bytes() for p in [run / "run.yaml", *run.glob("*.csv")]}

        code, text = self.dry_run("--suite", "fixture-kernels", "--threads", "1")
        self.assertEqual(code, 1, text)
        self.assertIn(str(run), text)
        self.assertNotIn("[would submit]", text)
        for other in (("--suite", "another-suite"), ("--threads", "64")):
            self.assertEqual(self.dry_run(*other, "--rehearsal-override", "saved-run check fixture")[0], 0,
                             other)
        code, text = self.dry_run("--suite", "fixture-kernels", "--remeasure", "the host was recalibrated")
        self.assertEqual(code, 0, text)
        self.assertIn("measuring again: the host was recalibrated", text)

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(accept_run.main([str(run)], root=self.root), 0)
        self.assertEqual({p.name: p.read_bytes() for p in [run / "run.yaml", *run.glob("*.csv")]}, measured)
        self.assertFalse((run / "STATE").exists())
        acceptance = json.loads((run / "acceptance.json").read_text())
        commit = run_state.toolkit_commit()
        self.assertIsNotNone(commit)
        self.assertEqual((acceptance["measured_toolkit_commit"], acceptance["accepting_toolkit_commit"],
                          acceptance["published"]), (commit, commit, True))
        pages = list((self.root / "result/fixture-cpu/fixture-kernels").glob("*.md"))
        self.assertTrue(any(f"{run.name}/report.md" in page.read_text() for page in pages))
        code, text = self.dry_run("--suite", "fixture-kernels")
        self.assertEqual(code, 1, text)
        self.assertNotIn("measured-not-accepted:", text)
        self.assertIn(f"already measured in {run}", text)

    def test_submit_refuses_a_measured_row_for_the_same_suite_cell_host_and_revision(self):
        code, err = self.record()
        self.assertEqual(code, 0, err)
        (run,) = self.runs()
        rev = self.original["library"]["commit"]
        measured = ("--suite", "fixture-kernels", "--cell", "small/mul/8/f64/-/1")
        line = (f"small/mul/8/f64/-/1T  already measured in {run} (suite fixture-kernels, arm openblas, "
                f"host fixture-cpu, rev {rev[:12]})")

        out, errors = self.dry_run_streams(*measured)
        self.assertEqual([row for row in out.splitlines() if row.startswith("[skipped]")], [f"[skipped] {line}"])
        self.assertIn("nothing is submitted (1 measured row(s) skipped", errors)
        self.assertNotIn("[would submit]", out)

        code, text = self.dry_run(*measured, "--remeasure", "new kernel")
        self.assertEqual(code, 0, text)
        self.assertIn(f"[remeasure] {line}", text)
        self.assertIn("[would submit]", text)

        for unmeasured in (("--suite", "another-suite"), ("--cell", "small/mul/16/f64/-/1"),
                           ("--threads", "64"), ("--rev", "0123456789")):
            suite = () if unmeasured[0] == "--suite" else ("--suite", "fixture-kernels")
            code, text = self.dry_run(*suite, *unmeasured, "--rehearsal-override", "saved-run check fixture")
            self.assertEqual(code, 0, (unmeasured, text))
            self.assertNotIn("already measured", text)
        self.assertEqual(self.dry_run(*measured, "--rev", rev[:9])[0], 1)
        self.assertEqual(self.dry_run(*measured, "--rev", "main")[0], 2)

    def test_accept_run_refuses_while_the_validation_error_is_still_reproduced(self):
        def broken(path, manifest, errors):
            errors.append("broken validator")

        run = self._record_not_accepted()
        rows = {p.name: p.read_bytes() for p in run.glob("*.csv")}
        with mock.patch.object(validate_run, "check_result_rows", broken):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(accept_run.main([str(run)], root=self.root), 79)
        state = run_state.read_state(run)
        self.assertEqual((state["state"], state["step"]), ("measured-not-accepted", "validate_run"))
        self.assertIn("broken validator", state["error"])
        self.assertEqual({p.name: p.read_bytes() for p in run.glob("*.csv")}, rows)
        self.assertFalse((run / "acceptance.json").exists())

    def test_a_statically_linked_openblas_arm_records_its_linkage(self):
        record_run.vendor_identity.return_value = {"vendor.name": "openblas", "vendor.linkage": "static"}
        code, err = self.record("--vendor", "openblas", "--job-arms", "openblas")
        self.assertEqual(code, 0, err)
        (run,) = self.runs()
        manifest = yaml.safe_load((run / "run.yaml").read_text())
        self.assertEqual((manifest["vendor"]["name"], manifest["vendor"]["linkage"]), ("openblas", "static"))
        self.assertEqual(manifest["rehearsal"]["arm"], "openblas")

    def dry_run_streams(self, *extra):
        streams = []
        real = submit.main

        def spy(argv, **kwargs):
            code = real(argv, **kwargs)
            streams.extend((kwargs["stdout"].getvalue(), kwargs["stderr"].getvalue()))
            return code

        with mock.patch.object(submit, "main", spy):
            self.assertEqual(self.dry_run(*extra)[0], 1)
        return streams

    def _record_not_accepted(self):
        def broken(path, manifest, errors):
            if "8" in manifest["run_spec"]["populations"][0]["n"]:
                errors.append("broken validator")

        with mock.patch.object(validate_run, "check_result_rows", broken):
            code, err = self.record()
        self.assertEqual(code, 79, err)
        data_runs = sorted((descriptor.current().data_dir / "fixture-cpu" / "fixture-kernels").glob("*-r"))
        self.assertEqual(len(data_runs), 1, data_runs)
        return data_runs[0]

    def _prepare_local_submit_fixture(self):
        (self.root / "bin").mkdir(exist_ok=True)
        # `true` is /usr/bin/true on macOS; `copy`, not `copy2`: its protected file flags cannot be copied.
        shutil.copy(shutil.which("true"), self.root / "bin" / "bench")
        if shutil.which("ldd") is None:
            fake_ldd = self.root / "bin" / "ldd"
            fake_ldd.write_text("#!/bin/sh\necho 'libc.so.6 => /lib/libc.so.6'\n")
            fake_ldd.chmod(0o755)
        for base in (self.root, self.checkout):
            pinned = base / "benchmarks" / "scripts" / "pinned.sh"
            pinned.parent.mkdir(parents=True, exist_ok=True)
            pinned.write_text("#!/usr/bin/env bash\n# boundary-protocol: b1\n")
        (self.root / "job.sbatch").write_text("#!/bin/sh\n")

    def _local_submit_dry_run(self, *extra, cwd):
        from campaign_toolkit import rehearsal
        rehearsal.make_record(
            self.root, profile="fixture-cpu", suite_id="fixture-kernels", arm="openblas",
            threads=[1, 2, 4, 8, 16, 64],
            revisions={"library": self.original["library"]["commit"]},
            toolkit_commit=run_state.toolkit_commit(),
        )
        env = dict(os.environ)
        env["PATH"] = f"{self.root / 'bin'}{os.pathsep}{env.get('PATH', '')}"

        def runner(cmd):
            done = REAL_SUBPROCESS_RUN(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
            return submit.CommandResult(done.returncode, done.stdout, done.stderr)

        self.age_fixture_runs()
        sbatch_calls = []

        def sbatch(cmd):
            sbatch_calls.append(cmd)
            return submit.CommandResult(0, "999\n", "")

        out, err = io.StringIO(), io.StringIO()
        code = submit.main(
            [
                "--dry-run", "--local", "--class", "A",
                "--python", sys.executable,
                "--no-mkl",
                "--binary", "bin/bench",
                "--profile", "fixture-cpu",
                "--script", "job.sbatch",
                *extra,
            ],
            ssh_runner=runner,
            sbatch_runner=sbatch,
            stdout=out,
            stderr=err,
        )
        self.assertEqual(sbatch_calls, [])
        return code, out.getvalue() + err.getvalue()

    def test_documented_multi_arm_loop_records_each_arm_and_stops_at_the_first_failure(self):
        readme = (test_toolkit.TOOLKIT / "README.md").read_text()
        blocks = re.findall(r"```bash\n(.*?)```", readme, flags=re.S)
        loop = next((b for b in blocks if "for arm in" in b), None)
        self.assertIsNotNone(loop, "README.md must document the multi-arm recording loop")
        self.assertNotIn("--rehearse-only", loop, "an ordinary recording preflights the other arms itself")
        snippet = loop

        stub_script = (
            "import os, sys\n"
            "assert sys.argv[1:3] == ['fixture-cpu', 'fixture-kernels'], sys.argv\n"
            "assert sys.argv[sys.argv.index('--job-arms') + 1] == 'mkl,aocl', sys.argv\n"
            "arm = sys.argv[sys.argv.index('--vendor') + 1]\n"
            "with open(os.environ['CALL_LOG'], 'a') as fh:\n"
            "    fh.write(arm + '\\n')\n"
            "sys.exit(1 if arm == os.environ.get('FAIL_ARM') else 0)\n"
        )

        for fail_arm, expected_rc, expected_calls in (
            ("mkl", 1, ["mkl"]),
            ("aocl", 1, ["mkl", "aocl"]),
            ("", 0, ["mkl", "aocl"]),
        ):
            with self.subTest(fail_arm=fail_arm or "none"):
                with tempfile.TemporaryDirectory(prefix="multi-arm-loop-") as tmp:
                    tmp_path = pathlib.Path(tmp)
                    (tmp_path / "scripts").mkdir()
                    (tmp_path / "scripts" / "record_run.py").write_text(stub_script)
                    log_path = tmp_path / "calls.log"
                    env = {"PATH": f"{pathlib.Path(sys.executable).parent}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                           "CALL_LOG": str(log_path), "FAIL_ARM": fail_arm,
                           "profile": "fixture-cpu", "suite": "fixture-kernels"}
                    proc = REAL_SUBPROCESS_RUN(["bash", "-c", snippet], cwd=str(tmp_path), env=env,
                                               capture_output=True, text=True)
                    self.assertEqual(proc.returncode, expected_rc, proc.stderr)
                    self.assertEqual(log_path.read_text().split(), expected_calls)

    def test_submit_checks_saved_runs_when_workdir_and_campaign_are_omitted(self):
        run = self._record_not_accepted()
        self._prepare_local_submit_fixture()

        code, text = self._local_submit_dry_run(
            "--suite", "fixture-kernels", "--threads", "1",
            cwd=self.root,
        )
        self.assertEqual(code, 1, text)
        self.assertIn(str(run), text)
        self.assertNotIn("[would submit]", text)
        self.assertNotIn("not checked", text)

        code, text = self._local_submit_dry_run(
            "--suite", "fixture-kernels", "--threads", "1",
            "--remeasure", "recalibrated host",
            cwd=self.root,
        )
        self.assertEqual(code, 0, text)
        self.assertIn("measuring again: recalibrated host", text)
        self.assertIn("[would submit]", text)

    def test_submit_scans_configured_data_dir_not_workdir(self):
        campaign_path = self.root / "benchmarks" / "campaign.yaml"
        campaign = yaml.safe_load(campaign_path.read_text())
        campaign["data_dir"] = "../external-results"
        campaign_path.write_text(yaml.safe_dump(campaign, sort_keys=False))
        descriptor.set_root(self.root)

        run = self._record_not_accepted()
        self.assertFalse(run.is_relative_to(self.root), f"expected {run} outside {self.root}")
        self._prepare_local_submit_fixture()

        # A stray STATE file inside workdir (outside configured data_dir) must not be scanned.
        decoy = self.root / "unrelated" / "decoy-run"
        decoy.mkdir(parents=True)
        run_state.write_state(decoy, {
            "state": run_state.MEASURED_NOT_ACCEPTED,
            "step": "validate_run",
            "error": "decoy",
            "suite_id": "fixture-kernels",
            "arm": "openblas",
            "profile": "fixture-cpu",
            "threads": [1],
            "toolkit_commit": run_state.toolkit_commit(),
            "publish": True,
            "recorded_at": run_state.now(),
        })

        code, text = self._local_submit_dry_run(
            "--workdir", str(self.root),
            "--suite", "fixture-kernels", "--threads", "1",
            cwd=self.root.parent,
        )
        self.assertEqual(code, 1, text)
        self.assertIn(str(run), text)
        self.assertNotIn("decoy-run", text)
        self.assertNotIn("[would submit]", text)

        code, text = self._local_submit_dry_run(
            "--workdir", str(self.root),
            "--suite", "fixture-kernels", "--threads", "1",
            "--remeasure", "recalibrated host",
            cwd=self.root.parent,
        )
        self.assertEqual(code, 0, text)
        self.assertIn("measuring again: recalibrated host", text)
        self.assertNotIn("decoy-run", text)

        # Once the real saved run is cleared, the decoy inside workdir does not block submission.
        (run / run_state.STATE_FILE).unlink()
        code, text = self._local_submit_dry_run(
            "--workdir", str(self.root),
            "--suite", "fixture-kernels", "--threads", "1",
            cwd=self.root.parent,
        )
        self.assertEqual(code, 1, text)
        self.assertIn(f"already measured in {run}", text)
        self.assertNotIn("decoy-run", text)
        self.assertNotIn("[would submit]", text)

    def test_accept_run_records_installed_git_revision_and_refuses_untracked_install(self):
        run = self._record_not_accepted()
        # Place the simulated site-packages inside the campaign Git checkout to also verify that
        # an enclosing repo is not mistaken for the toolkit's own checkout.
        site_packages = self.root / ".venv" / "lib" / "python" / "site-packages"
        dist_info = site_packages / "campaign_toolkit-0.1.0.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: campaign-toolkit\nVersion: 0.1.0\n")
        (dist_info / "direct_url.json").write_text(json.dumps({
            "url": "file:///tmp/campaign_toolkit-0.1.0-py3-none-any.whl",
            "archive_info": {"hash": "sha256=" + "0" * 64},
        }))

        with mock.patch.object(run_state, "TOOLKIT_ROOT", site_packages):
            self.assertIsNone(run_state.toolkit_commit())
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = accept_run.main([str(run)], root=self.root)
            self.assertEqual(code, 1, err.getvalue())
            self.assertIn("Git checkout", err.getvalue())
            self.assertIn("direct_url.json", err.getvalue())
            self.assertFalse((run / run_state.ACCEPTANCE_FILE).exists())
            self.assertTrue((run / run_state.STATE_FILE).exists())

            pinned_rev = "0123456789abcdef0123456789abcdef01234567"
            (dist_info / "direct_url.json").write_text(json.dumps({
                "url": "https://github.com/tensor4all/campaign-toolkit",
                "vcs_info": {"vcs": "git", "commit_id": pinned_rev, "requested_revision": pinned_rev},
            }))
            self.assertEqual(run_state.toolkit_commit(), pinned_rev)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = accept_run.main([str(run)], root=self.root)
            self.assertEqual(code, 0)

        self.assertFalse((run / run_state.STATE_FILE).exists())
        acceptance = json.loads((run / run_state.ACCEPTANCE_FILE).read_text())
        self.assertEqual(acceptance["accepting_toolkit_commit"], pinned_rev)
        self.assertEqual(acceptance["measured_toolkit_commit"], run_state.toolkit_commit())
        self.assertTrue(acceptance["published"])


class CheckoutHeadWithoutGitTest(unittest.TestCase):
    def test_linked_worktree_on_branch_resolves_head_without_git(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="linked-worktree-")).resolve()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        env = dict(
            os.environ,
            HOME=str(tmp),
            GIT_AUTHOR_NAME="fixture",
            GIT_AUTHOR_EMAIL="fixture@example.invalid",
            GIT_COMMITTER_NAME="fixture",
            GIT_COMMITTER_EMAIL="fixture@example.invalid",
        )
        main = tmp / "main"
        main.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=main, env=env, check=True)
        (main / "file").write_text("fixture\n")
        subprocess.run(["git", "add", "file"], cwd=main, env=env, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "fixture"], cwd=main, env=env, check=True)
        worktree = tmp / "linked"
        subprocess.run(["git", "worktree", "add", "-q", "-b", "feature", str(worktree)],
                       cwd=main, env=env, check=True)
        expected = subprocess.run(["git", "rev-parse", "HEAD"], cwd=worktree, env=env,
                                  check=True, capture_output=True, text=True).stdout.strip()
        self.assertTrue((worktree / ".git").is_file())
        empty_bin = tmp / "empty-bin"
        empty_bin.mkdir()
        with mock.patch.dict(os.environ, {"PATH": str(empty_bin)}):
            self.assertEqual(run_state._checkout_head_without_git(worktree), expected)
            with mock.patch.object(run_state, "TOOLKIT_ROOT", worktree):
                self.assertEqual(run_state.toolkit_commit(), expected)


if __name__ == "__main__":
    unittest.main()
