"""The rehearsal, the measured-not-accepted state, `accept_run` and the repeat guard (#186).

The recorder runs in-process against the fixture campaign with a stand-in harness: nothing is built
or measured. The stand-in writes the CSV rows its command line asks for, so the rehearsal's narrowed
grid and the real grid each produce their own evidence, and `validate_run`, `report_run`,
`publish_report` and `gen_index` run for real.
"""
import contextlib
import io
import json
import pathlib
import subprocess
import sys
import unittest
import zlib
from unittest import mock

import yaml

from campaign_toolkit import (
    accept_run, descriptor, gen_index, publish_report, record_run, report_run, run_state, submit, validate_run,
)
from tests import test_submit, test_toolkit

REAL_REHEARSE = record_run.rehearse
REAL_SUBPROCESS_RUN = subprocess.run

# ohtaka job 3257241: the declared 16T row and the same CPUs as the measured process reported them.
DECLARED_16T = "0,4,8,12,16,20,1,5,9,13,17,2,6,10,14,18"
RECORDED_16T = "0-2,4-6,8-10,12-14,16-18,20"


class RehearsalTest(unittest.TestCase):
    tearDown = test_toolkit.FixtureCampaignTest.tearDown

    def setUp(self):
        test_toolkit.FixtureCampaignTest.setUp(self)
        self.patch(record_run, "rehearse", REAL_REHEARSE)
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
            self.write_csv(pathlib.Path(args[args.index("--csv") + 1]), option("--family"), option("--n"),
                           option("--rows"), option("--threads")[0], 2)
        if "--csv" in args and "verify" not in args:
            path = pathlib.Path(args[args.index("--csv") + 1])
            threads, shapes = option("--threads")[0], option("--n")
            self.calls.append(("run", "rehearsal-" in str(path), int(threads), shapes))
            rows = option("--rows")
            turn = int(option("--rotate-rows")[0]) if "--rotate-rows" in args else 0
            self.write_csv(path, option("--family"), shapes, rows[turn:] + rows[:turn], threads,
                           int(option("--reps")[0]))
            # the CPUs the "measured process" was allowed, in the range-compressed spelling
            cpus = record_run.parse_cpu_list(args[1])
            pathlib.Path(f"{path}.affinity").write_text(
                f"observed_cpus: {record_run.format_cpu_list(cpus).replace(' ', '')}\nplacement: declared\n")
        return subprocess.CompletedProcess(args, 0, stdout="all comparisons within tolerance", stderr="")

    def write_csv(self, path, families, shapes, rows, threads, reps):
        samples = json.dumps([0.4] * reps).replace(",", ";")
        lines = [f'small,{family},f64,{n},{n},1,{row},{threads},0.4000,400.0000,ok,,"{samples.replace(";", ",")}",'
                 f'{threads},{threads}' for family in families for n in shapes for row in rows]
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

    def test_an_exact_selection_is_rehearsed_on_its_own_smallest_shape(self):
        code, err = self.record("--rehearse-only", "--cells", "small/mul/8/f64/-/1",
                                "--cells", "small/solve/8/f64/-/1")
        self.assertEqual(code, 0, err)
        self.assertEqual([c[3] for c in self.calls if c[0] == "run"], [["8"], ["8"]])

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

    def test_a_validator_refusing_one_of_four_thread_rows_is_found_by_the_rehearsal(self):
        self.declare([1, 2, 4, 8], ["0", "0-1", "0-3", "0-7"])
        self.patch(validate_run, "allocation_errors", lambda manifest:
                   ["the 8T row is refused"] if "8" in manifest["threads"]["cpu_sets"] else [])
        code, _ = self.record()
        self.assertIn("rehearsal failed at step 'validate_run'", code)
        self.assertIn("the 8T row is refused", code)
        self.assertEqual([c[2] for c in self.calls if c[0] == "run"], [1, 2, 4, 8])
        self.assertEqual(self.timed_calls(), [])

    def dry_run(self, *extra):
        """`campaign-submit --dry-run` with its scan of saved runs really executed on this campaign."""
        payload = test_submit.make_resolve_payload({"workdir": str(self.root), "python": sys.executable})
        cluster = test_submit.FakeCluster(resolve_payload=payload)

        def ssh(cmd):
            if "ctk-saved-runs" not in cmd[-1]:
                return cluster.ssh_runner(cmd)
            done = REAL_SUBPROCESS_RUN(cmd[-1], shell=True, capture_output=True, text=True)
            return submit.CommandResult(done.returncode, done.stdout, done.stderr)

        out, err = io.StringIO(), io.StringIO()
        args = test_submit.base_cli_args(*extra)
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
            self.assertEqual(self.dry_run(*other)[0], 0, other)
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
        self.assertEqual(self.dry_run("--suite", "fixture-kernels")[0], 0)


if __name__ == "__main__":
    unittest.main()
