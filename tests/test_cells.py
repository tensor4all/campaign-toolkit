"""Exact cell selector tests (fixed fixture inputs, no real timing)."""
import contextlib
import csv
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml


ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from campaign_toolkit import campaign, cells, descriptor, frequency, record_run, submit_chain, validate_run  # noqa: E402
from tests.frequency_fixture import patch_frequency  # noqa: E402

FIXTURE = ROOT / "tests/fixture"
SUITE_REL = "benchmarks/suites/fixture-kernels.yaml"
RUN_A_REL = "data/results/fixture-cpu/fixture-kernels/20260101T000000Z"


def git(cwd, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
               GIT_COMMITTER_NAME="fixture", GIT_COMMITTER_EMAIL="fixture@example.invalid")
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


class SelectorUnitTest(unittest.TestCase):
    def test_parse_exact_cells_json_file_pairs_and_shorthand(self):
        self.assertEqual(cells.parse_selector(["small/mul/4/f64/c/1T"]), [{
            "regime": "small", "family": "mul", "shape": "4", "dtype": "f64",
            "order": "c", "threads": 1,
        }])
        pairs = cells.parse_selector(["regime=small,family=mul,shape=4,dtype=f64,order=-,threads=4"])
        self.assertEqual(pairs[0]["order"], "")
        self.assertEqual(pairs[0]["threads"], 4)
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        path = tmp / "cells.json"
        path.write_text(json.dumps({"cells": [{
            "regime": "small", "family": "solve", "shape": "8", "dtype": "c64",
            "order": "f", "threads": "8T",
        }]}))
        self.assertEqual(cells.parse_selector([str(path)])[0]["threads"], 8)

    def test_parse_long_inline_json_list_without_filesystem_probe(self):
        inline = json.dumps([
            {"regime": "small", "family": family, "shape": shape, "dtype": "f64",
             "order": "c", "threads": 1}
            for family, shape in (("mul", "4"), ("solve", "8"), ("dot", "16"))
        ])
        self.assertGreater(len(inline), 255)
        parsed = cells.parse_selector([inline])
        self.assertEqual(
            [(c["family"], c["shape"]) for c in parsed],
            [("mul", "4"), ("solve", "8"), ("dot", "16")])

    def test_declared_cells_and_exact_subset_over_six_axes(self):
        suite = {
            "family_groups": {"core": ["mul", "solve"]},
            "runs": [{
                "threads": [1, 4],
                "dtypes": ["f64", "c64"],
                "order": ["c", "f"],
                "engines": ["algo"],
                "populations": [{"regime": "small", "groups": ["core"],
                                 "n": ["4", "8"], "batch": [1]}],
            }],
        }
        declared = cells.declared_cells(suite, None, "fixture-cpu")
        self.assertEqual(len(declared), 2 * 2 * 2 * 2 * 2)
        requested = cells.parse_selector([
            "small/mul/4/c64/f/4T",
            "small/solve/8/f64/c/1",
        ])
        chosen = cells.select_cells(requested, declared)
        self.assertEqual([cells.cell_key(c) for c in chosen], [
            ("small", "mul", "4", "c64", "f", "4"),
            ("small", "solve", "8", "f64", "c", "1"),
        ])
        with self.assertRaisesRegex(cells.CellSelectionError, "not declared"):
            cells.select_cells(cells.parse_selector(["small/mul/16/f64/c/1"]), declared)

    def test_shape_identity_is_shared_between_filtering_and_evidence(self):
        from campaign_toolkit import timing_evidence
        scalar_gemm = {
            "regime": "small", "family": "gemm", "shape": "4", "dtype": "f64",
            "order": "", "threads": 1, "batch": 1,
        }
        row = {
            "regime": "small", "family": "gemm", "dtype": "f64", "order": "",
            "m": "4", "n": "4", "k": "4", "batch": "1", "threads": "1",
        }
        self.assertTrue(cells.row_matches(scalar_gemm, row))
        evidence = timing_evidence.expected_cells({
            "run_spec": {"cells": [scalar_gemm], "engines": ["algo"]},
            "threads": {"counts": [1]},
        })
        self.assertIn(("small", "gemm", "f64", "", "4", "4", "4", "1", "algo", "1"),
                      evidence)
        square = {
            "regime": "small", "family": "mul", "shape": "4x4", "dtype": "f64",
            "order": "", "threads": 1, "batch": 1,
        }
        square_row = {
            "regime": "small", "family": "mul", "dtype": "f64", "order": "",
            "m": "4", "n": "4", "k": "", "batch": "1", "threads": "1",
        }
        self.assertTrue(cells.row_matches(square, square_row))
        self.assertEqual({cell[4:7] for cell in timing_evidence.expected_cells({
            "run_spec": {"cells": [square], "engines": ["algo"]},
            "threads": {"counts": [1]},
        })}, {("4", "4", "")})

        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        part = tmp / "part.csv"
        fields = ["regime", "family", "dtype", "order", "m", "n", "k", "batch",
                  "row", "threads", "status", "note"]
        with part.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow(row | {"row": "algo", "status": "ok", "note": ""})
            writer.writerow(row | {"row": "algo", "n": "8", "status": "ok", "note": ""})
        dest = tmp / "dest.csv"
        self.assertTrue(record_run._merge_csv_parts([part], dest, [scalar_gemm]))
        with dest.open(newline="") as handle:
            kept = list(csv.DictReader(handle))
        self.assertEqual(len(kept), 1)
        self.assertEqual((kept[0]["family"], kept[0]["m"], kept[0]["n"], kept[0]["k"]),
                         ("gemm", "4", "4", "4"))

    def test_timing_evidence_expands_only_recorded_cells(self):
        manifest = {
            "run_spec": {
                "cells": [
                    {"regime": "small", "family": "mul", "shape": "4", "dtype": "f64",
                     "order": "", "threads": 1},
                ],
                "engines": ["algo", "blas"],
                "populations": [{"regime": "small", "families": ["mul"], "n": ["4"], "batch": [1]}],
                "dtypes": ["f64"],
            },
            "threads": {"counts": [1]},
        }
        from campaign_toolkit import timing_evidence
        expected = timing_evidence.expected_cells(manifest)
        self.assertEqual(len(expected), 2)
        self.assertTrue(all(cell[0] == "small" and cell[1] == "mul" for cell in expected))

    def test_group_for_invocation_combines_exact_cartesian_slices(self):
        # Families sharing dtype, batch and shape combine into one process; differing shapes stay split.
        selected = [
            {"regime": "r", "family": "f1", "dtype": "f64", "shape": "4", "batch": 1, "threads": 1},
            {"regime": "r", "family": "f2", "dtype": "c64", "shape": "4", "batch": 1, "threads": 1},
            {"regime": "r", "family": "f3", "dtype": "f64", "shape": "4", "batch": 1, "threads": 1},
            {"regime": "r", "family": "f4", "dtype": "f64", "shape": "8", "batch": 1, "threads": 1},
        ]
        self.assertEqual(cells.group_for_invocation(selected), [
            {"families": ["f1", "f3"], "dtypes": ["f64"], "batch": 1, "shapes": ["4"]},
            {"families": ["f2"], "dtypes": ["c64"], "batch": 1, "shapes": ["4"]},
            {"families": ["f4"], "dtypes": ["f64"], "batch": 1, "shapes": ["8"]},
        ])
        # A single family across multiple dtypes with the same batch and shapes also runs in one process.
        single_family = [
            {"regime": "r", "family": "gemm", "dtype": "f32", "shape": "4", "batch": 1, "threads": 1},
            {"regime": "r", "family": "gemm", "dtype": "f64", "shape": "4", "batch": 1, "threads": 1},
            {"regime": "r", "family": "gemm", "dtype": "c32", "shape": "4", "batch": 1, "threads": 1},
            {"regime": "r", "family": "gemm", "dtype": "c64", "shape": "4", "batch": 1, "threads": 1},
        ]
        self.assertEqual(cells.group_for_invocation(single_family), [
            {"families": ["gemm"], "dtypes": ["f32", "f64", "c32", "c64"], "batch": 1, "shapes": ["4"]},
        ])


class SelectorRecordTest(unittest.TestCase):
    def setUp(self):
        patch_frequency(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name) / "campaign"
        shutil.copytree(FIXTURE, self.root)
        self.checkout = self.root / "extern/fixture-rs"
        self.checkout.mkdir(parents=True)
        git(self.checkout, "init", "-q")
        (self.checkout / "README").write_text("fixture\n")
        git(self.checkout, "add", "README")
        git(self.checkout, "commit", "-q", "-m", "fixture")
        rev = git(self.checkout, "rev-parse", "HEAD")
        suite_path = self.root / SUITE_REL
        sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()
        for path in self.root.rglob("*"):
            if path.suffix in (".yaml", ".rev"):
                path.write_text(path.read_text().replace("@COMMIT@", rev).replace("@SUITE_SHA@", sha))
        descriptor.set_root(self.root)
        self.original = campaign.load(self.root / RUN_A_REL / "run.yaml")
        self.source_csv = self.root / RUN_A_REL / self.original["result_files"][0]
        self.pin = {"FIXTURE_REV": rev, "FIXTURE_DIRTY": "false",
                    "FIXTURE_DIR": str(self.checkout), "BUILD_FEATURES": "",
                    "BIN_DIR": str(self.root)}
        patcher = mock.patch.object(record_run, "ancestor_processes", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(record_run, "l3_domain", return_value={0})
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(record_run, "require_commits_on_remote")
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(record_run, "host_info", return_value=self.original["host"])
        patcher.start()
        self.addCleanup(patcher.stop)
        sysfs = pathlib.Path(self.tmp.name) / "sysfs"
        for cpu in range(8):
            cpufreq = sysfs / f"sys/devices/system/cpu/cpu{cpu}/cpufreq"
            cpufreq.mkdir(parents=True, exist_ok=True)
            (cpufreq / "scaling_cur_freq").write_text(str(3_000_000 - cpu * 1000))
        patcher = mock.patch.object(frequency, "SYSFS_ROOT", str(sysfs))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _record(self, cells_args, suite_updates=None, *, refusal=None, worker_receipt=None, **callbacks):
        if suite_updates:
            suite_path = self.root / SUITE_REL
            suite = campaign.load(suite_path)
            for key, value in suite_updates.items():
                if key == "runs0":
                    suite["runs"][0].update(value)
                else:
                    suite[key] = value
            suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))
        original = self.original
        calls = []

        def process(args, **kwargs):
            csv_name = None
            if "--csv" in args:
                csv_path = pathlib.Path(args[args.index("--csv") + 1])
                csv_name = csv_path.name
                shutil.copyfile(self.source_csv, csv_path)
                if "--threads" in args:
                    threads = args[args.index("--threads") + 1]
                    with csv_path.open(newline="") as handle:
                        reader = csv.DictReader(handle)
                        fields = reader.fieldnames
                        rows = list(reader)
                    for item in rows:
                        item["threads"] = threads
                    with csv_path.open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
            calls.append((list(args), csv_name))
            family = args[args.index("--family") + 1] if "--family" in args else ""
            return subprocess.CompletedProcess(
                args, 0, stdout=f"{family}: all comparisons within tolerance", stderr=family)

        def fake_run(args, *, sampler, env, **kwargs):
            result = process(args, env=env, **kwargs)
            if refusal and 'run' in args:
                return subprocess.CompletedProcess(args, 75, '', refusal)
            if sampler is not None and result.returncode == 0:
                sampler._pin_thread()
                sampler.take()
            return result

        patches = (
            mock.patch.object(record_run, "build", return_value=self.pin),
            mock.patch.object(record_run, "boost_state", return_value={}),
            mock.patch.object(record_run.observer_audit, "offenders", return_value=([], [], 0)),
            mock.patch.object(record_run.os, "sched_getaffinity", create=True, return_value={8}),
            mock.patch.object(record_run, "git", side_effect=lambda path, *args:
                              original["library"]["commit"] if args[0] == "rev-parse" else ""),
            mock.patch.object(record_run, "protocol_script",
                              return_value=descriptor.current().profiles_file),
            mock.patch.object(record_run, "vendor_identity", return_value={"vendor.name": "openblas"}),
            mock.patch.object(record_run.subprocess, "run", side_effect=process),
            mock.patch.object(descriptor, "run_module",
                              return_value=subprocess.CompletedProcess([], 0, "", "")),
            mock.patch.object(record_run.frequency, "run_pinned", side_effect=fake_run),
        )
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            argv = [
                "fixture-cpu", "fixture-kernels", "--label", "selected",
                "--allow-local-commits", "--no-publish", *cells_args,
            ]
            if worker_receipt is not None:
                code = submit_chain._worker(str(worker_receipt), argv)
            else:
                code = record_run.main(argv, root=self.root, **callbacks)
        run = sorted((self.root / RUN_A_REL).parent.glob("*-selected"))[-1]
        return code, run, calls

    def test_exit_75_distinguishes_before_and_after_measurement(self):
        for when in ('before', 'after'):
            row, discarded = mock.Mock(), mock.Mock()
            with self.subTest(when=when), self.assertRaisesRegex(SystemExit, 'exit 75'):
                self._record(['--cells', 'small/mul/4/f64/-/1'], on_row=row,
                             on_post_measure_discard=discarded,
                             refusal=f'pinned.sh: cpus 0 busy {when} run (attempt 1)\n')
            row.assert_not_called()
            self.assertEqual(discarded.call_count, int(when == 'after'))

    def test_submit_chain_worker_writes_measured_receipt_on_exit_75_after_run(self):
        receipt_dir = pathlib.Path(self.tmp.name) / "receipts"
        receipt_dir.mkdir(exist_ok=True)
        for job_id, when, expect_measured in (("501", "after", True), ("502", "before", False)):
            receipt = receipt_dir / f"cell-{job_id}.json"
            refusal = (
                f"pinned.sh: cpus 0 busy {when} run (attempt 1); discarding it\n"
                "pinned.sh: no valid run on cpus 0\n"
            )
            with self.subTest(when=when):
                with mock.patch.dict(os.environ, {"SLURM_JOB_ID": job_id, "CAMPAIGN_ROOT": str(self.root)}):
                    with self.assertRaisesRegex(SystemExit, "exit 75"):
                        self._record(["--cells", "small/mul/4/f64/-/1"], refusal=refusal,
                                     worker_receipt=receipt)
                observed = json.loads(receipt.read_text())
                self.assertEqual(observed["job"], job_id)
                self.assertIs(observed["row"], False)
                self.assertEqual(observed.get("measured") is True, expect_measured)

    def test_exact_non_cartesian_subset_drives_verify_and_timing_and_is_recorded(self):
        code, run, calls = self._record([
            "--cells", "small/mul/4/f64/-/1",
            "--cells", "small/solve/8/f64/-/1",
        ])
        self.assertEqual(code, 0)
        manifest = campaign.load(run / "run.yaml")
        self.assertEqual(manifest["run_spec"]["cells"], [
            {"regime": "small", "family": "mul", "shape": "4", "dtype": "f64",
             "order": "", "threads": 1},
            {"regime": "small", "family": "solve", "shape": "8", "dtype": "f64",
             "order": "", "threads": 1},
        ])
        self.assertIs(manifest["run_spec"]["covers_declared_suite"], False)
        with open(run / "run0-small-1t.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({(r["family"], r["n"]) for r in rows}, {("mul", "4"), ("solve", "8")})
        self.assertEqual(len(rows), 6)
        self.assertEqual(validate_run.validate(str(run / "run.yaml")), [])
        suite = campaign.load(self.root / SUITE_REL)
        self.assertEqual(campaign.coverage_of(suite, manifest), "partial")
        # Both verify and timing were split by family, never measuring the cross product.
        verify_calls = [args for args, _ in calls if "verify" in args]
        timing_calls = [args for args, _ in calls if "run" in args]
        self.assertEqual(len(verify_calls), 2)
        self.assertEqual(len(timing_calls), 2)
        for args in verify_calls + timing_calls:
            family = args[args.index("--family") + 1]
            shapes = args[args.index("--n") + 1]
            self.assertIn(family, ("mul", "solve"))
            self.assertNotIn(",", shapes)

    def test_two_populations_under_one_regime_reach_full_coverage(self):
        code, run, calls = self._record(
            [
                "--cells", "small/mul/4/f64/-/1",
                "--cells", "small/solve/8/f64/-/1",
            ],
            suite_updates={
                "family_groups": {"mul": ["mul"], "solve": ["solve"]},
                "runs0": {"populations": [
                    {"regime": "small", "groups": ["mul"], "n": ["4"], "batch": [1]},
                    {"regime": "small", "groups": ["solve"], "n": ["8"], "batch": [1]},
                ]},
            },
        )
        self.assertEqual(code, 0)
        manifest = campaign.load(run / "run.yaml")
        self.assertIs(manifest["run_spec"]["covers_declared_suite"], True)
        self.assertEqual(validate_run.validate(str(run / "run.yaml")), [])
        suite = campaign.load(self.root / SUITE_REL)
        self.assertEqual(campaign.coverage_of(suite, manifest), "full")

    def test_same_regime_populations_keep_distinct_verify_and_timing_artifacts(self):
        # Dtypes are suite-wide on the non-selector path; populations split by family.
        code, run, calls = self._record([], suite_updates={
            "family_groups": {"mul": ["mul"], "solve": ["solve"]},
            "runs0": {"dtypes": ["f64", "c64"], "populations": [
                {"regime": "small", "groups": ["mul"], "n": ["4"], "batch": [1]},
                {"regime": "small", "groups": ["solve"], "n": ["8"], "batch": [1]},
            ]},
        })
        self.assertEqual(code, 0)
        manifest = campaign.load(run / "run.yaml")
        for command in ("verify", "run"):
            invocations = [args for args, _ in calls if command in args]
            self.assertEqual(len(invocations), 2)
            self.assertEqual([args[args.index("--dtype") + 1] for args in invocations],
                             ["f64,c64", "f64,c64"])
        logs = manifest["guards"]["logs"]
        for prefix in ("verify-", "run0-"):
            guards = sorted(name for name in logs if name.startswith(prefix))
            self.assertEqual(len(guards), 2)
            self.assertEqual({(run / name).read_text() for name in guards}, {"mul", "solve"})
            if prefix == "verify-":
                self.assertEqual({(run / name).with_suffix(".txt").read_text().split(":")[0]
                                  for name in guards}, {"mul", "solve"})
        csvs = manifest["result_files"]
        self.assertEqual(len(csvs), 2)
        self.assertEqual(len(set(csvs)), 2)
        for name in csvs:
            self.assertTrue((run / name).is_file(), name)

    def test_verify_n_outside_exact_selection_does_not_abort_and_selection_verifies(self):
        code, run, calls = self._record(
            ["--cells", "small/mul/8/f64/-/1"],
            suite_updates={"verify": {"n": ["4"]}},
        )
        self.assertEqual(code, 0)
        verify_calls = [args for args, _ in calls if "verify" in args]
        self.assertEqual(len(verify_calls), 1)
        self.assertEqual(verify_calls[0][verify_calls[0].index("--n") + 1], "8")
        manifest = campaign.load(run / "run.yaml")
        self.assertEqual(manifest["verification"]["populations"],
                         [{"regime": "small", "shapes": ["8"]}])

    def test_verify_threads_outside_exact_selection_is_ignored(self):
        code, run, calls = self._record(
            ["--cells", "small/mul/8/f64/-/2T"],
            suite_updates={
                "runs0": {"threads": [1, 2], "cpu_sets": ["0", "0-1"]},
                "verify": {"threads": 1},
            },
        )
        self.assertEqual(code, 0)
        verify_calls = [args for args, _ in calls if "verify" in args]
        self.assertEqual(len(verify_calls), 1)
        self.assertEqual(verify_calls[0][verify_calls[0].index("--threads") + 1], "2")
        manifest = campaign.load(run / "run.yaml")
        self.assertNotIn("verification", manifest)

    def test_order_narrowed_selection_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "cannot narrow the order axis"):
            self._record(
                ["--cells", "small/mul/4/f64/c/1"],
                suite_updates={"runs0": {"order": ["c", "f"]}},
            )

    def test_selector_unknown_cell_or_combination_with_filters_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "not declared"):
            self._record(["--cells", "small/mul/16/f64/-/1"])
        with self.assertRaisesRegex(SystemExit, "cannot be combined"):
            self._record(["--cells", "small/mul/4/f64/-/1", "--threads", "1"])


if __name__ == "__main__":
    unittest.main()
