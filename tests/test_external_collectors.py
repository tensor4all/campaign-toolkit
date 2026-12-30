"""Tests for external-collector arms (`external_collectors` / `--collector`)."""
import contextlib
import csv
import hashlib
import io
import json
import os
import pathlib
import shlex
import subprocess
import tempfile
import textwrap
import unittest
from unittest import mock

import yaml

from campaign_toolkit import (campaign, declarations, descriptor, gen_index, publish_report,
                              record_run, report_run, submit, timing_evidence, validate_run)

TOOLKIT_ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE_ROOT = TOOLKIT_ROOT / "tests" / "fixture"


def _git(directory, *args):
    return subprocess.run(["git", "-C", str(directory), *args], check=True,
                          text=True, capture_output=True).stdout.strip()


def _init_git_repo(path, files, executables=()):
    path = pathlib.Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        if rel in executables:
            target.chmod(0o755)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "init")
    return _git(path, "rev-parse", "HEAD")


FAKE_COLLECTOR = textwrap.dedent("""\
    #!/usr/bin/env python3
    import argparse
    import csv
    import json
    import os
    import pathlib
    import sys

    SKIP_REASONS = {
        "full_piv_lu": "collector has no full-pivoting LU",
    }

    def main():
        cmd = sys.argv[1]
        if cmd == "info":
            ap = argparse.ArgumentParser()
            ap.add_argument("--threads", type=int, default=1)
            args = ap.parse_args(sys.argv[2:])
            print("collector.name=pyfake")
            print(f"env.OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '')}")
            print(f"env.MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', '')}")
            print(f"env.OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', '')}")
            print(f"requested.threads={args.threads}")
            return 0

        ap = argparse.ArgumentParser()
        ap.add_argument("--threads", type=int, required=True)
        ap.add_argument("--n", required=True)
        ap.add_argument("--batch", required=True)
        ap.add_argument("--dtype", required=True)
        ap.add_argument("--family", required=True)
        ap.add_argument("--regime", default="unspecified")
        ap.add_argument("--rows", required=True)
        ap.add_argument("--reps", type=int, default=2)
        ap.add_argument("--prime-ms", type=int, default=1)
        ap.add_argument("--statistic", default="median")
        ap.add_argument("--rotate-rows", type=int, default=0)
        ap.add_argument("--csv", default=None)
        args = ap.parse_args(sys.argv[2:])

        # Assert per-arm thread env reached the process and ambient OPENBLAS_NUM_THREADS was scrubbed.
        if os.environ.get("OMP_NUM_THREADS") != str(args.threads):
            print(f"MISMATCH OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')!r} != {args.threads}",
                  file=sys.stderr)
            return 2
        if os.environ.get("MKL_NUM_THREADS") != str(args.threads):
            print(f"MISMATCH MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')!r} != {args.threads}",
                  file=sys.stderr)
            return 2
        if "OPENBLAS_NUM_THREADS" in os.environ:
            print("MISMATCH ambient OPENBLAS_NUM_THREADS leaked", file=sys.stderr)
            return 2

        shapes = args.n.split(",")
        batches = [int(b) for b in args.batch.split(",")]
        dtypes = args.dtype.split(",")
        families = args.family.split(",")
        rows_list = args.rows.split(",")

        records = []
        for dtype in dtypes:
            for family in families:
                for shape in shapes:
                    m, _, n = shape.partition("x")
                    n = n or m
                    for batch in batches:
                        for row_name in rows_list:
                            if family in SKIP_REASONS:
                                rec = {
                                    "regime": args.regime, "family": family, "dtype": dtype,
                                    "m": m, "n": n, "batch": str(batch), "row": row_name,
                                    "threads": str(args.threads),
                                    "total_ms": "0.000000", "per_item_us": "0.000000",
                                    "status": "skipped", "note": SKIP_REASONS[family],
                                    "samples_ms": "",
                                    "pool_threads": str(args.threads),
                                    "vendor_threads": str(args.threads),
                                }
                            else:
                                vals = [round(1.0 + 0.01 * i, 6) for i in range(args.reps)]
                                med = sorted(vals)[len(vals) // 2] if len(vals) % 2 else (
                                    (sorted(vals)[len(vals) // 2 - 1] + sorted(vals)[len(vals) // 2]) / 2.0
                                )
                                rec = {
                                    "regime": args.regime, "family": family, "dtype": dtype,
                                    "m": m, "n": n, "batch": str(batch), "row": row_name,
                                    "threads": str(args.threads),
                                    "total_ms": f"{0.0 if cmd == 'verify' else med:.6f}",
                                    "per_item_us": f"{0.0 if cmd == 'verify' else med * 1000.0 / batch:.6f}",
                                    "status": "ok", "note": "",
                                    "samples_ms": "" if cmd == "verify" else json.dumps(vals),
                                    "pool_threads": str(args.threads),
                                    "vendor_threads": str(args.threads),
                                }
                            records.append(rec)

        if args.csv:
            cols = ["regime", "family", "dtype", "m", "n", "batch", "row", "threads",
                    "total_ms", "per_item_us", "status", "note", "samples_ms",
                    "pool_threads", "vendor_threads"]
            with open(args.csv, "w", newline="") as handle:
                w = csv.DictWriter(handle, fieldnames=cols)
                w.writeheader()
                w.writerows(records)

        if cmd == "verify":
            print("all comparisons within tolerance")
        return 0

    if __name__ == "__main__":
        sys.exit(main())
""")

PASSTHROUGH_PINNED = textwrap.dedent("""\
    #!/usr/bin/env bash
    set -euo pipefail
    shift 2  # drop cpu_set and "--"
    exec "$@"
""")


class ExternalCollectorTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = pathlib.Path(self._tmp.name).resolve()
        self.root = self.base / "campaign"
        self.lib_dir = self.root / "extern" / "lib-rs"
        self.lib_rev = _init_git_repo(self.lib_dir, {
            "README.md": "dummy lib\n",
            "benchmarks/scripts/pinned.sh": PASSTHROUGH_PINNED,
            "benchmarks/scripts/idle_cpus.py": "#!/usr/bin/env python3\n",
        }, executables=("benchmarks/scripts/pinned.sh",))

        campaign_yaml = {
            "schema_version": 1,
            "id": "collector-test",
            "identities": ["library"],
            "measured": {
                "name": "lib-rs",
                "url": "https://github.com/tensor4all/lib-rs",
                "pin_file": "pins/lib-rs.rev",
                "extern_dir": "extern/lib-rs",
                "build_script": "scripts/build_must_not_run.sh",
                "binary": "libbench",
                "pin_env": {"rev": "LIB_REV", "dirty": "LIB_DIRTY", "dir": "LIB_DIR",
                            "features": "BUILD_FEATURES", "bin_dir": "BIN_DIR"},
                "protocol": "measured",
            },
            "profiles_file": "benchmarks/profiles.yaml",
            "suites_dir": "benchmarks/suites",
            "data_dir": "data/results",
            "result_dir": "result",
            "engines": {
                "faer-pool": "tlinalg",
                "lapack-mkl": "mkl",
                "pyfake": "pyfake",
            },
            "vendor_providers": ["mkl"],
            "external_providers": ["pyfake"],
            "external_collectors": {
                "pyfake": {
                    "command": ["{python}", "scripts/fake_collector.py"],
                    "env": {
                        "OMP_NUM_THREADS": "{threads}",
                        "MKL_NUM_THREADS": "{threads}",
                    },
                    "skipped_families": {
                        "full_piv_lu": "collector has no full-pivoting LU",
                    },
                    "optional": True,
                },
            },
            "vendor_env": ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"],
            "csv_columns": ["regime", "family", "dtype", "m", "n", "batch", "row", "threads",
                            "total_ms", "per_item_us", "status", "note"],
            "page_name": "{library12}{version}{vendor}{dirty}{timing}",
            "default_invalidated_by": ["README.md"],
            "timing": {"version": 2, "aa": 2, "reps": 3, "prime_ms": 1},
            "report": {
                "library_label": "lib-rs commit",
                "provider_label": "provider",
                "harness_label": "harness commit",
                "index_generator": "scripts/gen_index.py",
                "setup_script": "scripts/setup.sh",
            },
        }
        profiles_yaml = {
            "schema_version": 1,
            "profiles": [
                {
                    "name": "test-unpinned",
                    "cpu": "Test CPU",
                    "logical_cpus": 8,
                    "pinned": False,
                    "role": "development",
                    "description": "unpinned test profile",
                },
            ],
        }
        suite_yaml = {
            "schema_version": 1,
            "id": "comp",
            "description": "competition suite with external collector arm",
            "invalidated_by": ["README.md"],
            "stale_after": 10,
            "required_profiles": ["test-unpinned"],
            "family_groups": {
                "basic": ["cholesky", "full_piv_lu", "householder_factor"],
            },
            "workloads": {
                "name": "batched kernels",
                "description": "batched test",
                "source": "synthetic",
            },
            "engines_doc": {
                "faer-pool": {"provider": "tlinalg", "summary": "faer", "identity": "lib-rs"},
                "lapack-mkl": {"provider": "mkl", "summary": "mkl", "identity": "mkl"},
                "pyfake": {"provider": "pyfake", "summary": "python collector", "identity": "pyfake"},
            },
            "runs": [
                {
                    "threads": [2],
                    "cpu_sets": {"test-unpinned": ["0-1"]},
                    "dtypes": ["f64"],
                    "engines": ["faer-pool", "lapack-mkl", "pyfake"],
                    "collector_families": {
                        "pyfake": ["cholesky", "full_piv_lu"],
                    },
                    "populations": [
                        {"regime": "batch-small", "groups": ["basic"], "n": ["4", "8"], "batch": [16]},
                    ],
                },
            ],
            "verify": {"n": ["4"]},
        }

        _init_git_repo(self.root, {
            ".gitignore": "extern/\ntarget/\ndata/\nresult/\n",
            "pins/lib-rs.rev": self.lib_rev + "\n",
            "benchmarks/campaign.yaml": yaml.safe_dump(campaign_yaml, sort_keys=False),
            "benchmarks/profiles.yaml": yaml.safe_dump(profiles_yaml, sort_keys=False),
            "benchmarks/suites/comp.yaml": yaml.safe_dump(suite_yaml, sort_keys=False),
            "scripts/fake_collector.py": FAKE_COLLECTOR,
            "scripts/build_must_not_run.sh": "#!/usr/bin/env bash\necho SHOULD_NOT_BUILD >&2\nexit 99\n",
        }, executables=("scripts/fake_collector.py", "scripts/build_must_not_run.sh"))

        self.provider_json = self.base / "pyfake-provider.json"
        self.provider_json.write_text(json.dumps([
            {
                "name": "pyfake",
                "version": "1.2.3",
                "commit": "abcdef1234567890abcdef1234567890abcdef12",
                "path": "/opt/pyfake/__init__.py",
                "note": "bundled BLAS: MKL",
                "tag": "v1.2.3",
                "sha256": "0" * 64,
            }
        ]))
        descriptor.set_root(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_root_and_packaged_schemas_stay_byte_identical(self):
        for name in ("campaign.schema.json", "benchmark-suite.schema.json", "benchmark-run.schema.json"):
            a = (TOOLKIT_ROOT / "schemas" / name).read_bytes()
            b = (TOOLKIT_ROOT / "campaign_toolkit" / "schemas" / name).read_bytes()
            self.assertEqual(a, b, f"{name} drifted between schemas/ and campaign_toolkit/schemas/")

    def test_declarations_validate_collectors_and_reject_mismatches(self):
        self.assertEqual(declarations.check(self.root, out=io.StringIO()), [])

        # Collector missing from external_providers is rejected.
        cfg_path = self.root / "benchmarks/campaign.yaml"
        raw = yaml.safe_load(cfg_path.read_text())
        raw["external_providers"] = []
        cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        problems = declarations.check(self.root, out=io.StringIO())
        self.assertTrue(any("not in external_providers" in p for p in problems), problems)

        # Unknown collector in collector_families is rejected.
        raw["external_providers"] = ["pyfake"]
        cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        suite_path = self.root / "benchmarks/suites/comp.yaml"
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["collector_families"] = {"ghost": ["cholesky"]}
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))
        problems = declarations.check(self.root, out=io.StringIO())
        self.assertTrue(any("not an external collector" in p for p in problems), problems)

    def test_engines_and_populations_partition_vendor_and_collector_arms(self):
        suite = campaign.load(self.root / "benchmarks/suites/comp.yaml")
        self.assertEqual(campaign.engines_for_vendor(suite, "mkl"), ["faer-pool", "lapack-mkl"])
        self.assertEqual(campaign.engines_for_collector(suite, "pyfake"), ["pyfake"])
        self.assertEqual(campaign.populations(suite, "mkl")[0]["families"],
                         ["cholesky", "full_piv_lu", "householder_factor"])
        self.assertEqual(campaign.populations(suite, "pyfake")[0]["families"],
                         ["cholesky", "full_piv_lu"])

    def test_rehearsal_job_collector_command_passes_the_real_recorder(self):
        declared = {"comp": {
            "arms": ["mkl", "pyfake"],
            "arm_kinds": {"mkl": "vendor", "pyfake": "collector"},
            "arm_threads": {"mkl": [2], "pyfake": [2]},
            "threads": [2],
        }}
        spec = submit.JobSpec(profile="test-unpinned", suites=("comp",),
                              external_provider_json=str(self.provider_json))
        specs = submit._rehearsal_job_specs(spec, declared)
        commands = [" ".join(shlex.split(item.wrap)) for item in specs]
        self.assertEqual(len(commands), 2, commands)
        self.assertTrue(any(
            f"--vendor mkl --external-provider-json {self.provider_json} --rehearse-only" in cmd
            for cmd in commands), commands)
        collector_command = next(cmd for cmd in commands if "--collector pyfake" in cmd)
        self.assertIn(f"--external-provider-json {self.provider_json}", collector_command)
        self.assertNotIn("--vendor pyfake", collector_command)
        with self.assertRaisesRegex(submit.SubmitError, "--external-provider-json"):
            submit._rehearsal_job_specs(
                submit.JobSpec(profile="test-unpinned", suites=("comp",)), declared)

        collector_spec = next(item for item in specs if "--collector pyfake" in item.wrap)
        argv = shlex.split(collector_spec.wrap)
        args = argv[argv.index("campaign_toolkit.record_run") + 1:]
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT_ROOT)}
        with (mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
              mock.patch.object(record_run, "source_changed", return_value=False),
              mock.patch.object(record_run, "require_commits_on_remote", return_value=None),
              mock.patch.object(record_run, "require_boost_disabled", return_value=None)):
            rc = record_run.main(args, root=self.root)
        self.assertEqual(rc, 0)
        records = sorted((self.root / "target" / "rehearsals").rglob("*.json"))
        self.assertEqual(len(records), 1)
        record = json.loads(records[0].read_text())
        self.assertEqual(record["arms"], ["pyfake"])
        self.assertEqual(record["threads"], [2])

    def _record_scoped(self, dtypes, *, extra=(), label="scoped", mutate=None):
        path = self.root / "benchmarks/suites/comp.yaml"
        suite = yaml.safe_load(path.read_text())
        suite["runs"][0]["dtypes"] = dtypes
        suite["runs"][0]["populations"] = [
            p for p in suite["runs"][0]["populations"] if p["regime"] != "scaling"]
        suite["runs"][0]["populations"].append(
            {"regime": "scaling", "groups": ["basic"], "n": ["4"], "batch": [1],
             "profiles": ["test-unpinned"], "threads": [1, 2, 4]})
        if mutate is not None:
            mutate(suite)
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        _git(self.root, "commit", "-qam", "scoped", "--allow-empty")
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT_ROOT)}
        with (mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
              mock.patch.object(record_run, "source_changed", return_value=False),
              mock.patch.object(record_run, "require_boost_disabled", return_value=None)):
            rc = record_run.main([
                "test-unpinned", "comp",
                "--collector", "pyfake",
                "--external-provider-json", str(self.provider_json),
                "--allow-local-commits", "--no-publish",
                "--aa", "2", "--reps", "3", "--prime-ms", "1",
                "--label", label, *extra,
            ], root=self.root)
        run_dir = sorted((self.root / "data/results/test-unpinned/comp").glob(f"*-{label}"))[-1]
        return rc, campaign.load(run_dir / "run.yaml"), run_dir

    def test_scoped_population_records_and_validates_v2_evidence(self):
        for dtypes in (["f64"], ["f64", "f32"]):
            with self.subTest(dtypes=dtypes):
                label = "scoped-" + "-".join(dtypes)
                rc, manifest, run_dir = self._record_scoped(dtypes, label=label)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    [(p["regime"], p["threads"]) for p in manifest["run_spec"]["populations"]],
                    [("batch-small", [2]), ("scaling", [1, 2, 4])])
                self.assertEqual(manifest["threads"]["counts"], [1, 2, 4])
                self.assertEqual(validate_run.validate(run_dir / "run.yaml"), [])
                timing_evidence.validate(manifest, run_dir)

    def test_scoped_population_filters_record_only_what_ran(self):
        cases = [
            (("--threads", "4"), [("scaling", [4])], [4]),
            (("--regimes", "batch-small"), [("batch-small", [2])], [2]),
        ]
        for index, (extra, expected_pops, expected_counts) in enumerate(cases):
            with self.subTest(extra=extra):
                label = f"filtered-{index}"
                rc, manifest, run_dir = self._record_scoped(["f64"], extra=extra, label=label)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    [(p["regime"], p["threads"]) for p in manifest["run_spec"]["populations"]],
                    expected_pops)
                self.assertEqual(manifest["threads"]["counts"], expected_counts)
                self.assertEqual(validate_run.validate(run_dir / "run.yaml"), [])
                timing_evidence.validate(manifest, run_dir)

    def test_failed_cell_page_counts_scoped_process_runs(self):
        rc, manifest, run_dir = self._record_scoped(["f64"], label="failedcount")
        self.assertEqual(rc, 0)
        victim = "run0-batch-small-2t.csv"
        (run_dir / victim).unlink()
        archive = run_dir / "run0-batch-small-2t.failed.deadbeef"
        archive.mkdir()
        manifest["result_files"] = [
            name for name in manifest["result_files"] if name != victim]
        manifest["failed_cells"] = [{
            "cell": "run0-batch-small-2t", "regime": "batch-small", "threads": 2,
            "repeat": 0, "status": 1, "kind": "exit", "archive": archive.name,
        }]
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(report_run.main(["--run-dir", str(run_dir)], root=self.root), 0)
        report = (run_dir / "report.md").read_text()
        # aa=2 over batch-small at 2T plus scaling at 1/2/4T: 2 * (1 + 3) = 8 process runs.
        self.assertIn("7 of 8 process runs are recorded", report)

    def test_verify_threads_outside_a_population_grid_is_refused(self):
        def mutate(suite):
            suite["verify"] = {"n": ["4"], "threads": 4}
        with self.assertRaisesRegex(
                SystemExit, r"verify\.threads is 4, which population 'batch-small' does not measure"):
            self._record_scoped(["f64"], label="verifybad", mutate=mutate)

    def test_scoped_population_per_thread_runs_join_full(self):
        path = self.root / "benchmarks/suites/comp.yaml"
        suite = yaml.safe_load(path.read_text())
        suite["runs"][0]["populations"] = [
            p for p in suite["runs"][0]["populations"] if p["regime"] != "scaling"]
        suite["runs"][0]["populations"].append(
            {"regime": "scaling", "groups": ["basic"], "n": ["4"], "batch": [1],
             "profiles": ["test-unpinned"], "threads": [1, 2, 4]})
        path.write_text(yaml.safe_dump(suite, sort_keys=False))
        _git(self.root, "commit", "-qam", "scoped", "--allow-empty")
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT_ROOT)}
        runs = []
        for t in ("1", "2", "4"):
            with (mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
                  mock.patch.object(record_run, "source_changed", return_value=False),
                  mock.patch.object(record_run, "require_boost_disabled", return_value=None)):
                rc = record_run.main([
                    "test-unpinned", "comp", "--collector", "pyfake",
                    "--external-provider-json", str(self.provider_json),
                    "--allow-local-commits", "--no-publish",
                    "--aa", "2", "--reps", "3", "--prime-ms", "1",
                    "--threads", t, "--label", f"join-{t}",
                ], root=self.root)
            self.assertEqual(rc, 0)
            run_dir = sorted((self.root / "data/results/test-unpinned/comp").glob(f"*-join-{t}"))[-1]
            runs.append((run_dir, campaign.load(run_dir / "run.yaml")))
        suite = campaign.load(path)
        _, joined = publish_report.join_manifests(runs, suite=suite)
        by_regime = {p["regime"]: p for p in joined["run_spec"]["populations"]}
        self.assertEqual(by_regime["batch-small"]["threads"], [2])
        self.assertEqual(by_regime["scaling"]["threads"], [1, 2, 4])
        self.assertEqual(campaign.coverage_of(suite, joined), "full")

    def test_exact_cell_selection_allows_verify_threads_elsewhere(self):
        def mutate(suite):
            suite["runs"][0]["threads"] = [1, 2]
            suite["runs"][0]["cpu_sets"] = {"test-unpinned": ["0", "0-1"]}
            suite["runs"][0]["populations"] = [
                {"regime": "batch-small", "groups": ["basic"], "n": ["4"], "batch": [16]},
                {"regime": "other", "groups": ["basic"], "n": ["4"], "batch": [16]},
            ]
            suite["verify"] = {"n": ["4"], "threads": 2}

        rc, manifest, _ = self._record_scoped(
            ["f64"], label="cellsverify", mutate=mutate,
            extra=("--cells", "batch-small/cholesky/4/f64/-/2",
                   "--cells", "other/cholesky/4/f64/-/1"))
        self.assertEqual(rc, 0)
        self.assertEqual(
            sorted((c["regime"], c["threads"]) for c in manifest["run_spec"]["cells"]),
            [("batch-small", 2), ("other", 1)])
        self.assertEqual(manifest["threads"]["counts"], [1, 2])
        self.assertTrue(any("verify-batch-small-2t" in name
                            for name in manifest.get("verification_files", [])))
        self.assertFalse(any("verify-other-1t" in name
                             for name in manifest.get("verification_files", [])))

    def test_undeclared_threads_are_refused_by_name(self):
        def unscoped(suite):
            suite["runs"][0]["threads"] = [2]
            suite["runs"][0]["populations"] = [
                {"regime": "batch-small", "groups": ["basic"], "n": ["4"], "batch": [16]},
            ]
        for scoped, mutate in ((True, None), (False, unscoped)):
            with self.subTest(scoped=scoped):
                with self.assertRaisesRegex(SystemExit, r"99"):
                    self._record_scoped(
                        ["f64"], extra=("--threads", "2,99"),
                        label=f"badthreads-{scoped}", mutate=mutate)

    def test_record_validate_report_and_publish_external_collector_v2(self):
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT_ROOT)}
        with (mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
              mock.patch.object(record_run, "source_changed", return_value=False),
              mock.patch.object(record_run, "require_boost_disabled", return_value=None),
              mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "99", "OMP_NUM_THREADS": "77"})):
            rc = record_run.main([
                "test-unpinned", "comp",
                "--collector", "pyfake",
                "--external-provider-json", str(self.provider_json),
                "--allow-local-commits",
                "--no-publish",
                "--aa", "2", "--reps", "3", "--prime-ms", "1",
                "--label", "smoke",
            ], root=self.root)
        self.assertEqual(rc, 0)

        run_dirs = list((self.root / "data/results/test-unpinned/comp").glob("*-smoke"))
        self.assertEqual(len(run_dirs), 1)
        run_dir = run_dirs[0]
        manifest = campaign.load(run_dir / "run.yaml")

        self.assertNotIn("vendor", manifest)
        self.assertEqual(manifest["collector"]["name"], "pyfake")
        self.assertEqual(manifest["collector"]["env"],
                         {"OMP_NUM_THREADS": "{threads}", "MKL_NUM_THREADS": "{threads}"})
        self.assertEqual(manifest["collector"]["skipped_families"],
                         {"full_piv_lu": "collector has no full-pivoting LU"})
        self.assertEqual(manifest["run_spec"]["engines"], ["pyfake"])
        self.assertTrue(manifest["run_spec"]["covers_declared_suite"])
        self.assertEqual(manifest["run_spec"]["populations"][0]["families"], ["cholesky", "full_piv_lu"])
        self.assertEqual(manifest["run_spec"]["populations"][0]["skipped"],
                         ["full_piv_lu/4", "full_piv_lu/8"])
        expected_sha = hashlib.sha256((self.root / "scripts/fake_collector.py").read_bytes()).hexdigest()
        self.assertEqual(manifest["binary"]["sha256"], expected_sha)

        # Info output proves per-row env reached info and ambient OPENBLAS_NUM_THREADS was scrubbed.
        info_txt = (run_dir / "binary-info.txt").read_text()
        self.assertIn("env.OMP_NUM_THREADS=2", info_txt)
        self.assertIn("env.MKL_NUM_THREADS=2", info_txt)
        self.assertIn("env.OPENBLAS_NUM_THREADS=", info_txt)
        self.assertNotIn("env.OPENBLAS_NUM_THREADS=99", info_txt)

        # Standalone validation passes cleanly.
        self.assertEqual(validate_run.validate(run_dir / "run.yaml"), [])

        # Report prints collector and external provider lines.
        report_md = (run_dir / "report.md").read_text()
        self.assertIn("- external collector: `pyfake`", report_md)
        self.assertIn("`OMP_NUM_THREADS={threads}`", report_md)
        self.assertIn("- external providers: `pyfake` 1.2.3", report_md)

        # Page path carries the collector arm name (`-pyfake-`) without colliding with vendor pages.
        rel_page = campaign.page_relative("test-unpinned", "comp", manifest)
        self.assertIn(f"{self.lib_rev[:12]}-pyfake-timing-v2.md", rel_page)

        # Clearing local_commits_allowed lets publish_report publish and gen_index index the cell.
        manifest.pop("local_commits_allowed", None)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(publish_report.publish(run_dir), 0)
        self.assertTrue((self.root / rel_page).is_file())
        index_text = (self.root / "result/INDEX.md").read_text()
        self.assertIn("| `comp` | `test-unpinned` (optional) (unpinned) | `pyfake` |", index_text)
        self.assertIn("full | current", index_text)

    def test_refuses_invalid_collector_cli_and_missing_identity(self):
        with self.assertRaisesRegex(SystemExit, "mutually exclusive"):
            record_run.main(["test-unpinned", "comp", "--vendor", "mkl", "--collector", "pyfake"],
                            root=self.root)
        with self.assertRaisesRegex(SystemExit, "unknown external collector"):
            record_run.main(["test-unpinned", "comp", "--collector", "nope"], root=self.root)
        with self.assertRaisesRegex(SystemExit, "external provider\\(s\\) 'pyfake'"):
            record_run.main(["test-unpinned", "comp", "--collector", "pyfake"], root=self.root)

    def test_validate_run_and_timing_evidence_reject_broken_collector_manifests(self):
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT_ROOT)}
        with (mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
              mock.patch.object(record_run, "source_changed", return_value=False),
              mock.patch.object(record_run, "require_boost_disabled", return_value=None)):
            self.assertEqual(record_run.main([
                "test-unpinned", "comp", "--collector", "pyfake",
                "--external-provider-json", str(self.provider_json),
                "--allow-local-commits", "--no-publish",
                "--aa", "2", "--reps", "3", "--prime-ms", "1", "--label", "neg",
            ], root=self.root), 0)
        run_dir = next((self.root / "data/results/test-unpinned/comp").glob("*-neg"))
        manifest_path = run_dir / "run.yaml"
        original = campaign.load(manifest_path)

        # Missing collector block is rejected.
        bad = dict(original)
        bad.pop("collector")
        manifest_path.write_text(yaml.safe_dump(bad, sort_keys=False))
        errs = validate_run.validate(manifest_path)
        self.assertTrue(any("records no collector block" in e for e in errs), errs)

        # Missing provider commit is rejected.
        bad = dict(original, providers=[])
        manifest_path.write_text(yaml.safe_dump(bad, sort_keys=False))
        errs = validate_run.validate(manifest_path)
        self.assertTrue(any("non-empty commit" in e for e in errs), errs)

        # Removing full_piv_lu from skipped_families makes the unverified n=8 skip fail v2 evidence.
        bad = dict(original, collector={"name": "pyfake", "command": original["collector"]["command"]})
        manifest_path.write_text(yaml.safe_dump(bad, sort_keys=False))
        with self.assertRaisesRegex(ValueError, "missing, unexpected or status-changed"):
            timing_evidence.validate(bad, run_dir)

        # Wrong declared reason in skipped_families fails v2 evidence at verify census.
        bad_reason = dict(
            original,
            collector={
                "name": "pyfake",
                "command": original["collector"]["command"],
                "skipped_families": {"full_piv_lu": "a different reason"},
            },
        )
        with self.assertRaisesRegex(ValueError, "collector-skipped family"):
            timing_evidence.validate(bad_reason, run_dir)

        # Restore valid manifest.
        manifest_path.write_text(yaml.safe_dump(original, sort_keys=False))
        self.assertEqual(validate_run.validate(manifest_path), [])

    def test_declarations_reject_unknown_family_in_collector_skipped_families(self):
        cfg_path = self.root / "benchmarks/campaign.yaml"
        raw = yaml.safe_load(cfg_path.read_text())
        raw["external_collectors"]["pyfake"]["skipped_families"]["no_such_family"] = "fabricated"
        cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        problems = declarations.check(self.root, out=io.StringIO())
        self.assertTrue(
            any("skipped_families" in p and "no_such_family" in p for p in problems),
            problems,
        )

    def test_validate_run_rejects_fabricated_or_out_of_grid_collector_skipped_families(self):
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT_ROOT)}
        with (mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
              mock.patch.object(record_run, "source_changed", return_value=False),
              mock.patch.object(record_run, "require_boost_disabled", return_value=None)):
            self.assertEqual(record_run.main([
                "test-unpinned", "comp", "--collector", "pyfake",
                "--external-provider-json", str(self.provider_json),
                "--allow-local-commits", "--no-publish",
                "--aa", "2", "--reps", "3", "--prime-ms", "1", "--label", "skipcheck",
            ], root=self.root), 0)
        run_dir = next((self.root / "data/results/test-unpinned/comp").glob("*-skipcheck"))
        manifest_path = run_dir / "run.yaml"
        manifest = campaign.load(manifest_path)

        # Fabricate an extra skipped family ('cholesky') in both the verify census CSV and every
        # timing CSV, plus in manifest.collector.skipped_families, without declaring it in
        # campaign.yaml. timing_evidence alone accepts the self-consistent CSVs, while
        # validate_run must exit non-zero and name the offending family and both sides.
        fabricated_reason = "fabricated skip reason"
        for name in list(manifest["verification_files"]) + list(manifest["result_files"]):
            csv_path = run_dir / name
            with csv_path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames
                rows = list(reader)
            for row in rows:
                if row["family"] == "cholesky":
                    row["status"] = "skipped"
                    row["note"] = fabricated_reason
                    row["samples_ms"] = ""
                    row["total_ms"] = "0.000000"
                    row["per_item_us"] = "0.000000"
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        tampered = dict(
            manifest,
            collector={
                **manifest["collector"],
                "skipped_families": {
                    **manifest["collector"]["skipped_families"],
                    "cholesky": fabricated_reason,
                },
            },
        )
        manifest_path.write_text(yaml.safe_dump(tampered, sort_keys=False))
        # Confirm timing_evidence alone does not catch a fabricated manifest copy.
        timing_evidence.validate(tampered, run_dir)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = validate_run.main([str(manifest_path)], root=self.root)
        self.assertEqual(rc, 1, buf.getvalue())
        self.assertIn("cholesky", buf.getvalue())
        self.assertIn("recorded", buf.getvalue())
        self.assertIn("declared", buf.getvalue())

        # Matching the declaration in a different key order passes (order-insensitive).
        cfg_path = self.root / "benchmarks/campaign.yaml"
        raw_cfg = yaml.safe_load(cfg_path.read_text())
        raw_cfg["external_collectors"]["pyfake"]["skipped_families"] = {
            "cholesky": fabricated_reason,
            "full_piv_lu": "collector has no full-pivoting LU",
        }
        cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = validate_run.main([str(manifest_path)], root=self.root)
        self.assertEqual(rc, 0, buf.getvalue())

        # A family outside the arm's narrowed grid ('householder_factor', excluded by
        # collector_families) must fail even when declared in campaign.yaml and recorded.
        raw_cfg["external_collectors"]["pyfake"]["skipped_families"]["householder_factor"] = "outside grid"
        cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False))
        tampered_outside = dict(
            tampered,
            collector={
                **tampered["collector"],
                "skipped_families": {
                    **tampered["collector"]["skipped_families"],
                    "householder_factor": "outside grid",
                },
            },
        )
        manifest_path.write_text(yaml.safe_dump(tampered_outside, sort_keys=False))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = validate_run.main([str(manifest_path)], root=self.root)
        self.assertEqual(rc, 1, buf.getvalue())
        self.assertIn("householder_factor", buf.getvalue())
        self.assertIn("recorded", buf.getvalue())
        self.assertIn("declared arm families", buf.getvalue())

    def test_no_reference_collector_with_declared_skip_records_and_validates(self):
        # A no-reference collector arm prints no tolerance verdict line and carries a declared
        # `skipped_families` row (`full_piv_lu`). The pre-timing verify gate must accept its
        # canonical census and let the run record and validate end to end.
        script = self.root / "scripts/fake_collector.py"
        script.write_text(script.read_text().replace(
            'print("all comparisons within tolerance")',
            'print("verify: diagnostics written for pyfake")',
        ))
        subprocess.run(["git", "add", "scripts/fake_collector.py"], cwd=self.root, check=True,
                       capture_output=True)
        subprocess.run(["git", "commit", "-m", "no-ref collector"], cwd=self.root, check=True,
                       capture_output=True, env={
                           **os.environ,
                           "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "t@t",
                           "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "t@t",
                       })
        fake_toolkit = {"commit": "1" * 40, "dirty": False, "measured_path": str(TOOLKIT_ROOT)}
        with (mock.patch.object(record_run, "toolkit_identity", return_value=fake_toolkit),
              mock.patch.object(record_run, "source_changed", return_value=False),
              mock.patch.object(record_run, "require_boost_disabled", return_value=None)):
            rc = record_run.main([
                "test-unpinned", "comp",
                "--collector", "pyfake",
                "--external-provider-json", str(self.provider_json),
                "--allow-local-commits",
                "--no-publish",
                "--aa", "2", "--reps", "3", "--prime-ms", "1",
                "--label", "norefskip",
            ], root=self.root)
        self.assertEqual(rc, 0)
        run_dirs = list((self.root / "data/results/test-unpinned/comp").glob("*-norefskip"))
        self.assertEqual(len(run_dirs), 1)
        self.assertEqual(validate_run.validate(run_dirs[0] / "run.yaml"), [])

    def test_gen_index_optional_collector_arm_does_not_fail_before_recording(self):
        found = gen_index.collect()
        by_arm = {(c["suite"], c["profile"], c["vendor"]): c["required"] for c in found["declared"]}
        self.assertTrue(by_arm[("comp", "test-unpinned", "mkl")])
        self.assertFalse(by_arm[("comp", "test-unpinned", "pyfake")])

        # Flipping optional to False makes the unrecorded collector arm required.
        cfg_path = self.root / "benchmarks/campaign.yaml"
        raw = yaml.safe_load(cfg_path.read_text())
        raw["external_collectors"]["pyfake"]["optional"] = False
        cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        descriptor.set_root(self.root)
        found = gen_index.collect()
        by_arm = {(c["suite"], c["profile"], c["vendor"]): c["required"] for c in found["declared"]}
        self.assertTrue(by_arm[("comp", "test-unpinned", "pyfake")])


if __name__ == "__main__":
    unittest.main()
