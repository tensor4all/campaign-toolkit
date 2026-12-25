"""Tests for joining multiple archived per-thread-count runs into one published page (#191)."""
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

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import (  # noqa: E402
    campaign,
    check_generated,
    descriptor,
    figures,
    frequency,
    gen_index,
    publish_report,
    quiet_cell,
    report_run,
    site,
    throughput,
    trend,
)

FIXTURE = TOOLKIT / "tests/fixture"
SUITE_REL = "benchmarks/suites/fixture-kernels.yaml"
BIN_SHA = "a" * 64
TOOLKIT_SHA = "b" * 40


def git(cwd, *args):
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="fixture",
        GIT_AUTHOR_EMAIL="fixture@example.invalid",
        GIT_COMMITTER_NAME="fixture",
        GIT_COMMITTER_EMAIL="fixture@example.invalid",
    )
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _v1_rows(threads, scale=1.0):
    rows = []
    for family, base in (("mul", 0.4), ("solve", 0.8)):
        for n, factor in ((4, 1.0), (8, 2.0)):
            for engine, mult in (("algo-lane", 1.0), ("algo-pool", 0.9), ("blas-openblas", 0.8)):
                total = round(base * factor * mult * scale / max(1, threads / 2), 4)
                rows.append({
                    "regime": "small",
                    "family": family,
                    "dtype": "f64",
                    "m": str(n),
                    "n": str(n),
                    "batch": "1",
                    "row": engine,
                    "threads": str(threads),
                    "total_ms": f"{total:.4f}",
                    "per_item_us": f"{total * 1000:.4f}",
                    "status": "ok",
                    "note": "",
                })
    return rows


def _v2_verify_rows(threads):
    rows = []
    for family in ("mul", "solve"):
        for n in (4, 8):
            for engine in ("algo-lane", "algo-pool", "blas-openblas"):
                rows.append({
                    "regime": "small",
                    "family": family,
                    "dtype": "f64",
                    "order": "",
                    "m": str(n),
                    "n": str(n),
                    "batch": "1",
                    "row": engine,
                    "threads": str(threads),
                    "pool_threads": str(threads),
                    "vendor_threads": str(threads),
                    "total_ms": "0.1",
                    "per_item_us": "100.0",
                    "samples_ms": "",
                    "status": "ok",
                    "note": "",
                })
    return rows


def _v2_timed_rows(threads, repeat, scale=1.0):
    engines = ["algo-lane", "algo-pool", "blas-openblas"]
    rot = repeat % len(engines)
    ordered = engines[rot:] + engines[:rot]
    rows = []
    for family, base in (("mul", 0.4), ("solve", 0.8)):
        for n, factor in ((4, 1.0), (8, 2.0)):
            for engine in ordered:
                mult = {"algo-lane": 1.0, "algo-pool": 0.9, "blas-openblas": 0.8}[engine]
                med = round(base * factor * mult * scale * (1.0 + 0.01 * repeat) / max(1, threads / 2), 6)
                samples = [round(med * 0.99, 6), med, round(med * 1.01, 6)]
                rows.append({
                    "regime": "small",
                    "family": family,
                    "dtype": "f64",
                    "order": "",
                    "m": str(n),
                    "n": str(n),
                    "batch": "1",
                    "row": engine,
                    "threads": str(threads),
                    "pool_threads": str(threads),
                    "vendor_threads": str(threads),
                    "total_ms": f"{med:.6f}",
                    "per_item_us": f"{med * 1000:.6f}",
                    "samples_ms": json.dumps(samples),
                    "status": "ok",
                    "note": "",
                })
    return rows


def _make_quiet_record(job_id, *, accepted=True, restored_ok=True, cleaned=True):
    return {
        "ram_stage": {
            "enabled": True,
            "ram_root": "/bench-ram",
            "stage_dir": f"/bench-ram/{job_id}",
            "max_bytes": 1024 * 1024 * 1024,
            "peak_bytes": 1024,
            "cleaned": cleaned,
            "copied_to": f"data/results/fixture-cpu/fixture-kernels/{job_id}" if accepted else None,
        },
        "services_requested": True,
        "services": [
            {
                "unit": "kache.service",
                "scope": "user",
                "stop_status": "stopped",
                "restore_status": "restored" if restored_ok else "failed",
                "restore_error": None if restored_ok else "failed to start",
                "post_state": "active" if restored_ok else "inactive",
                "restore_verified": restored_ok,
            }
        ],
        "restored_ok": restored_ok,
        "cell_exit_code": 0 if accepted else 1,
        "cell_outcome": "accepted" if accepted else "failed",
        "accepted": accepted,
    }


class PublishJoinTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name) / "campaign"
        shutil.copytree(FIXTURE, self.root)

        # Throwaway measured checkout with two commits (rev1 = pinned, rev2 = another commit).
        self.checkout = self.root / "extern/fixture-rs"
        self.checkout.mkdir(parents=True)
        git(self.checkout, "init", "-q")
        (self.checkout / "README").write_text("rev1\n")
        git(self.checkout, "add", "README")
        git(self.checkout, "commit", "-q", "-m", "rev1")
        self.rev1 = git(self.checkout, "rev-parse", "HEAD")

        (self.checkout / "README").write_text("rev2\n")
        git(self.checkout, "add", "README")
        git(self.checkout, "commit", "-q", "-m", "rev2")
        self.rev2 = git(self.checkout, "rev-parse", "HEAD")

        # Update suite to declare three thread budgets: [1, 4, 8].
        suite_path = self.root / SUITE_REL
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["threads"] = [1, 4, 8]
        suite["runs"][0]["cpu_sets"] = ["0", "0-3", "0-7"]
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))
        self.suite_sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()

        # Remove fixture pre-existing single-thread runs so our tests own data/results cleanly.
        shutil.rmtree(self.root / "data/results/fixture-cpu/fixture-kernels")
        (self.root / "data/results/fixture-cpu/fixture-kernels").mkdir(parents=True)

        # Pin to rev1.
        (self.root / "pins/fixture-rs.rev").write_text(f"{self.rev1}\n")
        descriptor.set_root(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _base_manifest(self, threads, *, commit=None, timestamp=None, v2=False,
                       cpu_set=None, label="job", below_floor=False, observer_caveat=None,
                       with_quiet=False):
        cpu_sets = {1: "0", 4: "0-3", 8: "0-7"}
        cs = cpu_set or cpu_sets[threads]
        ts = timestamp or f"2026-12-24T12:00:{threads:02d}Z"
        m = {
            "schema_version": 1,
            "target_profile": "fixture-cpu",
            "suite_id": "fixture-kernels",
            "suite_file": SUITE_REL,
            "suite_sha256": self.suite_sha,
            "timestamp": ts,
            "command": f"scripts/record_run.py fixture-cpu fixture-kernels --vendor openblas --threads {threads} --no-publish --label {label}",
            "library": {
                "url": "https://example.invalid/fixture-rs",
                "commit": commit or self.rev1,
                "dirty": False,
                "features": ["fixture-bench/link-openblas"],
                "measured_path": "/nonexistent/fixture-rs",
                "version": "0.1.0",
            },
            "vendor": {
                "name": "openblas",
                "linkage": "static",
                "version": "0.3.99",
                "config": "Fixture OpenBLAS",
                "corename": "FIXTUREKERNEL",
                "parallel": "openmp",
                "procs": 8,
                "build_env": "FIXTURE_DYNAMIC_ARCH=1",
            },
            "harness": {"commit": "deadbeef", "dirty": False},
            "host": {
                "hostname": "fixture-host",
                "cpu": "Fixture CPU",
                "os": "Linux 0.0",
                "arch": "x86_64",
                "logical_cpus": 8,
                "l3": "8 MiB",
                "l3_domains": "0-7: 8 MiB shared",
                "notes": "fixture profile",
                "role": "measurement",
                "power": {
                    "cpufreq_boost": "0",
                    "governor": "performance",
                    "boost_disabled": True,
                },
            },
            "threads": {
                "counts": [threads],
                "cpu_sets": {str(threads): cs},
                "pinned": True,
                "env": {"OPENBLAS_NUM_THREADS": None, "OMP_NUM_THREADS": None},
                "note": "fixture",
            },
            "timing_policy": {
                "version": 2 if v2 else 1,
                "minimum_untimed_priming_ms": 250 if v2 else 500,
                "statistic": "median" if v2 else "best",
                "repetitions": 3 if v2 else 5,
                "notes": "fixture",
            },
            "guards": {
                "idle_window_seconds": 3,
                "max_busy_percent": 5.0,
                "attempts": 3,
                "sibling_aware": True,
                "logs": [f"verify-small-{threads}t.guard"],
            },
            "providers": [
                {"name": "algo", "version": None, "commit": None, "path": None, "note": "measured"},
                {"name": "openblas", "version": "0.3.99", "commit": None, "path": None, "note": "static"},
            ],
            "invalidated_by": ["crates/fixture/**"],
            "result_files": [],
            "run_spec": {
                "populations": [
                    {"regime": "small", "families": ["mul", "solve"], "n": ["4", "8"], "batch": [1]}
                ],
                "dtypes": ["f64"],
                "engines": ["algo-lane", "algo-pool", "blas-openblas"],
                "aa": 3 if v2 else 1,
                "covers_declared_suite": False,
            },
        }
        if v2:
            m["timing_policy"]["row_rotation_step"] = 1
            m["toolkit"] = {"commit": TOOLKIT_SHA, "dirty": False, "measured_path": "/tmp/toolkit"}
            m["binary"] = {"path": "/tmp/fixture-bench", "sha256": BIN_SHA}
            m["threads"]["allocation"] = {
                "source": "Cpus_allowed_list",
                "required_placement": "allocated",
                "ok": True,
                "rows": {
                    str(threads): {
                        "placement": "allocated",
                        "declared": cs,
                        "recorded": cs,
                        "recorded_count": threads,
                        "nodes": str(threads),
                        "cells": 4,
                        "matches_declaration": True,
                        "problems": [],
                    }
                },
            }
            if observer_caveat:
                m["threads"]["observer"] = {
                    "affinity": cs,
                    "free_cpus": "",
                    "caveat": observer_caveat,
                }
            else:
                m["threads"]["observer"] = {"affinity": "4-7", "free_cpus": "4-7"}
            cell_freq_min = 2400000 if below_floor else 3000000
            freq_cells = []
            samples_files = []
            for r in range(3):
                sname = f"run{r}-small-{threads}t.freq.csv"
                samples_files.append(sname)
                is_low = below_floor and r == 0
                c_min = 2400000 if is_low else 3000000
                entry = {
                    "sample_file": sname,
                    "cell": f"run{r}-small-{threads}t",
                    "round": r,
                    "freq_khz": {"min": c_min, "median": c_min, "mean": float(c_min)},
                    "temp_max_c": 45.0,
                    "sample_count": 2,
                    "frequency_below_floor": is_low,
                    "below_floor_count": 2 if is_low else 0,
                }
                c_status, c_probs = frequency.guard(2800000, entry, cells=1)
                entry["status"] = c_status
                entry["problems"] = c_probs
                freq_cells.append(entry)
            cell_status, row_problems = frequency.cell_verdict(freq_cells)
            m["threads"]["frequency"] = {
                "interval_s": 0.5,
                "source": "cpufreq/hwmon",
                "ok": True,
                "frequency_below_floor": below_floor,
                "below_floor_count": 2 if below_floor else 0,
                "below_floor_cells": (
                    [{"cell": f"run0-small-{threads}t", "round": 0, "threads": threads,
                      "min_freq_khz": 2800000,
                      "freq_khz": {"min": 2400000, "median": 2400000, "mean": 2400000.0},
                      "below_floor_count": 2, "sample_count": 2}]
                    if below_floor else []
                ),
                "rows": {
                    str(threads): {
                        "cpus": cs,
                        "unobserved": bool(observer_caveat),
                        "observer_cpus": None if observer_caveat else "4-7",
                        "observer_source": "unobserved" if observer_caveat else "profile",
                        "min_freq_khz": 2800000,
                        "samples": samples_files,
                        "cell_measurements": freq_cells,
                        "pinned_script": {"path": "/tmp/benchmarks/scripts/pinned.sh", "sha256": "c" * 64, "protocol": "b1"},
                        "cells": 3,
                        "freq_khz": {"min": cell_freq_min, "median": 3000000, "mean": 2900000.0},
                        "temp_max_c": 45.0,
                        "sample_count": 6,
                        "status": cell_status,
                        "problems": row_problems,
                        "frequency_below_floor": below_floor,
                        "below_floor_count": 2 if below_floor else 0,
                    }
                },
            }
            if with_quiet:
                m["quiet_cell"] = _make_quiet_record(label)
        return m

    def _create_run(self, threads, *, name=None, v2=False, commit=None, timestamp=None,
                    below_floor=False, observer_caveat=None, with_quiet=False,
                    mutator=None):
        run_name = name or f"20261224T1200{threads:02d}Z-t{threads}"
        run_dir = self.root / "data/results/fixture-cpu/fixture-kernels" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._base_manifest(
            threads, commit=commit, timestamp=timestamp, v2=v2, label=run_name,
            below_floor=below_floor, observer_caveat=observer_caveat, with_quiet=with_quiet,
        )
        if v2:
            vcols = [
                "regime", "family", "dtype", "order", "m", "n", "batch", "row",
                "threads", "pool_threads", "vendor_threads", "total_ms", "per_item_us",
                "samples_ms", "status", "note",
            ]
            vname = f"verify-small-{threads}t.csv"
            _write_csv(run_dir / vname, vcols, _v2_verify_rows(threads))
            manifest["verification_files"] = [vname]
            rfiles = []
            for rep in range(3):
                cname = f"run{rep}-small-{threads}t.csv"
                _write_csv(run_dir / cname, vcols, _v2_timed_rows(threads, rep))
                rfiles.append(cname)
                sname = f"run{rep}-small-{threads}t.freq.csv"
                freq_val = 2400000 if (below_floor and rep == 0) else 3000000
                _write_csv(
                    run_dir / sname,
                    ["sample", "cpu", "freq_khz", "temp_c"],
                    [
                        {"sample": "0", "cpu": "0", "freq_khz": str(freq_val), "temp_c": "45.0"},
                        {"sample": "1", "cpu": "0", "freq_khz": str(freq_val), "temp_c": "45.0"},
                    ],
                )
            manifest["result_files"] = rfiles
            if with_quiet:
                (run_dir / quiet_cell.QUIET_SIDECAR_NAME).write_text(
                    json.dumps(manifest["quiet_cell"], indent=2) + "\n"
                )
        else:
            cols = [
                "regime", "family", "dtype", "m", "n", "batch", "row",
                "threads", "total_ms", "per_item_us", "status", "note",
            ]
            cname = f"run0-small-{threads}t.csv"
            _write_csv(run_dir / cname, cols, _v1_rows(threads))
            manifest["result_files"] = [cname]

        if mutator is not None:
            mutator(manifest, run_dir)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        # Generate each run's own report.md (as record_run --no-publish does).
        return run_dir

    def _enable_v2_descriptor(self):
        cfg_path = self.root / "benchmarks/campaign.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg["csv_columns"] = [
            "regime", "family", "dtype", "order", "m", "n", "batch", "row",
            "threads", "pool_threads", "vendor_threads", "total_ms", "per_item_us",
            "samples_ms", "status", "note",
        ]
        cfg["timing"] = {"version": 2}
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        descriptor.set_root(self.root)

    def test_join_v1_runs_publishes_full_page_and_passes_all_gates(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)

        # Pass CLI arguments out of thread order: output must still be canonical (1T, 4T, 8T).
        self.assertEqual(publish_report.main([str(r8), str(r1), str(r4)], root=self.root), 0)

        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        self.assertTrue(page.exists())
        text = page.read_text()

        # Header lists all three archived runs in canonical thread order (1T, 4T, 8T).
        sources = campaign.page_sources(page)
        self.assertEqual([s.resolve() for s in sources], [r1.resolve(), r4.resolve(), r8.resolve()])
        self.assertIsNone(campaign.page_source(page))

        # Page contains all three thread columns and provenance for all three runs.
        for label in ("1T", "4T", "8T"):
            self.assertIn(f"`{label}`", text)
            self.assertIn(f"algo-lane {label}", text)
        for r in (r1, r4, r8):
            self.assertIn(f"`{r.relative_to(self.root)}/`", text)

        # Re-publishing in ascending order produces byte-identical output.
        first_bytes = page.read_bytes()
        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        self.assertEqual(page.read_bytes(), first_bytes)

        # Index sees full coverage and passes --check (including pin_recorded).
        index_text = (self.root / "result/INDEX.md").read_text()
        self.assertIn("| full | current |", index_text)
        self.assertEqual(gen_index.main(["--check"], root=self.root), 0)

        # check_generated validates the joined page byte for byte.
        self.assertEqual(check_generated.main(["--root", str(self.root)], root=self.root), 0)

        # Hand-editing the joined page must fail check_generated.
        page.write_text(text + "\nhand edit\n")
        self.assertEqual(check_generated.main(["--root", str(self.root), "--no-index"], root=self.root), 1)
        page.write_bytes(first_bytes)
        self.assertEqual(check_generated.main(["--root", str(self.root)], root=self.root), 0)

        # A partial single-run publish must NOT overwrite the full-coverage joined page.
        self.assertEqual(report_run.main(["--run-dir", str(r1)], root=self.root), 0)
        self.assertEqual(publish_report.main([str(r1)], root=self.root), 0)
        self.assertEqual(page.read_bytes(), first_bytes)

        # Downstream consumers (trend, figures, site) work on the joined page.
        self.assertEqual(
            [p.resolve() for p in trend.published_runs()],
            sorted([r1.resolve(), r4.resolve(), r8.resolve()]),
        )
        cur = figures.current_runs([page])
        self.assertEqual(len(cur), 1)
        self.assertIsInstance(cur[0][0], tuple)
        self.assertEqual(cur[0][1]["threads"]["counts"], [1, 4, 8])
        view = site.campaign_view(self.root, self.root / "result")
        self.assertIsNotNone(view)
        self.assertEqual(len([c for c in view["current"] if c["page"]]), 1)
        try:
            import markdown  # noqa: F401
        except ImportError:
            pass
        else:
            site_html = site.write_site(self.root / "result", root=self.root)
            self.assertTrue(site_html.exists())
            self.assertIn("fixture-kernels", site_html.read_text())

    def test_join_v2_runs_preserves_frequency_warning_observer_caveat_and_quiet_cell(self):
        self._enable_v2_descriptor()
        r1 = self._create_run(1, v2=True, with_quiet=True)
        r4 = self._create_run(4, v2=True, below_floor=True, with_quiet=True)
        r8 = self._create_run(8, v2=True, observer_caveat="whole host measured", with_quiet=True)

        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        text = page.read_text()

        # Frequency below-floor warning (recorded; run kept), observer caveat, and per-run quiet_cell all appear.
        self.assertIn("sampled frequency fell below the profile's `min_freq_khz`", text)
        self.assertIn("8T: whole host measured", text)
        self.assertIn("- quiet cell (per joined run):", text)
        self.assertIn("- 1T:", text)
        self.assertIn("- 4T:", text)
        self.assertIn("- 8T:", text)

        self.assertEqual(gen_index.main(["--check"], root=self.root), 0)
        self.assertEqual(check_generated.main(["--root", str(self.root)], root=self.root), 0)

        # Throughput loader reads all three thread counts from the joined tuple.
        joined_cells = throughput.load_run((r1, r4, r8), dtype="f64", order="c")
        self.assertEqual(sorted({k[0] for k in joined_cells}), [1, 4, 8])

    def test_single_run_behaviour_unchanged(self):
        # Suite with a single thread count [1] published via single-run path works verbatim.
        suite_path = self.root / SUITE_REL
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["threads"] = [1]
        suite["runs"][0]["cpu_sets"] = ["0"]
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))
        self.suite_sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()

        def mark_full(m, _):
            m["run_spec"]["covers_declared_suite"] = True

        r1 = self._create_run(1, mutator=mark_full)
        self.assertEqual(report_run.main(["--run-dir", str(r1)], root=self.root), 0)
        self.assertEqual(publish_report.main([str(r1)], root=self.root), 0)

        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        self.assertEqual(campaign.page_source(page).resolve(), r1.resolve())
        self.assertEqual(campaign.page_sources(page), [campaign.page_source(page)])
        self.assertEqual(check_generated.main(["--root", str(self.root)], root=self.root), 0)
        self.assertEqual(gen_index.main(["--check"], root=self.root), 0)

    def test_refuses_missing_thread_count_without_touching_outputs(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        with self.assertRaisesRegex(SystemExit, r"missing declared thread count.*\[8\]"):
            publish_report.main([str(r1), str(r4)], root=self.root)
        self.assertFalse(page.exists())
        self.assertFalse((self.root / "result/INDEX.md").exists())

    def test_refuses_duplicate_run_dir(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        with self.assertRaisesRegex(SystemExit, "duplicate run directory"):
            publish_report.main([str(r1), str(r1), str(r4), str(r8)], root=self.root)

    def test_refuses_duplicate_thread_count_or_cell(self):
        r1a = self._create_run(1, name="20261224T120001Z-t1a")
        r1b = self._create_run(1, name="20261224T120002Z-t1b")
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        with self.assertRaisesRegex(SystemExit, "duplicate thread count 1T"):
            publish_report.main([str(r1a), str(r1b), str(r4), str(r8)], root=self.root)

    def test_refuses_csv_duplicate_cell_in_join_runs(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        # Inject a duplicate 1T row into r4's CSV to test CSV-level duplicate detection directly.
        csv_path = r4 / "run0-small-4t.csv"
        with open(csv_path, "a", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["regime", "family", "dtype", "m", "n", "batch", "row",
                            "threads", "total_ms", "per_item_us", "status", "note"],
            )
            writer.writerow(_v1_rows(1)[0])
        with self.assertRaisesRegex(SystemExit, "duplicate cell"):
            publish_report.join_runs([r1, r4, r8])

    def test_refuses_mixed_revisions_and_metadata(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8_other_rev = self._create_run(8, name="20261224T120008Z-rev2", commit=self.rev2)
        with self.assertRaisesRegex(SystemExit, "mixed library revision"):
            publish_report.main([str(r1), str(r4), str(r8_other_rev)], root=self.root)

        r8_other_harness = self._create_run(
            8, name="20261224T120008Z-harness",
            mutator=lambda m, _: m["harness"].update({"commit": "cafebabe"}),
        )
        with self.assertRaisesRegex(SystemExit, "mixed harness revision"):
            publish_report.main([str(r1), str(r4), str(r8_other_harness)], root=self.root)

        r8_other_power = self._create_run(
            8, name="20261224T120008Z-boost",
            mutator=lambda m, _: m["host"]["power"].update({"cpufreq_boost": "1", "boost_disabled": False}),
        )
        with self.assertRaisesRegex(SystemExit, "mixed host or power state"):
            publish_report.main([str(r1), str(r4), str(r8_other_power)], root=self.root)

        r8_other_vendor = self._create_run(
            8, name="20261224T120008Z-vendor",
            mutator=lambda m, _: m["vendor"].update({"version": "0.4.0"}),
        )
        with self.assertRaisesRegex(SystemExit, "mixed vendor arm"):
            publish_report.main([str(r1), str(r4), str(r8_other_vendor)], root=self.root)

    def test_refuses_mixed_v2_toolkit_and_binary_sha(self):
        self._enable_v2_descriptor()
        r1 = self._create_run(1, v2=True)
        r4 = self._create_run(4, v2=True)
        r8_tk = self._create_run(
            8, name="20261224T120008Z-tk", v2=True,
            mutator=lambda m, _: m["toolkit"].update({"commit": "d" * 40}),
        )
        with self.assertRaisesRegex(SystemExit, "mixed toolkit revision"):
            publish_report.main([str(r1), str(r4), str(r8_tk)], root=self.root)

        r8_bin = self._create_run(
            8, name="20261224T120008Z-bin", v2=True,
            mutator=lambda m, _: m["binary"].update({"sha256": "e" * 64}),
        )
        with self.assertRaisesRegex(SystemExit, "mixed binary SHA-256"):
            publish_report.main([str(r1), str(r4), str(r8_bin)], root=self.root)

    def test_enforces_single_run_gates_on_every_constituent_run(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8_diag = self._create_run(
            8, name="20261224T120008Z-diag",
            mutator=lambda m, _: m.update({"diagnostic_only": True}),
        )
        with self.assertRaisesRegex(SystemExit, "diagnostic_only"):
            publish_report.main([str(r1), str(r4), str(r8_diag)], root=self.root)

        r8_local = self._create_run(
            8, name="20261224T120008Z-local",
            mutator=lambda m, _: m.update({"local_commits_allowed": True}),
        )
        with self.assertRaisesRegex(SystemExit, "allow-local-commits"):
            publish_report.main([str(r1), str(r4), str(r8_local)], root=self.root)

        r8_prerelease = self._create_run(
            8, name="20261224T120008Z-pre",
            mutator=lambda m, _: m.update({"pre_release": True}),
        )
        with self.assertRaisesRegex(SystemExit, "pre_release: true"):
            publish_report.main([str(r1), str(r4), str(r8_prerelease)], root=self.root)

    def test_refuses_bad_quiet_cell_in_one_constituent_run(self):
        self._enable_v2_descriptor()
        r1 = self._create_run(1, v2=True, with_quiet=True)
        r4 = self._create_run(4, v2=True, with_quiet=True)

        def break_quiet(m, run_dir):
            bad = _make_quiet_record("bad-q", accepted=False, restored_ok=False)
            m["quiet_cell"] = bad
            (run_dir / quiet_cell.QUIET_SIDECAR_NAME).write_text(json.dumps(bad) + "\n")

        r8_bad_qc = self._create_run(8, name="20261224T120008Z-badqc", v2=True, mutator=break_quiet)
        with self.assertRaisesRegex(SystemExit, "non-accepted quiet_cell"):
            publish_report.main([str(r1), str(r4), str(r8_bad_qc)], root=self.root)

    def test_refuses_bad_allocation_and_unmeasured_frequency_in_constituent_run(self):
        self._enable_v2_descriptor()
        r1 = self._create_run(1, v2=True)
        r4 = self._create_run(4, v2=True)

        def break_alloc(m, _):
            m["threads"]["allocation"]["ok"] = False
            m["threads"]["allocation"]["rows"]["8"]["matches_declaration"] = False
            m["threads"]["allocation"]["rows"]["8"]["problems"] = ["CPU set mismatch"]

        r8_bad_alloc = self._create_run(8, name="20261224T120008Z-badalloc", v2=True, mutator=break_alloc)
        with self.assertRaisesRegex(SystemExit, "threads.allocation.ok is false"):
            publish_report.main([str(r1), str(r4), str(r8_bad_alloc)], root=self.root)

        def break_freq(m, _):
            row = m["threads"]["frequency"]["rows"]["8"]
            row["status"] = "unmeasured"
            row["problems"] = ["no frequency samples"]
            m["threads"]["frequency"]["ok"] = False

        r8_unmeas = self._create_run(8, name="20261224T120008Z-unmeas", v2=True, mutator=break_freq)
        with self.assertRaisesRegex(SystemExit, "missing frequency evidence"):
            publish_report.main([str(r1), str(r4), str(r8_unmeas)], root=self.root)

    def test_join_allows_homogeneous_nodes_of_same_partition(self):
        r1 = self._create_run(1, mutator=lambda m, _: m["host"].update({"hostname": "node01"}))
        r4 = self._create_run(4, mutator=lambda m, _: m["host"].update({"hostname": "node02"}))
        r8 = self._create_run(8, mutator=lambda m, _: m["host"].update({"hostname": "node01"}))

        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        self.assertIn("`node01, node02`", page.read_text())
        self.assertEqual(check_generated.main(["--root", str(self.root)], root=self.root), 0)

    def test_refuses_mixed_timing_policy(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8_tp = self._create_run(
            8, name="20261224T120008Z-tp",
            mutator=lambda m, _: m["timing_policy"].update({"minimum_untimed_priming_ms": 100}),
        )
        with self.assertRaisesRegex(SystemExit, "mixed timing_policy"):
            publish_report.main([str(r1), str(r4), str(r8_tp)], root=self.root)

    def test_refuses_mixed_upstream_revision_and_merges_population_skipped(self):
        r1 = self._create_run(
            1, mutator=lambda m, _: m["run_spec"]["populations"][0].update({"skipped": ["solve/4"]}),
        )
        r4 = self._create_run(
            4, mutator=lambda m, _: m["run_spec"]["populations"][0].update({"skipped": ["solve/8"]}),
        )
        r8 = self._create_run(8)
        _, joined, _ = publish_report.join_runs([r1, r4, r8])
        self.assertEqual(joined["run_spec"]["populations"][0]["skipped"], ["solve/4", "solve/8"])

        # Mixed upstream commit is rejected before publication.
        up_a = {"url": "https://example.invalid/up", "commit": "1" * 40, "version": "1.0", "ref": "v1", "dirty": False}
        up_b = {"url": "https://example.invalid/up", "commit": "2" * 40, "version": "1.0", "ref": "v1", "dirty": False}
        m1 = campaign.load(r1 / "run.yaml")
        m4 = campaign.load(r4 / "run.yaml")
        m8 = campaign.load(r8 / "run.yaml")
        m1["upstream"] = up_a
        m4["upstream"] = up_a
        m8["upstream"] = up_b
        with self.assertRaisesRegex(SystemExit, "mixed upstream revision"):
            publish_report.join_manifests([(r1, m1), (r4, m4), (r8, m8)])


if __name__ == "__main__":
    unittest.main()
