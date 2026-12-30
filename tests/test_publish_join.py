"""Tests for joining multiple archived per-thread-count runs into one published page (#191)."""
import contextlib
import copy
import csv
import hashlib
import io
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
                    mutator=None, cpu_set=None):
        run_name = name or f"20261224T1200{threads:02d}Z-t{threads}"
        run_dir = self.root / "data/results/fixture-cpu/fixture-kernels" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._base_manifest(
            threads, commit=commit, timestamp=timestamp, v2=v2, label=run_name,
            below_floor=below_floor, observer_caveat=observer_caveat, with_quiet=with_quiet,
            cpu_set=cpu_set,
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

        # check_generated validates the joined page byte for byte under --all.
        self.assertEqual(check_generated.main(["--root", str(self.root), "--all"], root=self.root), 0)

        # Hand-editing the joined page must fail check_generated --all (and --run).
        page.write_text(text + "\nhand edit\n")
        self.assertEqual(check_generated.main(["--root", str(self.root), "--all", "--no-index"], root=self.root), 1)
        self.assertEqual(
            check_generated.main(["--root", str(self.root), "--run", str(r1), "--no-index"], root=self.root), 1
        )
        page.write_bytes(first_bytes)
        self.assertEqual(check_generated.main(["--root", str(self.root), "--all"], root=self.root), 0)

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

    def test_join_merges_per_thread_narrowed_population_grids(self):
        def narrowed(t):
            def mutate(m, _):
                populations = []
                for p in m["run_spec"]["populations"]:
                    populations.append({**p, "threads": [t]})
                if t in (4, 8):
                    populations.append({
                        "regime": "scoped", "families": ["mul", "solve"],
                        "n": ["4"], "batch": [1], "threads": [t],
                    })
                m["run_spec"]["populations"] = populations
            return mutate

        r1 = self._create_run(1, mutator=narrowed(1))
        r4 = self._create_run(4, mutator=narrowed(4))
        r8 = self._create_run(8, mutator=narrowed(8))
        suite = campaign.load(self.root / SUITE_REL)
        suite["runs"][0]["populations"].append({
            "regime": "scoped", "groups": ["core"], "n": ["4"], "batch": [1],
            "profiles": ["fixture-cpu"], "threads": [4, 8],
        })
        sources = [(r, campaign.load(r / "run.yaml")) for r in (r1, r4, r8)]
        _, joined = publish_report.join_manifests(sources, suite=suite)
        by_regime = {p["regime"]: p for p in joined["run_spec"]["populations"]}
        self.assertEqual(by_regime["small"]["threads"], [1, 4, 8])
        self.assertEqual(by_regime["scoped"]["threads"], [4, 8])
        self.assertEqual(campaign.coverage_of(suite, joined), "full")

    def test_join_refuses_missing_regime_without_population_threads(self):
        # A suite whose manifests carry no per-population `threads` (the old shape): every
        # population was timed at the run's whole `threads.counts`, so a run that dropped a
        # regime did not measure that regime at its budget. The join must refuse it.
        suite_path = self.root / SUITE_REL
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["threads"] = [1, 2]
        suite["runs"][0]["cpu_sets"] = ["0", "0-1"]
        suite["runs"][0]["populations"] = [
            {"regime": "small", "groups": ["core"], "n": ["4", "8"], "batch": [1]},
            {"regime": "other", "groups": ["core"], "n": ["4"], "batch": [1]},
        ]
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))
        self.suite_sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()
        all_pops = [
            {"regime": "small", "families": ["mul", "solve"], "n": ["4", "8"], "batch": [1]},
            {"regime": "other", "families": ["mul", "solve"], "n": ["4"], "batch": [1]},
        ]

        def populations(regimes):
            def mutate(m, _):
                m["run_spec"]["populations"] = [
                    copy.deepcopy(p) for p in all_pops if p["regime"] in regimes
                ]
            return mutate

        r1 = self._create_run(1, cpu_set="0", mutator=populations({"small", "other"}))
        r2 = self._create_run(2, cpu_set="0-1", mutator=populations({"small"}))
        sources = [(r, campaign.load(r / "run.yaml")) for r in (r1, r2)]
        suite = campaign.load(suite_path)
        with self.assertRaisesRegex(SystemExit, "mixed run_spec.populations"):
            publish_report.join_manifests(sources, suite=suite)

        # The same grid with no dropped regime still joins and covers the suite.
        r2_full = self._create_run(
            2, name="20261224T120002Z-t2full", cpu_set="0-1",
            mutator=populations({"small", "other"}),
        )
        _, joined = publish_report.join_manifests(
            [(r1, campaign.load(r1 / "run.yaml")), (r2_full, campaign.load(r2_full / "run.yaml"))],
            suite=suite,
        )
        self.assertEqual(campaign.coverage_of(suite, joined), "full")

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
        self.assertEqual(check_generated.main(["--root", str(self.root), "--all"], root=self.root), 0)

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

    def test_b1_dropped_thread_count_stays_indexed_as_declaration_changed_and_readable(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        self.assertTrue(page.exists())

        # Later, the suite drops 8T from its declaration ([1, 4, 8] -> [1, 4]).
        suite_path = self.root / SUITE_REL
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["threads"] = [1, 4]
        suite["runs"][0]["cpu_sets"] = ["0", "0-3"]
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))

        # Publishing a new join with the dropped 8T still fails closed.
        with self.assertRaisesRegex(SystemExit, r"undeclared thread count\(s\) \[8\]"):
            publish_report.main([str(r1), str(r4), str(r8)], root=self.root)

        # Readers must NOT drop the existing joined page: gen_index reports `declaration-changed`.
        found = gen_index.collect()
        self.assertEqual(found["join_errors"], [])
        self.assertEqual(len(found["pages"]), 1)
        self.assertEqual(found["pages"][0]["coverage"], "declaration-changed")
        self.assertEqual(gen_index.main(["--write"], root=self.root), 0)
        self.assertIn("| declaration-changed | current |", (self.root / "result/INDEX.md").read_text())
        self.assertEqual(gen_index.main(["--check"], root=self.root), 0)

        # published_full returns False (declaration-changed, not unreadable None).
        self.assertIs(publish_report.published_full(page, suite), False)

        # figures.current_runs still reads the joined page with all three thread counts.
        cur = figures.current_runs([page])
        self.assertEqual(len(cur), 1)
        self.assertEqual(cur[0][1]["threads"]["counts"], [1, 4, 8])

        # check_generated still validates the joined page cleanly under --all too.
        self.assertEqual(check_generated.main(["--root", str(self.root), "--all"], root=self.root), 0)

    def test_b1_unreadable_join_is_reported_not_silently_skipped(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        suite = yaml.safe_load((self.root / SUITE_REL).read_text())

        # Corrupt r8/run.yaml so the join is genuinely invalid (mixed library revision).
        m8 = campaign.load(r8 / "run.yaml")
        m8["library"]["commit"] = self.rev2
        (r8 / "run.yaml").write_text(yaml.safe_dump(m8, sort_keys=False))

        # gen_index reports the unreadable join instead of silently dropping the page.
        found = gen_index.collect()
        self.assertEqual(len(found["join_errors"]), 1)
        self.assertIn("mixed library revision", found["join_errors"][0])

        err_check = io.StringIO()
        with contextlib.redirect_stderr(err_check):
            self.assertEqual(gen_index.main(["--check"], root=self.root), 1)
        self.assertIn("unreadable joined runs", err_check.getvalue())
        self.assertIn("mixed library revision", err_check.getvalue())

        err_write = io.StringIO()
        with contextlib.redirect_stderr(err_write):
            self.assertEqual(gen_index.main(["--write"], root=self.root), 1)
        self.assertIn("unreadable joined runs", err_write.getvalue())

        # figures.current_runs fails loudly instead of silently skipping the chart.
        with self.assertRaisesRegex(SystemExit, r"unreadable joined runs.*mixed library revision"):
            figures.current_runs([page])

        # check_generated fails and reports the refusal reason.
        out_cg = io.StringIO()
        with contextlib.redirect_stdout(out_cg):
            self.assertEqual(check_generated.main(["--root", str(self.root), "--no-index"], root=self.root), 1)
        self.assertIn("mixed library revision", out_cg.getvalue())

        # published_full warns on stderr instead of silently swallowing the failure.
        err_pf = io.StringIO()
        with contextlib.redirect_stderr(err_pf):
            self.assertIsNone(publish_report.published_full(page, suite))
        self.assertIn("mixed library revision", err_pf.getvalue())

        # Retired suite path in gen_index.py (:265) also reports unreadable joins.
        suite_backup = (self.root / SUITE_REL).read_text()
        (self.root / SUITE_REL).unlink()
        try:
            retired_found = gen_index.collect()
            self.assertEqual(len(retired_found["join_errors"]), 1)
            self.assertIn("mixed library revision", retired_found["join_errors"][0])
        finally:
            (self.root / SUITE_REL).write_text(suite_backup)

        # Missing constituent run.yaml is also reported everywhere, never silently skipped.
        (r8 / "run.yaml").unlink()
        missing_found = gen_index.collect()
        self.assertEqual(len(missing_found["join_errors"]), 1)
        self.assertIn("missing run.yaml", missing_found["join_errors"][0])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(gen_index.main(["--check"], root=self.root), 1)
        with self.assertRaisesRegex(SystemExit, "missing run.yaml"):
            figures.current_runs([page])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check_generated.main(["--root", str(self.root), "--no-index"], root=self.root), 1)
        err_pf_missing = io.StringIO()
        with contextlib.redirect_stderr(err_pf_missing):
            self.assertIsNone(publish_report.published_full(page, suite))
        self.assertIn("missing run.yaml", err_pf_missing.getvalue())

    def test_b2_refuses_mixed_provenance_fields(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        base1 = campaign.load(r1 / "run.yaml")
        base4 = campaign.load(r4 / "run.yaml")
        base8 = campaign.load(r8 / "run.yaml")
        # Populate optional provenance fields identically on all three runs first.
        for m in (base1, base4, base8):
            m["host"]["numa"] = {"nodes": 2, "balancing": "0", "cpulists": {"0": "0-3", "1": "4-7"}}
            m["host"]["power"]["smt"] = {"active": "0", "control": "off"}
            m["build"] = {
                "toolchain": {
                    "rustc": "rustc 1.85.0",
                    "rustc_release": "1.85.0",
                    "rustflags": "-C target-cpu=native",
                    "target_cpu": "native",
                }
            }
            m["harness"]["url"] = "https://example.invalid/campaign"
            m["upstream"] = {
                "url": "https://example.invalid/upstream",
                "commit": "1" * 40,
                "version": "1.0",
                "ref": "v1.0",
                "dirty": False,
            }
            m["providers"][0]["tag"] = "v0.1.0"

        # Sanity: identical provenance joins cleanly.
        publish_report.join_manifests([(r1, base1), (r4, base4), (r8, base8)])

        cases = [
            ("host.l3", lambda m: m["host"].update({"l3": "16 MiB"}), "mixed host or power state"),
            ("host.l3_domains", lambda m: m["host"].update({"l3_domains": "0-3: 4 MiB; 4-7: 4 MiB"}),
             "mixed host or power state"),
            ("host.numa.nodes", lambda m: m["host"]["numa"].update({"nodes": 4}), "mixed host or power state"),
            ("host.numa.balancing", lambda m: m["host"]["numa"].update({"balancing": "1"}),
             "mixed host or power state"),
            ("host.numa.cpulists", lambda m: m["host"]["numa"]["cpulists"].update({"0": "0-1"}),
             "mixed host or power state"),
            ("host.power.smt", lambda m: m["host"]["power"]["smt"].update({"active": "1"}),
             "mixed host or power state"),
            ("vendor.build_env", lambda m: m["vendor"].update({"build_env": "FIXTURE_DYNAMIC_ARCH=0"}),
             "mixed vendor arm"),
            ("vendor.procs", lambda m: m["vendor"].update({"procs": 16}), "mixed vendor arm"),
            ("build.toolchain.rustc", lambda m: m["build"]["toolchain"].update({"rustc": "rustc 1.86.0"}),
             "mixed build.toolchain"),
            ("build.toolchain.rustflags",
             lambda m: m["build"]["toolchain"].update({"rustflags": "-C target-cpu=znver4"}),
             "mixed build.toolchain"),
            ("build.toolchain.target_cpu", lambda m: m["build"]["toolchain"].update({"target_cpu": "znver4"}),
             "mixed build.toolchain"),
            ("build.toolchain.missing", lambda m: m.pop("build"), "mixed build.toolchain"),
            ("threads.env", lambda m: m["threads"]["env"].update({"OMP_NUM_THREADS": "1"}),
             "mixed threads.env"),
            ("library.url", lambda m: m["library"].update({"url": "https://example.invalid/other-rs"}),
             "mixed library revision"),
            ("upstream.url", lambda m: m["upstream"].update({"url": "https://example.invalid/other-up"}),
             "mixed upstream revision"),
            ("harness.url", lambda m: m["harness"].update({"url": "https://example.invalid/other-campaign"}),
             "mixed harness revision"),
            ("providers.tag", lambda m: m["providers"][0].update({"tag": "v0.2.0"}),
             "mixed provider metadata"),
        ]
        for label, mutate, expected_msg in cases:
            with self.subTest(field=label):
                m8 = copy.deepcopy(base8)
                mutate(m8)
                with self.assertRaisesRegex(SystemExit, expected_msg):
                    publish_report.join_manifests([(r1, base1), (r4, base4), (r8, m8)])

    def test_b2_prints_per_run_differing_fields(self):
        self._enable_v2_descriptor()
        r1 = self._create_run(
            1, v2=True, timestamp="2026-12-24T12:00:01Z",
            mutator=lambda m, _: m["host"].update({"hostname": "node01"}),
        )
        r4 = self._create_run(
            4, v2=True, timestamp="2026-12-24T12:05:04Z", observer_caveat="shared domain 4T",
            mutator=lambda m, _: m["host"].update({"hostname": "node02"}),
        )
        r8 = self._create_run(
            8, v2=True, timestamp="2026-12-24T12:10:08Z", observer_caveat="whole host 8T",
            mutator=lambda m, _: m["host"].update({"hostname": "node01"}),
        )
        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        text = page.read_text()
        self.assertIn("- timestamps (per joined run): 1T: `2026-12-24T12:00:01Z`, "
                      "4T: `2026-12-24T12:05:04Z`, 8T: `2026-12-24T12:10:08Z`", text)
        self.assertIn("- hostnames (per joined run): 1T: `node01`, 4T: `node02`, 8T: `node01`", text)
        self.assertIn("4T: shared domain 4T; 8T: whole host 8T", text)
        self.assertIn("recorder affinity `4T: 0-3; 8T: 0-7`", text)
        self.assertEqual(check_generated.main(["--root", str(self.root), "--all"], root=self.root), 0)

    def test_d1_joined_page_stays_stable_across_renderer_changes(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))

        # Turn the fixture campaign into a git repo so `--base` tracks changes.
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "publish joined page")

        self.assertEqual(check_generated.main(["--root", str(self.root), "--base", "HEAD"], root=self.root), 0)
        self.assertEqual(check_generated.main(["--root", str(self.root), "--all"], root=self.root), 0)

        # Simulate an older joined page committed before a renderer format change: body differs
        # from today's renderer, while the canonical header and archived runs are unchanged.
        original_text = page.read_text()
        page.write_text(original_text + "\n<!-- older renderer prose -->\n")
        git(self.root, "commit", "-q", "-am", "older joined page format")

        # Unchanged since --base (and under bare check_generated): must STAY VALID without
        # requiring mandatory re-publishing.
        self.assertEqual(check_generated.main(["--root", str(self.root), "--base", "HEAD"], root=self.root), 0)
        self.assertEqual(check_generated.main(["--root", str(self.root)], root=self.root), 0)
        # Under --all, re-rendering compares against today's renderer and flags the difference.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                check_generated.main(["--root", str(self.root), "--all", "--no-index"], root=self.root), 1
            )

        # Hand-editing the joined page itself makes it changed since --base, so --base catches it.
        page.write_text(original_text + "\n<!-- hand edit after base -->\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                check_generated.main(["--root", str(self.root), "--base", "HEAD", "--no-index"], root=self.root), 1
            )
        # Restore page to HEAD, then modify one constituent run's CSV: --base catches that too.
        git(self.root, "checkout", "--", str(page.relative_to(self.root)))
        csv_path = r4 / "run0-small-4t.csv"
        csv_orig = csv_path.read_bytes()
        csv_path.write_bytes(csv_orig.replace(b"0.4000", b"0.5000", 1))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                check_generated.main(["--root", str(self.root), "--base", "HEAD", "--no-index"], root=self.root), 1
            )
        csv_path.write_bytes(csv_orig)
        self.assertEqual(check_generated.main(["--root", str(self.root), "--base", "HEAD"], root=self.root), 0)

        # Non-canonical header order is always rejected even without --all or --base.
        non_canonical = publish_report.joined_page_header(
            [r8.relative_to(self.root), r1.relative_to(self.root), r4.relative_to(self.root)]
        )
        page.write_text(non_canonical + original_text.split("\n\n", 1)[1])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check_generated.main(["--root", str(self.root), "--no-index"], root=self.root), 1)
        git(self.root, "checkout", "--", str(page.relative_to(self.root)))

    def test_d2_bare_check_generated_accepts_hand_edited_joined_page_body(self):
        r1 = self._create_run(1)
        r4 = self._create_run(4)
        r8 = self._create_run(8)
        self.assertEqual(publish_report.main([str(r1), str(r4), str(r8)], root=self.root), 0)
        page = publish_report.page_path(campaign.load(r1 / "run.yaml"))
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "publish joined page")

        # A hand edit of the joined page's body (header untouched) is not compared by bare
        # check_generated: only the provenance header and archived manifests are checked.
        page.write_text(page.read_text() + "\n<!-- hand edit of joined body -->\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(check_generated.main(["--root", str(self.root)], root=self.root), 0)
        self.assertIn("1 joined pages not re-rendered, the index: ok", out.getvalue())

        # --base (uncommitted changes relative to HEAD), --all and a matching --run re-render
        # the joined page and detect the body edit.
        for args in (
            ["--base", "HEAD"],
            ["--all"],
            ["--run", str(r1)],
        ):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(
                    check_generated.main(["--root", str(self.root), *args, "--no-index"], root=self.root), 1
                )
            self.assertIn("0 joined pages not re-rendered", out.getvalue())

        # Committing the edit leaves --base HEAD with no change, while a pre-change ref catches it.
        git(self.root, "commit", "-q", "-am", "hand edit committed")
        self.assertEqual(check_generated.main(["--root", str(self.root), "--base", "HEAD"], root=self.root), 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                check_generated.main(["--root", str(self.root), "--base", "HEAD~1", "--no-index"], root=self.root), 1
            )

    def test_run_outside_root_is_written_as_is_without_relative_to_error(self):
        r1 = self._create_run(1)
        outside = (pathlib.Path(self.tmp.name) / "outside-run").resolve()
        shutil.copytree(r1, outside)
        manifest = campaign.load(outside / "run.yaml")
        rows = report_run.read_rows([outside / f for f in manifest["result_files"]])
        suite = campaign.load(self.root / SUITE_REL)
        report = report_run.render(manifest, suite, rows, outside)
        self.assertIn(f"- raw data: `{outside}/`", report)
        (outside / "report.md").write_text(report)

        # The joined-runs raw-data line uses the same fallback for each source directory.
        joined = report_run.render(manifest, suite, rows, outside,
                                   source_runs=[(outside, manifest)])
        self.assertIn(f"`{outside}/`", joined)

        # Publishing writes the path as it is instead of raising relative_to's ValueError.
        self.assertEqual(campaign.relative_or_self(outside, self.root), outside)
        with mock.patch.object(publish_report, "_write_published_page", return_value=0) as write:
            self.assertEqual(publish_report.publish(outside), 0)
        content = write.call_args.args[4]
        source_label = write.call_args.args[5]
        self.assertTrue(content.startswith(publish_report.page_header(outside)))
        self.assertEqual(source_label, str(outside))

    def test_b3_all_fail_closed_rejections_table_driven(self):
        self._enable_v2_descriptor()
        r1 = self._create_run(1, v2=True)
        r4 = self._create_run(4, v2=True)
        r8 = self._create_run(8, v2=True)
        base1 = campaign.load(r1 / "run.yaml")
        base4 = campaign.load(r4 / "run.yaml")
        base8 = campaign.load(r8 / "run.yaml")

        # 1. Arity and duplicate-dir checks in join_manifests & publish_joined.
        with self.assertRaisesRegex(SystemExit, "joining runs requires at least two run directories"):
            publish_report.join_manifests([(r1, base1)])
        with self.assertRaisesRegex(SystemExit, "publish_joined requires at least two run directories"):
            publish_report.publish_joined([r1])
        with self.assertRaisesRegex(SystemExit, "duplicate run directory"):
            publish_report.join_manifests([(r1, base1), (r1, base1)])

        # 2. Missing suite declaration with check_coverage=True.
        no_suite_1 = copy.deepcopy(base1)
        no_suite_4 = copy.deepcopy(base4)
        no_suite_1["suite_id"] = "nonexistent-suite"
        no_suite_4["suite_id"] = "nonexistent-suite"
        with self.assertRaisesRegex(SystemExit, "has no declaration; nothing to publish against"):
            publish_report.join_manifests([(r1, no_suite_1), (r4, no_suite_4)], suite=None, check_coverage=True)

        # 3. Table-driven cross-run manifest rejections covering every check in join_manifests.
        def _set_collector(m, name="py-ref", cmd=None, env=None, skipped=None):
            m.pop("vendor", None)
            m["collector"] = {
                "name": name,
                "command": cmd if cmd is not None else ["python3", "ref.py"],
                "env": env if env is not None else {"OMP_NUM_THREADS": "{threads}"},
                "skipped_families": skipped if skipped is not None else {},
            }

        def _set_verify_diag(m, **overrides):
            v = {
                "grid": {"n": ["4", "8"]},
                "diagnostics": ["sum", "sum_sq", "max_abs", "weighted"],
                "tolerance": 1e-9,
                "full_tensor_below": 64,
                "full_tensor_rtol": 1e-8,
                "full_tensor_atol": 1e-10,
                "arms": ["algo", "openblas"],
                "ok": True,
                "status": "clean",
                "cells": [],
            }
            v.update(overrides)
            m["verification"] = v

        def _exact_cell(threads, family="mul", shape="4", batch=1):
            return {
                "regime": "small", "family": family, "shape": shape,
                "dtype": "f64", "order": "", "threads": threads, "batch": batch,
            }

        manifest_cases = [
            ("mixed_suite_id", None, lambda m: m.update({"suite_id": "other-suite"}),
             "mixed suite_id"),
            ("mixed_suite_file", None, lambda m: m.update({"suite_file": "benchmarks/suites/other.yaml"}),
             "mixed suite declaration"),
            ("mixed_suite_sha256", None, lambda m: m.update({"suite_sha256": "0" * 64}),
             "mixed suite declaration"),
            ("mixed_target_profile", None, lambda m: m.update({"target_profile": "other-cpu"}),
             "mixed target_profile"),
            ("mixed_vendor_linkage", None, lambda m: m["vendor"].update({"linkage": "shared"}),
             "mixed vendor arm"),
            ("mixed_collector_name", lambda ms: [_set_collector(x) for x in ms],
             lambda m: _set_collector(m, name="other-col"),
             "mixed external collector"),
            ("mixed_collector_command", lambda ms: [_set_collector(x) for x in ms],
             lambda m: _set_collector(m, cmd=["python3", "other.py"]),
             "mixed external collector"),
            ("mixed_collector_env", lambda ms: [_set_collector(x) for x in ms],
             lambda m: _set_collector(m, env={"OMP_NUM_THREADS": "1"}),
             "mixed external collector"),
            ("mixed_collector_skipped", lambda ms: [_set_collector(x) for x in ms],
             lambda m: _set_collector(m, skipped={"solve": "unsupported"}),
             "mixed external collector"),
            ("mixed_library_dirty", None, lambda m: m["library"].update({"dirty": True}),
             "mixed library revision"),
            ("mixed_library_features", None, lambda m: m["library"].update({"features": ["other"]}),
             "mixed library revision"),
            ("mixed_timing_policy_version", None,
             lambda m: m["timing_policy"].update({"version": 1}),
             "mixed timing_policy"),
            ("mixed_harness_dirty", None, lambda m: m["harness"].update({"dirty": True}),
             "mixed harness revision"),
            ("mixed_toolkit_dirty", None, lambda m: m["toolkit"].update({"dirty": True}),
             "mixed toolkit revision"),
            ("mixed_binary_sha256", None, lambda m: m["binary"].update({"sha256": "f" * 64}),
             "mixed binary SHA-256"),
            ("mixed_providers_version", None, lambda m: m["providers"][1].update({"version": "0.4.0"}),
             "mixed provider metadata"),
            ("mixed_providers_sha256", None, lambda m: m["providers"][1].update({"sha256": "9" * 64}),
             "mixed provider metadata"),
            ("mixed_timing_policy_reps", None, lambda m: m["timing_policy"].update({"repetitions": 5}),
             "mixed timing_policy"),
            ("mixed_host_cpu", None, lambda m: m["host"].update({"cpu": "Other CPU"}),
             "mixed host or power state"),
            ("mixed_host_role", None, lambda m: m["host"].update({"role": "development"}),
             "mixed host or power state"),
            ("mixed_threads_pinned", None, lambda m: m["threads"].update({"pinned": False}),
             "mixed threads.pinned"),
            ("mixed_threads_env", None, lambda m: m["threads"]["env"].update({"OPENBLAS_NUM_THREADS": "1"}),
             "mixed threads.env"),
            ("mixed_harness_env", lambda ms: [x.update({"harness_env": {"FOO": "1"}}) for x in ms],
             lambda m: m.update({"harness_env": {"FOO": "2"}}),
             "mixed harness_env"),
            ("mixed_guards_attempts", None, lambda m: m["guards"].update({"attempts": 9}),
             "mixed guards configuration"),
            ("mixed_guards_missing", None, lambda m: m.update({"guards": {}}),
             "mixed guards configuration"),
            ("mixed_verification_grid_n",
             lambda ms: [_set_verify_diag(x) for x in ms],
             lambda m: _set_verify_diag(m, grid={"n": ["4"]}),
             "mixed verification settings"),
            ("mixed_verification_tolerance",
             lambda ms: [_set_verify_diag(x) for x in ms],
             lambda m: _set_verify_diag(m, tolerance=1e-6),
             "mixed verification settings"),
            ("mixed_run_spec_engines", None,
             lambda m: m["run_spec"].update({"engines": ["algo-lane", "blas-openblas"]}),
             "mixed run_spec.engines"),
            ("mixed_run_spec_dtypes", None,
             lambda m: m["run_spec"].update({"dtypes": ["f32"]}),
             "mixed run_spec.dtypes"),
            ("mixed_run_spec_aa", None,
             lambda m: m["run_spec"].update({"aa": 5}),
             "mixed run_spec.aa"),
            ("mixed_run_spec_order", None,
             lambda m: m["run_spec"].update({"order": ["c"]}),
             "mixed run_spec.order"),
            ("mixed_exact_cells_vs_population_grid", None,
             lambda m: m["run_spec"].update({"cells": [_exact_cell(8)]}),
             "cannot join exact-cell run with population-grid run"),
            ("mixed_run_spec_populations", None,
             lambda m: m["run_spec"]["populations"][0].update({"n": ["4", "8", "16"]}),
             "mixed run_spec.populations"),
            ("empty_thread_counts", None,
             lambda m: m["threads"].update({"counts": []}),
             "declares no thread counts"),
            ("duplicate_thread_count", None,
             lambda m: m["threads"].update({"counts": [4]}),
             "duplicate thread count 4T"),
            ("undeclared_thread_count", None,
             lambda m: m["threads"].update({"counts": [16]}),
             r"undeclared thread count\(s\) \[16\]"),
            ("duplicate_exact_cell",
             lambda ms: [
                 ms[0]["run_spec"].update({"cells": [_exact_cell(1)]}),
                 ms[1]["run_spec"].update({"cells": [_exact_cell(4)]}),
                 ms[2]["run_spec"].update({"cells": [_exact_cell(8)]}),
             ],
             lambda m: m["run_spec"].update({"cells": [_exact_cell(1)]}),
             "duplicate cell"),
            ("partial_threads_allocation", None,
             lambda m: m["threads"].pop("allocation"),
             "some joined runs record threads.allocation and others do not"),
            ("mixed_allocation_source", None,
             lambda m: m["threads"]["allocation"].update({"source": "sched_getaffinity"}),
             "mixed threads.allocation.source"),
            ("mixed_allocation_required_placement", None,
             lambda m: m["threads"]["allocation"].update({"required_placement": "declared"}),
             "mixed threads.allocation.required_placement"),
            ("partial_threads_frequency", None,
             lambda m: m["threads"].pop("frequency"),
             "some joined runs record threads.frequency and others do not"),
            ("mixed_frequency_interval", None,
             lambda m: m["threads"]["frequency"].update({"interval_s": 1.0}),
             "mixed threads.frequency interval_s/source"),
        ]
        for name, prep, mutate_third, expected_msg in manifest_cases:
            with self.subTest(case=name):
                ms = [copy.deepcopy(base1), copy.deepcopy(base4), copy.deepcopy(base8)]
                if prep is not None:
                    prep(ms)
                mutate_third(ms[2])
                with self.assertRaisesRegex(SystemExit, expected_msg):
                    publish_report.join_manifests([(r1, ms[0]), (r4, ms[1]), (r8, ms[2])])

        # 4. join_runs & render_joined_page fail-closed checks (missing run.yaml, result_files, outside root).
        missing_dir = self.root / "data/results/fixture-cpu/fixture-kernels/does-not-exist"
        with self.assertRaisesRegex(SystemExit, "does not exist; nothing published"):
            publish_report.join_runs([r1, r4, missing_dir])

        r8_empty_files = self._create_run(
            8, name="20261224T120008Z-emptyfiles", v2=True,
            mutator=lambda m, _: m.update({"result_files": []}),
        )
        with self.assertRaisesRegex(SystemExit, "names no result files"):
            publish_report.join_runs([r1, r4, r8_empty_files])

        r8_missing_csv = self._create_run(8, name="20261224T120008Z-missingcsv", v2=True)
        (r8_missing_csv / "run0-small-8t.csv").unlink()
        with self.assertRaisesRegex(SystemExit, "is missing result files named by run.yaml"):
            publish_report.join_runs([r1, r4, r8_missing_csv])

        outside_dir = pathlib.Path(self.tmp.name) / "outside-run"
        shutil.copytree(r8, outside_dir)
        with self.assertRaisesRegex(SystemExit, "is outside the campaign root"):
            publish_report.render_joined_page([r1, r4, outside_dir])

        # 5. Different target published page when page_name includes {timing}.
        cfg_path = self.root / "benchmarks/campaign.yaml"
        cfg_orig = cfg_path.read_text()
        try:
            cfg = yaml.safe_load(cfg_orig)
            cfg["page_name"] = "{library12}{version}{vendor}{dirty}{timing}"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            descriptor.set_root(self.root)
            m8_v1 = copy.deepcopy(base8)
            m8_v1["timing_policy"]["version"] = 1
            with self.assertRaisesRegex(SystemExit, "joined runs target different published pages"):
                publish_report.join_manifests([(r1, base1), (r4, base4), (r8, m8_v1)])
        finally:
            cfg_path.write_text(cfg_orig)
            descriptor.set_root(self.root)


if __name__ == "__main__":
    unittest.main()
