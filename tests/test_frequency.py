"""Unit tests for the per-row clock/temperature sampler (#119).

Nothing here reads the host's real /sys: every test builds a fake tree (and, where a clock is
needed, a fake clock), so the expected min/mean/max are exact and the test stays small.
"""
import contextlib
import csv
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
    declarations,
    descriptor,
    frequency,
    jsonschema_lite,
    publish_report,
    quiet_cell,
    record_run,
    validate_run,
)


def fake_sysfs(root, freqs, temps=(45.0,)):
    """A sysfs tree with one cpufreq file per CPU and one hwmon temp file per value."""
    root = pathlib.Path(root)
    for cpu, khz in freqs.items():
        directory = root / f"sys/devices/system/cpu/cpu{cpu}/cpufreq"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "scaling_cur_freq").write_text(str(khz))
    hwmon = root / "sys/class/hwmon/hwmon0"
    hwmon.mkdir(parents=True, exist_ok=True)
    for stale in hwmon.glob("temp*_input"):
        stale.unlink()
    for index, celsius in enumerate(temps, start=1):
        (hwmon / f"temp{index}_input").write_text(str(int(celsius * 1000)))
    return root


class FrequencyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        from tests.frequency_fixture import patch_rehearsal
        patch_rehearsal(self)

    def test_min_mean_max_are_exact_at_a_fixed_fake_clock(self):
        freqs = fake_sysfs(self.root / "sysfs", {0: 3_000_000, 1: 2_999_000}, (45.0, 47.5))
        clock = iter([100.0, 110.0, 120.0])
        sampler = frequency.Sampler({0, 1}, root=freqs, clock=lambda: next(clock))
        # The clock is fake and time does not advance between takes, so the test is exact.
        for khz0, khz1, temp in ((3_000_000, 2_999_000, 45.0),
                                 (2_998_000, 3_000_000, 47.5),
                                 (3_000_000, 2_998_000, 46.0)):
            fake_sysfs(freqs, {0: khz0, 1: khz1}, (temp,))
            sampler.take()
        self.assertEqual([s["timestamp"] for s in sampler.samples], [100.0, 110.0, 120.0])
        summary = frequency.summarise(sampler.samples)
        self.assertEqual(summary["freq_khz"]["min"], 2_998_000)
        self.assertEqual(summary["freq_khz"]["median"], 2_999_500.0)
        self.assertEqual(summary["freq_khz"]["mean"], round(17_995_000 / 6, 3))
        self.assertEqual(summary["temp_max_c"], 47.5)
        self.assertEqual(summary["sample_count"], 3)
        sidecar = self.root / "run0-small-1t.freq.csv"
        frequency.write_samples(sidecar, sampler.samples)
        with open(sidecar, newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 6)
        self.assertEqual([row["timestamp_unix"] for row in rows],
                         ["100.0", "100.0", "110.0", "110.0", "120.0", "120.0"])
        self.assertEqual([row["freq_khz"] for row in rows],
                         ["3000000", "2999000", "2998000", "3000000", "3000000", "2998000"])
        self.assertEqual([row["temp_max_c"] for row in rows],
                         ["45.0", "45.0", "47.5", "47.5", "46.0", "46.0"])

    def test_a_missing_sysfs_file_is_null_not_zero_and_not_a_crash(self):
        empty = self.root / "empty"
        empty.mkdir()
        sampler = frequency.Sampler({0, 1}, root=empty, clock=lambda: 7.0)
        sampler.take()
        summary = frequency.summarise(sampler.samples)
        self.assertIsNone(summary["freq_khz"])
        self.assertIsNone(summary["temp_max_c"])
        sidecar = self.root / "empty.freq.csv"
        frequency.write_samples(sidecar, sampler.samples)
        with open(sidecar, newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([(row["cpu"], row["freq_khz"], row["temp_max_c"]) for row in rows],
                         [("0", "", ""), ("1", "", "")])

    def test_a_row_with_no_observer_still_samples_and_is_marked_unobserved(self):
        profile = {"name": "p", "thread_rows": [
            {"threads": 1, "measured": "0", "observer": ""},
            {"threads": 2, "measured": "0,1", "observer": "2-3"},
        ]}
        absent = record_run.frequency_observer(profile, 1, "0")
        present = record_run.frequency_observer(profile, 2, "0,1")
        self.assertEqual(absent["cpus"], set())
        self.assertEqual(present["cpus"], {2, 3})
        # The same sampler, with the absent observer, still takes a sample from the fake tree.
        freqs = fake_sysfs(self.root / "sysfs", {0: 2_500_000}, (40.0,))
        sampler = frequency.Sampler({0}, observer=absent["cpus"], root=freqs, clock=lambda: 1.0)
        sampler.take()
        self.assertEqual(frequency.summarise(sampler.samples)["freq_khz"]["min"], 2_500_000)

    def test_frequency_observer_fallback_names_whether_thread_rows_is_absent_or_missing_the_budget(self):
        with mock.patch.object(record_run, "observer_cpus", return_value={4, 5, 6, 7}):
            no_rows = record_run.frequency_observer({"name": "p"}, 4, "0-3")
            missing_budget = record_run.frequency_observer(
                {"name": "p", "thread_rows": [{"threads": 1, "measured": "0", "observer": "1-7"}]},
                4, "0-3",
            )
        self.assertEqual(no_rows["cpus"], {4, 5, 6, 7})
        self.assertEqual(no_rows["source"],
                         "the host topology (the profile declares no thread_rows)")
        self.assertEqual(missing_budget["cpus"], {4, 5, 6, 7})
        self.assertEqual(missing_budget["source"],
                         "the host topology (the profile's thread_rows has no 4T row)")

    def test_the_guard_status_reuses_the_manifest_problem_shape(self):
        low = {"freq_khz": {"min": 2_400_000, "mean": 2_450_000.0}, "temp_max_c": 80.0,
               "sample_count": 2}
        status, problems = frequency.guard(2_500_000, low, cells=2)
        self.assertEqual(status, "below_min_freq")
        self.assertEqual(len(problems), 1)
        self.assertIn("2400000", problems[0])
        self.assertEqual(frequency.guard(2_500_000, {"freq_khz": None, "temp_max_c": None,
                                                     "sample_count": 1}, cells=1),
                         ("unmeasured", ["the profile declares min_freq_khz 2500000, but no "
                                         "scaling_cur_freq sample was readable for this row"]))
        self.assertEqual(frequency.guard(None, low, cells=2), ("ok", []))
        self.assertEqual(frequency.guard(None, {"freq_khz": None, "temp_max_c": None,
                                                "sample_count": 0}, cells=0), ("ok", []))
        # A row whose cells all failed has cells == 0: not a frequency-floor violation.
        empty_stats = {"freq_khz": None, "temp_max_c": None, "sample_count": 0}
        self.assertEqual(frequency.guard(2_500_000, empty_stats, cells=0), ("ok", []))
        self.assertEqual(frequency.guard(2_500_000, empty_stats, cells=1)[0], "unmeasured")

    def test_guard_requires_the_cell_count_as_a_keyword_argument(self):
        # #131(7) / #132 note 4: `cells` is keyword-only and required, a deliberate break for
        # out-of-tree callers - leaving it out must not quietly fall back to `unmeasured`.
        empty_stats = {"freq_khz": None, "temp_max_c": None, "sample_count": 0}
        with self.assertRaises(TypeError):
            frequency.guard(2_500_000, empty_stats)
        with self.assertRaises(TypeError):
            frequency.guard(2_500_000, empty_stats, 0)

    def test_per_cell_frequency_samples_are_recorded_and_validated(self):
        self.assertEqual(frequency.sample_minima([
            {"freq_khz": {"0": 2_980_000, "1": 2_970_000}},
            {"freq_khz": {"0": None, "1": 2_960_000}},
            {"freq_khz": {"0": None, "1": None}},
        ]), [2_970_000, 2_960_000])
        schema = json.loads((TOOLKIT / "schemas/benchmark-run.schema.json").read_text())
        cell_schema = (schema["properties"]["threads"]["properties"]["frequency"]
                       ["properties"]["rows"]["additionalProperties"]["properties"]
                       ["cell_measurements"]["items"]["properties"]["freq_khz_samples"])
        jsonschema_lite.validate([2_980_000, 2_970_000], cell_schema)
        with self.assertRaises(jsonschema_lite.ValidationError):
            jsonschema_lite.validate([3_000_000, 0], cell_schema)
        manifest = self._frequency_manifest(
            samples=["run0-small-1t.freq.csv"], cells=1, sample_count=2,
            freq_khz={"min": 2_980_000, "mean": 2_990_000.0})
        row = manifest["threads"]["frequency"]["rows"]["1"]
        cell = {
            "sample_file": "run0-small-1t.freq.csv",
            "cell": "run0-small-1t",
            "round": 0,
            "sample_count": 2,
            "freq_khz": {"min": 2_980_000, "mean": 2_990_000.0},
            "freq_khz_samples": [2_980_000, 3_000_000],
            "temp_max_c": 47.5,
            "frequency_below_floor": False,
            "below_floor_count": 0,
            "status": "ok",
            "problems": [],
        }
        row["cell_measurements"] = [cell]
        row["pinned_script"] = frequency.script_identity(TOOLKIT / "benchmarks/scripts/pinned.sh")
        self.assertEqual(validate_run.frequency_errors(manifest), [])
        cell["freq_khz_samples"] = [3_000_000, 3_000_000]
        errors = validate_run.frequency_errors(manifest)
        self.assertTrue(any("freq_khz_samples min" in e for e in errors), errors)

    def test_the_run_schema_rejects_a_zero_sampling_interval(self):
        packaged = TOOLKIT / "campaign_toolkit/schemas/benchmark-run.schema.json"
        top_level = TOOLKIT / "schemas/benchmark-run.schema.json"
        self.assertEqual(packaged.read_bytes(), top_level.read_bytes())
        schema = json.loads(packaged.read_text())
        freq_schema = schema["properties"]["threads"]["properties"]["frequency"]
        interval = freq_schema["properties"]["interval_s"]
        self.assertEqual(interval["minimum"], 0.001)
        jsonschema_lite.validate(10.0, interval)
        with self.assertRaises(jsonschema_lite.ValidationError):
            jsonschema_lite.validate(0, interval)

    def test_the_run_schema_description_states_the_cells_zero_rule_and_its_age(self):
        # #132 note 5: the `cells == 0` rule is newer than some archived manifests, so the
        # description has to say both the rule and that re-validating an older run reports it.
        packaged = TOOLKIT / "campaign_toolkit/schemas/benchmark-run.schema.json"
        schema = json.loads(packaged.read_text())
        description = schema["properties"]["threads"]["properties"]["frequency"]["description"]
        self.assertIn("cells > 0", description)
        self.assertIn("cells == 0", description)
        self.assertIn("re-validating a run recorded before it", description)

    def test_stop_that_outlives_its_bounded_join_keeps_the_thread_and_closes_the_list(self):
        empty = self.root / "empty"
        empty.mkdir()
        sampler = frequency.Sampler({0}, root=empty, clock=lambda: 1.0)
        sampler.take()
        stuck = mock.Mock()
        stuck.is_alive.return_value = True
        sampler._thread = stuck
        sampler.stop()
        stuck.join.assert_called_once()
        self.assertEqual(stuck.join.call_args.kwargs["timeout"],
                         max(1.0, min(sampler.interval, 30.0)))
        self.assertIs(sampler._thread, stuck)
        sampler.take()
        self.assertEqual(len(sampler.samples), 1)

    def _frequency_manifest(self, **row):
        base = {
            "cpus": "0",
            "observer_cpus": "1-7",
            "observer_source": "the profile's thread_rows",
            "unobserved": False,
            "min_freq_khz": None,
            "samples": ["run0-small-1t.freq.csv"],
            "cells": 1,
            "freq_khz": {"min": 3_000_000, "mean": 3_000_000.0},
            "temp_max_c": 47.5,
            "sample_count": 1,
            "status": "ok",
            "problems": [],
        }
        base.update(row)
        record = {"interval_s": 10.0, "source": frequency.SOURCE,
                  "ok": not base["problems"], "rows": {"1": base}}
        return {"threads": {"counts": [1], "cpu_sets": {"1": "0"}, "frequency": record}}

    def test_frequency_errors_accepts_a_consistent_row(self):
        self.assertEqual(validate_run.frequency_errors(self._frequency_manifest()), [])

    def test_frequency_errors_rejects_a_row_whose_cpus_are_not_the_declared_set(self):
        errors = validate_run.frequency_errors(self._frequency_manifest(cpus="1"))
        self.assertTrue(any("cpus '1' is not threads.cpu_sets[1] '0'" in e for e in errors), errors)

    def test_frequency_errors_rejects_a_named_sidecar_that_is_missing(self):
        errors = validate_run.frequency_errors(self._frequency_manifest(), self.root)
        self.assertTrue(any("is not in the run directory" in e for e in errors), errors)

    def test_frequency_errors_rejects_below_min_freq_without_a_dip(self):
        errors = validate_run.frequency_errors(self._frequency_manifest(
            min_freq_khz=2_500_000, status="below_min_freq", problems=["a dip"]))
        self.assertTrue(any("says below_min_freq but its samples do not show" in e
                            for e in errors), errors)

    def test_frequency_errors_rejects_a_row_that_is_ok_with_a_dip(self):
        errors = validate_run.frequency_errors(self._frequency_manifest(
            min_freq_khz=2_500_000,
            freq_khz={"min": 2_400_000, "mean": 2_450_000.0}))
        self.assertTrue(any("is ok but fell to 2400000" in e for e in errors), errors)

    def test_frequency_errors_accepts_zero_cells_with_min_freq_khz_and_rejects_unmeasured_ok(self):
        zero_cells = self._frequency_manifest(
            min_freq_khz=2_500_000, cells=0, samples=[], sample_count=0,
            freq_khz=None, temp_max_c=None, status="ok", problems=[],
        )
        self.assertEqual(validate_run.frequency_errors(zero_cells), [])
        zero_cells_unmeasured = self._frequency_manifest(
            min_freq_khz=2_500_000, cells=0, samples=[], sample_count=0,
            freq_khz=None, temp_max_c=None, status="unmeasured",
            problems=["the profile declares min_freq_khz 2500000, but no sample"],
        )
        zero_errors = validate_run.frequency_errors(zero_cells_unmeasured)
        self.assertTrue(any("cells == 0" in e and "must be ok" in e for e in zero_errors), zero_errors)
        missing_freq = self._frequency_manifest(
            min_freq_khz=2_500_000, cells=1, sample_count=1,
            freq_khz=None, temp_max_c=None, status="ok", problems=[],
        )
        errors = validate_run.frequency_errors(missing_freq)
        self.assertTrue(any("is not unmeasured" in e for e in errors), errors)

    def test_frequency_errors_keeps_sample_count_below_cells_rule_for_pre_b1_manifests(self):
        pre_b1_short = self._frequency_manifest(
            cells=2,
            samples=["run0-small-1t.freq.csv", "run1-small-1t.freq.csv"],
            sample_count=1,
        )
        errors = validate_run.frequency_errors(pre_b1_short)
        self.assertTrue(any("fewer samples than cells" in e for e in errors), errors)
        pre_b1_ok = self._frequency_manifest(
            cells=2,
            samples=["run0-small-1t.freq.csv", "run1-small-1t.freq.csv"],
            sample_count=2,
        )
        self.assertEqual(validate_run.frequency_errors(pre_b1_ok), [])
        doc = validate_run.frequency_errors.__doc__ or ""
        self.assertIn("cell_measurements", doc)
        self.assertIn("sample_count", doc)
        self.assertIn("archived", doc)

    def test_campaign_declared_columns_are_appended_to_an_existing_csv(self):
        path = self.root / "cell.csv"
        path.write_text("row,total_ms,note\nmul,1.5,\n")
        stats = {"freq_khz": {"min": 2_998_000, "mean": 2_999_500.5},
                 "temp_max_c": 47.5, "sample_count": 2}
        columns = {"freq_khz_min": "freq_min_khz", "freq_khz_mean": "freq_mean_khz",
                   "temp_max_c": "temp_c"}
        self.assertTrue(frequency.annotate_csv(path, stats, columns))
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(list(rows[0]), ["row", "total_ms", "note", "freq_min_khz",
                                         "freq_mean_khz", "temp_c"])
        self.assertEqual(rows[0]["freq_min_khz"], "2998000")
        self.assertEqual(rows[0]["freq_mean_khz"], "2999500.5")
        self.assertEqual(rows[0]["temp_c"], "47.5")
        # A harness value already present is not overwritten; a null statistic is blank, not 0.
        path.write_text("row,freq_min_khz\nmul,123\n")
        frequency.annotate_csv(path, {"freq_khz": None, "temp_max_c": None, "sample_count": 0},
                               {"freq_khz_min": "freq_min_khz", "temp_max_c": "temp_c"})
        with open(path, newline="") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["freq_min_khz"], "123")
        self.assertEqual(row["temp_c"], "")

    def test_annotate_csv_skips_a_ragged_or_empty_csv_instead_of_raising(self):
        stats = {"freq_khz": {"min": 2_998_000, "mean": 2_999_500.5},
                 "temp_max_c": 47.5, "sample_count": 1}
        columns = {"freq_khz_min": "freq_min_khz", "temp_max_c": "temp_c"}
        ragged = self.root / "ragged.csv"
        original = "row,total_ms\nmul,1.5,extra\n"
        ragged.write_text(original)
        self.assertFalse(frequency.annotate_csv(ragged, stats, columns))
        self.assertEqual(ragged.read_text(), original)
        self.assertFalse(ragged.with_name(ragged.name + ".tmp").exists())
        empty = self.root / "empty.csv"
        empty.write_text("")
        self.assertFalse(frequency.annotate_csv(empty, stats, columns))
        self.assertEqual(empty.read_text(), "")
        self.assertFalse(empty.with_name(empty.name + ".tmp").exists())

    def test_an_empty_sysfs_tree_writes_a_header_only_sidecar(self):
        sidecar = self.root / "nothing.freq.csv"
        frequency.write_samples(sidecar, [])
        self.assertEqual(sidecar.read_text(), ",".join(frequency.SAMPLE_FIELDS) + "\n")

    def test_aperf_mperf_delta_wraparound_and_fallback_with_fixed_inputs(self):
        sysfs = fake_sysfs(self.root / "aperf-sysfs", {1: 2_000_000}, (51.0,))
        cpu1_cpufreq = sysfs / "sys/devices/system/cpu/cpu1/cpufreq"
        (cpu1_cpufreq / "base_frequency").write_text("3000000\n")
        self.assertEqual(frequency.base_freq_khz(sysfs, 1), 3_000_000)

        # AMD nominal freq in MHz (< 100,000) and ACPI CPPC nominal_freq in MHz scale to kHz.
        cpu2_cpufreq = sysfs / "sys/devices/system/cpu/cpu2/cpufreq"
        cpu2_cpufreq.mkdir(parents=True)
        (cpu2_cpufreq / "amd_pstate_nominal_freq").write_text("3000\n")
        self.assertEqual(frequency.base_freq_khz(sysfs, 2), 3_000_000)
        cpu3_cppc = sysfs / "sys/devices/system/cpu/cpu3/acpi_cppc"
        cpu3_cppc.mkdir(parents=True)
        (cpu3_cppc / "nominal_freq").write_text("2950\n")
        self.assertEqual(frequency.base_freq_khz(sysfs, 3), 2_950_000)

        # 64-bit unsigned wraparound and zero delta_mperf guard.
        wrap_prev = ((1 << 64) - 1000, (1 << 64) - 1000)
        wrap_curr = (2000, 2000)
        self.assertEqual(frequency.aperf_mperf_freq_khz(wrap_prev, wrap_curr, 3_000_000), 3_000_000)
        self.assertIsNone(frequency.aperf_mperf_freq_khz((100, 500), (200, 500), 3_000_000))

        # Fixed APERF/MPERF sequence during a cell (scaling_cur_freq stays at idle 2,000,000 kHz).
        counters = iter([
            (1_000_000, 1_000_000),  # baseline at start
            (4_000_000, 4_000_000),  # 3,000,000 kHz
            (6_700_000, 7_000_000),  # 2,700,000 kHz
            (9_700_000, 10_000_000),  # 3,000,000 kHz
        ])
        clock = iter([10.0, 11.0, 12.0])
        sampler = frequency.Sampler(
            {1},
            root=sysfs,
            clock=lambda: next(clock),
            aperf_mperf=lambda _root, _cpu: next(counters),
        )
        sampler.reset_window()
        for _ in range(3):
            sampler.take()
        self.assertTrue(sampler.used_aperf_mperf)
        self.assertEqual(sampler.source_description(), frequency.SOURCE_APERF_MPERF)
        summary = frequency.summarise(sampler.samples)
        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["freq_khz"], {
            "min": 2_700_000,
            "median": 3_000_000.0,
            "mean": 2_900_000.0,
        })

        # Fallback to scaling_cur_freq when APERF/MPERF is unavailable.
        fallback = frequency.Sampler(
            {1},
            root=sysfs,
            clock=lambda: 20.0,
            aperf_mperf=lambda _root, _cpu: None,
        )
        fallback.reset_window()
        fallback.take()
        self.assertFalse(fallback.used_aperf_mperf)
        self.assertEqual(fallback.source_description(), frequency.SOURCE)
        self.assertEqual(frequency.summarise(fallback.samples)["freq_khz"]["min"], 2_000_000)

    def test_evo2_profile_1t_is_not_pinned_to_cpu0_and_validates(self):
        evo2 = descriptor.shared_profile("evo2-zen5-16c")
        self.assertEqual(declarations.check_profile(evo2), [])
        row_1t = next(row for row in evo2["thread_rows"] if row["threads"] == 1)
        self.assertNotEqual(row_1t["measured"], "0")
        self.assertNotIn("0", row_1t["measured"].split(","))

    def test_record_only_below_floor_validation_and_unmeasured_precedence(self):
        # cell_verdict gives unmeasured precedence over below_min_freq.
        cells = [
            {"sample_file": "run0.freq.csv", "status": "below_min_freq", "problems": ["dip"]},
            {"sample_file": "run1.freq.csv", "status": "unmeasured", "problems": ["no samples"]},
        ]
        status, problems = frequency.cell_verdict(cells)
        self.assertEqual(status, "unmeasured")
        self.assertEqual(len(problems), 2)

        # New #153 manifest with below_min_freq has ok=True and frequency_below_floor=True.
        manifest = self._frequency_manifest(
            min_freq_khz=2_850_000,
            freq_khz={"min": 2_000_000, "median": 2_980_000.0, "mean": 2_660_000.0},
            status="below_min_freq",
            problems=["the measured CPUs fell to 2000000 kHz, below the profile's min_freq_khz 2850000"],
            frequency_below_floor=True,
        )
        freq = manifest["threads"]["frequency"]
        freq["ok"] = True
        freq["frequency_below_floor"] = True
        freq["min_freq_khz"] = 2_850_000
        freq["freq_khz"] = {"min": 2_000_000, "median": 2_980_000.0, "mean": 2_660_000.0}
        freq["below_floor_cells"] = [{
            "cell": "run0-small-1t",
            "round": 0,
            "threads": 1,
            "min_freq_khz": 2_850_000,
            "freq_khz": {"min": 2_000_000, "median": 2_980_000.0, "mean": 2_660_000.0},
        }]
        self.assertEqual(validate_run.frequency_errors(manifest), [])

        # Disagreement between frequency_below_floor and below_floor_cells is rejected.
        freq["below_floor_cells"] = []
        errors = validate_run.frequency_errors(manifest)
        self.assertTrue(any("below_floor_cells disagrees" in e for e in errors), errors)

    def test_below_floor_run_exits_zero_copies_to_dest_and_records_manifest_and_quiet_json(self):
        # #153 end-to-end fixed-input test (no real timing, no sbatch, cross-platform):
        # Floor is 2,850,000 kHz. Round 0 dips once to 2,000,000 kHz; Round 1 stays above floor.
        # Verifies exit 0, results copied into --dest / data/results, per-round raw samples kept,
        # exact min/median, floor, offending cell & round, frequency_below_floor=True in both
        # manifest (run.yaml) and quiet.json, and exactly one WARNING line on stderr.
        camp = self.root / "campaign"
        shutil.copytree(TOOLKIT / "tests/fixture", camp)
        subprocess.run(["git", "-C", str(camp), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(camp), "config", "user.email", "test@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(camp), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(camp), "add", "."], check=True)
        subprocess.run(["git", "-C", str(camp), "commit", "-q", "-m", "fixture"], check=True)

        ram_root = self.root / "fake-tmpfs"
        ram_root.mkdir()
        fake_mounts = self.root / "proc-mounts"
        fake_mounts.write_text(f"tmpfs {ram_root.resolve()} tmpfs rw,nosuid,nodev 0 0\n")
        profiles_path = camp / "benchmarks/profiles.yaml"
        profiles = yaml.safe_load(profiles_path.read_text())
        profiles["profiles"][0]["thread_rows"] = [
            {"threads": 1, "measured": "1", "observer": "8-15"},
        ]
        profiles["profiles"][0]["min_freq_khz"] = 2_850_000
        profiles["profiles"][0]["quiet_cell"] = {
            "ram_root": str(ram_root),
            "max_bytes": 10 * 1024 * 1024,
            "user_units": ["kache.service", "docker.service"],
        }
        profiles["profiles"][0]["logical_cpus"] = 16
        profiles_path.write_text(yaml.safe_dump(profiles, sort_keys=False))
        suite_path = camp / "benchmarks/suites/fixture-kernels.yaml"
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["cpu_sets"] = ["1"]
        suite["runs"][0]["threads"] = [1]
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))

        run_a_dir = camp / "data/results/fixture-cpu/fixture-kernels/20260101T000000Z"
        orig_manifest = yaml.safe_load((run_a_dir / "run.yaml").read_text())
        source_csv = run_a_dir / orig_manifest["result_files"][0]

        checkout = self.root / "lib"
        checkout.mkdir()
        subprocess.run(["git", "-C", str(checkout), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(checkout), "config", "user.email", "test@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(checkout), "config", "user.name", "Test"], check=True)
        (checkout / "benchmarks/scripts").mkdir(parents=True)
        shutil.copyfile(TOOLKIT / "benchmarks/scripts/pinned.sh", checkout / "benchmarks/scripts/pinned.sh")
        (checkout / "benchmarks/scripts/idle_cpus.py").write_text("# fake\n")
        subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
        subprocess.run(["git", "-C", str(checkout), "commit", "-q", "-m", "lib"], check=True)
        lib_rev = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

        pin = {
            "FIXTURE_REV": lib_rev,
            "FIXTURE_DIRTY": "false",
            "FIXTURE_DIR": str(checkout),
            "BUILD_FEATURES": "",
            "BIN_DIR": str(camp),
        }

        # Fixed per-round computing frequency samples (no real clock, no sleep):
        # Round 0 dips once to 2,000,000 kHz (< 2,850,000); Round 1 stays above floor.
        round_samples = {
            "run0-small-1t.csv": [3_000_000, 2_000_000, 2_980_000],
            "run1-small-1t.csv": [2_990_000, 3_000_000, 2_995_000],
        }
        fake_clock = iter([100.0, 101.0, 102.0, 200.0, 201.0, 202.0])
        sysfs = fake_sysfs(self.root / "sysfs-below-floor", {1: 3_000_000}, (55.0,))

        def fake_run_pinned(args, *, sampler, env, **kwargs):
            csv_path = pathlib.Path(args[args.index("--csv") + 1])
            shutil.copyfile(source_csv, csv_path)
            if sampler is not None:
                sampler.root = sysfs
                sampler.clock = lambda: next(fake_clock)
                sampler.reset_window()
                for khz in round_samples[csv_path.name]:
                    fake_sysfs(sysfs, {1: khz}, (55.0,))
                    sampler.take()
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        real_subprocess_run = subprocess.run

        def fake_subprocess_run(args, **kwargs):
            if any(str(a) == "verify" for a in args):
                return subprocess.CompletedProcess(args, 0, stdout="all comparisons within tolerance\n", stderr="")
            return real_subprocess_run(args, **kwargs)

        env_patch = {
            "SLURM_JOB_ID": "15301",
            "CAMPAIGN_QUIET_CELL": "1",
        }
        with contextlib.ExitStack() as stack, contextlib.redirect_stderr(io.StringIO()) as err:
            stack.enter_context(mock.patch.dict(os.environ, env_patch, clear=False))
            os.environ.pop("CAMPAIGN_BENCH_RAM_ROOT", None)
            stack.enter_context(mock.patch.object(quiet_cell, "DEFAULT_MOUNTS_FILE", str(fake_mounts)))
            stack.enter_context(mock.patch.object(record_run, "can_pin", return_value=True))
            stack.enter_context(mock.patch.object(record_run.os, "sched_getaffinity", return_value={8}, create=True))
            stack.enter_context(mock.patch.object(record_run, "online_cpus", return_value=set(range(16))))
            stack.enter_context(mock.patch.object(record_run, "l3_domain", return_value=set(range(8))))
            stack.enter_context(mock.patch.object(record_run, "require_quiet_observing_side", return_value=None))
            stack.enter_context(mock.patch.object(record_run, "require_boost_disabled", return_value=None))
            stack.enter_context(mock.patch.object(record_run, "build", return_value=pin))
            stack.enter_context(mock.patch.object(record_run, "vendor_identity", return_value={"vendor.name": "openblas", "vendor.linkage": "shared"}))
            stack.enter_context(mock.patch.object(record_run, "ancestor_processes", return_value=[]))
            stack.enter_context(mock.patch.object(record_run.subprocess, "run", side_effect=fake_subprocess_run))
            stack.enter_context(mock.patch.object(frequency, "run_pinned", side_effect=fake_run_pinned))
            code = record_run.main(
                [
                    "fixture-cpu", "fixture-kernels",
                    "--checkout", str(checkout),
                    "--threads", "1",
                    "--aa", "2",
                    "--label", "below153",
                    "--allow-local-commits",
                    "--no-publish",
                ],
                root=camp,
            )

        self.assertEqual(code, 0, err.getvalue())
        self.assertFalse((ram_root / "15301").exists())

        # Exactly one WARNING line on stderr for below-floor frequency, and no ERROR line.
        stderr_text = err.getvalue()
        warn_lines = [line for line in stderr_text.splitlines()
                      if line.startswith("WARNING: sampled CPU frequency fell below floor")]
        self.assertEqual(len(warn_lines), 1, stderr_text)
        self.assertIn("2850000", warn_lines[0])
        self.assertIn("run0-small-1t", warn_lines[0])
        self.assertIn("round 0", warn_lines[0])
        self.assertNotIn("ERROR:", stderr_text)

        # Results copied from RAM stage into data/results/...
        run_dir = sorted((camp / "data/results/fixture-cpu/fixture-kernels").glob("*-below153"))[-1]
        for fname in ("run0-small-1t.csv", "run1-small-1t.csv",
                      "run0-small-1t.freq.csv", "run1-small-1t.freq.csv",
                      "run.yaml", "quiet.json", "report.md"):
            self.assertTrue((run_dir / fname).is_file(), f"missing {fname}")

        # Per-round raw samples are preserved unchanged.
        with (run_dir / "run0-small-1t.freq.csv").open(newline="") as handle:
            r0_rows = [int(r["freq_khz"]) for r in csv.DictReader(handle)]
        with (run_dir / "run1-small-1t.freq.csv").open(newline="") as handle:
            r1_rows = [int(r["freq_khz"]) for r in csv.DictReader(handle)]
        self.assertEqual(r0_rows, [3_000_000, 2_000_000, 2_980_000])
        self.assertEqual(r1_rows, [2_990_000, 3_000_000, 2_995_000])

        # Manifest (run.yaml) records min, median, floor, offending cell/round, and mark.
        manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        freq = manifest["threads"]["frequency"]
        self.assertIs(freq["ok"], True)
        self.assertIs(freq["frequency_below_floor"], True)
        self.assertEqual(freq["below_floor_count"], 1)
        self.assertEqual(freq["min_freq_khz"], 2_850_000)
        # All 6 samples sorted: [2000000, 2980000, 2990000, 2995000, 3000000, 3000000] -> median 2992500.0
        self.assertEqual(freq["freq_khz"]["min"], 2_000_000)
        self.assertEqual(freq["freq_khz"]["median"], 2_992_500.0)
        self.assertEqual(len(freq["below_floor_cells"]), 1)
        offender = freq["below_floor_cells"][0]
        self.assertEqual(offender["cell"], "run0-small-1t")
        self.assertEqual(offender["round"], 0)
        self.assertEqual(offender["threads"], 1)
        self.assertEqual(offender["min_freq_khz"], 2_850_000)
        self.assertEqual(offender["below_floor_count"], 1)
        self.assertEqual(offender["sample_count"], 3)
        self.assertEqual(offender["freq_khz"]["min"], 2_000_000)
        self.assertEqual(offender["freq_khz"]["median"], 2_980_000.0)
        row_cells = freq["rows"]["1"]["cell_measurements"]
        self.assertEqual(freq["rows"]["1"]["below_floor_count"], 1)
        self.assertEqual([c["frequency_below_floor"] for c in row_cells], [True, False])
        self.assertEqual([c["below_floor_count"] for c in row_cells], [1, 0])
        # Each cell carries its own measured in-cell readings, never the host frequency cap.
        self.assertEqual([c["freq_khz_samples"] for c in row_cells],
                         [[3_000_000, 2_000_000, 2_980_000],
                          [2_990_000, 3_000_000, 2_995_000]])
        self.assertEqual(min(row_cells[0]["freq_khz_samples"]) < 2_850_000, True)
        self.assertNotEqual(row_cells[1]["freq_khz_samples"], [3_000_000] * 3)

        # quiet.json records accepted=True, copied_to, frequency_below_floor=True, below_floor_count,
        # min/median, floor, cell/round.
        qjson = json.loads((run_dir / "quiet.json").read_text())
        self.assertEqual(qjson, manifest["quiet_cell"])
        self.assertIs(qjson["accepted"], True)
        self.assertEqual(qjson["cell_exit_code"], 0)
        self.assertEqual(qjson["cell_outcome"], "accepted")
        self.assertTrue(qjson["ram_stage"]["copied_to"])
        self.assertIs(qjson["ram_stage"]["cleaned"], True)
        self.assertIs(qjson["frequency_below_floor"], True)
        self.assertEqual(qjson["frequency"]["below_floor_count"], 1)
        self.assertEqual(qjson["frequency"]["min_freq_khz"], 2_850_000)
        self.assertEqual(qjson["frequency"]["freq_khz"]["min"], 2_000_000)
        self.assertEqual(qjson["frequency"]["freq_khz"]["median"], 2_992_500.0)
        self.assertEqual(qjson["frequency"]["below_floor_cells"][0]["cell"], "run0-small-1t")
        self.assertEqual(qjson["frequency"]["below_floor_cells"][0]["round"], 0)
        self.assertEqual(qjson["frequency"]["below_floor_cells"][0]["below_floor_count"], 1)
        self.assertEqual(qjson["frequency"]["below_floor_cells"][0]["sample_count"], 3)

        # Validation passes and publish_report accepts the run (once local_commits_allowed is cleared).
        prev_descriptor = descriptor._current
        self.addCleanup(setattr, descriptor, "_current", prev_descriptor)
        descriptor.set_root(camp)
        self.assertEqual(validate_run.validate(str(run_dir / "run.yaml"), check_git=False), [])
        manifest.pop("local_commits_allowed", None)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        self.assertEqual(publish_report.main([str(run_dir)], root=camp), 0)

        # Legacy manifests use ok:false for the same measured floor miss. Publication must
        # honor that explicit failure without changing the modern recorder's warning-only path.
        freq["ok"] = False
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        with self.assertRaises(SystemExit) as refused:
            publish_report.publish(run_dir)
        message = str(refused.exception)
        self.assertIn("threads.frequency.ok is false", message)
        self.assertIn("min_freq_khz", message)
        self.assertIn("2000000 kHz, below the", message)
        self.assertIn("Nothing published", message)
        freq["ok"] = True
        (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))

        # Also verify standalone `campaign-quiet-cell run --dest <dest>` copies staged outputs
        # and propagates frequency_below_floor + min/median + offending cell/round into <dest>/quiet.json.
        dest_dir = self.root / "dest-copy"
        stage_script = (
            "import json, os, pathlib; "
            "out = pathlib.Path(os.environ['BENCH_RAM_OUT']); "
            "(out / 'result.csv').write_text('row,ms\\nfork,1.0\\n'); "
            "(out / 'manifest.json').write_text(json.dumps({"
            "'frequency_below_floor': True, "
            "'min_freq_khz': 2850000, "
            "'freq_khz': {'min': 2000000, 'median': 2992500.0, 'mean': 2827500.0}, "
            "'below_floor_cells': [{'cell': 'run0-small-1t', 'round': 0, 'threads': 1, "
            "'min_freq_khz': 2850000, 'freq_khz': {'min': 2000000, 'median': 2980000.0, 'mean': 2660000.0}}]"
            "}))"
        )
        with mock.patch.object(quiet_cell, "DEFAULT_MOUNTS_FILE", str(fake_mounts)):
            rc = quiet_cell.main([
                "run",
                "--ram-root", str(ram_root),
                "--job-id", "15302",
                "--dest", str(dest_dir),
                "--",
                sys.executable, "-c", stage_script,
            ])
        self.assertEqual(rc, 0)
        self.assertTrue((dest_dir / "result.csv").is_file())
        self.assertTrue((dest_dir / "manifest.json").is_file())
        dest_quiet = json.loads((dest_dir / "quiet.json").read_text())
        self.assertIs(dest_quiet["accepted"], True)
        self.assertEqual(dest_quiet["cell_exit_code"], 0)
        self.assertEqual(dest_quiet["ram_stage"]["copied_to"], str(dest_dir))
        self.assertIs(dest_quiet["frequency_below_floor"], True)
        self.assertEqual(dest_quiet["frequency"]["min_freq_khz"], 2_850_000)
        self.assertEqual(dest_quiet["frequency"]["freq_khz"]["min"], 2_000_000)
        self.assertEqual(dest_quiet["frequency"]["freq_khz"]["median"], 2_992_500.0)
        self.assertEqual(dest_quiet["frequency"]["below_floor_cells"][0]["cell"], "run0-small-1t")
        self.assertEqual(dest_quiet["frequency"]["below_floor_cells"][0]["round"], 0)

    def test_below_floor_counts_per_cell_flag_and_nested_quiet_cell_propagation(self):
        # #157 follow-up to #153: fixed-input offline test covering multi-dip sample counts,
        # per-cell frequency_below_floor flags, validation consistency checks, quiet-cell
        # verification, and nested run.yaml propagation under --dest.
        self.assertEqual(frequency.below_floor_count([], 2_850_000), 0)
        self.assertEqual(frequency.below_floor_count([{"freq_khz": {"1": 2_000_000}}], None), 0)
        self.assertEqual(
            frequency.below_floor_count(
                [
                    {"freq_khz": {"1": 2_850_000, "2": 2_900_000}},  # exact floor is NOT below
                    {"freq_khz": {"1": 2_849_999, "2": 2_900_000}},  # one CPU below -> 1
                    {"freq_khz": {"1": 2_000_000, "2": 2_100_000}},  # both CPUs below -> 1 sample
                    {"freq_khz": {"1": None, "2": None}},
                ],
                2_850_000,
            ),
            2,
        )

        camp = self.root / "campaign-multi"
        shutil.copytree(TOOLKIT / "tests/fixture", camp)
        subprocess.run(["git", "-C", str(camp), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(camp), "config", "user.email", "test@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(camp), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(camp), "add", "."], check=True)
        subprocess.run(["git", "-C", str(camp), "commit", "-q", "-m", "fixture"], check=True)

        ram_root = self.root / "fake-tmpfs-multi"
        ram_root.mkdir()
        fake_mounts = self.root / "proc-mounts-multi"
        fake_mounts.write_text(f"tmpfs {ram_root.resolve()} tmpfs rw,nosuid,nodev 0 0\n")
        profiles_path = camp / "benchmarks/profiles.yaml"
        profiles = yaml.safe_load(profiles_path.read_text())
        profiles["profiles"][0]["thread_rows"] = [
            {"threads": 1, "measured": "1", "observer": "8-15"},
        ]
        profiles["profiles"][0]["min_freq_khz"] = 2_850_000
        profiles["profiles"][0]["quiet_cell"] = {
            "ram_root": str(ram_root),
            "max_bytes": 10 * 1024 * 1024,
            "user_units": ["kache.service", "docker.service"],
        }
        profiles["profiles"][0]["logical_cpus"] = 16
        profiles_path.write_text(yaml.safe_dump(profiles, sort_keys=False))
        suite_path = camp / "benchmarks/suites/fixture-kernels.yaml"
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["cpu_sets"] = ["1"]
        suite["runs"][0]["threads"] = [1]
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))

        run_a_dir = camp / "data/results/fixture-cpu/fixture-kernels/20260101T000000Z"
        orig_manifest = yaml.safe_load((run_a_dir / "run.yaml").read_text())
        source_csv = run_a_dir / orig_manifest["result_files"][0]

        checkout = self.root / "lib-multi"
        checkout.mkdir()
        subprocess.run(["git", "-C", str(checkout), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(checkout), "config", "user.email", "test@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(checkout), "config", "user.name", "Test"], check=True)
        (checkout / "benchmarks/scripts").mkdir(parents=True)
        shutil.copyfile(TOOLKIT / "benchmarks/scripts/pinned.sh", checkout / "benchmarks/scripts/pinned.sh")
        (checkout / "benchmarks/scripts/idle_cpus.py").write_text("# fake\n")
        subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
        subprocess.run(["git", "-C", str(checkout), "commit", "-q", "-m", "lib"], check=True)
        lib_rev = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        pin = {
            "FIXTURE_REV": lib_rev,
            "FIXTURE_DIRTY": "false",
            "FIXTURE_DIR": str(checkout),
            "BUILD_FEATURES": "",
            "BIN_DIR": str(camp),
        }

        # Round 0 dips twice (2/3); Round 1 stays above floor (0/3); Round 2 dips once (1/3).
        round_samples = {
            "run0-small-1t.csv": [3_000_000, 2_000_000, 2_700_000],
            "run1-small-1t.csv": [2_990_000, 3_000_000, 2_995_000],
            "run2-small-1t.csv": [2_980_000, 2_849_999, 2_990_000],
        }
        fake_clock = iter([100.0, 101.0, 102.0, 200.0, 201.0, 202.0, 300.0, 301.0, 302.0])
        sysfs = fake_sysfs(self.root / "sysfs-multi", {1: 3_000_000}, (55.0,))

        def fake_run_pinned(args, *, sampler, env, **kwargs):
            csv_path = pathlib.Path(args[args.index("--csv") + 1])
            shutil.copyfile(source_csv, csv_path)
            if sampler is not None:
                sampler.root = sysfs
                sampler.clock = lambda: next(fake_clock)
                sampler.reset_window()
                for khz in round_samples[csv_path.name]:
                    fake_sysfs(sysfs, {1: khz}, (55.0,))
                    sampler.take()
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        real_subprocess_run = subprocess.run

        def fake_subprocess_run(args, **kwargs):
            if any(str(a) == "verify" for a in args):
                return subprocess.CompletedProcess(args, 0, stdout="all comparisons within tolerance\n", stderr="")
            return real_subprocess_run(args, **kwargs)

        env_patch = {"SLURM_JOB_ID": "15701", "CAMPAIGN_QUIET_CELL": "1"}
        with contextlib.ExitStack() as stack, contextlib.redirect_stderr(io.StringIO()) as err:
            stack.enter_context(mock.patch.dict(os.environ, env_patch, clear=False))
            os.environ.pop("CAMPAIGN_BENCH_RAM_ROOT", None)
            stack.enter_context(mock.patch.object(quiet_cell, "DEFAULT_MOUNTS_FILE", str(fake_mounts)))
            stack.enter_context(mock.patch.object(record_run, "can_pin", return_value=True))
            stack.enter_context(mock.patch.object(record_run.os, "sched_getaffinity", return_value={8}, create=True))
            stack.enter_context(mock.patch.object(record_run, "online_cpus", return_value=set(range(16))))
            stack.enter_context(mock.patch.object(record_run, "l3_domain", return_value=set(range(8))))
            stack.enter_context(mock.patch.object(record_run, "require_quiet_observing_side", return_value=None))
            stack.enter_context(mock.patch.object(record_run, "require_boost_disabled", return_value=None))
            stack.enter_context(mock.patch.object(record_run, "build", return_value=pin))
            stack.enter_context(mock.patch.object(record_run, "vendor_identity", return_value={"vendor.name": "openblas", "vendor.linkage": "shared"}))
            stack.enter_context(mock.patch.object(record_run, "ancestor_processes", return_value=[]))
            stack.enter_context(mock.patch.object(record_run.subprocess, "run", side_effect=fake_subprocess_run))
            stack.enter_context(mock.patch.object(frequency, "run_pinned", side_effect=fake_run_pinned))
            code = record_run.main(
                [
                    "fixture-cpu", "fixture-kernels",
                    "--checkout", str(checkout),
                    "--threads", "1",
                    "--aa", "3",
                    "--label", "multi157",
                    "--allow-local-commits",
                    "--no-publish",
                ],
                root=camp,
            )

        self.assertEqual(code, 0, err.getvalue())
        self.assertFalse((ram_root / "15701").exists())

        stderr_text = err.getvalue()
        warn_lines = [line for line in stderr_text.splitlines()
                      if line.startswith("WARNING: sampled CPU frequency fell below floor")]
        self.assertEqual(len(warn_lines), 1, stderr_text)
        self.assertIn("3 time(s)", warn_lines[0])
        self.assertIn("2850000", warn_lines[0])
        self.assertIn("run0-small-1t (round 0: 2/3 below", warn_lines[0])
        self.assertIn("run2-small-1t (round 2: 1/3 below", warn_lines[0])
        self.assertNotIn("ERROR:", stderr_text)

        run_dir = sorted((camp / "data/results/fixture-cpu/fixture-kernels").glob("*-multi157"))[-1]
        manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        freq = manifest["threads"]["frequency"]
        # 9 samples sorted: [2000000, 2700000, 2849999, 2980000, 2990000, 2990000, 2995000, 3000000, 3000000]
        self.assertIs(freq["ok"], True)
        self.assertIs(freq["frequency_below_floor"], True)
        self.assertEqual(freq["below_floor_count"], 3)
        self.assertEqual(freq["min_freq_khz"], 2_850_000)
        self.assertEqual(freq["freq_khz"]["min"], 2_000_000)
        self.assertEqual(freq["freq_khz"]["median"], 2_990_000.0)
        self.assertEqual(
            [(e["cell"], e["round"], e["below_floor_count"], e["sample_count"]) for e in freq["below_floor_cells"]],
            [("run0-small-1t", 0, 2, 3), ("run2-small-1t", 2, 1, 3)],
        )
        row = freq["rows"]["1"]
        self.assertEqual(row["below_floor_count"], 3)
        self.assertEqual([c["frequency_below_floor"] for c in row["cell_measurements"]], [True, False, True])
        self.assertEqual([c["below_floor_count"] for c in row["cell_measurements"]], [2, 0, 1])

        qjson = json.loads((run_dir / "quiet.json").read_text())
        self.assertEqual(qjson, manifest["quiet_cell"])
        self.assertIs(qjson["accepted"], True)
        self.assertEqual(qjson["cell_exit_code"], 0)
        self.assertIs(qjson["frequency_below_floor"], True)
        self.assertEqual(qjson["frequency"]["below_floor_count"], 3)
        self.assertEqual(qjson["frequency"]["min_freq_khz"], 2_850_000)
        self.assertEqual(qjson["frequency"]["freq_khz"]["min"], 2_000_000)
        self.assertEqual(qjson["frequency"]["freq_khz"]["median"], 2_990_000.0)

        # Both validate_run and quiet_cell.verify_restored_state accept the below-floor run.
        prev_descriptor = descriptor._current
        self.addCleanup(setattr, descriptor, "_current", prev_descriptor)
        descriptor.set_root(camp)
        self.assertEqual(validate_run.validate(str(run_dir / "run.yaml"), check_git=False), [])
        ver = quiet_cell.verify_restored_state(quiet_json=run_dir, env={})
        self.assertTrue(ver["ok"], ver["problems"])

        # Validator catches count and per-cell flag mismatches.
        bad_manifest = yaml.safe_load((run_dir / "run.yaml").read_text())
        bad_manifest["threads"]["frequency"]["below_floor_count"] = 2
        self.assertTrue(any("below_floor_count does not sum" in e
                            for e in validate_run.frequency_errors(bad_manifest)))
        bad_cell = yaml.safe_load((run_dir / "run.yaml").read_text())
        bad_cell["threads"]["frequency"]["rows"]["1"]["cell_measurements"][0]["frequency_below_floor"] = False
        self.assertTrue(any("frequency_below_floor disagrees" in e
                            for e in validate_run.frequency_errors(bad_cell)))

        # Standalone `campaign-quiet-cell run --dest <dest>` propagates frequency_below_floor
        # and below_floor_count even when the wrapped command writes into a nested run directory.
        dest_nested = self.root / "dest-nested"
        nested_manifest = yaml.safe_dump(manifest, sort_keys=False)
        nested_script = (
            "import os, pathlib; "
            "sub = pathlib.Path(os.environ['BENCH_RAM_OUT']) / 'nested-run'; "
            "sub.mkdir(parents=True, exist_ok=True); "
            "(sub / 'run0-small-1t.csv').write_text('row,ms\\nfork,1.0\\n'); "
            "(sub / 'run.yaml').write_text(os.environ['NESTED_MANIFEST'])"
        )
        with (
            mock.patch.object(quiet_cell, "DEFAULT_MOUNTS_FILE", str(fake_mounts)),
            mock.patch.dict(os.environ, {"NESTED_MANIFEST": nested_manifest}, clear=False),
        ):
            rc = quiet_cell.main([
                "run",
                "--ram-root", str(ram_root),
                "--job-id", "15702",
                "--dest", str(dest_nested),
                "--",
                sys.executable, "-c", nested_script,
            ])
        self.assertEqual(rc, 0)
        self.assertTrue((dest_nested / "nested-run/run0-small-1t.csv").is_file())
        self.assertTrue((dest_nested / "nested-run/run.yaml").is_file())
        nested_qjson = json.loads((dest_nested / "quiet.json").read_text())
        self.assertIs(nested_qjson["accepted"], True)
        self.assertEqual(nested_qjson["cell_exit_code"], 0)
        self.assertEqual(nested_qjson["ram_stage"]["copied_to"], str(dest_nested))
        self.assertIs(nested_qjson["frequency_below_floor"], True)
        self.assertEqual(nested_qjson["frequency"]["below_floor_count"], 3)
        self.assertEqual(nested_qjson["frequency"]["min_freq_khz"], 2_850_000)
        self.assertEqual(nested_qjson["frequency"]["freq_khz"]["min"], 2_000_000)
        self.assertEqual(nested_qjson["frequency"]["freq_khz"]["median"], 2_990_000.0)
        self.assertEqual(len(nested_qjson["frequency"]["below_floor_cells"]), 2)


if __name__ == "__main__":
    unittest.main()
