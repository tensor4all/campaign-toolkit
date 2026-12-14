"""Unit tests for the per-row clock/temperature sampler (#119).

Nothing here reads the host's real /sys: every test builds a fake tree (and, where a clock is
needed, a fake clock), so the expected min/mean/max are exact and the test stays small.
"""
import csv
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import frequency, jsonschema_lite, record_run, validate_run  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
