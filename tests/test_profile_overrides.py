"""Tests for repository-side overrides on profiles resolved by name (#140)."""
import io
import pathlib
import shutil
import sys
import tempfile
import unittest

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = TOOLKIT / "tests/fixture"
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import declarations, descriptor  # noqa: E402


class ProfileOverridesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root = self.tmp / "campaign"
        shutil.copytree(FIXTURE, self.root)

    def _write_profiles(self, doc):
        (self.root / "benchmarks/profiles.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))

    def _fixture_inline_profiles(self):
        return yaml.safe_load((FIXTURE / "benchmarks/profiles.yaml").read_text())["profiles"]

    def test_string_profile_with_override_field_returns_merged_mapping(self):
        shipped_before = descriptor.shared_profile("evo2-zen5-16c")
        self.assertNotIn("min_freq_khz", shipped_before)

        self._write_profiles({
            "schema_version": 1,
            "profiles": self._fixture_inline_profiles() + ["evo2-zen5-16c"],
            "overrides": {
                "evo2-zen5-16c": {"min_freq_khz": 2_850_000},
            },
        })
        d = descriptor.load_descriptor(self.root)
        by_name = {p["name"]: p for p in d.profiles()}
        self.assertIn("evo2-zen5-16c", by_name)
        merged = by_name["evo2-zen5-16c"]
        self.assertEqual(merged["min_freq_khz"], 2_850_000)
        for key, value in shipped_before.items():
            self.assertEqual(merged[key], value, f"non-overridden shipped field {key!r} changed")

        # Shipped profile stays unmodified.
        self.assertNotIn("min_freq_khz", descriptor.shared_profile("evo2-zen5-16c"))

        out = io.StringIO()
        self.assertEqual(declarations.check(self.root, out), [], out.getvalue())

    def test_repository_wins_over_shipped_field_value(self):
        shipped = descriptor.shared_profile("evo2-zen5-16c")
        self.assertEqual(shipped["role"], "measurement")
        self.assertEqual(shipped["placement"], "declared")

        self._write_profiles({
            "schema_version": 1,
            "profiles": self._fixture_inline_profiles() + ["evo2-zen5-16c"],
            "overrides": {
                "evo2-zen5-16c": {
                    "role": "development",
                    "placement": "allocated",
                    "min_freq_khz": 2_900_000,
                },
            },
        })
        d = descriptor.load_descriptor(self.root)
        merged = next(p for p in d.profiles() if p["name"] == "evo2-zen5-16c")
        self.assertEqual(merged["role"], "development")
        self.assertEqual(merged["placement"], "allocated")
        self.assertEqual(merged["min_freq_khz"], 2_900_000)
        self.assertEqual(merged["cpu"], shipped["cpu"])
        self.assertEqual(merged["logical_cpus"], shipped["logical_cpus"])
        self.assertEqual(merged["thread_rows"], shipped["thread_rows"])

        out = io.StringIO()
        self.assertEqual(declarations.check(self.root, out), [], out.getvalue())

    def test_plain_string_profile_without_overrides_is_unchanged(self):
        shipped = descriptor.shared_profile("evo2-zen5-16c")
        for extra in ({}, {"overrides": {}}, {"overrides": None}):
            with self.subTest(extra=extra):
                self._write_profiles({
                    "schema_version": 1,
                    "profiles": self._fixture_inline_profiles() + ["evo2-zen5-16c"],
                    **extra,
                })
                d = descriptor.load_descriptor(self.root)
                got = next(p for p in d.profiles() if p["name"] == "evo2-zen5-16c")
                self.assertEqual(got, shipped)

    def test_multiple_profiles_only_overridden_profile_changes(self):
        self._write_profiles({
            "schema_version": 1,
            "profiles": self._fixture_inline_profiles() + ["zen2-cpu", "evo2-zen5-16c"],
            "overrides": {
                "evo2-zen5-16c": {"min_freq_khz": 2_850_000},
            },
        })
        d = descriptor.load_descriptor(self.root)
        by_name = {p["name"]: p for p in d.profiles()}
        self.assertEqual(by_name["evo2-zen5-16c"]["min_freq_khz"], 2_850_000)
        self.assertEqual(by_name["zen2-cpu"], descriptor.shared_profile("zen2-cpu"))
        self.assertNotIn("min_freq_khz", by_name["fixture-cpu"])

    def test_unknown_profile_name_in_profiles_still_fails_as_today(self):
        self._write_profiles({
            "schema_version": 1,
            "profiles": ["no-such-profile"],
        })
        d = descriptor.load_descriptor(self.root)
        with self.assertRaises(descriptor.DescriptorError) as caught:
            d.profiles()
        self.assertIn("no shared profile 'no-such-profile'", str(caught.exception))

        # Even if overrides also mentions it, unknown profile resolution fails the same way.
        self._write_profiles({
            "schema_version": 1,
            "profiles": ["no-such-profile"],
            "overrides": {"no-such-profile": {"min_freq_khz": 2_850_000}},
        })
        d = descriptor.load_descriptor(self.root)
        with self.assertRaises(descriptor.DescriptorError) as caught:
            d.profiles()
        self.assertIn("no shared profile 'no-such-profile'", str(caught.exception))

    def test_unknown_profile_name_in_overrides_fails(self):
        for bad_name in ("no-such-profile", "zen2-cpu"):
            with self.subTest(bad_name=bad_name):
                self._write_profiles({
                    "schema_version": 1,
                    "profiles": ["evo2-zen5-16c"],
                    "overrides": {bad_name: {"min_freq_khz": 2_850_000}},
                })
                d = descriptor.load_descriptor(self.root)
                with self.assertRaises(descriptor.DescriptorError) as caught:
                    d.profiles()
                self.assertIn("unknown profile", str(caught.exception))
                self.assertIn(bad_name, str(caught.exception))

    def test_unknown_override_key_fails(self):
        for bad_fields, expected in (
            ({"min_freq_hz": 2_850_000}, "min_freq_hz"),
            ({"not_a_profile_field": True}, "not_a_profile_field"),
            ({"name": "renamed-profile"}, "cannot override 'name'"),
        ):
            with self.subTest(bad_fields=bad_fields):
                self._write_profiles({
                    "schema_version": 1,
                    "profiles": ["evo2-zen5-16c"],
                    "overrides": {"evo2-zen5-16c": bad_fields},
                })
                d = descriptor.load_descriptor(self.root)
                with self.assertRaises(descriptor.DescriptorError) as caught:
                    d.profiles()
                self.assertIn(expected, str(caught.exception))

    def test_malformed_overrides_structure_fails(self):
        for bad_overrides in (["evo2-zen5-16c"], "evo2-zen5-16c", {"evo2-zen5-16c": 2_850_000},
                              {"evo2-zen5-16c": None}):
            with self.subTest(bad_overrides=bad_overrides):
                self._write_profiles({
                    "schema_version": 1,
                    "profiles": ["evo2-zen5-16c"],
                    "overrides": bad_overrides,
                })
                d = descriptor.load_descriptor(self.root)
                with self.assertRaises(descriptor.DescriptorError):
                    d.profiles()

    def test_invalid_override_value_fails_declarations_schema_check(self):
        self._write_profiles({
            "schema_version": 1,
            "profiles": self._fixture_inline_profiles() + ["evo2-zen5-16c"],
            "overrides": {"evo2-zen5-16c": {"min_freq_khz": 0}},
        })
        out = io.StringIO()
        problems = declarations.check(self.root, out)
        self.assertTrue(any("min_freq_khz" in p for p in problems), problems)

    def test_inline_profile_override_merges_and_validates(self):
        self._write_profiles({
            "schema_version": 1,
            "profiles": self._fixture_inline_profiles(),
            "overrides": {"fixture-cpu": {"min_freq_khz": 2_500_000}},
        })
        d = descriptor.load_descriptor(self.root)
        by_name = {p["name"]: p for p in d.profiles()}
        self.assertEqual(by_name["fixture-cpu"]["min_freq_khz"], 2_500_000)
        self.assertEqual(by_name["fixture-cpu"]["logical_cpus"], 8)
        out = io.StringIO()
        self.assertEqual(declarations.check(self.root, out), [], out.getvalue())


if __name__ == "__main__":
    unittest.main()
