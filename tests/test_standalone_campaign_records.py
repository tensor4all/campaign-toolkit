"""Standalone campaign records under campaigns/<name>/ validate against their schema.

These manifests are not `validate_run` manifests (they are not crate benchmark runs), so this
test is the check that keeps `campaigns/*/run.yaml` from drifting away from the record layout.
"""
import json
import pathlib
import sys
import unittest

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import jsonschema_lite  # noqa: E402

SCHEMA = TOOLKIT / "schemas" / "standalone-campaign-record.schema.json"
CAMPAIGNS = TOOLKIT / "campaigns"


class StandaloneCampaignRecordTest(unittest.TestCase):
    def manifests(self):
        return sorted(CAMPAIGNS.glob("*/run.yaml"))

    def test_there_is_at_least_one_record(self):
        self.assertTrue(self.manifests())

    def test_every_run_manifest_validates_against_the_schema(self):
        schema = json.loads(SCHEMA.read_text())
        for path in self.manifests():
            manifest = yaml.safe_load(path.read_text())
            with self.subTest(record=path.parent.name):
                jsonschema_lite.validate(manifest, schema)
                self.assertEqual(manifest["campaign"], path.parent.name)
                for key, rel in manifest["files"].items():
                    self.assertTrue((path.parent / rel).exists(), f"{path.parent.name}: files.{key} {rel} is missing")

    def test_the_schema_rejects_a_wrong_kind(self):
        schema = json.loads(SCHEMA.read_text())
        manifest = yaml.safe_load(self.manifests()[0].read_text())
        manifest["kind"] = "benchmark-run"
        with self.assertRaises(jsonschema_lite.ValidationError):
            jsonschema_lite.validate(manifest, schema)


if __name__ == "__main__":
    unittest.main()
