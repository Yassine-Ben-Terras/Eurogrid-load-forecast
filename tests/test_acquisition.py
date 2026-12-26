"""Acquisition invariants and optional replay of real downloaded responses."""
from collections import defaultdict
from datetime import UTC, datetime
import hashlib
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT, event, events, inventory, load_schema, plan, snapshot, weather_schema
from edf.native import native_coverage


class AcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = tomllib.loads((ROOT / "configs" / "data.toml").read_text(encoding="utf-8"))

    def test_all_zones_and_fixed_partitions(self):
        expected_zones = {row["zone"] for row in inventory(self.config)}
        for source in ("load", "weather"):
            with self.subTest(source=source):
                queries = plan(self.config, source)
                grouped = defaultdict(list)
                for query in queries:
                    grouped[query.zone].append(query)
                    for year in (2025, 2026):
                        boundary = datetime(year, 1, 1, tzinfo=UTC)
                        self.assertFalse(query.start < boundary < query.stop)
                self.assertEqual(set(grouped), expected_zones)
                for zone, spans in grouped.items():
                    expected = datetime(2019, 1, 1, tzinfo=UTC)
                    if zone == "IT-CALA":
                        hour = 23 if source == "load" else 0
                        expected = datetime(2020, 12, 31, hour=hour, tzinfo=UTC)
                    self.assertEqual(spans[0].start, expected)
                    self.assertEqual(spans[-1].stop, datetime(2026, 12, 1, tzinfo=UTC))
                    for left, right in zip(spans, spans[1:]):
                        self.assertEqual(left.stop, right.start)

    def test_load_query_contains_only_public_provenance(self):
        for query in plan(self.config, "load"):
            self.assertEqual(query.params["documentType"], "A65")
            self.assertEqual(query.params["processType"], "A16")
            self.assertNotIn("securityToken", query.metadata["parameters"])

    def test_resume_after_incomplete_journal_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            event(path, {"attempt": 1})
            with path.open("ab") as file:
                file.write(b'{"attempt":')
            self.assertEqual(list(events(path)), [{"attempt": 1}])
            event(path, {"attempt": 2})
            self.assertEqual(list(events(path)), [{"attempt": 1}, {"attempt": 2}])

    def test_live_weather_payload_replay(self):
        query = plan(self.config, "weather")[0]
        data = ROOT / self.config["acquisition"]["data_root"]
        item = snapshot(data, query, check_hash=True)
        if item is None:
            self.skipTest("Collect one real Open-Meteo chunk to enable payload replay")
        body = (data / item["raw_file"]).read_bytes()
        status, metadata = weather_schema(body, query)
        self.assertEqual(status, "retrieved")
        self.assertEqual(item["sha256"], hashlib.sha256(body).hexdigest())
        self.assertEqual(item["returned_timestamps"], metadata["returned_timestamps"])
        self.assertEqual(metadata["expected_timestamps"], 2160)
        self.assertGreater(metadata["returned_timestamps"], 0)

    def test_live_load_payload_replay(self):
        query = next(query for query in plan(self.config, "load") if query.zone == "AT")
        data = ROOT / self.config["acquisition"]["data_root"]
        item = snapshot(data, query, check_hash=True)
        if item is None or item["status"] != "retrieved":
            self.skipTest("Collect the first Austria ENTSO-E chunk to enable payload replay")
        body = (data / item["raw_file"]).read_bytes()
        status, metadata = load_schema(body, query)
        self.assertEqual(status, "retrieved")
        self.assertEqual(item["native_points"], metadata["native_points"])
        counts = native_coverage(body, query.start, query.stop)
        self.assertGreater(counts["load_hours_with_full_numeric_coverage"], 0)
        self.assertEqual(
            counts["load_hours_with_full_numeric_coverage"]
            + counts["load_hours_with_partial_numeric_coverage"]
            + counts["load_hours_without_numeric_coverage"],
            744,
        )


if __name__ == "__main__":
    unittest.main()
