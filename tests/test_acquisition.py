"""Acquisition invariants and optional replay of real downloaded responses."""
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import hashlib
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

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

    def test_live_danish_load_across_both_clock_changes(self):
        data = ROOT / self.config["acquisition"]["data_root"]
        denmark = ZoneInfo("Europe/Copenhagen")
        queries = [query for query in plan(self.config, "load") if query.zone == "DK2"]
        transitions = ((datetime(2020, 3, 29, tzinfo=denmark), 23),
                       (datetime(2020, 10, 25, tzinfo=denmark), 25))
        for local_day, hours in transitions:
            with self.subTest(day=local_day.date()):
                start = local_day.astimezone(UTC)
                stop = (local_day + timedelta(days=1)).astimezone(UTC)
                query = next(query for query in queries if query.start <= start < query.stop)
                item = snapshot(data, query, check_hash=True)
                if item is None or item["status"] != "retrieved":
                    self.skipTest("Collect the corresponding DK2 window to enable clock-change replay")
                body = (data / item["raw_file"]).read_bytes()
                self.assertEqual(native_coverage(body, start, stop)["load_hours_with_full_numeric_coverage"], hours)

    def test_live_quarter_hour_load_uses_duration_weighted_mean(self):
        from edf.prepare import hourly_load

        query = next(query for query in plan(self.config, "load") if query.zone == "AT")
        data = ROOT / self.config["acquisition"]["data_root"]
        item = snapshot(data, query, check_hash=True)
        if item is None or item["status"] != "retrieved":
            self.skipTest("Collect the first Austria chunk to enable aggregation replay")
        body = (data / item["raw_file"]).read_bytes()
        document = ElementTree.fromstring(body)
        series = document.find("{*}TimeSeries")
        period = series.find("{*}Period")
        self.assertEqual(period.findtext("{*}resolution"), "PT15M")
        points = {int(point.findtext("{*}position")): Decimal(point.findtext("{*}quantity"))
                  for point in period.findall("{*}Point")}
        four_quarters = [points[max(position for position in points if position <= index)]
                         for index in range(1, 5)]
        hourly, _ = hourly_load(query, body)
        self.assertAlmostEqual(hourly["demand_mw"].iat[0], float(sum(four_quarters) / 4), places=8)
        self.assertEqual(hourly["load_covered_minutes"].iat[0], 60)

    def test_live_bosnia_bounds_quarantine_contradictions_and_preserve_blackout(self):
        from edf.prepare import hourly_load, quarantine_load_bounds

        data = ROOT / self.config["acquisition"]["data_root"]
        queries = [query for query in plan(self.config, "load") if query.zone == "BA"]
        bounds = self.config["load_quality"]["bounds_mw"]["BA"]
        for time, expected, quarantine in (
            ("2021-12-07T16:00:00Z", 16590.52, True),
            ("2022-07-31T01:00:00Z", 0.44, True),
            ("2024-06-21T11:00:00Z", 237, False),
        ):
            with self.subTest(time=time):
                timestamp = datetime.fromisoformat(time)
                query = next(query for query in queries if query.start <= timestamp < query.stop)
                item = snapshot(data, query, check_hash=True)
                if item is None or item["status"] != "retrieved":
                    self.skipTest("Collect the corresponding Bosnia chunk to enable data-quality replay")
                body = (data / item["raw_file"]).read_bytes()
                frame, _ = hourly_load(query, body)
                frame["zone"] = "BA"
                excluded = quarantine_load_bounds(frame, bounds)
                if quarantine:
                    self.assertAlmostEqual(excluded.at[timestamp, "reported_mw"], expected, places=8)
                    self.assertEqual(frame.at[timestamp, "load_quality"], "outside_evidenced_zone_bounds")
                else:
                    self.assertNotIn(timestamp, excluded.index)
                    self.assertEqual(frame.at[timestamp, "demand_mw"], expected)


if __name__ == "__main__":
    unittest.main()
