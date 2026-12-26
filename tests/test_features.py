"""Exercise the point-in-time contract using prepared real observations."""
import json
from pathlib import Path
import sys
import tomllib
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT
from edf.features import build_zone, predictor_names, read_split, verify_feature_config


class FeatureContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = tomllib.loads((ROOT / "configs" / "features.toml").read_text(encoding="utf-8"))
        verify_feature_config(cls.policy)
        manifests = sorted((ROOT / "data" / "processed").glob("hourly-*/manifest.json"),
                           key=lambda path: path.stat().st_mtime_ns)
        if not manifests:
            raise unittest.SkipTest("Run hourly preparation with verified source data")
        cls.path = manifests[-1].parent
        cls.manifest = json.loads(manifests[-1].read_bytes())

    def prepared(self, zone, split):
        return next(item for item in self.manifest["files"] if item["zone"] == zone and item["split"] == split)

    def test_future_observation_removal_preserves_earlier_inputs(self):
        frame = read_split(self.path, self.prepared("DK2", "train")).iloc[:1000].copy()
        scale = float(frame["demand_mw"].median())
        base = build_zone(frame, "DK2", "Europe/Copenhagen", scale, self.policy)
        changed = frame.copy()
        changed.loc[changed.index[800]:, "demand_mw"] = np.nan
        rebuild = build_zone(changed, "DK2", "Europe/Copenhagen", scale, self.policy)
        selected = list(predictor_names(self.policy))
        pd.testing.assert_frame_equal(base[selected].iloc[:803], rebuild[selected].iloc[:803])
        self.assertEqual(base["load_cutoff_utc"].iloc[803], frame.index[800])
        self.assertFalse(np.isnan(base["load_cutoff_minus_0h"].iloc[803]))
        self.assertTrue(np.isnan(rebuild["load_cutoff_minus_0h"].iloc[803]))

    def test_earliest_validation_history_crosses_only_the_partition_boundary(self):
        train = read_split(self.path, self.prepared("DK2", "train"))
        validation = read_split(self.path, self.prepared("DK2", "validation"))
        scale = float(train["demand_mw"].median())
        frame = pd.concat([train.iloc[-200:], validation.iloc[:4]])
        features = build_zone(frame, "DK2", "Europe/Copenhagen", scale, self.policy)
        first_validation = features.loc[validation.index[0]]
        self.assertEqual(first_validation["load_cutoff_utc"], train.index[-3])
        self.assertEqual(first_validation["target_mw"], validation["demand_mw"].iat[0])
        self.assertAlmostEqual(first_validation["load_cutoff_minus_0h"], train["demand_mw"].iat[-3] / scale, places=6)
        self.assertNotIn("target_scaled", predictor_names(self.policy))

    def test_italian_boundary_masks_previous_regime_load(self):
        train = read_split(self.path, self.prepared("IT-CNOR", "train"))
        boundary = pd.Timestamp("2020-12-31T23:00:00Z")
        selected = train.loc[boundary - pd.Timedelta(days=60):boundary + pd.Timedelta(days=43)]
        scale = float(train["demand_mw"].median())
        features = build_zone(selected, "IT-CNOR", "Europe/Rome", scale, self.policy)
        self.assertEqual(features.loc[boundary, "history_end_index"], -1)
        self.assertTrue(np.isnan(features.loc[boundary, "load_cutoff_minus_0h"]))
        self.assertGreaterEqual(features["history_end_index"].iat[-1], 0)

    def test_development_reader_rejects_the_holdout(self):
        with self.assertRaisesRegex(ValueError, "training and validation only"):
            read_split(self.path, self.prepared("DK2", "test"))


if __name__ == "__main__":
    unittest.main()
