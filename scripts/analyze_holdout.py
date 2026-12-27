"""Verify aligned forecasts and export aggregate error diagnostics for a frozen cohort."""
import argparse
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT, inventory
from edf.diagnostics import conditions
from edf.evaluate import forecast_metrics
from freeze_holdout import checksum

KEYS = ["zone", "target_time_utc", "issue_utc", "actual_mw"]
GROUPS = ("local_hour", "local_month", "season", "operating_period", "demand_level", "load_delay_hours")


def forecasts_for(path, entry, run_id, model, split, start, stop):
    directory = path.resolve()
    path = (directory / entry["file"]).resolve()
    if path.parent != directory or checksum(path) != entry["sha256"]:
        raise ValueError(f"Prediction checksum mismatch for {run_id}")
    frame = pd.read_parquet(path).sort_values(KEYS[:2]).reset_index(drop=True)
    if (frame.empty or not frame["split"].eq(split).all() or not frame["run_id"].eq(run_id).all()
            or not frame["model"].eq(model).all()
            or not frame["target_time_utc"].between(start, stop, inclusive="left").all()
            or not (frame["target_time_utc"] - frame["issue_utc"]).eq(pd.Timedelta(hours=1)).all()):
        raise ValueError(f"Unexpected forecast keys or labels for {run_id}")
    return frame


def analyze(freeze_path, predictions, output, rehearsal=False):
    freeze = json.loads(freeze_path.read_bytes())
    records = {model: entry for model, entry in freeze["primary"].items()}
    records["LightGBM local"] = freeze["local_control"]
    if rehearsal:
        split, start, stop = "validation", pd.Timestamp("2025-01-01T00:00Z"), pd.Timestamp("2026-01-01T00:00Z")
        observations = freeze["validation_targets"]
        files = {}
        for entry in records.values():
            record_path = ROOT / entry["run_record"]["file"]
            if checksum(record_path) != entry["run_record"]["sha256"]:
                raise ValueError("Frozen validation run record changed")
            record = json.loads(record_path.read_bytes())
            files[entry["run_id"]] = {"file": entry["run_id"] + ".parquet", "sha256": record["prediction_sha256"]}
    else:
        split, start, stop = "test", pd.Timestamp(freeze["test_start_utc"]), pd.Timestamp(freeze["test_end_exclusive_utc"])
        manifest = json.loads((predictions / "manifest.json").read_bytes())
        if manifest["split"] != split or manifest["freeze_sha256"] != checksum(freeze_path):
            raise ValueError("The holdout result does not match the frozen study")
        observations, files = manifest["observations"], manifest["prediction_files"]
    if set(files) != {entry["run_id"] for entry in records.values()}:
        raise ValueError("Prediction inventory differs from the four frozen models")

    feature_path = ROOT / freeze["feature_manifest"]["file"]
    if checksum(feature_path) != freeze["feature_manifest"]["sha256"]:
        raise ValueError("Frozen feature manifest changed")
    policy = json.loads(feature_path.read_bytes())["availability_and_history"]["availability"]
    data_config = ROOT / freeze["data_config"]["file"]
    if checksum(data_config) != freeze["data_config"]["sha256"]:
        raise ValueError("Frozen data configuration changed")
    inventory_config = tomllib.loads(data_config.read_text(encoding="utf-8"))
    zone_entry = freeze["zone_inventory"]
    if checksum(ROOT / zone_entry["file"]) != zone_entry["sha256"]:
        raise ValueError("Frozen zone inventory changed")
    zones = {row["zone"]: row for row in inventory(inventory_config)}
    eda = ROOT / "results" / "eda" / f"hourly-{freeze['development_dataset_id'][:16]}"
    training = json.loads((eda / "manifest.json").read_bytes())
    if training["split"] != "train" or training["dataset_id"] != freeze["development_dataset_id"]:
        raise ValueError("Extreme-demand thresholds must come from the frozen training data")
    thresholds = pd.read_csv(eda / "zone_demand.csv").set_index("zone")["p99_mw"]

    reference, models, by_zone, diagnostics = None, [], [], []
    for model, entry in records.items():
        run = entry["run_id"]
        frame = forecasts_for(predictions, files[run], run, model, split, start, stop)
        if len(frame) != observations:
            raise ValueError(f"Forecast count differs for {model}")
        if reference is None:
            reference = frame[KEYS]
        else:
            pd.testing.assert_frame_equal(frame[KEYS], reference)
        table, overall = forecast_metrics(frame)
        models.append({"split": split, "model": model, **overall})
        by_zone.append(table.assign(split=split, model=model))
        segmented = conditions(frame, zones, thresholds, policy)
        for field in GROUPS:
            count = 0
            for group, rows in segmented.groupby(field, sort=True):
                _, metrics = forecast_metrics(rows)
                residuals = rows["predicted_mw"] - rows["actual_mw"]
                count += len(rows)
                diagnostics.append({"split": split, "model": model, "condition": field, "group": group,
                                    "mean_error_mw": float(np.mean(residuals)), **metrics})
            if count != observations:
                raise ValueError(f"Incomplete diagnostic cohort for {field}")
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(models).to_csv(output / "models.csv", index=False)
    pd.concat(by_zone, ignore_index=True).to_csv(output / "zones.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "conditions.csv", index=False)
    print(f"Verified {observations:,} aligned {split} targets per model and wrote aggregate diagnostics to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--freeze", type=Path, default=ROOT / "experiments/final-freeze.json")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--validation-rehearsal", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "results/predictions"
    analyze(args.freeze, args.predictions or (folder if args.validation_rehearsal else folder / "final-holdout"),
            args.output, args.validation_rehearsal)
