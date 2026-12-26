"""Summarize validation forecast errors by predetermined operating conditions."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .acquire import ROOT, atomic_write, inventory
from .compare import verified_prediction
from .evaluate import forecast_metrics
from .features import availability_delay


def conditions(predictions, zones, thresholds, delay_policy):
    groups = []
    for zone, frame in predictions.groupby("zone", sort=False):
        local = pd.DatetimeIndex(frame["target_time_utc"]).tz_convert(zones[zone]["timezone"])
        hours = local.hour.to_numpy()
        months = local.month.to_numpy()
        peak = (local.dayofweek.to_numpy() < 5) & (hours >= 8) & (hours < 20)
        season_codes = np.array(["winter", "spring", "summer", "autumn"])
        groups.append(frame.assign(
            local_hour=hours, local_month=months, season=season_codes[(months % 12) // 3],
            operating_period=np.where(peak, "weekday_08_to_19", "other_hours"),
            demand_level=np.where(frame["actual_mw"].ge(thresholds[zone]), "at_or_above_training_p99",
                                  "below_training_p99"),
            load_delay_hours=availability_delay(zone, delay_policy),
        ))
    return pd.concat(groups, ignore_index=True)


def figures(tables, model, target):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    labels = {
        "local_hour": ("Local hour", "Hour"), "local_month": ("Local month", "Month"),
        "season": ("Season", ""), "demand_level": ("Demand relative to the training 99th percentile", ""),
    }
    for axis, (field, (title, xlabel)) in zip(axes.flat, labels.items()):
        table = tables[field]
        if field == "season":
            table = table.set_index("group").reindex(["winter", "spring", "summer", "autumn"]).reset_index()
        levels = table["group"]
        if field in ("local_hour", "local_month"):
            axis.plot(levels, table["macro_nmae_pct"], linewidth=2, color="#195b87")
            axis.set_xticks(range(0, 24, 3) if field == "local_hour" else range(1, 13))
        else:
            tick_labels = ["At or above p99", "Below p99"] if field == "demand_level" else levels
            axis.bar(tick_labels, table["macro_nmae_pct"], color="#195b87")
        axis.set(title=title, xlabel=xlabel, ylabel="Macro nMAE (%)")
        axis.grid(axis="y", alpha=.2)
    fig.suptitle(f"{model} validation errors by operating condition")
    fig.savefig(target, dpi=180)
    plt.close(fig)


def diagnose(run_id, root):
    record, predictions, _, _ = verified_prediction(root, run_id)
    source_config = tomllib.loads((root / "configs" / "data.toml").read_text(encoding="utf-8"))
    zones = {row["zone"]: row for row in inventory(source_config)}
    eda = root / "results" / "eda" / f"hourly-{record['prepared_id'][:16]}"
    training_manifest = json.loads((eda / "manifest.json").read_bytes())
    if training_manifest["split"] != "train" or training_manifest["dataset_id"] != record["prepared_id"]:
        raise ValueError("Demand thresholds must come from the matching training dataset")
    thresholds = pd.read_csv(eda / "zone_demand.csv").set_index("zone")["p99_mw"]
    features = root / "data" / "processed" / f"features-{record['feature_id'][:16]}" / "manifest.json"
    feature_manifest = json.loads(features.read_bytes())
    if feature_manifest["feature_id"] != record["feature_id"]:
        raise ValueError("Load delays do not match the training run")
    segmented = conditions(predictions, zones, thresholds, feature_manifest["availability_and_history"]["availability"])
    fields = ("local_hour", "local_month", "season", "operating_period", "demand_level", "load_delay_hours")
    output = root / "results" / "diagnostics" / run_id
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for field in fields:
        group_rows = []
        for value, rows in segmented.groupby(field, sort=True):
            _, metrics = forecast_metrics(rows)
            group_rows.append({"group": value, **metrics})
        table = pd.DataFrame(group_rows)
        if int(table["observations"].sum()) != len(predictions):
            raise ValueError(f"Diagnostic cohort did not reconcile for {field}")
        tables[field] = table
        table.to_csv(output / f"by_{field}.csv", index=False)
    figures(tables, record["model"], output / "validation_operating_conditions.png")
    manifest = {
        "run_id": run_id, "split": "validation", "data_id": record["prepared_id"],
        "observations": len(predictions), "generated_utc": datetime.now(UTC).isoformat(),
        "conditions": fields, "p99_cutoffs": "per-zone 2019–2024 quantiles",
        "operating_period": "weekday target hours 08–19 local inclusive",
    }
    atomic_write(output / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    print(tables["demand_level"].to_string(index=False))
    print(tables["load_delay_hours"].to_string(index=False))
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    diagnose(args.run_id, args.root)
