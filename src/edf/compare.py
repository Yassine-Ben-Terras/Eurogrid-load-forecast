"""Compare verified validation predictions on identical measured target keys."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd
import numpy as np

from .acquire import ROOT, atomic_write
from .evaluate import forecast_metrics

KEYS = ["zone", "target_time_utc"]


def verified_prediction(root, run_id):
    if not re.fullmatch(r"(?:lightgbm|gru|transformer)-\d{8}T\d{6}Z", run_id):
        raise ValueError("Unexpected development run identifier")
    record = json.loads((root / "experiments" / run_id / "run.json").read_bytes())
    if record["run_id"] != run_id or record["status"] != "complete":
        raise ValueError(f"Run is not a completed development experiment: {run_id}")
    path = root / "results" / "predictions" / f"{run_id}.parquet"
    if sha256(path.read_bytes()).hexdigest() != record["prediction_sha256"]:
        raise ValueError(f"Stored predictions do not match the checksum: {run_id}")
    frame = pd.read_parquet(path).sort_values(KEYS).reset_index(drop=True)
    if not frame["split"].eq("validation").all() or not frame["run_id"].eq(run_id).all():
        raise ValueError(f"Prediction partition or run ID differs: {run_id}")
    if not frame["target_time_utc"].between(
        pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC"), inclusive="left",
    ).all() or not (frame["target_time_utc"] - frame["issue_utc"]).eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f"Unexpected forecast timestamps: {run_id}")
    if not frame["model"].eq(record["model"]).all():
        raise ValueError(f"Prediction model does not match run metadata: {run_id}")
    table, summary = forecast_metrics(frame)
    if any(not np.isclose(value, record["validation_metrics"][metric], atol=1e-10, rtol=1e-10)
           for metric, value in summary.items()):
        raise ValueError(f"Reported metrics do not match persisted predictions: {run_id}")
    return record, frame, table, summary


def compare(root, run_ids):
    rows = []
    zone_tables = []
    reference = None
    feature_id = None
    seen = set()
    for run_id in run_ids:
        metadata, frame, per_zone, summary = verified_prediction(root, run_id)
        model = metadata["model"]
        if model in seen:
            raise ValueError("Pass only one selected configuration per model family")
        seen.add(model)
        aligned = frame[KEYS + ["issue_utc", "actual_mw"]]
        if reference is None:
            reference = aligned
            feature_id = metadata["feature_id"]
        elif feature_id != metadata["feature_id"] or not reference.equals(aligned):
            raise ValueError("Validation data versions, actuals or target keys differ")
        rows.append({
            "model": model, "run_id": run_id, **summary,
            "validation_inference_seconds": metadata["validation_inference_seconds"],
        })
        zone_tables.append(per_zone.assign(model=model, run_id=run_id))
    if "LightGBM" not in seen or len(seen) < 2:
        raise ValueError("Compare LightGBM with at least one completed neural run")
    validation = pd.DataFrame(rows)
    baseline = validation.loc[validation["model"].eq("LightGBM"), "macro_nmae_pct"].iat[0]
    validation["relative_macro_nmae_improvement_pct"] = (
        100 * (baseline - validation["macro_nmae_pct"]) / baseline if baseline > 0 else np.nan
    )
    version = sha256(json.dumps(sorted(run_ids)).encode()).hexdigest()[:16]
    output = root / "results" / "comparisons" / f"validation-{version}"
    output.mkdir(parents=True, exist_ok=True)
    validation.to_csv(output / "models.csv", index=False)
    pd.concat(zone_tables, ignore_index=True).to_csv(output / "zones.csv", index=False)
    manifest = {"split": "validation", "feature_id": feature_id, "run_ids": run_ids,
                "common_observations": len(reference), "models": sorted(seen)}
    atomic_write(output / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    print(validation.to_string(index=False))
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    compare(args.root, args.run_ids)
