"""Compare fixed-setting local and pooled LightGBM fits on the full 2025 cohort."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT
from edf.compare import verified_prediction
from edf.evaluate import forecast_metrics
from edf.lightgbm_baseline import KEYS, development_data, save_json


def compare_local(features, baseline_id, root):
    baseline, global_predictions, global_zones, global_metrics = verified_prediction(root, baseline_id)
    manifest = json.loads((features / "manifest.json").read_bytes())
    if baseline["model"] != "LightGBM" or baseline["feature_id"] != manifest["feature_id"]:
        raise ValueError("A completed global LightGBM run on this feature dataset is required")
    selected = next(trial for trial in baseline["trials"] if trial["name"] == baseline["selected_trial"])
    settings = selected["effective_parameters"]
    rounds = selected["best_iteration"]
    categories = baseline["zone_category_order"]
    names = baseline["feature_columns"]
    if names != manifest["feature_columns"]:
        raise ValueError("Local and global predictor schemas differ")
    train = development_data(features, manifest, "train")
    valid = development_data(features, manifest, "validation")
    if sorted(train["zone"].unique()) != categories or not set(valid["zone"]).issubset(categories):
        raise ValueError("Development zones differ from the global run categories")
    expected_keys = valid[list(KEYS) + ["target_mw"]].rename(columns={"target_mw": "actual_mw"})
    expected_keys = expected_keys.sort_values(list(KEYS[:2])).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected_keys, global_predictions[list(KEYS) + ["actual_mw"]])

    run_id = "lightgbm-local-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    experiment = root / "experiments" / run_id
    checkpoints = root / "checkpoints" / run_id
    experiment.mkdir(parents=True, exist_ok=False)
    checkpoints.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    record = {
        "run_id": run_id, "experiment": "EXP-05", "model": "LightGBM", "status": "running",
        "commit": revision.stdout.strip(), "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "global_run_id": baseline_id, "feature_id": manifest["feature_id"], "settings": settings,
        "boosting_rounds_requested": rounds, "fit_scope": "one model per training zone",
        "zone_category_order": categories, "zones": [], "lightgbm": lgb.__version__,
    }
    status = experiment / "run.json"
    save_json(status, record)
    try:
        run_local_fits(train, valid, names, manifest, record, global_zones, global_metrics, root, checkpoints, status)
    except BaseException as exc:
        record.update(status="failed", failure_type=type(exc).__name__)
        save_json(status, record)
        raise


def run_local_fits(train, valid, names, manifest, record, global_zones, global_metrics, root, checkpoints, status):
    run_id = record["run_id"]
    settings = record["settings"]
    rounds = record["boosting_rounds_requested"]
    categories = record["zone_category_order"]
    predictions = valid[list(KEYS)].copy()
    predictions["actual_mw"] = valid["target_mw"]
    predictions["predicted_mw"] = np.nan
    predictions["model"] = "LightGBM local"
    predictions["run_id"] = run_id
    predictions["split"] = "validation"
    for matrix in (train, valid):
        matrix["zone"] = pd.Categorical(matrix["zone"], categories=categories)
    train_groups = train.groupby("zone", observed=True, sort=False).indices
    validation_groups = valid.groupby("zone", observed=True, sort=False).indices
    for zone in categories:
        positions = train_groups[zone]
        observations = train.iloc[positions]
        dataset = lgb.Dataset(observations[names], label=observations["target_scaled"], categorical_feature=["zone"])
        start = perf_counter()
        model = lgb.train(settings, dataset, num_boost_round=rounds)
        fit_seconds = perf_counter() - start
        if dataset.num_data() != len(positions) or model.current_iteration() > rounds:
            raise ValueError(f"Fit counts failed to reconcile for {zone}")
        path = checkpoints / f"{zone}.txt"
        model.save_model(path)
        verification_model = lgb.Booster(model_file=str(path))
        evaluation_rows = validation_groups.get(zone, [])
        inference_seconds = 0.0
        if len(evaluation_rows):
            design = valid.iloc[evaluation_rows][names]
            start = perf_counter()
            scaled = verification_model.predict(design, num_threads=settings["num_threads"])
            inference_seconds = perf_counter() - start
            np.testing.assert_allclose(scaled, model.predict(design, num_threads=settings["num_threads"]),
                                       rtol=1e-12, atol=1e-12)
            predictions.loc[evaluation_rows, "predicted_mw"] = scaled * manifest["training_median_mw"][zone]
        record["zones"].append({
            "zone": zone, "training_rows": dataset.num_data(), "validation_rows": len(evaluation_rows),
            "fit_seconds": fit_seconds, "validation_inference_seconds": inference_seconds,
            "rounds_fitted": model.current_iteration(), "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
        })
        save_json(status, record)
        print(f"{zone}: {len(positions):,} training, {len(evaluation_rows):,} validation", flush=True)

    zone_records = pd.DataFrame(record["zones"])
    counts = {"train": int(zone_records["training_rows"].sum()),
              "validation": int(zone_records["validation_rows"].sum())}
    if counts != manifest["target_counts"]:
        raise ValueError("Local training or prediction totals differ from the complete cohorts")
    by_zone, local_metrics = forecast_metrics(predictions)
    differences = global_zones.merge(by_zone, on=["zone", "observations"], validate="one_to_one",
                                     suffixes=("_global", "_local"))
    if len(differences) != len(by_zone) or len(differences) != len(global_zones):
        raise ValueError("Global and local validation zones differ")
    differences["local_minus_global_nmae_pp"] = differences["nmae_pct_local"] - differences["nmae_pct_global"]
    output = root / "results" / "comparisons" / run_id
    output.mkdir(parents=True, exist_ok=False)
    differences.to_csv(output / "zones.csv", index=False)
    pd.DataFrame([{"scope": "global", **global_metrics}, {"scope": "local", **local_metrics}]).to_csv(
        output / "models.csv", index=False,
    )
    zone_records.to_csv(output / "fit_accounting.csv", index=False)
    prediction_path = root / "results" / "predictions" / f"{run_id}.parquet"
    predictions.to_parquet(prediction_path, index=False, compression="zstd")
    record.update(
        status="complete", sample_counts=counts, validation_metrics=local_metrics,
        prediction_sha256=sha256(prediction_path.read_bytes()).hexdigest(),
        total_fit_seconds=float(zone_records["fit_seconds"].sum()),
        validation_inference_seconds=float(zone_records["validation_inference_seconds"].sum()),
    )
    save_json(status, record)
    print(json.dumps({"run_id": run_id, **local_metrics}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("global_run_id")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    compare_local(args.features, args.global_run_id, args.root)
