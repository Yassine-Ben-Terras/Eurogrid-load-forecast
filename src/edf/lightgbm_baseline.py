"""Train and tune the global LightGBM baseline on development partitions."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import tomllib

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .acquire import ROOT, atomic_write
from .evaluate import forecast_metrics

KEYS = ("zone", "target_time_utc", "issue_utc")
LABELS = ("target_mw", "target_scaled")


def save_json(path, info):
    atomic_write(path, (json.dumps(info, indent=2, sort_keys=True) + "\n").encode())


def development_data(feature_root, manifest, split):
    if split not in ("train", "validation"):
        raise ValueError("Baseline development only accepts training and validation")
    predictors = list(manifest["feature_columns"])
    if set(predictors).intersection((*LABELS, *KEYS[1:])) or "zone" not in predictors:
        raise ValueError("Feature manifest contains invalid predictors")
    columns = list(dict.fromkeys([*predictors, *KEYS, *LABELS]))
    pieces = []
    for row in sorted(manifest["files"], key=lambda entry: entry["zone"]):
        if row["split"] != split:
            continue
        path = (feature_root / row["file"]).resolve()
        if path.parent != (feature_root / split).resolve():
            raise ValueError("Feature file is outside the requested development split")
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Feature checksum mismatch at {path}")
        piece = pd.read_parquet(path, columns=columns).dropna(subset=["target_mw"])
        if len(piece) != row["eligible_targets"] or not piece["zone"].eq(row["zone"]).all():
            raise ValueError("Model cohort differs from the feature manifest")
        pieces.append(piece)
    table = pd.concat(pieces, ignore_index=True)
    if len(table) != manifest["target_counts"][split] or table.duplicated(list(KEYS[:2])).any():
        raise ValueError(f"Model sample counts or keys do not reconcile for {split}")
    if not (table["target_time_utc"] - table["issue_utc"]).eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Model cohort has invalid forecast keys")
    boundary = pd.Timestamp("2025-01-01T00:00:00Z")
    expected = (table["target_time_utc"] < boundary if split == "train" else
                table["target_time_utc"].between(boundary, pd.Timestamp("2026-01-01T00:00:00Z"),
                                                inclusive="left"))
    if not expected.all():
        raise ValueError(f"Invalid target timestamp for {split}")
    return table


def recorder(zone_codes, actual_scaled, category_count):
    totals = np.bincount(zone_codes, weights=actual_scaled, minlength=category_count)
    observed = totals > 0

    def macro_nmae(predicted, dataset):
        if len(predicted) != len(actual_scaled) or dataset.num_data() != len(actual_scaled):
            raise ValueError("Validation callback received a different cohort")
        errors = np.abs(predicted - actual_scaled)
        by_zone = np.bincount(zone_codes, weights=errors, minlength=category_count)
        return "macro_nmae_pct", float(100 * (by_zone[observed] / totals[observed]).mean()), False

    return macro_nmae


def plots(by_zone, predictions, traces, folder):
    folder.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    week = pd.Timestamp("2025-01-06T00:00:00Z")
    sample = predictions.loc[(predictions["zone"] == "AT") &
                             predictions["target_time_utc"].between(week, week + pd.Timedelta(days=7),
                                                                    inclusive="left")].sort_values("target_time_utc")
    axis.plot(sample["target_time_utc"], sample["actual_mw"], label="Actual", linewidth=1.8, color="#195b87")
    axis.plot(sample["target_time_utc"], sample["predicted_mw"], label="LightGBM", linewidth=1.4, color="#b44a27")
    axis.set(title="Austria validation forecasts, 6–12 January 2025", xlabel="Target time (UTC)", ylabel="Demand (MW)")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    fig.savefig(folder / "austria_validation_week.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 9), layout="constrained")
    ordered = by_zone.sort_values("nmae_pct")
    axis.barh(ordered["zone"], ordered["nmae_pct"], color="#195b87")
    axis.set(title="LightGBM validation errors by bidding zone", xlabel="nMAE (%)", ylabel="Bidding zone")
    axis.grid(axis="x", alpha=.2)
    fig.savefig(folder / "validation_zone_nmae.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    for trial, trace in traces.items():
        axis.plot(range(1, len(trace) + 1), trace, label=trial)
    axis.set(title="LightGBM validation learning curves", xlabel="Boosting iteration", ylabel="Macro nMAE (%)")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    fig.savefig(folder / "validation_learning_curves.png", dpi=180)
    plt.close(fig)


def train_baseline(feature_root, config_path, output_root):
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    manifest = json.loads((feature_root / "manifest.json").read_bytes())
    run_id = "lightgbm-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    experiment = output_root / "experiments" / run_id
    experiment.mkdir(parents=True, exist_ok=False)
    status = experiment / "run.json"
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    metadata = {
        "run_id": run_id, "experiment": "EXP-01", "model": "LightGBM",
        "status": "running", "feature_id": manifest["feature_id"],
        "prepared_id": manifest["prepared_id"], "environment": {
            "system": platform.platform(), "python": platform.python_version(),
            "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        },
        "commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "trainer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "configuration_sha256": sha256(config_bytes).hexdigest(),
        "settings": config, "trials": [],
    }
    save_json(status, metadata)
    try:
        return _fit_baseline(feature_root, manifest, config, output_root, experiment, metadata)
    except BaseException as error:
        metadata.update(status="failed", failure_type=type(error).__name__)
        save_json(status, metadata)
        raise


def _fit_baseline(feature_root, manifest, config, root, experiment, metadata):
    train = development_data(feature_root, manifest, "train")
    valid = development_data(feature_root, manifest, "validation")
    names = list(manifest["feature_columns"])
    categories = sorted(train["zone"].unique())
    if not set(valid["zone"]).issubset(categories):
        raise ValueError("Validation contains zones missing in the training encoder")
    train_x = train[names].copy()
    valid_x = valid[names].copy()
    for matrix in (train_x, valid_x):
        matrix["zone"] = pd.Categorical(matrix["zone"], categories=categories)
    train_y = train["target_scaled"].to_numpy(dtype=np.float32)
    valid_y = valid["target_scaled"].to_numpy(dtype=np.float32)
    codes = valid_x["zone"].cat.codes.to_numpy()
    score = recorder(codes, valid_y, len(categories))
    parameters = {**config["parameters"], "seed": config["training"]["seed"]}
    metadata["sample_counts"] = {"train": len(train_y), "validation": len(valid_y)}
    metadata["zone_category_order"] = categories
    metadata["feature_columns"] = names
    save_json(experiment / "run.json", metadata)
    print(f"Training on {len(train_y):,} targets and validating on {len(valid_y):,} targets", flush=True)

    traces = {}
    selected_booster = None
    selected_score = float("inf")
    for trial in config["trials"]:
        trial_name = trial["name"]
        settings = {**parameters, **{key: value for key, value in trial.items() if key not in ("name", "max_rounds")}}
        history = {}
        dtrain = lgb.Dataset(train_x, label=train_y, categorical_feature=["zone"])
        dvalid = lgb.Dataset(valid_x, label=valid_y, reference=dtrain, categorical_feature=["zone"])
        started = perf_counter()
        fitted = lgb.train(
            settings, dtrain, num_boost_round=trial["max_rounds"], valid_sets=[dvalid],
            valid_names=["validation"], feval=score,
            callbacks=[lgb.early_stopping(config["training"]["early_stopping_rounds"], first_metric_only=True),
                       lgb.record_evaluation(history), lgb.log_evaluation(25)],
        )
        elapsed = perf_counter() - started
        if dtrain.num_data() != len(train) or dvalid.num_data() != len(valid):
            raise ValueError("LightGBM dataset fit counts differ from the validated cohort")
        trace = history["validation"]["macro_nmae_pct"]
        if not np.isfinite(trace).all():
            raise ValueError("Non-finite validation errors in the training trace")
        traces[trial_name] = trace
        best_iteration = fitted.best_iteration or len(trace)
        best_score = trace[best_iteration - 1]
        metadata["trials"].append({
            "name": trial_name, "status": "complete", "fit_seconds": elapsed,
            "validation_macro_nmae_pct": best_score, "best_iteration": best_iteration,
            "rounds_executed": len(trace), "training_rows": dtrain.num_data(),
            "validation_rows": dvalid.num_data(), "effective_parameters": settings,
        })
        if best_score < selected_score:
            selected_booster, selected_score = fitted, best_score
            metadata["selected_trial"] = trial_name
        save_json(experiment / "run.json", metadata)
        pd.DataFrame({"iteration": range(1, len(trace) + 1), "macro_nmae_pct": trace}).to_csv(
            experiment / f"{trial_name}_validation_trace.csv", index=False,
        )

    if selected_booster is None:
        raise ValueError("Training produced no baseline")
    run_id = metadata["run_id"]
    checkpoints = root / "checkpoints" / run_id
    checkpoints.mkdir(parents=True)
    model_path = checkpoints / "model.txt"
    selected_booster.save_model(model_path)
    started = perf_counter()
    scaled_prediction = selected_booster.predict(valid_x, num_threads=parameters["num_threads"])
    metadata["validation_inference_seconds"] = perf_counter() - started
    restored = lgb.Booster(model_file=str(model_path))
    np.testing.assert_allclose(scaled_prediction, restored.predict(valid_x, num_threads=parameters["num_threads"]),
                               rtol=1e-12, atol=1e-12)

    predictions = valid[list(KEYS)].copy()
    predictions["actual_mw"] = valid["target_mw"]
    predictions["predicted_mw"] = scaled_prediction * valid["zone"].map(manifest["training_median_mw"])
    predictions["model"] = "LightGBM"
    predictions["run_id"] = run_id
    predictions["split"] = "validation"
    by_zone, summary = forecast_metrics(predictions)
    if len(predictions) != metadata["sample_counts"]["validation"]:
        raise ValueError("Prediction count differs from the expected validation cohort")
    if not np.isclose(summary["macro_nmae_pct"], selected_score, atol=1e-5):
        raise ValueError("Stored prediction metrics differ from the validation selection score")

    predictions_path = root / "results" / "predictions" / f"{run_id}.parquet"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(predictions_path, index=False, compression="zstd")
    metrics_root = root / "results" / "metrics" / run_id
    metrics_root.mkdir(parents=True, exist_ok=True)
    by_zone.to_csv(metrics_root / "validation_by_zone.csv", index=False)
    save_json(metrics_root / "validation_summary.json", summary)
    importance = pd.DataFrame({
        "feature": selected_booster.feature_name(), "gain": selected_booster.feature_importance("gain"),
        "splits": selected_booster.feature_importance("split"),
    })
    importance.sort_values("gain", ascending=False).to_csv(metrics_root / "feature_importance.csv", index=False)
    plots(by_zone, predictions, traces, root / "results" / "figures" / run_id)
    metadata.update(
        status="complete", validation_metrics=summary,
        model_sha256=sha256(model_path.read_bytes()).hexdigest(),
        prediction_sha256=sha256(predictions_path.read_bytes()).hexdigest(),
    )
    save_json(experiment / "run.json", metadata)
    print(json.dumps({"run_id": run_id, "selected_trial": metadata["selected_trial"], **summary}, indent=2))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "lightgbm.toml")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    train_baseline(args.features, args.config, args.output_root)
