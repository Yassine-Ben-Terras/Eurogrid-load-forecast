"""Run the frozen models on the audited, refreshed January–November 2026 holdout."""
import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT, source_lock
from edf.evaluate import forecast_metrics
from edf.features import build_zone, read_split, verify_feature_config
from edf.lightgbm_baseline import save_json
from edf.sequences import SequenceCohort
from edf.train_neural import build_model, forecasts
from freeze_holdout import checksum

KEYS = ["zone", "target_time_utc", "issue_utc"]


class HoldoutCohort(SequenceCohort):
    splits = ("train", "validation", "test")
    evaluation_split = "test"


def verified_path(entry):
    path = (ROOT / entry["file"]).resolve()
    path.relative_to(ROOT)
    if checksum(path) != entry["sha256"]:
        raise ValueError(f"Frozen artifact changed: {entry['file']}")
    return path


def stage_grid(prepared, manifest, development_path, freeze, stage):
    development = json.loads(development_path.read_bytes())
    if development["feature_id"] != freeze["feature_id"]:
        raise ValueError("Development feature manifest differs from the frozen ID")
    feature_policy = development["availability_and_history"]
    verify_feature_config(feature_policy)
    original_dir = ROOT / "data" / "processed" / f"hourly-{freeze['development_dataset_id'][:16]}"
    original = json.loads((original_dir / "manifest.json").read_bytes())
    if original["dataset_id"] != freeze["development_dataset_id"]:
        raise ValueError("Original hourly dataset differs from the frozen ID")
    entries = {(row["zone"], row["split"]): row for row in manifest["files"]}
    old_entries = {(row["zone"], row["split"]): row for row in original["files"]}
    for name in ("train", "validation", "test"):
        (stage / name).mkdir(parents=True)
    for row in development["files"]:
        path = (development_path.parent / row["file"]).resolve()
        if path.parent != development_path.parent / row["split"] or checksum(path) != row["sha256"]:
            raise ValueError("Development grid file differs from the frozen checksum")
        shutil.copyfile(path, stage / row["file"])

    test_files = []
    test_rows = []
    start, stop = (pd.Timestamp(freeze[name]) for name in ("test_start_utc", "test_end_exclusive_utc"))
    for zone, scale in sorted(development["training_median_mw"].items()):
        past = []
        for split in ("train", "validation"):
            row = entries[zone, split]
            if row["sha256"] != old_entries[zone, split]["sha256"]:
                raise ValueError("Refreshed source snapshot changed development data")
            past.append(read_split(prepared, row))
        row = entries[zone, "test"]
        path = (prepared / row["file"]).resolve()
        if path.parent != (prepared / "test").resolve() or checksum(path) != row["sha256"]:
            raise ValueError("Prepared holdout file does not match its manifest")
        actual = pd.read_parquet(path, columns=["timestamp_utc", "zone", "timezone", "zone_regime", "demand_mw"])
        times = actual.pop("timestamp_utc")
        if len(actual) != row["rows"] or not actual["zone"].eq(zone).all() or not times.between(
            start, stop, inclusive="left",
        ).all():
            raise ValueError("Holdout zone, row or time bounds did not reconcile")
        actual.index = pd.DatetimeIndex(times).tz_convert("UTC")
        combined = pd.concat([*past, actual], verify_integrity=True)
        built = build_zone(combined, zone, past[0]["timezone"].iat[0], scale, feature_policy)
        table = built.loc[actual.index].reset_index(names="target_time_utc")
        eligible = table.loc[table["target_mw"].notna()]
        if len(eligible) != row["load_quality"].get("valid", 0):
            raise ValueError("Holdout features dropped eligible measured targets")
        relative = Path("test") / f"{zone}.parquet"
        path = stage / relative
        table.to_parquet(path, index=False, compression="zstd")
        test_files.append({"zone": zone, "split": "test", "file": relative.as_posix(), "sha256": checksum(path),
                           "grid_rows": len(table), "eligible_targets": len(eligible)})
        test_rows.append(eligible[[*KEYS, "target_mw", *[name for name in development["feature_columns"]
                                                         if name != "zone"]]])
    tabular = pd.concat(test_rows, ignore_index=True)
    if len(tabular) != manifest["totals_by_split"]["test"]["valid"]:
        raise ValueError("Holdout sample counts differ from the refreshed hourly manifest")
    save_json(stage / "manifest.json", {
        **development, "files": [*development["files"], *test_files],
        "target_counts": {**development["target_counts"], "test": len(tabular)},
        "test_end_exclusive_utc": freeze["test_end_exclusive_utc"],
    })
    return tabular, development["feature_columns"], development["training_median_mw"]


def run_models(freeze, cohort, tabular, columns, scales, output):
    actuals = tabular[KEYS + ["target_mw"]].rename(columns={"target_mw": "actual_mw"})
    pd.testing.assert_frame_equal(actuals, cohort.evaluation)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    results = []
    prediction_files = {}
    for name, frozen in freeze["primary"].items():
        record = json.loads(verified_path(frozen["run_record"]).read_bytes())
        path = verified_path(frozen["checkpoint"])
        if name == "LightGBM":
            design = tabular[columns].copy()
            design["zone"] = pd.Categorical(design["zone"], categories=record["zone_category_order"])
            scaled = lgb.Booster(model_file=str(path)).predict(design, num_threads=2)
        else:
            state = torch.load(path, map_location=device, weights_only=True)
            model = build_model(cohort, state["trial"], name)
            model.load_state_dict(state["model_state"])
            scaled = forecasts(model, cohort, device, record["settings"]["training"]["batch_size"])
        results.append((name, frozen["run_id"], scaled))
    local = freeze["local_control"]
    record = json.loads(verified_path(local["run_record"]).read_bytes())
    design = tabular[columns].copy()
    design["zone"] = pd.Categorical(design["zone"], categories=record["zone_category_order"])
    local_scaled = np.full(len(tabular), np.nan)
    for zone, positions in design.groupby("zone", observed=True, sort=False).indices.items():
        path = verified_path(local["checkpoints"][zone])
        local_scaled[positions] = lgb.Booster(model_file=str(path)).predict(design.iloc[positions], num_threads=2)
    results.append(("LightGBM local", local["run_id"], local_scaled))
    summaries = []
    zone_tables = []
    for name, run_id, scaled in results:
        predictions = actuals.assign(predicted_mw=scaled * tabular["zone"].map(scales), model=name,
                                     run_id=run_id, split=cohort.evaluation_split)
        zones, summary = forecast_metrics(predictions)
        summaries.append({"model": name, "run_id": run_id, **summary})
        zone_tables.append(zones.assign(model=name, run_id=run_id))
        path = output / f"{run_id}.parquet"
        predictions.to_parquet(path, index=False, compression="zstd")
        prediction_files[run_id] = {"file": path.name, "sha256": checksum(path)}
    pd.DataFrame(summaries).to_csv(output / "models.csv", index=False)
    pd.concat(zone_tables, ignore_index=True).to_csv(output / "zones.csv", index=False)
    return prediction_files, len(actuals)


def evaluate(freeze_path, prepared, vintage):
    freeze = json.loads(freeze_path.read_bytes())
    refresh_policy = freeze["italian_revision_refresh"]
    earliest = datetime.fromisoformat(refresh_policy["not_before_utc"])
    if datetime.now(UTC) < earliest:
        print(f"Holdout evaluation opens after the Italian refresh from {earliest.isoformat()}.")
        return 2
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    refresh = json.loads((vintage / "manifests" / "holdout-refresh.json").read_bytes())
    revision_times = {row["key"]: datetime.fromisoformat(row["retrieved_utc"]) for row in refresh["refreshes"]}
    freeze_digest = checksum(freeze_path)
    if (refresh["freeze_sha256"] != freeze_digest
            or refresh["source_manifest_sha256"] != manifest["source_manifests"]
            or manifest["config_sha256"] != freeze["data_config"]["sha256"]
            or manifest["zone_table_sha256"] != freeze["zone_inventory"]["sha256"]
            or set(revision_times) != set(refresh_policy["request_keys"])
            or any(when < earliest for when in revision_times.values())):
        raise ValueError("The prepared dataset lacks the complete, frozen post-window source refresh")
    development_path = verified_path(freeze["feature_manifest"])
    output_root = ROOT / "results" / "predictions"
    output = output_root / "final-holdout"
    with source_lock(ROOT / "data" / "interim" / "final-evaluation.lock"):
        if output.exists():
            raise ValueError(f"Holdout evaluation has already been written to {output}")
        output_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".holdout-", dir=output_root) as directory:
            base = Path(directory)
            stage, results = base / "features", base / "results"
            results.mkdir()
            table, columns, scales = stage_grid(prepared, manifest, development_path, freeze, stage)
            predictions, observations = run_models(freeze, HoldoutCohort(stage), table, columns, scales, results)
            save_json(results / "manifest.json", {
                "split": "test", "observations": observations, "freeze_sha256": freeze_digest,
                "hourly_dataset_id": manifest["dataset_id"], "prediction_files": predictions,
                "evaluated_utc": datetime.now(UTC).isoformat(),
            })
            os.rename(results, output)
    print(output)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--vintage", type=Path, default=ROOT / "data" / "interim" / "holdout-vintage")
    parser.add_argument("--freeze", type=Path, default=ROOT / "experiments" / "final-freeze.json")
    args = parser.parse_args()
    sys.exit(evaluate(args.freeze, args.prepared, args.vintage))
