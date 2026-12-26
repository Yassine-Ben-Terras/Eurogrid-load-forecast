"""Seal model choices and source rules using only verified development artifacts."""
import argparse
from datetime import UTC, datetime, timedelta
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
import re
import sys
import tomllib

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT, at_midnight, plan
from edf.compare import KEYS, verified_prediction
from edf.evaluate import forecast_metrics
from edf.lightgbm_baseline import save_json


def checksum(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def pinned(root, path, digest=None):
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    actual = checksum(path)
    if digest is not None and actual != digest:
        raise ValueError(f"Artifact checksum mismatch for {relative}")
    return {"file": relative, "sha256": actual}


def freeze(root, features, data_config, run_ids, local_id, output):
    config = tomllib.loads(data_config.read_text(encoding="utf-8"))
    manifest = json.loads((features / "manifest.json").read_bytes())
    key_columns = KEYS + ["issue_utc", "actual_mw"]
    primary = {}
    reference = None
    for run_id in run_ids:
        record, frame, _, _ = verified_prediction(root, run_id)
        if record["feature_id"] != manifest["feature_id"] or record["model"] in primary:
            raise ValueError("The primary runs must be distinct and share the frozen features")
        if reference is None:
            reference = frame[key_columns]
        else:
            pd.testing.assert_frame_equal(frame[key_columns], reference)
        name = record["model"]
        filename = "model.txt" if name == "LightGBM" else f"{record['selected_trial']}-best.pt"
        primary[name] = {
            "run_id": run_id, "trial": record["selected_trial"],
            "run_record": pinned(root, root / "experiments" / run_id / "run.json"),
            "checkpoint": pinned(root, root / "checkpoints" / run_id / filename, record["model_sha256"]),
        }
    if set(primary) != {"LightGBM", "GRU", "Transformer"}:
        raise ValueError("Exactly the three primary model families must be frozen")

    if not re.fullmatch(r"lightgbm-local-\d{8}T\d{6}Z", local_id):
        raise ValueError("Invalid local comparison run identifier")
    local_path = root / "experiments" / local_id / "run.json"
    local = json.loads(local_path.read_bytes())
    local_predictions = root / "results" / "predictions" / f"{local_id}.parquet"
    pinned(root, local_predictions, local["prediction_sha256"])
    frame = pd.read_parquet(local_predictions).sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[key_columns], reference)
    _, local_metrics = forecast_metrics(frame)
    if (local["status"] != "complete" or local["global_run_id"] != primary["LightGBM"]["run_id"]
            or local["feature_id"] != manifest["feature_id"] or not all(
                isclose(value, local["validation_metrics"][name], rel_tol=1e-12, abs_tol=1e-12)
                for name, value in local_metrics.items()
            )):
        raise ValueError("Unverified local comparison run")
    local_models = {
        row["zone"]: pinned(root, root / "checkpoints" / local_id / f"{row['zone']}.txt", row["checkpoint_sha256"])
        for row in local["zones"]
    }
    if set(local_models) != set(manifest["training_median_mw"]):
        raise ValueError("A training zone is missing from the local checkpoint set")

    stop = at_midnight(config["study"]["end_exclusive"])
    refresh = [q.key for q in plan(config, "load") if q.zone.startswith("IT-") and q.stop == stop]
    policy = {
        "version": 1, "feature_id": manifest["feature_id"], "development_dataset_id": manifest["prepared_id"],
        "feature_manifest": pinned(root, features / "manifest.json"),
        "data_config": pinned(root, data_config), "zone_inventory": pinned(root, root / config["acquisition"]["zone_file"]),
        "primary": primary, "local_control": {"run_id": local_id, "checkpoints": local_models,
                                                "run_record": pinned(root, local_path)},
        "selection_partition": "validation", "validation_targets": len(reference),
        "test_start_utc": at_midnight(config["study"]["test_start"]).isoformat(),
        "test_end_exclusive_utc": stop.isoformat(), "horizon_hours": 1,
        "metrics": ["macro_nmae_pct", "macro_nrmse_pct", "pooled_mae_mw", "pooled_rmse_mw"],
        "italian_revision_refresh": {"not_before_utc": (stop + timedelta(days=40)).isoformat(),
                                      "request_keys": refresh},
    }
    if output.exists():
        existing = json.loads(output.read_bytes())
        if {key: value for key, value in existing.items() if key != "frozen_utc"} != policy:
            raise ValueError("Existing freeze differs from the requested configuration")
    else:
        save_json(output, {**policy, "frozen_utc": datetime.now(UTC).isoformat()})
    print(f"Frozen three primary models and {len(local_models)} local checkpoints using {len(reference):,} validation targets")
    print(f"Italian revision refresh opens {policy['italian_revision_refresh']['not_before_utc']}")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("local_run_id")
    parser.add_argument("primary_runs", nargs=3)
    parser.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.toml")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "final-freeze.json")
    args = parser.parse_args()
    freeze(ROOT, args.features, args.data_config, args.primary_runs, args.local_run_id, args.output)
