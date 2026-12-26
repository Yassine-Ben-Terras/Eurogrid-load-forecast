"""Benchmark three selected models on their complete common validation cohort."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT
from edf.compare import KEYS, verified_prediction
from edf.lightgbm_baseline import development_data, save_json
from edf.sequences import SequenceCohort
from edf.train_neural import build_model, forecasts

THREADS = 2
REPEATS = 3


def fit_accounting(record):
    chosen = next(trial for trial in record["trials"] if trial["name"] == record["selected_trial"])
    if record["model"] == "LightGBM":
        return sum(trial["fit_seconds"] for trial in record["trials"]), chosen["fit_seconds"]
    total = sum(epoch["training_seconds"] for trial in record["trials"] for epoch in trial["epochs"])
    selected = sum(epoch["training_seconds"] for epoch in chosen["epochs"])
    return total, selected


def benchmark(root, features, run_ids):
    runs = [verified_prediction(root, run_id)[:2] for run_id in run_ids]
    if {record["model"] for record, _ in runs} != {"LightGBM", "GRU", "Transformer"}:
        raise ValueError("Supply one completed run for each primary model")
    manifest = json.loads((features / "manifest.json").read_bytes())
    key_columns = KEYS + ["issue_utc", "actual_mw"]
    reference = runs[0][1][key_columns]
    for record, frame in runs:
        if record["feature_id"] != manifest["feature_id"]:
            raise ValueError("Feature dataset differs from a selected run")
        pd.testing.assert_frame_equal(frame[key_columns], reference)

    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    cohort = SequenceCohort(features)
    valid = development_data(features, manifest, "validation").sort_values(KEYS)
    design_order = cohort.validation.sort_values(KEYS).index.to_numpy()
    cases = []
    for record, frame in runs:
        model_name = record["model"]
        checkpoints = root / "checkpoints" / record["run_id"]
        filename = "model.txt" if model_name == "LightGBM" else f"{record['selected_trial']}-best.pt"
        path = checkpoints / filename
        if sha256(path.read_bytes()).hexdigest() != record["model_sha256"]:
            raise ValueError(f"Checkpoint hash differs for {model_name}")
        if model_name == "LightGBM":
            design = valid[record["feature_columns"]].copy()
            design["zone"] = pd.Categorical(design["zone"], categories=record["zone_category_order"])
            model = lgb.Booster(model_file=str(path))
            infer = lambda booster=model, data=design: booster.predict(data, num_threads=THREADS)
            scale = valid["zone"].map(manifest["training_median_mw"]).to_numpy()
            order = slice(None)
            pd.testing.assert_frame_equal(valid[KEYS].reset_index(drop=True), reference[KEYS])
        else:
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            model = build_model(cohort, checkpoint["trial"], model_name)
            model.load_state_dict(checkpoint["model_state"])
            size = record["settings"]["training"]["batch_size"]
            infer = lambda network=model, batch_size=size: forecasts(network, cohort, device, batch_size)
            order = design_order
            scale = cohort.scales[cohort.zone_code[cohort.positions["validation"]]][order]
            pd.testing.assert_frame_equal(cohort.validation.iloc[order][KEYS].reset_index(drop=True), reference[KEYS])
        cases.append((record, frame["predicted_mw"].to_numpy(), infer, scale, order, []))

    for repetition in range(REPEATS):
        for record, expected, infer, scale, order, times in cases[repetition:] + cases[:repetition]:
            started = perf_counter()
            values = infer()
            times.append(perf_counter() - started)
            np.testing.assert_allclose(values[order] * scale, expected, rtol=1e-6, atol=1e-4)
            print(f"{record['model']} trial {repetition + 1}: {times[-1]:.3f}s", flush=True)

    rows = []
    for record, _, _, _, _, times in cases:
        total_fit, selected_fit = fit_accounting(record)
        rows.append({"model": record["model"], "run_id": record["run_id"], "search_fit_seconds": total_fit,
                     "selected_trial_fit_seconds": selected_fit, "median_inference_seconds": median(times),
                     "observations_per_second": len(reference) / median(times), "inference_seconds": times})
    version = sha256(json.dumps(sorted(run_ids)).encode()).hexdigest()[:16]
    output = root / "results" / "diagnostics" / f"validation-efficiency-{version}"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop(columns="inference_seconds").to_csv(output / "models.csv", index=False)
    save_json(output / "benchmark.json", {
        "experiment": "EXP-07", "feature_id": manifest["feature_id"], "split": "validation",
        "measured_utc": datetime.now(UTC).isoformat(), "platform": platform.platform(), "cpu_threads": THREADS,
        "observations": len(reference), "repeats": REPEATS, "checkpoint_load_excluded": True,
        "neural_batch_construction_included": True, "lightgbm_feature_matrix_preloaded": True,
        "fit_timer_scope": "LightGBM fit includes validation callbacks; neural training excludes validation",
        "peak_memory_measured": False, "results": rows,
    })
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("run_ids", nargs=3)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    benchmark(args.root, args.features, args.run_ids)
