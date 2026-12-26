"""Verify the full-cohort training record and replay a selected neural checkpoint."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT
from edf.compare import KEYS, verified_prediction
from edf.sequences import SequenceCohort
from edf.train_neural import build_model, forecasts


def verify(features, root, run_id):
    record, persisted, _, summary = verified_prediction(root, run_id)
    if record["model"] not in {"GRU", "Transformer"}:
        raise ValueError("A completed GRU or Transformer run is required")
    cohort = SequenceCohort(features)
    counts = cohort.manifest["target_counts"]
    if record["feature_id"] != cohort.manifest["feature_id"] or record["sample_counts"] != counts:
        raise ValueError("Run and cohort metadata differ")
    settings = record["settings"]
    trials = {trial["name"]: trial for trial in settings["trials"]}
    checkpoints = root / "checkpoints" / run_id
    best_results = []
    for result in record["trials"]:
        name = result["name"]
        epochs = result["epochs"]
        if result["status"] != "complete" or not epochs or any(
            epoch["training_rows"] != counts["train"] or epoch["validation_rows"] != counts["validation"]
            for epoch in epochs
        ):
            raise ValueError(f"Incomplete cohort coverage in trial {name}")
        best = min(epochs, key=lambda epoch: epoch["validation_macro_nmae_pct"])
        path = checkpoints / f"{name}-best.pt"
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != result["checkpoint_sha256"] or best["epoch"] != result["best_epoch"]:
            raise ValueError(f"Checkpoint or selected epoch differs in trial {name}")
        best_results.append((best["validation_macro_nmae_pct"], name, best["epoch"], path, digest))
    if {entry[1] for entry in best_results} != set(trials) or len(best_results) != len(trials):
        raise ValueError("Configured and completed trials differ")
    _, name, epoch, path, digest = min(best_results, key=lambda result: result[0])
    if (name, epoch, digest) != (record["selected_trial"], record["selected_epoch"], record["model_sha256"]):
        raise ValueError("Selected model disagrees with the complete validation trace")

    training = settings["training"]
    device = torch.device(record["device"])
    torch.set_num_threads(training["cpu_threads"])
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["epoch"] != epoch or checkpoint["trial"] != trials[name]:
        raise ValueError("Checkpoint settings disagree with the recorded selection")
    model = build_model(cohort, trials[name], record["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    estimates = forecasts(model, cohort, device, training["batch_size"])
    replay = cohort.validation.copy()
    codes = cohort.zone_code[cohort.positions["validation"]]
    replay["predicted_mw"] = estimates * cohort.scales[codes]
    replay = replay.sort_values(KEYS).reset_index(drop=True)
    keys = KEYS + ["issue_utc", "actual_mw"]
    pd.testing.assert_frame_equal(replay[keys], persisted[keys])
    np.testing.assert_allclose(replay["predicted_mw"], persisted["predicted_mw"], rtol=1e-6, atol=1e-4)
    print(f"{run_id}: reproduced {len(replay):,} validation forecasts and verified all trial checkpoints")
    print(f"Selected {name}, epoch {epoch}, macro nMAE {summary['macro_nmae_pct']:.6f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    verify(args.features, args.root, args.run_id)
