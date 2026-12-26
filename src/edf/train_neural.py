"""Train a PyTorch forecasting model on the complete development cohorts."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .acquire import ROOT, atomic_write
from .evaluate import forecast_metrics
from .gru import GRUForecast
from .sequences import SequenceCohort
from .transformer import TransformerForecast

MODELS = {
    "GRU": ("gru", "EXP-02"),
    "Transformer": ("transformer", "EXP-03"),
}


def write_record(path, record):
    atomic_write(path, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode())


def write_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_model(cohort, trial, architecture):
    dimensions = 2 + cohort.calendar.shape[1], cohort.static.shape[1], len(cohort.zones)
    if architecture == "GRU":
        return GRUForecast(*dimensions, trial["hidden_size"], trial["layers"], trial["dropout"])
    return TransformerForecast(
        *dimensions, cohort.context, trial["width"], trial["heads"], trial["layers"],
        trial["feedforward_size"], trial["dropout"],
        token_hours=trial.get("token_hours", 1), attention_dropout=trial.get("attention_dropout"),
    )


def train_epoch(model, cohort, optimizer, device, training, seed, epoch):
    model.train()
    criterion = nn.L1Loss()
    total_loss = 0.0
    count = 0
    rng = np.random.default_rng(seed + epoch)
    for step, positions in enumerate(cohort.batches("train", training["batch_size"], rng), start=1):
        sequence, mask, static, zones, labels = cohort.batch(positions, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(sequence, mask, static, zones)
        loss = criterion(output, labels)
        if not torch.isfinite(loss):
            raise ValueError("Neural model produced a non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.item() * len(positions)
        count += len(positions)
        if step % 500 == 0:
            print(f"Epoch {epoch} | {count:,} full-cohort targets processed", flush=True)
    if count != cohort.manifest["target_counts"]["train"]:
        raise ValueError("An epoch omitted eligible samples")
    return total_loss / count, count


@torch.inference_mode()
def forecasts(model, cohort, device, size):
    model.eval()
    split = cohort.evaluation_split
    output = np.empty(cohort.manifest["target_counts"][split], dtype=np.float32)
    cursor = 0
    for positions in cohort.batches(split, size):
        history, mask, static, zones, _ = cohort.batch(positions, device)
        prediction = model(history, mask, static, zones).cpu().numpy()
        if prediction.shape != (len(positions),) or not np.isfinite(prediction).all():
            raise ValueError("Invalid neural evaluation output")
        output[cursor:cursor + len(positions)] = prediction
        cursor += len(positions)
    if cursor != len(output):
        raise ValueError("Evaluation forecast count differs from eligible rows")
    return output


def validation_score(cohort, predicted):
    indices = cohort.positions["validation"]
    codes = cohort.zone_code[indices]
    actual = cohort.load[indices]
    sums = np.bincount(codes, weights=actual, minlength=len(cohort.zones))
    absolute = np.bincount(codes, weights=np.abs(actual.astype(float) - predicted), minlength=len(cohort.zones))
    observed = sums > 0
    return float(100 * (absolute[observed] / sums[observed]).mean())


def fit_trial(cohort, trial, training, device, output, status_path, state):
    seed = training["seed"]
    torch.manual_seed(seed)
    model = build_model(cohort, trial, state["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial["learning_rate"],
                                  weight_decay=training["weight_decay"])
    best_checkpoint = output / f"{trial['name']}-best.pt"
    last_checkpoint = output / f"{trial['name']}-last.pt"
    tracking = {"name": trial["name"], "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "epochs": [], "status": "running"}
    state["trials"].append(tracking)
    best_score = float("inf")
    best_epoch = 0
    for epoch in range(1, trial["max_epochs"] + 1):
        print(f"{trial['name']} | starting epoch {epoch} on {device}", flush=True)
        started = perf_counter()
        loss, count = train_epoch(model, cohort, optimizer, device, training, seed, epoch)
        fit_time = perf_counter() - started
        started = perf_counter()
        predicted = forecasts(model, cohort, device, training["batch_size"])
        duration = perf_counter() - started
        score = validation_score(cohort, predicted)
        row = {"epoch": epoch, "training_rows": count, "validation_rows": len(predicted),
               "training_mae_scaled": loss, "validation_macro_nmae_pct": score,
               "training_seconds": fit_time, "validation_seconds": duration}
        tracking["epochs"].append(row)
        checkpoint = {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "trial": trial, "epoch": epoch, "validation_macro_nmae_pct": score}
        write_checkpoint(last_checkpoint, checkpoint)
        if score < best_score:
            best_score, best_epoch = score, epoch
            write_checkpoint(best_checkpoint, checkpoint)
            tracking.update(best_epoch=best_epoch, best_validation_macro_nmae_pct=best_score)
        write_record(status_path, state)
        print(json.dumps({"trial": trial["name"], **row}), flush=True)
        if epoch - best_epoch >= training["patience"]:
            break
    tracking["status"] = "complete"
    tracking["checkpoint_sha256"] = sha256(best_checkpoint.read_bytes()).hexdigest()
    write_record(status_path, state)
    return best_checkpoint, best_score


def train(features, config_path, root, architecture):
    model_slug, experiment_id = MODELS[architecture]
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    training = config["training"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(training["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if training["device"] == "auto" else training["device"])
    run_id = model_slug + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    experiment = root / "experiments" / run_id
    checkpoints = root / "checkpoints" / run_id
    experiment.mkdir(parents=True, exist_ok=False)
    checkpoints.mkdir(parents=True, exist_ok=False)
    status = experiment / "run.json"
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    state = {
        "run_id": run_id, "experiment": experiment_id, "model": architecture, "status": "running",
        "commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "configuration_sha256": sha256(config_bytes).hexdigest(),
        "trainer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "settings": config, "device": str(device), "platform": platform.platform(), "torch": str(torch.__version__),
        "trials": [],
    }
    write_record(status, state)
    try:
        return run_development(features, config, root, checkpoints, status, device, state)
    except BaseException as error:
        state.update(status="failed", failure_type=type(error).__name__)
        write_record(status, state)
        raise


def run_development(features, config, root, checkpoints, status, device, state):
    training = config["training"]
    cohort = SequenceCohort(features)
    state.update(feature_id=cohort.manifest["feature_id"], prepared_id=cohort.manifest["prepared_id"],
                 sample_counts=cohort.manifest["target_counts"], zone_category_order=cohort.zones)
    write_record(status, state)
    print(json.dumps({"sample_counts": state["sample_counts"], "device": str(device)}), flush=True)

    candidates = []
    for trial in config["trials"]:
        path, score = fit_trial(cohort, trial, training, device, checkpoints, status, state)
        candidates.append((score, path, trial))
    best_score, checkpoint, selection = min(candidates, key=lambda candidate: candidate[0])
    selected = torch.load(checkpoint, map_location=device, weights_only=True)
    model = build_model(cohort, selection, state["model"]).to(device)
    model.load_state_dict(selected["model_state"])
    started = perf_counter()
    scaled = forecasts(model, cohort, device, training["batch_size"])
    inference_seconds = perf_counter() - started
    predictions = cohort.validation.copy()
    codes = cohort.zone_code[cohort.positions["validation"]]
    predictions["predicted_mw"] = scaled * cohort.scales[codes]
    predictions["model"] = state["model"]
    predictions["run_id"] = state["run_id"]
    predictions["split"] = "validation"
    by_zone, summary = forecast_metrics(predictions)
    if not np.isclose(best_score, summary["macro_nmae_pct"], atol=1e-5):
        raise ValueError("Reloaded neural scores differ from the selected validation result")
    prediction_path = root / "results" / "predictions" / (state["run_id"] + ".parquet")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(prediction_path, index=False, compression="zstd")
    metrics = root / "results" / "metrics" / state["run_id"]
    metrics.mkdir(parents=True, exist_ok=True)
    by_zone.to_csv(metrics / "validation_by_zone.csv", index=False)
    write_record(metrics / "validation_summary.json", summary)

    figures = root / "results" / "figures" / state["run_id"]
    figures.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for trial in state["trials"]:
        axis.plot([epoch["epoch"] for epoch in trial["epochs"]],
                  [epoch["validation_macro_nmae_pct"] for epoch in trial["epochs"]],
                  marker="o", label=trial["name"])
    axis.set(title=f"{state['model']} validation learning curves", xlabel="Epoch", ylabel="Macro nMAE (%)")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    fig.savefig(figures / "validation_learning_curves.png", dpi=180)
    plt.close(fig)

    state.update(status="complete", selected_trial=selection["name"], selected_epoch=selected["epoch"],
                 validation_inference_seconds=inference_seconds, validation_metrics=summary,
                 model_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                 prediction_sha256=sha256(prediction_path.read_bytes()).hexdigest())
    write_record(status, state)
    print(json.dumps({"run_id": state["run_id"], "selected_trial": selection["name"], **summary}, indent=2))
    return state


def main(architecture):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / f"{MODELS[architecture][0]}.toml")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    train(args.features, args.config, args.output_root, architecture)
