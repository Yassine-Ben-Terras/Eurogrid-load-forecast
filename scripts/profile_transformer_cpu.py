"""Measure the CPU cost of Transformer token grouping on a real training batch."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT, atomic_write
from edf.sequences import SequenceCohort
from edf.transformer import TransformerForecast


def benchmark(feature_path):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cohort = SequenceCohort(feature_path)
    zone = cohort.zones.index("DK2")
    eligible = cohort.positions["train"]
    zone_rows = eligible[cohort.zone_code[eligible] == zone]
    rows = np.concatenate((zone_rows[:8], zone_rows[200:576]))
    if len(rows) != 384:
        raise ValueError("The recorded real training replay requires 384 DK2 targets")
    history, mask, static, zones, labels = cohort.batch(rows, torch.device("cpu"))

    def step(model):
        model.zero_grad(set_to_none=True)
        output = model(history, mask, static, zones)
        torch.nn.functional.l1_loss(output, labels).backward()
        if not torch.isfinite(output).all():
            raise ValueError("A Transformer profile produced invalid output")

    configurations = []
    for token_hours, rate in ((1, .1), (4, 0)):
        torch.manual_seed(42)
        model = TransformerForecast(
            history.shape[-1], static.shape[-1], len(cohort.zones), cohort.context,
            24, 4, 2, 48, .1, token_hours=token_hours, attention_dropout=rate,
        )
        model.train()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            step(model)
        kernels = [entry.key for entry in profile.key_averages() if "scaled_dot" in entry.key]
        configurations.append((model, {
            "token_hours": token_hours, "attention_dropout": rate, "kernels": kernels, "seconds": [],
        }))
    for _ in range(6):
        for model, metadata in configurations:
            start = perf_counter()
            step(model)
            metadata["seconds"].append(perf_counter() - start)
    results = [entry for _, entry in configurations]
    for entry in results:
        entry["median_seconds"] = median(entry["seconds"])
    return {
        "measured_utc": datetime.now(UTC).isoformat(),
        "feature_id": cohort.manifest["feature_id"], "split": "train",
        "batch_rows": len(rows), "cpu_threads": torch.get_num_threads(), "torch": str(torch.__version__),
        "scope": "forward and backward only; no optimizer steps or validation predictions",
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "diagnostics" /
                        "transformer_cpu_attention" / "grouping_benchmark.json")
    args = parser.parse_args()
    result = benchmark(args.features)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    atomic_write(args.output, encoded.encode())
    print(encoded)
