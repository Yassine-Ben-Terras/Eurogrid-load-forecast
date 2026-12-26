"""Build issue-time-aligned feature tables for training and validation."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import tomllib

import numpy as np
import pandas as pd

from .acquire import ROOT, atomic_write

FEATURE_VERSION = 1
DEVELOPMENT_SPLITS = ("train", "validation")
SPLIT_BOUNDARY = pd.Timestamp("2025-01-01T00:00:00Z")
TEST_BOUNDARY = pd.Timestamp("2026-01-01T00:00:00Z")
CALENDAR_FEATURES = (
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month_sin", "month_cos", "weekend",
)


def availability_delay(zone, policy):
    if zone in policy["no_reported_revision_zones"]:
        return policy["no_reported_revision_hours"]
    if zone.startswith("IT-"):
        return policy["italy_final_revision_hours"]
    return policy["unknown_revision_hours"]


def predictor_names(config):
    history = config["history"]
    lag_names = tuple(f"load_cutoff_minus_{offset}h" for offset in history["offsets_from_cutoff"])
    window_names = tuple(
        f"load_{operation}_{hours}h"
        for hours in history["rolling_hours"]
        for operation in ("mean", "std", "min", "max", "count")
    )
    return ("zone", "zone_regime", "release_delay_hours", *CALENDAR_FEATURES,
            *lag_names, "load_weekly_anchor", *window_names)


def calendar(index, timezone):
    local = index.tz_convert(timezone)
    keys = ((local.hour.to_numpy(), 24, "hour"),
            (local.dayofweek.to_numpy(), 7, "weekday"),
            (local.month.to_numpy() - 1, 12, "month"))
    values = {}
    for ordinal, period, name in keys:
        phase = ordinal * (2 * np.pi / period)
        values[f"{name}_sin"] = np.sin(phase).astype("float32")
        values[f"{name}_cos"] = np.cos(phase).astype("float32")
    values["weekend"] = (local.dayofweek >= 5).astype("int8")
    return pd.DataFrame(values, index=index)


def assert_issue_contract(frame, history):
    hour = pd.Timedelta(hours=1)
    issue = pd.DatetimeIndex(frame["issue_utc"])
    cutoff = pd.DatetimeIndex(frame["load_cutoff_utc"])
    if not (frame.index - issue == hour).all():
        raise ValueError("Incorrect forecast horizon")
    availability = cutoff + hour + pd.to_timedelta(frame["release_delay_hours"].to_numpy(), unit="h")
    if not (availability <= issue).all():
        raise ValueError("Load cutoff violates the issue-time availability contract")
    cutoff_index = frame["history_end_index"].to_numpy()
    present = cutoff_index >= 0
    positions = np.flatnonzero(present)
    if not (cutoff_index[present] < positions).all():
        raise ValueError("History index is at or after the target")
    if not frame.index[cutoff_index[present]].equals(cutoff[present]):
        raise ValueError("History index does not resolve to the declared cutoff")
    regime = frame["zone_regime"].to_numpy()
    if not (regime[cutoff_index[present]] == regime[present]).all():
        raise ValueError("History crosses a geographic zone regime")
    no_history = ~present
    lag_names = [f"load_cutoff_minus_{lag}h" for lag in history["offsets_from_cutoff"]]
    if frame.loc[no_history, [*lag_names, "load_weekly_anchor"]].notna().any().any():
        raise ValueError("Out-of-regime history produced a load feature")


def build_zone(frame, zone, timezone, scale_mw, config):
    history = config["history"]
    if not frame.index.is_unique or not frame.index.equals(pd.date_range(frame.index[0], frame.index[-1], freq="h")):
        raise ValueError(f"Unordered or noncontiguous time grid for {zone}")
    if not np.isfinite(scale_mw) or scale_mw <= 0:
        raise ValueError(f"Invalid training scale for {zone}")
    delay_hours = availability_delay(zone, config["availability"])
    # Past interval starts a full hour before its end. Forecast is issued one hour before target start.
    shift = 2 + delay_hours
    demand = frame["demand_mw"].astype("float64")
    target = demand / scale_mw
    base = calendar(frame.index, timezone)
    base["zone"] = zone
    base["zone_regime"] = frame["zone_regime"].astype("int8")
    base["target_mw"] = demand
    base["target_scaled"] = target.astype("float32")
    base["issue_utc"] = frame.index - pd.Timedelta(hours=1)
    base["load_cutoff_utc"] = frame.index - pd.Timedelta(hours=shift)
    base["release_delay_hours"] = np.int16(delay_hours)
    base["row_index"] = np.arange(len(frame), dtype=np.int32)

    pieces = []
    for _, regime in base.groupby("zone_regime", sort=False):
        work = regime.copy()
        normalized = regime["target_scaled"]
        local_position = np.arange(len(regime), dtype=np.int32)
        work["history_end_index"] = np.where(
            local_position >= shift, regime["row_index"].to_numpy() - shift, -1,
        ).astype("int32")
        work["history_available_hours"] = np.clip(
            local_position - shift + 1, 0, history["context_hours"],
        ).astype("int16")
        recent = normalized.shift(shift)
        for offset in history["offsets_from_cutoff"]:
            work[f"load_cutoff_minus_{offset}h"] = recent.shift(offset)
        work["load_weekly_anchor"] = recent.shift(history["weekly_anchor_hours"])
        for hours in history["rolling_hours"]:
            rolling = recent.rolling(hours, min_periods=1)
            for operation in ("mean", "std", "min", "max", "count"):
                work[f"load_{operation}_{hours}h"] = getattr(rolling, operation)().astype("float32")
        pieces.append(work)
    result = pd.concat(pieces).sort_index()
    assert_issue_contract(result, history)
    return result


def verify_feature_config(config):
    history = config["history"]
    policy = config["availability"]
    context = history["context_hours"]
    offsets = history["offsets_from_cutoff"]
    windows = history["rolling_hours"]
    if not 1 <= context <= 168 or not 1 <= history["weekly_anchor_hours"] <= 168:
        raise ValueError("History settings outside supported size")
    if not offsets or sorted(set(offsets)) != offsets or not offsets[0] == 0 or max(offsets) >= context:
        raise ValueError("Lag offsets must be unique, ordered and inside the common context")
    if not windows or sorted(set(windows)) != windows or not 1 <= min(windows) <= max(windows) <= context:
        raise ValueError("Rolling statistics must stay inside the common context")
    for name in ("no_reported_revision_hours", "italy_final_revision_hours", "unknown_revision_hours"):
        if not 1 <= policy[name] <= 32767:
            raise ValueError("Availability delay outside supported range")


def read_split(dataset, entry):
    if entry["split"] not in DEVELOPMENT_SPLITS:
        raise ValueError("Development feature build accepts training and validation only")
    path = (dataset / entry["file"]).resolve()
    if path.parent != (dataset / entry["split"]).resolve():
        raise ValueError("Prepared split path and metadata differ")
    if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Prepared Parquet checksum mismatch for {entry['zone']}")
    frame = pd.read_parquet(path, columns=["timestamp_utc", "zone", "timezone", "zone_regime", "demand_mw"])
    if len(frame) != entry["rows"] or not frame["zone"].eq(entry["zone"]).all():
        raise ValueError("Prepared file contains mismatched rows or zone")
    frame.index = pd.DatetimeIndex(frame.pop("timestamp_utc")).tz_convert("UTC")
    if len(frame) and (
        (entry["split"] == "train" and frame.index.max() >= SPLIT_BOUNDARY)
        or (entry["split"] == "validation" and (
            frame.index.min() < SPLIT_BOUNDARY or frame.index.max() >= TEST_BOUNDARY
        ))
    ):
        raise ValueError("Prepared development split has invalid timestamps")
    return frame


def verify_features(path, version):
    manifest = json.loads((path / "manifest.json").read_bytes())
    if manifest["feature_id"] != version:
        raise ValueError("Existing features do not match the requested data and policy")
    for row in manifest["files"]:
        if sha256((path / row["file"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Feature checksum mismatch for {row['zone']} {row['split']}")


def generate(dataset, config_path, output_root):
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    verify_feature_config(config)
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    version_spec = {
        "feature_version": FEATURE_VERSION, "prepared_id": manifest["dataset_id"],
        "policy_sha256": sha256(config_bytes).hexdigest(),
    }
    version = sha256(json.dumps(version_spec, sort_keys=True).encode()).hexdigest()
    output = output_root / f"features-{version[:16]}"
    if output.exists():
        verify_features(output, version)
        print(output, flush=True)
        return output

    files = {(row["zone"], row["split"]): row
             for row in manifest["files"] if row["split"] in DEVELOPMENT_SPLITS}
    zones = sorted({zone for zone, _ in files})
    counts = dict.fromkeys(DEVELOPMENT_SPLITS, 0)
    scales = {}
    artifact_rows = []
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".features-", dir=output_root) as temporary:
        staging = Path(temporary) / "dataset"
        for zone in zones:
            split_data = {split: read_split(dataset, files[zone, split]) for split in DEVELOPMENT_SPLITS}
            train = split_data["train"]
            scale = float(train["demand_mw"].median())
            scales[zone] = scale
            timezone = train["timezone"].iat[0]
            combined = pd.concat(split_data.values(), verify_integrity=True)
            features = build_zone(combined, zone, timezone, scale, config)
            for split, frame in split_data.items():
                table = features.loc[frame.index]
                valid = int(table["target_mw"].notna().sum())
                if valid != files[zone, split]["load_quality"].get("valid", 0):
                    raise ValueError("Feature eligibility does not reconcile with valid prepared targets")
                counts[split] += valid
                relative = Path(split) / f"{zone}.parquet"
                file = staging / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                table.reset_index(names="target_time_utc").to_parquet(file, index=False, compression="zstd")
                artifact_rows.append({
                    "zone": zone, "split": split, "file": relative.as_posix(),
                    "sha256": sha256(file.read_bytes()).hexdigest(),
                    "grid_rows": len(table), "eligible_targets": valid,
                    "eligible_with_load_at_cutoff": int(
                        (table["target_mw"].notna() & table["load_cutoff_minus_0h"].notna()).sum()
                    ),
                })
            print(f"{zone}: development features built with {availability_delay(zone, config['availability'])}h delay",
                  flush=True)
        for split, observed in counts.items():
            if observed != manifest["totals_by_split"][split]["valid"]:
                raise ValueError(f"Incomplete eligible sample utilization for {split}")
        feature_manifest = {
            **version_spec, "feature_id": version,
            "created_utc": datetime.now(UTC).isoformat(),
            "files": artifact_rows, "target_counts": counts,
            "feature_columns": predictor_names(config),
            "training_median_mw": scales, "availability_and_history": config,
            "history_series": "zone grid indexed by row_index; history_end_index resolves eligible past context",
            "weather_inputs": "withheld pending release provenance",
        }
        atomic_write(staging / "manifest.json", (json.dumps(feature_manifest, indent=2, sort_keys=True) + "\n").encode())
        verify_features(staging, version)
        os.rename(staging, output)
    print(json.dumps(counts, indent=2))
    print(output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "features.toml")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    generate(args.dataset, args.config, args.output_root)
