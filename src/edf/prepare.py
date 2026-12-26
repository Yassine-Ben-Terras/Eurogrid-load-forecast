"""Create versioned hourly load and weather Parquet files from audited sources."""
import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib

import numpy as np
import pandas as pd

from .acquire import ROOT, UNITS, at_midnight, atomic_write, inventory, plan, snapshot
from .native import native_blocks

PREPARATION_VERSION = 2
FULL_HOUR = (1 << 60) - 1
ITALY_BOUNDARY_UTC = pd.Timestamp("2020-12-31T23:00:00Z")
ITALY_AFFECTED = {"IT-CNOR", "IT-CSUD", "IT-SUD"}


def source_body(data_root, item):
    body = (data_root / item["raw_file"]).read_bytes()
    if sha256(body).hexdigest() != item["sha256"]:
        raise ValueError(f"Source checksum mismatch for {item['zone']} {item['key']}")
    return body


def hourly_load(query, body):
    """Aggregate source blocks by duration and reject hours without valid full coverage."""
    hours = (query.stop - query.start) // timedelta(hours=1)
    covered = [0] * hours
    weighted = [0.0] * hours
    conflicts = set()
    invalid = set()
    duplicates = 0
    if body is not None:
        seen = set()
        for block in native_blocks(body, query.start):
            key = (block.start_minute, block.stop_minute, block.quantity_mw)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            lower = max(0, block.start_minute)
            upper = min(hours * 60, block.stop_minute)
            value = block.quantity_mw
            if upper <= lower:
                continue
            for hour in range(lower // 60, (upper - 1) // 60 + 1):
                base = hour * 60
                first = max(base, lower) - base
                stop = min(base + 60, upper) - base
                length = stop - first
                if value is None:
                    continue
                if value <= 0:
                    invalid.add(hour)
                    continue
                bitmask = ((1 << length) - 1) << first
                if covered[hour] & bitmask:
                    conflicts.add(hour)
                covered[hour] |= bitmask
                weighted[hour] += length * value

    values = np.full(hours, np.nan, dtype=np.float64)
    status = []
    for hour, mask in enumerate(covered):
        if hour in conflicts:
            status.append("conflicting_intervals")
        elif hour in invalid:
            status.append("nonpositive_load")
        elif mask == FULL_HOUR:
            values[hour] = weighted[hour] / 60
            status.append("valid")
        elif mask:
            status.append("incomplete_hour")
        else:
            status.append("missing_load")
    times = pd.date_range(query.start, query.stop, freq="h", inclusive="left", name="timestamp_utc")
    return pd.DataFrame(
        {"demand_mw": values, "load_quality": status,
         "load_covered_minutes": [mask.bit_count() for mask in covered]}, index=times,
    ), duplicates


def hourly_weather(body):
    payload = json.loads(body)["hourly"]
    times = pd.DatetimeIndex(pd.to_datetime(payload["time"], utc=True), name="timestamp_utc")
    weather = pd.DataFrame({f"era5_{name}": payload[name] for name in UNITS}, index=times)
    impossible = {
        "era5_temperature_2m": weather["era5_temperature_2m"] < -273.15,
        "era5_relative_humidity_2m": ~weather["era5_relative_humidity_2m"].between(0, 100),
        "era5_wind_speed_10m": weather["era5_wind_speed_10m"] < 0,
        "era5_shortwave_radiation": weather["era5_shortwave_radiation"] < 0,
    }
    invalid = {}
    for key, mask in impossible.items():
        invalid[key] = weather.index[mask & weather[key].notna()]
        weather.loc[invalid[key], key] = np.nan
    return weather, invalid


def quarantine_load_bounds(frame, bounds):
    rejected = pd.Series(False, index=frame.index)
    if bounds is not None:
        rejected = frame["demand_mw"].notna() & ~frame["demand_mw"].between(
            bounds["minimum"], bounds["maximum"],
        )
    quarantine = frame.loc[rejected, ["zone", "demand_mw"]].rename(columns={"demand_mw": "reported_mw"})
    quarantine["reason"] = "outside_evidenced_zone_bounds"
    frame.loc[rejected, "load_quality"] = "outside_evidenced_zone_bounds"
    frame.loc[rejected, "demand_mw"] = np.nan
    return quarantine


def read_source_inventory(config, data_root):
    audit = json.loads((data_root / "manifests" / "coverage.json").read_bytes())
    if audit.get("sha256_verified") is not True or audit.get("acquisition_gate_ready_for_review") is not True:
        raise ValueError("Run the complete hash-verified acquisition audit before preparing data")
    confirmed = defaultdict(list)
    for source in ("load", "weather"):
        items = {}
        for query in plan(config, source):
            item = snapshot(data_root, query)
            if item is None:
                raise ValueError(f"Missing audited source item for {query.zone} {query.key}")
            confirmed[source, query.zone].append((query, item))
            items[query.key] = item["sha256"]
        version = sha256()
        for key, digest in sorted(items.items()):
            version.update(f"{key}:{digest}\n".encode("ascii"))
        if version.hexdigest() != audit["source_manifest_sha256"][source]:
            raise ValueError(f"{source} inventory has changed since the verified acquisition audit")
    return confirmed, audit


def prepare(config_path, data_root=None, output_root=None):
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    data_root = data_root or ROOT / config["acquisition"]["data_root"]
    output_root = output_root or data_root / "processed"
    sources, audit = read_source_inventory(config, data_root)
    zone_csv = (ROOT / config["acquisition"]["zone_file"]).read_bytes()
    zones = inventory(config)
    bounds = config.get("load_quality", {}).get("bounds_mw", {})
    if not set(bounds).issubset({zone["zone"] for zone in zones}) or any(
        not 0 < rule["minimum"] < rule["maximum"] < float("inf") or not rule.get("evidence")
        for rule in bounds.values()
    ):
        raise ValueError("Invalid source-evidenced load bounds")
    version_spec = {
        "preparation_version": PREPARATION_VERSION,
        "source_manifests": audit["source_manifest_sha256"],
        "config_sha256": sha256(config_bytes).hexdigest(),
        "zone_table_sha256": sha256(zone_csv).hexdigest(),
    }
    version = sha256(json.dumps(version_spec, sort_keys=True).encode("utf-8")).hexdigest()
    output = output_root / f"hourly-{version[:16]}"
    if output.exists():
        validate_prepared(output, version)
        print(output, flush=True)
        return output

    study = config["study"]
    validation = at_midnight(study["validation_start"])
    test = at_midnight(study["test_start"])
    ranges = {
        "train": (at_midnight(study["start"]), validation),
        "validation": (validation, test),
        "test": (test, at_midnight(study["end_exclusive"])),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    totals = defaultdict(Counter)
    files = []
    quarantine_files = []
    with TemporaryDirectory(prefix=".hourly-", dir=output_root) as temporary:
        staging = Path(temporary) / "dataset"
        for zone_info in zones:
            zone = zone_info["zone"]
            demand_pieces = []
            duplicates = 0
            for query, item in sources["load", zone]:
                body = source_body(data_root, item)
                piece, repeated = hourly_load(query, body if item["status"] == "retrieved" else None)
                demand_pieces.append(piece)
                duplicates += repeated
            demand = pd.concat(demand_pieces, verify_integrity=True)
            if not demand.index.equals(pd.date_range(demand.index[0], demand.index[-1], freq="h")):
                raise ValueError(f"Non-contiguous candidate timeline for {zone}")
            weather_pieces = []
            invalid_weather = defaultdict(list)
            for _, item in sources["weather", zone]:
                piece, invalid = hourly_weather(source_body(data_root, item))
                weather_pieces.append(piece)
                for name, index in invalid.items():
                    invalid_weather[name].extend(index)
            weather = pd.concat(weather_pieces, verify_integrity=True)
            joined = demand.join(weather, how="left", validate="one_to_one")
            joined["zone"] = zone
            joined["timezone"] = zone_info["timezone"]
            joined["zone_regime"] = 0
            if zone in ITALY_AFFECTED:
                joined.loc[joined.index >= ITALY_BOUNDARY_UTC, "zone_regime"] = 1
            rejected = quarantine_load_bounds(joined, bounds.get(zone))

            for split, (lower, upper) in ranges.items():
                frame = joined.loc[(joined.index >= lower) & (joined.index < upper)].copy()
                output_file = Path(split) / f"{zone}.parquet"
                path = staging / output_file
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.reset_index().to_parquet(path, index=False, compression="zstd")
                quality = Counter(frame["load_quality"])
                if int(frame["demand_mw"].notna().sum()) != quality["valid"]:
                    raise ValueError("Load quality flags do not reconcile with demand values")
                dropped = rejected.loc[(rejected.index >= lower) & (rejected.index < upper)]
                if len(dropped) != quality["outside_evidenced_zone_bounds"]:
                    raise ValueError("Quarantine records do not match the load quality counts")
                if not dropped.empty:
                    relative = Path("quarantine") / split / f"{zone}.parquet"
                    excluded = staging / relative
                    excluded.parent.mkdir(parents=True, exist_ok=True)
                    dropped.reset_index().to_parquet(excluded, index=False, compression="zstd")
                    quarantine_files.append({
                        "zone": zone, "split": split, "rows": len(dropped),
                        "file": relative.as_posix(), "sha256": sha256(excluded.read_bytes()).hexdigest(),
                    })
                weather_missing = {name: int(frame[name].isna().sum()) for name in weather}
                weather_invalid = {
                    name: sum(lower <= time < upper and time in frame.index for time in invalid_weather[name])
                    for name in weather
                }
                totals[split].update(quality)
                totals[split]["rows"] += len(frame)
                files.append({
                    "zone": zone, "split": split, "file": output_file.as_posix(),
                    "sha256": sha256(path.read_bytes()).hexdigest(), "rows": len(frame),
                    "load_quality": quality, "weather_missing": weather_missing,
                    "weather_invalid": weather_invalid,
                    "exact_duplicate_load_blocks_in_zone": duplicates,
                })
            print(f"{zone}: {len(joined)} candidate hours harmonized", flush=True)
        manifest = {
            **version_spec, "dataset_id": version, "created_utc": datetime.now(UTC).isoformat(),
            "load_interpretation": "interval-start UTC, complete 60-minute duration-weighted average in MW",
            "era5_role": "retrospective descriptive archive; separate point-in-time eligibility required",
            "totals_by_split": totals, "files": files, "load_bounds_mw": bounds,
            "quarantine_files": quarantine_files,
        }
        expected = audit["totals_by_source"]["load"]["planned_zone_hours"]
        if sum(row["rows"] for row in totals.values()) != expected:
            raise ValueError("Prepared rows do not reconcile with the audited candidate grid")
        atomic_write(staging / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
        validate_prepared(staging, version)
        os.rename(staging, output)
    print(json.dumps(totals, indent=2), flush=True)
    print(output, flush=True)
    return output


def validate_prepared(path, version):
    manifest = json.loads((path / "manifest.json").read_bytes())
    if manifest["dataset_id"] != version:
        raise ValueError("Prepared version does not match the requested sources")
    for row in [*manifest["files"], *manifest.get("quarantine_files", [])]:
        parquet = path / row["file"]
        if sha256(parquet.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Prepared Parquet checksum mismatch: {parquet}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.toml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    prepare(args.config, args.data_root, args.output_root)
