"""Describe audited training observations and produce reproducible figures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .acquire import ROOT, UNITS

LAGS = (1, 2, 3, 6, 12, 24, 48, 72, 168)
WEATHER = tuple(f"era5_{name}" for name in UNITS)
COLOR = "#195b87"


def training_files(dataset):
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    rows = sorted((row for row in manifest["files"] if row["split"] == "train"), key=lambda row: row["zone"])
    if not rows:
        raise ValueError("No training Parquet files in the preparation manifest")
    for row in rows:
        path = (dataset / row["file"]).resolve()
        if path.parent != (dataset / "train").resolve():
            raise ValueError("Exploratory analysis accepts only training Parquet paths")
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Training Parquet checksum mismatch for {row['zone']}")
        frame = pd.read_parquet(path)
        utc = pd.DatetimeIndex(frame.pop("timestamp_utc")).tz_convert("UTC")
        if len(utc) != row["rows"] or len(utc) == 0 or (
            utc.min() < pd.Timestamp("2019-01-01T00:00:00Z")
            or utc.max() >= pd.Timestamp("2025-01-01T00:00:00Z")
        ):
            raise ValueError(f"Unexpected training coverage for {row['zone']}")
        if not utc.equals(pd.date_range(utc[0], utc[-1], freq="h")):
            raise ValueError(f"Unordered or discontinuous training grid for {row['zone']}")
        frame.index = utc
        yield row["zone"], frame


def summarize_zone(zone, frame):
    load = frame["demand_mw"]
    local = frame.index.tz_convert(frame["timezone"].iat[0])
    year_month = frame.index.tz_localize(None).to_period("M")
    median = load.median()
    if not np.isfinite(median) or median <= 0:
        raise ValueError(f"Training load median unavailable or nonpositive for {zone}")
    normalized = load / median
    threshold = load.quantile(0.99)
    extreme = load.ge(threshold) & load.notna()
    quantiles = load.quantile([0.01, 0.25, 0.75, 0.99])
    demand = {
        "zone": zone, "candidate_hours": len(load), "valid_hours": int(load.count()),
        "missing_or_excluded_hours": int(load.isna().sum()), "min_mw": load.min(),
        "p01_mw": quantiles.loc[0.01], "p25_mw": quantiles.loc[0.25], "median_mw": median,
        "mean_mw": load.mean(), "std_mw": load.std(), "p75_mw": quantiles.loc[0.75],
        "p99_mw": threshold, "max_mw": load.max(), "peak_hours_at_or_above_p99": int(extreme.sum()),
    }
    profiles = {
        "hour": normalized.groupby(local.hour).mean(),
        "weekday": normalized.groupby(local.dayofweek).mean(),
        "month": normalized.groupby(local.month).mean(),
        "peak_hour_share": extreme.groupby(local.hour).sum() / extreme.sum(),
    }
    monthly = load.groupby(year_month).agg(["size", "count", "mean", "median"])
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"))
    monthly["coverage_pct"] = 100 * monthly["count"] / monthly["size"]
    monthly["mean_over_training_median"] = monthly["mean"] / median
    monthly["year_over_year_mean_pct"] = 100 * monthly["mean"].pct_change(periods=12, fill_method=None)
    monthly["zone"] = zone
    monthly.index.name = "utc_month"

    regime = frame["zone_regime"]
    serial = []
    for lag in LAGS:
        latest = load.where(regime.eq(regime.shift(lag)))
        earlier = load.shift(lag)
        pairs = latest.notna() & earlier.notna()
        serial.append({
            "zone": zone, "lag_hours": lag, "paired_hours": int(pairs.sum()),
            "correlation": latest.corr(earlier),
        })

    de_seasonalized_load = load - load.groupby([local.month, local.hour]).transform("mean")
    weather = []
    for variable in WEATHER:
        values = frame[variable]
        paired = values.notna() & load.notna()
        residual = values - values.groupby([local.month, local.hour]).transform("mean")
        weather.append({
            "zone": zone, "variable": variable, "paired_hours": int(paired.sum()),
            "missing_weather_hours": int(values.isna().sum()),
            "pearson_r": load.corr(values),
            "pearson_r_after_hour_and_month_demeaning": de_seasonalized_load.corr(residual),
        })
    return demand, profiles, monthly.reset_index(), serial, weather, normalized.dropna().to_numpy()


def plot_profiles(profiles, details, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for axis, field, title, xlabel in zip(
        axes.flat, ("hour", "weekday", "month", "peak_hour_share"),
        ("Daily profile", "Weekly profile", "Annual profile", "Timing of peak demand"),
        ("Local hour", "Local weekday", "Local month", "Local hour"),
    ):
        table = pd.DataFrame(profiles[field]).sort_index()
        factor = 100 if field == "peak_hour_share" else 1
        axis.plot(table.index, factor * table.median(axis=1), color=COLOR, linewidth=2)
        axis.fill_between(table.index, factor * table.quantile(0.25, axis=1),
                          factor * table.quantile(0.75, axis=1), color=COLOR, alpha=0.19)
        axis.set(title=title, xlabel=xlabel,
                 ylabel="Share of zone peak hours (%)" if factor == 100 else "Load / zone training median")
        if field == "weekday":
            axis.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        axis.grid(axis="y", alpha=0.2)
    ratios = details["ratios"]
    axis = axes[1, 1]
    edges = (np.geomspace(ratios.min(), ratios.max(), 64)
             if ratios.min() < ratios.max() else 10)
    if isinstance(edges, np.ndarray):
        edges[0], edges[-1] = ratios.min(), ratios.max()
    axis.hist(ratios, bins=edges, color=COLOR)
    axis.set(xscale="log", title="Distribution of training load",
             xlabel="Load / zone training median (log scale)", ylabel="Observed zone-hours")
    axis.grid(axis="y", alpha=0.2)
    axis = axes[1, 2]
    serial = details["serial"].pivot(index="lag_hours", columns="zone", values="correlation")
    axis.plot(range(len(serial)), serial.median(axis=1), color=COLOR, marker="o")
    axis.fill_between(range(len(serial)), serial.quantile(0.25, axis=1), serial.quantile(0.75, axis=1),
                      color=COLOR, alpha=0.19)
    axis.set_xticks(range(len(serial)), serial.index)
    axis.set(title="Load autocorrelation", xlabel="Lag (hours)", ylabel="Pearson r")
    axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Training demand patterns, 2019–2024", fontsize=16)
    fig.savefig(output / "training_patterns.png", dpi=180)
    plt.close(fig)


def plot_zone_months(monthly, output):
    matrix = monthly.pivot(index="zone", columns="utc_month", values="mean_over_training_median")
    fig, axis = plt.subplots(figsize=(12, 9), layout="constrained")
    heat = axis.imshow(matrix.to_numpy(dtype=float), aspect="auto", interpolation="nearest", cmap="RdBu_r")
    fig.colorbar(heat, ax=axis, label="Monthly mean load / zone training median")
    ticks = [i for i, period in enumerate(matrix.columns) if period.month == 1]
    axis.set_xticks(ticks, [str(matrix.columns[i].year) for i in ticks])
    axis.set_yticks(range(len(matrix.index)), matrix.index, fontsize=8)
    axis.set(title="Monthly demand by bidding zone, training period", xlabel="UTC month")
    fig.savefig(output / "training_zone_months.png", dpi=180)
    plt.close(fig)


def plot_weather(weather, output):
    columns = ["era5_temperature_2m", "era5_relative_humidity_2m",
               "era5_wind_speed_10m", "era5_shortwave_radiation"]
    panels = [("pearson_r", "Observed hourly association"),
              ("pearson_r_after_hour_and_month_demeaning", "After local hour and month adjustment")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 9), layout="constrained")
    for axis, (metric, title) in zip(axes, panels):
        matrix = weather.pivot(index="zone", columns="variable", values=metric).reindex(columns=columns)
        heat = axis.imshow(matrix.to_numpy(dtype=float), aspect="auto", interpolation="nearest",
                           cmap="RdBu_r", vmin=-1, vmax=1)
        axis.set_xticks(range(len(columns)), ["Temp.", "Humidity", "Wind", "Radiation"], rotation=35, ha="right")
        axis.set_yticks(range(len(matrix.index)), matrix.index, fontsize=8)
        axis.set_title(title)
    fig.colorbar(heat, ax=axes, label="Pearson r")
    fig.suptitle("ERA5 and electricity demand, training period")
    fig.savefig(output / "training_weather_associations.png", dpi=180)
    plt.close(fig)


def explore(dataset, output):
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    rows, months, serial, weather, ratios = [], [], [], [], []
    profiles = {key: {} for key in ("hour", "weekday", "month", "peak_hour_share")}
    for zone, frame in training_files(dataset):
        demand, shape, monthly, lag_rows, association, normalized = summarize_zone(zone, frame)
        rows.append(demand)
        months.append(monthly)
        serial.extend(lag_rows)
        weather.extend(association)
        ratios.append(normalized)
        for field, values in shape.items():
            profiles[field][zone] = values
        print(f"{zone}: {demand['valid_hours']} valid training hours explored", flush=True)

    summary = pd.DataFrame(rows)
    monthly = pd.concat(months, ignore_index=True)
    serial = pd.DataFrame(serial)
    weather = pd.DataFrame(weather)
    figures = ("training_patterns.png", "training_zone_months.png", "training_weather_associations.png")
    tables = {
        "zone_demand": summary, "zone_month_demand": monthly,
        "load_autocorrelation": serial, "weather_associations": weather,
    }
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    for name, zones in profiles.items():
        pd.DataFrame(zones).rename_axis(name).to_csv(output / f"profile_{name}.csv")
    plot_profiles(profiles, {"ratios": np.concatenate(ratios), "serial": serial}, output)
    plot_zone_months(monthly, output)
    plot_weather(weather, output)
    stats = {
        "dataset_id": manifest["dataset_id"], "split": "train",
        "zones": int(len(summary)), "valid_training_hours": int(summary["valid_hours"].sum()),
        "candidate_training_hours": int(summary["candidate_hours"].sum()), "figures": figures,
    }
    (output / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    explore(args.dataset, args.output or ROOT / "results" / "eda" / args.dataset.name)
