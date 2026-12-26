"""Decode the ENTSO-E load interval structure without transforming values."""
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
import math
import re
from xml.etree import ElementTree

from .acquire import utc


@dataclass(frozen=True)
class LoadBlock:
    start_minute: int
    stop_minute: int
    resolution_minutes: int
    curve: str
    quantity_mw: float | None


def native_blocks(body, request_start):
    root = ElementTree.fromstring(body)
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    for series in root.findall("TimeSeries"):
        curve = series.findtext("curveType") or "A01"
        if curve not in ("A01", "A03"):
            raise ValueError(f"Unsupported load curve {curve}")
        for period in series.findall("Period"):
            start = utc(period.findtext("timeInterval/start") or "")
            stop = utc(period.findtext("timeInterval/end") or "")
            if start is None or stop is None or start >= stop:
                raise ValueError("Invalid load period bounds")
            resolution = period.findtext("resolution") or ""
            match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?", resolution)
            if match is None:
                raise ValueError(f"Unsupported load resolution {resolution}")
            step = int(match[1] or 0) * 60 + int(match[2] or 0)
            seconds = int((stop - start).total_seconds())
            offset_seconds = int((start - request_start).total_seconds())
            if step <= 0 or seconds % (step * 60) or offset_seconds % 60:
                raise ValueError("Load grid cannot be reconciled with period bounds")
            first_minute = offset_seconds // 60
            n_steps = seconds // (step * 60)
            points = []
            for point in period.findall("Point"):
                position = int(point.findtext("position") or "")
                if not 1 <= position <= n_steps:
                    raise ValueError("Load position outside the provider's period")
                try:
                    value = float(point.findtext("quantity") or "")
                except ValueError:
                    value = math.nan
                points.append((position, value if math.isfinite(value) else None))
            points.sort(key=lambda point: point[0])
            if curve == "A03" and any(a[0] == b[0] for a, b in zip(points, points[1:])):
                raise ValueError("Duplicate A03 block start requires source review")
            for index, (position, value) in enumerate(points):
                next_position = points[index + 1][0] if index + 1 < len(points) else n_steps + 1
                end_position = position + 1 if curve == "A01" else next_position
                yield LoadBlock(first_minute + (position - 1) * step,
                                first_minute + (end_position - 1) * step, step, curve, value)


def native_coverage(body, request_start, request_stop):
    """Count numeric source coverage and overlaps without publishing load values."""
    total_minutes = (request_stop - request_start) // timedelta(minutes=1)
    full_mask = (1 << 60) - 1
    coverage = [0] * (total_minutes // 60)
    overlap = set()
    metrics = Counter()
    for block in native_blocks(body, request_start):
        metrics[f"native_blocks_{block.curve}"] += 1
        clipped_start = max(0, block.start_minute)
        clipped_stop = min(total_minutes, block.stop_minute)
        if clipped_stop <= clipped_start:
            metrics["blocks_outside_request"] += 1
            continue
        minutes = clipped_stop - clipped_start
        if block.quantity_mw is None:
            metrics["missing_quantity_block_minutes"] += minutes
            continue
        metrics["numeric_block_minutes_before_overlap_resolution"] += minutes
        for hour in range(clipped_start // 60, (clipped_stop - 1) // 60 + 1):
            base = hour * 60
            start = max(0, clipped_start - base)
            stop = min(60, clipped_stop - base)
            mask = ((1 << (stop - start)) - 1) << start
            if coverage[hour] & mask:
                overlap.add(hour)
            coverage[hour] |= mask
    metrics["load_hours_with_full_numeric_coverage"] = coverage.count(full_mask)
    metrics["load_hours_without_numeric_coverage"] = coverage.count(0)
    metrics["load_hours_with_partial_numeric_coverage"] = (
        len(coverage) - metrics["load_hours_with_full_numeric_coverage"] - metrics["load_hours_without_numeric_coverage"]
    )
    metrics["load_hours_with_overlapping_numeric_blocks"] = len(overlap)
    return metrics
