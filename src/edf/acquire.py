"""Download immutable ENTSO-E and Open-Meteo source responses."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import sys
from threading import Lock
import time
import tomllib
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
ENDPOINTS = {
    "weather": "https://archive-api.open-meteo.com/v1/archive",
    "load": "https://web-api.tp.entsoe.eu/api",
}
UNITS = {
    "temperature_2m": "°C",
    "relative_humidity_2m": "%",
    "wind_speed_10m": "m/s",
    "shortwave_radiation": "W/m²",
}
LIMITS = {
    "weather": ((60, 540), (3600, 4500), (86400, 9000), (31 * 86400, 270000)),
    "load": ((60, 300),),
}
ACCEPTED = {"retrieved", "no_data"}


def utc(value):
    if not value:
        return None
    timestamp = datetime.fromisoformat(value)
    return timestamp.astimezone(UTC) if timestamp.tzinfo is not None else None


def at_midnight(day):
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


@dataclass(frozen=True)
class Query:
    source: str
    zone: str
    start: datetime
    stop: datetime
    params: dict

    @property
    def metadata(self):
        return {
            "source": self.source, "zone": self.zone, "start_utc": self.start.isoformat(),
            "end_exclusive_utc": self.stop.isoformat(), "endpoint": ENDPOINTS[self.source],
            "parameters": self.params,
        }

    @property
    def key(self):
        canonical = json.dumps(self.metadata, sort_keys=True).encode()
        return f"{self.start:%Y%m%dT%H%M}-{hashlib.sha256(canonical).hexdigest()[:16]}"

    @property
    def cost(self):
        return 1 if self.source == "load" else math.ceil((self.stop - self.start).days / 14)


def next_chunk(start, months):
    month_number = start.year * 12 + start.month - 1 + months
    return datetime(month_number // 12, month_number % 12 + 1, 1, tzinfo=UTC)


def inventory(config):
    study = config["study"]
    boundaries = [study[key] for key in ("start", "validation_start", "test_start", "end_exclusive")]
    if boundaries != sorted(set(boundaries)) or len(boundaries) != 4:
        raise ValueError("Study boundaries must be strictly increasing")
    with (ROOT / config["acquisition"]["zone_file"]).open(encoding="utf-8", newline="") as file:
        zones = list(csv.DictReader(file))
    if not study["expected_zone_min"] <= len(zones) <= study["expected_zone_max"]:
        raise ValueError("Candidate count outside specification")
    for field in ("zone", "eic"):
        if len({zone[field] for zone in zones}) != len(zones):
            raise ValueError(f"Duplicate {field}")
    for zone in zones:
        if not re.fullmatch(r"[A-Z0-9-]+", zone["zone"]) or not re.fullmatch(r"10Y[A-Z0-9-]{13}", zone["eic"]):
            raise ValueError("Invalid zone or EIC")
        ZoneInfo(zone["timezone"])
        if not (-90 <= float(zone["latitude"]) <= 90 and -180 <= float(zone["longitude"]) <= 180):
            raise ValueError("Invalid weather coordinates")
    return zones


def plan(config, source):
    study = config["study"]
    bounds = [at_midnight(study[key]) for key in ("start", "validation_start", "test_start", "end_exclusive")]
    settings = config["acquisition"]
    months = settings[f"{source}_chunk_months"]
    monthly_until = at_midnight(settings.get("load_monthly_until", study["start"]))
    if not 1 <= months <= 3 or monthly_until.day != 1:
        raise ValueError("Use one to three months per chunk and a month-start cutoff")
    queries = []
    for zone in inventory(config):
        active = utc(zone["candidate_from_utc"]) if zone["candidate_from_utc"] else bounds[0]
        inactive = utc(zone["candidate_until_utc"]) if zone["candidate_until_utc"] else bounds[-1]
        if active is None or inactive is None or active >= inactive:
            raise ValueError(f"Invalid candidate interval for {zone['zone']}")
        if source == "weather":
            active = at_midnight(active.date())
            if inactive != at_midnight(inactive.date()):
                inactive = at_midnight(inactive.date() + timedelta(days=1))
        for lower, upper in zip(bounds, bounds[1:]):
            start = max(active, lower)
            while start < min(inactive, upper):
                chunk_months = 1 if source == "load" and start < monthly_until else months
                stop = min(next_chunk(start, chunk_months), inactive, upper)
                if start.day != 1:
                    stop = min(stop, next_chunk(start, 1))
                if source == "weather":
                    params = {
                        "latitude": zone["latitude"], "longitude": zone["longitude"],
                        "start_date": start.date().isoformat(),
                        "end_date": (stop.date() - timedelta(days=1)).isoformat(),
                        "models": "era5", "timezone": "GMT", "hourly": ",".join(UNITS),
                        "temperature_unit": "celsius", "wind_speed_unit": "ms",
                        "cell_selection": "land",
                    }
                else:
                    params = {
                        "documentType": "A65", "processType": "A16",
                        "outBiddingZone_Domain": zone["eic"],
                        "periodStart": start.strftime("%Y%m%d%H%M"),
                        "periodEnd": stop.strftime("%Y%m%d%H%M"),
                    }
                queries.append(Query(source, zone["zone"], start, stop, params))
                start = stop
    return sorted(queries, key=lambda q: (q.start, q.zone))


def weather_schema(body, query):
    doc = json.loads(body)
    if doc["utc_offset_seconds"] != 0:
        raise ValueError("Expected UTC weather timestamps")
    rows = doc["hourly"]
    times = rows["time"]
    if not times:
        raise ValueError("Empty weather time axis")
    expected = int((query.stop - query.start).total_seconds() // 3600)
    positions = []
    for value in times:
        stamp = datetime.strptime(value, "%Y-%m-%dT%H:%M").replace(tzinfo=UTC)
        offset = stamp - query.start
        if offset.total_seconds() % 3600 or not 0 <= offset.total_seconds() < expected * 3600:
            raise ValueError("Weather timestamp outside hourly grid")
        positions.append(stamp)
    if any(left >= right for left, right in zip(positions, positions[1:])):
        raise ValueError("Unordered or duplicate weather timestamps")
    missing = {}
    for variable, unit in UNITS.items():
        values = rows[variable]
        if doc["hourly_units"][variable] != unit or len(values) != len(times):
            raise ValueError("Weather unit or array length mismatch")
        if any(value is not None and (type(value) not in (int, float) or not math.isfinite(value)) for value in values):
            raise ValueError("Non-numeric weather value")
        missing[variable] = expected - len(times) + values.count(None)
    return "retrieved", {
        "expected_timestamps": expected, "returned_timestamps": len(times),
        "missing_or_null_by_variable": missing, "units": UNITS, "model": "era5",
        "archive_issue_timestamps": None, "grid_latitude": doc["latitude"],
        "grid_longitude": doc["longitude"], "grid_elevation_m": doc.get("elevation"),
    }


def load_schema(body, query):
    root = ElementTree.fromstring(body)
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    if root.tag == "Acknowledgement_MarketDocument":
        reasons = root.findall("Reason")
        if len(reasons) == 1 and reasons[0].findtext("code") == "999":
            reason = (reasons[0].findtext("text") or "").strip().lower().rstrip(".")
            if reason.startswith(("no matching data found", "no data could be found")):
                return "no_data", {"provider_reason_code": "999", "series": 0}
        raise ValueError("Unhandled ENTSO-E acknowledgement")
    series = root.findall("TimeSeries")
    if root.tag != "GL_MarketDocument" or root.findtext("type") != "A65" or not series:
        raise ValueError("Unexpected ENTSO-E load document")
    process = root.findtext("process.processType")
    if process not in (None, "A16"):
        raise ValueError("Unexpected ENTSO-E process type")
    resolutions = set()
    points = 0
    for item in series:
        domain = item.findtext("outBiddingZone_Domain.mRID")
        if domain != query.params["outBiddingZone_Domain"]:
            raise ValueError("Source returned the wrong load zone")
        if item.findtext("quantity_Measure_Unit.name") != "MAW":
            raise ValueError("Unexpected ENTSO-E unit")
        periods = item.findall("Period")
        if not periods:
            raise ValueError("Load series lacks periods")
        for period in periods:
            start = utc(period.findtext("timeInterval/start") or "")
            stop = utc(period.findtext("timeInterval/end") or "")
            resolution = period.findtext("resolution")
            if start is None or stop is None or stop <= start or not resolution:
                raise ValueError("Invalid native load period")
            resolutions.add(resolution)
            points += len(period.findall("Point"))
    return "retrieved", {
        "series": len(series), "native_points": points, "native_resolutions": sorted(resolutions),
        "unit": "MW", "document_created_utc": root.findtext("createdDateTime"),
        "revision_number": root.findtext("revisionNumber"),
    }


def event(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        if file.tell() > 0:
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":
                # A terminated worker may leave an incomplete final event.
                file.seek(0)
                file.truncate(file.read().rfind(b"\n") + 1)
        file.write((json.dumps(record, sort_keys=True) + "\n").encode("utf-8"))


def events(path):
    if path.is_file():
        for line in path.read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                yield json.loads(line)


@contextmanager
def source_lock(path):
    """Use an OS lock that is released even when a process dies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        if os.name == "nt":
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class RateBudget:
    def __init__(self, path, source):
        self.path = path
        self.limits = LIMITS[source]
        self.requests = deque()
        self.lock = Lock()
        self.blocked_until = 0
        cutoff = time.time() - max(window for window, _ in self.limits)
        for row in events(path):
            if row["unix_time"] > cutoff:
                self.requests.append((row["unix_time"], row["cost"]))

    def consume(self, cost):
        while True:
            with self.lock:
                delay = self.reserve(cost)
            if delay <= 0:
                return
            if delay > 10:
                print(f"Provider request budget refresh in {delay:.0f} seconds", flush=True)
            time.sleep(min(delay, 60))

    def reserve(self, cost):
        now = time.time()
        cutoff = now - max(window for window, _ in self.limits)
        while self.requests and self.requests[0][0] <= cutoff:
            self.requests.popleft()
        delay = max(0, self.blocked_until - now)
        for window, capacity in self.limits:
            active = [(stamp, weight) for stamp, weight in self.requests if stamp > now - window]
            used = sum(weight for _, weight in active)
            for stamp, weight in active:
                if used + cost <= capacity:
                    break
                delay = max(delay, stamp + window - now + 0.05)
                used -= weight
        if delay <= 0:
            event(self.path, {"unix_time": now, "cost": cost})
            self.requests.append((now, cost))
        return delay


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def retry_delay(value, attempt):
    if value:
        try:
            return max(1, float(value))
        except ValueError:
            try:
                return max(1, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    return min(60, 2 ** attempt)


def token_from_environment():
    token = os.environ.get("ENTSOE_API_TOKEN", "").strip()
    if not token and (ROOT / ".env").is_file():
        for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
            name, delimiter, value = line.partition("=")
            if delimiter and name.strip() == "ENTSOE_API_TOKEN":
                token = value.strip().strip("\"'")
                break
    return token


def atomic_write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_bytes(body)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def fetch(query, token, timeout, attempts, budget, event_path):
    params = dict(query.params)
    if query.source == "load":
        params["securityToken"] = token
    req = Request(ENDPOINTS[query.source] + "?" + urlencode(params),
                  headers={"User-Agent": "EuropeanDemandForecastResearch/0.1", "Accept-Encoding": "identity"})
    opener = build_opener(NoRedirect())
    schema = weather_schema if query.source == "weather" else load_schema
    for attempt in range(1, attempts + 1):
        budget.consume(query.cost)
        try:
            try:
                response = opener.open(req, timeout=timeout)
            except HTTPError as error:
                response = error
            with response:
                code, body = response.status, response.read()
                retry_after = response.headers.get("Retry-After")
        except (URLError, OSError, HTTPException) as error:
            code, body, retry_after = None, b"", None
            reason = getattr(error, "reason", error)
            observed = type(reason).__name__
        received = datetime.now(UTC).isoformat()
        summary = {}
        if code is not None:
            status = f"http_{code}"
            if code == 200 or (query.source == "load" and code == 400):
                try:
                    status, summary = schema(body, query)
                except (ValueError, KeyError, TypeError, ElementTree.ParseError):
                    status = "invalid_schema" if code == 200 else status
        else:
            status = f"transport_{observed}"
        record = {**query.metadata, **summary, "key": query.key, "attempt": attempt,
                  "status": status, "http_status": code, "retrieved_utc": received}
        with budget.lock:
            event(event_path, record)
            if code == 429:
                budget.blocked_until = max(budget.blocked_until, time.time() + retry_delay(retry_after, attempt))
        retryable = code is None or code in (408, 425, 429) or 500 <= code <= 599
        if not retryable or attempt == attempts:
            return record, body
        time.sleep(retry_delay(retry_after, attempt))
    raise AssertionError("At least one attempt is required")


def snapshot_path(data_root, query):
    return data_root / "manifests" / "requests" / query.source / query.zone / (query.key + ".json")


def snapshot(data_root, query, check_hash=False):
    path = snapshot_path(data_root, query)
    if not path.exists():
        return None
    item = json.loads(path.read_bytes())
    if any(item.get(key) != value for key, value in query.metadata.items()):
        raise ValueError(f"Metadata mismatch in {path}")
    raw = data_root / item["raw_file"]
    if not raw.is_file() or (check_hash and hashlib.sha256(raw.read_bytes()).hexdigest() != item["sha256"]):
        raise ValueError(f"Missing or corrupt raw payload for {query.zone} {query.key}")
    return item


def collect_one(query, token, settings, budget, event_path, data_root):
    record, body = fetch(query, token, settings["timeout_seconds"], settings["max_attempts"],
                         budget, event_path)
    if record["status"] in ACCEPTED:
        extension = "json" if query.source == "weather" else "xml"
        digest = hashlib.sha256(body).hexdigest()
        raw = Path("raw") / query.source / query.zone / f"{query.key}-{digest}.{extension}"
        if not (data_root / raw).exists():
            atomic_write(data_root / raw, body)
        record.update(raw_file=raw.as_posix(), sha256=digest, bytes=len(body))
        atomic_write(snapshot_path(data_root, query), json.dumps(record, sort_keys=True).encode())
    print(f"{query.source} {query.zone} {query.start.isoformat()} {record['status']}", flush=True)
    return record


def collect(config, source, data_root, limit=None):
    settings = config["acquisition"]
    token = token_from_environment() if source == "load" else ""
    if source == "load" and not token:
        print("ENTSOE_API_TOKEN is missing. Configure it in the environment or local .env.", file=sys.stderr)
        return 2
    queries = plan(config, source)
    failures = downloaded = 0
    workers = settings.get("load_workers", 1) if source == "load" else 1
    if not 1 <= workers <= 16 or settings["max_attempts"] < 1:
        raise ValueError("Invalid acquisition worker or retry count")
    manifests = data_root / "manifests"
    with source_lock(manifests / f"{source}.lock"):
        budget = RateBudget(manifests / f"{source}_budget.jsonl", source)
        uncached = iter(query for query in queries if not snapshot(data_root, query, check_hash=True))
        stop = False
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = set()
            while True:
                while not stop and len(pending) < workers and (
                    limit is None or downloaded + len(pending) < limit
                ):
                    query = next(uncached, None)
                    if query is None:
                        break
                    pending.add(executor.submit(
                        collect_one, query, token, settings, budget,
                        manifests / f"{source}_attempts.jsonl", data_root,
                    ))
                if not pending:
                    break
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    record = future.result()
                    downloaded += 1
                    failures += record["status"] not in ACCEPTED
                    if record["http_status"] in (401, 403, 429) or (
                        downloaded >= 3 and failures == downloaded and record["http_status"] is None
                    ):
                        stop = True
    print(f"{source}: {downloaded} new requests processed, {failures} failed, {len(queries)} planned", flush=True)
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "collect"))
    parser.add_argument("source", choices=tuple(ENDPOINTS))
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.toml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--limit", type=int, help="Smoke test only. Omit for the full inventory.")
    parser.add_argument("--workers", type=int, help="Override concurrent load requests, from 1 to 16.")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.workers is not None:
        if args.action != "collect" or args.source != "load" or not 1 <= args.workers <= 16:
            parser.error("--workers requires 'collect load' and a value from 1 to 16")
        config["acquisition"]["load_workers"] = args.workers
    if args.action == "plan":
        queries = plan(config, args.source)
        print(json.dumps({"source": args.source, "zones": len({q.zone for q in queries}),
                          "requests": len(queries), "estimated_request_credits": sum(q.cost for q in queries),
                          "start_utc": min(q.start for q in queries).isoformat(),
                          "end_exclusive_utc": max(q.stop for q in queries).isoformat()}, indent=2))
        return 0
    return collect(config, args.source, args.data_root or ROOT / config["acquisition"]["data_root"], args.limit)


if __name__ == "__main__":
    sys.exit(main())
