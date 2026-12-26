"""Prepare a separately audited source vintage after the Italian revision window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import (ROOT, RateBudget, atomic_write, collect_one, plan, snapshot, snapshot_path, source_lock,
                         token_from_environment)
from edf.coverage import report
from edf.lightgbm_baseline import save_json
from freeze_holdout import checksum


def refresh(freeze_path, data_root, destination, plan_only):
    freeze = json.loads(freeze_path.read_bytes())
    config_entry = freeze["data_config"]
    config_path = ROOT / config_entry["file"]
    if checksum(config_path) != config_entry["sha256"]:
        raise ValueError("Source configuration differs from the frozen choice")
    zone_entry = freeze["zone_inventory"]
    if checksum(ROOT / zone_entry["file"]) != zone_entry["sha256"]:
        raise ValueError("The zone inventory differs from the frozen choice")
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    policy = freeze["italian_revision_refresh"]
    earliest = datetime.fromisoformat(policy["not_before_utc"])
    test_start = datetime.fromisoformat(freeze["test_start_utc"])
    test_stop = datetime.fromisoformat(freeze["test_end_exclusive_utc"])
    queries = [query for source in ("load", "weather") for query in plan(config, source)]
    refreshed = [query for query in queries if query.key in policy["request_keys"]]
    if not refreshed or len(refreshed) != len(policy["request_keys"]) or any(
        query.source != "load" or not query.zone.startswith("IT-") or query.start < test_start
        or query.stop != test_stop for query in refreshed
    ):
        raise ValueError("The refresh plan contains windows outside the frozen Italian holdout scope")
    if plan_only:
        print(f"Earliest refresh: {earliest.isoformat()}")
        for query in refreshed:
            print(query.zone, query.start.isoformat(), query.stop.isoformat())
        return 0
    if datetime.now(UTC) < earliest:
        print(f"Italian revision window is open until {earliest.isoformat()}. No source files accessed.")
        return 2
    if destination.resolve() == data_root.resolve():
        raise ValueError("Use a separate destination for the refreshed vintage")
    token = token_from_environment()
    if not token:
        raise ValueError("Configure ENTSOE_API_TOKEN locally before refreshing the holdout")

    refreshed_keys = {query.key for query in refreshed}
    manifests = destination / "manifests"
    with source_lock(manifests / "holdout.lock"):
        budget = RateBudget(manifests / "load_budget.jsonl", "load")
        pending = [query for query in refreshed if snapshot(destination, query, check_hash=True) is None]
        if pending:
            settings = config["acquisition"]
            with ThreadPoolExecutor(max_workers=min(4, len(pending))) as executor:
                futures = [executor.submit(collect_one, query, token, settings, budget,
                                           manifests / "load_attempts.jsonl", destination) for query in pending]
                for future in futures:
                    future.result()
        updates = []
        for query in queries:
            old = snapshot(data_root, query, check_hash=True)
            if old is None:
                raise ValueError(f"Missing original request {query.key}")
            if query.key in refreshed_keys:
                new = snapshot(destination, query, check_hash=True)
                if new is None or datetime.fromisoformat(new["retrieved_utc"]) < earliest:
                    raise ValueError(f"Missing post-window Italian snapshot for {query.zone}")
                if old["status"] == "retrieved" and new["status"] == "no_data":
                    raise ValueError(f"Refresh returned no data despite prior observations for {query.zone}")
                updates.append({"key": query.key, "zone": query.zone, "original_sha256": old["sha256"],
                                "refreshed_sha256": new["sha256"], "retrieved_utc": new["retrieved_utc"]})
                continue
            raw = destination / old["raw_file"]
            if not raw.exists():
                atomic_write(raw, (data_root / old["raw_file"]).read_bytes())
            marker = snapshot_path(destination, query)
            if not marker.exists():
                save_json(marker, old)
            if snapshot(destination, query, check_hash=True) != old:
                raise ValueError(f"Unchanged request differs from the original snapshot: {query.key}")
        audit = report(config, destination, True)
        if not audit["acquisition_gate_ready_for_review"]:
            raise ValueError("Refreshed acquisition inventory did not pass its hash and coverage audit")
        save_json(manifests / "coverage.json", audit)
        save_json(manifests / "holdout-refresh.json", {"freeze_sha256": checksum(freeze_path),
                                                      "source_manifest_sha256": audit["source_manifest_sha256"],
                                                      "refreshes": updates})
    print(f"Refreshed and audited {len(updates)} Italian requests under {destination}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, default=ROOT / "experiments" / "final-freeze.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--destination", type=Path, default=ROOT / "data" / "interim" / "holdout-vintage")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    sys.exit(refresh(args.freeze, args.data_root, args.destination, args.plan))
