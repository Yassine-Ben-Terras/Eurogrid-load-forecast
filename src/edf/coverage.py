"""Reconcile planned requests with provider responses without exposing target values."""
import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import tomllib

from .acquire import ROOT, UNITS, at_midnight, atomic_write, events, inventory, plan, snapshot
from .native import native_coverage


def attempts_by_key(path):
    records = defaultdict(Counter)
    for row in events(path):
        records[row["key"]][row["status"]] += 1
    return records


def report(config, data_root, verify_hashes):
    study = config["study"]
    validation_start = at_midnight(study["validation_start"])
    test_start = at_midnight(study["test_start"])
    grouped = defaultdict(Counter)
    rows = []
    unresolved = []
    structural_issues = []
    manifest_versions = {}
    for source in ("weather", "load"):
        queries = plan(config, source)
        committed = {query.key: snapshot(data_root, query, check_hash=verify_hashes) for query in queries}
        digest = sha256()
        for key, item in sorted(committed.items()):
            disposition = item["sha256"] if item is not None else "unresolved"
            digest.update(f"{key}:{disposition}\n".encode("ascii"))
        manifest_versions[source] = digest.hexdigest()
        attempts = attempts_by_key(data_root / "manifests" / f"{source}_attempts.jsonl")
        for query in queries:
            split = "test" if query.start >= test_start else "validation" if query.start >= validation_start else "train"
            cohort = grouped[source, query.zone, split]
            hours = int((query.stop - query.start).total_seconds() // 3600)
            cohort.update(planned_requests=1, planned_zone_hours=hours)
            status_counts = attempts.get(query.key, Counter())
            cohort["http_attempts"] += status_counts.total()
            cohort["failed_attempts"] += sum(
                count for status, count in status_counts.items() if status not in {"retrieved", "no_data"}
            )
            item = committed[query.key]
            if item is None:
                disposition = "failed_or_interrupted" if status_counts else "not_attempted"
                cohort[disposition] += 1
                cohort["unresolved_zone_hours"] += hours
                unresolved.append({
                    **query.metadata, "key": query.key, "status": disposition,
                    "attempt_statuses": dict(status_counts),
                })
                continue
            cohort[f"{item['status']}_requests"] += 1
            cohort["bytes"] += item["bytes"]
            if source == "weather":
                cohort["weather_returned_timestamps"] += item["returned_timestamps"]
                cohort["weather_missing_timestamps_in_responses"] += hours - item["returned_timestamps"]
                for variable in UNITS:
                    cohort[f"missing_or_null_{variable}_in_responses"] += item["missing_or_null_by_variable"][variable]
            else:
                cohort["load_raw_points"] += item.get("native_points", 0)
                cohort["load_series"] += item["series"]
                if item["status"] == "no_data":
                    cohort["load_hours_without_numeric_coverage"] += hours
                else:
                    try:
                        cohort.update(native_coverage(
                            (data_root / item["raw_file"]).read_bytes(), query.start, query.stop,
                        ))
                    except ValueError as error:
                        cohort["native_load_structure_review_requests"] += 1
                        structural_issues.append({
                            **query.metadata, "key": query.key, "reason": str(error),
                        })
                for resolution in item.get("native_resolutions", ()):
                    cohort[f"requests_with_{resolution}"] += 1

    totals = defaultdict(Counter)
    for (source, zone, split), counts in sorted(grouped.items()):
        totals[source].update(counts)
        rows.append({"source": source, "zone": zone, "split": split, **counts})
    load_retrieved = totals["load"]["retrieved_requests"]
    weather_retrieved = totals["weather"]["retrieved_requests"]
    return {
        "generated_utc": datetime.now(UTC).isoformat(), "candidate_zones": len(inventory(config)),
        "sha256_verified": verify_hashes,
        "source_manifest_sha256": manifest_versions,
        "stage": "acquisition inventory only",
        "all_requests_have_disposition": not unresolved,
        "acquisition_gate_ready_for_review": not unresolved and not structural_issues
        and bool(load_retrieved and weather_retrieved),
        "totals_by_source": totals, "by_zone_and_split": rows, "unresolved": unresolved,
        "native_load_structure_review": structural_issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.toml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    data_root = args.data_root or ROOT / config["acquisition"]["data_root"]
    summary = report(config, data_root, args.verify_hashes)
    output = args.output or data_root / "manifests" / "coverage.json"
    atomic_write(output, (json.dumps(summary, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps({
        key: summary[key] for key in (
            "generated_utc", "candidate_zones", "sha256_verified", "acquisition_gate_ready_for_review",
            "totals_by_source",
        )
    }, indent=2))
    print(output)
    return int(args.require_complete and not summary["acquisition_gate_ready_for_review"])
