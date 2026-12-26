"""Export shareable coverage counts and provenance without measurements."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.acquire import ROOT, atomic_write

QUALITY = ("valid", "missing_load", "incomplete_hour", "nonpositive_load", "outside_evidenced_zone_bounds")


def export(audit_path, hourly_path, features_path, output):
    audit = json.loads(audit_path.read_bytes())
    hourly = json.loads(hourly_path.read_bytes())
    features = json.loads(features_path.read_bytes())
    if (not audit["sha256_verified"] or not audit["acquisition_gate_ready_for_review"]
            or audit["source_manifest_sha256"] != hourly["source_manifests"]
            or features["prepared_id"] != hourly["dataset_id"]):
        raise ValueError("Coverage, prepared data and development features must describe the same verified snapshot")
    coverage = []
    for entry in hourly["files"]:
        quality = {field: entry["load_quality"].get(field, 0) for field in QUALITY}
        if sum(quality.values()) != entry["rows"]:
            raise ValueError(f"Hour classifications do not reconcile for {entry['zone']} {entry['split']}")
        coverage.append({"split": entry["split"], "zone": entry["zone"], "candidate_zone_hours": entry["rows"],
                         **quality})

    summary = {}
    for split in ("train", "validation", "test"):
        rows = [row for row in coverage if row["split"] == split]
        summary[split] = {"candidate_zone_hours": sum(row["candidate_zone_hours"] for row in rows),
                          "zones_with_valid_targets": sum(row["valid"] > 0 for row in rows),
                          **{field: sum(row[field] for row in rows) for field in QUALITY}}
        expected = hourly["totals_by_split"][split]
        if (summary[split]["candidate_zone_hours"] != expected["rows"]
                or any(summary[split][field] != expected.get(field, 0) for field in QUALITY)
                or (split in features["target_counts"] and summary[split]["valid"] != features["target_counts"][split])):
            raise ValueError(f"Aggregate coverage does not reconcile for {split}")

    output.mkdir(parents=True, exist_ok=True)
    with (output / "by_zone_and_split.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "zone", "candidate_zone_hours", *QUALITY],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(coverage)
    record = {
        "acquisition_audit_utc": audit["generated_utc"], "candidate_zones": audit["candidate_zones"],
        "hourly_dataset_id": hourly["dataset_id"], "development_feature_id": features["feature_id"],
        "source_manifest_sha256": audit["source_manifest_sha256"], "by_split": summary,
        "test_status": "mechanical coverage of the original snapshot; no holdout scoring",
        "requests": {source: {field: counts.get(field, 0) for field in
                              ("planned_requests", "retrieved_requests", "no_data_requests")}
                     for source, counts in audit["totals_by_source"].items()},
    }
    atomic_write(output / "summary.json", (json.dumps(record, indent=2, sort_keys=True) + "\n").encode())
    print(f"Exported coverage for {len(coverage)} zone and split pairs to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hourly", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("--audit", type=Path, default=ROOT / "data" / "manifests" / "coverage.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "coverage")
    args = parser.parse_args()
    export(args.audit, args.hourly / "manifest.json", args.features / "manifest.json", args.output)
