# Data acquisition audit

## Verified snapshot at 12:12 UTC, December 26, 2026

Counts below are from `scripts/audit_acquisition.py --verify-hashes --require-complete`. The local machine-readable manifest at `data/manifests/coverage.json` includes per-zone and per-split counts and exact unresolved request keys. Later audits update the manifest as retrieval continues.

| Measure | ENTSO-E load | Open-Meteo ERA5 |
| --- | ---: | ---: |
| Candidate zones | 40 | 40 |
| Planned requests | 1,429 | 1,273 |
| Committed data responses | 441 | 643 |
| Committed provider no-data responses | 12 | 0 |
| Remaining requests without a committed disposition | 976 | 630 |
| Planned UTC zone-hours | 2,757,817 | 2,757,840 |
| Raw XML points or returned weather timestamps | 923,455 | 1,406,640 |

The 23-hour difference between source plans is the hours on the weather calendar preceding Calabria's 23:00 UTC candidate start. Additional weather timestamps are source context and will be clipped at the zone boundary for joins.

ENTSO-E has verified 15-, 30- and 60-minute load resolutions. The audit decoded 633,255 planned hourly slots with full numeric coverage, 36 with partial numeric coverage and zero with overlapping numeric blocks in the committed responses. An additional 17,805 hours had no numeric coverage, including the committed empty replies. There were 66 failed load attempts in the request ledger, with three attempted requests still lacking a committed disposition at the snapshot. A03 points are block starts. Decode continuation within each provider period, then preserve gaps between periods and at explicitly missing quantities. These are mechanical source counts. Cleaned hourly records and eligible supervised windows require a later audit.

The retrieved ERA5 responses contained all expected timestamps and no null values for the four configured variables in this snapshot. Unqueried windows are represented separately. The 2026 period is restricted to coverage, availability and schema checks before configuration freeze.

## Gate review checklist

- Reconcile every planned query against a hash-verified payload or an explicitly documented provider response. Retry unresolved transport or schema failures.
- Check geographic validity intervals and active boundary changes, especially the Italian 2021 transition.
- Confirm each source's observed timestamps and native resolution. Investigate overlaps, missing quantities and any inconsistent units before producing cleaned tables.
- Record acquisition coverage separately from cleaning exclusions and sample eligibility. Preserve all eligible load even when weather feature availability is unresolved.
- Confirm holdout access stays limited to deterministic schema and coverage checks.

**Gate status** Incomplete while acquisition is in progress.
