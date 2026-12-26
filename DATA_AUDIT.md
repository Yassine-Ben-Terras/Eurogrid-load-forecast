# Data acquisition audit

## Verified acquisition at 13:02 UTC, December 26, 2026

Counts below are from the successful `scripts/audit_acquisition.py --verify-hashes --require-complete` run. The local machine-readable manifest at `data/manifests/coverage.json` records coverage by zone and split and a version digest for each source.

| Measure | ENTSO-E load | Open-Meteo ERA5 |
| --- | ---: | ---: |
| Candidate zones | 40 | 40 |
| Planned requests | 1,429 | 1,273 |
| Committed data responses | 1,389 | 1,273 |
| Committed provider no-data responses | 40 | 0 |
| Remaining requests without a committed disposition | 0 | 0 |
| Planned UTC zone-hours | 2,757,817 | 2,757,840 |
| Raw XML points or returned weather timestamps | 5,062,477 | 2,757,840 |

The 23-hour difference between source plans is the hours on the weather calendar preceding Calabria's 23:00 UTC candidate start. Additional weather timestamps are source context and will be clipped at the zone boundary for joins.

ENTSO-E has verified 15-, 30- and 60-minute load resolutions. The audit decoded 2,669,645 planned hourly slots with full numeric coverage, 75 with partial numeric coverage and zero with overlapping numeric blocks in the committed responses. An additional 88,097 hours had no numeric coverage, including the committed empty replies. The three coverage categories reconcile to 2,757,817 planned hours. All 189 failed load attempts are recorded, and each affected request subsequently obtained a committed disposition. The two October–December 2024 windows for Austria and Bosnia and Herzegovina succeeded on a two-worker retry. A03 points are block starts. Decode continuation within each provider period, then preserve gaps between periods and at explicitly missing quantities. These are mechanical source counts. Cleaned hourly records and eligible supervised windows require a later audit.

| Split | Zones with complete numeric hours | Full numeric zone-hours | Planned zone-hours |
| --- | ---: | ---: | ---: |
| Training | 40 | 2,027,180 | 2,086,777 |
| Validation | 39 | 338,066 | 350,400 |
| Test | 38 | 304,399 | 320,640 |

Great Britain and IE-SEM have no complete load hours in the test window. See the [source notes](docs/DATA_SOURCES.md) for their observed coverage ends. Zero ENTSO-E structural review items were flagged.

The retrieved ERA5 responses contained all expected timestamps and no null values for the four configured variables. The 2026 period is restricted to coverage, availability and schema checks before configuration freeze.

## Gate review checklist

- Reconcile every planned query against a hash-verified payload or an explicitly documented provider response. Retry unresolved transport or schema failures.
- Check geographic validity intervals and active boundary changes, especially the Italian 2021 transition.
- Confirm each source's observed timestamps and native resolution. Investigate overlaps, missing quantities and any inconsistent units before producing cleaned tables.
- Record acquisition coverage separately from cleaning exclusions and sample eligibility. Preserve all eligible load even when weather feature availability is unresolved.
- Confirm holdout access stays limited to deterministic schema and coverage checks.

**Gate status** Passed. Every planned request has a checksum-verified disposition and the audit found no unresolved native schema issue. These checks support the transition to hourly harmonization and cleaning.

## Verified hourly preparation

The first prepared snapshot below is preserved for the original development runs. A follow-up source-quality review found an ENTSO-E Bosnia and Herzegovina value of 16,590.52 MW for December 7, 2021 and 0.44 MW for July 31, 2022. The regulator reports a peak of 1,909 MW in 2021 and a minimum of 678 MW in 2022. Separate production API queries reproduced the original values. Their exact response bytes and attempt metadata are preserved in `data/interim/quality-probes`. [SERC 2024 indicators](https://www.derk.ba/DocumentsPDFs/BIH-SERC-Annual-Report-2024.pdf#page=93), [SERC 2022 report](https://www.derk.ba/DocumentsPDFs/BIH-SERC-Annual-Report-2022.pdf#page=8)

The revised preparation applies a broad 100–4,000 MW plausibility screen to Bosnia and Herzegovina using training-period regulator evidence. The screen preserves the 237 MW ENTSO-E observation during the independently documented June 2024 regional blackout. The regulator reports 246 MW at its exceptional minimum. The first snapshot contains 19 positive training hours outside the declared screen. Confirmed exceedances are recorded separately with their source values and kept missing in model inputs and targets. Other unusual positive records remain flagged for investigation until corroborating evidence supports an exclusion. [SERC 2024 system-load history](https://www.derk.ba/DocumentsPDFs/BIH-SERC-Annual-Report-2024.pdf#page=40)

The first local hourly manifest at `data/processed/hourly-f9e01de11dcc3a34/manifest.json` records 120 zone-and-split Parquet files. Independent Parquet metadata checks reconciled every file and quality category to 2,757,817 candidate hours.

| Split | Candidate hours | Valid targets | Missing load | Incomplete | Nonpositive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 2,086,777 | 2,026,251 | 59,553 | 44 | 929 |
| Validation | 350,400 | 338,066 | 12,331 | 3 | 0 |
| Test | 320,640 | 304,397 | 16,213 | 28 | 2 |

The 929 nonpositive training hours came from Bosnia and Herzegovina (927) and western Denmark (2). The source XML remains preserved. All 2,757,817 harmonized weather rows had values within the physical checks for the four configured variables. Weather completeness has no effect on these demand-target counts.

## Source-quality-reviewed hourly snapshot

The revised local dataset manifest and both quarantine artifacts passed independent checksum and row-count verification. The published coverage export records the dataset ID, source fingerprints and aggregate counts. The scientific scope and candidate timeline remain 2,757,817 hours. Exactly two hourly Parquet files changed, both for Bosnia and Herzegovina. The validation files and all other zone files are byte-identical to their original versions. [Coverage export](results/coverage/summary.json)

| Split | Candidate hours | Valid targets | Source-evidenced exclusions added |
| --- | ---: | ---: | ---: |
| Training | 2,086,777 | 2,026,232 | 19 |
| Validation | 350,400 | 338,066 | 0 |
| Test | 320,640 | 304,351 | 46 |

The 2026 count reflects mechanical application of the rule established from training-period sources. Holdout target values remain reserved for the final evaluation. The supervised features and LightGBM replay are rebuilt from the revised version. The same model settings and validation selection criterion are used for that replay.

## Training-only exploratory results

The source-quality-reviewed exploration covers all 2,026,232 valid training hours. [Exploration manifest](results/eda/hourly-5465f2bf8936d853/manifest.json)

- The median zone's normalized hourly profile ranged from 0.808 at 03:00 local to 1.119 at 18:00. Wednesday had the highest weekday profile at 1.050 and Sunday the lowest at 0.923. The peak-hour analysis used each zone's own training 99th percentile and placed the median zone's largest share at 17:00. [Training patterns](results/eda/hourly-5465f2bf8936d853/training_patterns.png)
- Training median demand ranged from 612 MW in Albania to 55,424 MW in Germany/Luxembourg. The monthly profiles show different seasonal amplitudes and gaps, including changes around the Italian zone revision. The associated table records coverage for each month and year-over-year deviations, so incomplete months can be identified when interpreting apparent shifts. [Zone demand summaries](results/eda/hourly-5465f2bf8936d853/zone_demand.csv), [monthly profile](results/eda/hourly-5465f2bf8936d853/training_zone_months.png), [monthly coverage and statistics](results/eda/hourly-5465f2bf8936d853/zone_month_demand.csv)
- The median zone's lag correlations were 0.965 at 1 hour, 0.896 at 24 hours and 0.893 at 168 hours. These are descriptive autocorrelations on paired valid hours from the same regime. Model features still require publication and revision checks. [Autocorrelation table](results/eda/hourly-5465f2bf8936d853/load_autocorrelation.csv)
- The median zone's temperature correlation was −0.246 before adjustment and −0.200 after subtracting local hour and month group averages. Associations differed by zone. These correlations need a controlled experiment with weather available by forecast issuance to quantify predictive benefit. [Weather associations](results/eda/hourly-5465f2bf8936d853/training_weather_associations.png)
