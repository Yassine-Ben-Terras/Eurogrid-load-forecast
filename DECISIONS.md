# Technical and scientific decisions

| Date | Decision | Rationale and follow-up |
| --- | --- | --- |
| 2026-12-26 | Use `D:\DL_Project` as the repository root and retain specification bytes from the provided folder. | The environment identifies this as the shared writable workspace. The named source files are in `D:\DL Project`. |
| 2026-12-26 | Use the master for technical rules and the detailed proposal for research scope. | The two requested documents agree on models, methods, splits and deadlines. The additional named document was outside the explicit two-file reading request. |
| 2026-12-26 | Use exclusive UTC bounds and 40 non-overlapping candidate EICs. | Prevent overlaps and keep fixed chronological partitions. Record the Calabria activation hour and flag the Italian regime change separately from weather grid timestamps. |
| 2026-12-26 | Use one a priori weather point per zone and ERA5 consistently across the window. | Reproducible mapping and consistent source variables. Preserve requested and returned locations. Assess spatial mismatch during training-period EDA. |
| 2026-12-26 | Hold stitched forecast weather out of strict feature sets. | Per-hour initialization and public availability could not be established from observed response fields. Investigate run-level archive provenance before weather ablation. |
| 2026-12-26 | Preliminary timestamp contract labels the hourly average by its interval start. | If target start is `t`, issue at `t − 1h`. The initial publication deadline gives `t − 3h` as the latest possible load interval start. Confirm the snapshot vintage before admitting load as a point-in-time feature. Use zone-specific revision bounds or documented masks where the archived value could have been revised after issuance. Validate delay sensitivity and report remaining retrospective limitations. [Load publication and revision notes](https://transparencyplatform.zendesk.com/hc/en-us/articles/16647979768084-Actual-Total-Load-Day-ahead-Per-Bidding-Zone-6-1-A-6-1-B) |
| 2026-12-26 | Keep all real raw bytes and write request-level provenance separately. | Hash-valid snapshots permit restart, immutable input verification and exact reconciliation. Test-period acquisitions are restricted to mechanical inspection. |
| 2026-12-26 | Use 12 concurrent load workers and coalesce later monthly requests into chunks of up to three calendar months. | Live monthly requests took sufficiently long to delay the initial inventory. The first six months retain their original plan so existing snapshots can be reused. The change preserves the same planned zone-hours and split boundaries. |

The source and candidate decisions are explained in [data sources](docs/DATA_SOURCES.md).
