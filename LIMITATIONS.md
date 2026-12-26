# Limitations and blockers

- ENTSO-E production access is verified with the locally configured token. Full-window coverage and zone-specific gaps still require reconciliation. Several April 2019 Nordic load requests returned intermittent HTTP 599 and remain subject to the retry ledger.
- ERA5 is retrospective reanalysis and undergoes publication delays and potential revisions. An archive timestamp is insufficient evidence that the value was available when a load forecast would have been issued.
- The stitched weather forecast endpoint supplies valid times without per-hour run or publication provenance. Availability of strict weather inputs and the weather ablation remain unresolved.
- ENTSO-E snapshots may reflect later revisions. The publication rule informs a conservative historical-lag assumption. A verified point-in-time vintage would be needed to claim real-time reproducibility.
- One weather point per bidding zone approximates the exposures of all consumers in that zone. Audit estimated grid locations, large-zone heterogeneity and Italian boundary regimes.
- Local CPU has four logical processors. The installed PyTorch build reports CUDA unavailable. Full neural training runtime remains unmeasured. Preserve complete sample utilization when sizing the models and tuning budget.
