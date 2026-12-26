# Limitations and blockers

- ENTSO-E production access is verified with the locally configured token. Full-window coverage and zone-specific gaps still require reconciliation. Several April 2019 Nordic load requests returned intermittent HTTP 599 and remain subject to the retry ledger.
- ERA5 is retrospective reanalysis and undergoes publication delays and potential revisions. An archive timestamp is insufficient evidence that the value was available when a load forecast would have been issued.
- The stitched weather forecast endpoint supplies valid times without per-hour run or publication provenance. Availability of strict weather inputs and the weather ablation remain unresolved.
- ENTSO-E snapshots may reflect later revisions. The publication rule informs a conservative historical-lag assumption. A verified point-in-time vintage would be needed to claim real-time reproducibility.
- The December 26 raw snapshot precedes the documented D+40 finalization point for the last Italian November dates. Before the January holdout evaluation, retrieve the affected windows again after the revision interval, retain both vintages and document the selected evaluation snapshot. [ENTSO-E zone revision notes](https://transparencyplatform.zendesk.com/hc/en-us/articles/16647979768084-Actual-Total-Load-Day-ahead-Per-Bidding-Zone-6-1-A-6-1-B)
- One weather point per bidding zone approximates the exposures of all consumers in that zone. Audit estimated grid locations, large-zone heterogeneity and Italian boundary regimes.
- Local CPU has four logical processors. The installed PyTorch build reports CUDA unavailable. Full neural training runtime remains unmeasured. Preserve complete sample utilization when sizing the models and tuning budget.
