# Development roadmap

The [master specification](../PROJECT_SPECIFICATION.md) controls all acceptance criteria. Calendar windows below are planning targets contingent on source access, coverage and measured compute.

| Order | Target | Work and acceptance evidence |
| --- | --- | --- |
| 0. Initialize | Dec 26 | Inspect workspace and hardware. Read both approved specifications. Initialize Git, install the environment, pin data configuration, document official source limits, and verify live access separately for load and weather. |
| 1. Acquire and audit raw coverage | Dec 26–30 | Attempt the entire available study window for all 40 candidates. Reconcile request plan, faults and verified empty responses. Preserve bytes and hash manifests. Verify weather vintage limitations, load availability, code and boundary mappings, expected versus observed native intervals, and unresolved discrepancies. |
| 2. Clean, explore and prepare | Dec 28–Jan 2 | Preserve native and UTC timelines. Resolve duplicates and source conflicts. Compute duration-weighted hourly MW with full coverage. Audit units, gaps and weather mappings. Run training-only EDA covering seasonality, peaks, extremes, structural breaks, autocorrelation and weather associations. Use only mechanical schema and coverage checks on 2026. |
| 3. Features and leakage gate | Dec 31–Jan 2 | Freeze timestamp definitions and eligibility rules. Build causal load/calendar features and weather only with a defensible availability contract. Verify group isolation, continuity, future perturbation invariance, training-only learned transforms and split boundaries. Store versioned Parquet artifacts and cohort counts. |
| 4. EXP-01 / progress submission | Jan 3–5 | Fit LightGBM on all eligible train samples and tune with 2025 macro nMAE. Save fitted model, configs, importance, validation predictions and normalized/MW metrics. Deliver the dataset coverage, preparation/EDA evidence, validation plots, limitations and remaining-work plan. |
| 5. EXP-02 and EXP-03 | Jan 6–10 | Train GRU then encoder-only Transformer using all eligible samples and lazy windows. Compare comparable context and trial budgets, record sample counts each epoch, save checkpoints, best configurations and seeds. |
| 6. EXP-04 to EXP-07 | Jan 10–12 | Prioritize weather ablation subject to provenance, local/global and compute comparisons. Use matching cohorts and the same metric definitions. Explore history sensitivity with remaining compute. |
| 7. Freeze and evaluate | Jan 11–12 | After the last documented Italian D+40 update window, refresh affected November 2026 source snapshots and preserve the original vintages. Freeze selected configurations, dataset hash, cohort manifest and evaluation protocol. Run the 2026 holdout once and export keyed predictions, per-zone errors, macro nMAE/nRMSE, pooled MAE/RMSE and timing. |
| 8. Interpret and deliver | Jan 13–15 | Interpret actual results and failures by zone, time and demand regime. Publish the 6–10-page report and reproducible code package with verified references and metrics recomputed from predictions. |
| 9. Present | Jan 16–23 | Produce slides, speaker notes and defense questions for a 10–15-minute presentation. Present Jan 18–23. |
| 10. Extensions | After core delivery | Consider secondary targets or prospective evaluation only once the signed-off load study is complete. |

Protect the Jan 5 baseline milestone by resolving ENTSO-E access first. Benchmark local CPU throughput before setting neural tuning budgets. Reduce trial count and architecture width if required, while keeping every eligible sample in every final epoch.
