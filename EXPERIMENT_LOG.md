# Experiment log

| ID | Scope | Status | Evidence |
| --- | --- | --- | --- |
| EXP-01 | LightGBM | Revised-cohort validation completed | [Run metadata](experiments/lightgbm-20261226T161432Z/run.json), [validation metrics](results/metrics/lightgbm-20261226T161432Z/validation_summary.json) |
| EXP-02 | PyTorch GRU | Revised-cohort training in progress | [Run metadata](experiments/gru-20261226T162136Z/run.json), [interrupted original run](experiments/gru-20261226T154957Z/run.json) |
| EXP-03 | PyTorch encoder-only Transformer | Model and padding checks passed | Training pending |
| EXP-04 | Weather ablation | Pending issuance provenance | No run |
| EXP-05 | Local versus global | Pending core runs | No run |
| EXP-06 | History-length sensitivity | Pending core runs and compute check | No run |
| EXP-07 | Computational efficiency | Pending model runs | No model timings |
| EXP-08 | Secondary targets and prospective evaluation | Deferred until core deliverables | No run |

Record run ID, experiment objective, configuration, code revision, data and cohort fingerprints, seed, run status, sample counts, compute, metrics and the interpretation for each executed trial.

## EXP-01 — December 26, 2026

Both trials fitted 2,026,251 training targets and used all 338,066 eligible 2025 targets at each validation iteration. The selected 63-leaf trial reached minimum macro nMAE of 7.070% at iteration 308 of 310. The 31-leaf trial reached 7.205% at iteration 230. Both hit their configured iteration ceilings. The trial fit times were 115.2 and 173.6 seconds, and selected-model validation inference took 12.8 seconds on two CPU threads. Training minimized absolute error on scaled targets. The validation trace uses the same zone-normalized metric as the reported results.

The serialized checkpoint reproduced the saved predictions. Independent evaluation verified all target keys, observed values and metrics. The run used the source-aware load and calendar feature cohort described in the [forecast protocol](docs/FORECAST_PROTOCOL.md). Peak memory was unmeasured. Only validation metrics are reported.

## EXP-01 — source-quality-reviewed replay

Run `lightgbm-20261226T161432Z` refitted the same configuration on the revised training cohort of 2,026,232 targets. Independent checks verified unchanged validation keys and measurements, unchanged settings, the selected checkpoint and the saved prediction metrics. The 63-leaf trial selected iteration 310 and scored 7.095% macro nMAE and 9.690% macro nRMSE. Pooled MAE and RMSE were 456.32 MW and 1,107.61 MW. The 31-leaf trial selected iteration 225 with 7.245% macro nMAE. Both trials reached their configured ceilings.
