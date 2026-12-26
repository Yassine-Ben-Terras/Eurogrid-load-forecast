# Experiment log

| ID | Scope | Status | Evidence |
| --- | --- | --- | --- |
| EXP-01 | LightGBM | Revised-cohort validation completed | [Run metadata](experiments/lightgbm-20261226T161432Z/run.json), [validation metrics](results/metrics/lightgbm-20261226T161432Z/validation_summary.json) |
| EXP-02 | PyTorch GRU | Revised-cohort validation completed | [Run metadata](experiments/gru-20261226T162136Z/run.json), [common-cohort comparison](results/comparisons/validation-91e87297dbd45391/models.csv), [interrupted original run](experiments/gru-20261226T154957Z/run.json) |
| EXP-03 | PyTorch encoder-only Transformer | Full-cohort validation completed | [Run record](experiments/transformer-20261226T210436Z/run.json), [three-model comparison](results/comparisons/validation-0c2d69f4267463e8/models.csv), [interrupted run](experiments/transformer-20261226T205003Z/run.json), [CPU benchmark](results/diagnostics/transformer_cpu_attention/grouping_benchmark.json) |
| EXP-04 | Weather ablation | Omitted under strict issuance rules | [Archive provenance review](docs/DATA_SOURCES.md) |
| EXP-05 | Local versus global | Full-cohort validation complete | [Run record](experiments/lightgbm-local-20261226T222839Z/run.json), [matched comparison](results/comparisons/lightgbm-local-20261226T222839Z/models.csv) |
| EXP-06 | History-length sensitivity | Deferred to protect the fixed primary protocol and prioritize the holdout workflow | No run |
| EXP-07 | Computational efficiency | Three controlled CPU inference repeats completed | [Measured model timings](results/diagnostics/validation-efficiency-0c2d69f4267463e8/models.csv) |
| EXP-08 | Secondary targets and prospective evaluation | Deferred until core deliverables | No run |

Record run ID, experiment objective, configuration, code revision, data and cohort fingerprints, seed, run status, sample counts, compute, metrics and the interpretation for each executed trial.

## EXP-01 — December 26, 2026

Both trials fitted 2,026,251 training targets and used all 338,066 eligible 2025 targets at each validation iteration. The selected 63-leaf trial reached minimum macro nMAE of 7.070% at iteration 308 of 310. The 31-leaf trial reached 7.205% at iteration 230. Both hit their configured iteration ceilings. The trial fit times were 115.2 and 173.6 seconds, and selected-model validation inference took 12.8 seconds on two CPU threads. Training minimized absolute error on scaled targets. The validation trace uses the same zone-normalized metric as the reported results.

The serialized checkpoint reproduced the saved predictions. Independent evaluation verified all target keys, observed values and metrics. The run used the source-aware load and calendar feature cohort described in the [forecast protocol](docs/FORECAST_PROTOCOL.md). Peak memory was unmeasured. Only validation metrics are reported.

## EXP-01 — source-quality-reviewed replay

Run `lightgbm-20261226T161432Z` refitted the same configuration on the revised training cohort of 2,026,232 targets. Independent checks verified unchanged validation keys and measurements, unchanged settings, the selected checkpoint and the saved prediction metrics. The 63-leaf trial selected iteration 310 and scored 7.095% macro nMAE and 9.690% macro nRMSE. Pooled MAE and RMSE were 456.32 MW and 1,107.61 MW. The 31-leaf trial selected iteration 225 with 7.245% macro nMAE. Both trials reached their configured ceilings.

## EXP-02 — full-cohort GRU validation

Both revised trials completed their two scheduled epochs. Each epoch recorded 2,026,232 training and 338,066 validation targets. The 32-unit trial had 6,433 trainable parameters and reached 7.306% macro nMAE. The 48-unit trial had 12,481 parameters and reached 7.249% at epoch 2. The selected checkpoint produced 9.731% macro nRMSE, 485.86 MW pooled MAE and 1,170.80 MW pooled RMSE. Validation inference took 17.84 seconds on the local CPU.

Checkpoint hashes and epoch metadata were checked for both trials. The comparison recomputed metrics from persisted predictions with identical validation keys and actual demand. LightGBM's macro nMAE was 0.154 percentage points lower. The GRU had lower zone nMAE in seven zones, including a 6.80 percentage-point improvement in Albania. These are validation-selected configurations with a limited CPU budget. [Per-zone comparisons](results/comparisons/validation-91e87297dbd45391/zones.csv), [GRU learning curves](results/figures/gru-20261226T162136Z/validation_learning_curves.png)

## EXP-03 — Transformer CPU profiling

The first Transformer run was interrupted after at least 192,000 training targets and before its first completed epoch. A two-thread replay of 384 actual DK2 training windows measured median forward and backward times of 1.663 seconds with one hour per token and attention dropout 0.1, and 0.282 seconds with four hours per token and attention dropout zero. The revised variant activated the CPU flash attention kernel. The profile measures both changes together and excludes optimization steps, validation and cohort traversal. [Benchmark measurements](results/diagnostics/transformer_cpu_attention/grouping_benchmark.json)

Both trials completed two epochs with all 2,026,232 training and 338,066 validation targets each time. The 24-dimensional trial with 12,769 parameters improved from 7.930% to 7.448% macro nMAE. The 32-dimensional trial with 21,217 parameters improved from 7.883% to 7.638%. The checkpoint replay reproduced all 338,066 forecasts for the selected 24-dimensional epoch-two model and verified both checkpoint hashes. [Trial and epoch records](experiments/transformer-20261226T210436Z/run.json)

The common validation comparison matched all target keys, issue times and measured demand. LightGBM had the lowest macro nMAE, macro nRMSE, pooled MAE and pooled RMSE. The GRU's macro nMAE was 0.154 percentage points higher, and the Transformer's was 0.353 points higher. LightGBM had the lowest nMAE across the three models in 29 of 39 zones, the GRU in seven and the Transformer in three. The Transformer had 14.755% macro nMAE at or above the training 99th-percentile thresholds and 7.306% below. These comparisons reflect validation-selected configurations and the current CPU tuning budget. [Common-cohort zone metrics](results/comparisons/validation-0c2d69f4267463e8/zones.csv), [Transformer diagnostics](results/diagnostics/transformer-20261226T210436Z/validation_operating_conditions.png)

## EXP-05 — local versus global LightGBM

The 40 local fits used the selected global parameters and 310 boosting rounds, with no local tuning. Each used its whole eligible zone training history. Their 338,066 validation keys and actuals matched the global baseline. The local fits achieved 6.925% macro nMAE and 9.579% macro nRMSE compared with 7.095% and 9.690% globally. Local fits had lower zone nMAE in 25 of the 39 evaluation zones, with the largest improvement in IE-SEM at 1.380 percentage points. The local fits took 260.18 seconds in total and the selected global fit took 158.38 seconds, including its validation callbacks. All 40 stored local checkpoint hashes and the prediction file hash passed verification. [Per-zone comparison](results/comparisons/lightgbm-local-20261226T222839Z/zones.csv), [fit accounting](results/comparisons/lightgbm-local-20261226T222839Z/fit_accounting.csv)

## EXP-07 — computational efficiency

Three sequential repeats on the same two CPU threads reproduced the saved 338,066 forecasts for each selected model. Median inference was 9.875 seconds for LightGBM, 24.037 seconds for GRU and 19.891 seconds for the Transformer. The neural measurements include assembling lazy batches. The LightGBM measurements start from the preloaded feature matrix. Checkpoint load is excluded from all three. Total fit time across both trials was 325.72, 2,531.30 and 4,584.52 seconds, respectively. LightGBM fit time includes validation callbacks, while the neural fit times exclude validation. Peak memory was unmeasured. [Timing protocol and repeats](results/diagnostics/validation-efficiency-0c2d69f4267463e8/benchmark.json)
