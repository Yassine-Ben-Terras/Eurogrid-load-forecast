# Benchmarks and research outputs

The tables below refer to the original study runs. All prediction scores come from the 2025 validation cohort. The 2026 coverage files contain provisional counts only. [Forecast protocol](../docs/FORECAST_PROTOCOL.md) · [Reproduction commands](../docs/REPRODUCING.md)

## Prediction benchmarks

| Experiment | Main results | Supporting evidence |
| --- | --- | --- |
| Three-model comparison | [Overall metrics](comparisons/validation-0c2d69f4267463e8/models.csv) · [Per-zone metrics](comparisons/validation-0c2d69f4267463e8/zones.csv) | [Common cohort and run IDs](comparisons/validation-0c2d69f4267463e8/manifest.json) |
| Local and global LightGBM | [Overall metrics](comparisons/lightgbm-local-20261226T222839Z/models.csv) · [Zone differences](comparisons/lightgbm-local-20261226T222839Z/zones.csv) | [Fit accounting](comparisons/lightgbm-local-20261226T222839Z/fit_accounting.csv) · [Run record](../experiments/lightgbm-local-20261226T222839Z/run.json) |
| CPU inference | [Model timings](diagnostics/validation-efficiency-0c2d69f4267463e8/models.csv) | [Repeated trials and timing protocol](diagnostics/validation-efficiency-0c2d69f4267463e8/benchmark.json) |
| Transformer CPU profiling | [Training-batch replay](diagnostics/transformer_cpu_attention/grouping_benchmark.json) | [Earlier attention-kernel profile](diagnostics/transformer_cpu_attention/benchmark.json) |

Macro nMAE and macro nRMSE average the zone-level errors after dividing each by that zone's mean measured load. Pooled errors in MW weight each eligible observation equally. The controlled CPU benchmark uses the same 338,066 validation targets. Its median prediction times are 9.88 s for LightGBM, 24.04 s for GRU and 19.89 s for Transformer. Neural timings include lazy batch construction. LightGBM starts with the feature matrix loaded. [Metric implementation](../src/edf/evaluate.py)

## Run records and diagnostics

| Model | Settings and trials | Validation outputs |
| --- | --- | --- |
| LightGBM | [Run record](../experiments/lightgbm-20261226T161432Z/run.json) | [Learning curves](figures/lightgbm-20261226T161432Z/validation_learning_curves.png) · [Zone scores](metrics/lightgbm-20261226T161432Z/validation_by_zone.csv) · [Operating conditions](diagnostics/lightgbm-20261226T161432Z/validation_operating_conditions.png) |
| GRU | [Run record](../experiments/gru-20261226T162136Z/run.json) | [Learning curves](figures/gru-20261226T162136Z/validation_learning_curves.png) · [Zone scores](metrics/gru-20261226T162136Z/validation_by_zone.csv) · [Operating conditions](diagnostics/gru-20261226T162136Z/validation_operating_conditions.png) |
| Encoder-only Transformer | [Run record](../experiments/transformer-20261226T210436Z/run.json) | [Learning curves](figures/transformer-20261226T210436Z/validation_learning_curves.png) · [Zone scores](metrics/transformer-20261226T210436Z/validation_by_zone.csv) · [Operating conditions](diagnostics/transformer-20261226T210436Z/validation_operating_conditions.png) |

## Data coverage and exploration

- [Coverage summary and source fingerprints](coverage/summary.json) and [counts by zone and split](coverage/by_zone_and_split.csv) describe the reviewed dataset used for the benchmarks.
- [Training patterns](eda/hourly-5465f2bf8936d853/training_patterns.png), [monthly profiles](eda/hourly-5465f2bf8936d853/training_zone_months.png) and [weather associations](eda/hourly-5465f2bf8936d853/training_weather_associations.png) describe the training partition.
- Earlier snapshots and interrupted runs are retained for traceability. Their results are identified in the [experiment log](../EXPERIMENT_LOG.md).
