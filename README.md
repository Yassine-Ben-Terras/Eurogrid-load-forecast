# EuroGrid Load Forecast

One-hour-ahead electricity demand forecasting for European bidding zones. This research repository compares a global LightGBM baseline with a PyTorch GRU and an encoder-only Transformer. A controlled LightGBM experiment tests whether zone-specific training improves over pooling zones.

## Results

All three primary models were trained using the complete cohort of **2,026,232 eligible training targets** and compared on the same **338,066 validation forecasts across 39 zones**.

| Model | 2025 macro nMAE ↓ | 2025 macro nRMSE ↓ | Pooled MAE ↓ | Pooled RMSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | **7.095%** | **9.690%** | **456.32 MW** | **1,107.61 MW** |
| GRU | 7.249% | 9.731% | 485.86 MW | 1,170.80 MW |
| Encoder-only Transformer | 7.448% | 9.998% | 498.78 MW | 1,209.84 MW |

Local LightGBM achieved **6.925%** macro nMAE in a separate comparison using the same 2025 targets and fixed global tree settings. The [benchmark index](results/README.md) links the per-zone scores, CPU timings, operating-condition diagnostics and experiment records. The [progress report](reports/progress_2027-01-05.md) explains the findings and their limitations.

## Data and evaluation protocol

| Partition | Target timestamps in UTC | Eligible targets |
| --- | --- | ---: |
| Training | January 2019–December 2024 | 2,026,232 |
| Validation and model selection | January–December 2025 | 338,066 |
| Final holdout | January–November 2026 | 304,351 before the planned source refresh |

The 40-zone candidate inventory uses Actual Total Load from ENTSO-E and ERA5 weather from Open-Meteo. The primary feature set uses load available under the documented release-delay assumptions and calendar variables. ERA5 supports descriptive analysis. The reviewed archive did not establish release-time provenance for a strict weather ablation. [Source contracts and attribution](docs/DATA_SOURCES.md) · [Coverage and accounting](results/coverage/summary.json) · [Forecast protocol and method references](docs/FORECAST_PROTOCOL.md)

### Run the frozen holdout

The reported scores are from **2025 validation**. The 2026 holdout is unscored. The [frozen evaluation procedure](docs/REPRODUCING.md#frozen-2026-holdout) requires the Italian ENTSO-E refresh after **January 10, 2027 at 00:00 UTC** and uses the already selected models.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/edf/`](src/edf) | Acquisition, harmonization, features, models and evaluation |
| [`scripts/`](scripts) | Runnable pipeline entry points and verification |
| [`configs/`](configs) | Data inventory, feature availability rules and model settings |
| [`tests/`](tests) | Acquisition checks and real-data pipeline tests |
| [`experiments/`](experiments) | Fitting traces, run settings, checkpoint hashes and holdout freeze |
| [`results/`](results/README.md) | Coverage summaries, benchmark tables, diagnostics and figures |
| [`docs/`](docs) and [`reports/`](reports) | Source references, protocol, reproduction guide and academic report |

## Quick start

From the repository root on Windows with Python 3.12:

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-win-cpu.lock
& $python scripts/acquire.py plan load
& $python scripts/acquire.py plan weather
& $python -m pytest -q -rs
```

The planning commands run without credentials. Tests that replay real data skip until the relevant source snapshots or prepared features are available. The [reproduction guide](docs/REPRODUCING.md) covers downloading data, fitting all models and regenerating the benchmark tables. Git tracks the code and research summaries. The local `.env`, source payloads, processed tables, model weights and hourly prediction files are Git-ignored.

## Project record

[Project status](PROJECT_STATUS.md) · [Data audit](DATA_AUDIT.md) · [Experiment log](EXPERIMENT_LOG.md) · [Technical decisions](DECISIONS.md) · [Limitations](LIMITATIONS.md) · [Citation](CITATION.cff) · [GitHub publishing guide](docs/PUBLISHING.md)
