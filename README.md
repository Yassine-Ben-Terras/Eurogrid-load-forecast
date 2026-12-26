# Electricity demand forecasting across Europe

This research project compares LightGBM, a PyTorch GRU and a PyTorch encoder-only Transformer for one-hour-ahead actual load in MW. It uses ENTSO-E load and Open-Meteo weather. The inventory starts with 40 candidate European bidding zones. The final zone set and eligible record counts will come from the coverage audit.

| Partition | Target timestamps in UTC |
| --- | --- |
| Training | 2019–2024 |
| Validation | 2025 |
| Final holdout | January–November 2026 |

The [project specification](PROJECT_SPECIFICATION.md) defines the scientific requirements. See the [current status](PROJECT_STATUS.md), [phase roadmap](docs/ROADMAP.md), [source notes](docs/DATA_SOURCES.md) and [data audit](DATA_AUDIT.md).

## Acquisition setup

Use Python 3.12. The collector relies on the standard library and the pinned IANA time zone fallback.

~~~powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-acquisition.txt
& $python scripts/acquire.py plan load
& $python scripts/acquire.py plan weather
~~~

For the CPU experiment environment, install the scientific and PyTorch requirements into the same virtual environment.

~~~powershell
& $python -m pip install -r requirements.txt
& $python -m pip install -r requirements-torch-cpu.txt
& $python -m pip check
& $python -m pytest -q
~~~

On Windows x64 with Python 3.12, use `-r requirements-win-cpu.lock` to recreate the exact package versions observed in the initial environment.

## Collect the full candidate inventory

For load, set `ENTSOE_API_TOKEN` in the environment or copy `.env.example` to `.env` and enter the production web API token locally. The file is ignored by Git. [ENTSO-E token instructions](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token)

~~~powershell
& $python scripts/acquire.py collect load --limit 1
& $python scripts/acquire.py collect load
& $python scripts/acquire.py collect weather
& $python scripts/audit_acquisition.py --verify-hashes --require-complete
~~~

The first command is an authenticated smoke test. Each collector resumes from hash-verified request snapshots, retries transient failures and records attempt statuses. Run the same full command again after an interruption. The weather collector waits for capacity under its rolling usage budget. Each source can run in its own process. Keep one process per source and data directory.

Raw response bodies are stored byte-for-byte under `data/raw`. JSON sidecars under `data/manifests/requests` record the public request parameters, retrieval time, units, coverage and SHA-256. The attempt ledger and acquisition coverage report also live under `data/manifests`. A verified ENTSO-E empty acknowledgement counts as a documented source response. Unresolved requests block gate review.

The acquisition audit reports request and raw timestamp counts. The next phase will reconcile native intervals, hourly targets, exclusions and eligible supervised samples.

## Prepare the hourly dataset and explore training data

Run harmonization after the verified acquisition audit succeeds. Use the dataset path printed by the preparation command when invoking the training-only exploration script.

~~~powershell
& $python scripts/prepare_hourly.py
$dataset = Get-ChildItem '.\data\processed' -Directory -Filter 'hourly-*' | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
& $python scripts/explore_training.py $dataset.FullName
~~~

The prepared dataset stores one Parquet file per zone and target split. Each version has a manifest containing file hashes, source versions and quality accounting. The exploration script reads and verifies only training Parquet files and writes versioned tables and figures under `results/eda`.

## Build development features and run the baseline

~~~powershell
& $python scripts/build_features.py $dataset.FullName
& $python -m pytest -q
$features = Get-ChildItem '.\data\processed' -Directory -Filter 'features-*' | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
& $python scripts/train_lightgbm.py $features.FullName
~~~

See the [development forecast protocol](docs/FORECAST_PROTOCOL.md) for the availability assumptions and split rules. The baseline saves two full-data trials, the selected checkpoint, keyed validation predictions, metric tables and figures. The held-out 2026 partition stays sealed during development.

## Train the neural models

~~~powershell
& $python scripts/train_gru.py $features.FullName
& $python scripts/train_transformer.py $features.FullName
~~~

The GRU and encoder-only Transformer use lazy sequence batches and the same eligible targets and validation criterion as LightGBM. Their two initial candidates per model use widths sized for the observed CPU budget. Every completed epoch covers the full eligible training cohort and records train and validation counts, loss, timing and checkpoint metadata.

Use `scripts/verify_neural_validation.py` with the feature path and a completed neural run ID to verify trial coverage, checkpoint hashes and replayed validation predictions. Use `scripts/compare_validation.py` with the completed run IDs to check alignment and compare architectures. `scripts/diagnose_validation.py` accepts one completed run ID and reports validation errors by operating condition.

## Run validation controls

~~~powershell
$globalRun = 'lightgbm-20261226T161432Z'
$gruRun = 'gru-20261226T162136Z'
$transformerRun = 'transformer-20261226T210436Z'
& $python scripts/compare_local_lightgbm.py $features.FullName $globalRun
& $python scripts/benchmark_validation.py $features.FullName $globalRun $gruRun $transformerRun
~~~

These IDs identify the runs reported here. Use the IDs printed by your training commands for a new reproduction. Run the timing command with other model jobs stopped. Both controls verify the 2025 cohort before producing their outputs.

## Run the frozen holdout

`experiments/final-freeze.json` identifies the validation-selected global checkpoints, the local LightGBM control, the feature manifest and every source request to refresh. The freeze command takes the feature path, local run ID and three primary run IDs. It validates the development artifacts and refuses to overwrite a different freeze.

~~~powershell
& $python scripts/refresh_holdout.py --plan
~~~

The refresh and holdout evaluator both refuse to run before 00:00 UTC on January 10, 2027. After the source revision window, use the locally configured ENTSO-E token and run these commands in sequence.

~~~powershell
& $python scripts/refresh_holdout.py
if ($LASTEXITCODE -ne 0) { throw 'Holdout source refresh failed' }
$preparation = & $python scripts/prepare_hourly.py --data-root 'data\interim\holdout-vintage' --output-root 'data\processed'
if ($LASTEXITCODE -ne 0) { throw 'Holdout preparation failed' }
$finalHourly = $preparation | Select-Object -Last 1
& $python scripts/evaluate_holdout.py $finalHourly
if ($LASTEXITCODE -ne 0) { throw 'Frozen holdout evaluation failed' }
~~~

The refreshed vintage uses a separate directory and retains the original source snapshots. Evaluation verifies the post-window request inventory and the unchanged development data. It writes model summaries, zone metrics, checksums and keyed predictions to the ignored `results/predictions/final-holdout` directory in one operation and refuses to overwrite a completed evaluation.
