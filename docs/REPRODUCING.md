# Reproduce the experiments

Run the commands from the repository root. The examples use PowerShell on Windows x64, the environment used for the reported benchmarks. Check each command's exit status before proceeding. The full run requires an ENTSO-E API token, network access, disk space for both source vintages and time for full-cohort training. The [experiment log](../EXPERIMENT_LOG.md) records the observed CPU timings.

## Environment and acquisition

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-win-cpu.lock
& $python -m pip check
```

For the Python 3.12 CPU dependency lists, see [`requirements.txt`](../requirements.txt) and [`requirements-torch-cpu.txt`](../requirements-torch-cpu.txt). The Windows lock records all versions used for the published runs.

Set `ENTSOE_API_TOKEN` in your local environment, or copy [`.env.example`](../.env.example) to `.env` and enter the token there. Open-Meteo's configured endpoint needs no token. [ENTSO-E token setup](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token) · [Source contracts](DATA_SOURCES.md)

```powershell
& $python scripts/acquire.py plan load
& $python scripts/acquire.py plan weather
& $python scripts/acquire.py collect load
& $python scripts/acquire.py collect weather
& $python scripts/audit_acquisition.py --verify-hashes --require-complete
```

The collectors resume from checksum-verified snapshots. An explicit provider no-data response counts as a recorded outcome. Restart an interrupted acquisition with the same command. Keep one collector process per source and data directory. A new pull can return newer provider vintages. Use the [published coverage fingerprints](../results/coverage/summary.json) to check whether the reproduced input vintage matches this study's original snapshot.

## Prepare and check the dataset

```powershell
$preparation = & $python scripts/prepare_hourly.py
if ($LASTEXITCODE -ne 0) { throw 'Hourly preparation failed' }
$hourly = $preparation | Select-Object -Last 1
& $python scripts/explore_training.py $hourly
$featureBuild = & $python scripts/build_features.py $hourly
if ($LASTEXITCODE -ne 0) { throw 'Development feature build failed' }
$features = $featureBuild | Select-Object -Last 1
& $python -m pytest -q -rs
& $python scripts/export_coverage.py $hourly $features --output 'data/interim/reproduced-coverage'
```

The versioned Parquet files remain local. Training-only exploration writes tables and figures under `results/eda/`. The development feature build reads training and validation only. Coverage export publishes counts and fingerprints without hourly values. On a fresh clone, real-data replay tests skip until their prerequisites exist. The workspace with the study's data passed 16 tests and seven subtests.

## Train and reproduce validation benchmarks

```powershell
& $python scripts/train_lightgbm.py $features
& $python scripts/train_gru.py $features
& $python scripts/train_transformer.py $features
```

Each command prints its run ID at completion. Set the variables below to your new run IDs to reproduce the analysis. The values shown refer to the reported study runs and require the original local checkpoints and prediction files.

```powershell
$globalRun = 'lightgbm-20261226T161432Z'
$gruRun = 'gru-20261226T162136Z'
$transformerRun = 'transformer-20261226T210436Z'
& $python scripts/verify_neural_validation.py $features $gruRun
& $python scripts/verify_neural_validation.py $features $transformerRun
& $python scripts/compare_validation.py $globalRun $gruRun $transformerRun
foreach ($run in @($globalRun, $gruRun, $transformerRun)) {
    & $python scripts/diagnose_validation.py $run
}
& $python scripts/compare_local_lightgbm.py $features $globalRun
& $python scripts/benchmark_validation.py $features $globalRun $gruRun $transformerRun
```

Run the CPU timing command with other model jobs stopped. The comparison verifies that predictions share target times, issue times, zones and observed demand. See the [benchmark index](../results/README.md) for the output layout and the [forecast protocol](FORECAST_PROTOCOL.md) for selection and time-alignment rules.

## Frozen 2026 holdout

The study's [freeze record](../experiments/final-freeze.json) pins the original checkpoints and source window rules. In the study workspace use that freeze. In a fresh reproduction, create a separate freeze after validation, using the local-control run ID printed by the preceding command and your three primary run IDs.

```powershell
# In the original study workspace
$freeze = 'experiments/final-freeze.json'

# For a fresh reproduction, set $localRun to the new local-control run ID first
# $freeze = 'experiments/reproduced-freeze.json'
# & $python scripts/freeze_holdout.py $features $localRun $globalRun $gruRun $transformerRun --output $freeze

& $python scripts/refresh_holdout.py --freeze $freeze --plan
```

The refresh and evaluator refuse to run before **January 10, 2027 at 00:00 UTC**, after the last documented Italian revision day. Once the window closes, use the configured ENTSO-E token and run the commands in sequence.

```powershell
& $python scripts/refresh_holdout.py --freeze $freeze
if ($LASTEXITCODE -ne 0) { throw 'Holdout source refresh failed' }
$preparation = & $python scripts/prepare_hourly.py --data-root 'data/interim/holdout-vintage' --output-root 'data/processed'
if ($LASTEXITCODE -ne 0) { throw 'Holdout preparation failed' }
$finalHourly = $preparation | Select-Object -Last 1
& $python scripts/evaluate_holdout.py $finalHourly --freeze $freeze
if ($LASTEXITCODE -ne 0) { throw 'Frozen holdout evaluation failed' }
```

The refresh writes a separate source vintage. Evaluation verifies the pinned model artifacts, the refreshed requests and the identical development partitions. It writes summary metrics, per-zone results, checksums and hourly predictions under the Git-ignored `results/predictions/final-holdout/` directory. A completed evaluation cannot be overwritten by the command.

Export the shareable aggregate results after the frozen evaluation:

```powershell
& $python scripts/analyze_holdout.py 'results/holdout' --freeze $freeze
```

The analysis checks prediction checksums and exact target, issue and actual alignment across the three primary models and the local control. It exports model summaries, per-zone errors and operating-condition diagnostics using thresholds from training only. To rehearse the analysis before the holdout is available, use `--validation-rehearsal` and an ignored output directory such as `data/interim/validation-rehearsal`.
