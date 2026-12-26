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
& $python -m unittest discover -s tests -v
~~~

For the CPU experiment environment, install the scientific and PyTorch requirements into the same virtual environment.

~~~powershell
& $python -m pip install -r requirements.txt
& $python -m pip install -r requirements-torch-cpu.txt
& $python -m pip check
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
