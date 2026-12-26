# Project status

## December 26, 2026

**Phase 0 — initialization and source access verified.** The workspace `D:\DL_Project` started empty. Git is initialized on `main`. The approved proposal and master prompt agree on the study period, chronological splits, models, research questions and academic milestones. The repository includes a byte-identical master specification, pinned dependency files, a 40-zone candidate inventory, an acquisition CLI, a mechanical coverage audit and a prioritized roadmap. Production API responses from both ENTSO-E and Open-Meteo have passed the relevant checks.

**Phase 1 — acquisition in progress.** Resumable collectors are running against the production endpoints. The ENTSO-E plan retains the first six months at monthly granularity and uses larger calendar chunks subsequently. All intervals and zone eligibility are unchanged by request bundling. The weather collector reached its conservative rolling-hour budget and waits for the next permitted requests. Degree of phase completion is recorded in [the acquisition audit](DATA_AUDIT.md). The full acquisition gate remains open.

| Environment item | Observed |
| --- | --- |
| Host | Windows, Intel Core i5-6300U, four logical processors |
| System RAM | 17,054,662,656 bytes, about 15.9 GiB |
| Workspace free space at initialization | 23,345,983,488 bytes, about 21.7 GiB |
| Graphics | Intel HD Graphics 520. CPU is the verified project setup path. |
| Python | 3.12.14, bundled base runtime with repository-local `.venv` |
| Experiment packages | PyTorch 2.9.1+cpu, LightGBM 4.6.0, Pandas 2.3.3, PyArrow 22.0.0. Imports succeeded and pip reported no broken requirements. |
| Acquisition verification | Five passing tests, including replays of real ENTSO-E and ERA5 payloads and interrupted-ledger recovery |

### Verified execution

- `scripts/acquire.py plan load` and `plan weather` produced contiguous study-period plans for 40 candidates with no requests crossing either holdout boundary.
- The public Open-Meteo ERA5 probe covered all 24 Vienna hours and four variables on November 30, 2026. The acquisition schema accepted live archive responses.
- The ENTSO-E endpoint returned HTTP 401 without credentials. After local credential configuration, the API returned a genuine empty acknowledgement for the first Albania window and valid MW load XML for Austria and other zones. The token is held in the ignored local credential file.
- `python -m pytest -q` executed five tests successfully. `scripts/audit_acquisition.py --verify-hashes --require-complete` verified committed snapshots and returned 1 because planned requests remain outstanding.

### Next gate

Complete both request plans, verify hashes, reconcile requests marked empty or failed, and review mechanical load coverage by zone and split. Only then advance to dataset harmonization, training-only EDA, leakage tests and the January 5 LightGBM milestone. No model runs or metrics have been produced.

See [roadmap](docs/ROADMAP.md), [decisions](DECISIONS.md), [limitations](LIMITATIONS.md) and [experiment log](EXPERIMENT_LOG.md).
