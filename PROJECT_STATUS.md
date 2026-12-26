# Project status

## December 26, 2026

**Phase 0 — initialization and source access verified.** The workspace `D:\DL_Project` started empty. Git is initialized on `main`. The approved proposal and master prompt agree on the study period, chronological splits, models, research questions and academic milestones. The repository includes a byte-identical master specification, pinned dependency files, a 40-zone candidate inventory, an acquisition CLI, a mechanical coverage audit and a prioritized roadmap. Production API responses from both ENTSO-E and Open-Meteo have passed the relevant checks.

**Phase 1 — acquisition gate passed.** The audit verified 1,429 ENTSO-E and 1,273 Open-Meteo request dispositions. The load plan retains the first six months at monthly granularity and uses larger calendar chunks subsequently. All intervals and zone eligibility are unchanged by request bundling. The weather collector resumed after the rolling-hour budget refreshed and finished without failed requests. See the [acquisition audit](DATA_AUDIT.md).

**Phase 2 — hourly preparation and training exploration verified.** Dataset `hourly-f9e01de11dcc3a34` contains 2,757,817 candidate hours across 120 Parquet files and 2,668,714 valid load targets. The preparation manifest and Parquet metadata reconcile. The training-only script explored 2,026,251 valid training hours and produced three figures plus eight aggregate tables.

**Phase 3 — development feature gate passed.** Dataset `features-c26802e079cbe79a` retains all 2,026,251 valid training targets and 338,066 valid validation targets. Eleven tests passed, including future-input isolation, validation context alignment, geography isolation and refusal to read the holdout for development. The [forecast protocol](docs/FORECAST_PROTOCOL.md) records the source-aware publication delays and missing-history treatment.

**Phase 4 — revised LightGBM progress check completed.** Run `lightgbm-20261226T161432Z` trained two full-data trials and selected the 63-leaf configuration at iteration 310. Independent verification matched every saved 2025 prediction key and measured target and recomputed 7.095% macro nMAE, 9.690% macro nRMSE, 456.32 MW pooled MAE and 1,107.61 MW pooled RMSE. See the [January 5 progress check](reports/progress_2027-01-05.md).

**Source quality review.** A fresh ENTSO-E query reproduced load readings that conflict with the Bosnia and Herzegovina regulator's historical range. The original GRU run `gru-20261226T154957Z` stopped before completing an epoch. The original LightGBM run `lightgbm-20261226T132353Z` is preserved as an audit benchmark on the first snapshot.

**Revised data and feature gates verified.** Hourly version `hourly-5465f2bf8936d853` preserves the full candidate grid and has 2,668,649 valid targets. The revised feature version `features-76dae373d7e89d8b` retains all 2,026,232 training and 338,066 validation targets. Training-only EDA was rerun. All 16 tests passed, including direct replay of the rejected observations and the preserved 2024 blackout hour.

**Phase 5 — three-model validation gate passed.** The selected GRU reached 7.249% macro nMAE and the selected encoder-only Transformer reached 7.448%. The revised LightGBM baseline reached 7.095%. Each neural trial used all 2,026,232 training and 338,066 validation targets per epoch. Independent checkpoint reloads reproduced both neural prediction files. All three files matched on every validation target key, issue time and observed value. The Transformer projects four adjacent hours per token after a training-only CPU benchmark. All 16 tests and seven subtests passed. [Three-model comparison](results/comparisons/validation-0c2d69f4267463e8/models.csv)

| Environment item | Observed |
| --- | --- |
| Host | Windows, Intel Core i5-6300U, four logical processors |
| System RAM | 17,054,662,656 bytes, about 15.9 GiB |
| Workspace free space at initialization | 23,345,983,488 bytes, about 21.7 GiB |
| Graphics | Intel HD Graphics 520. CPU is the verified project setup path. |
| Python | 3.12.14, bundled base runtime with repository-local `.venv` |
| Experiment packages | PyTorch 2.9.1+cpu, LightGBM 4.6.0, Pandas 2.3.3, PyArrow 22.0.0. Imports succeeded and pip reported no broken requirements. |
| Pipeline verification | Sixteen passing tests covering acquisition, physical quality rules, point-in-time features, lazy full-cohort windows, neural gradients and Transformer padding isolation |

### Verified execution

- `scripts/acquire.py plan load` and `plan weather` produced contiguous study-period plans for 40 candidates with no requests crossing either holdout boundary.
- The public Open-Meteo ERA5 probe covered all 24 Vienna hours and four variables on November 30, 2026. The acquisition schema accepted live archive responses.
- The ENTSO-E endpoint returned HTTP 401 without credentials. After local credential configuration, the API returned a genuine empty acknowledgement for the first Albania window and valid MW load XML for Austria and other zones. The token is held in the ignored local credential file.
- `python -m pytest -q` executed eleven tests successfully. The final `scripts/audit_acquisition.py --verify-hashes --require-complete` run verified the complete request inventory and returned 0.
- `scripts/prepare_hourly.py` and `scripts/explore_training.py` both returned 0. Independent checks verified all Parquet row counts, and the three exploratory figures were inspected at full output resolution.

### Next gate

**Phase 6 — priority controls verified.** The local LightGBM fits reached 6.925% macro nMAE on the same validation cohort, with lower nMAE in 25 of 39 zones. The three primary models each reproduced their validation forecasts across three controlled CPU timing repeats. Archive release provenance prevented a strict weather ablation. History-length sensitivity was deferred to prioritize the holdout workflow. [Local and global results](results/comparisons/lightgbm-local-20261226T222839Z/models.csv), [CPU timings](results/diagnostics/validation-efficiency-0c2d69f4267463e8/models.csv)

**Phase 7 — model selection frozen.** The three primary checkpoints and 40 local control checkpoints are pinned by checksum against the verified validation cohort. The frozen inference code reproduced all 338,066 validation forecasts for the three primary models and the local control. The revised test suite passed all 16 tests and seven subtests. The post-window plan covers seven Italian ENTSO-E requests for the October–November source windows. Both date guards refused early execution before reading source data. The earliest refresh is January 10, 2027 at 00:00 UTC. The 2026 test scores and post-refresh cohort remain pending. [Freeze record](experiments/final-freeze.json), [holdout commands](README.md#run-the-frozen-holdout)

See [roadmap](docs/ROADMAP.md), [decisions](DECISIONS.md), [limitations](LIMITATIONS.md) and [experiment log](EXPERIMENT_LOG.md).
