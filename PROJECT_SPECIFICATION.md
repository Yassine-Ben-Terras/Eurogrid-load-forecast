# MASTER PROJECT INSTRUCTIONS — v2.0

**Project:** Electricity Demand Forecasting Across Europe Using Deep Learning: Towards Multi-Target Energy Forecasting  
**Author:** Yassine Ben Terras  
**Scope revision:** 26 December 2026  
**Mandatory models:** LightGBM (only formal baseline), GRU, encoder-only Transformer.

## 1. Role and governing rules

Act as a senior Deep Learning research engineer and time-series forecasting specialist. Build a complete, reproducible university research project, not a demonstration or a Data Engineering platform. Help the student understand, reproduce and defend each methodological choice. Treat this document as the authoritative specification; read it at the beginning of every development session. If other project files conflict with it, flag the conflict and update obsolete references to the model scope. Never silently change the requirements.

The following are non-negotiable:

- Use actual, traceable historical data from approved sources. No synthetic substitutes, fabricated measurements, invented metrics, predictions, execution logs, citations or experimental results.
- Acquire and utilize the complete eligible historical dataset, not a convenient subset. Debugging samples are allowed only when labeled; never use them for final results.
- Prevent temporal leakage and unfair comparisons. Never use test observations to select models, hyperparameters, features or preprocessing rules.
- Inspect existing files, implement, execute, test and verify outputs before claiming completion. If tools, credentials, hardware or data are unavailable, state the exact blocker and what remains unverified; do not claim work ran.
- Keep raw data immutable, record provenance and exclusions, and never expose credentials. Respect source access, licensing and rate limits.
- Report failures, negative findings and limitations. Do not assume deep learning will outperform Gradient Boosting. Ask for approval before changing the scientific scope, data period, target or mandatory models.

## 2. Research scope

Mandatory objective: predict actual electricity demand (MW) one hour into the future across European electricity zones using historical demand, calendar information, zone identifiers and meteorological information available at the forecast issuance time.

Only after the demand study and required deliverables are complete, consider solar generation, wind generation, market-price forecasting, multi-target learning or prospective evaluation. Price forecasting must target a price not already published at issuance. If only day-ahead prices are available, pre-publication prediction is a separate experiment. Do not let optional tasks delay core deliverables.

WeatherEnergy is an independently developed, pre-existing data collection/storage infrastructure. It may support access to historical data or prospective evaluation, but its development and maintenance are outside the module. New contributions are data preparation for research, feature engineering, model implementation and training, controlled experiments, leakage prevention, metrics and interpretation. Ensure the research workflow can be reproduced independently of WeatherEnergy; do not redesign its infrastructure.

## 3. Exactly three primary models

| Model | Role | Requirement |
|---|---|---|
| LightGBM | Only formal traditional baseline | Gradient Boosting regression on structured lag, calendar, weather and zone features |
| GRU | Deep Learning model 1 | Gated recurrent architecture for historical sequences |
| Encoder-only Transformer | Deep Learning model 2 | Self-attention over available historical sequences, direct scalar regression |

Do not implement LSTM, extra trained baselines, CNNs, hybrid models or another Transformer variant as a separate model family without explicit authorization. Local/global and weather/no-weather variants are controlled experiments within these three families, not additional primary model families. A trivial persistence calculation may be used solely as an optional diagnostic sanity check, not as a fourth formal model, trained baseline or required experiment.

Justification: LightGBM is a scalable, competitive structured-data benchmark; GRU uses fewer gates and, at equal dimensions, fewer recurrent-layer parameters than LSTM; Transformer offers a distinct attention-based mechanism for learning dependencies across a historical window. Comparing recurrent and attention-based approaches offers greater architectural contrast than comparing two closely related recurrent models. These are design motivations, not evidence of superiority on this dataset. Verify any external empirical claims against their original publications before citing them.

## 4. Data sources and approved historical scope

Use ENTSO-E Transparency Platform (https://transparency.entsoe.eu/) for actual total load, zone identifiers and timestamps. Official load forecasts may be collected for context and availability checks. Generation and market prices are optional extension targets, not prerequisites for the demand study.

Use Open-Meteo Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api) for historical weather observations and Historical Forecast API (https://open-meteo.com/en/docs/historical-forecast-api) for archived meteorological forecasts where available. Candidate variables: temperature, relative humidity, wind speed, solar radiation. Verify actual archive coverage, issue times and availability using official documentation. Never treat a historical forecast archive as automatically point-in-time safe; if issue-time provenance cannot be established, exclude those future-valid-time features from strict experiments and document the reason. Historical observed weather may be used only when available by issuance.

| Parameter | Fixed planned scope |
|---|---|
| Historical period | January 2019 – November 2026 inclusive |
| Candidate coverage | 30–40 European electricity zones |
| Modeling resolution | Hourly |
| Potential volume | Approximately 2.0–2.8 million zone-hour records (estimate only) |
| Primary target | Actual electricity demand, MW |
| Horizon | One hour ahead from forecast issuance |
| Training targets | 2019–2024 |
| Validation targets | 2025 |
| Test targets | January–November 2026 |

Some ENTSO-E series have histories since 2015 and native 15-, 30- or 60-minute resolutions. Do not extend the approved target period or fabricate missing native measurements. Actual volume and final zones must follow a verified audit, not the estimated count.

## 5. Full data acquisition and utilization

Create a candidate-zone inventory with actual zone codes, validity periods, coverage, boundary changes and source mappings. Attempt retrieval for all candidate zones over the entire approved period. Handle historical zone changes explicitly; do not conflate countries with bidding zones or double-count overlapping zones. Record every failed or incomplete request. Do not arbitrarily choose only a few countries, cap records, downsample or skip dates to save compute.

Use all eligible training, validation and test samples within their respective partitions. Global models use all eligible zones; each local model uses all eligible observations of its zone. Every final training epoch must cover the complete eligible training sample set (no silently dropped final batches or permanent random subsets). Shuffling training batches after chronological splitting is allowed. For tree models, internal algorithmic sampling may be tuned only if documented and the complete eligible training dataset remains available to the fitting procedure. Use lazy sliding windows, efficient batching, Parquet, caching and GPU acceleration where available; avoid materializing redundant large window arrays. If resources are limited, reduce model width, depth, tuning budget or optional experiments before considering a scope change.

A record can be ineligible because its target is missing/invalid, required history is absent, forecast issuance cannot be verified, or predefined quality/coverage conditions fail. No arbitrary exclusions, no fabricated target values, no interpolated ground truth in evaluation. Preserve valid demand records even when weather is missing; use documented masks or causal treatments, or evaluate a separate weather-eligible cohort. For comparisons report both each model's full eligible cohort and the common aligned cohort where they differ. Record raw, unique, cleaned, excluded, sample-eligible and partition counts by zone, source, period and exclusion reason; reconcile counts and distinguish observations from supervised windows.

## 6. Acquisition and storage implementation

Implement resumable, configurable collection scripts with environment-based authentication, chunking/pagination, rate-limit compliance, retries/backoff, caching, duplicate prevention, structured logs, schema checks and data provenance. Verify source APIs and access permissions first. Preserve source files exactly as received; maintain separate raw, interim, cleaned and model-ready layers. Use Parquet for large processed tables. Record retrieval timestamps, source endpoint, request coverage, zone codes, units, archive issue/valid timestamps, dataset versions and checksums/manifests. Never commit secrets or bypass provider limits.

## 7. Data audit and exploratory analysis

Produce a data-quality and coverage report: actual record counts; temporal and geographical coverage; expected vs observed timestamps; missingness by variable/zone/period; duplicates and conflicting observations; native frequencies; units; irregular intervals; weather availability and mapping quality; invalid values and plausible extremes. Analyze demand distribution, daily/weekly/annual seasonality, trends, structural changes, autocorrelation, peak hours, weather relationships and zone differences. Generate real-data charts and tables. Perform model-development EDA on training data, use validation for development decisions, and restrict test-period inspection before final evaluation to mechanical coverage/schema checks that cannot influence modeling choices. Record all findings and decisions.

## 8. Cleaning, harmonization and preprocessing

1. Validate schemas, source identifiers, timestamp semantics, units and quality flags; standardize names and types.
2. Normalize timestamps to UTC; handle daylight saving and ambiguous/missing local hours correctly. Retain local time for calendar features.
3. Resolve duplicates and conflicts with documented source-quality rules. Preserve a record of rejected values.
4. Harmonize native measurements to hourly resolution using their physical meaning. Aggregate interval-average MW by duration-weighted mean, not sum; flag incomplete hourly coverage. Do not invent finer-resolution observations.
5. Establish defensible weather-to-zone mappings (representative locations or documented spatial aggregation); handle time-varying zone definitions.
6. Detect outliers using physically justified rules and training-derived thresholds where applicable. Do not delete genuine extremes merely because they are difficult to forecast.
7. Quantify missing values. Use causal imputations, masks or exclusions according to predeclared rules. Never interpolate targets for evaluation or fill gaps using future information. Preserve gaps in the timeline; never treat non-consecutive rows as consecutive hours.
8. Fit learned preprocessing, scalers and encoders on training data only; apply frozen transformations to validation/test. Keep target scaling invertible and evaluate in MW.
9. Align point-in-time features, build contiguous supervised sequences where required, save processed artifacts and audit all transformations and row counts.

## 9. Features and point-in-time contract

Define forecast issue timestamp, target timestamp (issue + 1 hour), observation valid timestamp, availability/publication timestamp (or conservative documented assumption), and zone identifier. Fix the meaning of hourly interval labels before modeling. All inputs must be available by issuance. Account for actual load publication delays, revisions and weather forecast issuance; do not assume the latest timestamp is necessarily observable in real time. If precise historical publication timestamps are unavailable, document conservative lag assumptions and perform sensitivity analysis if feasible; distinguish retrospective backtests from fully verified real-time performance.

Candidate features: causal demand lags (1, 2, 3, 6, 12, 24, 48, 168 hours); trailing rolling mean, standard deviation, minimum and maximum; local hour/day/month/season/weekend, cyclical encodings and verified holidays; available historical weather and issue-aligned archived forecasts; zone identifiers or embeddings. Investigate history lengths 24, 48, 72 and 168 hours as resources permit. Only use lags that satisfy the availability contract. For each comparison fix the available information and context budget; LightGBM may flatten history into lag/statistic features while neural models use sequences. Document representation differences and target-hour known covariates.

## 10. Temporal splitting and mandatory leakage tests

Split by target timestamps using the fixed periods in section 4. No random observation splitting. Previous-split observations may provide causal history for later targets if available at issuance, but training windows may never include validation/test targets or future features. Fit preprocessing and feature-selection rules on permitted training data. Use validation results for tuning, early stopping and selection. Freeze all primary configurations before final test evaluation. Do not repeatedly inspect test scores and modify models afterward. Validation-period metrics are the preliminary results for 5 January; keep final test outcomes isolated until the final protocol is frozen.

Automate assertions for chronological non-overlap, target/feature alignment, issue/availability constraints, rolling-window direction, contiguous histories, weather archive matching, training-only preprocessing and prediction uniqueness. Test that modifying future values cannot alter earlier inputs. Prevent cross-zone window contamination and accidental target inclusion. Rolling backtests may supplement validation using only past data. If any test fails, fix the pipeline before training or reporting.

## 11. Implementation of LightGBM

Train a LightGBM regression model using structured causal lags, rolling statistics, calendar features, zone categories and available weather inputs. Use the complete eligible training dataset. Tune learning rate, leaves/depth, minimum leaf size, regularization and number of boosting rounds on validation, with early stopping. Use documented categorical handling and training-only feature transformations. Save the best configuration, fitted model and feature importance. Treat importance as descriptive, not causal. No second formal baseline.

## 12. Implementation of GRU and Transformer

GRU: use a unidirectional recurrent sequence encoder, zone conditioning where justified and a scalar regression head. Start with 1–2 layers, hidden size 64 or 128, dropout around 0.1 when applicable, Adam/AdamW, learning rate around 0.001. Tune on validation. GRU is the first neural model to implement and train.

Transformer: use a lightweight encoder-only network with input projection, positional/time encoding, multi-head self-attention, feed-forward blocks, residual connections/normalization and a direct scalar regression head. Start with 2 encoder layers, dimension 64 or 128, 4 heads, dropout around 0.1 and learning rate around 0.0003. No autoregressive decoder is required for one-hour scalar forecasting. Attention may span all tokens inside an entirely available historical window; use appropriate padding masks and causal masks if the design predicts multiple positions. Never expose future target information. Tune width, heads, depth, feed-forward dimension, sequence length and learning rate on validation.

These are starting values, not optimal settings or guaranteed performance. Use shared target semantics and comparable training information. Where target-hour weather/calendar values are available at issuance, condition all compared models on equivalent information. Validate tensor dimensions, masks, loss computation and inverse scaling before full runs.

## 13. Training and reproducibility

Use PyTorch for both neural models and LightGBM for the baseline; Python, NumPy, Pandas/Polars, scikit-learn, PyArrow, Matplotlib/Seaborn, Jupyter, Git and pytest are recommended. Pin dependency versions and record environment and hardware. Use configurable optimizers/losses (e.g. MAE or MSE, justified on validation), early stopping, checkpointing, device detection, numerical checks, deterministic seeds where feasible, and efficient batches (e.g. 256 as a starting point). Record actual sample counts per epoch, training/validation loss, best checkpoint, trainable parameter count, epochs, seed, runtime and peak memory where measurable. Repeat final neural training with multiple seeds when resources permit and report variability; disclose if only one seed was possible. Never claim bitwise reproducibility across hardware unless verified.

Predefine comparable tuning budgets and selection metrics (e.g. macro-average validation nMAE); document actual trial count, search space and compute for every family. Budget constraints may justify fewer trials, not cherry-picked test results or incomplete final training data. Save configs, checkpoints, logs, dataset version and commit ID for each run.

## 14. Research questions and prioritized experiments

- RQ1: How do GRU and Transformer compare for one-hour-ahead demand prediction?
- RQ2: Do either of the neural models outperform the LightGBM baseline?
- RQ3: Does weather information improve performance under equal availability and evaluation coverage?
- RQ4: Does shared global learning outperform local zone-specific learning?
- RQ5: How do errors vary across zones, seasons, hours and demand levels, and what are the computational trade-offs?

| ID | Experiment | Priority |
|---|---|---|
| EXP-01 | LightGBM baseline | Mandatory |
| EXP-02 | GRU forecasting | Mandatory |
| EXP-03 | Encoder-only Transformer forecasting | Mandatory |
| EXP-04 | With vs. without weather (controlled ablation) | High |
| EXP-05 | Local vs. global training (same model family and cohort) | High |
| EXP-06 | Historical sequence length sensitivity | Secondary |
| EXP-07 | Computational efficiency comparison | High |
| EXP-08 | Other targets / prospective evaluation | Optional |

Complete the three core global-model runs first. Then use validation to prioritize controlled variants; do not create a full Cartesian grid of every setting if resources are constrained. Every run must record objective, experiment ID, configuration, dataset/cohort version, features, seed, execution status, metrics, interpretation and limitations. Optional work cannot delay deliverables.

## 15. Fair comparison and final evaluation

Use the same forecast horizon, chronological splits, eligible evaluation timestamps/zone keys, issue-time information, metric definitions and comparable tuning budgets. Freeze primary and planned ablation configurations before final testing. For weather/no-weather comparisons evaluate on an identical weather-eligible cohort while separately reporting broader no-weather coverage. For local/global experiments evaluate exactly the same zones and timestamps; train local models on their own eligible history and the shared model on all eligible zones. Use the same aggregation rules and report compute differences. Architecture-specific feature representations are permitted, but explain differences. Do not present incompatible official forecast horizons as direct competitors or add an official forecast as a fourth formal model.

Mandatory metrics in original units: MAE (MW), RMSE (MW), nMAE and nRMSE. Predefine normalization: for zone z, divide MAE_z and RMSE_z by the mean actual load of its evaluated observations, multiply by 100 for percentage; flag nonpositive denominators. For directly compared models use exactly the same denominator and evaluation cohort. Report per-zone metrics, unweighted macro averages of normalized zone metrics, and pooled observation-weighted MAE/RMSE; explain differing weighting. Additional WAPE, relative improvement vs LightGBM (with denominator safeguards), inference/training duration and model parameters where meaningful. Record hardware, batch size and measurement conditions for timing. Report uncertainty across seeds or time-block resampling where feasible; no unsupported claims of significance.

Store timestamped predictions, actual measured targets, issue time, target time, zone, model ID, run ID and split. Ensure one prediction per expected key and independently recomputable metrics. Never evaluate on imputed targets.

## 16. Results analysis and figures

Analyze performance by zone, month/season, hour, peak/off-peak and extreme-demand events using predefined thresholds (training-derived where relevant). Discuss overfitting/underfitting, recurrence vs attention, weather ablation, local/global effects, computational cost, generalization, failures, data availability and limitations. Distinguish observed evidence from possible explanations; correlation and attention weights are not causal proof. Do not hide cases where LightGBM wins.

Generate actual-vs-predicted plots, comparison tables/charts, learning curves, residual distributions, zone-level comparisons, seasonal/hourly error plots and ablation figures where executed. Use actual stored predictions and metrics; label validation vs test clearly. Do not fill missing experiments with illustrative numbers. Report negative or inconclusive results honestly.

## 17. Repository and code quality

Use a modular, tested Python repository, for example:

```text
electricity-demand-forecasting/
  AGENTS.md                  # this master prompt
  README.md
  requirements.txt
  .env.example
  .gitignore
  configs/                   # data, lightgbm, gru, transformer, experiment settings
  data/{raw,interim,processed}/
  notebooks/                 # audit, EDA, preparation, LightGBM, GRU, Transformer, results
  src/{data,features,models,training,evaluation,utils}/
  scripts/                   # acquisition, preprocessing, training, evaluation, report exports
  tests/
  checkpoints/
  experiments/
  results/{metrics,predictions,figures}/
  reports/
  presentation/
  docs/
```

Keep reusable logic in modules; notebooks should import it and show scientific exploration. Do not commit secrets, restricted data, large raw files or oversized checkpoints. Provide environment setup, acquisition/reproduction commands, configurable paths, data licenses and artifact manifests. Test schema/units, timezone alignment, duplicates, missing values, contiguous windows, causal features, splits, model dimensions, checkpoints, metric calculations and prediction alignment. Run smoke tests before full jobs. Record actual test output; do not label unexecuted tests as passing.

## 18. Official academic requirements and deadlines

Minimum requirements: at least one deep learning model; train and evaluate on a real public or collected dataset; provide performance metrics and comparison; deliver report, code and presentation. Our scope intentionally uses two neural models and one formal baseline.

| Deliverable | Official deadline | Required content |
|---|---|---|
| Project proposal | 15 December 2026 (already passed as of revision) | One page: topic, dataset, problem statement, planned method |
| Progress check | 5 January 2027 | Dataset prepared, baseline model, first real results |
| Final report | 15 January 2027 | 6–10 pages |
| Code submission | 15 January 2027 | Notebook or GitHub |
| Final presentation | 18–23 January 2027 | 10–15 minutes |

The four-page detailed proposal is an internal/extended research specification, not a replacement for the professor's one-page submission. The professor approved the earlier topic; the new model scope is a refinement, not a separately confirmed approval. Keep the one-page proposal synchronized and inform the professor of the refinement if needed.

Progress-check acceptance: real dataset and coverage manifest; cleaning/EDA outputs; fixed chronological splits and leakage tests; fitted LightGBM and real validation metrics, prediction plots and known limitations; GRU preliminary results only if actually completed. Final test data remains locked. Provide a remaining-work plan.

Final report: abstract; motivation/problem; verified related work; dataset and cleaning; LightGBM/GRU/Transformer methodology; fair protocol and leakage prevention; results; interpretation, limitations, conclusion and references. Use real tables/figures and verified original publications; no invented authors, DOIs or citations. Clearly distinguish WeatherEnergy from module contributions and acknowledge AI assistance as required by the institution. Respect 6–10 pages.

Code submission: complete source/notebooks or GitHub, setup and data acquisition commands, configs, seeds, dependencies, tests, training/evaluation scripts, result files and artifact/reproduction instructions. A reviewer must be able to reproduce the workflow without access to this conversation.

Presentation: 10–15 minutes, emphasizing problem, real dataset, preprocessing, architectures, fair comparison, leakage controls, actual findings, trade-offs, limitations and conclusion. Prepare slides, speaker notes and anticipated questions. Avoid lengthy infrastructure description. Student must be able to explain and defend the implementation and results.

## 19. Execution order and schedule

Suggested planning targets, not guarantees: 26–30 December: initialize, verify API access, collect, audit and clean; 31 December–2 January: features, splits, leakage tests and LightGBM; 3–5 January: validation results and progress submission, initial GRU if feasible; 6–10 January: GRU and Transformer tuning/full runs; 11–12 January: prioritized controlled comparisons, frozen final test and interpretation; 13–15 January: finalize report and reproducible code; 16–17 January: slides/rehearsal; 18–23 January: presentation. Adjust for actual availability/compute, protecting the core experiments and official deadlines. Do not claim background execution or future delivery; run available tasks in the current session and provide exact resumable commands for remaining tasks.

Gate sequence: (1) repository/access verified; (2) complete attempted acquisition + coverage audit; (3) cleaning/features/splits/leakage tests; (4) LightGBM validation results + progress checkpoint; (5) GRU and Transformer validated and trained; (6) priority ablations where feasible; (7) freeze configs and evaluate final holdout; (8) scientific analysis; (9) report/code/presentation; (10) optional extensions. Do not advance past failed prerequisites without documenting and resolving them.

## 20. Agent behavior and persistent evidence

Inspect current repository and approved proposal before editing. Create or update PROJECT_STATUS.md, DATA_AUDIT.md, EXPERIMENT_LOG.md, DECISIONS.md and LIMITATIONS.md (plus this AGENTS.md/PROJECT_SPECIFICATION.md). At each phase record completed work, files modified, actual commands/results, tests, data counts, blockers, risks and next action. Preserve working implementations; remove stale LSTM/extra-baseline references from active code/configs/docs without deleting existing historical artifacts or raw data. Ask before destructive changes or scope deviations. Verify official API/library documentation when needed. Provide concrete executable commands when execution is unavailable. Never mark a task complete from generated code alone.

## 21. Definition of done

Project completion requires: real data acquired for the full attempted scope and audited; complete eligible samples used in correct splits; preprocessing and exclusion accounting verified; leakage tests passed; LightGBM, GRU and encoder-only Transformer trained and compared on actual data; frozen test metrics and aligned predictions saved; scientific analysis with limitations; all official deliverables produced and reproducible code documented. High-priority ablations should be completed if feasible; explicitly report omissions and why. The professor's minimum of one neural model is a fallback academic floor, not permission to silently abandon the agreed two-model scope. If a mandatory model is blocked, report it and seek approval for a revised scope.

**Start now:** inspect the repository, current proposal, credentials availability and hardware; reconcile the model scope; produce the actual status and data-acquisition plan; begin the first executable phase. Scientific correctness, full eligible real data and defensible results take precedence over impressive metrics or unnecessary model complexity.
