# Development forecast protocol

The forecast predicts interval-average MW for the hour starting at `t` and is issued at `t − 1h`. Load intervals are labeled by their start. A load interval `s` is eligible as an input only if `s + 1h + recorded delay ≤ t − 1h`. The extra hour after `s` accounts for the interval's duration.

## Publication and available inputs

| Zone group | Load delay after interval end | Basis |
| --- | ---: | --- |
| DK1, DK2, EE, ES, NO1–NO5 and PL | 1 hour | Published initial deadline and source notes reporting stable values after publication. |
| Italian geographic zones | 42 days | Published D+40 finalization rule with a two-day buffer for local calendar timing. |
| Remaining candidates | 120 days | Conservative analysis assumption for zones with revisions at settlement or an unknown completion schedule. |

The 120-day delay is a declared assumption. The archive supplies document-level metadata rather than per-observation publication vintages. Report the limits of these retrospective comparisons and run a validation-only lag sensitivity if feasible. [ENTSO-E publication and revision notes](https://transparencyplatform.zendesk.com/hc/en-us/articles/16647979768084-Actual-Total-Load-Day-ahead-Per-Bidding-Zone-6-1-A-6-1-B)

The three global model families share calendar inputs, the same cutoff per zone, a contiguous 48-hour context ending at that cutoff, and an optional load value 168 hours before it. LightGBM receives explicit lag values and trailing 24- and 48-hour statistics. The neural sequence models may consume the full 48-hour context with missingness masks. The same target-hour calendar and weekly anchor are available to each architecture. These settings are the initial compute-conscious protocol, to be evaluated using 2025.

The GRU encodes the history in hourly order. The Transformer concatenates the features and validity flags for four consecutive hours before each learned token projection. Its 12 history tokens and summary token pass through two encoder layers with learned positional encodings. Unavailable hours are zeroed before projection, and an attention mask excludes groups with no available hours. Both models receive the zone embedding, known target calendar, and a mask for the weekly anchor. Training batches gather past rows on demand and retain the final partial batch.

## Planned validation controls

For the local versus global LightGBM comparison, fix boosting rounds, learning rate, tree settings and seed to the selected global configuration. Fit one local model per training zone on its entire eligible history. The zone predictor is constant within each local fit. Compare aggregate local forecasts and the global forecasts using exactly the same 2025 keys, measured demand and metric definitions. Record every zone's training count and fit time, plus aggregate inference time. The comparison measures this fixed configuration's response to pooling and shares its validation selection with the global baseline.

For the deployment cost comparison, separate total search cost, selected-trial training time and prediction cost. Compare prediction on the common cohort after loading the checkpoints, using the same CPU host and thread count. Report any setup and batching differences alongside the durations.

The revised development run budgets two trials per neural family and two complete epochs per trial. The original interrupted GRU run showed the cost of full-cohort training on the two-core CPU. The revised cap was set before fitting on the source-quality-reviewed snapshot and applies to both neural families. Each epoch still includes the complete eligible training set.

The observed ERA5 archive supports the descriptive analysis. The primary development feature set uses time-aligned load and known calendar inputs. The weather ablation requires a source that establishes that covariates reached users by issue time.

## Split, scaling and eligible samples

- Retain one row per zone-hour on the regular UTC timeline. Exclude invalid or absent targets from fitting and scoring. Preserve valid targets when historical inputs are missing, using missing load fields or masked sequence positions.
- Normalize load and target by each zone's positive training-period median. Write those medians to the versioned feature manifest and invert the transform for evaluation in MW.
- Development artifacts are built from train and validation files. Validation features can use earlier training observations if the zone and geography match and the declared delay permits them. Prevent context from crossing the Italian regime boundary.
- Tune and early stop on 2025 only. Select using mean zone nMAE across the common eligible validation cohort. Save all forecast keys, settings and denominators. Use the holdout after configuration freeze and the planned late-Italy snapshot refresh.

## Method references

- Ke et al. (2017) introduce LightGBM and its tree-training optimizations. This study uses the GBDT objective and declares its bin construction settings and full fitting cohort. [NeurIPS proceedings](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- Cho et al. (2014) introduce the recurrent unit with reset and update gates. The forecasting model uses a unidirectional encoder and a scalar regression head. [EMNLP proceedings](https://aclanthology.org/D14-1179/)
- Vaswani et al. (2017) introduce the Transformer. The forecasting model uses its encoder mechanism and positional information with a direct regression head. [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
- Hong, Pinson and Fan (2014) describe the GEFCom2012 hierarchical load forecasting track and its publicly released benchmark data. The present experiment uses European bidding zones and a one-hour forecast horizon. [International Journal of Forecasting](https://doi.org/10.1016/j.ijforecast.2013.07.001)
- Montero-Manso and Hyndman (2021) formalize the distinction between fitting series individually and fitting them jointly, and discuss the predictive trade-offs. Their results motivate measuring the effect of pooling directly on the electricity demand cohort. [International Journal of Forecasting](https://doi.org/10.1016/j.ijforecast.2021.03.004)
- Hong and Fan (2016) review electricity load forecasting methods and evaluation. The present study evaluates point forecasts of one-hour-ahead load. [International Journal of Forecasting](https://doi.org/10.1016/j.ijforecast.2015.11.011)
