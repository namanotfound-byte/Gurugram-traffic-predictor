# Forecast model evaluation

_Generated 2026-12-14T19:57:17+00:00 by `tools/evaluate_forecast.py`._

_Note: the headline figures quoted in the README, the site and the viva notes (77.9% label agreement, 88.1% hour-ranking) come from the main evaluation run of 2026-10-15; this weekly automatic re-check is recomputed each run and can differ from them by about 0.1 point._

## Holdout split (time-based, last 20% of distinct days)

- Train rows: **17980** (2026-08-16 .. 2026-10-03)
- Test rows: **2218** (2026-10-04 .. 2026-10-15)
- Distinct calendar days in table: **61**

## Shipped artifact

- Path: `models/forecast_residual_gbt.joblib`
- Model type: **GBT**
- Dwarka corridor override (id 4): **yes**
- Trained at (artifact): 2026-11-16T10:37:21.739394
- Production fit rows: **20198** (all rows after holdout validation)
- Artifact skill_score: 0.5425

## Test-set metrics (recomputed this run)

- Baseline MAE (bootstrap vs observed): **0.1007**
- Model MAE (baseline + residual vs observed): **0.0461**
- Skill = 1 - model_MAE/baseline_MAE: **0.5425**
- Label agreement (exact): **78.0%** (n=2218)
- Hour-ranking pairwise concordance (corridor+date groups, n=154): **88.2%** (2279/2585 pairs)

## Feature importances (shipped model)

- `hour_sin`: 0.5468
- `lag_prior_idx`: 0.1604
- `hour_cos`: 0.1176
- `incident_total_delay_s`: 0.0555
- `road_class_enc`: 0.0490
- `lag_week_idx`: 0.0258
- `nearest_incident_m`: 0.0148
- `corridor_id`: 0.0101
- `is_weekend`: 0.0101
- `temperature_c`: 0.0055
- `incident_count`: 0.0023
- `days_to_nearest_holiday`: 0.0009
- `incident_max_magnitude`: 0.0003
- `visibility_m`: 0.0003
- `is_holiday_i`: 0.0003
- `incident_data_known`: 0.0002
- `has_road_closure_i`: 0.0001
- `rain_last_3h`: 0.0000
- `is_festival_period_i`: 0.0000
- `is_month_end_i`: 0.0000
- `precipitation_mm`: 0.0000
- `is_raining_i`: 0.0000
- `low_visibility_i`: 0.0000
- `has_jam_i`: 0.0000
