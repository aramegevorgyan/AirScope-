# Temporal Grid Search

# Analysis protocol, recorded before the searches

Keep the original station-specific train/validation/test assignments and all ten predictors. The public listing includes dates after 28 November 2026. Reserve every eligible target from 29 November through 8 December (last complete local day at collection) as a later temporal evaluation. Do not inspect those outcomes for EDA or model selection. This remains retrospective. Require a historical feature/target parity check before using newly downloaded records for later outcomes.

Search two tree families per station: random forest (200 trees; depth 3/5; minimum leaf 2/8; feature fraction 0.5/1.0), and histogram boosting (150 iterations; learning rate 0.03/0.05; 7/15 leaves; L2 0/1; minimum leaf 15; early stopping disabled). Three expanding training folds per grid, seed 42, single worker. Purge by label completion timestamp relative to the first forecast in the next fold. Rank by mean negative absolute error with nonnegative forecasts. Keep linear regression and persistence in final validation selection; ties favor the simpler candidate in declaration order. Fit candidates on training rows only, retain the validation winner, and score it unchanged on both historical and later dates. Repeated inspection of the original test period limits its evidentiary value. No weather, resampling of missing targets or test-guided adjustment.

| street | model | settings | CV MAE | SD | CV RMSE | CV R² |
|---|---|---|---|---|---|---|
| Aram | Histogram gradient boosting | {'l2_regularization': 1.0, 'learning_rate': 0.03, 'max_leaf_nodes': 7} | 20.09 | 10.67 | 27.30 | -0.17 |
| Aram | Random forest | {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2} | 13.99 | 10.32 | 19.80 | 0.37 |
| Arshakunyats | Histogram gradient boosting | {'l2_regularization': 0.0, 'learning_rate': 0.03, 'max_leaf_nodes': 7} | 17.92 | 15.87 | 23.10 | -0.09 |
| Arshakunyats | Random forest | {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2} | 15.53 | 13.71 | 21.01 | 0.03 |
| Rubinyants | Histogram gradient boosting | {'l2_regularization': 1.0, 'learning_rate': 0.03, 'max_leaf_nodes': 15} | 12.50 | 10.26 | 16.92 | 0.23 |
| Rubinyants | Random forest | {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2} | 11.16 | 8.62 | 15.41 | 0.39 |

## Expanding folds

| street | fold | train_first | train_last | label_end | first_issue | score_first | score_last | train_n | score_n |
|---|---|---|---|---|---|---|---|---|---|
| Aram | 1 | 2024-08-01 | 2024-11-06 | 2024-11-07 00:00:00+04:00 | 2024-11-07 23:00:00+04:00 | 2024-11-08 | 2025-01-24 | 58 | 59 |
| Aram | 2 | 2024-08-01 | 2025-01-24 | 2025-01-25 00:00:00+04:00 | 2025-01-30 23:00:00+04:00 | 2025-01-31 | 2025-08-13 | 118 | 59 |
| Aram | 3 | 2024-08-01 | 2025-08-12 | 2025-08-13 00:00:00+04:00 | 2025-08-13 23:00:00+04:00 | 2025-08-14 | 2025-12-28 | 176 | 59 |
| Rubinyants | 1 | 2024-08-04 | 2024-11-05 | 2024-11-06 00:00:00+04:00 | 2024-11-06 23:00:00+04:00 | 2024-11-07 | 2025-01-03 | 52 | 53 |
| Rubinyants | 2 | 2024-08-04 | 2025-01-02 | 2025-01-03 00:00:00+04:00 | 2025-01-03 23:00:00+04:00 | 2025-01-04 | 2025-08-07 | 105 | 53 |
| Rubinyants | 3 | 2024-08-04 | 2025-08-06 | 2025-08-07 00:00:00+04:00 | 2025-08-07 23:00:00+04:00 | 2025-08-08 | 2025-11-21 | 158 | 53 |
| Arshakunyats | 1 | 2024-08-03 | 2024-11-05 | 2024-11-06 00:00:00+04:00 | 2024-11-06 23:00:00+04:00 | 2024-11-07 | 2024-12-30 | 52 | 51 |
| Arshakunyats | 2 | 2024-08-03 | 2024-12-29 | 2024-12-30 00:00:00+04:00 | 2024-12-30 23:00:00+04:00 | 2024-12-31 | 2025-07-17 | 103 | 51 |
| Arshakunyats | 3 | 2024-08-03 | 2025-07-16 | 2025-07-17 00:00:00+04:00 | 2025-07-17 23:00:00+04:00 | 2025-07-18 | 2025-10-14 | 154 | 51 |

The score columns in grid_search.csv use scikit-learn’s maximization convention. Negate the MAE and RMSE columns for error units. Equal fold weights give each scored period one vote. For irregular dates, equal row counts span different calendar durations. The CV metrics for tuned winners reuse the search folds and are subject to selection optimism.
