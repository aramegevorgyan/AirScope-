# Forecasting results

| street | original | original_mae | selected | valid_mae | train_mae | cv_mae | historical_mae | historical_rmse | persistence_mae | n | later_n | later_mae |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Aram | Histogram gradient boosting | 3.32 | Linear regression | 21.10 | 8.37 | 16.68 | 3.76 | 5.91 | 3.11 | 28 | 3 | 47.93 |
| Rubinyants | Random forest | 3.28 | Random forest | 15.36 | 4.21 | 11.16 | 3.28 | 5.86 | 3.39 | 46 | 3 | 17.99 |
| Arshakunyats | Random forest | 15.44 | Persistence | 23.82 | 8.29 | 9.51 | 10.85 | 20.92 | 10.85 | 45 | 1 | 70.15 |

## Matched historical comparisons

| street | model | old_mae | new_mae | old_rmse | new_rmse | new_minus_baseline |
|---|---|---|---|---|---|---|
| Aram | Persistence | 3.11 | 3.11 | 5.74 | 5.74 | 0.00 |
| Aram | Linear regression | 3.76 | 3.76 | 5.91 | 5.91 | 0.65 |
| Aram | Random forest | 2.84 | 2.99 | 5.03 | 5.01 | -0.12 |
| Aram | Histogram gradient boosting | 3.32 | 3.07 | 4.99 | 5.10 | -0.04 |
| Rubinyants | Persistence | 3.39 | 3.39 | 5.27 | 5.27 | 0.00 |
| Rubinyants | Linear regression | 4.29 | 4.29 | 6.02 | 6.02 | 0.90 |
| Rubinyants | Random forest | 3.28 | 3.28 | 5.75 | 5.86 | -0.11 |
| Rubinyants | Histogram gradient boosting | 3.73 | 3.74 | 7.30 | 7.27 | 0.35 |
| Arshakunyats | Persistence | 10.85 | 10.85 | 20.92 | 20.92 | 0.00 |
| Arshakunyats | Linear regression | 10.88 | 10.88 | 22.77 | 22.77 | 0.03 |
| Arshakunyats | Random forest | 15.44 | 16.41 | 37.34 | 40.64 | 5.55 |
| Arshakunyats | Histogram gradient boosting | 18.02 | 17.66 | 43.75 | 42.57 | 6.81 |

Negative new_minus_baseline indicates lower historical MAE than persistence. All four candidates at a station share evaluation dates. [All splits, errors and R²](tables/scores.csv).

## Event evidence

| street | case | date | measured | forecast | residual | persistence | original_forecast | original_minus_baseline_abs_error | sum_original_minus_baseline | dates_original_worse |
|---|---|---|---|---|---|---|---|---|---|---|
| Aram | highest observation | 2026-11-28 | 63.59 | 39.02 | 24.57 | 37.31 | 43.95 | -6.63 | 5.95 | 17 |
| Aram | largest current miss | 2026-11-28 | 63.59 | 39.02 | 24.57 | 37.31 | 43.95 | -6.63 | 5.95 | 17 |
| Aram | largest original disadvantage | 2026-09-27 | 21.02 | 19.39 | 1.63 | 21.14 | 17.52 | 3.38 | 5.95 | 17 |
| Rubinyants | highest observation | 2026-11-28 | 80.10 | 48.21 | 31.89 | 56.33 | 49.35 | 6.99 | -5.27 | 20 |
| Rubinyants | largest current miss | 2026-11-28 | 80.10 | 48.21 | 31.89 | 56.33 | 49.35 | 6.99 | -5.27 | 20 |
| Rubinyants | largest original disadvantage | 2026-11-28 | 80.10 | 48.21 | 31.89 | 56.33 | 49.35 | 6.99 | -5.27 | 20 |
| Arshakunyats | highest observation | 2026-02-02 | 281.76 | 212.31 | 69.45 | 212.31 | 102.26 | 110.04 | 206.50 | 25 |
| Arshakunyats | largest current miss | 2026-02-03 | 205.25 | 283.02 | -77.77 | 283.02 | 102.21 | 25.27 | 206.50 | 25 |
| Arshakunyats | largest original disadvantage | 2026-02-02 | 281.76 | 212.31 | 69.45 | 212.31 | 102.26 | 110.04 | 206.50 | 25 |
