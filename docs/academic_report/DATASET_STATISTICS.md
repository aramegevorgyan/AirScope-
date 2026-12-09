# Dataset statistics

Historical window, 29 July 2024 through 28 November 2026; units µg/m³. Variance is in squared units.

| street | location_id | sensor_id | first_hour | last_hour | n | mean | median | std | variance | minimum | maximum | q1 | q3 | iqr | skew | tukey_flags | peak_date |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Aram | 2960639 | 10141051 | 2024-07-31 00:00:00+04:00 | 2026-11-28 22:00:00+04:00 | 443 | 34.73 | 20.50 | 33.24 | 1104.57 | 6.87 | 227.95 | 14.48 | 43.57 | 29.08 | 2.44 | 37 | 2026-02-01 |
| Rubinyants | 2960665 | 10141046 | 2024-07-31 00:00:00+04:00 | 2026-11-28 23:00:00+04:00 | 451 | 29.56 | 16.95 | 27.72 | 768.34 | 5.11 | 202.79 | 13.06 | 37.06 | 24.00 | 2.49 | 37 | 2026-01-31 |
| Arshakunyats | 2960645 | 10141068 | 2024-07-31 00:00:00+04:00 | 2026-11-28 23:00:00+04:00 | 452 | 37.54 | 20.35 | 38.35 | 1471.07 | 6.08 | 281.76 | 14.37 | 49.47 | 35.11 | 2.41 | 37 | 2026-02-02 |

| street | matched_rows | invalid_timestamps | wrong_units | nonfinite | negative | exact_duplicates | conflict_rows | conflict_timestamps | retained_records | valid_hours | expected_hours | zero_days | incomplete_days | complete_days | coverage_percent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Aram | 45557 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45557 | 14453 | 20472 | 2 | 408 | 443 | 70.60 |
| Rubinyants | 45373 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45373 | 14419 | 20472 | 4 | 398 | 451 | 70.43 |
| Arshakunyats | 45119 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45119 | 14418 | 20472 | 3 | 398 | 452 | 70.43 |

Raw examples before filtering

| timestamp | units | value | source_file | street |
|---|---|---|---|---|
| 2024-07-31T00:55:02+04:00 | µg/m³ | 7.42 | location-2960639-20240731.csv.gz | Aram |
| 2024-07-31T00:37:36+04:00 | µg/m³ | 8.14 | location-2960639-20240731.csv.gz | Aram |
| 2024-07-31T00:20:10+04:00 | µg/m³ | 8.77 | location-2960639-20240731.csv.gz | Aram |
| 2024-07-31T01:02:02+04:00 | µg/m³ | 6.16 | location-2960665-20240731.csv.gz | Rubinyants |
| 2024-07-31T00:44:50+04:00 | µg/m³ | 7.47 | location-2960665-20240731.csv.gz | Rubinyants |
| 2024-07-31T00:27:33+04:00 | µg/m³ | 8.33 | location-2960665-20240731.csv.gz | Rubinyants |
| 2024-07-31T01:01:35+04:00 | µg/m³ | 7.74 | location-2960645-20240731.csv.gz | Arshakunyats |
| 2024-07-31T00:44:09+04:00 | µg/m³ | 8.42 | location-2960645-20240731.csv.gz | Arshakunyats |
| 2024-07-31T00:26:38+04:00 | µg/m³ | 7.22 | location-2960645-20240731.csv.gz | Arshakunyats |

## Storage and predictors

| name | definition | source | availability | purpose | limitation |
|---|---|---|---|---|---|
| persistence_ug_m3 | Mean of eligible issue-day hours | Clarity hourly | Intervals ended by 22:00; ≥17 hours | Current level and baseline | Coverage can omit high hours |
| hours_through_22 | Count of observed eligible hours | Clarity hourly | At snapshot | Input completeness | Count does not reveal which hours are absent |
| pm25_lag_1d | Daily mean on t−1 | Clarity daily | Prior midnight | Recent history | Null below 18 hours |
| pm25_lag_2d | Daily mean on t−2 | Clarity daily | Prior midnight | Recent history | Null below 18 hours |
| pm25_lag_7d | Daily mean on t−7 | Clarity daily | Prior midnight | Recent history | Null below 18 hours |
| pm25_past_7d_mean | Mean of available daily means on t−7 through t−1 | Clarity daily | Prior midnight; ≥3 valid days | Smooth background | Unequal contributing dates |
| valid_days_past_7d | Number of qualifying dates among t−7,…,t−1 | Clarity daily | Prior midnight | Window support | Coverage may change seasonally |
| target_season_sin | sin(2π(j−1)/N), target ordinal j, year length N | Calendar | Known at issue | Annual periodicity | Smooth fixed annual cycle |
| target_season_cos | cos(2π(j−1)/N) | Calendar | Known at issue | Complementary phase | Phase is not weather |
| target_is_weekend | 1 if target weekday is Saturday/Sunday, else 0 | Calendar | Known at issue | Day type | No holiday/event calendar |

[Full column definitions, declared SQL types, table dimensions and raw fields](tables/data_dictionary.csv). Daily gaps are enumerated in [daily_gaps.csv](tables/daily_gaps.csv). Temporal fields are dates or instants, identifiers and split roles are categorical, the outcome and concentrations are numeric.
