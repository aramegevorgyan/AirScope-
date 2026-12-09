# Figure index

- [Aram · distribution of qualifying daily means](figures/Aram_distribution.png) · 03_explore_data.ipynb. The median is 20.50 µg/m³ and the mean is 34.73. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

- [Aram · pollution and data availability](figures/Aram_coverage.png) · 03_explore_data.ipynb. 443 of 853 calendar days qualify. The largest daily mean was 227.95 µg/m³ on 2026-02-01. The blank intervals restrict both training and evaluation.

- [Aram · time-of-day and calendar profiles](figures/Aram_calendar.png) · 03_explore_data.ipynb. The largest hourly average occurs at 21:00 local time. The monthly means range from 13.06 to 78.49 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.

- [Aram · earlier measurements versus next-day pollution](figures/Aram_lags.png) · 03_explore_data.ipynb. Pearson correlation with the target is 0.71 for the one-day issue-relative lag and 0.42 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.

- [Aram · feature dependence and autocorrelation](figures/Aram_correlations.png) · 03_explore_data.ipynb. At a one-day calendar displacement the measured series has autocorrelation 0.88. The cutoff mean and target have r=0.85. This motivates testing persistence alongside the learned models.

- [Rubinyants · distribution of qualifying daily means](figures/Rubinyants_distribution.png) · 03_explore_data.ipynb. The median is 16.95 µg/m³ and the mean is 29.56. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

- [Rubinyants · pollution and data availability](figures/Rubinyants_coverage.png) · 03_explore_data.ipynb. 451 of 853 calendar days qualify. The largest daily mean was 202.79 µg/m³ on 2026-01-31. The blank intervals restrict both training and evaluation.

- [Rubinyants · time-of-day and calendar profiles](figures/Rubinyants_calendar.png) · 03_explore_data.ipynb. The largest hourly average occurs at 19:00 local time. The monthly means range from 11.05 to 60.57 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.

- [Rubinyants · earlier measurements versus next-day pollution](figures/Rubinyants_lags.png) · 03_explore_data.ipynb. Pearson correlation with the target is 0.71 for the one-day issue-relative lag and 0.35 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.

- [Rubinyants · feature dependence and autocorrelation](figures/Rubinyants_correlations.png) · 03_explore_data.ipynb. At a one-day calendar displacement the measured series has autocorrelation 0.87. The cutoff mean and target have r=0.86. This motivates testing persistence alongside the learned models.

- [Arshakunyats · distribution of qualifying daily means](figures/Arshakunyats_distribution.png) · 03_explore_data.ipynb. The median is 20.35 µg/m³ and the mean is 37.54. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

- [Arshakunyats · pollution and data availability](figures/Arshakunyats_coverage.png) · 03_explore_data.ipynb. 452 of 853 calendar days qualify. The largest daily mean was 281.76 µg/m³ on 2026-02-02. The blank intervals restrict both training and evaluation.

- [Arshakunyats · time-of-day and calendar profiles](figures/Arshakunyats_calendar.png) · 03_explore_data.ipynb. The largest hourly average occurs at 21:00 local time. The monthly means range from 11.85 to 83.06 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.

- [Arshakunyats · earlier measurements versus next-day pollution](figures/Arshakunyats_lags.png) · 03_explore_data.ipynb. Pearson correlation with the target is 0.76 for the one-day issue-relative lag and 0.50 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.

- [Arshakunyats · feature dependence and autocorrelation](figures/Arshakunyats_correlations.png) · 03_explore_data.ipynb. At a one-day calendar displacement the measured series has autocorrelation 0.90. The cutoff mean and target have r=0.89. This motivates testing persistence alongside the learned models.

- [Aram, Rubinyants and Arshakunyats · matched measurements](figures/shared_dates.png) · 03_explore_data.ipynb. All three have qualifying observations on 372 common dates. Shared-date medians (µg/m³): Aram 21.19, Rubinyants 17.57, Arshakunyats 21.65. A difference in concentrations does not measure forecast error.

- [Aram · original and current models](figures/Aram_performance.png) · 09_evaluation_and_reporting.ipynb. Validation selects Linear regression. Its historical test MAE is 3.76 versus 3.11 µg/m³ for persistence. The lowest test MAE belongs to Random forest; test rank did not determine selection.

- [Aram · validation-selected model diagnostics](figures/Aram_errors.png) · 09_evaluation_and_reporting.ipynb. Mean signed residual is 1.21 µg/m³. The largest absolute miss is 24.57 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.

- [Aram · sensitivity across temporal folds](figures/Aram_search.png) · 09_evaluation_and_reporting.ipynb. The best tree candidate has mean fold MAE 13.99 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.

- [Aram · validation permutation importance](figures/Aram_importance.png) · 09_evaluation_and_reporting.ipynb. The largest observed increase is 12.22 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.

- [Aram · monthly error and computational cost](figures/Aram_monthly_cost.png) · 09_evaluation_and_reporting.ipynb. Monthly groups contain 1–15 scored days. The forest search took 2.40 s on this machine. Differences in monthly error may reflect changing coverage.

- [Rubinyants · original and current models](figures/Rubinyants_performance.png) · 09_evaluation_and_reporting.ipynb. Validation selects Random forest. Its historical test MAE is 3.28 versus 3.39 µg/m³ for persistence. The lowest test MAE belongs to Random forest; test rank did not determine selection.

- [Rubinyants · validation-selected model diagnostics](figures/Rubinyants_errors.png) · 09_evaluation_and_reporting.ipynb. Mean signed residual is 0.31 µg/m³. The largest absolute miss is 31.89 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.

- [Rubinyants · sensitivity across temporal folds](figures/Rubinyants_search.png) · 09_evaluation_and_reporting.ipynb. The best tree candidate has mean fold MAE 11.16 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.

- [Rubinyants · validation permutation importance](figures/Rubinyants_importance.png) · 09_evaluation_and_reporting.ipynb. The largest observed increase is 15.64 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.

- [Rubinyants · monthly error and computational cost](figures/Rubinyants_monthly_cost.png) · 09_evaluation_and_reporting.ipynb. Monthly groups contain 1–18 scored days. The forest search took 2.32 s on this machine. Differences in monthly error may reflect changing coverage.

- [Arshakunyats · original and current models](figures/Arshakunyats_performance.png) · 09_evaluation_and_reporting.ipynb. Validation selects Persistence. Its historical test MAE is 10.85 versus 10.85 µg/m³ for persistence. The lowest test MAE belongs to Persistence; test rank did not determine selection.

- [Arshakunyats · validation-selected model diagnostics](figures/Arshakunyats_errors.png) · 09_evaluation_and_reporting.ipynb. Mean signed residual is 1.83 µg/m³. The largest absolute miss is 77.77 on 2026-02-03. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.

- [Arshakunyats · sensitivity across temporal folds](figures/Arshakunyats_search.png) · 09_evaluation_and_reporting.ipynb. The best tree candidate has mean fold MAE 15.53 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.

- [Arshakunyats · validation permutation importance](figures/Arshakunyats_importance.png) · 09_evaluation_and_reporting.ipynb. The largest observed increase is 18.07 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.

- [Arshakunyats · monthly error and computational cost](figures/Arshakunyats_monthly_cost.png) · 09_evaluation_and_reporting.ipynb. Monthly groups contain 1–14 scored days. The forest search took 2.33 s on this machine. Differences in monthly error may reflect changing coverage.

- [Raw-to-evaluation workflow](figures/pipeline.png) · Graphviz. Arrows follow dependencies and target availability.

- [Application and inference services](figures/architecture.png) · Graphviz. Flask routes station requests to saved artifacts or Ollama.

- [Aram dashboard](figures/site-2960639.png) · Local Chromium. Rendered from Flask with the indicated street selected.

- [Rubinyants dashboard](figures/site-2960665.png) · Local Chromium. Rendered from Flask with the indicated street selected.

- [Arshakunyats dashboard](figures/site-2960645.png) · Local Chromium. Rendered from Flask with the indicated street selected.
