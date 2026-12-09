# Initial audit and exam evidence

The EXAM cell (index 398) of UFAR_ML_3_Varazdat_Avetisyan.ipynb assigns 20 points. This is an evidence checklist, not a grade.

|Criterion|Weight|At the start|
|---|---:|---|
|Theory|3|Short notebook introductions; limited model derivations.|
|Mathematics|2|Metrics computed in code; few formulas.|
|Examples|3|Historical replays available; worked teaching examples missing.|
|Data preparation|3|Cutoff, coverage and calendar alignment present; additional stations retain only daily summaries.|
|EDA|3|Main notebook focuses on Aram coverage; distributions, correlations and shared-date comparisons missing.|
|Training|3|Four methods and chronological splits for each station.|
|Evaluation and tuning|3|Validation selection, MAE and RMSE present; no actual grid search.|

## Evidence after execution

|Criterion|Submission evidence|Oral demonstration|
|---|---|---|
|Theoretical explanations · 3|Report §§8–10, mathematical foundations, notebooks 04/05/08|Explain the separate roles of supervised learning, model selection and language generation.|
|Mathematical descriptions · 2|Target definition, OLS, tree splits, ensemble averages, boosting update, bias/variance and four metric equations|Derive MAE versus RMSE with two residuals.|
|Examples · 3|Worked examples labeled educational, extreme_cases.csv and dated replays, 48 oral questions|Contrast the teaching example with the measured 2 February 2026 event.|
|Preparation · 3|01/02/04/07, preserved source members, quality.csv, data and feature dictionaries, test suite|Trace one record through the local-hour and 18-hour coverage rules.|
|EDA · 3|Executed notebook 03, EDA_FINDINGS.md, full historical distributions, temporal profiles, correlations and shared-date analysis|Explain how missing dates affect correlation and lag construction.|
|Training · 3|Chronological partitions, actual samples, fixed seed, per-station baseline and three regressors in 05/07/08|Explain why persistence can win final validation.|
|Evaluation and tuning · 3|Executed notebooks 08/09, nine timestamp-purged fold records, 48 candidate rows, model comparisons, residuals and reserved later dates|Trace a best parameter combination and recompute an error from predictions.csv.|

Seven criteria are covered. Point awards remain the examiner’s decision.
