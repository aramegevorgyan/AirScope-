# Oral defense practice

## Study design

1. **What is one prediction?** The next local calendar day’s average PM₂.₅ at one named station, expressed in µg/m³.
2. **Why PM₂.₅?** The same fine-particle parameter is measured by all three configured Clarity sensors. That gives the project an observable continuous target and an environmental interpretation.
3. **Why regression?** A prediction of 22 versus 28 represents a six-unit concentration difference. Classification would require categories and would discard differences within each category.
4. **Why next day?** The next calendar day is a clear operational horizon with a measurable outcome. It excludes tomorrow’s measurements from today’s input.
5. **Why 23:00?** The project needs a fixed local issue time. Leaving the 22:00–23:00 interval out creates a buffer between the last eligible interval end and issue time.
6. **Why 18 measured hours?** This is a project rule requiring at least 75% daily coverage. It reduces the risk of calling a short fragment a daily mean while retaining imperfect days.
7. **Why 17 hours for the current input?** The input uses at most 22 hours. Seventeen is the separate minimum for that partial-day mean, about 77% of the eligible intervals.
8. **Who produced the readings?** Clarity supplied the measurements, OpenAQ distributes them, and the project identifies each source by both a location ID and a sensor ID.
9. **Why separate stations?** Local distributions and coverage differ. Independently fitted models give a direct station-specific experiment. A pooled model with station indicators would require separate validation.
10. **Where does weather enter?** Weather is a possible extension. Historical observed weather for tomorrow would give an unrealistic advantage. We would need weather forecasts archived as issued.

## Preparation and leakage

11. **What is a missing target?** A date with fewer than 18 usable hours. It stays missing and cannot be scored.
12. **What about a missing lag?** Retain it. Linear regression and forest pipelines learn medians from their training folds and add missingness indicators; histogram boosting routes missing values internally.
13. **How do you treat duplicates?** Collapse equal timestamp/value pairs. Exclude a timestamp if valid values disagree and there is no defensible rule for choosing one.
14. **Why keep an extreme observation?** Its size alone cannot show a sensor fault. Preserve valid readings and study their influence through residuals and RMSE.
15. **How does midnight work?** An interval ending at 00:00 belongs to the preceding hour. The archive cleaning code subtracts a microsecond before flooring and then uses Asia/Yerevan local dates.
16. **What is data leakage?** A predictor or fitted preprocessing statistic uses information unavailable when a forecast would be made. Tomorrow’s mean and full-series imputation are two examples.
17. **Why keep empty calendar dates?** With 5 May missing, the last recorded day before 6 May may be 4 May. A row shift would incorrectly call that yesterday.
18. **How does forecast-time availability differ from a timestamp?** An interval can end at 22:00 but arrive after 23:00. Replay can verify period ends; live inference needs a captured pre-cutoff response.
19. **Why sine and cosine?** They place dates on a circle. December and January are close in season even though their month numbers are far apart.
20. **Why no standardization or one-hot station codes?** The deployed models have no distance penalty or regularized coefficient norm. Tree splits depend on order. OLS predictions are invariant to consistent nonsingular rescaling. Each station is fitted separately and weekend is already binary.

## Models and tuning

21. **What is persistence?** Predict tomorrow using today’s eligible cutoff mean. A cutoff mean of 24 yields a prediction of 24 with zero fitted parameters.
22. **What does linear regression estimate?** An intercept plus a weighted sum of predictors. OLS chooses coefficients minimizing total squared residuals.
23. **Give an OLS example.** For x = [1,2,3] and y = [3,5,7], slope 2 and intercept 1 fit perfectly. Input 4 predicts 9.
24. **How does a regression tree predict?** It splits rows into groups and predicts the mean within a terminal group. A leaf with outcomes 10 and 14 predicts 12.
25. **Why a random forest?** It averages multiple trees fitted with randomness, reducing instability while retaining nonlinear interactions. Shared errors survive averaging.
26. **How does boosting differ?** Trees are added sequentially to correct prior errors. At prediction 20, a correction of 8 with learning rate 0.1 changes the estimate to 20.8.
27. **Why histogram boosting?** Binning reduces the number of split candidates and supports nonlinear effects and missing inputs. Coarse bins can discard some resolution.
28. **What is a hyperparameter?** A setting selected outside coefficient fitting, such as maximum tree depth. It controls the class of functions the estimator can learn.
29. **How large was the search?** Eight combinations per tree family, three expanding folds, two families and three stations: 144 candidate-fold fits plus six winner refits. Diagnostic fits are additional.
30. **Why chronological validation?** Real forecasts go forward in time. Randomly mixing early and late rows can expose training to later conditions.
31. **Why purge a fold?** A preceding row can have an unfinished target. A daily label ending tomorrow at midnight is unavailable at 23:00 today.
32. **Why negative MAE?** Scikit-learn maximizes a scorer. Maximizing −3 rather than −5 is equivalent to preferring MAE 3 rather than 5.
33. **Why disable boosting early stopping?** An internal random holdout does not respect the forecasting chronology. The search fixes an iteration budget instead.
34. **How was the winner picked?** Tune each tree family on training folds. Compare those two configurations, linear regression and persistence on a separate validation interval using MAE. Freeze the winner before test scoring.

## Evidence, interpretation and deployment

35. **What does MAE mean?** Average absolute error in µg/m³. For residuals −2 and 4, it is 3.
36. **Why also report MSE and RMSE?** Squaring emphasizes large misses. The same two residuals give MSE 10 and RMSE approximately 3.16.
37. **What is R²?** One minus squared error relative to predicting the scored sample’s mean. It may be negative and is undefined for a single scored outcome.
38. **Which candidates won validation?** Linear regression at Aram, random forest at Rubinyants, and persistence at Arshakunyats.
39. **Did tuning improve everything?** No. Historical Aram MAE increased from about 3.32 to 3.76, while Arshakunyats decreased from 15.44 to 10.85 because validation selected persistence. Rubinyants changed little.
40. **Why did persistence beat the original Arshakunyats forest?** On 2 February 2026 the observation was 281.76. Persistence predicted 212.31 and the original forest predicted 102.26. That single date contributed about 110.04 µg/m³ to the sum of the forest’s excess absolute error. The data show underprediction; they do not identify its environmental cause.
41. **Which features matter?** Compare validation permutation scores for the fitted tree and linear coefficients for the selected Aram model. The scale of an unstandardized coefficient matters. Persistence uses the cutoff mean directly.
42. **How can you recognize overfitting?** A big train–validation gap prompts investigation. A later validation period can also have a different distribution, so the gap alone is insufficient evidence.
43. **What additional evidence was untouched?** The archive interval after 28 November was reserved before search. Coverage yielded three eligible dates at Aram, three at Rubinyants, and one at Arshakunyats.
44. **Can MAE serve as a confidence interval?** No. It summarizes past absolute errors. A probabilistic forecast would need a separate calibration and coverage evaluation.
45. **Can you infer which street is dirtier from MAE?** No. Compare measured concentrations on the same calendar dates. MAE describes closeness of forecasts to observations.
46. **What does Gemma do?** It explains supplied evaluation facts or general concepts. Station rankings and numerical forecasts originate in the server and the fitted regression workflow.
47. **How do you reproduce the experiments?** Use the pinned dependencies, packaged raw station archives, archive source and main.ipynb. Check fold boundaries and compare the exported dated predictions.
48. **What should a next experiment change?** Log prospective forecasts and arrival times, validate more seasons, and compare a pre-registered weather or feature extension on new dates. Keep persistence as a competitor.
