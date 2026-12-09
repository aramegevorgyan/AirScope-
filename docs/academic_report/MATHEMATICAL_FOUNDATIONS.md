# Mathematical foundations

All numbers in the worked examples below are small teaching examples. Empirical station scores are reported separately in MODEL_COMPARISON.md. In the equations, concentrations have units of µg/m³.

## Supervision, regression and time series

A supervised example pairs inputs with a known outcome, $(x_t,y_{t+1})$. A regression function $f$ estimates a continuous number, $\hat y_{t+1}=f(x_t)$. The index matters: two days with identical averages but different recent histories may have different next-day outcomes. A classifier would discard differences within a pollution category. A continuous prediction preserves the units, while a point estimate cannot convey the entire distribution of possibilities. Notebook 04 builds the pairs; notebook 05 fits the mapping.

For station $s$ and local date $d$, let $H_{s,d}$ be the set of measured hourly intervals. The target is $y_{s,d}=\sum_{h\in H_{s,d}}p_{s,d,h}/|H_{s,d}|$ when $|H_{s,d}|\geq18$. Otherwise it is missing. Each observed hour receives the same weight even if one hour contains more source records than another. If nine hours average 10 and nine average 30, the target is 20. Seventeen measured hours do not qualify. The target may still differ from the unobservable true 24-hour mean.

At issue time 23:00 on date $t$, use observed intervals starting before 22:00. Let $c_t$ be their mean if at least 17 qualify. The persistence estimate is $\hat y_{t+1}=c_t$. If the cutoff mean is 24, this predicts 24. It has no parameters, costs little and is competitive when concentrations change slowly. A rapid reversal creates a large error. In Python the prediction is the persistence_ug_m3 column.

## Feature engineering and chronological validation

A lag feature is $L_k(t)=y_{t-k}$. A rolling mean is $R_t=\sum_{j\in J_t}y_{t-j}/|J_t|$, with $J_t$ the measured days among offsets 1–7 and a minimum of three. If only 10, 20 and 30 are present, $R_t=20$ and coverage is three. Missing days retain their dates. Shifting the previous row in a compressed table would confuse elapsed time with row position. Season is represented by sine and cosine of the target-day angle. On a calendar circle the end of December lies near early January. Component values alone do not identify a local pollution source.

In an expanding fold, the training set grows as the forecast origin advances. Retain a training pair only when its target period end precedes or equals the next fold’s first issue time. For example, the daily label for 10 May ends at midnight on 11 May. At 23:00 on 10 May it is unfinished and cannot train a forecast issued then. Random splitting could reward a model for seeing later conditions. A last-period holdout imitates deployment but can be unstable in a short season. Notebook 08 supplies timestamp-purged TimeSeriesSplit indices to GridSearchCV.

## Linear regression and ordinary least squares

The linear predictor is $\hat y=\beta_0+\sum_j x_j\beta_j$. OLS chooses coefficients minimizing $\sum_i(y_i-\hat y_i)^2$. In a simple regression the slope is centered cross-product divided by centered sum of squares. For inputs 1, 2, 3 and outcomes 3, 5, 7, the means are 2 and 5, the cross-product is 4 and the denominator is 2. Hence slope 2 and intercept 1 predict 9 at input 4. Scikit-learn LinearRegression fits a least-squares solution. A fitted slope is conditional on other inputs and depends on the feature’s unit. Correlated lags can make individual coefficients unstable. The model is inexpensive and interpretable; additive terms can miss nonlinear behavior. Published predictions are floored at zero to respect the target domain.

## Regression trees and random forests

A squared-error regression tree chooses splits reducing within-leaf squared deviations. A leaf predicts its sample mean. With sorted inputs 1, 2, 8, 9 and outcomes 10, 12, 30, 32, one leaf predicts 21 and has summed squared error 404. Splitting between inputs 2 and 8 gives leaf means 11 and 31, and total squared error 4. This captures a threshold without specifying a slope. A deep tree can memorize small groups and cannot extrapolate beyond its leaf values.

A random forest averages trees, $\hat f(x)=B^{-1}\sum_{b=1}^B T_b(x)$. Bootstrap row samples and random candidate features can decorrelate tree errors. Three predictions 18, 24 and 21 yield 21. Averaging reduces instability, but strongly correlated trees retain shared error and averaging can dampen extremes. AirScope uses RandomForestRegressor, fixes the seed, and searches depth, minimum leaf size and the feature fraction. Its impurity weights describe split usage and can favour predictors with many potential split points.

## Gradient boosting and histogram bins

Boosting adds small fitted corrections: $F_m(x)=F_{m-1}(x)+\eta h_m(x)$. For squared loss, the negative gradient is proportional to the residual $y-F_{m-1}(x)$. If the initial estimate is 20 and a fitted leaf proposes a correction of 8, a learning rate of 0.1 gives 20.8 after one step. Boosting can learn nonlinear interactions; excess iterations or large leaves can fit noise.

Histogram gradient boosting groups continuous values into bins and evaluates splits on bin statistics. For candidate bins with outputs [9,11] and [30,32], their means are 10 and 31. A boundary between bins expresses a strong difference without testing every distinct input. Binning trades fine resolution for efficiency. HistGradientBoostingRegressor accepts missing features, uses shrinkage and L2 regularization, and runs with early stopping disabled so no random internal validation split enters the time-series experiment.

## Complexity, bias and variance

For squared loss under the usual random-training-sample thought experiment, expected prediction error decomposes into squared bias, variance and irreducible noise. A rigid constant model may underfit a genuinely varying signal. A flexible tree can have low training error yet high validation error. For illustration, equal-probability fitted estimates of 18 and 22 at a true conditional mean of 21 have mean 20, squared bias 1 and variance 4, hence expected squared discrepancy 5 before observation noise. This is an educational calculation. A train/validation gap in AirScope may also reflect a change of season or coverage; it does not directly estimate that decomposition.

## Hyperparameters and Grid Search

Coefficients are fitted parameters. A maximum tree depth is a hyperparameter chosen outside that fit. A grid enumerates choices and refits independently in each fold. If depth A has fold MAEs 4, 7 and 4, its mean is 5; depth B with 5, 5 and 6 averages 5.33. Negative MAE reverses the sign because GridSearchCV maximizes scores. A wins. Each AirScope tree grid has eight candidates and three folds, giving 24 candidate-fold fits plus one refit. Search is transparent and reproducible but coarse. The minimum of many noisy scores is optimistic. A separate chronological validation block chooses among the four model families.

## Errors, residuals and explanatory importance

Define the signed residual $e_i=y_i-\hat y_i$. A positive residual is underprediction. MAE is $n^{-1}\sum_i |e_i|$, MSE is $n^{-1}\sum_i e_i^2$, and RMSE is $\sqrt{\mathrm{MSE}}$. With observations [10,20] and predictions [12,16], residuals are −2 and 4. MAE is 3 µg/m³, MSE is 10 (µg/m³)², and RMSE is about 3.16 µg/m³. One large miss contributes disproportionately to squared error. MAE keeps the primary selection criterion in the original units.

The coefficient of determination is $R^2=1-\sum_i e_i^2/\sum_i(y_i-\bar y)^2$. The same example gives $1-20/50=0.60$. The reference mean uses outcomes from the scored interval, so this reference is not an operational forecast. Negative scores are possible. A single observation or a constant observed series provides no informative R². Monthly and residual plots reveal errors that a single average hides; a signed mean near zero can conceal large offsets of opposite sign.

Permutation importance for feature $j$ is the increase in validation MAE when its values are shuffled while all others remain fixed. If MAE rises from 5 to 8, the increase is 3 µg/m³. Notebook 08 repeats this eight times per tree model. A larger increase indicates reliance by that fitted model. Correlated predictors share information and shuffling can create unusual combinations, so importance does not measure causality. Persistence directly uses the cutoff mean and has no learned weight vector.
