# Part B Stage 1 - Delivery-time (ETA) model

## 1. Problem framing

Target `delivery_time_min`; supervised regression; success metric RMSE (minutes). Baseline: predict the training-set mean for every order.

| item | value |
|---|---|
| baseline test RMSE (reporting figure) | 14.750 |
| success criterion: RMSE at most (70% of baseline) | 10.325 |
| final model test RMSE (FINAL row of experiment log) | 5.573 |
| reduction vs baseline | 62.2% |
| target met | True |

## 2. Features, pipeline and leakage register

`build_features(df, freq_counts)` (src/features.py) is the first step of every pipeline via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. It joins restaurants.csv, extracts hour and a peak flag (19-21), encodes hour as sine/cosine, frequency-encodes restaurant_id from training-set counts (no target used, so computing them once on the whole training set is acceptable), adds the interaction `dist_x_rain` and the binned `dist_band` (short < 3 km, medium 3-6 km, long > 6 km, unknown when distance is missing). Imputation (median / most frequent), scaling and one-hot encoding are fitted on training data only. Linear-family models use `drop='first'`; trees use the full one-hot.

Design-matrix rank check (linear family, with intercept): rank = 32, columns + 1 = 32 (full column rank). Baseline categories dropped: {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'dist_band': 'long'}.

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier with no predictive meaning |
| customer_id | excluded | identifier; high cardinality, would memorise customers |
| restaurant_id | used only via frequency encoding and restaurant attributes | raw id would be an arbitrary number |
| delivery_time_min | excluded (target) | the quantity being predicted |
| cancelled | excluded | outcome known only after the order; also mixes with the target |
| refund_issued | excluded | recorded after the order outcome (leaky by construction) |
| prep_time_min | excluded | actual kitchen time is only known after the food is prepared, i.e. after the estimate is shown; the restaurant's average prep time (avg_prep_min) is used instead |
| rider_load | kept | orders already assigned to the rider are known when the estimate is shown (rider assignment precedes the displayed ETA); if that is not true in production, drop it and retrain |
| is_value_outlier | excluded | audit flag derived from the training-set value distribution, not an order attribute |
| order_ts | used via hour, peak flag, sin/cos | known at order time |

## 3. Linear regression and k-nearest neighbours

Mean 5-fold CV RMSE per k (shuffle, seed 42):

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.1509 | 0.2308 |
| 5 | 7.6852 | 0.1964 |
| 7 | 7.5402 | 0.2137 |
| 9 | 7.4559 | 0.2460 |
| 11 | 7.4135 | 0.2802 |
| 13 | 7.4055 | 0.2642 |
| 15 | 7.4088 | 0.2592 |
| 17 | 7.4147 | 0.2581 |
| 19 | 7.4304 | 0.2617 |
| 21 | 7.4517 | 0.2547 |
| 23 | 7.4672 | 0.2510 |
| 25 | 7.4817 | 0.2465 |
| 27 | 7.5042 | 0.2436 |
| 29 | 7.5221 | 0.2385 |
| 31 | 7.5426 | 0.2354 |

Chosen k = 13.

Three largest linear-regression coefficients by absolute value (numeric features are standardised, so the model-unit coefficient is minutes per 1 standard deviation; the last column converts numeric features to minutes per raw unit; a dummy is a difference from its baseline category):

| feature | coef (model units) | minutes per raw unit (numeric) or vs baseline (dummy) |
|---|---|---|
| weather_heavy_rain | 13.8972 | 13.8972 |
| distance_km | 11.0125 | 4.0615 |
| weather_rain | 5.8288 | 5.8288 |

## 4. Regularisation (exhaustive grid, 5-fold CV RMSE)

Ridge (13 alphas):

| alpha | cv_rmse |
|---|---|
| 1.0000 | 5.4072 |
| 3.1623 | 5.4072 |
| 0.3162 | 5.4072 |
| 0.1000 | 5.4072 |
| 0.0316 | 5.4072 |
| 0.0100 | 5.4072 |
| 0.0032 | 5.4072 |
| 0.0010 | 5.4072 |
| 10.0000 | 5.4080 |
| 31.6228 | 5.4162 |
| 100.0000 | 5.4679 |
| 316.2278 | 5.6413 |
| 1000.0000 | 5.9904 |

Lasso (9 alphas):

| alpha | cv_rmse |
|---|---|
| 0.0100 | 5.4042 |
| 0.0032 | 5.4054 |
| 0.0010 | 5.4065 |
| 0.0003 | 5.4070 |
| 0.0001 | 5.4071 |
| 0.0316 | 5.4099 |
| 0.1000 | 5.4606 |
| 0.3162 | 5.7786 |
| 1.0000 | 6.4877 |

ElasticNet (9 alphas x 3 l1_ratio):

| alpha | l1_ratio | cv_rmse |
|---|---|---|
| 0.0032 | 0.8000 | 5.4059 |
| 0.0010 | 0.8000 | 5.4066 |
| 0.0010 | 0.5000 | 5.4069 |
| 0.0003 | 0.8000 | 5.4070 |
| 0.0003 | 0.5000 | 5.4071 |
| 0.0003 | 0.2000 | 5.4071 |
| 0.0001 | 0.8000 | 5.4071 |
| 0.0001 | 0.5000 | 5.4072 |
| 0.0001 | 0.2000 | 5.4072 |
| 0.0010 | 0.2000 | 5.4073 |
| 0.0032 | 0.5000 | 5.4077 |
| 0.0100 | 0.8000 | 5.4081 |
| 0.0032 | 0.2000 | 5.4103 |
| 0.0100 | 0.5000 | 5.4199 |
| 0.0100 | 0.2000 | 5.4359 |
| 0.0316 | 0.8000 | 5.4373 |
| 0.0316 | 0.5000 | 5.4954 |
| 0.0316 | 0.2000 | 5.5522 |
| 0.1000 | 0.8000 | 5.5961 |
| 0.1000 | 0.5000 | 5.7295 |
| 0.1000 | 0.2000 | 5.8276 |
| 0.3162 | 0.8000 | 5.9798 |
| 0.3162 | 0.5000 | 6.2110 |
| 0.3162 | 0.2000 | 6.4301 |
| 1.0000 | 0.8000 | 6.9346 |
| 1.0000 | 0.5000 | 7.5858 |
| 1.0000 | 0.2000 | 8.1332 |

Chosen: Ridge alpha=1, Lasso alpha=0.01, ElasticNet {'model__alpha': np.float64(0.0031622776601683794), 'model__l1_ratio': 0.8}. Lasso sets **10** coefficients exactly to zero: ['items', 'rating', 'hour_sin', 'rest_freq', 'city_Delhi', 'city_Mumbai', 'city_Pune', 'payment_mode_cod', 'payment_mode_wallet', 'cuisine_Pizza'].

## 5. Tree ensembles

| measure | value |
|---|---|
| random forest OOB R2 (fit on the 80% part) | 0.8364 |
| random forest R2 on ETA validation split | 0.8361 |
| random forest R2 on test (reporting figure) | 0.8325 |

XGBoost with early stopping (patience 30, evaluated on the same ETA validation split): best iteration = 169. Early stopping is used only in this one fit, never inside a cross-validated estimator.

Random forest top 5 by impurity importance:

| feature | impurity_importance |
|---|---|
| distance_km | 0.44661 |
| dist_band_long | 0.14396 |
| avg_prep_min | 0.12445 |
| dist_band_short | 0.07187 |
| dist_x_rain | 0.06817 |

Random forest top 5 by permutation importance (validation split):

| feature | permutation_importance |
|---|---|
| distance_km | 0.50134 |
| avg_prep_min | 0.19359 |
| dist_x_rain | 0.05442 |
| dist_band_long | 0.04260 |
| rider_load | 0.03567 |

## 6. Validation protocol, tuning and experiment log

Protocol: 5-fold CV on the training set for model choice; ETA validation split (80/20, seed 42) for every `val_rmse`; the test set is used once, for the single chosen model (FINAL row). Exhaustive grids: Ridge, Lasso, ElasticNet, XGBoost. Randomised search (20 configurations): random forest. Full log in `experiments/experiment_log.csv` (14 rows incl. FINAL; data_version = SHA-256 of data/train.csv = `243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6`).

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse |
|---|---|---|---|---|---|
| R01 | baseline_mean | 14.5551 | 0.2913 | 14.3093 |  |
| R02 | linear_regression | 5.4072 | 0.1654 | 5.4183 |  |
| R03 | knn | 7.4055 | 0.2642 | 7.2971 |  |
| R04 | ridge | 5.4072 | 0.1654 | 5.4177 |  |
| R05 | lasso | 5.4042 | 0.1651 | 5.4091 |  |
| R06 | elasticnet | 5.4059 | 0.1652 | 5.4130 |  |
| R07 | random_forest | 5.8691 | 0.1668 | 5.8048 |  |
| R08 | random_forest | 5.8833 | 0.1810 | 5.7925 |  |
| R09 | random_forest | 5.8837 | 0.1767 | 5.8013 |  |
| R10 | random_forest | 5.8874 | 0.1518 | 5.8319 |  |
| R11 | xgboost | 5.5415 | 0.1798 | 5.5015 |  |
| R12 | xgboost | 5.5424 | 0.1783 | 5.5000 |  |
| R13 | xgboost | 5.5447 | 0.1727 | 5.5055 |  |
| FINAL | lasso | 5.4042 | 0.1651 | 5.4091 | 5.5732 |

Chosen configuration: R05 (lasso), selected by lowest mean CV RMSE.

## 7. Residual and segment analysis (test set, final model)

Residual (actual - predicted): mean = 0.012, standard deviation = 5.574.

RMSE by city:

| city | orders | rmse |
|---|---|---|
| Bengaluru | 518.0000 | 5.3273 |
| Delhi | 450.0000 | 5.4214 |
| Hyderabad | 426.0000 | 5.4249 |
| Mumbai | 525.0000 | 5.4162 |
| Pune | 473.0000 | 6.2423 |

RMSE by distance band (cut points 3 and 6 km; orders with missing distance reported separately):

| band | orders | rmse | residual_std |
|---|---|---|---|
| short | 943.0000 | 4.3502 | 4.3510 |
| medium | 873.0000 | 4.9438 | 4.9461 |
| long | 485.0000 | 5.9353 | 5.9410 |
| distance missing | 91.0000 | 14.0753 | 14.1520 |

## 8. Artefact

`models/eta_pipeline.joblib`: 0.00 MB (saved with compress=3), SHA-256 `d60533012c6a8c6f83ed4921c27a140ad9f6bc8443f2522d64cbc6e55d5d801b`. Reloaded and used to predict 5 rows of data/test.csv. A model file must never be loaded from an untrusted source (joblib/pickle can execute arbitrary code).

## 9. My analysis

- Lasso penalises the sum of absolute coefficients, which has a corner at zero.Ridge penalises squared coefficients, which only shrinks them towards zero and never reaches it.
- mpurity importance counts how much a feature reduces node impurity during training and favours features with many split points. Permutation importance measures how much validation error rises when a feature is shuffled, so it reflects real predictive use.
- A typical estimate is off by about 4.2 minutes on average (MAE 4.155) and by 5.6 minutes in RMSE terms, against 14.75 for always guessing the average. That is a 62% reduction.
