# Part B Stage 2 - Cancellation-risk classifier

Business costs: false negative INR 120, false positive INR 15.

## 1. Framing and imbalance

Positive class = `cancelled == 1`.

| set | orders | positives | positive rate |
|---|---|---|---|
| train | 9568 | 626 | 0.0654 |
| test | 2392 | 157 | 0.0656 |

A 'never cancelled' dummy has test accuracy **0.9344**; the no-skill precision-recall AUC equals the positive rate, **0.0656**.

(Write two sentences in your own words: why accuracy and ROC-AUC are poor headline metrics here and why PR-AUC is preferred.)

## 2. Leakage audit

A logistic regression trained with `refund_issued` and `delivery_time_min` as extra features reaches test ROC-AUC **0.9970** (a reporting figure). `refund_issued` is recorded after the order outcome (every cancelled order is refunded), and `delivery_time_min` only exists after delivery, so neither is available at order time. Both are removed.

| column | decision | reason |
|---|---|---|
| refund_issued | excluded | recorded after the outcome; equals 1 for every cancelled order |
| delivery_time_min | excluded | known only after delivery; cancelled orders are not delivered normally |
| prep_time_min | excluded | actual kitchen time unknown at order time (restaurant's average avg_prep_min is used) |
| rider_load | kept | orders already assigned to the rider are known at order time |
| order_id, customer_id, cancelled, is_value_outlier | excluded | identifier / target / audit flag (see Stage 1 register) |

## 3. Logistic regression

Confusion matrix of the default model at threshold 0.5 (test set):

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 2229 | 6 |
| actual 1 | 144 | 13 |

Precision 0.6842, recall 0.0828, F1 0.1477. Hand computation from the confusion-matrix cells (precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R)) equals the library values (assertions passed).

Class predictions versus predicted probabilities for five test orders:

| order_id | actual | class_prediction_at_0.5 | predicted_probability |
|---|---|---|---|
| 100376 | 0 | 0 | 0.0195 |
| 105045 | 0 | 0 | 0.2021 |
| 105272 | 0 | 0 | 0.0113 |
| 104708 | 0 | 0 | 0.0073 |
| 101619 | 1 | 1 | 0.5263 |

Default versus class-weighted logistic regression (test set, threshold 0.5):

| model | precision | recall | F1 |
|---|---|---|---|
| default | 0.6842 | 0.0828 | 0.1477 |
| class_weight=balanced | 0.1600 | 0.7134 | 0.2614 |

## 4. Five approaches, stratified 5-fold CV on the training set (same folds, seed 42)

SMOTE sits inside an `imblearn.pipeline.Pipeline` (steps: features -> prep -> smote -> model), so it only ever resamples the training part of each fold; validation folds and the test set are never oversampled.

| approach | precision | recall | F1 | PR-AUC mean | PR-AUC fold std | ROC-AUC |
|---|---|---|---|---|---|---|
| a) LR default | 0.5151 | 0.0511 | 0.0925 | 0.2647 | 0.0351 | 0.7790 |
| b) LR class weights | 0.1525 | 0.6870 | 0.2495 | 0.2533 | 0.0303 | 0.7761 |
| c) LR + SMOTE (inside folds) | 0.1547 | 0.6870 | 0.2525 | 0.2525 | 0.0316 | 0.7740 |
| d) RF class weights | 0.2428 | 0.4122 | 0.3052 | 0.2464 | 0.0359 | 0.7704 |
| e) XGBoost scale_pos_weight | 0.1701 | 0.6470 | 0.2692 | 0.2701 | 0.0299 | 0.7797 |

Best by mean CV PR-AUC: **e) XGBoost scale_pos_weight**. Gap to the runner-up = 0.0054, fold std of the best = 0.0299; near-tie (gap < one fold std): **True**. The pick still follows the stated criterion.

## 5. Decision tree and pruning

| tree | train PR-AUC | test PR-AUC | train-test gap |
|---|---|---|---|
| unlimited depth | 1.0000 | 0.0823 | 0.9177 |
| pruned (max_depth=4, min_samples_leaf=50) | 0.2033 | 0.2071 | -0.0038 |

Root Gini by hand = 1 - sum(p^2) = 0.1222916096; library root impurity = 0.1222916096; equal within 1e-9 (asserted).

Pruned tree rules (depth <= 4):

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- hour >  -0.76
|   |   |   |   |--- class: 0

```

## 6. Threshold tuning by business cost

Thresholds 0.05 to 0.95 (step 0.01) were swept on **training out-of-fold probabilities** of e) XGBoost scale_pos_weight. Lowest expected cost at **0.55**, saved to `models/cancel_threshold.json`. Cost = (120 FN + 15 FP) / n x 1000, INR per 1,000 orders.

| threshold | cost_per_1000 |
|---|---|
| 0.0500 | 13606.2918 |
| 0.1000 | 12428.9298 |
| 0.1500 | 11019.5443 |
| 0.2000 | 9740.2801 |
| 0.2500 | 8671.0911 |
| 0.3000 | 7670.8821 |
| 0.3500 | 7059.4691 |
| 0.4000 | 6490.3846 |
| 0.4500 | 6165.8654 |
| 0.5000 | 5864.8620 |
| 0.5500 | 5673.5995 |
| 0.6000 | 5772.3662 |
| 0.6500 | 5792.7467 |
| 0.7000 | 5921.3002 |
| 0.7500 | 6005.9574 |
| 0.8000 | 6528.0100 |
| 0.8500 | 7035.9532 |
| 0.9000 | 7489.0259 |
| 0.9500 | 7840.1965 |
(every fifth threshold shown; the full sweep is computed in the script)

Test set (fixed threshold, model refit on all training data; test PR-AUC = 0.3113):

| threshold | test cost INR/1000 orders | recall | precision | orders flagged |
|---|---|---|---|---|
| chosen 0.55 | 5487.0401 | 0.6178 | 0.1972 | 492 |
| default 0.50 | 5681.4381 | 0.6752 | 0.1755 | 604 |

Reference: flagging nothing costs 7876 INR per 1,000 test orders.

Confusion matrix at the chosen threshold:

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 1840 | 395 |
| actual 1 | 60 | 97 |

Confusion matrix at 0.50:

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 1737 | 498 |
| actual 1 | 51 | 106 |

## 7. SHAP (XGBoost, TreeExplainer)

Global top 5 by mean absolute SHAP value (test set):

| feature | mean_abs_shap |
|---|---|
| rider_load | 0.47237 |
| distance_km | 0.44343 |
| order_value_inr | 0.42025 |
| payment_mode_cod | 0.41567 |
| promo_used | 0.22760 |

Local explanations. For XGBoost the raw output is the log-odds margin; base value + sum of SHAP values equals it within 1e-4 (asserted for all three orders).

| order | order_id | base value | raw margin | base + sum(SHAP) | top 3 contributions |
|---|---|---|---|---|---|
| highest predicted risk | 107570 | 0.0841 | 2.9671 | 2.9671 | distance_km +0.794; weather_heavy_rain +0.735; payment_mode_cod +0.549 |
| near the median | 108116 | 0.0841 | -0.8959 | -0.8959 | order_value_inr -0.863; payment_mode_cod +0.812; distance_km -0.327 |
| lowest predicted risk | 100533 | 0.0841 | -4.3393 | -4.3393 | order_value_inr -1.474; rider_load -1.064; distance_km -0.730 |

- highest predicted risk (order 107570, predicted risk 0.951): the model's top drivers are distance_km (raises risk), weather_heavy_rain (raises risk), payment_mode_cod (raises risk). (Rewrite this sentence in your own words.)
- near the median (order 108116, predicted risk 0.290): the model's top drivers are order_value_inr (lowers risk), payment_mode_cod (raises risk), distance_km (lowers risk). (Rewrite this sentence in your own words.)
- lowest predicted risk (order 100533, predicted risk 0.013): the model's top drivers are order_value_inr (lowers risk), rider_load (lowers risk), distance_km (lowers risk). (Rewrite this sentence in your own words.)

## 8. Artefacts

`models/cancel_pipeline.joblib` (0.05 MB; first step is `build_features`) and `models/cancel_threshold.json`.
