# Part A - Data audit

All statistics below are learned from the **training set only** (the 80% split, seed 42, stratified on `cancelled`). The test set is used only to apply medians, the mode and the outlier fences that were learned on training data.

## 1. Cleaning-step log

| Step | Rows | Missing cells |
|---|---|---|
| raw file | 12400 | 1245 |
| cleaning step 1: remove exact duplicates | 12000 | 1200 |
| cleaning step 2: standardise strings (text NA -> missing) | 12000 | 1440 |
| cleaning step 3: correct types (value, timestamp) | 12000 | 1440 |
| cleaning step 4: remove impossible values | 11960 | 1437 |
| outlier flag (fences from train; flagged train=124, test=30) | 11960 | 1437 |
| imputation (train medians/mode, applied to both) | 11960 | 0 |

Cleaned row count: **11960**. Train rows: 9568, test rows: 2392.

## 2. Outlier flag (IQR rule on `order_value_inr`, fences from training set)

| q1 | q3 | iqr | lower | upper |
|---|---|---|---|---|
| 404.00 | 1066.00 | 662.00 | -589.00 | 2059.00 |

| set | rows | flagged |
|---|---|---|
| train | 9568 | 124 |
| test | 2392 | 30 |

Flagged rows are kept (not removed or capped). Imputation values learned on train: distance_km = 3.56, prep_time_min = 18.2, rider_load = 2.0, weather = clear. Zero missing values remain after imputation.

## 3. Merge and aggregate tables (training set)

Left joins on `restaurant_id` (indicator `_merge_restaurant`) and `customer_id` (indicator `_merge_customer`; `customers.city` dropped to avoid a duplicate city column). No row is `left_only` in either indicator.

Mean delivery time, order count and cancellation rate by city and weather:

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

Percentage of orders with `delivery_time_min` above 60, per city:

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 4. NumPy cross-check

Both tables were recomputed with Boolean masks and matrix operations (no row loops).

| index | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference vs pandas: per-city percentage = 0.000e+00; 5x3 mean matrix = 1.066e-13 (both < 1e-6).

## 5. Exploratory analysis (training set)

Skewness (scipy `skew`) before and after `log1p`:

| variable | skew_raw | skew_after_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

Three features most correlated with `delivery_time_min` (Pearson r):

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

Data-quality table:

| dimension | defect found | affected rows (before cleaning, after dedup) | fixed by |
|---|---|---|---|
| accuracy | impossible item counts (25 rows with items = 0) and negative distances (15 rows) | 40 | step 4 |
| completeness | missing distance_km / prep_time_min / rider_load cells plus 240 rows with text NA in weather (missing cells after deduplication: 1200) | 1440 | step 2 (text NA -> missing); remaining gaps imputed in task 4b |
| consistency | two date formats (2400 dd/mm/YYYY rows), city case/space/spelling (1438 rows), value stored as text (1200 rows) | 5038 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future | 0 | none needed (valid result: none found) |

Also removed in cleaning step 1: 400 exact duplicate rows (a uniqueness defect counted under consistency).

## 6. Hypothesis tests (imputed training set)

Normality check (Shapiro-Wilk, random sample of 500 rows per group, seed 42):

| group | W | p-value |
|---|---|---|
| clear | 0.9658 | 2.175e-09 |
| rain | 0.9823 | 9.232e-06 |

Both samples normal at 0.05: **False**. Therefore test 1 uses **Mann-Whitney U test** (run on all clear vs all rain training rows) and test 2 uses **Kruskal-Wallis**. (Write your own one-sentence justification here.)

| test | method | H0 | H1 | statistic | p-value | alpha | decision |
|---|---|---|---|---|---|---|---|
| 1. clear vs rain delivery time | Mann-Whitney U test | mean/median delivery time equal for clear and rain | they differ | 5216525.0000 | 3.270e-65 | 0.0500 | Reject H0: rainy-weather deliveries take a different typical time than clear-weather ones, so weather belongs in the ETA. |
| 2. delivery time across 5 cities | Kruskal-Wallis | all five cities have the same mean (distribution) | at least one city differs | 2.9936 | 5.589e-01 | 0.0500 | Fail to reject H0: no evidence that cities differ in delivery time, so a single national ETA logic is defensible. |
| 3. payment_mode x cancelled | chi-square test of independence | payment_mode and cancelled are independent | they are associated | 182.2249 (dof=3) | 2.917e-39 | 0.0500 | Reject H0: cancellation rate is associated with payment mode, so payment mode is worth testing as a risk feature. |

Test 3 observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Test 3 expected frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

A significant association does not prove causation: payment mode is correlated with other order traits (for example order value and distance), so a confounder could explain it. (Rewrite in your own words.)

Test 4: 95% confidence interval of mean `delivery_time_min`:

| mean | s | n | ci_lower | ci_upper |
|---|---|---|---|---|
| 53.9166 | 14.5575 | 9568 | 53.6249 | 54.2083 |

Interpretation: if we repeated the sampling many times, about 95% of intervals built this way would contain the true mean; it does NOT mean there is a 95% probability that the true mean lies in this one interval.

For test 1, a Type I error means concluding that rain changes delivery time when it does not (we would wrongly build weather buffers into the ETA); a Type II error means missing a real rain effect (customers get ETAs that are too optimistic in rain).
