# Part C - Customer segmentation, anomaly detection and recommendation

## 1. K-Means (standardised features, 10 initialisations, seed 42)

| K | within-cluster SS | Dunn index |
|---|---|---|
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

Chosen K = **3**. (Write your justification using BOTH columns: where the within-cluster SS curve bends, and what the Dunn index does at that K.)

## 2. Segment profiles (unscaled means)

| segment | business name (DRAFT - review) | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Late-night orderers | 338 | 5.08 | 647.27 | 0.15 | 0.40 | extend late-night restaurant supply and rider capacity |
| 1 | Occasional low-spend | 842 | 3.06 | 280.62 | 0.10 | 0.05 | run a re-activation campaign with a small first-order-back discount |
| 2 | Promo hunters | 620 | 9.01 | 421.31 | 0.45 | 0.10 | send targeted coupons with a minimum basket to protect margin |

Business names are drafts generated from the centroid; check them against the means and rename if needed.

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed for 95% of the variance: **3**.

Cluster centroids in PC1/PC2:

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

(Two sentences in your own words: a limitation of PCA for these data, e.g. it is linear and its components mix business features so they are hard to interpret.)

## 3. Anomaly detection on the cleaned orders (train + test, median-imputed)

Ground truth: 120 of the 120 injected anomalies are present in the cleaned orders (the rest were removed as duplicates or impossible rows in Part A); precision, recall and F1 are computed against these.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score |z|>3 on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Evidence for the z-score discussion: skewness of `order_value_inr` (training set) = 10.576; standard deviation of order value with the anomalies = 2721.4, without them = 432.5 (a large gap means the extreme baskets inflate the standard deviation and mask themselves).

(At most 120 words in your own words: which method you would deploy, judged from YOUR table, and whether the conditions that make a z-score rule fail - strong skew, masking of mean and standard deviation by many extreme values - are present here.)

## 5. Item-based collaborative filtering

Matrix sparsity = 1 - 19694 / (3000 x 80) = **0.9179**.

Method: 20% of the ratings held out at random (seed 42); the user-restaurant matrix is built from the 80% training ratings and each user's ratings are mean-centred by that user's training mean; item-item cosine similarity between the centred columns (unrated = 0). Prediction for user u and restaurant i: take the restaurants u rated in training with positive similarity to i, keep the 10 with the highest similarity (ties by smaller restaurant_id), predict u's mean + sum(sim x centred rating) / sum(|sim|); if there is no such neighbour predict u's mean; if u has no training rating predict the global training mean.

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF | 1.0055 |

(One reason in your own words, grounded in the sparsity figure, why the item-based predictor is lower or higher.)

Top-5 lists (similarities and user means refit on all ratings; restaurants the user already rated anywhere are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

| user_id | ratings given | top-5 restaurants (predicted rating) |
|---|---|---|
| 1 | 7 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 6 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 3 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |
