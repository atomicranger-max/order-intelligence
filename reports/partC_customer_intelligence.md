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

Chosen K = **3**. The within-cluster sum of squares falls sharply from 3,587 at K=2 to 901 at K=3 (a 75% drop), then only slowly afterwards (812 at K=4, 742 at K=5), so the elbow is at K=3. The Dunn index agrees: it peaks at K=3 (0.334) and collapses to about 0.01 at K=4, meaning that adding a fourth cluster splits a natural group and leaves clusters that touch. Both columns point to K=3.

## 2. Segment profiles (unscaled means)

| segment | business name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | High-spend late-night orderers | 338 | 5.08 | 647.27 | 0.15 | 0.40 | extend late-night restaurant supply and rider capacity, and offer premium late-night menus |
| 1 | Occasional low-spend customers | 842 | 3.06 | 280.62 | 0.10 | 0.05 | run a re-activation campaign with a small first-order-back discount |
| 2 | Frequent promo-driven orderers | 620 | 9.01 | 421.31 | 0.45 | 0.10 | send targeted coupons with a minimum basket to protect margin |

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1 (checked to within 1e-6). Components needed for 95% of the variance: **3**.

Cluster centroids in PC1/PC2:

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

PCA is linear, so it can only find straight-line directions of variation and would miss curved or non-linear structure. Each component also mixes several business features, so axes like PC1 are hard to explain to a marketing team in plain terms.

## 3. Anomaly detection on the cleaned orders (train + test, median-imputed)

Ground truth: 120 of the 120 injected anomalies are present in the cleaned orders; precision, recall and F1 are computed against these.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score, abs z > 3 on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Evidence for the z-score discussion: skewness of `order_value_inr` (training set) = 10.576; standard deviation of order value with the anomalies = 2721.4, without them = 432.5.

I would deploy the z-score rule on order value. It flagged exactly the 120 injected baskets (precision, recall and F1 all 1.0), while the IQR rule also flagged 36 normal high-value orders (precision 0.77) and the isolation forest depends on a contamination setting (F1 0.975 at 0.01, but 0.67 at 0.005 and at 0.02). The conditions that break a z-score are present here: skewness is 10.6, and the extreme baskets inflate the standard deviation from 432.5 to 2,721.4. The rule still worked because these baskets (INR 14,000 to 40,000) lie far beyond even the inflated cut-off, and they are only 1% of orders. Milder or more numerous anomalies would be masked.

## 5. Item-based collaborative filtering

Matrix sparsity = 1 - 19694 / (3000 x 80) = **0.9179**.

Method: 20% of the ratings held out at random (seed 42); the user-restaurant matrix is built from the 80% training ratings and each user's ratings are mean-centred by that user's training mean; item-item cosine similarity between the centred columns (unrated = 0). Prediction for user u and restaurant i: take the restaurants u rated in training with positive similarity to i, keep the 10 with the highest similarity (ties by smaller restaurant_id), predict u's mean + sum(sim x centred rating) / sum(|sim|); if there is no such neighbour predict u's mean; if u has no training rating predict the global training mean.

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF | 1.0055 |

The item-based predictor is lower (1.0055 against 1.1751). With 91.8% of the matrix empty, each user rates only a few restaurants, so a prediction has few neighbours to use. Even so, ratings here follow taste groups, so a user's ratings of similar restaurants carry real information that a single global average ignores. The gain is modest because so little data supports each prediction.

Top-5 lists (similarities and user means refit on all ratings; restaurants the user already rated anywhere are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

| user_id | ratings given | top-5 restaurants (predicted rating) |
|---|---|---|
| 1 | 7 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 6 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 3 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |

User 3 has only 3 ratings, so every candidate prediction falls back to the user's mean of 4.0; the tie-break (smaller restaurant_id first) then decides the list.