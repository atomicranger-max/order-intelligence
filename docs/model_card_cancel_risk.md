# Model card - cancellation-risk classifier

## Intended use
Flag orders likely to be cancelled so operations can confirm them proactively. Decision support only: a flag triggers a confirmation, never a penalty for the customer.

## Training data
9568 training orders, positive rate 0.0654; same split and leak-free features as the ETA model.

## Model
e) XGBoost scale_pos_weight; threshold 0.55 chosen by business cost (INR 120 per missed cancellation, INR 15 per unnecessary flag) on training out-of-fold predictions. A PyTorch MLP challenger was tested and not adopted.

## Metrics (test set)
| metric | value |
|---|---|
| PR-AUC | 0.3113 |
| recall at threshold | 0.6178 |
| precision at threshold | 0.1972 |
| cost INR per 1,000 orders | 5487.0401 |
| no-skill PR-AUC | 0.0656 |

By city:

| city | orders | positives | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.2066 | 0.6364 | 0.1773 | 0.1963 |
| Delhi | 450 | 25 | 0.1800 | 0.5600 | 0.1576 | 0.1728 |
| Hyderabad | 426 | 29 | 0.1925 | 0.6552 | 0.1587 | 0.2317 |
| Mumbai | 525 | 29 | 0.2438 | 0.6897 | 0.2177 | 0.1562 |
| Pune | 473 | 41 | 0.1987 | 0.5610 | 0.1644 | 0.2447 |

## Limitations
Weak ranking signal (PR-AUC about 0.3): most flags are false alarms, which the INR 15 cost tolerates. Very few positives per city make segment metrics noisy. Probabilities are not calibrated (class-weighted training).

## Ethical considerations
City is a model input and a proxy for neighbourhood demographics; fairness by city is monitored (selection ratio 0.74). Payment mode (cash on delivery) raises risk and must not lead to automatic denial of service. (Review and edit in your own words.)
