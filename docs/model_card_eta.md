# Model card - delivery-time (ETA) model

## Intended use
Show customers an estimated delivery time at order time. Not for staff performance management or pricing.

## Training data
Synthetic orders (seed 2026), Jan-Apr 2026, 5 cities; 9568 training rows from `data/train.csv` (cleaned, 80% split). Features known at order time only; `prep_time_min`, `refund_issued`, `cancelled` are excluded (see the leakage register in reports/partB_eta_model.md).

## Model
lasso regression inside a scikit-learn pipeline whose first step is `build_features`; chosen by lowest 5-fold CV RMSE.

## Metrics (test set, evaluated once)
| metric | value |
|---|---|
| RMSE (min) | 5.5732 |
| MAE (min) | 4.1546 |
| R2 | 0.8572 |
| baseline RMSE (min) | 14.7496 |

By city:

| city | RMSE |
|---|---|
| Bengaluru | 5.3273 |
| Delhi | 5.4214 |
| Hyderabad | 5.4249 |
| Mumbai | 5.4162 |
| Pune | 6.2423 |

## Limitations
Synthetic data with a mostly linear generating process; error grows with distance (see the band table in the Stage 1 report); no traffic, festival or restaurant-outage signals; a distribution shift in distance or weather degrades it (see drift section).

## Ethical considerations
An over-optimistic ETA is a promise the platform may break; show a range, not a point. No personal attributes are used. (Review and edit in your own words.)
