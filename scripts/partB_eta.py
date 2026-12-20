"""Part B Stage 1: delivery-time (ETA) regression.
Run: PYTHONPATH=. python scripts/partB_eta.py   (takes several minutes)
"""
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import (CAT_COLS, DIST_BINS, NUM_COLS, SEED, TARGET, eta_validation_split, make_pipe)
from src.reporting import md_table

np.random.seed(SEED)
for d in ["reports", "experiments", "models"]:
    os.makedirs(d, exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET], test[TARGET]
fc = train["restaurant_id"].value_counts().to_dict()   # no target used; computed once on training set
DATA_VERSION = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
fit_df, val_df = eta_validation_split(train)           # the single ETA validation split
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = "neg_root_mean_squared_error"


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def jp(p):
    return json.dumps({k: (v.item() if isinstance(v, np.generic) else v) for k, v in p.items()},
                      sort_keys=True, default=str)


R = []  # report lines

# ---------- task 1: framing and baseline ----------
base_rmse = rmse(y_te, np.full(len(y_te), y_tr.mean()))
target_rmse = 0.7 * base_rmse
print(f"Baseline (train mean) test RMSE = {base_rmse:.3f}; target RMSE <= {target_rmse:.3f}")

# ---------- task 2: rank check on the linear-family design matrix ----------
lin_pipe = make_pipe(LinearRegression(), fc, linear=True).fit(train, y_tr)
X = lin_pipe[:-1].transform(train)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X])))
print(f"Design matrix rank (with intercept) = {rank}; columns + 1 = {X.shape[1] + 1}")
assert rank == X.shape[1] + 1, "linear design matrix is rank deficient"

# ---------- experiment bookkeeping ----------
LOG, CAND = [], {}


def log_run(model, params, cv_mean, cv_std, val_rmse, notes=""):
    rid = f"R{len(LOG) + 1:02d}"
    LOG.append(dict(run_id=rid, model=model, data_version=DATA_VERSION, params_json=jp(params),
                    cv_rmse_mean=cv_mean, cv_rmse_std=cv_std, val_rmse=val_rmse,
                    test_rmse="", test_mae="", test_r2="", notes=notes))
    return rid


def cv_stats(pipe):
    s = -cross_val_score(pipe, train, y_tr, cv=kf, scoring=SCORING, n_jobs=-1)
    return float(s.mean()), float(s.std())


def val_rmse_of(pipe):
    p = clone(pipe).fit(fit_df, fit_df[TARGET])
    return rmse(val_df[TARGET], p.predict(val_df))


def register(model, pipe, params, cv_mean, cv_std, notes=""):
    v = val_rmse_of(pipe)
    rid = log_run(model, params, cv_mean, cv_std, v, notes)
    CAND[rid] = (pipe, cv_mean, v, model)
    return rid


def register_search(name, search, top, notes=""):
    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(top)
    for _, r in res.iterrows():
        pipe = clone(search.estimator).set_params(**r["params"])
        register(name, pipe, r["params"], -r["mean_test_score"], r["std_test_score"], notes)


def grid_table(search):
    r = pd.DataFrame(search.cv_results_)
    cols = [c for c in r.columns if c.startswith("param_")]
    t = r[cols].copy()
    t.columns = [c.replace("param_model__", "") for c in cols]
    t["cv_rmse"] = -r["mean_test_score"]
    return t.sort_values("cv_rmse").reset_index(drop=True)


# ---------- baseline + linear regression ----------
p = make_pipe(DummyRegressor(strategy="mean"), fc, True)
register("baseline_mean", p, {}, *cv_stats(p), notes="predicts training mean")
p = make_pipe(LinearRegression(), fc, True)
register("linear_regression", p, {}, *cv_stats(p), notes="drop=first one-hot")

# ---------- task 3: kNN ----------
knn_rows = []
for k in range(3, 32, 2):
    m, s = cv_stats(make_pipe(KNeighborsRegressor(n_neighbors=k), fc, True))
    knn_rows.append((k, m, s))
knn_tbl = pd.DataFrame(knn_rows, columns=["k", "cv_rmse_mean", "cv_rmse_std"])
best_k = int(knn_tbl.loc[knn_tbl["cv_rmse_mean"].idxmin(), "k"])
p = make_pipe(KNeighborsRegressor(n_neighbors=best_k), fc, True)
register("knn", p, {"model__n_neighbors": best_k}, *cv_stats(p), notes="k chosen by 5-fold CV")
print("Best k:", best_k)

# linear model's three largest coefficients
prep = lin_pipe.named_steps["prep"]
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
coef = lin_pipe.named_steps["model"].coef_
scale = prep.named_transformers_["num"].named_steps["scale"].scale_
oh = prep.named_transformers_["cat"].named_steps["onehot"]
baseline_cats = {c: cats[i] for c, cats, i in zip(CAT_COLS, oh.categories_, oh.drop_idx_)}
per_unit = np.array([coef[i] / scale[i] if i < len(NUM_COLS) else coef[i] for i in range(len(coef))])
top_idx = np.argsort(-np.abs(coef))[:3]
lin_top = pd.DataFrame({"feature": [names[i] for i in top_idx], "coef (model units)": coef[top_idx],
                        "minutes per raw unit (numeric) or vs baseline (dummy)": per_unit[top_idx]})

# ---------- task 4: regularisation ----------
ridge_s = GridSearchCV(make_pipe(Ridge(), fc, True), {"model__alpha": np.logspace(-3, 3, 13)},
                       cv=kf, scoring=SCORING, n_jobs=-1).fit(train, y_tr)
lasso_s = GridSearchCV(make_pipe(Lasso(max_iter=20000), fc, True), {"model__alpha": np.logspace(-4, 0, 9)},
                       cv=kf, scoring=SCORING, n_jobs=-1).fit(train, y_tr)
enet_s = GridSearchCV(make_pipe(ElasticNet(max_iter=20000), fc, True),
                      {"model__alpha": np.logspace(-4, 0, 9), "model__l1_ratio": [0.2, 0.5, 0.8]},
                      cv=kf, scoring=SCORING, n_jobs=-1).fit(train, y_tr)
register_search("ridge", ridge_s, 1, "exhaustive grid, 13 alphas")
register_search("lasso", lasso_s, 1, "exhaustive grid, 9 alphas")
register_search("elasticnet", enet_s, 1, "exhaustive grid, 9 alphas x 3 l1_ratio")
lasso_best = lasso_s.best_estimator_
lcoef = lasso_best.named_steps["model"].coef_
zero_feats = [names[i] for i in np.where(lcoef == 0)[0]]
print(f"Lasso best alpha={lasso_s.best_params_['model__alpha']:.4g}; zero coefficients: {len(zero_feats)}")

# ---------- task 5: random forest (OOB) + XGBoost (early stopping) ----------
rf_pipe = make_pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.5,
                                          oob_score=True, n_jobs=-1, random_state=SEED), fc, False)
rf_pipe.fit(fit_df, fit_df[TARGET])
rf = rf_pipe.named_steps["model"]
oob_r2 = float(rf.oob_score_)
val_r2 = float(r2_score(val_df[TARGET], rf_pipe.predict(val_df)))
test_r2_rf = float(r2_score(y_te, rf_pipe.predict(test)))      # reporting figure only
feat_names = [n.split("__", 1)[1] for n in rf_pipe.named_steps["prep"].get_feature_names_out()]
imp_tbl = pd.DataFrame({"feature": feat_names, "impurity_importance": rf.feature_importances_})
Xv_t = rf_pipe[:-1].transform(val_df)
pi = permutation_importance(rf, Xv_t, val_df[TARGET], n_repeats=5, random_state=SEED, n_jobs=-1)
imp_tbl["permutation_importance"] = pi.importances_mean
top_imp = imp_tbl.sort_values("impurity_importance", ascending=False).head(5)[["feature", "impurity_importance"]]
top_perm = imp_tbl.sort_values("permutation_importance", ascending=False).head(5)[["feature", "permutation_importance"]]

pre = Pipeline(make_pipe(None, fc, False).steps[:2])
Xf = pre.fit_transform(fit_df)
Xv = pre.transform(val_df)
xgb_es = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=30, eval_metric="rmse", random_state=SEED, n_jobs=-1,
                      tree_method="hist")
xgb_es.fit(Xf, fit_df[TARGET], eval_set=[(Xv, val_df[TARGET])], verbose=False)
best_it = int(xgb_es.best_iteration)
n_best = best_it + 1
print(f"RF OOB R2={oob_r2:.4f} | RF val R2={val_r2:.4f} | XGB best iteration={best_it}")

# ---------- task 6: tuning (random search for RF, exhaustive grid for XGB) ----------
rf_s = RandomizedSearchCV(
    make_pipe(RandomForestRegressor(random_state=SEED, n_jobs=1), fc, False),
    {"model__n_estimators": [100, 200], "model__max_depth": [8, 12, 16, None],
     "model__min_samples_leaf": [10, 20, 30], "model__max_features": [0.3, 0.5, 0.8, 1.0]},
    n_iter=20, cv=kf, scoring=SCORING, random_state=SEED, n_jobs=-1).fit(train, y_tr)
register_search("random_forest", rf_s, 4, "randomized search, 20 configs")
xgb_s = GridSearchCV(
    make_pipe(XGBRegressor(n_estimators=n_best, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                           random_state=SEED, n_jobs=1, tree_method="hist"), fc, False),
    {"model__max_depth": [3, 4, 5, 6], "model__min_child_weight": [1, 5]},
    cv=kf, scoring=SCORING, n_jobs=-1).fit(train, y_tr)
register_search("xgboost", xgb_s, 3, f"exhaustive grid; n_estimators={n_best} from early stopping on ETA val split")
assert len(LOG) >= 12, "need at least 12 logged runs"

# ---------- final model: chosen by CV RMSE only (baseline excluded) ----------
cands = {k: v for k, v in CAND.items() if v[3] != "baseline_mean"}
best_id = min(cands, key=lambda k: cands[k][1])
best_pipe, best_cv, best_val, best_name = cands[best_id]
final = clone(best_pipe).fit(train, y_tr)
pred = final.predict(test)
f_rmse, f_mae, f_r2 = rmse(y_te, pred), float(mean_absolute_error(y_te, pred)), float(r2_score(y_te, pred))
best_row = next(r for r in LOG if r["run_id"] == best_id)
LOG.append(dict(run_id="FINAL", model=best_name, data_version=DATA_VERSION, params_json=best_row["params_json"],
                cv_rmse_mean=best_row["cv_rmse_mean"], cv_rmse_std=best_row["cv_rmse_std"], val_rmse=best_val,
                test_rmse=f_rmse, test_mae=f_mae, test_r2=f_r2,
                notes=f"{best_id} chosen by lowest cv_rmse_mean; refit on full training set"))
cols = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse",
        "test_rmse", "test_mae", "test_r2", "notes"]
log_df = pd.DataFrame(LOG)[cols]
log_df.to_csv("experiments/experiment_log.csv", index=False)
reduction = 100 * (1 - f_rmse / base_rmse)
met = f_rmse <= target_rmse
print(f"FINAL {best_name} ({best_id}): test RMSE={f_rmse:.3f} MAE={f_mae:.3f} R2={f_r2:.4f} | "
      f"reduction vs baseline = {reduction:.1f}% | target met: {met}")

# ---------- task 7: residual and segment analysis (test set, final model) ----------
test = test.assign(pred=pred, resid=y_te - pred)
by_city = (test.groupby("city").apply(lambda g: pd.Series({"orders": len(g), "rmse": rmse(g[TARGET], g["pred"])}),
                                      include_groups=False).reset_index())
d = test["distance_km"]
band = np.select([d.isna(), d < DIST_BINS[0], d <= DIST_BINS[1]], ["distance missing", "short", "medium"],
                 default="long")
test["band"] = band
order = ["short", "medium", "long", "distance missing"]
by_band = (test.groupby("band").apply(lambda g: pd.Series({"orders": len(g), "rmse": rmse(g[TARGET], g["pred"]),
                                                            "residual_std": g["resid"].std()}),
                                      include_groups=False).reindex(order).reset_index())

# ---------- task 8: artefact ----------
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
sha = hashlib.sha256(open("models/eta_pipeline.joblib", "rb").read()).hexdigest()
assert size_mb < 25, f"model file too large: {size_mb:.1f} MB"
loaded = joblib.load("models/eta_pipeline.joblib")
five = pd.read_csv("data/test.csv").head(5)
assert np.allclose(loaded.predict(five), final.predict(five))
print(f"Saved models/eta_pipeline.joblib ({size_mb:.2f} MB), sha256={sha}; reload + 5-row prediction OK")

# ---------- report ----------
leak = pd.DataFrame([
    ["order_id", "excluded", "identifier with no predictive meaning"],
    ["customer_id", "excluded", "identifier; high cardinality, would memorise customers"],
    ["restaurant_id", "used only via frequency encoding and restaurant attributes", "raw id would be an arbitrary number"],
    ["delivery_time_min", "excluded (target)", "the quantity being predicted"],
    ["cancelled", "excluded", "outcome known only after the order; also mixes with the target"],
    ["refund_issued", "excluded", "recorded after the order outcome (leaky by construction)"],
    ["prep_time_min", "excluded", "actual kitchen time is only known after the food is prepared, i.e. after the estimate is shown; "
                                   "the restaurant's average prep time (avg_prep_min) is used instead"],
    ["rider_load", "kept", "orders already assigned to the rider are known when the estimate is shown (rider assignment "
                           "precedes the displayed ETA); if that is not true in production, drop it and retrain"],
    ["is_value_outlier", "excluded", "audit flag derived from the training-set value distribution, not an order attribute"],
    ["order_ts", "used via hour, peak flag, sin/cos", "known at order time"],
], columns=["column", "decision", "reason"])

R += ["# Part B Stage 1 - Delivery-time (ETA) model", "",
      "## 1. Problem framing", "",
      "Target `delivery_time_min`; supervised regression; success metric RMSE (minutes). Baseline: predict the training-set mean "
      "for every order.", "",
      md_table(pd.DataFrame({"item": ["baseline test RMSE (reporting figure)", "success criterion: RMSE at most (70% of baseline)",
                                      "final model test RMSE (FINAL row of experiment log)", "reduction vs baseline",
                                      "target met"],
                             "value": [f"{base_rmse:.3f}", f"{target_rmse:.3f}", f"{f_rmse:.3f}", f"{reduction:.1f}%", str(met)]})), "",
      "## 2. Features, pipeline and leakage register", "",
      "`build_features(df, freq_counts)` (src/features.py) is the first step of every pipeline via "
      "`FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. It joins restaurants.csv, extracts hour and a peak "
      "flag (19-21), encodes hour as sine/cosine, frequency-encodes restaurant_id from training-set counts (no target used, so computing "
      "them once on the whole training set is acceptable), adds the interaction `dist_x_rain` and the binned `dist_band` "
      f"(short < {DIST_BINS[0]:g} km, medium {DIST_BINS[0]:g}-{DIST_BINS[1]:g} km, long > {DIST_BINS[1]:g} km, unknown when distance is missing). "
      "Imputation (median / most frequent), scaling and one-hot encoding are fitted on training data only. Linear-family models use "
      "`drop='first'`; trees use the full one-hot.", "",
      f"Design-matrix rank check (linear family, with intercept): rank = {rank}, columns + 1 = {X.shape[1] + 1} (full column rank). "
      f"Baseline categories dropped: {baseline_cats}.", "",
      md_table(leak), "",
      "## 3. Linear regression and k-nearest neighbours", "",
      "Mean 5-fold CV RMSE per k (shuffle, seed 42):", "", md_table(knn_tbl), "", f"Chosen k = {best_k}.", "",
      "Three largest linear-regression coefficients by absolute value (numeric features are standardised, so the model-unit "
      "coefficient is minutes per 1 standard deviation; the last column converts numeric features to minutes per raw unit; a dummy is a "
      "difference from its baseline category):", "", md_table(lin_top), "",
      "## 4. Regularisation (exhaustive grid, 5-fold CV RMSE)", "",
      "Ridge (13 alphas):", "", md_table(grid_table(ridge_s)), "",
      "Lasso (9 alphas):", "", md_table(grid_table(lasso_s)), "",
      "ElasticNet (9 alphas x 3 l1_ratio):", "", md_table(grid_table(enet_s)), "",
      f"Chosen: Ridge alpha={ridge_s.best_params_['model__alpha']:.4g}, Lasso alpha={lasso_s.best_params_['model__alpha']:.4g}, "
      f"ElasticNet {enet_s.best_params_}. Lasso sets **{len(zero_feats)}** coefficients exactly to zero: {zero_feats}.", "",
      "## 5. Tree ensembles", "",
      md_table(pd.DataFrame({"measure": ["random forest OOB R2 (fit on the 80% part)",
                                         "random forest R2 on ETA validation split",
                                         "random forest R2 on test (reporting figure)"],
                             "value": [f"{oob_r2:.4f}", f"{val_r2:.4f}", f"{test_r2_rf:.4f}"]})), "",
      f"XGBoost with early stopping (patience 30, evaluated on the same ETA validation split): best iteration = {best_it}. "
      "Early stopping is used only in this one fit, never inside a cross-validated estimator.", "",
      "Random forest top 5 by impurity importance:", "", md_table(top_imp, nd=5), "",
      "Random forest top 5 by permutation importance (validation split):", "", md_table(top_perm, nd=5), "",
      "## 6. Validation protocol, tuning and experiment log", "",
      "Protocol: 5-fold CV on the training set for model choice; ETA validation split (80/20, seed 42) for every `val_rmse`; the test set is "
      "used once, for the single chosen model (FINAL row). Exhaustive grids: Ridge, Lasso, ElasticNet, XGBoost. Randomised search "
      "(20 configurations): random forest. Full log in `experiments/experiment_log.csv` "
      f"({len(log_df)} rows incl. FINAL; data_version = SHA-256 of data/train.csv = `{DATA_VERSION}`).", "",
      md_table(log_df[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse"]]), "",
      f"Chosen configuration: {best_id} ({best_name}), selected by lowest mean CV RMSE.", "",
      "## 7. Residual and segment analysis (test set, final model)", "",
      f"Residual (actual - predicted): mean = {test['resid'].mean():.3f}, standard deviation = {test['resid'].std():.3f}.", "",
      "RMSE by city:", "", md_table(by_city), "",
      f"RMSE by distance band (cut points {DIST_BINS[0]:g} and {DIST_BINS[1]:g} km; orders with missing distance reported separately):", "",
      md_table(by_band), "",
      "## 8. Artefact", "",
      f"`models/eta_pipeline.joblib`: {size_mb:.2f} MB (saved with compress=3), SHA-256 `{sha}`. Reloaded and used to predict 5 rows of "
      "data/test.csv. A model file must never be loaded from an untrusted source (joblib/pickle can execute arbitrary code).", "",
      "## 9. Your analysis (write in your own words before submitting)", "",
      "- Why Lasso can set coefficients exactly to zero and Ridge cannot:",
      "- Why impurity and permutation importance may disagree:",
      "- Does the error spread widen with distance (see the band table)? What does that mean for how the ETA is shown to customers:",
      "- Business reading of the metrics (a typical estimate is off by about X minutes):",
      "- Two sentences on limitations, including the least reliable segment:", ""]
with open("reports/partB_eta_model.md", "w") as f:
    f.write("\n".join(R))
print("Wrote reports/partB_eta_model.md and experiments/experiment_log.csv")