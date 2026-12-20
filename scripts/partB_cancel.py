"""Part B Stage 2: cancellation-risk classifier for a rare event.
Run: PYTHONPATH=. python scripts/partB_cancel.py   (several minutes)
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import NUM_COLS, SEED, build_features, make_pipe, make_preprocessor
from src.reporting import md_table

np.random.seed(SEED)
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)
FN_COST, FP_COST = 120.0, 15.0

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
fc = train["restaurant_id"].value_counts().to_dict()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
R = []


def cost_per_1000(y, pred):
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


def cm_df(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"])


def prf(y, pred):
    return (precision_score(y, pred, zero_division=0), recall_score(y, pred, zero_division=0),
            f1_score(y, pred, zero_division=0))


def make_imb_pipe(model, linear, sampler=None):
    steps = [("features", FunctionTransformer(build_features, kw_args={"freq_counts": fc})),
             ("prep", make_preprocessor(linear))]
    if sampler is not None:
        steps.append(("smote", sampler))
    steps.append(("model", model))
    return ImbPipeline(steps)  # imblearn Pipeline: samplers run only while fitting, never at predict time


# ---------- task 9: framing and imbalance ----------
pos_rate_tr, pos_rate_te = y_tr.mean(), y_te.mean()
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_tr)
dummy_acc = float((dummy.predict(test) == y_te).mean())
no_skill_prauc = float(pos_rate_te)
print(f"Train positives {y_tr.sum()}/{len(y_tr)} ({pos_rate_tr:.4f}); test positives {y_te.sum()}/{len(y_te)} ({pos_rate_te:.4f})")
print(f"'Never cancelled' dummy accuracy on test = {dummy_acc:.4f}; no-skill PR-AUC = {no_skill_prauc:.4f}")

# ---------- task 10: leakage demonstration ----------
def leaky_X(df):
    X = build_features(df, fc)[NUM_COLS].copy()
    X["refund_issued"] = df["refund_issued"].to_numpy()
    X["delivery_time_min"] = df["delivery_time_min"].to_numpy()
    return X


leak_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                      ("lr", LogisticRegression(max_iter=2000))]).fit(leaky_X(train), y_tr)
leak_auc = float(roc_auc_score(y_te, leak_pipe.predict_proba(leaky_X(test))[:, 1]))
print(f"Leaky logistic regression (with refund_issued, delivery_time_min) test ROC-AUC = {leak_auc:.4f}")

# ---------- task 11: logistic regression, default and class-weighted ----------
lr_def = make_pipe(LogisticRegression(max_iter=2000), fc, True).fit(train, y_tr)
lr_bal = make_pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), fc, True).fit(train, y_tr)
p_def = lr_def.predict_proba(test)[:, 1]
pred_def = (p_def >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred_def, labels=[0, 1]).ravel()
h_prec = tp / (tp + fp) if (tp + fp) else 0.0
h_rec = tp / (tp + fn) if (tp + fn) else 0.0
h_f1 = 2 * h_prec * h_rec / (h_prec + h_rec) if (h_prec + h_rec) else 0.0
lib_prec, lib_rec, lib_f1 = prf(y_te, pred_def)
assert np.isclose(h_prec, lib_prec) and np.isclose(h_rec, lib_rec) and np.isclose(h_f1, lib_f1)
print(f"Hand-computed vs library (default LR @0.5): precision {h_prec:.4f}/{lib_prec:.4f}, "
      f"recall {h_rec:.4f}/{lib_rec:.4f}, F1 {h_f1:.4f}/{lib_f1:.4f}  -> assertions passed")
p_bal = lr_bal.predict_proba(test)[:, 1]
pred_bal = (p_bal >= 0.5).astype(int)
five = pd.DataFrame({"order_id": test["order_id"].head(5).to_numpy(), "actual": y_te[:5],
                     "class_prediction_at_0.5": pred_def[:5], "predicted_probability": p_def[:5]})
lr_tbl = pd.DataFrame([["default", *prf(y_te, pred_def)], ["class_weight=balanced", *prf(y_te, pred_bal)]],
                      columns=["model", "precision", "recall", "F1"])

# ---------- task 12: five approaches, same stratified folds ----------
neg_pos = float((y_tr == 0).sum() / (y_tr == 1).sum())
approaches = {
    "a) LR default": make_imb_pipe(LogisticRegression(max_iter=2000), True),
    "b) LR class weights": make_imb_pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), True),
    "c) LR + SMOTE (inside folds)": make_imb_pipe(LogisticRegression(max_iter=2000), True, SMOTE(random_state=SEED)),
    "d) RF class weights": make_imb_pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                                                 n_jobs=1, random_state=SEED), False),
    "e) XGBoost scale_pos_weight": make_imb_pipe(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                                subsample=0.8, colsample_bytree=0.8, scale_pos_weight=neg_pos,
                                                                tree_method="hist", random_state=SEED, n_jobs=1), False),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0),
           "recall": make_scorer(recall_score, zero_division=0),
           "f1": make_scorer(f1_score, zero_division=0),
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, pipe in approaches.items():
    cv = cross_validate(pipe, train, y_tr, cv=skf, scoring=scoring, n_jobs=-1)
    rows.append([name, cv["test_precision"].mean(), cv["test_recall"].mean(), cv["test_f1"].mean(),
                 cv["test_pr_auc"].mean(), cv["test_pr_auc"].std(), cv["test_roc_auc"].mean()])
    print(f"{name:32s} PR-AUC {rows[-1][4]:.4f} (+/- {rows[-1][5]:.4f})  ROC-AUC {rows[-1][6]:.4f}")
cmp_tbl = pd.DataFrame(rows, columns=["approach", "precision", "recall", "F1", "PR-AUC mean", "PR-AUC fold std", "ROC-AUC"])
order = cmp_tbl["PR-AUC mean"].sort_values(ascending=False)
best_name = cmp_tbl.loc[order.index[0], "approach"]
gap = float(order.iloc[0] - order.iloc[1])
fold_sd = float(cmp_tbl.loc[order.index[0], "PR-AUC fold std"])
near_tie = gap < fold_sd
best_pipe = approaches[best_name]
print(f"Best by mean CV PR-AUC: {best_name}; gap to runner-up {gap:.4f} vs fold std {fold_sd:.4f} -> near-tie: {near_tie}")

# ---------- task 13: decision tree and pruning ----------
tree_full = make_pipe(DecisionTreeClassifier(criterion="gini", random_state=SEED), fc, False).fit(train, y_tr)
tree_pr = make_pipe(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED),
                    fc, False).fit(train, y_tr)


def pr_pair(p):
    return (average_precision_score(y_tr, p.predict_proba(train)[:, 1]),
            average_precision_score(y_te, p.predict_proba(test)[:, 1]))


(f_tr, f_te), (p_tr, p_te) = pr_pair(tree_full), pr_pair(tree_pr)
share = y_tr.mean()
gini_hand = 1 - (share ** 2 + (1 - share) ** 2)
gini_lib = float(tree_full.named_steps["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"Root Gini by hand {gini_hand:.10f} == library {gini_lib:.10f} (assertion passed)")
print(f"Tree PR-AUC train/test: unlimited {f_tr:.3f}/{f_te:.3f}; pruned {p_tr:.3f}/{p_te:.3f}")
feat_names = [n.split("__", 1)[1] for n in tree_pr.named_steps["prep"].get_feature_names_out()]
rules = export_text(tree_pr.named_steps["model"], feature_names=feat_names, max_depth=4)
tree_tbl = pd.DataFrame([["unlimited depth", f_tr, f_te, f_tr - f_te], ["pruned (max_depth=4, min_samples_leaf=50)", p_tr, p_te, p_tr - p_te]],
                        columns=["tree", "train PR-AUC", "test PR-AUC", "train-test gap"])

# ---------- task 14: threshold by business cost (training out-of-fold only) ----------
oof = cross_val_predict(clone(best_pipe), train, y_tr, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
grid = np.round(np.arange(5, 96) / 100, 2)
sweep = pd.DataFrame({"threshold": grid,
                      "cost_per_1000": [cost_per_1000(y_tr, (oof >= t).astype(int)) for t in grid]})
thr = float(sweep.loc[sweep["cost_per_1000"].idxmin(), "threshold"])   # lowest cost; ties -> lowest threshold
final = clone(best_pipe).fit(train, y_tr)
p_te_final = final.predict_proba(test)[:, 1]
pr_auc_te = float(average_precision_score(y_te, p_te_final))
res = []
for label, t in [(f"chosen {thr:.2f}", thr), ("default 0.50", 0.5)]:
    pr = (p_te_final >= t).astype(int)
    pre_, rec_, _ = prf(y_te, pr)
    res.append([label, cost_per_1000(y_te, pr), rec_, pre_, int(pr.sum())])
res_tbl = pd.DataFrame(res, columns=["threshold", "test cost INR/1000 orders", "recall", "precision", "orders flagged"])
no_flag_cost = cost_per_1000(y_te, np.zeros_like(y_te))
print(f"Chosen threshold {thr:.2f} | test cost {res[0][1]:.0f} vs {res[1][1]:.0f} at 0.5 (flag-nothing = {no_flag_cost:.0f}) INR/1000")
json.dump({"threshold": thr, "model": best_name, "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST,
           "chosen_on": "training out-of-fold predictions, 5-fold stratified, seed 42",
           "oof_cost_per_1000": float(sweep["cost_per_1000"].min())}, open("models/cancel_threshold.json", "w"), indent=2)

# ---------- task 15: SHAP on the tree model ----------
xgb_pipe = make_pipe(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.8, scale_pos_weight=neg_pos, tree_method="hist",
                                   random_state=SEED, n_jobs=1), fc, False).fit(train, y_tr)
xgb_model = xgb_pipe.named_steps["model"]
Xte = np.asarray(xgb_pipe[:-1].transform(test), dtype=float)
xnames = [n.split("__", 1)[1] for n in xgb_pipe.named_steps["prep"].get_feature_names_out()]
expl = shap.TreeExplainer(xgb_model)
sv = np.asarray(expl.shap_values(Xte))
base = float(np.ravel(expl.expected_value)[0])
margin = xgb_model.predict(Xte, output_margin=True)
xprob = xgb_pipe.predict_proba(test)[:, 1]
glob = pd.DataFrame({"feature": xnames, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values(
    "mean_abs_shap", ascending=False).head(5)
picks = {"highest predicted risk": int(np.argmax(xprob)),
         "near the median": int(np.argmin(np.abs(xprob - np.median(xprob)))),
         "lowest predicted risk": int(np.argmin(xprob))}
shap_rows, sentences = [], []
for label, i in picks.items():
    recon = base + sv[i].sum()
    assert abs(recon - margin[i]) < 1e-4, f"SHAP additivity failed for {label}: {recon} vs {margin[i]}"
    top = np.argsort(-np.abs(sv[i]))[:3]
    contrib = "; ".join(f"{xnames[j]} {sv[i, j]:+.3f}" for j in top)
    shap_rows.append([label, int(test['order_id'].iloc[i]), base, float(margin[i]), float(recon), contrib])
    sentences.append(f"- {label} (order {int(test['order_id'].iloc[i])}, predicted risk {xprob[i]:.3f}): the model's top drivers are "
                     + ", ".join(f"{xnames[j]} ({'raises' if sv[i, j] > 0 else 'lowers'} risk)" for j in top)
                     + ". (Rewrite this sentence in your own words.)")
print("SHAP additivity assertion passed for all three orders.")
shap_tbl = pd.DataFrame(shap_rows, columns=["order", "order_id", "base value", "raw margin", "base + sum(SHAP)", "top 3 contributions"])

# ---------- task 16: save ----------
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size_mb < 25
assert list(joblib.load("models/cancel_pipeline.joblib").named_steps)[0] == "features"
print(f"Saved models/cancel_pipeline.joblib ({size_mb:.2f} MB) and models/cancel_threshold.json")

# ---------- report ----------
R += ["# Part B Stage 2 - Cancellation-risk classifier", "",
      f"Business costs: false negative INR {FN_COST:g}, false positive INR {FP_COST:g}.", "",
      "## 1. Framing and imbalance", "",
      "Positive class = `cancelled == 1`.", "",
      md_table(pd.DataFrame({"set": ["train", "test"], "orders": [len(y_tr), len(y_te)],
                             "positives": [int(y_tr.sum()), int(y_te.sum())], "positive rate": [pos_rate_tr, pos_rate_te]})), "",
      f"A 'never cancelled' dummy has test accuracy **{dummy_acc:.4f}**; the no-skill precision-recall AUC equals the positive rate, "
      f"**{no_skill_prauc:.4f}**.", "",
      "(Write two sentences in your own words: why accuracy and ROC-AUC are poor headline metrics here and why PR-AUC is preferred.)", "",
      "## 2. Leakage audit", "",
      f"A logistic regression trained with `refund_issued` and `delivery_time_min` as extra features reaches test ROC-AUC **{leak_auc:.4f}** "
      "(a reporting figure). `refund_issued` is recorded after the order outcome (every cancelled order is refunded), and "
      "`delivery_time_min` only exists after delivery, so neither is available at order time. Both are removed.", "",
      md_table(pd.DataFrame([
          ["refund_issued", "excluded", "recorded after the outcome; equals 1 for every cancelled order"],
          ["delivery_time_min", "excluded", "known only after delivery; cancelled orders are not delivered normally"],
          ["prep_time_min", "excluded", "actual kitchen time unknown at order time (restaurant's average avg_prep_min is used)"],
          ["rider_load", "kept", "orders already assigned to the rider are known at order time"],
          ["order_id, customer_id, cancelled, is_value_outlier", "excluded", "identifier / target / audit flag (see Stage 1 register)"]],
          columns=["column", "decision", "reason"])), "",
      "## 3. Logistic regression", "",
      "Confusion matrix of the default model at threshold 0.5 (test set):", "", md_table(cm_df(y_te, pred_def), index=True), "",
      f"Precision {lib_prec:.4f}, recall {lib_rec:.4f}, F1 {lib_f1:.4f}. Hand computation from the confusion-matrix cells "
      "(precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R)) equals the library values (assertions passed).", "",
      "Class predictions versus predicted probabilities for five test orders:", "", md_table(five), "",
      "Default versus class-weighted logistic regression (test set, threshold 0.5):", "", md_table(lr_tbl), "",
      "## 4. Five approaches, stratified 5-fold CV on the training set (same folds, seed 42)", "",
      "SMOTE sits inside an `imblearn.pipeline.Pipeline` (steps: features -> prep -> smote -> model), so it only ever resamples the training "
      "part of each fold; validation folds and the test set are never oversampled.", "",
      md_table(cmp_tbl), "",
      f"Best by mean CV PR-AUC: **{best_name}**. Gap to the runner-up = {gap:.4f}, fold std of the best = {fold_sd:.4f}; "
      f"near-tie (gap < one fold std): **{near_tie}**. The pick still follows the stated criterion.", "",
      "## 5. Decision tree and pruning", "", md_table(tree_tbl), "",
      f"Root Gini by hand = 1 - sum(p^2) = {gini_hand:.10f}; library root impurity = {gini_lib:.10f}; equal within 1e-9 (asserted).", "",
      "Pruned tree rules (depth <= 4):", "", "```", rules, "```", "",
      "## 6. Threshold tuning by business cost", "",
      f"Thresholds 0.05 to 0.95 (step 0.01) were swept on **training out-of-fold probabilities** of {best_name}. Lowest expected cost at "
      f"**{thr:.2f}**, saved to `models/cancel_threshold.json`. Cost = (120 FN + 15 FP) / n x 1000, INR per 1,000 orders.", "",
      md_table(sweep.iloc[::5].reset_index(drop=True)), "(every fifth threshold shown; the full sweep is computed in the script)", "",
      f"Test set (fixed threshold, model refit on all training data; test PR-AUC = {pr_auc_te:.4f}):", "", md_table(res_tbl), "",
      f"Reference: flagging nothing costs {no_flag_cost:.0f} INR per 1,000 test orders.", "",
      "Confusion matrix at the chosen threshold:", "", md_table(cm_df(y_te, (p_te_final >= thr).astype(int)), index=True), "",
      "Confusion matrix at 0.50:", "", md_table(cm_df(y_te, (p_te_final >= 0.5).astype(int)), index=True), "",
      "## 7. SHAP (XGBoost, TreeExplainer)", "",
      "Global top 5 by mean absolute SHAP value (test set):", "", md_table(glob, nd=5), "",
      "Local explanations. For XGBoost the raw output is the log-odds margin; base value + sum of SHAP values equals it within 1e-4 "
      "(asserted for all three orders).", "", md_table(shap_tbl, nd=4), "", *sentences, "",
      "## 8. Artefacts", "",
      f"`models/cancel_pipeline.joblib` ({size_mb:.2f} MB; first step is `build_features`) and `models/cancel_threshold.json`.", ""]
with open("reports/partB_cancel_risk.md", "w") as f:
    f.write("\n".join(R))
print("Wrote reports/partB_cancel_risk.md")