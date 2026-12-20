import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (load_raw, clean_orders, assert_clean, defect_counts, flag_outliers,
                          impute_train_test, missing_cells)
from src.reporting import md_table

SEED = 42
np.random.seed(SEED)
os.makedirs("reports", exist_ok=True)
L = []  # report lines


def save_csv(df, path):
    d = df.copy()
    if "order_ts" in d and pd.api.types.is_datetime64_any_dtype(d["order_ts"]):
        d["order_ts"] = d["order_ts"].dt.strftime("%Y-%m-%d %H:%M")
    d.to_csv(path, index=False)


def fp(p):
    return f"{p:.3e}"


# ---------------- tasks 2-3: cleaning, assertions ----------------
raw = load_raw()
clean, log = clean_orders(raw)
assert_clean(clean)
print("Cleaned row count:", len(clean))

# ---------------- task 4: split BEFORE any statistic ----------------
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, fences = flag_outliers(train, test)
n_tr_out, n_te_out = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
save_csv(train, "data/train.csv")
save_csv(test, "data/test.csv")
log.loc[len(log)] = [f"outlier flag (fences from train; flagged train={n_tr_out}, test={n_te_out})",
                     len(train) + len(test), missing_cells(pd.concat([train, test]))]

train_imp, test_imp, imp_params = impute_train_test(train, test)
save_csv(train_imp, "data/train_imputed.csv")
save_csv(test_imp, "data/test_imputed.csv")
log.loc[len(log)] = ["imputation (train medians/mode, applied to both)",
                     len(train_imp) + len(test_imp), missing_cells(pd.concat([train_imp, test_imp]))]
print(f"train={len(train)} test={len(test)} | outliers flagged train={n_tr_out} test={n_te_out}")

L += ["# Part A - Data audit", "",
      "All statistics below are learned from the **training set only** (the 80% split, seed 42, stratified on `cancelled`). "
      "The test set is used only to apply medians, the mode and the outlier fences that were learned on training data.", "",
      "## 1. Cleaning-step log", "", md_table(log), "",
      f"Cleaned row count: **{len(clean)}**. Train rows: {len(train)}, test rows: {len(test)}.", "",
      "## 2. Outlier flag (IQR rule on `order_value_inr`, fences from training set)", "",
      md_table(pd.DataFrame([fences]), nd=2), "",
      md_table(pd.DataFrame({"set": ["train", "test"], "rows": [len(train), len(test)],
                             "flagged": [n_tr_out, n_te_out]})), "",
      "Flagged rows are kept (not removed or capped). Imputation values learned on train: "
      + ", ".join(f"{k} = {v}" for k, v in imp_params.items()) + ". Zero missing values remain after imputation.", ""]

# ---------------- task 5: merge + pandas tables ----------------
tr = pd.read_csv("data/train_imputed.csv")
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] == "both").all() and (m["_merge_customer"] == "both").all()
print("Merge check passed: no left_only rows in either indicator.")

by_cw = (m.groupby(["city", "weather"])
          .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
               cancel_rate=("cancelled", "mean")).reset_index())
pct_tbl = (m.groupby("city").agg(pct_over_60=("delivery_time_min", lambda s: (s > 60).mean() * 100))
            .reset_index())

# ---------------- task 6: NumPy cross-check ----------------
t = m["delivery_time_min"].to_numpy(dtype=float)
city_arr = m["city"].to_numpy().astype(str)
weather_arr = m["weather"].to_numpy().astype(str)
cities = np.unique(city_arr)
weathers = np.array(["clear", "rain", "heavy_rain"])
C = (city_arr[:, None] == cities[None, :]).astype(float)       # n x 5 Boolean masks
W = (weather_arr[:, None] == weathers[None, :]).astype(float)  # n x 3
pct_np = (C.T @ (t > 60).astype(float)) / C.sum(axis=0) * 100
mean_np = (C.T @ (W * t[:, None])) / (C.T @ W)                 # 5 x 3
pct_pd = pct_tbl.set_index("city").loc[cities, "pct_over_60"].to_numpy()
mean_pd = by_cw.pivot(index="city", columns="weather", values="mean_delivery_min").loc[cities, weathers].to_numpy()
d1, d2 = float(np.abs(pct_np - pct_pd).max()), float(np.abs(mean_np - mean_pd).max())
assert d1 < 1e-6 and d2 < 1e-6
print(f"NumPy vs pandas max abs diff: pct>60 = {d1:.3e}, 5x3 matrix = {d2:.3e}")

L += ["## 3. Merge and aggregate tables (training set)", "",
      "Left joins on `restaurant_id` (indicator `_merge_restaurant`) and `customer_id` (indicator `_merge_customer`; "
      "`customers.city` dropped to avoid a duplicate city column). No row is `left_only` in either indicator.", "",
      "Mean delivery time, order count and cancellation rate by city and weather:", "", md_table(by_cw), "",
      "Percentage of orders with `delivery_time_min` above 60, per city:", "", md_table(pct_tbl), "",
      "## 4. NumPy cross-check", "",
      "Both tables were recomputed with Boolean masks and matrix operations (no row loops).", "",
      md_table(pd.DataFrame(mean_np, index=cities, columns=weathers), index=True), "",
      f"Maximum absolute difference vs pandas: per-city percentage = {d1:.3e}; 5x3 mean matrix = {d2:.3e} (both < 1e-6).", ""]

# ---------------- task 7: EDA ----------------
skew = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(m["delivery_time_min"]), stats.skew(m["order_value_inr"])],
    "skew_after_log1p": [stats.skew(np.log1p(m["delivery_time_min"])), stats.skew(np.log1p(m["order_value_inr"]))]})
m["hour"] = pd.to_datetime(m["order_ts"]).dt.hour
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "hour",
            "rating", "avg_prep_min", "price_tier", "monthly_orders", "avg_order_value_inr",
            "promo_share", "late_night_share"]
corr = m[num_cols].corrwith(m["delivery_time_min"])
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
corr_tbl = pd.DataFrame({"feature": top3.index, "pearson_r": top3.values})

dc = defect_counts(raw)
dq = pd.DataFrame([
    ["accuracy", f"impossible item counts ({dc['items_zero']} rows with items = 0) and negative distances ({dc['dist_negative']} rows)",
     dc["impossible_rows"], "step 4"],
    ["completeness", f"missing distance_km / prep_time_min / rider_load cells plus {dc['weather_text_na']} rows with text NA in weather "
                     f"(missing cells after deduplication: {dc['missing_cells']})",
     dc["missing_cells"] + dc["weather_text_na"], "step 2 (text NA -> missing); remaining gaps imputed in task 4b"],
    ["consistency", f"two date formats ({dc['dmy_dates']} dd/mm/YYYY rows), city case/space/spelling ({dc['city_variants']} rows), "
                    f"value stored as text ({dc['value_as_text']} rows)",
     dc["dmy_dates"] + dc["city_variants"] + dc["value_as_text"], "steps 2 and 3"],
    ["timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future",
     dc["ts_outside_window"] + dc["ts_future"], "none needed (valid result: none found)"],
], columns=["dimension", "defect found", "affected rows (before cleaning, after dedup)", "fixed by"])
L += ["## 5. Exploratory analysis (training set)", "", "Skewness (scipy `skew`) before and after `log1p`:", "", md_table(skew), "",
      "Three features most correlated with `delivery_time_min` (Pearson r):", "", md_table(corr_tbl), "",
      "Data-quality table:", "", md_table(dq), "",
      f"Also removed in cleaning step 1: {dc['duplicates']} exact duplicate rows (a uniqueness defect counted under consistency).", ""]

# ---------------- task 8: hypothesis tests ----------------
alpha = 0.05
clear_all = m.loc[m["weather"] == "clear", "delivery_time_min"]
rain_all = m.loc[m["weather"] == "rain", "delivery_time_min"]
s_clear = clear_all.sample(500, random_state=SEED)
s_rain = rain_all.sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(s_clear), stats.shapiro(s_rain)
normal = (sw_c.pvalue > alpha) and (sw_r.pvalue > alpha)
if normal:
    name1 = "Welch independent two-sample t-test"
    r1 = stats.ttest_ind(clear_all, rain_all, equal_var=False)
else:
    name1 = "Mann-Whitney U test"
    r1 = stats.mannwhitneyu(clear_all, rain_all, alternative="two-sided")
dec1 = ("Reject H0: rainy-weather deliveries take a different typical time than clear-weather ones, so weather belongs in the ETA."
        if r1.pvalue < alpha else
        "Fail to reject H0: no evidence that rain changes typical delivery time.")

groups = [g["delivery_time_min"].to_numpy() for _, g in m.groupby("city")]
if normal:
    name2, r2 = "one-way ANOVA", stats.f_oneway(*groups)
else:
    name2, r2 = "Kruskal-Wallis", stats.kruskal(*groups)
dec2 = ("Reject H0: delivery times differ between at least two cities, so city-level effects should be modelled or monitored."
        if r2.pvalue < alpha else
        "Fail to reject H0: no evidence that cities differ in delivery time, so a single national ETA logic is defensible.")

ct = pd.crosstab(m["payment_mode"], m["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(ct)
exp_df = pd.DataFrame(exp, index=ct.index, columns=ct.columns)
dec3 = ("Reject H0: cancellation rate is associated with payment mode, so payment mode is worth testing as a risk feature."
        if p3 < alpha else "Fail to reject H0: no evidence that cancellation depends on payment mode.")

x = m["delivery_time_min"].to_numpy(dtype=float)
mean, s, n = x.mean(), x.std(ddof=1), len(x)
half = 1.96 * s / np.sqrt(n)
lo_ci, hi_ci = mean - half, mean + half

tests = pd.DataFrame([
    ["1. clear vs rain delivery time", name1, "mean/median delivery time equal for clear and rain", "they differ",
     f"{r1.statistic:.4f}", fp(r1.pvalue), alpha, dec1],
    ["2. delivery time across 5 cities", name2, "all five cities have the same mean (distribution)", "at least one city differs",
     f"{r2.statistic:.4f}", fp(r2.pvalue), alpha, dec2],
    ["3. payment_mode x cancelled", "chi-square test of independence", "payment_mode and cancelled are independent",
     "they are associated", f"{chi2:.4f} (dof={dof})", fp(p3), alpha, dec3],
], columns=["test", "method", "H0", "H1", "statistic", "p-value", "alpha", "decision"])

L += ["## 6. Hypothesis tests (imputed training set)", "",
      "Normality check (Shapiro-Wilk, random sample of 500 rows per group, seed 42):", "",
      md_table(pd.DataFrame({"group": ["clear", "rain"], "W": [sw_c.statistic, sw_r.statistic],
                             "p-value": [fp(sw_c.pvalue), fp(sw_r.pvalue)]})), "",
      f"Both samples normal at 0.05: **{normal}**. Therefore test 1 uses **{name1}** (run on all clear vs all rain training rows) "
      f"and test 2 uses **{name2}**. (Write your own one-sentence justification here.)", "",
      md_table(tests), "",
      "Test 3 observed frequencies:", "", md_table(ct, index=True), "",
      "Test 3 expected frequencies:", "", md_table(exp_df, nd=2, index=True), "",
      "A significant association does not prove causation: payment mode is correlated with other order traits "
      "(for example order value and distance), so a confounder could explain it. (Rewrite in your own words.)", "",
      "Test 4: 95% confidence interval of mean `delivery_time_min`:", "",
      md_table(pd.DataFrame([{"mean": mean, "s": s, "n": n, "ci_lower": lo_ci, "ci_upper": hi_ci}])), "",
      "Interpretation: if we repeated the sampling many times, about 95% of intervals built this way would contain the true mean; "
      "it does NOT mean there is a 95% probability that the true mean lies in this one interval.", "",
      "For test 1, a Type I error means concluding that rain changes delivery time when it does not (we would wrongly build weather "
      "buffers into the ETA); a Type II error means missing a real rain effect (customers get ETAs that are too optimistic in rain).", ""]

with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(L))
print("Wrote reports/partA_data_audit.md")