"""Part C: customer segmentation, anomaly detection, item-based collaborative filtering.
Run: PYTHONPATH=. python scripts/partC_intelligence.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.reporting import md_table

SEED = 42
np.random.seed(SEED)
os.makedirs("reports", exist_ok=True)
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
CHOSEN_K = 3   # confirm against the K table printed below (elbow + Dunn); change it if your table argues otherwise
R = ["# Part C - Customer segmentation, anomaly detection and recommendation", ""]

# =================== 1. segmentation ===================
cust = pd.read_csv("data/customers.csv")
Z = StandardScaler().fit_transform(cust[FEATS])
Dm = squareform(pdist(Z))
k_rows, kms = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    lab = km.labels_
    same = lab[:, None] == lab[None, :]
    dunn = Dm[~same].min() / Dm[same].max()     # min inter-cluster distance / max intra-cluster distance
    k_rows.append([k, km.inertia_, dunn])
    kms[k] = km
k_tbl = pd.DataFrame(k_rows, columns=["K", "within-cluster SS", "Dunn index"])
print(k_tbl.to_string(index=False))

# =================== 2. profiles and PCA ===================
km = kms[CHOSEN_K]
cust["segment"] = km.labels_
prof = cust.groupby("segment").agg(size=("customer_id", "count"), **{f: (f, "mean") for f in FEATS}).reset_index()
NAMES = {"monthly_orders": ("Frequent orderers", "reward loyalty with a points or streak programme"),
         "avg_order_value_inr": ("High-value spenders", "offer premium-restaurant curation and free-delivery thresholds"),
         "promo_share": ("Promo hunters", "send targeted coupons with a minimum basket to protect margin"),
         "late_night_share": ("Late-night orderers", "extend late-night restaurant supply and rider capacity")}
names, actions = [], []
for c in range(CHOSEN_K):
    z = pd.Series(km.cluster_centers_[c], index=FEATS)
    if z.max() < 0.3:
        n, a = "Occasional low-spend", "run a re-activation campaign with a small first-order-back discount"
    else:
        n, a = NAMES[z.idxmax()]
    names.append(n if n not in names else f"{n} (segment {c})")
    actions.append(a)
prof.insert(1, "business name (DRAFT - review)", names)
prof["recommended action"] = actions

pca = PCA(random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.argmax(np.cumsum(evr) >= 0.95) + 1)
cen2 = pca.transform(km.cluster_centers_)[:, :2]
pca_tbl = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                        "cumulative": np.cumsum(evr)})
cen_tbl = pd.DataFrame({"segment": range(CHOSEN_K), "PC1": cen2[:, 0], "PC2": cen2[:, 1]})
print(f"Chosen K={CHOSEN_K}; PCA components for 95% variance: {n95}; EVR sum = {evr.sum():.6f}")

R += ["## 1. K-Means (standardised features, 10 initialisations, seed 42)", "", md_table(k_tbl), "",
      f"Chosen K = **{CHOSEN_K}**. (Write your justification using BOTH columns: where the within-cluster SS curve bends, and what the Dunn "
      "index does at that K.)", "",
      "## 2. Segment profiles (unscaled means)", "", md_table(prof, nd=2), "",
      "Business names are drafts generated from the centroid; check them against the means and rename if needed.", "",
      "PCA on the four standardised features:", "", md_table(pca_tbl), "",
      f"Components needed for 95% of the variance: **{n95}**.", "", "Cluster centroids in PC1/PC2:", "", md_table(cen_tbl), "",
      "(Two sentences in your own words: a limitation of PCA for these data, e.g. it is linear and its components mix business "
      "features so they are hard to interpret.)", ""]

# =================== 3-4. anomaly detection ===================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
AF = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X = orders[AF].copy()
X = X.fillna(X.median())
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
is_true = orders["order_id"].isin(truth_ids).to_numpy()
n_true = int(is_true.sum())
print(f"Truth anomalies present in the cleaned orders: {n_true} of {len(truth_ids)}")


def score(name, flag):
    flag = np.asarray(flag, bool)
    tp = int((flag & is_true).sum())
    n = int(flag.sum())
    p = tp / n if n else 0.0
    r = tp / n_true
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return [name, n, tp, p, r, f]


v = X["order_value_inr"]
z = (v - v.mean()) / v.std(ddof=0)
q1, q3 = v.quantile([0.25, 0.75])
iqr = q3 - q1
iso_flags = {}
for c in (0.005, 0.01, 0.02):
    iso_flags[c] = IsolationForest(contamination=c, random_state=SEED).fit_predict(X) == -1
cols = ["method", "flagged", "true positives", "precision", "recall", "F1"]
main_tbl = pd.DataFrame([score("(a) z-score |z|>3 on order_value_inr", z.abs() > 3),
                         score("(b) IQR rule on order_value_inr", (v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)),
                         score("(c) isolation forest, contamination 0.01", iso_flags[0.01])], columns=cols)
cont_tbl = pd.DataFrame([score(f"isolation forest, contamination {c}", iso_flags[c]) for c in (0.005, 0.01, 0.02)], columns=cols)
tr_val = pd.read_csv("data/train.csv")["order_value_inr"]
skew_val = float(stats.skew(tr_val))
std_all, std_clean = float(v.std(ddof=0)), float(v[~is_true].std(ddof=0))
print(main_tbl.to_string(index=False))
print(cont_tbl.to_string(index=False))

R += ["## 3. Anomaly detection on the cleaned orders (train + test, median-imputed)", "",
      f"Ground truth: {n_true} of the {len(truth_ids)} injected anomalies are present in the cleaned orders (the rest were removed as "
      "duplicates or impossible rows in Part A); precision, recall and F1 are computed against these.", "",
      md_table(main_tbl), "", "## 4. Sensitivity and limits", "", md_table(cont_tbl), "",
      f"Evidence for the z-score discussion: skewness of `order_value_inr` (training set) = {skew_val:.3f}; standard deviation of order value "
      f"with the anomalies = {std_all:.1f}, without them = {std_clean:.1f} (a large gap means the extreme baskets inflate the standard "
      "deviation and mask themselves).", "",
      "(At most 120 words in your own words: which method you would deploy, judged from YOUR table, and whether the conditions that make a "
      "z-score rule fail - strong skew, masking of mean and standard deviation by many extreme values - are present here.)", ""]

# =================== 5. item-based collaborative filtering ===================
inter = pd.read_csv("data/interactions.csv")
N_USERS, N_ITEMS = 3000, 80                      # panel size stated in the brief
sparsity = 1 - len(inter) / (N_USERS * N_ITEMS)


def fit_cf(df):
    Rm = np.zeros((N_USERS, N_ITEMS), bool)
    V = np.zeros((N_USERS, N_ITEMS))
    u, i, r = df.user_id.to_numpy() - 1, df.restaurant_id.to_numpy() - 1, df.rating.to_numpy(float)
    Rm[u, i], V[u, i] = True, r
    cnt = Rm.sum(1)
    umean = np.where(cnt > 0, V.sum(1) / np.maximum(cnt, 1), np.nan)
    C = np.where(Rm, V - np.nan_to_num(umean)[:, None], 0.0)          # mean-centred, unrated = 0
    nrm = np.linalg.norm(C, axis=0)
    den = np.outer(nrm, nrm)
    S = np.divide(C.T @ C, den, out=np.zeros((N_ITEMS, N_ITEMS)), where=den > 0)   # item-item cosine
    np.fill_diagonal(S, 0.0)
    return {"R": Rm, "C": C, "umean": umean, "S": S, "gmean": float(r.mean())}


def predict(m, u, i):
    """u, i are 0-based indices (user_id - 1, restaurant_id - 1)."""
    if np.isnan(m["umean"][u]):
        return m["gmean"]                                             # user with no training rating
    rated = np.flatnonzero(m["R"][u])
    s = m["S"][i, rated]
    keep = s > 0
    if not keep.any():
        return float(m["umean"][u])                                   # no positive-similarity neighbour
    cand, sc = rated[keep], s[keep]
    top = np.lexsort((cand, -sc))[:10]                                # highest similarity, ties -> smaller restaurant_id
    cand, sc = cand[top], sc[top]
    return float(m["umean"][u] + (sc * m["C"][u, cand]).sum() / np.abs(sc).sum())


tr_r, te_r = train_test_split(inter, test_size=0.2, random_state=SEED)
m_tr = fit_cf(tr_r)
y_true = te_r.rating.to_numpy(float)
p_item = np.array([predict(m_tr, u - 1, i - 1) for u, i in zip(te_r.user_id, te_r.restaurant_id)])
rmse_global = float(np.sqrt(np.mean((y_true - m_tr["gmean"]) ** 2)))
rmse_item = float(np.sqrt(np.mean((y_true - p_item) ** 2)))
print(f"Sparsity {sparsity:.4f} | test RMSE global-mean {rmse_global:.4f} | item-based {rmse_item:.4f}")
assert rmse_item < rmse_global

m_all = fit_cf(inter)                                                  # refit on ALL ratings for the final lists
tops = []
for uid in (1, 2, 3):
    free = np.flatnonzero(~m_all["R"][uid - 1])
    preds = sorted(((round(predict(m_all, uid - 1, i), 6), int(i + 1)) for i in free), key=lambda t: (-t[0], t[1]))[:5]
    tops.append([uid, int(m_all["R"][uid - 1].sum()), ", ".join(f"{rid} ({p:.4f})" for p, rid in preds)])
    print(f"User {uid} top-5: {[rid for _, rid in preds]}")
top_tbl = pd.DataFrame(tops, columns=["user_id", "ratings given", "top-5 restaurants (predicted rating)"])

R += ["## 5. Item-based collaborative filtering", "",
      f"Matrix sparsity = 1 - {len(inter)} / ({N_USERS} x {N_ITEMS}) = **{sparsity:.4f}**.", "",
      "Method: 20% of the ratings held out at random (seed 42); the user-restaurant matrix is built from the 80% training ratings and each "
      "user's ratings are mean-centred by that user's training mean; item-item cosine similarity between the centred columns (unrated = 0). "
      "Prediction for user u and restaurant i: take the restaurants u rated in training with positive similarity to i, keep the 10 with the "
      "highest similarity (ties by smaller restaurant_id), predict u's mean + sum(sim x centred rating) / sum(|sim|); if there is no such "
      "neighbour predict u's mean; if u has no training rating predict the global training mean.", "",
      md_table(pd.DataFrame({"predictor": ["global training mean", "item-based CF"], "test RMSE": [rmse_global, rmse_item]})), "",
      "(One reason in your own words, grounded in the sparsity figure, why the item-based predictor is lower or higher.)", "",
      "Top-5 lists (similarities and user means refit on all ratings; restaurants the user already rated anywhere are excluded; ordered by "
      "predicted rating rounded to 6 decimals, ties by smaller restaurant_id):", "", md_table(top_tbl), ""]

with open("reports/partC_customer_intelligence.md", "w") as f:
    f.write("\n".join(R))
print("Wrote reports/partC_customer_intelligence.md")