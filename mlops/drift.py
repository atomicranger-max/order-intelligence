"""Drift detection: two-sample KS test and PSI against the training reference."""
import numpy as np
import pandas as pd
from scipy import stats

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL = {"prep_time_min"}          # excluded from the model by the Stage 1 leakage register, still monitored as a data input
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]


def _psi(e, a):
    e, a = np.where(e == 0, 1e-4, e), np.where(a == 0, 1e-4, a)       # 1e-4 added to empty bins
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, act, bins=10):
    r = pd.Series(ref).dropna().to_numpy(float)
    a = pd.Series(act).dropna().to_numpy(float)
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))    # reference quantile edges, duplicates dropped
    nb = len(edges) - 1
    if nb <= 1:
        return 0.0, 1                                                 # a single bin: PSI is 0 by definition

    def shares(x):
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)
        return np.bincount(idx, minlength=nb) / len(x)
    return _psi(shares(r), shares(a)), nb


def flag(p):
    return "no drift" if p < 0.1 else ("monitor" if p <= 0.2 else "significant drift")


def drift_table(ref, act):
    rows = []
    for c in NUMERIC:
        ks = stats.ks_2samp(ref[c].dropna(), act[c].dropna())
        p, nb = psi_numeric(ref[c], act[c])
        rows.append([c + (" (not a model feature)" if c in NOT_MODEL else ""), nb, ks.statistic, ks.pvalue, p, flag(p)])
    share = lambda d: d["weather"].fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATS).fillna(0).to_numpy()
    pw = _psi(share(ref), share(act))
    rows.append(["weather (clear, rain, heavy_rain, missing)", 4, np.nan, np.nan, pw, flag(pw)])
    return pd.DataFrame(rows, columns=["feature", "bins used", "KS statistic", "KS p-value", "PSI", "flag"])


def make_shifted(test, seed=42):
    """distance_km + 4; other weather values (incl. missing) relabelled heavy_rain until it is exactly 25% of rows."""
    d = test.copy()
    d["distance_km"] = d["distance_km"] + 4
    target = int(round(0.25 * len(d)))
    heavy = d["weather"] == "heavy_rain"
    need = target - int(heavy.sum())
    idx = np.random.default_rng(seed).choice(d.index[~heavy].to_numpy(), size=need, replace=False)
    d.loc[idx, "weather"] = "heavy_rain"
    assert int((d["weather"] == "heavy_rain").sum()) == target
    return d, need, target