"""Feature engineering shared by the notebook, the tests and the Streamlit app (no train/serve skew).

Everything is computed on a *daily calendar grid* (one column per item|market series), so a lag of k means
exactly k calendar days. A feature at day t only uses reports published on or before t.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import exog as ex

LAGS = (1, 2, 3, 7, 14, 28, 56)
FFILL_LIMIT = 10          # carry the last report forward at most 10 days when computing lagged features
CITY_PAIRS = {"WS_Pettah": "RT_Pettah", "WS_Dambulla": "RT_Dambulla",
              "WS_Peliyagoda": "RT_Peliyagoda", "WS_Negombo": "RT_Negombo"}

FEATURE_GROUPS = {
    "own_momentum": [f"ret{k}" for k in LAGS],
    "own_trend": ["ma28_gap", "ma90_gap", "year_gap"],
    "own_volatility": ["vol7", "vol28", "stale_days"],
    "cross_market": ["item_ret7_other_mkts", "item_ret28_other_mkts", "margin", "margin_chg7"],
    "market_wide": ["section_ret7", "section_ret28", "all_ret7", "all_ret28"],
    "weather": list(ex.WEATHER_FEATURES),
    "fuel": list(ex.FUEL_FEATURES),
    "calendar": ["month", "weekofyear", "dow", "doy_sin", "doy_cos"],
    "identity": ["item_c", "market_c", "section_c"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]

def series_key(item, market): return item + "|" + market

def make_wide(clean: pd.DataFrame) -> pd.DataFrame:
    """date x series matrix of observed prices (NaN where no report)."""
    k = clean["item"] + "|" + clean["market"]
    w = clean.assign(key=k).pivot(index="date", columns="key", values="price")
    full = pd.date_range(w.index.min(), w.index.max(), freq="D")
    return w.reindex(full).sort_index(axis=1)

def _bcast(vec, like: pd.DataFrame) -> pd.DataFrame:
    """repeat a per-day vector across every series column."""
    v = np.asarray(vec, dtype=float)
    return pd.DataFrame(np.repeat(v[:, None], like.shape[1], axis=1), index=like.index, columns=like.columns)

def _loo_mean(R: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """leave-one-out mean of R across columns that share a group (excludes the column itself)."""
    s = R.fillna(0.0).T.groupby(groups.values).transform("sum").T
    n = R.notna().astype(float).T.groupby(groups.values).transform("sum").T
    out = (s - R.fillna(0.0)) / (n - R.notna().astype(float)).replace(0, np.nan)
    out.columns = R.columns
    return out

def build_features(clean: pd.DataFrame, horizon: int = 7, thr: float = 0.03, cats: dict | None = None,
                   with_target: bool = True, exog: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (series, reported day). Columns: meta + ALL_FEATURES (+ y, y_cls, next_price)."""
    P = make_wide(clean)
    cols = list(P.columns)
    item_of = pd.Series([c.split("|")[0] for c in cols], index=cols)
    mkt_of = pd.Series([c.split("|")[1] for c in cols], index=cols)
    sec_map = clean.drop_duplicates("item").set_index("item")["section"]
    sec_of = item_of.map(sec_map)
    obs = P.notna()
    L = np.log(P)
    Lf = L.ffill(limit=FFILL_LIMIT)
    daynum = _bcast(np.arange(len(P)), P).where(obs).ffill()
    F = {}
    for k in LAGS: F[f"ret{k}"] = Lf - Lf.shift(k)
    F["ma28_gap"] = Lf - Lf.rolling(28, min_periods=8).mean()
    F["ma90_gap"] = Lf - Lf.rolling(90, min_periods=20).mean()
    F["year_gap"] = Lf - Lf.rolling(365, min_periods=60).mean()
    d1 = Lf.diff()
    F["vol7"] = d1.rolling(7, min_periods=3).std()
    F["vol28"] = d1.rolling(28, min_periods=10).std()
    F["stale_days"] = _bcast(np.arange(len(P)), P) - daynum
    # cross-market: same item in the other markets
    F["item_ret7_other_mkts"] = _loo_mean(F["ret7"], item_of)
    F["item_ret28_other_mkts"] = _loo_mean(F["ret28"], item_of)
    # retail minus wholesale margin in the same city (log points)
    M = pd.DataFrame(np.nan, index=P.index, columns=cols)
    for ws, rt in CITY_PAIRS.items():
        for it in item_of.unique():
            a, b = f"{it}|{ws}", f"{it}|{rt}"
            if a in Lf and b in Lf:
                m = Lf[b] - Lf[a]; M[a] = m; M[b] = m
    F["margin"] = M; F["margin_chg7"] = M - M.shift(7)
    # market-wide momentum (leave-one-out so a series never sees itself)
    F["section_ret7"] = _loo_mean(F["ret7"], sec_of)
    F["section_ret28"] = _loo_mean(F["ret28"], sec_of)
    all_g = pd.Series("all", index=cols)
    F["all_ret7"] = _loo_mean(F["ret7"], all_g); F["all_ret28"] = _loo_mean(F["ret28"], all_g)
    idx = P.index
    F["month"] = _bcast(idx.month, P)
    F["weekofyear"] = _bcast(idx.isocalendar().week.values, P)
    F["dow"] = _bcast(idx.dayofweek, P)
    ang = 2 * np.pi * idx.dayofyear.values / 365.25
    F["doy_sin"] = _bcast(np.sin(ang), P); F["doy_cos"] = _bcast(np.cos(ang), P)
    E = exog if exog is not None else ex.load_exog()
    E = ex.extend_to(E, idx[-1]).reindex(idx) if E is not None else pd.DataFrame(np.nan, index=idx, columns=ex.EXOG_FEATURES)
    for c in ex.EXOG_FEATURES: F[c] = _bcast(E[c].values, P)
    if with_target:
        nxt = L.shift(-horizon)
        F["y"] = nxt - Lf
        F["next_price"] = np.exp(nxt)
    F["price"] = P
    long = pd.concat({k: v.where(obs).stack() for k, v in F.items()}, axis=1)
    long.index.names = ["date", "key"]
    long = long[long["price"].notna()].reset_index()
    long["item"] = long["key"].str.split("|").str[0]; long["market"] = long["key"].str.split("|").str[1]
    long["section"] = long["item"].map(sec_map)
    cats = cats or category_maps(clean)
    for c in ("item", "market", "section"):
        long[f"{c}_c"] = long[c].map(cats[c]).astype("float")
    if with_target:
        long["y_cls"] = np.select([long["y"] > np.log(1 + thr), long["y"] < np.log(1 - thr)], [2, 0], 1)
        long.loc[long["y"].isna(), "y_cls"] = np.nan
    long["horizon"] = horizon
    return long.sort_values(["key", "date"]).reset_index(drop=True)

def category_maps(clean: pd.DataFrame) -> dict:
    return {c: {v: i for i, v in enumerate(sorted(clean[c].unique()))} for c in ("item", "market", "section")}
