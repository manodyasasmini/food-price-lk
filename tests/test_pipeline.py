"""Run with:  python -m pytest -q   (fast: uses a small synthetic panel, no PDFs needed)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foodprice import data as fd, features as ff, modeling as fm

def synthetic(n_days=500, seed=0):
    rng = np.random.default_rng(seed); dates = pd.bdate_range("2021-01-01", periods=n_days); rows = []
    for item, sec in [("tomato", "vegetables"), ("beans", "vegetables"), ("samba", "rice")]:
        for mk in ["WS_Pettah", "RT_Pettah", "RT_Dambulla"]:
            lp = np.log(100) + np.cumsum(rng.normal(0, .03, n_days))
            for d, v in zip(dates, np.exp(lp)):
                rows.append((d, sec, item, "Rs./Kg", mk, round(float(v), 1)))
    return pd.DataFrame(rows, columns=["date", "section", "item", "unit", "market", "price_today"])

def test_item_names_are_canonical():
    assert fd.clean_item("Red-Onions (lmp)") == "red onion (imp)"
    assert fd.clean_item("Tomatoes") == "tomato"
    assert fd.clean_item("Dried Chillie (Imp)") == "dried chilli (imp)"

def test_clean_removes_spikes_and_missing():
    raw = synthetic(); raw.loc[100, "price_today"] = raw.loc[100, "price_today"] * 20; raw.loc[200, "price_today"] = np.nan
    clean, rep = fd.clean(raw, min_obs=50)
    assert rep["spikes_removed"] >= 1 and rep["missing_price_rows"] == 1
    assert clean["price"].notna().all() and (clean["price"] > 0).all()

def test_features_do_not_use_future():
    clean, _ = fd.clean(synthetic(), min_obs=50); cats = ff.category_maps(clean)
    full = ff.build_features(clean, horizon=7, cats=cats)
    T = clean["date"].sort_values().iloc[300]
    part = ff.build_features(clean[clean["date"] <= T], horizon=7, cats=cats, with_target=False)
    a = part[part["date"] >= T - pd.Timedelta(days=20)].set_index(["key", "date"])[ff.ALL_FEATURES].sort_index()
    b = full.set_index(["key", "date"]).loc[a.index, ff.ALL_FEATURES].sort_index()
    assert (a.isna() == b.isna()).all().all() and float((a - b).abs().max().max()) < 1e-9

def test_target_is_log_ratio_seven_days_ahead():
    clean, _ = fd.clean(synthetic(), min_obs=50); X = ff.build_features(clean, horizon=7)
    r = X[(X["key"] == "tomato|RT_Pettah") & X["y"].notna()].iloc[10]
    nxt = clean[(clean["item"] == "tomato") & (clean["market"] == "RT_Pettah") & (clean["date"] == r["date"] + pd.Timedelta(days=7))]["price"].iloc[0]
    assert abs(r["y"] - np.log(nxt / r["price"])) < 1e-9

def test_time_split_has_no_overlap():
    clean, _ = fd.clean(synthetic(), min_obs=50); X = ff.build_features(clean, horizon=7)
    train, fit, val, test = fm.time_split(X, 7, "2022-06-01", "2022-03-01")
    assert train["date"].max() + pd.Timedelta(days=7) < pd.Timestamp("2022-06-01") <= test["date"].min()
    assert fit["date"].max() + pd.Timedelta(days=7) < pd.Timestamp("2022-03-01") <= val["date"].min()

def test_models_fit_and_predict_finite():
    clean, _ = fd.clean(synthetic(), min_obs=50); X = ff.build_features(clean, horizon=7); X = X[X["y"].notna()]
    m = fm.make_hgb(max_iter=30).fit(X[ff.ALL_FEATURES], X["y"]); p = m.predict(X[ff.ALL_FEATURES])
    assert np.isfinite(p).all() and len(p) == len(X)
    lo, hi = fm.make_quantile(0.1, max_iter=30).fit(X[ff.ALL_FEATURES], X["y"]), fm.make_quantile(0.9, max_iter=30).fit(X[ff.ALL_FEATURES], X["y"])
    off = fm.cqr_offset(lo.predict(X[ff.ALL_FEATURES]), hi.predict(X[ff.ALL_FEATURES]), X["y"].values)
    assert np.isfinite(off)

def test_cqr_hits_target_coverage():
    rng = np.random.default_rng(0); y = rng.normal(size=5000); lo, hi = np.full(5000, -.3), np.full(5000, .3)
    off = fm.cqr_offset(lo, hi, y, coverage=.8); cov = np.mean((y >= lo - off) & (y <= hi + off))
    assert abs(cov - .8) < .02


def test_exog_is_causal_and_fuel_ffilled():
    from foodprice import exog as ex
    full = ex.build_exog(ex.ROOT / "data" / "weather", ex.ROOT / "data" / "fuel" / "scrap.txt")
    # features at day t must not change when the weather record is cut at t (rolling windows look backwards only)
    cut = ex.build_exog(ex.ROOT / "data" / "weather", ex.ROOT / "data" / "fuel" / "scrap.txt", end="2024-06-30")
    a, b = cut.loc[:"2024-06-30"], full.loc[:"2024-06-30"]
    assert np.allclose(a.fillna(-1).values, b.fillna(-1).values, atol=1e-9)
    assert full["days_since_fuel_rev"].dropna().between(0, 120).all()
    assert full.loc["2026-03-12", "diesel_ret28"] != 0   # 22 Mar 2026 jump is after this date; earlier changes exist
