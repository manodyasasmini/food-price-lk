"""Splits, metrics, models, tuning and calibration used by the notebook and the app."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import (HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              RandomForestRegressor, ExtraTreesRegressor)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score, accuracy_score
from sklearn.model_selection import ParameterSampler

try:                                    # LightGBM is optional: it is added to the comparison when installed
    import lightgbm as lgb
    HAVE_LGBM = True
except Exception:                       # pragma: no cover
    lgb, HAVE_LGBM = None, False

SEED = 42

# ---------------------------------------------------------------- splits
def time_split(X: pd.DataFrame, horizon: int, test_start: str, val_start: str):
    """Chronological split with a purge gap: a training row's target date must be before the next block."""
    ts, vs = pd.Timestamp(test_start), pd.Timestamp(val_start)
    gap = pd.Timedelta(days=horizon)
    lab = X[X["y"].notna()]
    train = lab[lab["date"] + gap < ts]
    fit = lab[lab["date"] + gap < vs]                # training part when a validation block is needed
    val = lab[(lab["date"] >= vs) & (lab["date"] + gap < ts)]
    test = lab[lab["date"] >= ts]
    return train, fit, val, test

def cv_folds(X: pd.DataFrame, horizon: int, edges: list[str]):
    """Expanding-window folds: validate on [edges[i], edges[i+1]), train strictly before edges[i]-horizon."""
    gap = pd.Timedelta(days=horizon); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        out.append(((X["date"] + gap < a).values, ((X["date"] >= a) & (X["date"] < b)).values))
    return out

# ---------------------------------------------------------------- metrics
def reg_metrics(y, p, price=None, next_price=None) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    m = {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p))}
    if price is not None:
        pp = np.asarray(price) * np.exp(p); a = np.asarray(next_price)
        m["MAE_LKR"] = float(np.mean(np.abs(a - pp))); m["MAPE_%"] = float(np.mean(np.abs(a - pp) / a) * 100)
    return m

def skill(rmse_model: float, rmse_naive: float) -> float:
    """1 - RMSE_model / RMSE_naive : share of the naive model's error that is removed."""
    return 1.0 - rmse_model / rmse_naive

def clf_metrics(y, p) -> dict:
    return {"accuracy": float(accuracy_score(y, p)), "macro_F1": float(f1_score(y, p, average="macro"))}

# ---------------------------------------------------------------- models
def make_hgb(**kw) -> HistGradientBoostingRegressor:
    p = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0,
             loss="squared_error", random_state=SEED, early_stopping=False)
    p.update(kw); return HistGradientBoostingRegressor(**p)

def make_rf(**kw): return RandomForestRegressor(**{**dict(n_estimators=120, max_depth=14, min_samples_leaf=60, max_features=0.5, max_samples=0.35, n_jobs=-1, random_state=SEED), **kw})
def make_et(**kw): return ExtraTreesRegressor(**{**dict(n_estimators=120, max_depth=16, min_samples_leaf=60, max_features=0.6, max_samples=0.35, bootstrap=True, n_jobs=-1, random_state=SEED), **kw})
def make_lgbm(**kw):
    return lgb.LGBMRegressor(**{**dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, verbose=-1, n_jobs=-1), **kw})

class Imputed:
    """Wrap a sklearn forest (no NaN support in older versions): median-impute then predict."""
    def __init__(self, est): self.est = est
    def fit(self, X, y):
        self.med_ = pd.DataFrame(X).median(); self.est.fit(pd.DataFrame(X).fillna(self.med_), y); return self
    def predict(self, X): return self.est.predict(pd.DataFrame(X).fillna(self.med_))
    def __getattr__(self, k): return getattr(self.est, k)

def fit_timed(model, X, y):
    t = time.perf_counter(); model.fit(X, y); return model, time.perf_counter() - t

def tune_hgb(X: pd.DataFrame, feats, folds, n_iter=14, seed=SEED, loss="squared_error"):
    """Random search with expanding-window time folds. Returns (results dataframe, best params)."""
    space = {"learning_rate": [0.02, 0.03, 0.05, 0.08], "max_iter": [150, 250, 400],
             "max_leaf_nodes": [7, 15, 31, 63], "min_samples_leaf": [50, 100, 200, 400],
             "l2_regularization": [0.0, 1.0, 5.0, 20.0], "max_features": [0.5, 0.75, 1.0]}
    rows = []
    for i, prm in enumerate(ParameterSampler(space, n_iter=n_iter, random_state=seed)):
        sc, t0 = [], time.perf_counter()
        for tr, va in folds:
            m = make_hgb(loss=loss, **prm).fit(X.loc[tr, feats], X.loc[tr, "y"])
            sc.append(np.sqrt(mean_squared_error(X.loc[va, "y"], m.predict(X.loc[va, feats]))))
        rows.append({**prm, "cv_RMSE": float(np.mean(sc)), "fold_RMSE": [round(s, 4) for s in sc], "sec": time.perf_counter() - t0})
    res = pd.DataFrame(rows).sort_values("cv_RMSE").reset_index(drop=True)
    best = {k: res.loc[0, k] for k in space}
    best = {k: (int(v) if k in ("max_iter", "max_leaf_nodes", "min_samples_leaf") else float(v)) for k, v in best.items()}
    return res, best

# ---------------------------------------------------------------- blending / intervals / direction
def nnls_blend(P_val: np.ndarray, y_val: np.ndarray):
    """non-negative weights (sum normalised to 1) that minimise squared error on a validation block."""
    w, _ = nnls(P_val, y_val); w = w / w.sum() if w.sum() > 0 else np.ones(P_val.shape[1]) / P_val.shape[1]
    return w

def make_quantile(alpha, **kw):
    p = dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0,
             loss="quantile", quantile=alpha, random_state=SEED); p.update(kw)
    return HistGradientBoostingRegressor(**p)

def cqr_offset(lo_val, hi_val, y_val, coverage=0.8) -> float:
    """conformalised quantile regression: widen (or narrow) the band so val coverage reaches the target."""
    s = np.maximum(lo_val - y_val, y_val - hi_val)
    n = len(s); level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(s, level))

def make_clf(**kw):
    p = dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0, random_state=SEED)
    p.update(kw); return HistGradientBoostingClassifier(**p)

def band_to_price(price, lo, hi, offset=0.0):
    return np.asarray(price) * np.exp(np.asarray(lo) - offset), np.asarray(price) * np.exp(np.asarray(hi) + offset)

# ---------------------------------------------------------------- ensembles
class Averager:
    """Equal-weight voting ensemble (works with models that have fit/predict)."""
    def __init__(self, models): self.models = models
    def fit(self, X, y):
        for m in self.models: m.fit(X, y)
        return self
    def predict(self, X): return np.mean([m.predict(X) for m in self.models], axis=0)

def make_ridge():
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))

def predict_ms_per_1k(model, X, repeat=3) -> float:
    """average prediction latency in milliseconds per 1,000 rows."""
    Xs = X.iloc[: min(len(X), 20000)]; best = []
    for _ in range(repeat):
        t = time.perf_counter(); model.predict(Xs); best.append(time.perf_counter() - t)
    return float(min(best) / len(Xs) * 1000 * 1000)
