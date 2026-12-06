"""Inference helpers used by the Streamlit app (and tested in tests/): bundle loading and forecast tables."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import data as fd, features as ff

DIRS = ["down", "flat", "up"]

def load_bundle(path="models/bundle.joblib"):
    return joblib.load(path)

def prepare(clean: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Feature table for every report day, computed with exactly the same code as in training."""
    return ff.build_features(clean, horizon=bundle["horizon"], thr=bundle["thr"], cats=bundle["cats"], with_target=False)

def forecast(X: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Add forecast columns to rows of the feature table X (one row per item x market x day)."""
    X = X.copy(); F = X[bundle["feats"]]
    raw = bundle["reg"].predict(F)
    raw = np.where(X["section"].isin(bundle.get("naive_sections", [])), 0.0, raw)      # sections where the model has no skill
    X["pred_change"] = np.exp(raw) - 1
    X["pred_price"] = X["price"] * np.exp(raw)
    lo = bundle["lo"].predict(F) - bundle["q_offset"]; hi = bundle["hi"].predict(F) + bundle["q_offset"]
    X["lo_price"] = X["price"] * np.exp(np.minimum(lo, hi)); X["hi_price"] = X["price"] * np.exp(np.maximum(lo, hi))
    pr = bundle["clf"].predict_proba(F)
    cols = [f"p_{DIRS[c]}" for c in bundle["clf"].classes_]
    for c, name in zip(range(pr.shape[1]), cols): X[name] = pr[:, c]
    for name in ("p_down", "p_flat", "p_up"):
        if name not in X: X[name] = 0.0
    X["direction"] = X[["p_down", "p_flat", "p_up"]].idxmax(axis=1).str[2:]
    return X

def latest_rows(X: pd.DataFrame, market: str | None = None, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Most recent report row per series on or before `as_of` (optionally one market)."""
    d = X if as_of is None else X[X["date"] <= as_of]
    if market: d = d[d["market"] == market]
    return d.sort_values("date").groupby("key").tail(1)

def pretty_market(m: str) -> str:
    kind = {"WS": "Wholesale", "RT": "Retail"}[m[:2]]
    return f"{kind} · {m[3:]}"
