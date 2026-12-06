"""Re-train the production bundle without Jupyter:   python -m foodprice.train

Uses the hyper-parameters, direction configuration, safeguard sections and interval offset that the notebook
selected on validation data (outputs/metrics.json). The notebook remains the reference: it also *selects* them.
The app falls back to this module automatically when models/bundle.joblib was pickled by an incompatible
scikit-learn version.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from . import features as ff, modeling as fm

ROOT = Path(__file__).resolve().parents[1]

def train_bundle(clean: pd.DataFrame, metrics: dict, feats: list[str] | None = None) -> dict:
    horizon = metrics["split"]["horizon_days"]; thr = metrics["split"]["direction_threshold"]
    feats = feats or metrics.get("feature_selection", {}).get("kept_features") or ff.ALL_FEATURES
    cats = ff.category_maps(clean)
    X = ff.build_features(clean, horizon=horizon, thr=thr, cats=cats)
    d = X[X["y"].notna()]
    best = metrics["tuning"]["best_params"]
    cfg = {k: (None if v == "none" else v) for k, v in metrics["direction_config"].items()}
    reg = fm.make_hgb(**best).fit(d[feats], d["y"])
    lo = fm.make_quantile(0.1).fit(d[feats], d["y"]); hi = fm.make_quantile(0.9).fit(d[feats], d["y"])
    clf = fm.make_clf(**cfg).fit(d[feats], d["y_cls"].astype(int))
    return dict(reg=reg, lo=lo, hi=hi, q_offset=metrics["range_calibration"]["cqr_offset"], clf=clf,
                naive_sections=metrics.get("naive_sections", []), feats=feats, cats=cats, horizon=horizon, thr=thr,
                model_name="HistGradientBoosting (tuned) [retrained locally]", trained_until=str(d["date"].max().date()),
                last_report=str(clean["date"].max().date()),
                versions={"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__})

def main():
    clean = pd.read_csv(ROOT / "data" / "prices_clean.csv", parse_dates=["date"])
    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    b = train_bundle(clean, metrics)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(b, ROOT / "models" / "bundle.joblib", compress=3)
    print("saved models/bundle.joblib trained until", b["trained_until"])

if __name__ == "__main__":
    main()
