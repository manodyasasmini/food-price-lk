"""Loading and cleaning of the parsed CBSL Daily Price Report data (see parse_cbsl.py)."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

# canonical item names: every spelling variant used by CBSL between 2017 and 2026 maps to one name
_ALIASES = {
    "tomatoes": "tomato", "potatoes (imp)": "potato (imp)", "potatoes (local)": "potato (local)",
    "red onions (imp)": "red onion (imp)", "red onions (local)": "red onion (local)",
    "big onions (imp)": "big onion (imp)", "big onions (local)": "big onion (local)",
    "dried chillies (imp)": "dried chilli (imp)", "dried chillie (imp)": "dried chilli (imp)",
    "green chillie": "green chilli", "egg (white)": "egg", "eggs": "egg", "sugar (white)": "sugar",
    "sprats": "sprat", "sprat (imp)": "sprat", "coconut (avg.)": "coconut", "coconut oil": "coconut oil",
    "katta (imp)": "katta", "red dhal1": "red dhal", "dhal (small)": "red dhal", "dhal": "red dhal",
    "kekulu red": "kekulu (red)", "kekulu white": "kekulu (white)", "banana (sour)": "banana (sour)",
}

def clean_item(name: str) -> str:
    s = str(name).strip().lower()
    s = s.replace("-", " ")
    s = re.sub(r"\blmp\b", "imp", s)                 # typo used in several reports
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*\(\s*", " (", s)
    s = re.sub(r"\s*\)", ")", s)
    s = re.sub(r"\)\s*\(", ") (", s)
    return _ALIASES.get(s, s)

def load_raw(path="data/prices_long.csv") -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])

def clean(raw: pd.DataFrame, min_obs: int = 300, spike_ratio: float = 2.5):
    """Return (tidy dataframe, report dict). One row per date x item x market with a valid price."""
    rep = {"raw_rows": int(len(raw))}
    d = raw.copy()
    d["item"] = d["item"].map(clean_item)
    d["unit"] = d["unit"].astype(str).str.replace("kg", "Kg", case=False).str.replace("KG", "Kg")
    rep["missing_price_rows"] = int(d.price_today.isna().sum())
    d = d[d.price_today.notna() & (d.price_today > 0)]
    # the same item/market/day can appear twice (e.g. a table repeated across sections): keep the median
    before = len(d)
    sec = d.groupby("item")["section"].agg(lambda s: s.value_counts().index[0])
    unit = d.groupby("item")["unit"].agg(lambda s: s.value_counts().index[0])
    d = d.groupby(["item", "market", "date"], as_index=False).agg(price=("price_today", "median"))
    rep["duplicate_rows_merged"] = int(before - len(d))
    d["section"] = d["item"].map(sec); d["unit"] = d["item"].map(unit)
    d = d.sort_values(["item", "market", "date"]).reset_index(drop=True)
    # parsing / typing errors show up as one-off spikes: compare with the centred rolling median of 9 reports
    key = d["item"] + "|" + d["market"]
    med = d.groupby(key)["price"].transform(lambda s: s.rolling(9, center=True, min_periods=3).median())
    ratio = d["price"] / med
    spike = (ratio > spike_ratio) | (ratio < 1 / spike_ratio)
    rep["spikes_removed"] = int(spike.sum())
    rep["spike_examples"] = d[spike].head(8).assign(median=med[spike].round(1)).to_dict("records")
    d = d[~spike]
    n = d.groupby(d["item"] + "|" + d["market"])["price"].transform("size")
    rep["rows_dropped_short_series"] = int((n < min_obs).sum())
    d = d[n >= min_obs].reset_index(drop=True)
    rep.update(clean_rows=int(len(d)), n_series=int((d["item"] + "|" + d["market"]).nunique()),
               n_items=int(d["item"].nunique()), n_days=int(d["date"].nunique()),
               first_date=str(d["date"].min().date()), last_date=str(d["date"].max().date()))
    return d, rep
