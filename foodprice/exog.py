"""External drivers: NASA POWER weather (4 stations) and Ceypetco fuel prices -> one row per calendar day.

Raw inputs live in data/weather/*.csv (NASA POWER daily CSV) and data/fuel/scrap.txt (Ceypetco price table, tab
separated, dd.mm.yyyy). `python -m foodprice.exog` writes data/external/exog_daily.csv, which build_features reads.
Every value at day t uses information available on day t: weather is lagged WEATHER_LAG days (reanalysis
latency), fuel prices are known on their effective date.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXOG_PATH = ROOT / "data" / "external" / "exog_daily.csv"
WEATHER_LAG = 3
WEATHER_FEATURES = ["rain_7d", "rain_30d", "rain_90d_anom", "temp_30d_anom"]
FUEL_FEATURES = ["diesel_ret28", "diesel_ret90", "petrol_ret28", "diesel_year_gap", "days_since_fuel_rev"]
EXOG_FEATURES = WEATHER_FEATURES + FUEL_FEATURES

def read_weather(path: Path) -> pd.DataFrame:
    lines = path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("YEAR,DOY"))
    df = pd.read_csv(path, skiprows=start)
    df = df.replace(-999, np.nan)
    df["date"] = pd.to_datetime(df["YEAR"].astype(str), format="%Y") + pd.to_timedelta(df["DOY"] - 1, unit="D")
    return df.set_index("date")[["PRECTOTCORR", "T2M"]]

def read_fuel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["date"] = pd.to_datetime(df["Date"].astype(str).str.extract(r"(\d{1,2}\.\d{1,2}\.\d{4})")[0], format="%d.%m.%Y")
    df = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    return df[["LP 92", "LAD"]].rename(columns={"LP 92": "petrol92", "LAD": "diesel"}).astype(float)

def build_exog(weather_dir: Path, fuel_file: Path, end: str | None = None) -> pd.DataFrame:
    ws = [read_weather(p) for p in sorted(Path(weather_dir).glob("*.csv"))]
    rain = sum(w["PRECTOTCORR"] for w in ws) / len(ws)
    temp = sum(w["T2M"] for w in ws) / len(ws)
    end = pd.Timestamp(end) if end else rain.index.max()
    idx = pd.date_range("2017-01-01", end, freq="D")
    rain = rain.reindex(idx).shift(WEATHER_LAG); temp = temp.reindex(idx).shift(WEATHER_LAG)
    out = pd.DataFrame(index=idx)
    out["rain_7d"] = rain.rolling(7, min_periods=5).mean()
    out["rain_30d"] = rain.rolling(30, min_periods=20).mean()
    out["rain_90d_anom"] = rain.rolling(90, min_periods=60).mean() - rain.rolling(365, min_periods=180).mean()
    out["temp_30d_anom"] = temp.rolling(30, min_periods=20).mean() - temp.rolling(365, min_periods=180).mean()
    fuel = read_fuel(fuel_file)
    f = fuel.reindex(fuel.index.union(idx)).sort_index().ffill().reindex(idx)
    ld, lp = np.log(f["diesel"]), np.log(f["petrol92"])
    out["diesel_ret28"] = ld - ld.shift(28); out["diesel_ret90"] = ld - ld.shift(90); out["petrol_ret28"] = lp - lp.shift(28)
    out["diesel_year_gap"] = ld - ld.rolling(365, min_periods=60).mean()
    rev = pd.Series(np.where(f["diesel"].diff().fillna(0).ne(0) | f["petrol92"].diff().fillna(0).ne(0), idx, pd.NaT))
    rev = pd.Series(rev.values, index=idx, dtype="datetime64[ns]").ffill()
    out["days_since_fuel_rev"] = (pd.Series(idx, index=idx) - rev).dt.days.clip(upper=120)
    out.index.name = "date"
    return out[EXOG_FEATURES]

def load_exog(path: Path | None = None) -> pd.DataFrame | None:
    p = Path(path or EXOG_PATH)
    return pd.read_csv(p, parse_dates=["date"]).set_index("date") if p.exists() else None

def extend_to(exog: pd.DataFrame, end) -> pd.DataFrame:
    """forward-fill the last known row to cover forecast days after the data ends."""
    idx = pd.date_range(exog.index.min(), max(pd.Timestamp(end), exog.index.max()), freq="D")
    return exog.reindex(idx).ffill()

def main():
    ex = build_exog(ROOT / "data" / "weather", ROOT / "data" / "fuel" / "scrap.txt")
    EXOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ex.to_csv(EXOG_PATH, float_format="%.5f")
    print("wrote", EXOG_PATH, ex.shape, ex.index.min().date(), "->", ex.index.max().date())

if __name__ == "__main__":
    main()
