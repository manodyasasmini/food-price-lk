"""Sri Lanka food-price forecaster (CBSL Daily Price Report) – Streamlit app.

Run locally:  streamlit run streamlit_app.py
The app only *serves* the model trained in food_price_forecasting.ipynb: features are produced by the same
`foodprice.features` code, so training and serving cannot drift apart.
"""
from __future__ import annotations
import json
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from foodprice import data as fd, features as ff, predict as fp, exog as fx

ROOT = Path(__file__).parent
_EX = fx.load_exog()
EXOG_END = f"{_EX.index.max():%d %b %Y}" if _EX is not None else "n/a"
st.set_page_config(page_title="Sri Lanka Food Price Forecast", page_icon="🍅", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1180px}
.hero {background: linear-gradient(120deg,#1f4d38,#2f6b4f); color:#fff; padding:20px 26px; border-radius:18px; margin-bottom:14px}
.hero h1 {margin:0; font-size:1.8rem} .hero p {margin:4px 0 0; color:#dcebe0}
.card {background:#f2f6f0; border-radius:16px; padding:14px 18px; height:100%}
.card .lab {font-size:.8rem; color:#5a7064; text-transform:uppercase; letter-spacing:.04em}
.card .val {font-size:1.7rem; font-weight:700; color:#1f4d38} .card .sub {font-size:.85rem; color:#3d5247}
.up {color:#c0392b} .down {color:#2f6b4f} .flat {color:#6b7b70}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading model …")
def get_bundle():
    try:
        return fp.load_bundle(ROOT / "models" / "bundle.joblib")
    except Exception:                      # e.g. pickled with another scikit-learn version -> retrain once (~1 min)
        from foodprice import train
        clean = pd.read_csv(ROOT / "data" / "prices_clean.csv", parse_dates=["date"])
        metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text())
        return train.train_bundle(clean, metrics)

@st.cache_data(show_spinner="Preparing price history …")
def get_data():
    clean = pd.read_csv(ROOT / "data" / "prices_clean.csv", parse_dates=["date"])
    b = get_bundle()
    X = fp.prepare(clean, b)
    return clean, X

@st.cache_data
def get_metrics():
    p = ROOT / "outputs" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}

bundle = get_bundle(); clean, X = get_data(); M = get_metrics()
last_day = clean["date"].max()

st.markdown(f"""<div class="hero"><h1>🍅 Sri Lanka Food Price Forecast</h1>
<p>Predicts the price 7 days ahead, an 80 % range and the direction (up / flat / down) for {clean['item'].nunique()} food items in
Pettah, Dambulla, Narahenpita, Peliyagoda and Negombo markets · data: Central Bank of Sri Lanka Daily Price Report, latest report {last_day:%d %b %Y}</p></div>""",
            unsafe_allow_html=True)

def card(label, value, sub="", cls=""):
    return f'<div class="card"><div class="lab">{label}</div><div class="val {cls}">{value}</div><div class="sub">{sub}</div></div>'

def nice(s): return s.title().replace("(Imp)", "(Imported)")

tab1, tab2, tab3 = st.tabs(["🔮 Forecast an item", "📋 Market board", "ℹ️ About the model"])

# ------------------------------------------------------------------ tab 1
with tab1:
    c1, c2, c3 = st.columns([2, 2, 1.4])
    sections = {"vegetables": "Vegetables", "fruits": "Fruits", "fish": "Fish", "rice": "Rice", "other": "Other staples"}
    items_by_sec = clean.drop_duplicates("item").groupby("section")["item"].apply(sorted).to_dict()
    sec = c1.selectbox("Category", [s for s in sections if s in items_by_sec], format_func=lambda s: sections[s], index=0)
    item = c1.selectbox("Item", items_by_sec[sec], format_func=nice)
    mk_opts = sorted(clean.loc[clean["item"] == item, "market"].unique())
    market = c2.selectbox("Market", mk_opts, format_func=fp.pretty_market, index=min(mk_opts.index("RT_Pettah"), len(mk_opts) - 1) if "RT_Pettah" in mk_opts else 0)
    dates = clean.loc[(clean["item"] == item) & (clean["market"] == market), "date"]
    as_of = c3.date_input("Forecast from (report date)", value=dates.max().date(), min_value=dates.min().date() + pd.Timedelta(days=60), max_value=dates.max().date())
    st.caption("Pick any past date to see what the model would have said that day; the default is the latest report.")

    key = f"{item}|{market}"
    series = X[(X["key"] == key) & (X["date"] <= pd.Timestamp(as_of))]
    if series.empty:
        st.warning("No report for this item and market on or before that date.")
    else:
        row = fp.forecast(series.tail(1), bundle).iloc[0]
        unit = clean.loc[clean["item"] == item, "unit"].iloc[0].replace("Rs./", "per ")
        stale = (pd.Timestamp(as_of) - row["date"]).days
        if stale > 3:
            st.info(f"Latest price for this series on or before the chosen date is from {row['date']:%d %b %Y} ({stale} days earlier); the forecast is relative to that day.")
        chg = row["pred_change"] * 100
        dcls = {"up": "up", "down": "down", "flat": "flat"}[row["direction"]]
        arrow = {"up": "▲ Up", "down": "▼ Down", "flat": "▬ Flat"}[row["direction"]]
        target_day = row["date"] + pd.Timedelta(days=bundle["horizon"])
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(card("Price on report day", f"Rs. {row['price']:,.0f}", f"{unit} · {row['date']:%d %b %Y}"), unsafe_allow_html=True)
        k2.markdown(card(f"Forecast for {target_day:%d %b}", f"Rs. {row['pred_price']:,.0f}", f"{chg:+.1f}% vs report day"), unsafe_allow_html=True)
        k3.markdown(card("80% range", f"{row['lo_price']:,.0f} – {row['hi_price']:,.0f}", "4 in 5 weeks should land inside"), unsafe_allow_html=True)
        k4.markdown(card("Direction (±3% band)", arrow, f"P(up) {row['p_up']:.0%} · P(flat) {row['p_flat']:.0%} · P(down) {row['p_down']:.0%}", dcls), unsafe_allow_html=True)

        if row["section"] in bundle.get("naive_sections", []):
            st.info("For this category the model showed no advantage over “the price stays the same” in validation, so the **price forecast is no change**. "
                    "The 80 % range and the direction probabilities still come from the model.")
        hist = series.tail(150)[["date", "price"]].rename(columns={"price": "Price"})
        base = alt.Chart(hist).mark_line(color="#2f6b4f", strokeWidth=2).encode(x=alt.X("date:T", title=None), y=alt.Y("Price:Q", title=f"Rs. {unit}", scale=alt.Scale(zero=False)))
        fc = pd.DataFrame({"date": [row["date"], target_day], "mid": [row["price"], row["pred_price"]], "lo": [row["price"], row["lo_price"]], "hi": [row["price"], row["hi_price"]]})
        band = alt.Chart(fc).mark_area(opacity=.22, color="#e8743b").encode(x="date:T", y="lo:Q", y2="hi:Q")
        line = alt.Chart(fc).mark_line(color="#e8743b", strokeDash=[6, 4], strokeWidth=2.5).encode(x="date:T", y="mid:Q")
        pt = alt.Chart(fc.tail(1)).mark_point(color="#e8743b", size=120, filled=True).encode(x="date:T", y="mid:Q")
        st.altair_chart((base + band + line + pt).properties(height=330), use_container_width=True)

        if row["margin"] == row["margin"]:
            st.caption(f"Retail–wholesale margin in this city: {np.exp(row['margin']) - 1:+.0%} · last-7-day move: {np.exp(row['ret7']) - 1:+.1%} · "
                       f"market-wide 7-day move of similar items: {np.exp(row['section_ret7']) - 1:+.1%}" if row["section_ret7"] == row["section_ret7"] else "")
        st.caption("⚠️ Educational forecast, not financial advice. Food prices react to weather, imports and policy that the model cannot see.")

# ------------------------------------------------------------------ tab 2
with tab2:
    d1, d2 = st.columns(2)
    market2 = d1.selectbox("Market", sorted(clean["market"].unique()), format_func=fp.pretty_market, index=sorted(clean["market"].unique()).index("RT_Pettah"))
    day2 = d2.date_input("Report date", value=last_day.date(), min_value=(clean["date"].min() + pd.Timedelta(days=60)).date(), max_value=last_day.date(), key="board_date")
    rows = fp.latest_rows(X, market2, pd.Timestamp(day2))
    rows = rows[rows["date"] >= pd.Timestamp(day2) - pd.Timedelta(days=5)]
    if rows.empty:
        st.warning("No reports for that market around that date.")
    else:
        t = fp.forecast(rows, bundle)
        t["Item"] = t["item"].map(nice); t["Category"] = t["section"].map(sections)
        show = t.assign(**{"Price": t["price"].round(0), "Forecast": t["pred_price"].round(0), "Change %": (t["pred_change"] * 100).round(1),
                           "Low": t["lo_price"].round(0), "High": t["hi_price"].round(0),
                           "Direction": t["direction"].map({"up": "▲ up", "down": "▼ down", "flat": "▬ flat"}),
                           "P(up)": (t["p_up"] * 100).round(0), "P(down)": (t["p_down"] * 100).round(0)})
        cols = ["Category", "Item", "Price", "Forecast", "Change %", "Low", "High", "Direction", "P(up)", "P(down)"]
        show = show[cols].sort_values("Change %", ascending=False)
        st.dataframe(show, hide_index=True, use_container_width=True, height=520,
                     column_config={"Change %": st.column_config.NumberColumn(format="%+.1f"), "P(up)": st.column_config.ProgressColumn("P(up) %", min_value=0, max_value=100, format="%d"),
                                    "P(down)": st.column_config.ProgressColumn("P(down) %", min_value=0, max_value=100, format="%d")})
        st.download_button("⬇️ Download this table (CSV)", show.to_csv(index=False).encode(), file_name=f"forecast_{market2}_{day2}.csv", mime="text/csv")
        nv = [sections.get(x, x) for x in bundle.get("naive_sections", [])]
        if nv: st.caption("Price forecast = no change for: " + ", ".join(nv) + " (no demonstrated gain over the naive forecast in validation); range and direction still come from the model.")
        st.caption("Prices in Rs. per kg (coconut per nut, eggs each, coconut oil per litre). Forecast horizon: 7 days after each item's latest report.")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("How the forecast is made")
    st.markdown(f"""
* **Data** – {len(clean):,} daily prices of {clean['item'].nunique()} items in 9 markets, {clean['date'].min():%b %Y} – {last_day:%b %Y}, extracted from CBSL's daily PDF reports.
* **Target** – the 7-day-ahead relative price change; the Rupee forecast is `today's price × exp(prediction)`.
* **Model** – `{bundle['model_name']}` (gradient-boosted trees) with {len(bundle['feats'])} features: own momentum and trend, volatility, same item in other markets, retail–wholesale margin, market-wide momentum, weather (rainfall, temperature) and fuel prices. Weather and fuel files end on {EXOG_END}; later days reuse the last known values.
* **Range** – 10 %/90 % quantile models, calibrated with conformalised quantile regression. **Direction** – a gradient-boosted classifier with a ±3 % flat band.
* **Trained until** {bundle['trained_until']} · scikit-learn {bundle['versions']['sklearn']}.
""")
    tr = M.get("test_regression", {}); td = M.get("test_direction", {}); rg = M.get("test_range", {})
    if tr:
        final_key = [k for k in tr if k.endswith("(final)")][0]; naive_key = [k for k in tr if k.startswith("random walk")][0]
        st.subheader(f"Honest performance on unseen data ({M['split']['test_start']} → {M['split']['last_report_date']})")
        a, b, c, d = st.columns(4)
        a.metric("Mean error (Rs.)", f"{tr[final_key]['MAE_LKR']:.1f}", f"{tr[final_key]['MAE_LKR'] - tr[naive_key]['MAE_LKR']:+.1f} vs 'same price'", delta_color="inverse")
        b.metric("Error removed (RMSE)", f"{tr[final_key]['skill_%']:.1f}%", "vs 'same price' baseline")
        dk = [k for k in td if k.endswith("(final)")][0]
        c.metric("Direction macro-F1", f"{td[dk]['macro_F1']:.2f}", f"{td[dk]['macro_F1'] - td['majority class']['macro_F1']:+.2f} vs majority", )
        d.metric("80% range coverage", f"{rg['coverage']:.0%}", "target 80%")
        st.caption("Metrics come from the notebook (`outputs/metrics.json`): the model is trained before 2025 and tested on the following period.")
    figs = ["13_reliability_coverage", "14_importance", "09_ablation", "10_horizon"]
    for f in figs:
        p = ROOT / "outputs" / "figures" / f"{f}.png"
        if p.exists(): st.image(str(p), use_container_width=True)
    st.subheader("Limitations")
    st.markdown("""
* CBSL prices are survey quotes, rounded and not transaction data; rice prices barely move, so the forecast adds little for rice.
* Weather and fuel are inputs, but only as regional averages and price levels; cyclones, import policy, taxes and festivals cannot be anticipated.
* The 80 % range is a statistical band, not a guarantee. Treat the forecast as decision support, not advice.
""")
    st.markdown("Source code, notebook and dataset: see the repository README. Data © Central Bank of Sri Lanka, used for educational purposes.")
