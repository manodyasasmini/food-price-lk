# 🍅 Forecasting Sri Lankan Food Prices (CBSL Daily Price Report)

**CM3720 Machine Learning – Continuous Assessment** · S.M.S. Abeyrathne (235501H) · Department of Computational Mathematics, University of Moratuwa

| | |
|---|---|
| 🔗 **Live app** | `https://food-price-lk-okuzgg2rpkqbnsmmpzjxpa.streamlit.app/` |
| 📦 **Dataset** | `https://github.com/manodyasasmini/food-price-lk/tree/main/data` (data card: [`DATASET_CARD.md`](DATASET_CARD.md)) |
| 💻 **Repository** | `https://github.com/manodyasasmini/food-price-lk` |

## Problem
Food is the biggest household expense in Sri Lanka and prices moved sharply after 2022. Given the Central Bank of Sri Lanka (CBSL) **Daily Price Report**, the system predicts for every item × market:

1. the **price 7 days ahead** (Rs.),
2. an **80 % prediction range**, and
3. the **direction** – down / flat / up (±3 % band) – with probabilities.

## Data
CBSL publishes a PDF every working day; there is no table to download. This repository contains the whole pipeline that builds one: **2,330 daily reports (Jan 2017 – Dec 2026) → 353,455 parsed rows → 294,036 clean observations** of 42 items in 9 markets (186 series). See [`DATASET_CARD.md`](DATASET_CARD.md).

**External drivers.** Two extra daily series are joined as market-wide features: **weather** – NASA POWER rainfall and temperature averaged over Colombo, Kandy, Dambulla and Nuwara Eliya (`data/weather/*.csv`, lagged 3 days to mimic reanalysis latency) – and **fuel** – Ceypetco petrol-92 / auto-diesel price revisions (`data/fuel/scrap.txt`). `python -m foodprice.exog` turns them into `data/external/exog_daily.csv`. Test-period effect (diagnostic table in the notebook): RMSE skill 7.1 % without → **8.0 %** with both; weather carries most of the gain, fuel alone did not help on the test period.

## Model and results
Gradient-boosted trees (`HistGradientBoosting (tuned)`), tuned with time-ordered cross-validation, plus quantile models (80 % range, conformalised) and a gradient-boosted direction classifier. Simple models appear **only as baselines** (random walk, ridge, logistic regression, single decision tree), as the assignment requires.

Evaluation on data the model never saw (**trained before 2025-01-01, tested 2025-01-01 → 2026-12-04**, 63,809 predictions):

| Price forecast, 7 days ahead | MAE (Rs.) | MAPE % | RMSE (log change) | error removed vs random walk % |
|---|---|---|---|---|
| random walk (price stays the same) | 43.7 | 10.2 | 0.1729 | 0.0 |
| ridge regression (baseline) | 44.7 | 10.5 | 0.1620 | 6.3 |
| HistGradientBoosting (tuned) (no safeguard) | 42.3 | 10.0 | 0.1591 | 8.0 |
| HistGradientBoosting (tuned) + no-change safeguard (final) | 41.6 | 9.8 | 0.1601 | 7.4 |

| Direction (down / flat / up) | accuracy % | macro-F1 |
|---|---|---|
| majority class | 46.2 | 0.211 |
| logistic regression | 51.8 | 0.504 |
| single decision tree | 56.5 | 0.549 |
| gradient-boosted classifier (final) | 62.2 | 0.602 |

* RMSE improvement over "same price as today": **7.4 %** (95 % bootstrap interval 6.8 … 8.1 %).
* The nominal 80 % range contained **80.7 %** of the actual prices on the test period.
* Honest reading: food prices are sticky and noisy, so the gain over "price stays the same" is real but modest in Rupees; the direction probabilities and the calibrated range are the most useful outputs. Where validation showed no gain over "price stays the same" (rice is the clearest case – an administered price), the point forecast falls back to *no change*; sections using the fallback: **other, rice**.

| Section | test rows | naive MAPE % | model MAPE % | RMSE skill % |
|---|---|---|---|---|
| fish | 7,991 | 12.9 | 11.7 | 11.5 |
| fruits | 7,402 | 9.5 | 9.7 | 7.9 |
| other | 20,235 | 5.4 | 5.4 | 0.0 |
| rice | 9,724 | 0.6 | 0.6 | 0.0 |
| vegetables | 18,457 | 19.4 | 18.6 | 7.7 |

The notebook documents what went wrong along the way (a parser that silently dropped 2019–20, leaky shuffled CV, price-level targets that break after 2022, harmful calendar features) and how each was fixed.

## Repository layout
```
├── food_price_forecasting.ipynb   # full workflow: data → EDA → experiments (incl. failures) → final test → export
├── streamlit_app.py               # the deployed web app
├── foodprice/                     # shared code: cleaning, features, modelling, prediction, training
├── download_cbsl_price_reports.py # step 1: download the daily PDFs
├── parse_cbsl.py, parse_legacy.py # step 2: PDF → data/prices_long.csv (3 table layouts)
├── data/prices_long.csv           # parsed raw table        data/prices_clean.csv  # published dataset
├── data/weather, data/fuel        # NASA POWER weather CSVs, Ceypetco fuel price table;  data/external = joined daily features
├── models/bundle.joblib           # trained models used by the app
├── outputs/metrics.json, outputs/figures/*.png
├── tests/test_pipeline.py         # unit tests (leakage test, split purge, target definition …)
├── requirements.txt, requirements-dev.txt, DATASET_CARD.md, README.md
```

## Setup and run
```bash
python -m venv .venv && .venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt                        # app + model
streamlit run streamlit_app.py                         # run the app locally
```
Reproduce everything (notebook, figures, model files):
```bash
pip install -r requirements-dev.txt
jupyter nbconvert --to notebook --execute --inplace food_price_forecasting.ipynb     # ~10 minutes
python -m pytest -q                                    # tests
```
Rebuild the dataset from scratch (needs internet, ~1 hour):
```bash
python download_cbsl_price_reports.py                  # -> pdfs/
python parse_cbsl.py                                   # -> data/prices_long.csv  (multi-core)
```
If `models/bundle.joblib` was saved by a different scikit-learn version, the app retrains automatically on start-up (about one minute); `python -m foodprice.train` does the same from the command line.

## Deployment
Streamlit Community Cloud: repository → *New app* → main file `streamlit_app.py`. Deployed app: `https://food-price-lk-okuzgg2rpkqbnsmmpzjxpa.streamlit.app/`.

## Method details
* **Target** `ln(p[t+7]/p[t])` – scale-free, so it survives the 2022 price level shift; forecasts are converted back to Rupees.
* **Features** (26): own momentum and trend, volatility, same item in other markets, retail–wholesale margin, market-wide momentum, item/market identity. All use only information available on the forecast day (verified by a leakage test in the notebook and in `tests/`).
* **Split** chronological with a purge gap: train < 2024-07 (selection), validation 2024-07 … 2024-12, test 2025-01-01 onwards (used once). Production models are refit on all labelled data.
* **Tuning** random search (14 configurations) with 3 expanding-window folds; best: `{'learning_rate': 0.02, 'max_iter': 400, 'max_leaf_nodes': 15, 'min_samples_leaf': 200, 'l2_regularization': 5.0, 'max_features': 0.75}`.
* **Efficiency** training takes seconds on a laptop CPU, prediction a few milliseconds per 1,000 rows, the model file is about 2 MB – cheap enough to run inside a free Streamlit Cloud instance.

## Data source and licence
Prices © Central Bank of Sri Lanka (public reports, used for education). Weather: NASA POWER (MERRA-2 reanalysis, open data). Fuel prices: Ceylon Petroleum Corporation published price revisions. Code: MIT. Please cite CBSL as the data source.
