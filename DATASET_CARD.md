# Data card – Sri Lanka Daily Food Prices (CBSL), 2017–2026

## Summary
Daily wholesale and retail prices of 42 everyday food items (vegetables, fruits, rice, fish, onions, potatoes, coconut, dhal, sugar, eggs …) in the Pettah, Dambulla, Narahenpita, Peliyagoda, Negombo and Marandagahamula markets, extracted from the Central Bank of Sri Lanka **Daily Price Report** PDFs.

* **Records:** 294,036 clean observations (`prices_clean.csv`); 353,455 raw parsed rows incl. missing prices (`prices_long.csv`).
* **Coverage:** 02 Jan 2017 – 04 Dec 2026, 2,266 report days (working days; public holidays have no report), 42 items, 9 market codes, 186 item×market series.
* **Language / country:** English, Sri Lanka. **Task examples:** price forecasting, direction classification, inflation/volatility analysis.

## Source and collection
Published by the Central Bank of Sri Lanka, Statistics Department, as "Daily Price Report" (PDF) at `cbsl.gov.lk`. PDFs were downloaded with `download_cbsl_price_reports.py` and converted with `parse_cbsl.py` / `parse_legacy.py` (pdfplumber; three different table layouts were used by CBSL over the years). Only the **"Today"** price of each report is kept; the "yesterday / previous week" columns are redundant with other days' reports.
CBSL prices are survey quotes collected from traders in the listed markets, in **Rs. per kg** unless noted (coconut per nut, eggs per piece, coconut oil per litre).

## Files and columns
**`prices_clean.csv`** – one row per date × item × market with a valid price (the dataset to use).

| column | type | description |
|---|---|---|
| `item` | string | canonical item name, e.g. `tomato`, `red onion (imp)`, `samba` |
| `market` | string | `WS_`/`RT_` = wholesale/retail + market: Pettah, Dambulla, Narahenpita, Peliyagoda, Negombo, Marandagahamula |
| `date` | date | report date (YYYY-MM-DD) |
| `price` | float | price in Rs. (see `unit`) |
| `section` | string | CBSL table: vegetables, fruits, rice, fish, other |
| `unit` | string | `Rs./Kg`, `Rs./Nut`, `Rs./Each`, `Rs./Ltr` |

**External series (not part of the price dataset):** `data/weather/*.csv` (NASA POWER daily rainfall `PRECTOTCORR` and temperature `T2M` for four locations) and `data/fuel/scrap.txt` (Ceypetco price table, Rs./litre per product, dd.mm.yyyy); both are used only as model features.

**`prices_long.csv`** – raw parser output: `date, section, item, unit, market, price_today` (includes empty prices where the report says `n.a.`, original spelling of item names).

Items by section: {'fish': 7, 'fruits': 5, 'other': 14, 'rice': 7, 'vegetables': 9}. Items: apple (imp), balaya, banana (sour), beans, big onion (imp), big onion (local), brinjal, cabbage, carrot, coconut, coconut oil, dried chilli (imp), egg, green chilli, hurulla, katta, kekulu (red), kekulu (white), kekulu (white) (imp), kelawalla, lime, linna, nadu, nadu (imp), orange (imp), papaw, paraw, pineapple, ponni samba (imp), potato (imp), potato (local), pumpkin, red dhal, red onion (imp), red onion (local), salaya, samba, snake gourd, sprat, sugar, thalapath, tomato.

## Cleaning applied (all counted in the notebook)
item-name harmonisation across years · `n.a.` rows dropped (51,257) · duplicates merged (5) · one-off spikes removed (44) · series with < 300 observations dropped (8,052 rows).

## Known limitations
* Prices are quotes, rounded to the nearest few rupees and reported once a day; they are not transaction data.
* Not every market reports every item every day (`n.a.`); availability differs by item and year (see the availability plot in the notebook).
* 7 of 2,335 reports could not be parsed and are missing; some holidays/gaps exist (e.g. 2020 lockdown weeks have many `n.a.`).
* Wholesale in Marandagahamula is rice only; fish markets are Peliyagoda and Negombo only. Item definitions changed slightly over the years (e.g. `Egg (White)` → `Egg`).
* Mapping of rice columns in 2019–20 layouts follows the table headers (Marandagahamula, Pettah, Dambulla wholesale; Pettah, Narahenpita retail) and is the least certain part of the parsing.

## Licence and attribution
The underlying prices are public statistics of the Central Bank of Sri Lanka. This derived table is shared for **educational and research use with attribution to CBSL**; check CBSL's terms before commercial use. Parsing code: MIT.

## Citation
S.M.S. Abeyrathne (2026). *Sri Lanka Daily Food Prices extracted from the CBSL Daily Price Report*. Source: Central Bank of Sri Lanka.
