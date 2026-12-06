"""
Parse CBSL Daily Price Report PDFs into one tidy CSV.

    pip install pdfplumber pandas
    python parse_cbsl.py                 # reads pdfs/**/*.pdf  -> data/prices_long.csv

Output (long format, one row per date x item x market):
    date, section, item, unit, market, price_today
`market` examples: WS_Pettah, WS_Dambulla, RT_Pettah, RT_Dambulla, RT_Narahenpita
(WS = wholesale, RT = retail). For FISH the columns mean WS_Peliyagoda / WS_Negombo /
RT_Peliyagoda / RT_Negombo and are renamed accordingly.
Only the "Today" price is kept (yesterday / previous-5-day columns are redundant:
they equal the previous report's "today").
"""
import re, sys, glob, os, datetime as dt
import pdfplumber, pandas as pd

UNIT = re.compile(r"^Rs\./(kg|Kg|KG|Nut|Ltr|Each|Ltr\.?|nut|each)$", re.I)
NUM = re.compile(r"^-?[\d,]+(\.\d+)?$")
SECTIONS = {"V E G E T A B L E S": "vegetables", "O T H E R": "other", "F R U I T S": "fruits",
            "R I C E": "rice", "F I S H": "fish"}
SEC_WORDS = {"vegetables": "vegetables", "other": "other", "fruits": "fruits", "rice": "rice", "fish": "fish"}
MARKETS5 = ["WS_Pettah", "WS_Dambulla", "RT_Pettah", "RT_Dambulla", "RT_Narahenpita"]
MARKETS4 = ["WS_Pettah", "WS_Dambulla", "RT_Pettah", "RT_Dambulla"]
FISH_MAP = {"WS_Pettah": "WS_Peliyagoda", "WS_Dambulla": "WS_Negombo",
            "RT_Pettah": "RT_Peliyagoda", "RT_Dambulla": "RT_Negombo", "RT_Narahenpita": "RT_Narahenpita"}

def to_num(t):
    t = t.replace(",", "")
    try: return float(t)
    except: return None

def lines_of(page):
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=3.5)
    rows = {}
    for w in words:
        key = round(w["top"] / 3)          # group by y
        rows.setdefault(key, []).append(w)
    out = []
    for k in sorted(rows):
        ws = sorted(rows[k], key=lambda w: w["x0"])
        out.append(ws)
    # merge neighbouring keys that are the same visual line
    merged = []
    for ws in out:
        if merged and abs(ws[0]["top"] - merged[-1][0]["top"]) < 3.5:
            merged[-1] = sorted(merged[-1] + ws, key=lambda w: w["x0"])
        else:
            merged.append(ws)
    fixed = []
    for ws in merged:
        out = []
        for w in ws:
            if out and re.fullmatch(r"[\d,]+", out[-1]["text"]) and re.fullmatch(r"[\d,]+(\.\d+)?", w["text"]) and (w["x0"] - out[-1]["x1"]) < 2.0:
                p = dict(out[-1]); p["text"] = p["text"] + w["text"]; p["x1"] = w["x1"]; out[-1] = p
            else:
                out.append(w)
        fixed.append(out)
    return fixed

def parse_date(path, first_text):
    m = re.search(r"(\d{8})", os.path.basename(path))
    return dt.datetime.strptime(m.group(1), "%Y%m%d").date()

def parse_pdf(path):
    date = parse_date(path, "")
    rows_out = []
    with pdfplumber.open(path) as pdf:
        section = None
        calib = None          # x-centres of numeric columns (all, in order)
        for page in pdf.pages:
            for ws in lines_of(page):
                text = " ".join(w["text"] for w in ws)
                squeezed = re.sub(r"\s+", " ", text).strip()
                if squeezed in SECTIONS:
                    section = SECTIONS[squeezed]; continue
                if re.fullmatch(r"(Vegetables|Other|Fruits|Rice|Fish)", squeezed, re.I) and len(ws) <= 2:
                    section = SEC_WORDS[squeezed.lower()]
                if re.search(r"\bItem\b", squeezed) and re.search(r"\bUnit\b", squeezed):
                    calib = None
                uidx = next((i for i, w in enumerate(ws) if UNIT.match(w["text"])), None)
                if uidx is None or uidx == 0:
                    continue
                item = " ".join(w["text"] for w in ws[:uidx]).strip()
                item = re.sub(r"\s+", " ", item)
                vals = [w for w in ws[uidx + 1:] if NUM.match(w["text"]) or w["text"].lower().startswith("n.a")]
                if not vals:
                    continue
                centers = [(w["x0"] + w["x1"]) / 2 for w in vals]
                # calibrate columns from the first row of the table that is complete (8 or 10 tokens)
                if calib is None and len(vals) in (8, 10):
                    calib = centers
                if calib is None:
                    continue
                for w, c in zip(vals, centers):
                    j = min(range(len(calib)), key=lambda k: abs(calib[k] - c))
                    if j % 2 == 1:                         # odd index = "Today"
                        price = to_num(w["text"]) if NUM.match(w["text"]) else None
                        mk = (MARKETS5 if len(calib) == 10 else MARKETS4)[j // 2]
                        if section == "fish":
                            mk = FISH_MAP[mk]
                        rows_out.append((date, section or "", item, w_unit(ws[uidx]), mk, price))
    return rows_out

def w_unit(w): return w["text"]

def _one(f):
    try:
        r = parse_pdf(f)
        if len(r) < 40:                      # 2019-01 .. 2020-07 use other table layouts
            from parse_legacy import parse_legacy
            r2 = parse_legacy(f)
            if len(r2) > len(r):
                r = r2
        return f, r, (None if len(r) >= 40 else len(r))
    except Exception as e:
        return f, [], f"ERR {e}"

def main():
    from multiprocessing import Pool, cpu_count
    files = sorted(glob.glob("pdfs/**/*.pdf", recursive=True))
    print(len(files), "PDFs, using", cpu_count(), "processes", flush=True)
    allrows, bad = [], []
    with Pool(cpu_count()) as pool:
        for i, (f, r, flag) in enumerate(pool.imap(_one, files, chunksize=4), 1):
            allrows += r
            if flag is not None:
                bad.append((f, flag))
            if i % 100 == 0: print(f"  {i}/{len(files)}", flush=True)
    df = pd.DataFrame(allrows, columns=["date", "section", "item", "unit", "market", "price_today"])
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/prices_long.csv", index=False)
    pd.DataFrame(bad, columns=["file", "problem"]).to_csv("data/parse_problems.csv", index=False)
    print("rows:", len(df), "| files with few rows or errors:", len(bad), "(see data/parse_problems.csv)")

if __name__ == "__main__":
    main()
