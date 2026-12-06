import re, os, datetime as dt
import pdfplumber
SECS = {"vegetables": "vegetables", "other": "other", "fruits": "fruits", "fruit": "fruits", "rice": "rice", "fish": "fish"}
NUMTOK = re.compile(r"^(?:-?[\d,]+(?:\.\d+)?|n\.?a\.?)$", re.I)
VEG_M5 = ["WS_Pettah", "WS_Dambulla", "RT_Pettah", "RT_Dambulla", "RT_Narahenpita"]
VEG_M4 = ["WS_Pettah", "WS_Dambulla", "RT_Pettah", "RT_Dambulla"]
FISH_M4 = ["WS_Peliyagoda", "WS_Negombo", "RT_Peliyagoda", "RT_Negombo"]
FISH_M5 = FISH_M4 + ["RT_Narahenpita"]
RICE_M5 = ["WS_Marandagahamula", "WS_Pettah", "WS_Dambulla", "RT_Pettah", "RT_Narahenpita"]
RICE_M4 = ["WS_Marandagahamula", "WS_Pettah", "WS_Dambulla", "RT_Pettah"]
RICE_M3 = ["WS_Marandagahamula", "WS_Pettah", "RT_Pettah"]

def plan(section, n):
    """-> (markets, columns per market) from the section and the number of numeric cells."""
    if section == "rice":
        return {10: (RICE_M5, 2), 8: (RICE_M4, 2), 9: (RICE_M3, 3)}.get(n)
    mk4, mk5 = (FISH_M4, FISH_M5) if section == "fish" else (VEG_M4, VEG_M5)
    return {10: (mk5, 2), 8: (mk4, 2), 12: (mk4, 3)}.get(n)

def num(t):
    t = t.replace(",", "")
    try: return float(t)
    except ValueError: return None

def parse_legacy(path):
    m = re.search(r"(\d{8})", os.path.basename(path)); date = dt.datetime.strptime(m.group(1), "%Y%m%d").date()
    out, section, in_table = [], None, False
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if "Wholesale and Retail Prices" not in text[:300]:
                continue
            for line in text.split("\n"):
                s = re.sub(r"\s+", " ", line).strip()
                if s.lower() in SECS:
                    section = SECS[s.lower()]; continue
                toks = s.split(" ")
                k = len(toks)
                while k > 0 and NUMTOK.match(toks[k - 1]): k -= 1
                vals, item = toks[k:], " ".join(toks[:k]).strip()
                if not item or len(vals) < 6 or not section: continue
                if not re.search(r"[A-Za-z]", item) or item.lower().startswith(("price ", "item")): continue
                p = plan(section, len(vals))
                if p is None: continue
                markets, per = p
                unit = "Rs./Kg"
                mu = re.search(r"\(?\s*(Rs\./\w+)\s*\)?", item)
                if mu:
                    unit = mu.group(1); item = re.sub(r"\(\s*Rs\./\w+\s*\)", "", item).strip()
                for j, mk in enumerate(markets):
                    t = vals[j * per + per - 1]
                    out.append((date, section, item, unit, mk, num(t) if not t.lower().startswith("n") else None))
    return out
