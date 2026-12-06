"""
Download CBSL (Central Bank of Sri Lanka) Daily Price Report PDFs.

Usage (run from the food-price folder):
    python download_cbsl_price_reports.py --probe
    python download_cbsl_price_reports.py --start 2022-01-01 --end 2026-12-05
    python download_cbsl_price_reports.py            # default: 2017-01-01 -> today

What it does
  * Tries every weekday in the date range (CBSL publishes on working days).
  * For each date it tries the known file-name patterns until one returns a real PDF.
  * Saves to ./pdfs/YYYY/price_report_YYYYMMDD.pdf, skips files already downloaded,
    so you can stop and re-run any time (it resumes).
  * Writes ./download_log.csv  (date, status, url) so you can see what was found.

Uses only the Python standard library. Be polite: small thread pool + short delay.
Data source: Statistics Department, Central Bank of Sri Lanka (public reports).
"""
import argparse, csv, datetime as dt, os, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/"
HEADERS = {"User-Agent": "Mozilla/5.0 (student research; ML coursework)"}

def candidates(d: dt.date):
    """File-name patterns seen so far (2017 style, 2018 style, 2026 style) plus close variants."""
    y, m, dd = d.year, d.month, d.day
    ymd = f"{y}{m:02d}{dd:02d}"
    names = [
        f"price_report_{ymd}_e.pdf",                       # 2026 style
        f"price_report_{ymd}e.pdf",                        # 2018 style
        f"Daily Price Report - {dd:02d} {m:02d} {y}.pdf",  # 2017 style
        f"Daily%20Price%20Report%20-%20{dd:02d}%20{m:02d}%20{y}.pdf",
        f"price_report_{ymd}_E.pdf",
        f"price_report_{ymd}.pdf",
        f"price_report_{ymd}_e_0.pdf",
    ]
    seen, out = set(), []
    for n in names:
        url = BASE + (n if "%" in n else urllib.parse.quote(n))
        if url not in seen:
            seen.add(url); out.append(url)
    return out

def fetch(url, timeout=30, retries=2):
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            return data if data[:4] == b"%PDF" else None   # reject HTML error pages
        except urllib.error.HTTPError as e:
            if e.code in (404, 403, 410):
                return None
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None

def get_one(d: dt.date, outdir: str, delay: float):
    path = os.path.join(outdir, str(d.year), f"price_report_{d:%Y%m%d}.pdf")
    if os.path.exists(path) and os.path.getsize(path) > 2000:
        return d, "exists", path
    for url in candidates(d):
        data = fetch(url)
        time.sleep(delay)
        if data:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
            return d, "downloaded", url
    return d, "missing", ""

def weekdays(a: dt.date, b: dt.date):
    d = a
    while d <= b:
        if d.weekday() < 5:
            yield d
        d += dt.timedelta(days=1)

def probe(outdir):
    print("Probing one working day per year (tests which file-name pattern works)...")
    for y in range(2017, dt.date.today().year + 1):
        found = False
        d = dt.date(y, 6, 1)
        for _ in range(15):               # try up to 15 consecutive days in June
            d += dt.timedelta(days=1)
            if d.weekday() >= 5:
                continue
            for url in candidates(d):
                if fetch(url, retries=0):
                    print(f"  {y}: OK   {url}")
                    found = True
                    break
            if found:
                break
        if not found:
            print(f"  {y}: no file found for early/mid June (tell Claude, the name pattern may differ)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--out", default="pdfs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--delay", type=float, default=0.3)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    if a.probe:
        return probe(a.out)
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    days = list(weekdays(start, end))
    print(f"{len(days)} working days to check, saving into ./{a.out}/")
    counts = {"downloaded": 0, "exists": 0, "missing": 0}
    rows = []
    with ThreadPoolExecutor(max_workers=a.threads) as ex:
        futs = [ex.submit(get_one, d, a.out, a.delay) for d in days]
        for i, f in enumerate(as_completed(futs), 1):
            d, status, info = f.result()
            counts[status] += 1
            rows.append((d.isoformat(), status, info))
            if i % 50 == 0 or i == len(days):
                print(f"  {i}/{len(days)}  downloaded={counts['downloaded']} "
                      f"already={counts['exists']} missing={counts['missing']}")
    rows.sort()
    with open("download_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["date", "status", "url_or_path"]); w.writerows(rows)
    print("Done.", counts, "- see download_log.csv")
    print("Missing days are normal for public holidays. If a whole year is missing, run --probe.")

if __name__ == "__main__":
    sys.exit(main())
