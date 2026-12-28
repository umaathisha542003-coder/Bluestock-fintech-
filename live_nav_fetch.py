"""
live_nav_fetch.py
-----------------
Day 1 — Steps 3 & 4
Fetches live NAV from mfapi.in for:
  - HDFC Top 100 Direct (125497)
  - SBI Bluechip       (119551)
  - ICICI Bluechip     (120503)
  - Nippon Large Cap   (118632)
  - Axis Bluechip      (119092)
  - Kotak Bluechip     (120841)

Saves each as a raw CSV in data/raw/live_nav/

Usage:
    python live_nav_fetch.py
"""

import os
import requests
import pandas as pd
from datetime import datetime

BASE_URL  = "https://api.mfapi.in/mf/{}"
OUTPUT_DIR = os.path.join("data", "raw", "live_nav")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Scheme registry ───────────────────────────────────────────
SCHEMES = {
    125497: "HDFC Top 100 Direct",
    119551: "SBI Bluechip Direct",
    120503: "ICICI Pru Bluechip Direct",
    118632: "Nippon India Large Cap Direct",
    119092: "Axis Bluechip Direct",
    120841: "Kotak Bluechip Direct",
}

TIMEOUT = 15   # seconds

def fetch_scheme(amfi_code, scheme_name):
    """
    GET https://api.mfapi.in/mf/<amfi_code>
    Returns a cleaned DataFrame or None on failure.
    """
    url = BASE_URL.format(amfi_code)
    print(f"\n  Fetching [{amfi_code}] {scheme_name} ...")
    print(f"  URL : {url}")

    try:
        response = requests.get(url, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        print(f"  ✗  Connection error — check internet connection")
        return None
    except requests.exceptions.Timeout:
        print(f"  ✗  Request timed out after {TIMEOUT}s")
        return None
    except requests.exceptions.HTTPError as e:
        print(f"  ✗  HTTP error : {e}")
        return None

    raw = response.json()

    # ── Parse JSON response ───────────────────────────────────
    # mfapi response shape:
    # { "meta": { "scheme_name": "...", "fund_house": "...", ... },
    #   "data": [ {"date": "01-01-2025", "nav": "85.3210"}, ... ] }

    meta = raw.get("meta", {})
    data = raw.get("data", [])

    if not data:
        print(f"  ⚠  Empty data array in response")
        return None

    print(f"  ✓  Response OK | Records received : {len(data):,}")
    print(f"  ✓  Scheme name : {meta.get('scheme_name','N/A')}")
    print(f"  ✓  Fund house  : {meta.get('fund_house','N/A')}")

    # Build DataFrame
    df = pd.DataFrame(data)                              # columns: date, nav
    df["amfi_code"]   = amfi_code
    df["scheme_name"] = meta.get("scheme_name", scheme_name)
    df["fund_house"]  = meta.get("fund_house", "")
    df["scheme_type"] = meta.get("scheme_type", "")
    df["scheme_category"] = meta.get("scheme_category", "")

    # Parse date  (mfapi returns "DD-Mon-YYYY" e.g. "15-Jan-2025")
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%Y", errors="coerce")
    df["nav"]  = pd.to_numeric(df["nav"], errors="coerce")

    # Validate
    bad_dates = df["date"].isnull().sum()
    bad_navs  = df["nav"].isnull().sum()
    if bad_dates: print(f"  ⚠  {bad_dates} unparseable dates")
    if bad_navs:  print(f"  ⚠  {bad_navs} non-numeric NAV values")

    # Sort chronologically
    df = df.sort_values("date").reset_index(drop=True)

    latest = df.iloc[-1]
    print(f"  ✓  Latest NAV  : ₹{latest['nav']:.4f}  ({latest['date'].strftime('%d %b %Y')})")
    print(f"  ✓  Date range  : {df['date'].min().strftime('%d %b %Y')} → {df['date'].max().strftime('%d %b %Y')}")

    return df

def save_csv(df, amfi_code):
    filename = f"nav_{amfi_code}.csv"
    filepath = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"  ✓  Saved → {filepath}  ({len(df):,} rows)")
    return filepath

def main():
    started = datetime.now()
    print()
    print("=" * 65)
    print("  LIVE NAV FETCH — mfapi.in")
    print(f"  Started : {started.strftime('%Y-%m-%d  %H:%M:%S')}")
    print("=" * 65)

    # ── Step 3: HDFC Top 100 first (as per task) ──────────────
    print("\n[ Step 3 ] Fetching HDFC Top 100 Direct (125497) ...")
    hdfc_df = fetch_scheme(125497, SCHEMES[125497])
    if hdfc_df is not None:
        save_csv(hdfc_df, 125497)

    # ── Step 4: Remaining 5 schemes ───────────────────────────
    print("\n[ Step 4 ] Fetching 5 key schemes ...")
    other_codes = [c for c in SCHEMES if c != 125497]
    results = {"success": [], "failed": []}

    for code in other_codes:
        df = fetch_scheme(code, SCHEMES[code])
        if df is not None:
            save_csv(df, code)
            results["success"].append(code)
        else:
            results["failed"].append(code)

    # ── Combine all fetched data ───────────────────────────────
    all_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".csv")]
    if all_files:
        combined = pd.concat(
            [pd.read_csv(os.path.join(OUTPUT_DIR, f), parse_dates=["date"])
             for f in all_files],
            ignore_index=True
        )
        combined_path = os.path.join(OUTPUT_DIR, "all_schemes_combined.csv")
        combined.to_csv(combined_path, index=False)
        print(f"\n  ✓  Combined file → {combined_path}  ({len(combined):,} rows)")

    # ── Summary ───────────────────────────────────────────────
    elapsed = (datetime.now() - started).seconds
    print()
    print("=" * 65)
    print("  FETCH SUMMARY")
    print("=" * 65)
    print(f"  Schemes attempted : {len(SCHEMES)}")
    print(f"  Successful        : {1 + len(results['success'])}")  # HDFC + others
    print(f"  Failed            : {len(results['failed'])}")
    if results["failed"]:
        for c in results["failed"]:
            print(f"    ✗  {c} — {SCHEMES[c]}")
    print(f"  Output directory  : {OUTPUT_DIR}/")
    print(f"  Completed in      : {elapsed}s")
    print()

if __name__ == "__main__":
    main()
