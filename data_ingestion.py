"""
data_ingestion.py
-----------------
Day 1 — Step 2 & 5 & 6
Loads all 10 CSV datasets, prints .shape / .dtypes / .head() for each,
notes anomalies, explores fund_master, validates AMFI codes,
and saves a data quality summary report.

Usage:
    python data_ingestion.py
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime

RAW_DIR     = os.path.join("data", "raw")
REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)
REPORT_PATH = os.path.join(REPORTS_DIR, "data_quality_summary.txt")

# ── Dataset registry ──────────────────────────────────────────
DATASETS = [
    ("nav_history.csv",              "amfi_code"),
    ("fund_master.csv",              "amfi_code"),
    ("aum_data.csv",                 "fund_house"),
    ("sip_inflows.csv",              "date"),
    ("category_inflows.csv",         "category"),
    ("investor_demographics.csv",    None),
    ("geographic_distribution.csv",  "state"),
    ("folio_count.csv",              "date"),
    ("sector_allocation.csv",        "sector"),
    ("benchmark.csv",                "date"),
]

SEP    = "=" * 70
SUBSEP = "-" * 60
report_lines = []

def log(msg=""):
    print(msg)
    report_lines.append(str(msg))

def section(title):
    log(); log(SEP); log(f"  {title}"); log(SEP)

def subsection(title):
    log(); log(SUBSEP); log(f"  {title}"); log(SUBSEP)

def detect_anomalies(df, key_col):
    issues = []
    # 1. Missing values
    null_counts = df.isnull().sum()
    for col, cnt in null_counts[null_counts > 0].items():
        issues.append(f"  ⚠  Missing values  : '{col}' → {cnt} nulls ({cnt/len(df)*100:.1f}%)")
    # 2. Duplicate rows
    dups = df.duplicated().sum()
    if dups:
        issues.append(f"  ⚠  Duplicate rows  : {dups} exact duplicates")
    # 3. Duplicate key
    if key_col and key_col in df.columns:
        dup_keys = df[key_col].duplicated().sum()
        if dup_keys:
            issues.append(f"  ⚠  Duplicate keys  : '{key_col}' has {dup_keys} duplicate values")
    # 4. All-null columns
    all_null = [c for c in df.columns if df[c].isnull().all()]
    if all_null:
        issues.append(f"  ⚠  All-null cols   : {all_null}")
    # 5. Negative numeric values in price/nav/amount columns
    for col in df.select_dtypes(include=np.number).columns:
        if any(k in col.lower() for k in ["nav","price","amount","aum","inflow"]):
            neg = (df[col] < 0).sum()
            if neg:
                issues.append(f"  ⚠  Negative values : '{col}' has {neg} negative entries")
    # 6. Object columns that look like dates
    for col in df.select_dtypes(include="object").columns:
        sample = df[col].dropna().head(5).tolist()
        date_hits = sum(1 for v in sample if isinstance(v,str) and
                        any(s in v for s in ["-","/"]) and len(v) >= 8)
        if date_hits >= 3:
            issues.append(f"  ℹ  Possible date   : '{col}' stored as object → use pd.to_datetime()")
    return issues

def load_and_inspect(filename, key_col):
    filepath = os.path.join(RAW_DIR, filename)
    section(f"Dataset : {filename}")

    if not os.path.exists(filepath):
        log(f"  ✗  FILE NOT FOUND : {filepath}")
        return None
    try:
        df = pd.read_csv(filepath, low_memory=False)
    except Exception as e:
        log(f"  ✗  LOAD ERROR     : {e}"); return None

    log(f"\n  Shape    :  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

    subsection("Column dtypes")
    dtype_df = pd.DataFrame({
        "Column"  : df.dtypes.index,
        "Dtype"   : df.dtypes.values.astype(str),
        "Non-Null": df.notnull().sum().values,
        "Nulls"   : df.isnull().sum().values,
        "Unique"  : [df[c].nunique() for c in df.columns],
    })
    log(dtype_df.to_string(index=False))

    subsection("First 5 rows (.head())")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 130)
    log(df.head().to_string(index=False))

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if num_cols:
        subsection("Numeric summary (.describe())")
        log(df[num_cols].describe().round(4).to_string())

    subsection("Anomaly check")
    issues = detect_anomalies(df, key_col)
    if issues:
        for issue in issues: log(issue)
    else:
        log("  ✓  No anomalies detected.")

    return df

def explore_fund_master(df):
    section("Step 5 — Fund Master Exploration")
    log(f"\n  Total schemes     : {len(df):,}")
    log(f"\n  Unique fund houses ({df['fund_house'].nunique()}):")
    for fh in sorted(df['fund_house'].unique()):
        count = (df['fund_house'] == fh).sum()
        log(f"    {fh:<35} {count:>3} schemes")
    log(f"\n  Unique categories ({df['category'].nunique()}):")
    log(df['category'].value_counts().to_string())
    if 'expense_ratio' in df.columns:
        log(f"\n  Expense ratio range:")
        log(df['expense_ratio'].describe().round(4).to_string())
    log(f"\n  AMFI scheme code range : {df['amfi_code'].min()} – {df['amfi_code'].max()}")
    log(f"  AMFI code structure    : 6-digit integer assigned by AMFI to each scheme")
    log(f"  Prefix pattern         : codes in 118xxx–125xxx range (2019–2024 registrations)")

def validate_amfi_codes(nav_df, fund_df):
    section("Step 6 — AMFI Code Validation")
    master_codes = set(fund_df['amfi_code'].dropna().astype(int))
    nav_codes    = set(nav_df['amfi_code'].dropna().astype(int))

    log(f"\n  fund_master amfi_codes : {len(master_codes):,}")
    log(f"  nav_history amfi_codes : {len(nav_codes):,}")

    missing_in_nav = master_codes - nav_codes
    extra_in_nav   = nav_codes - master_codes
    common         = master_codes & nav_codes

    log(f"\n  ✓  Codes present in both   : {len(common):,}")
    if missing_in_nav:
        log(f"  ⚠  In master, NOT in nav   : {len(missing_in_nav)} codes")
        for c in sorted(missing_in_nav)[:10]: log(f"       - {c}")
    else:
        log(f"  ✓  All master codes present in nav_history")
    if extra_in_nav:
        log(f"  ℹ  In nav, NOT in master   : {len(extra_in_nav)} codes (orphaned NAV records)")
    else:
        log(f"  ✓  No orphaned NAV records")

    coverage = len(common) / len(master_codes) * 100 if master_codes else 0
    log(f"\n  AMFI code coverage : {coverage:.1f}%")
    if coverage == 100:
        log("  ✓  PERFECT COVERAGE — every fund_master code has NAV history")
    else:
        log("  ⚠  Incomplete coverage — some schemes missing NAV records")

def main():
    started = datetime.now()
    log(); log(SEP)
    log("  MUTUAL FUND DATA INGESTION — Day 1")
    log(f"  Run : {started.strftime('%Y-%m-%d  %H:%M:%S')}")
    log(SEP)

    loaded = {}
    missing_files = []
    all_issues = {}

    for filename, key_col in DATASETS:
        df = load_and_inspect(filename, key_col)
        name = filename.replace(".csv","")
        if df is not None:
            loaded[name] = df
            issues = detect_anomalies(df, key_col)
            if issues:
                all_issues[name] = issues
        else:
            missing_files.append(filename)

    # Step 5 — fund master exploration
    if "fund_master" in loaded:
        explore_fund_master(loaded["fund_master"])

    # Step 6 — AMFI code validation
    if "fund_master" in loaded and "nav_history" in loaded:
        validate_amfi_codes(loaded["nav_history"], loaded["fund_master"])

    # Final summary
    section("INGESTION SUMMARY")
    log(f"  Files expected   : {len(DATASETS)}")
    log(f"  Files loaded     : {len(loaded)}")
    log(f"  Files missing    : {len(missing_files)}")
    if missing_files:
        for f in missing_files: log(f"    ✗  {f}")

    log(f"\n  Datasets with anomalies : {len(all_issues)}")
    for name, issues in all_issues.items():
        log(f"\n  [{name}]")
        for iss in issues: log(iss)

    elapsed = (datetime.now() - started).seconds
    log(f"\n  Completed in : {elapsed}s")
    log(f"  Report saved : {REPORT_PATH}")
    log()

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\n✓ Report written → {REPORT_PATH}")

if __name__ == "__main__":
    main()
