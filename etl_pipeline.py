"""
etl_pipeline.py
===============
Bluestock Fintech — Mutual Fund Capstone  |  Deliverable D1
Full ETL Pipeline — fetch → clean → compute → load DB

Usage:
    python scripts/etl_pipeline.py
    python scripts/etl_pipeline.py --dry-run
    python scripts/etl_pipeline.py --skip-fetch

Cron (B1 — every weekday 8 PM IST):
    30 14 * * 1-5  /usr/bin/python3 /path/to/scripts/etl_pipeline.py >> logs/etl.log 2>&1
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats as sp_stats
from sqlalchemy import create_engine, text

# ── Paths (pathlib — no hard-coding) ──────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
RAW     = ROOT / "data" / "raw"
PROC    = ROOT / "data" / "processed"
DB_DIR  = ROOT / "data" / "db"
LOG_DIR = ROOT / "logs"
DB_PATH = DB_DIR / "bluestock_mf.db"

for p in [RAW, PROC, DB_DIR, LOG_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ── Logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / f"etl_{datetime.now():%Y%m%d_%H%M}.log"),
    ],
)
log = logging.getLogger("etl")

# ── Config ─────────────────────────────────────────────────────
RF_ANNUAL    = 0.065
TRADING_DAYS = 252
MFAPI        = "https://api.mfapi.in/mf/{}"
TIMEOUT      = 15

SCHEMES = {
    125497: "HDFC Top 100 Direct",      119551: "SBI Bluechip Direct",
    120503: "ICICI Pru Bluechip Direct", 118632: "Nippon Large Cap Direct",
    119092: "Axis Bluechip Direct",      120841: "Kotak Bluechip Direct",
    119598: "SBI Mid Cap Direct",        120594: "HDFC Mid Cap Opp Direct",
    118701: "Nippon Mid Cap Direct",     119601: "SBI Small Cap Direct",
    118707: "Nippon Small Cap Direct",   119181: "Kotak Small Cap Direct",
    119560: "SBI Flexi Cap Direct",      120520: "ICICI Pru Flexi Cap Direct",
    119563: "SBI Focused Equity Direct", 120523: "ICICI Pru Focused Direct",
}

TYPE_MAP = {
    "sip": "SIP", "s.i.p": "SIP", "systematic investment": "SIP",
    "lumpsum": "Lumpsum", "lump sum": "Lumpsum", "one time": "Lumpsum",
    "redemption": "Redemption", "redeem": "Redemption", "withdrawal": "Redemption",
}


# ── Step 1: Live NAV Fetch ─────────────────────────────────────
def fetch_live_nav(dry_run: bool = False) -> pd.DataFrame:
    log.info("STEP 1 ─ Fetching live NAV from mfapi.in")
    if dry_run:
        log.info("  [dry-run] skipping fetch")
        fallback = RAW / "nav_history.csv"
        return pd.read_csv(fallback, parse_dates=["date"]) if fallback.exists() else pd.DataFrame()

    frames, failed = [], []
    for code, name in SCHEMES.items():
        try:
            r = requests.get(MFAPI.format(code), timeout=TIMEOUT)
            r.raise_for_status()
            payload = r.json()
            df = pd.DataFrame(payload.get("data", []))
            if df.empty:
                log.warning(f"  ⚠  {code} empty response")
                failed.append(code); continue
            df["amfi_code"]   = code
            df["scheme_name"] = payload.get("meta", {}).get("scheme_name", name)
            df["date"]        = pd.to_datetime(df["date"], format="%d-%b-%Y", errors="coerce")
            df["nav"]         = pd.to_numeric(df["nav"], errors="coerce")
            df = df.dropna(subset=["date", "nav"])
            frames.append(df[["amfi_code", "scheme_name", "date", "nav"]])
            log.info(f"  ✓  [{code}] {name:<35} {len(df):>5} rows  "
                     f"NAV=₹{df.iloc[0]['nav']:.4f} ({df.iloc[0]['date'].date()})")
            time.sleep(0.25)
        except requests.exceptions.Timeout:
            log.error(f"  ✗  [{code}] timeout"); failed.append(code)
        except requests.exceptions.ConnectionError:
            log.error(f"  ✗  [{code}] no connection"); failed.append(code); break
        except Exception as e:
            log.error(f"  ✗  [{code}] {e}"); failed.append(code)

    if failed:
        log.warning(f"  Failed codes: {failed}")

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        out = RAW / "live_nav_latest.csv"
        combined.to_csv(out, index=False)
        log.info(f"  Saved → {out}  ({len(combined):,} rows, {len(frames)} schemes)")
        return combined

    log.warning("  No live data — falling back to raw nav_history.csv")
    fb = RAW / "nav_history.csv"
    return pd.read_csv(fb, parse_dates=["date"]) if fb.exists() else pd.DataFrame()


# ── Step 2: Clean NAV ─────────────────────────────────────────
def clean_nav(dry_run: bool = False) -> pd.DataFrame:
    log.info("STEP 2 ─ Cleaning NAV history")
    src = RAW / "nav_history.csv"
    if not src.exists():
        log.error(f"  ✗  {src} not found"); return pd.DataFrame()

    df = pd.read_csv(src, low_memory=False)
    before = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["nav"]  = pd.to_numeric(df["nav"],  errors="coerce")
    df = df.dropna(subset=["date", "nav"])
    df = df[df["nav"] > 0]
    df = df.drop_duplicates(subset=["amfi_code", "date"], keep="last")
    df = df.sort_values(["amfi_code", "date"]).reset_index(drop=True)

    # Forward-fill holidays/weekends per fund
    filled = []
    for code, grp in df.groupby("amfi_code"):
        g = grp.set_index("date")
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full_idx)
        g["amfi_code"] = code
        g["nav"]       = g["nav"].ffill()
        g["nav_flag"]  = g["nav_flag"].fillna("FFILLED") if "nav_flag" in g.columns else "FFILLED"
        filled.append(g)

    clean = pd.concat(filled).reset_index().rename(columns={"index": "date"})
    after = len(clean)
    log.info(f"  Rows: {before:,} → {after:,}  (+{after-before:,} ffilled gaps)")

    if not dry_run:
        out = PROC / "nav_history_clean.csv"
        clean.to_csv(out, index=False)
        log.info(f"  Saved → {out}")
    return clean


# ── Step 3: Clean Transactions ────────────────────────────────
def clean_transactions(dry_run: bool = False) -> pd.DataFrame:
    log.info("STEP 3 ─ Cleaning investor transactions")
    src = RAW / "sip_transactions.csv"
    if not src.exists():
        log.warning(f"  ⚠  {src} not found — skipping"); return pd.DataFrame()

    df = pd.read_csv(src, parse_dates=["date"])
    before = len(df)
    if "transaction_type" in df.columns:
        df["transaction_type"] = (df["transaction_type"].astype(str).str.strip()
                                  .str.lower().map(TYPE_MAP)
                                  .fillna(df["transaction_type"]))
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df = df[df["amount"].fillna(0) > 0]
    df = df.drop_duplicates()
    log.info(f"  Rows: {before:,} → {len(df):,}")

    if not dry_run:
        out = PROC / "transactions_clean.csv"
        df.to_csv(out, index=False)
        log.info(f"  Saved → {out}")
    return df


# ── Step 4: Performance Metrics ───────────────────────────────
def compute_metrics(nav_df: pd.DataFrame, dry_run: bool = False) -> pd.DataFrame:
    log.info("STEP 4 ─ Computing performance metrics")
    if nav_df.empty:
        log.warning("  ⚠  Empty NAV — skipping"); return pd.DataFrame()

    wide = nav_df.pivot(index="date", columns="amfi_code", values="nav").sort_index()
    wide.index = pd.to_datetime(wide.index)
    ret = wide.pct_change().dropna()

    bench_path = RAW / "benchmark.csv"
    bench_ret = pd.Series(dtype=float)
    if bench_path.exists():
        b = pd.read_csv(bench_path, parse_dates=["date"]).set_index("date")
        b.index = pd.to_datetime(b.index)
        bench_ret = b["nifty100"].pct_change().dropna()

    RF = RF_ANNUAL / TRADING_DAYS
    rows = []
    for code in ret.columns:
        r = ret[code].dropna()
        s = wide[code].dropna()

        def _cagr(yrs):
            end = s.index.max(); start = end - pd.DateOffset(years=yrs)
            sv = s.asof(start) if start >= s.index.min() else s.iloc[0]
            ev = s.iloc[-1]
            return (ev/sv)**(1/yrs)-1 if pd.notna(sv) and sv > 0 else np.nan

        excess = r - RF
        std    = r.std()
        sharpe = excess.mean()/std*np.sqrt(TRADING_DAYS) if std > 0 else np.nan
        down   = r[r < 0].std() * np.sqrt(TRADING_DAYS)
        sortino= excess.mean()*TRADING_DAYS/down if down > 0 else np.nan
        var95  = np.percentile(r, 5)
        cvar95 = r[r <= var95].mean()
        rm     = s.cummax()
        mdd    = (s/rm - 1).min()

        alpha = beta = rsq = np.nan
        common = r.index.intersection(bench_ret.index)
        if len(common) >= 60:
            slope, intercept, rv, _, _ = sp_stats.linregress(
                bench_ret.loc[common].values, r.loc[common].values)
            alpha, beta, rsq = intercept*TRADING_DAYS, slope, rv**2

        rows.append({"amfi_code": code, "cagr_1y": _cagr(1), "cagr_3y": _cagr(3),
                     "sharpe": round(sharpe, 4) if pd.notna(sharpe) else np.nan,
                     "sortino": round(sortino, 4) if pd.notna(sortino) else np.nan,
                     "alpha": round(alpha, 6) if pd.notna(alpha) else np.nan,
                     "beta":  round(beta,  4) if pd.notna(beta)  else np.nan,
                     "r_squared": round(rsq, 4) if pd.notna(rsq) else np.nan,
                     "var_95_pct":  round(var95*100,  4),
                     "cvar_95_pct": round(cvar95*100, 4),
                     "max_drawdown": round(mdd, 6)})

    metrics = pd.DataFrame(rows)
    meta_path = RAW / "fund_master.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        metrics = metrics.merge(
            meta[["amfi_code","scheme_name","category","expense_ratio"]],
            on="amfi_code", how="left")

    log.info(f"  Metrics computed for {len(metrics)} funds")
    if not dry_run:
        out = PROC / "fund_metrics.csv"
        metrics.to_csv(out, index=False)
        log.info(f"  Saved → {out}")
    return metrics


# ── Step 5: Load to SQLite ─────────────────────────────────────
def load_to_db(dry_run: bool = False):
    log.info("STEP 5 ─ Loading to SQLite")
    if dry_run:
        log.info("  [dry-run] skipping DB write"); return

    engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
    tables = [
        (PROC / "nav_history_clean.csv",  "fact_nav"),
        (PROC / "transactions_clean.csv", "fact_transactions"),
        (PROC / "fund_metrics.csv",        "fact_performance"),
        (RAW  / "fund_master.csv",         "dim_fund"),
        (RAW  / "aum_data.csv",            "fact_aum"),
        (RAW  / "sip_inflows.csv",         "fact_sip"),
        (RAW  / "benchmark.csv",           "fact_benchmark"),
    ]
    ok = failed = 0
    for path, table in tables:
        if not path.exists():
            log.warning(f"  ⚠  {path.name} missing — skipping {table}"); continue
        try:
            df = pd.read_csv(path, low_memory=False)
            df.to_sql(table, engine, if_exists="replace", index=False, chunksize=5000)
            with engine.connect() as conn:
                cnt = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            status = "✓" if cnt == len(df) else "✗ MISMATCH"
            log.info(f"  {status}  {table:<28} {cnt:>8,} rows")
            ok += 1
        except Exception as e:
            log.error(f"  ✗  {table}: {e}"); failed += 1

    log.info(f"  DB saved → {DB_PATH}  ({ok} tables OK, {failed} failed)")


# ── Main ──────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Bluestock MF ETL Pipeline")
    ap.add_argument("--dry-run",    action="store_true", help="Validate only, no writes")
    ap.add_argument("--skip-fetch", action="store_true", help="Skip live NAV fetch")
    args = ap.parse_args()

    t0 = datetime.now()
    log.info("=" * 65)
    log.info("  BLUESTOCK FINTECH — ETL PIPELINE  (D1)")
    log.info(f"  Started : {t0:%Y-%m-%d %H:%M:%S}  |  mode={'DRY-RUN' if args.dry_run else 'LIVE'}")
    log.info("=" * 65)

    if not args.skip_fetch:
        fetch_live_nav(args.dry_run)
    nav_clean = clean_nav(args.dry_run)
    clean_transactions(args.dry_run)
    compute_metrics(nav_clean, args.dry_run)
    load_to_db(args.dry_run)

    elapsed = (datetime.now() - t0).seconds
    log.info("=" * 65)
    log.info(f"  ETL COMPLETE  |  {elapsed}s")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
