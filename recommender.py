"""
recommender.py
--------------
Simple Mutual Fund Recommender
Day 5 — Step 5

Maps investor risk appetite → SEBI risk grade → top 3 funds by Sharpe ratio.

Usage:
    python recommender.py

    Or import and call:
        from recommender import recommend
        recommend("Moderate")
"""

import pandas as pd
import numpy as np
import sys

# ── Risk appetite → SEBI risk grade mapping ───────────────────
RISK_MAP = {
    "Low":      ["Low", "Low to Moderate"],
    "Moderate": ["Moderate", "Moderately High"],
    "High":     ["High", "Very High"],
}

# ── Category mappings (fallback when risk_grade not in master) ─
CATEGORY_MAP = {
    "Low":      ["Debt"],
    "Moderate": ["Large Cap", "Hybrid", "Flexi Cap"],
    "High":     ["Mid Cap", "Small Cap", "Focused"],
}

# ── Load data ─────────────────────────────────────────────────
def _load_data():
    """Load fund master and performance metrics."""
    try:
        meta  = pd.read_csv("data/raw/fund_master.csv")
        perf  = pd.read_csv("data/processed/var_cvar_report.csv")

        # Try to load full scorecard (has Sharpe)
        try:
            score = pd.read_csv("data/processed/fund_scorecard.csv")
            perf  = perf.merge(
                score[["amfi_code","sharpe_ratio","cagr_3y",
                       "alpha_annual","composite_score","scorecard_rank"]],
                on="amfi_code", how="left")
        except FileNotFoundError:
            # Compute Sharpe inline from nav if scorecard unavailable
            nav  = pd.read_csv("data/raw/nav_history.csv", parse_dates=["date"])
            wide = nav.pivot(index="date", columns="amfi_code", values="nav").sort_index()
            ret  = wide.pct_change().dropna()
            RF   = 0.065 / 252
            sharpe_vals = {}
            for code in ret.columns:
                r = ret[code].dropna()
                std = r.std()
                sharpe_vals[code] = (r-RF).mean()/std*np.sqrt(252) if std>0 else np.nan
            perf["sharpe_ratio"] = perf["amfi_code"].map(sharpe_vals)

        return meta, perf
    except FileNotFoundError as e:
        print(f"  ✗  Data file not found: {e}")
        print("     Run data_ingestion.py first to ensure all source files exist.")
        sys.exit(1)


def recommend(risk_appetite: str, top_n: int = 3, verbose: bool = True) -> pd.DataFrame:
    """
    Return top N fund recommendations for a given risk appetite.

    Parameters
    ----------
    risk_appetite : str
        "Low", "Moderate", or "High"  (case-insensitive)
    top_n : int
        Number of funds to recommend (default 3)
    verbose : bool
        Print the recommendation table to console

    Returns
    -------
    pd.DataFrame  — recommendation table with key metrics
    """
    risk_appetite = risk_appetite.strip().title()

    if risk_appetite not in RISK_MAP:
        valid = list(RISK_MAP.keys())
        raise ValueError(
            f"Invalid risk appetite '{risk_appetite}'. "
            f"Choose from: {valid}"
        )

    meta, perf = _load_data()

    # ── Filter by category (primary filter) ───────────────────
    allowed_cats = CATEGORY_MAP[risk_appetite]
    filtered = perf[perf["category"].isin(allowed_cats)].copy()

    # ── Rank by Sharpe ratio ───────────────────────────────────
    filtered = filtered.sort_values("sharpe_ratio", ascending=False)
    top = filtered.head(top_n).copy()

    # ── Build recommendation table ────────────────────────────
    display_cols = [c for c in [
        "amfi_code", "scheme_name", "category",
        "fund_house", "sharpe_ratio", "cagr_3y",
        "var_95_pct", "expense_ratio",
    ] if c in top.columns]
    rec = top[display_cols].reset_index(drop=True)
    rec.index += 1   # 1-indexed rank

    # Format for display
    rec_display = rec.copy()
    if "cagr_3y" in rec_display.columns:
        rec_display["cagr_3y"]      = (rec_display["cagr_3y"]*100).round(2).astype(str) + "%"
    if "var_95_pct" in rec_display.columns:
        rec_display["var_95_pct"]   = rec_display["var_95_pct"].round(4).astype(str) + "%"
    if "sharpe_ratio" in rec_display.columns:
        rec_display["sharpe_ratio"] = rec_display["sharpe_ratio"].round(4)
    if "expense_ratio" in rec_display.columns:
        rec_display["expense_ratio"]= rec_display["expense_ratio"].astype(str) + "%"

    if verbose:
        _print_recommendation(risk_appetite, allowed_cats, rec_display, len(filtered))

    return rec


def _print_recommendation(risk_appetite, allowed_cats, rec_display, n_eligible):
    """Pretty-print the recommendation to console."""
    SEP  = "=" * 72
    RISK_DESCRIPTIONS = {
        "Low":      "Capital preservation. Suitable for conservative investors "
                    "or short-term goals (< 2 years).",
        "Moderate": "Balanced growth with moderate volatility. Suitable for "
                    "medium-term goals (3–5 years).",
        "High":     "Aggressive growth with higher volatility. Suitable for "
                    "long-term wealth creation (5+ years).",
    }
    print()
    print(SEP)
    print(f"  FUND RECOMMENDATION ENGINE — Bluestock Fintech")
    print(SEP)
    print(f"\n  Risk Appetite   : {risk_appetite}")
    print(f"  Investment Goal : {RISK_DESCRIPTIONS[risk_appetite]}")
    print(f"  Fund Categories : {', '.join(allowed_cats)}")
    print(f"  Eligible Funds  : {n_eligible} schemes matched")
    print(f"  Ranked by       : Sharpe Ratio (risk-adjusted return)")
    print()
    print("  TOP RECOMMENDED FUNDS")
    print("  " + "-" * 70)

    cols_to_show = [c for c in ["scheme_name","category","fund_house",
                                "sharpe_ratio","cagr_3y","var_95_pct",
                                "expense_ratio"] if c in rec_display.columns]
    formatted = rec_display[cols_to_show].rename(columns={
        "scheme_name":   "Fund Name",
        "category":      "Category",
        "fund_house":    "AMC",
        "sharpe_ratio":  "Sharpe",
        "cagr_3y":       "3yr CAGR",
        "var_95_pct":    "VaR 95%",
        "expense_ratio": "Expense Ratio",
    })
    print(formatted.to_string())
    print()
    print("  ── Column Guide ─────────────────────────────────────────────────")
    print("  Sharpe        : Risk-adjusted return (higher = better). >1.0 is good")
    print("  3yr CAGR      : Compounded annual growth rate over 3 years")
    print("  VaR 95%       : Worst expected daily loss on 95% of days")
    print("  Expense Ratio : Annual fee charged by the fund (lower = better)")
    print()
    print("  ⚠  Disclaimer: This is a data-driven model output for educational")
    print("     purposes only. Past performance does not guarantee future returns.")
    print("     Please consult a SEBI-registered investment advisor before investing.")
    print(SEP)
    print()


def interactive_mode():
    """Run the recommender in interactive CLI mode."""
    print()
    print("=" * 50)
    print("  Bluestock Fund Recommender")
    print("=" * 50)
    print("\n  Available risk appetites: Low | Moderate | High")
    print("  Type 'quit' to exit\n")

    while True:
        raw = input("  Enter your risk appetite: ").strip()
        if raw.lower() in ("quit", "q", "exit"):
            print("  Goodbye!")
            break
        try:
            n_raw = input("  How many funds to recommend? [default=3]: ").strip()
            top_n = int(n_raw) if n_raw.isdigit() else 3
            recommend(raw, top_n=top_n, verbose=True)
        except ValueError as e:
            print(f"  ✗  {e}\n")


if __name__ == "__main__":
    # ── Run all three risk profiles when called directly ──────
    if len(sys.argv) > 1:
        # Usage: python recommender.py High 5
        appetite = sys.argv[1]
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        recommend(appetite, top_n=n, verbose=True)
    else:
        # Demo: run all 3 profiles
        print("\n" + "─" * 72)
        print("  DEMO — running all three risk profiles")
        print("─" * 72)
        for appetite in ["Low", "Moderate", "High"]:
            recommend(appetite, top_n=3, verbose=True)
