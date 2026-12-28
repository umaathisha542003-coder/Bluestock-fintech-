"""
monte_carlo.py  —  B3 Bonus
Monte Carlo simulation projecting NAV over 5 years with uncertainty bands.
Uses Geometric Brownian Motion calibrated to each fund's historical μ and σ.

Usage:  python scripts/monte_carlo.py
Output: reports/monte_carlo_projection.png, data/processed/monte_carlo_summary.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

matplotlib.use("Agg")
np.random.seed(42)

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REPS = ROOT / "reports"
REPS.mkdir(exist_ok=True)

# ── Config ─────────────────────────────────────────────────────
N_SIMULATIONS  = 1000
HORIZON_DAYS   = 252 * 5        # 5 years
TRADING_DAYS   = 252
CONFIDENCE_LO  = 5              # 5th percentile  → pessimistic
CONFIDENCE_HI  = 95             # 95th percentile → optimistic
RF_ANNUAL      = 0.065

FOCUS_FUNDS = {
    119551: "SBI Bluechip",
    119598: "SBI Mid Cap",
    119601: "SBI Small Cap",
    120503: "ICICI Pru Bluechip",
    125497: "HDFC Top 100",
}
COLORS = ["#1565C0","#2E7D32","#E65100","#6A1B9A","#F9A825"]

# ── Load NAV ───────────────────────────────────────────────────
nav = pd.read_csv(RAW / "nav_history.csv", parse_dates=["date"])
wide = nav.pivot(index="date", columns="amfi_code", values="nav").sort_index()
wide.index = pd.to_datetime(wide.index)
ret  = wide.pct_change().dropna()

# ── GBM Monte Carlo ────────────────────────────────────────────
def simulate_gbm(mu_daily: float, sigma_daily: float,
                 s0: float, n_days: int, n_sims: int) -> np.ndarray:
    """
    Geometric Brownian Motion:
        S_t = S_0 * exp( (μ - σ²/2)*t + σ*W_t )
    Returns array shape (n_sims, n_days+1).
    """
    dt = 1.0
    drift     = (mu_daily - 0.5 * sigma_daily**2) * dt
    diffusion = sigma_daily * np.sqrt(dt)
    z = np.random.standard_normal((n_sims, n_days))
    log_returns = drift + diffusion * z
    log_paths   = np.cumsum(log_returns, axis=1)
    paths       = s0 * np.exp(np.hstack([np.zeros((n_sims,1)), log_paths]))
    return paths

# ── Run simulations ────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes_flat = axes.flatten()
summary_rows = []

for idx, (code, name) in enumerate(FOCUS_FUNDS.items()):
    if code not in ret.columns:
        continue

    r  = ret[code].dropna()
    s0 = wide[code].dropna().iloc[-1]    # last known NAV
    mu_d    = r.mean()
    sigma_d = r.std()

    # Calibration sanity
    sharpe_ann = (mu_d - RF_ANNUAL/TRADING_DAYS) / sigma_d * np.sqrt(TRADING_DAYS)

    paths = simulate_gbm(mu_d, sigma_d, s0, HORIZON_DAYS, N_SIMULATIONS)

    # Percentile bands
    p05  = np.percentile(paths, CONFIDENCE_LO,  axis=0)
    p25  = np.percentile(paths, 25,              axis=0)
    p50  = np.percentile(paths, 50,              axis=0)
    p75  = np.percentile(paths, 75,              axis=0)
    p95  = np.percentile(paths, CONFIDENCE_HI,  axis=0)

    future_dates = pd.date_range(
        start=wide[code].dropna().index[-1] + pd.Timedelta(days=1),
        periods=HORIZON_DAYS + 1, freq="D")

    ax = axes_flat[idx]
    color = COLORS[idx]

    # Plot a sample of paths (faint)
    sample_idx = np.random.choice(N_SIMULATIONS, 80, replace=False)
    for si in sample_idx:
        ax.plot(future_dates, paths[si], color=color, alpha=0.03, lw=0.6)

    # Bands
    ax.fill_between(future_dates, p05,  p95,  alpha=0.12, color=color, label="5–95% CI")
    ax.fill_between(future_dates, p25,  p75,  alpha=0.22, color=color, label="25–75% CI")
    ax.plot(future_dates, p50, color=color, lw=2.5, label="Median")
    ax.plot(future_dates, p05, color=color, lw=1.2, ls="--", alpha=0.6, label="5th pct")
    ax.plot(future_dates, p95, color=color, lw=1.2, ls="--", alpha=0.6, label="95th pct")

    # Starting point
    ax.scatter([future_dates[0]], [s0], color=color, s=60, zorder=5)
    ax.axhline(s0, color="#90A4AE", ls=":", lw=1, alpha=0.6, label="Current NAV")

    # Annotations
    ret_median = (p50[-1]/s0 - 1)*100
    ret_p05    = (p05[-1] /s0 - 1)*100
    ret_p95    = (p95[-1] /s0 - 1)*100
    ax.text(0.03, 0.96, f"Median 5yr return: {ret_median:+.1f}%",
        transform=ax.transAxes, fontsize=9, color=color, fontweight="bold", va="top")
    ax.text(0.03, 0.88, f"Range: {ret_p05:+.1f}% to {ret_p95:+.1f}%",
        transform=ax.transAxes, fontsize=8.5, color="#546E7A", va="top")
    ax.text(0.03, 0.80, f"Sharpe: {sharpe_ann:.2f}  σ: {sigma_d*100:.2f}%/day",
        transform=ax.transAxes, fontsize=8, color="#546E7A", va="top")

    ax.set_title(f"{name}", fontsize=12, fontweight="bold", color="#1A237E")
    ax.set_ylabel("NAV (₹)", fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b'%y"))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"₹{x:,.0f}"))
    ax.tick_params(labelsize=8)
    ax.yaxis.grid(True, ls="--", alpha=0.4); ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    sns.despine(ax=ax)

    summary_rows.append({
        "fund": name, "amfi_code": code,
        "current_nav": round(s0, 2),
        "mu_daily_pct": round(mu_d*100, 5),
        "sigma_daily_pct": round(sigma_d*100, 5),
        "sharpe_annual": round(sharpe_ann, 4),
        "n_simulations": N_SIMULATIONS,
        "horizon_years": 5,
        "median_5yr_nav": round(p50[-1], 2),
        "p05_5yr_nav":    round(p05[-1], 2),
        "p95_5yr_nav":    round(p95[-1], 2),
        "median_5yr_return_pct": round(ret_median, 2),
        "p05_5yr_return_pct":    round(ret_p05, 2),
        "p95_5yr_return_pct":    round(ret_p95, 2),
    })

# Hide unused subplot
if len(FOCUS_FUNDS) < 6:
    axes_flat[-1].axis("off")

fig.suptitle(
    "Monte Carlo NAV Projection — 5 Year Horizon (1,000 Simulations)\n"
    "Geometric Brownian Motion | Calibrated to 2022–2025 historical returns",
    fontsize=15, fontweight="bold", y=1.002)
plt.tight_layout()
out_png = REPS / "monte_carlo_projection.png"
plt.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"✓ Chart saved → {out_png}")

# Save summary
summary_df = pd.DataFrame(summary_rows)
out_csv = PROC / "monte_carlo_summary.csv"
summary_df.to_csv(out_csv, index=False)
print(f"✓ Summary → {out_csv}")
print("\nMonte Carlo Summary:")
print(summary_df[["fund","current_nav","median_5yr_return_pct",
                   "p05_5yr_return_pct","p95_5yr_return_pct"]].to_string(index=False))
