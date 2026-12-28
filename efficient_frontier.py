"""
efficient_frontier.py  —  B4 Bonus
Markowitz Efficient Frontier for 5 selected funds.
Plots the frontier, marks min-variance and max-Sharpe portfolios.

Usage:  python scripts/efficient_frontier.py
Output: reports/efficient_frontier.png, data/processed/optimal_portfolios.csv
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from scipy.optimize import minimize

matplotlib.use("Agg")
np.random.seed(42)

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REPS = ROOT / "reports"
REPS.mkdir(exist_ok=True)

RF_ANNUAL    = 0.065
TRADING_DAYS = 252
N_PORTFOLIOS = 10000

FUNDS = {
    119551: "SBI Bluechip",
    119598: "SBI Mid Cap",
    119601: "SBI Small Cap",
    120503: "ICICI Pru Bluechip",
    125497: "HDFC Top 100",
}
COLORS = ["#1565C0","#2E7D32","#E65100","#6A1B9A","#F9A825"]

# ── Load + compute returns ─────────────────────────────────────
nav = pd.read_csv(RAW / "nav_history.csv", parse_dates=["date"])
wide = nav.pivot(index="date", columns="amfi_code", values="nav").sort_index()
wide.index = pd.to_datetime(wide.index)

codes = [c for c in FUNDS if c in wide.columns]
names = [FUNDS[c] for c in codes]

ret  = wide[codes].pct_change().dropna()
mu   = ret.mean() * TRADING_DAYS            # annualised
cov  = ret.cov()  * TRADING_DAYS            # annualised
corr = ret.corr()
n    = len(codes)

# ── Portfolio stats ─────────────────────────────────────────────
def port_stats(w):
    w  = np.array(w)
    rp = w @ mu.values
    sp = np.sqrt(w @ cov.values @ w)
    sr = (rp - RF_ANNUAL) / sp
    return rp, sp, sr

# ── Random portfolios (Monte Carlo sampling) ───────────────────
sim_r, sim_s, sim_sr = [], [], []
sim_w = []
for _ in range(N_PORTFOLIOS):
    w = np.random.dirichlet(np.ones(n))
    r, s, sr = port_stats(w)
    sim_r.append(r); sim_s.append(s); sim_sr.append(sr); sim_w.append(w)

sim_r  = np.array(sim_r)
sim_s  = np.array(sim_s)
sim_sr = np.array(sim_sr)
sim_w  = np.array(sim_w)

# ── Optimised portfolios ────────────────────────────────────────
constraints = {"type":"eq","fun":lambda w: np.sum(w)-1}
bounds      = [(0.01, 0.70)] * n          # 1% min, 70% max per asset

# Max Sharpe
res_ms = minimize(lambda w: -port_stats(w)[2], x0=np.ones(n)/n,
                  method="SLSQP", bounds=bounds, constraints=constraints)
w_ms   = res_ms.x
r_ms, s_ms, sr_ms = port_stats(w_ms)

# Min Variance
res_mv = minimize(lambda w: port_stats(w)[1], x0=np.ones(n)/n,
                  method="SLSQP", bounds=bounds, constraints=constraints)
w_mv   = res_mv.x
r_mv, s_mv, sr_mv = port_stats(w_mv)

# Equal-weight baseline
w_eq          = np.ones(n)/n
r_eq, s_eq, sr_eq = port_stats(w_eq)

# ── Efficient frontier curve ────────────────────────────────────
target_returns = np.linspace(sim_r.min(), sim_r.max(), 100)
frontier_s = []
for tr in target_returns:
    cons = [{"type":"eq","fun":lambda w: np.sum(w)-1},
            {"type":"eq","fun":lambda w: port_stats(w)[0]-tr}]
    res = minimize(lambda w: port_stats(w)[1], x0=w_mv,
                   method="SLSQP", bounds=bounds, constraints=cons)
    if res.success:
        frontier_s.append(res.fun)
    else:
        frontier_s.append(np.nan)
frontier_s = np.array(frontier_s)

# ── Plot ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# ── Panel 1: Efficient frontier ─────────────────────────────────
ax = axes[0]
sc = ax.scatter(sim_s*100, sim_r*100, c=sim_sr, cmap="RdYlGn",
                alpha=0.55, s=12, zorder=2)
plt.colorbar(sc, ax=ax, label="Sharpe Ratio", fraction=0.035)

valid = ~np.isnan(frontier_s)
ax.plot(frontier_s[valid]*100, target_returns[valid]*100,
        color="#1565C0", lw=3, zorder=4, label="Efficient Frontier")

# Special portfolios
for (w, r, s, sr, lbl, marker, col, sz) in [
    (w_ms, r_ms, s_ms, sr_ms, f"Max Sharpe  (SR={sr_ms:.2f})", "*", "#F44336", 350),
    (w_mv, r_mv, s_mv, sr_mv, f"Min Variance (SR={sr_mv:.2f})","D","#FF9800", 200),
    (w_eq, r_eq, s_eq, sr_eq, f"Equal Weight (SR={sr_eq:.2f})", "s","#9C27B0", 200),
]:
    ax.scatter(s*100, r*100, marker=marker, color=col, s=sz,
               zorder=5, edgecolors="white", linewidths=1.5, label=lbl)

# Capital Market Line
x_cml = np.linspace(0, sim_s.max()*100*1.1, 80)
y_cml = RF_ANNUAL*100 + sr_ms*(x_cml - 0)
ax.plot(x_cml, y_cml, color="#1565C0", lw=1.5, ls="--", alpha=0.6, label="CML")
ax.scatter(0, RF_ANNUAL*100, color="#1565C0", s=80, marker="^", zorder=5, label=f"Rf={RF_ANNUAL*100:.1f}%")

ax.set_xlabel("Portfolio Risk — Annualised Std Dev (%)", fontsize=11)
ax.set_ylabel("Portfolio Return — Annualised (%)", fontsize=11)
ax.set_title("Markowitz Efficient Frontier\n5 Selected MF Schemes | 10,000 Monte Carlo Portfolios",
             fontsize=13, fontweight="bold", color="#1A237E")
ax.legend(fontsize=9, loc="upper left")
ax.tick_params(labelsize=9)
ax.yaxis.grid(True, ls="--", alpha=0.4); ax.xaxis.grid(True, ls="--", alpha=0.4)
ax.set_axisbelow(True); sns.despine(ax=ax)

# ── Panel 2: Asset weights comparison ───────────────────────────
ax2 = axes[1]
port_labels = ["Max Sharpe", "Min Variance", "Equal Weight"]
weight_data = [w_ms, w_mv, w_eq]
x = np.arange(n); w_width = 0.22
port_colors = ["#F44336","#FF9800","#9C27B0"]

for i,(pw,pl,pc) in enumerate(zip(weight_data, port_labels, port_colors)):
    bars = ax2.bar(x + i*w_width, pw*100, w_width,
                   label=pl, color=pc, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, pw*100):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax2.set_xticks(x + w_width); ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
ax2.set_ylabel("Portfolio Weight (%)", fontsize=11)
ax2.set_title("Asset Allocation: Optimised vs Equal Weight",
              fontsize=13, fontweight="bold", color="#1A237E")
ax2.legend(fontsize=9)
ax2.yaxis.grid(True, ls="--", alpha=0.4); ax2.set_axisbelow(True)
sns.despine(ax=ax2)

# Stats table
stats_data = [["Max Sharpe",  f"{r_ms*100:.2f}%", f"{s_ms*100:.2f}%", f"{sr_ms:.3f}"],
              ["Min Variance", f"{r_mv*100:.2f}%", f"{s_mv*100:.2f}%", f"{sr_mv:.3f}"],
              ["Equal Weight", f"{r_eq*100:.2f}%", f"{s_eq*100:.2f}%", f"{sr_eq:.3f}"]]
tbl = ax2.table(cellText=stats_data,
                colLabels=["Portfolio","Return","Std Dev","Sharpe"],
                cellLoc="center", loc="lower right",
                bbox=[0.50, 0.02, 0.48, 0.28])
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
for (r,c),cell in tbl.get_celld().items():
    if r==0: cell.set_facecolor("#1565C0"); cell.set_text_props(color="white",fontweight="bold")
    elif r==1: cell.set_facecolor("#FFEBEE")
    elif r==2: cell.set_facecolor("#FFF8E1")
    else:      cell.set_facecolor("#F3E5F5")

fig.suptitle("Markowitz Portfolio Optimisation — Bluestock MF Capstone (B4)",
             fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
out = REPS / "efficient_frontier.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"✓ Chart → {out}")

# Save optimal weights
opt_df = pd.DataFrame({
    "fund": names, "amfi_code": codes,
    "weight_max_sharpe": w_ms,
    "weight_min_variance": w_mv,
    "weight_equal": w_eq,
}).round(4)
csv_out = PROC / "optimal_portfolios.csv"
opt_df.to_csv(csv_out, index=False)
print(f"✓ Weights → {csv_out}")
print(f"\nMax Sharpe Portfolio:  Return={r_ms*100:.2f}%  Risk={s_ms*100:.2f}%  Sharpe={sr_ms:.3f}")
print(f"Min Variance Portfolio: Return={r_mv*100:.2f}%  Risk={s_mv*100:.2f}%  Sharpe={sr_mv:.3f}")
