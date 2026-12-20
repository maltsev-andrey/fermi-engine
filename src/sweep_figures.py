#!/usr/bin/env python3
"""fermi-engine phase 5: figures from data/sweep_results.json (CPU, any host)."""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

ROOT = Path(__file__).resolve().parent.parent
res = json.load(open(ROOT / "data" / "sweep_results.json"))

BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
    "axes.grid": False, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 12,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4))

# --- panel A: Aurora grid heatmap -------------------------------------------
rows = res["aurora_grid"]
s_vals = sorted({r["s"] for r in rows})
r_vals = sorted({r["r_max"] for r in rows})
M = np.full((len(s_vals), len(r_vals)), np.nan)
for r in rows:
    M[s_vals.index(r["s"]), r_vals.index(r["r_max"])] = max(r["settled_120myr"], 1)
cmap = LinearSegmentedColormap.from_list("blues", ["#eaf2fd", BLUE, "#0b3f7e"])
im = ax1.imshow(M, cmap=cmap, norm=LogNorm(vmin=1, vmax=max(M.max(), 10)),
                aspect="auto", origin="lower")
for i in range(len(s_vals)):
    for j in range(len(r_vals)):
        v = M[i, j]
        ax1.text(j, i, f"{int(v):,}".replace(",", " "),
                 ha="center", va="center", fontsize=9,
                 color="white" if v > M.max() ** 0.5 else INK)
ax1.set_xticks(range(len(r_vals)), [f"{v:g}" for v in r_vals])
ax1.set_yticks(range(len(s_vals)), [f"{v:g}" for v in s_vals])
ax1.set_xlabel("probe range r_max, pc")
ax1.set_ylabel("velocity dispersion scale s  (0 = cold disk, pure shear)")
ax1.set_title("Settled systems after 120 Myr: dispersion drives the Aurora effect")
fig.colorbar(im, ax=ax1, shrink=0.85, label="settled systems (log)")

# --- panel B: silence map ----------------------------------------------------
sm = res["silence_map"]
lifetimes = sorted({r["lifetime"] for r in sm})
colors = {lifetimes[0]: BLUE, lifetimes[1]: ORANGE, lifetimes[2]: AQUA} \
    if len(lifetimes) == 3 else {}
for L in lifetimes:
    rows_L = [r for r in sm if r["lifetime"] == L]
    duties = [w["duty_cycle"] for w in rows_L[0]["windowed"]]
    P = np.array([[w["p_silent_given_inhabited"] for w in r["windowed"]]
                  for r in rows_L])
    mean, lo, hi = P.mean(0), P.min(0), P.max(0)
    c = colors.get(L, INK)
    ax2.plot(duties, mean, marker="o", lw=1.8, ms=6, color=c,
             label=f"lifetime {L:g} Myr")
    ax2.fill_between(duties, lo, hi, color=c, alpha=0.18, linewidths=0)
ax2.set_xscale("log")
ax2.set_xlabel("broadcast duty cycle  W x rho")
ax2.set_ylabel("P(Earth silent | box inhabited)")
ax2.set_ylim(0, 1.03)
ax2.grid(True, color="#e7e7e7", linewidth=0.8)
ax2.set_title("Silence vs duty cycle, across two decades of lifetime")
ax2.legend(frameon=False, fontsize=9, loc="lower left")

fig.suptitle("Phase 5 sweeps: what fills a galaxy, and what keeps it quiet",
             fontsize=13, y=1.00)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_sweep.png", dpi=150, bbox_inches="tight")
print("wrote figures/fig_sweep.png")

# --- console summary: scenario table + ghost-share law -----------------------
print("\nScenario summary (mean over seeds):")
by = {}
for r in res["scenarios"]:
    by.setdefault(r["scenario"], []).append(r)
for name, rows_s in by.items():
    inh = np.mean([r["inhabited_frac"] for r in rows_s])
    peak = int(np.mean([r["peak_settled"] for r in rows_s]))
    p3 = np.mean([r["windowed"][1]["p_silent_given_inhabited"]
                  for r in rows_s])
    print(f"  {name:<14} inhabited {inh:.2f} of run, peak settled {peak:>6}, "
          f"P(silent | duty 3e-3) = {p3:.3f}")

print("\nGhost-share law (continuous mode): ghost share vs <d>/c/L")
for L in lifetimes:
    g = np.mean([r["continuous"]["ghost_share"]
                 for r in sm if r["lifetime"] == L])
    print(f"  L = {L:>4g} Myr: measured {g:.2e}, ~1.3 kyr/L = {0.0013/L:.2e}")
