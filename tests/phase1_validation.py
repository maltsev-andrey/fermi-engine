#!/usr/bin/env python3
"""fermi-engine phase 1 closure: dt-convergence + analytic front-speed model.

A) dt-convergence: the same scenario at dt = 0.2 / 0.1 / 0.05 Myr, 5 seeds
   each; the ensemble-mean time to settle 50% of the field must agree between
   successive dt levels within tolerance (the scheme has no hidden dt bias).

B) Hop-time model: measured front speed vs launch interval L must follow
       v_front = eta * <d> / (<d>/v_ship + beta * L)
   where <d> = 3/4 r_max is the mean hop length to a uniform target in a
   sphere. eta (geometric efficiency) and beta (effective wait fraction) are
   fitted; the model must explain the measurements within tolerance.

Output: data/phase1_validation.json, figures/fig_phase1_validation.png
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from settle_cpu import run_settlement

N = 10_000
DENSITY = 0.00846
SIDE = (N / DENSITY) ** (1 / 3)
R_MAX, V_SHIP = 10.0, 10.0
TOL_DT = 0.05          # 5% agreement between dt levels (ensemble means)
TOL_MODEL = 0.15       # 15% max relative residual for the hop-time model

rng = np.random.default_rng(7)
pos = rng.uniform(-SIDE / 2, SIDE / 2, (N, 3))
print(f"field: {N} stars, side {SIDE:.0f} pc")


def t50(dt, seed, launch_interval=0.5, t_end=40.0):
    out = run_settlement(pos, r_max=R_MAX, v_ship=V_SHIP,
                         launch_interval=launch_interval, lifetime=1e12,
                         recover=1.0, t_end=t_end, dt=dt, seed=seed,
                         record_every=1)
    half = np.searchsorted(out["n_settled"], N // 2)
    return out["t"][half] if half < len(out["t"]) else np.inf, out


def front_speed(launch_interval, seed):
    _, out = t50(0.1, seed, launch_interval=launch_interval,
                 t_end=40.0 + 12.0 * launch_interval)
    grow = out["r_front"] < 0.9 * out["r_front"].max()
    return np.polyfit(out["t"][grow], out["r_front"][grow], 1)[0]


results = {}
checks = []

# --- A: dt convergence --------------------------------------------------------
dts = [0.2, 0.1, 0.05]
seeds = [11, 22, 33, 44, 55]
means, sds = [], []
for dt in dts:
    vals = [t50(dt, s)[0] for s in seeds]
    means.append(float(np.mean(vals)))
    sds.append(float(np.std(vals)))
    print(f"dt={dt:5.2f}: t50 = {means[-1]:.2f} +- {sds[-1]:.2f} Myr")
rel = [abs(means[i + 1] - means[i]) / means[i + 1] for i in range(len(dts) - 1)]
ok_a = all(r < TOL_DT for r in rel)
checks.append(("A dt-convergence of t50", ok_a,
               f"relative shifts {[f'{r:.3f}' for r in rel]} < {TOL_DT}"))
results["dt_convergence"] = {"dt": dts, "t50_mean": means, "t50_sd": sds,
                             "relative_shift": [round(r, 4) for r in rel]}

# --- B: hop-time model --------------------------------------------------------
lints = [0.2, 0.5, 1.0, 2.0, 4.0]
v_meas = []
for L in lints:
    vs = [front_speed(L, s) for s in (11, 22, 33)]
    v_meas.append(float(np.mean(vs)))
    print(f"launch_interval={L:4.1f}: v_front = {v_meas[-1]:.2f} pc/Myr")

d_mean = 0.75 * R_MAX
t_hop = d_mean / V_SHIP


def model(L, eta, beta):
    return eta * d_mean / (t_hop + beta * L)


(eta, beta), _ = curve_fit(model, np.array(lints), np.array(v_meas),
                           p0=[0.7, 0.5], maxfev=10000)
v_fit = model(np.array(lints), eta, beta)
resid = np.abs(v_fit - v_meas) / np.array(v_meas)
ok_b = resid.max() < TOL_MODEL and 0.2 < eta <= 1.2
checks.append(("B hop-time front model fits", ok_b,
               f"eta={eta:.2f}, beta={beta:.2f}, max residual {resid.max():.3f}"))
results["front_model"] = {"launch_interval": lints, "v_front": v_meas,
                          "eta": round(float(eta), 3),
                          "beta": round(float(beta), 3),
                          "max_rel_residual": round(float(resid.max()), 4)}

(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)
(ROOT / "data" / "phase1_validation.json").write_text(
    json.dumps(results, indent=2))

# --- figure -------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.errorbar(dts, means, yerr=sds, fmt="o-", color=BLUE, capsize=4, lw=1.5)
ax.set_title("A: t50 vs time step (5 seeds, mean ± sd)", loc="left",
             fontweight="bold")
ax.set_xlabel("dt [Myr]")
ax.set_ylabel("time to 50% settled [Myr]")
ax.set_xscale("log")
ax = axes[1]
ax.plot(lints, v_meas, "o", color=BLUE, ms=7, label="measured")
Lg = np.linspace(min(lints), max(lints), 100)
ax.plot(Lg, model(Lg, eta, beta), color=ORANGE, lw=2,
        label=f"fit: v = {eta:.2f}·⟨d⟩/(⟨d⟩/v + {beta:.2f}·L)")
ax.set_title("B: front speed vs launch interval", loc="left", fontweight="bold")
ax.set_xlabel("launch interval L [Myr]")
ax.set_ylabel("v_front [pc/Myr]")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_phase1_validation.png", dpi=150)

print()
failed = 0
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    failed += not ok
print("wrote data/phase1_validation.json + figures/fig_phase1_validation.png")
sys.exit(1 if failed else 0)
