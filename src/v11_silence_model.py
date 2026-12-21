#!/usr/bin/env python3
"""fermi-engine v1.1, review P0-03: the nonlinear silence model.
Run on srv-tesla-bme (~3 min).

For Poisson radio bursts (rate rho, duration W, duty delta = rho*W) from
N(t) settled systems, the number of bursts audible at a random instant is
Poisson with mean delta * N(t), so

    P(silent at t) = exp(-delta * N(t))
    P(silent | inhabited) = E_t[ exp(-delta * N(t)) | N(t) > 0 ]

computed on the ACTUAL N(t) from each run's history - no stationarity or
independence-of-epochs assumption. The linear law 1 - delta*E[N] is its
first-order expansion and must fail once delta*N ~ 1. This script measures
P(silent) exactly (interval machinery) and compares both models, at
lifetimes 5 and 25 Myr across four decades of duty cycle.
"""

import json
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import EpicyclicField
from lightcones import (LightconeAnalyzer, intersect_unions, merge_intervals,
                        poisson_bursts, total_length)
from settle_gpu_moving import GpuMovingSettlement

SEEDS = [42, 123, 7]
L_GRID = [5.0, 25.0]
DELTAS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
W = 0.003
T = 300.0

df = pd.read_parquet(ROOT / "data" / "starfield_box.parquet")
pos = df[["x", "y", "z"]].values.astype(np.float64)
vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
obs = int(np.argmin((pos ** 2).sum(axis=1)))
field = EpicyclicField(pos, vel)
eng = GpuMovingSettlement(pos, None, box_xy=1000.0, r_max=3.0, field=field)

out_rows = []
for L in L_GRID:
    for seed in SEEDS:
        t0 = time.time()
        run = eng.run(v_ship=10.0, launch_interval=0.5, lifetime=L,
                      recover=5.0, t_end=T, dt=0.1, seed=seed,
                      record_every=10, record_events=True,
                      spawn_interval=2.0, seed_origin=False)
        ep = run["episodes"]
        tb = ep["t_birth"]
        td = np.minimum(ep["t_death"], T)
        inhabited = merge_intervals(np.column_stack([tb, td]))
        inh = total_length(inhabited)
        N_t = run["n_settled"].astype(float)          # every 1 Myr
        pos_mask = N_t > 0
        for delta in DELTAS:
            rho = delta / W
            sub = poisson_bursts(ep, rho,
                                 np.random.default_rng(seed + 1000), T)
            an = LightconeAnalyzer(field, sub, observer_idx=obs,
                                   box_xy=1000.0, broadcast_window=W)
            _, a_s, a_e, _ = an.audible_intervals(T)
            aud = merge_intervals(np.column_stack([a_s, a_e]))
            p_meas = 1.0 - total_length(intersect_unions(inhabited, aud)) / inh
            p_exp = float(np.exp(-delta * N_t[pos_mask]).mean())
            p_lin = max(0.0, 1.0 - delta * float(N_t[pos_mask].mean()))
            out_rows.append({"lifetime": L, "seed": seed, "delta": delta,
                             "n_bursts": int(len(sub["star"])),
                             "measured": p_meas, "model_exp": p_exp,
                             "model_linear": p_lin})
        cp.get_default_memory_pool().free_all_blocks()
        print(f"L={L:<4} seed={seed:<4} eps {len(tb):>4} "
              f"mean N {N_t[pos_mask].mean():.1f} ({time.time()-t0:.0f} s)")

with open(ROOT / "data" / "silence_model.json", "w") as f:
    json.dump(out_rows, f, indent=1)

print(f"\n{'L':>4} {'delta':>7} {'measured':>9} {'exp model':>10} "
      f"{'linear':>7}   (seed means)")
for L in L_GRID:
    for delta in DELTAS:
        r = [x for x in out_rows if x["lifetime"] == L and x["delta"] == delta]
        m = np.mean([x["measured"] for x in r])
        e = np.mean([x["model_exp"] for x in r])
        li = np.mean([x["model_linear"] for x in r])
        tag = " <- linear fails" if abs(li - m) > 5 * abs(e - m) + 0.02 else ""
        print(f"{L:>4g} {delta:>7g} {m:>9.3f} {e:>10.3f} {li:>7.3f}{tag}")

# ---------------------------------------------------------------- figure ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 11, "axes.titlesize": 12,
})
fig, ax = plt.subplots(figsize=(7.2, 5.2))
for L, c in zip(L_GRID, (BLUE, ORANGE)):
    m = [np.mean([x["measured"] for x in out_rows
                  if x["lifetime"] == L and x["delta"] == d]) for d in DELTAS]
    e = [np.mean([x["model_exp"] for x in out_rows
                  if x["lifetime"] == L and x["delta"] == d]) for d in DELTAS]
    li = [np.mean([x["model_linear"] for x in out_rows
                   if x["lifetime"] == L and x["delta"] == d]) for d in DELTAS]
    ax.plot(DELTAS, m, "o", ms=7, color=c, label=f"measured, L = {L:g} Myr")
    ax.plot(DELTAS, e, "-", lw=1.8, color=c,
            label=f"E[exp(-delta N(t))], L = {L:g}")
    ax.plot(DELTAS, li, "--", lw=1.2, color=c, alpha=0.5,
            label=f"linear, L = {L:g}")
ax.set_xscale("log")
ax.set_xlabel("broadcast duty cycle  delta = W x rho")
ax.set_ylabel("P(Earth silent | box inhabited)")
ax.set_ylim(0, 1.03)
ax.set_title("The nonlinear silence law on the actual N(t)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig_silence_model.png", dpi=150,
            bbox_inches="tight")
print("wrote data/silence_model.json + figures/fig_silence_model.png")
