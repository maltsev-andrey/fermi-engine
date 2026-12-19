#!/usr/bin/env python3
"""fermi-engine phase 3: the Aurora experiment on the production star field.

Carroll-Nellenback et al. 2019, qualitative claim to reproduce: with probe
range below the static percolation threshold, a motionless galaxy stays
unsettled forever, while the same galaxy with realistic stellar kinematics
keeps settling - stellar motion itself carries fresh stars through probe
range. Run on srv-tesla-bme (V100).

Scenario: r_max = 3 pc (static mean degree ~0.96, subcritical; threshold
~2.74 at 4.3 pc), v_ship = 10 pc/Myr (slower than the ~50-70 pc/Myr pair
dispersions), launch attempt every 0.5 Myr, immortal settlements, 200 Myr.

Outputs: data/aurora_result.json, figures/fig_aurora.png.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from settle_gpu import GpuSettlement
from settle_gpu_moving import GpuMovingSettlement

R_MAX = 3.0
PARAMS = dict(v_ship=10.0, launch_interval=0.5, lifetime=1e12, recover=1.0,
              t_end=200.0, dt=0.1, seed=42, record_every=10)

df = pd.read_parquet(ROOT / "data" / "starfield_box.parquet")
pos = df[["x", "y", "z"]].values.astype(np.float64)
vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
bad = ~np.isfinite(vel).all(axis=1)
if bad.any():
    pool = vel[~bad]
    vel[bad] = pool[np.random.default_rng(42).integers(0, len(pool),
                                                       bad.sum())]
    print(f"filled {bad.sum()} NaN velocity rows by resampling")
print(f"field: {len(pos)} stars, r_max = {R_MAX} pc "
      f"(static mean degree ~{0.00846 * 4/3 * np.pi * R_MAX**3:.2f})")

print("static run (motionless baseline)...")
t0 = time.time()
static = GpuSettlement(pos.astype(np.float32), r_max=R_MAX).run(**PARAMS)
print(f"  settled {int(static['settled'].sum())} "
      f"of {len(pos)} in {time.time()-t0:.0f} s")

print("moving run (epicyclic kinematics)...")
t0 = time.time()
eng = GpuMovingSettlement(pos, vel, box_xy=1000.0, r_max=R_MAX)
moving = eng.run(**PARAMS)
wall = time.time() - t0
print(f"  settled {int(moving['settled'].sum())} in {wall:.0f} s")

out = {
    "scenario": {"r_max_pc": R_MAX, **{k: (v if np.isfinite(v) else "inf")
                                       for k, v in PARAMS.items()
                                       if isinstance(v, (int, float))}},
    "static": {"final_settled": int(static["settled"].sum()),
               "t": static["t"].tolist(),
               "n_settled": static["n_settled"].tolist()},
    "moving": {"final_settled": int(moving["settled"].sum()),
               "t": moving["t"].tolist(),
               "n_settled": moving["n_settled"].tolist(),
               "wall_s": round(wall, 1)},
}
(ROOT / "data").mkdir(exist_ok=True)
with open(ROOT / "data" / "aurora_result.json", "w") as f:
    json.dump(out, f, indent=1)
print("wrote data/aurora_result.json")

# ---------------------------------------------------------------- figure ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 12,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

ax1.plot(static["t"], np.maximum(static["n_settled"], 1), color=BLUE, lw=2,
         label=f"static field (final: {int(static['settled'].sum())})")
ax1.plot(moving["t"], np.maximum(moving["n_settled"], 1), color=ORANGE, lw=2,
         label=f"moving field (final: {int(moving['settled'].sum())})")
ax1.set_yscale("log")
ax1.set_xlabel("time, Myr")
ax1.set_ylabel("settled systems")
ax1.set_title(f"The Aurora effect: r_max = {R_MAX} pc, subcritical when static")
ax1.legend(frameon=False, loc="upper left")

# final wrapped positions of settled stars (moving run)
import cupy as cp
wx, wy, _ = eng._wrapped(PARAMS["t_end"])
sm = moving["settled"]
xs = cp.asnumpy(wx)[sm]
ys = cp.asnumpy(wy)[sm]
if len(xs) > 50_000:
    pick = np.random.default_rng(0).choice(len(xs), 50_000, replace=False)
    xs, ys = xs[pick], ys[pick]
ax2.scatter(xs, ys, s=1.0, color=ORANGE, alpha=0.35, linewidths=0,
            rasterized=True)
ax2.scatter([0], [0], marker="*", s=140, color=INK, zorder=5,
            label="origin (Sun)")
ax2.set_xlim(-500, 500)
ax2.set_ylim(-500, 500)
ax2.set_aspect("equal")
ax2.set_xlabel("x, pc")
ax2.set_ylabel("y, pc")
ax2.set_title(f"settled systems at t = {PARAMS['t_end']:.0f} Myr (moving run)")
ax2.legend(frameon=False, loc="upper right")

fig.suptitle("Stellar motion unlocks a galaxy that is unreachable standing "
             "still", fontsize=13, y=1.00)
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "fig_aurora.png", dpi=150,
            bbox_inches="tight")
print("wrote figures/fig_aurora.png")
