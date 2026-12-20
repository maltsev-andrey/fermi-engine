#!/usr/bin/env python3
"""fermi-engine v1.1: Aurora grid v2 - the P0-01/P0-02 rerun.
Run on srv-tesla-bme (~30-45 min, 200 GPU runs; json saved incrementally).

Fixes over the v1.0 grid (ch. 6 erratum):
  - PHASE-MIXED initial conditions (motion.phase_mixed_field): every star is
    resampled at a random phase of its own orbit, so ensemble thickness,
    density and dispersions are stationary - no coherent disk breathing.
  - The scale axis s multiplies the IN-PLANE peculiar velocities (U, V)
    only; W stays at its measured value, so the vertical structure is
    identical across rows and the axis isolates sigma_xy / v_ship. A
    separate "cold" row (all three components zero: pure differential
    shear) keeps the review-6.3 control, with its own honest geometry.
  - 10 dynamics seeds per cell with RANDOM origin stars; the phase-mixing
    seed (777) is separate from the dynamics seeds. Reported: median,
    5-95% range, and P(takeoff) = fraction of seeds exceeding 100 systems.
  - Per-configuration diagnostics: z_rms and mean neighbor degree at
    t = 0 / 60 / 120 Myr (stationarity on the record, review checkbox).
"""

import json
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import phase_mixed_field
from settle_gpu_moving import GpuMovingSettlement

OUT = ROOT / "data" / "aurora_grid_v2.json"
ROWS = ["cold", 0.0, 0.25, 0.5, 1.0]     # "cold" = all-zero peculiar; floats = s_xy with W full
R_GRID = [2.0, 3.0, 4.26, 6.0]
DYN_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
PHASE_SEED = 777

df = pd.read_parquet(ROOT / "data" / "starfield_box.parquet")
pos = df[["x", "y", "z"]].values.astype(np.float64)
vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
n = len(pos)
print(f"field: {n} stars; rows {ROWS} x r {R_GRID} x {len(DYN_SEEDS)} seeds")

results = {"rows": [str(r) for r in ROWS], "r_grid": R_GRID,
           "dyn_seeds": DYN_SEEDS, "phase_seed": PHASE_SEED,
           "diagnostics": [], "cells": []}

def save():
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)


def diagnostics(field, label):
    """z_rms and mean neighbor degree (r = 3 pc) at three epochs."""
    out = {"row": label, "z_rms": [], "mean_degree_r3": []}
    for t in (0.0, 60.0, 120.0):
        p = field.positions(t)
        w = p.copy()
        w[:, 0] = (w[:, 0] + 500.0) % 1000.0 - 500.0
        w[:, 1] = (w[:, 1] + 500.0) % 1000.0 - 500.0
        out["z_rms"].append(round(float(np.sqrt((w[:, 2] ** 2).mean())), 1))
        tree = cKDTree(w)
        probes = w[np.random.default_rng(0).choice(n, 4000, replace=False)]
        deg = np.array([len(x) - 1
                        for x in tree.query_ball_point(probes, 3.0)])
        out["mean_degree_r3"].append(round(float(deg.mean()), 3))
    print(f"  diag {label}: z_rms {out['z_rms']}, "
          f"degree(r=3) {out['mean_degree_r3']}")
    return out


for row in ROWS:
    if row == "cold":
        v = np.zeros_like(vel)
    else:
        v = vel.copy()
        v[:, :2] *= float(row)
    t0 = time.time()
    field = phase_mixed_field(pos, v, seed=PHASE_SEED)
    print(f"\nrow {row}: phase-mixed field built ({time.time()-t0:.0f} s)")
    results["diagnostics"].append(diagnostics(field, str(row)))
    save()
    for r in R_GRID:
        eng = GpuMovingSettlement(pos, None, box_xy=1000.0, r_max=r,
                                  field=field)
        settled = []
        t0 = time.time()
        for seed in DYN_SEEDS:
            org = int(np.random.default_rng(seed).integers(0, n))
            out = eng.run(v_ship=10.0, launch_interval=2.0, lifetime=1e12,
                          recover=1.0, t_end=120.0, dt=0.1, seed=seed,
                          origin_idx=org, record_every=200)
            settled.append(int(out["settled"].sum()))
            cp.get_default_memory_pool().free_all_blocks()
        settled = np.array(settled)
        cell = {"row": str(row), "r_max": r,
                "settled": settled.tolist(),
                "median": int(np.median(settled)),
                "p5": int(np.percentile(settled, 5)),
                "p95": int(np.percentile(settled, 95)),
                "p_takeoff": float((settled > 100).mean()),
                "wall_s": round(time.time() - t0, 1)}
        results["cells"].append(cell)
        save()
        print(f"  r={r:<5} median {cell['median']:>8} "
              f"[{cell['p5']}..{cell['p95']}] P(takeoff) {cell['p_takeoff']:.1f} "
              f"({cell['wall_s']:.0f} s)")
        del eng
        cp.get_default_memory_pool().free_all_blocks()

print(f"\nwrote {OUT}")
