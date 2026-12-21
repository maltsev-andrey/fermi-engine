#!/usr/bin/env python3
"""fermi-engine v1.1, review P1-04: dt convergence on the MOVING field.
Run on srv-tesla-bme (~10 min). The phase-1 dt study covered the static
engine; this one checks the stochastic moving pipeline end to end
(encounter sampling at dt vs ~0.12 Myr encounter windows was marginal).

silent_galaxy scenario, 5 seeds x dt in {0.1, 0.05, 0.025}; convergence is
STATISTICAL (same seed at different dt is a different realization), so the
test compares ensemble means: episodes, mean alive, inhabited fraction and
P(silent | inhabited) at duty 3e-3 must agree across dt within noise.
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

SEEDS = [42, 123, 7, 11, 22]
DTS = [0.1, 0.05, 0.025]
SC = dict(r_max=3.0, v_ship=10.0, launch_interval=0.5, lifetime=5.0,
          recover=5.0, spawn_interval=2.0, t_end=300.0)
RHO, W = 1.0, 0.003

df = pd.read_parquet(ROOT / "data" / "starfield_box.parquet")
pos = df[["x", "y", "z"]].values.astype(np.float64)
vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
obs = int(np.argmin((pos ** 2).sum(axis=1)))
field = EpicyclicField(pos, vel)
eng = GpuMovingSettlement(pos, None, box_xy=1000.0, r_max=SC["r_max"],
                          field=field)

rows = []
for dt in DTS:
    for seed in SEEDS:
        t0 = time.time()
        out = eng.run(v_ship=SC["v_ship"],
                      launch_interval=SC["launch_interval"],
                      lifetime=SC["lifetime"], recover=SC["recover"],
                      t_end=SC["t_end"], dt=dt, seed=seed,
                      record_every=max(1, int(round(1.0 / dt))),
                      record_events=True, spawn_interval=SC["spawn_interval"],
                      seed_origin=False)
        ep = out["episodes"]
        tb = ep["t_birth"]
        td = np.minimum(ep["t_death"], SC["t_end"])
        inhabited = merge_intervals(np.column_stack([tb, td]))
        inh = total_length(inhabited)
        sub = poisson_bursts(ep, RHO, np.random.default_rng(seed + 1000),
                             SC["t_end"])
        an = LightconeAnalyzer(field, sub, observer_idx=obs, box_xy=1000.0,
                               broadcast_window=W)
        _, a_s, a_e, _ = an.audible_intervals(SC["t_end"])
        aud = merge_intervals(np.column_stack([a_s, a_e]))
        p_sil = 1.0 - total_length(intersect_unions(inhabited, aud)) / inh
        rows.append({"dt": dt, "seed": seed,
                     "episodes": int(len(tb)),
                     "mean_alive": float(out["n_settled"].mean()),
                     "inh_frac": inh / SC["t_end"], "p_sil": p_sil,
                     "wall_s": round(time.time() - t0, 1)})
        cp.get_default_memory_pool().free_all_blocks()
        print(f"dt={dt:<6} seed={seed:<4} eps {rows[-1]['episodes']:>4} "
              f"mean_alive {rows[-1]['mean_alive']:.2f} "
              f"P(sil) {p_sil:.3f} ({rows[-1]['wall_s']:.0f} s)")

with open(ROOT / "data" / "dt_study.json", "w") as f:
    json.dump(rows, f, indent=1)

print("\nensemble means +/- sd over 5 seeds:")
print(f"{'dt':>6} {'episodes':>14} {'mean_alive':>14} "
      f"{'inh_frac':>12} {'P(sil|3e-3)':>14}")
base = None
for dt in DTS:
    r = [x for x in rows if x["dt"] == dt]
    stats = {}
    for k in ("episodes", "mean_alive", "inh_frac", "p_sil"):
        v = np.array([x[k] for x in r], dtype=float)
        stats[k] = (v.mean(), v.std(ddof=1))
    print(f"{dt:>6} "
          f"{stats['episodes'][0]:>8.1f}+/-{stats['episodes'][1]:<5.1f}"
          f"{stats['mean_alive'][0]:>8.2f}+/-{stats['mean_alive'][1]:<5.2f}"
          f"{stats['inh_frac'][0]:>7.3f}+/-{stats['inh_frac'][1]:<5.3f}"
          f"{stats['p_sil'][0]:>8.3f}+/-{stats['p_sil'][1]:<5.3f}")
    if base is None:
        base = stats
    else:
        flags = []
        for k in stats:
            se = np.sqrt((stats[k][1] ** 2 + base[k][1] ** 2) / 5)
            z = abs(stats[k][0] - base[k][0]) / se if se > 0 else 0.0
            if z > 3:
                flags.append(f"{k} (z={z:.1f})")
        print(f"        vs dt=0.1: " +
              ("CONVERGED (all |z| < 3)" if not flags
               else "DIVERGENT: " + ", ".join(flags)))
