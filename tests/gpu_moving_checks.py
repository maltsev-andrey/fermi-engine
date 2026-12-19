#!/usr/bin/env python3
"""fermi-engine phase 3: GPU moving engine vs CPU oracle. Run on srv-tesla-bme.

  G1 EXACT parity, deterministic mode WITH motion: nearest target, launch
     every step, immortal - the dynamics contain no RNG (motion itself is
     deterministic), so CPU and GPU histories must match. Both engines
     integrate bit-identical orbit constants in double precision; the only
     residual risk is libm-vs-CUDA trig at the last ulp.
  G2 STATISTICAL parity, stochastic mode: t50 ensembles within 3 SE.
  G3 GPU determinism: same seed twice -> identical run.
  G4 Performance: full starfield_box.parquet, moving engine, same scenario
     as the phase-2 static benchmark for a direct rebuild-cost comparison.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import EpicyclicField
from settle_moving import run_settlement_moving
from settle_gpu_moving import GpuMovingSettlement

checks = []
DENSITY = 0.00846
N = 2000
SIDE = (N / DENSITY) ** (1 / 3)
rng = np.random.default_rng(7)
pos = rng.uniform(-SIDE / 2, SIDE / 2, (N, 3))
vel = rng.normal(0, [35, 25, 18], (N, 3))
field = EpicyclicField(pos, vel)        # one set of orbit constants for both

# --- G1: exact parity, deterministic mode with motion -------------------------
kw = dict(v_ship=10.0, launch_interval=0.1, lifetime=1e12, recover=1.0,
          t_end=12.0, dt=0.1, seed=1, record_every=1, target_mode="nearest")
cpu = run_settlement_moving(pos, vel, box_xy=SIDE, box_z=SIDE,
                            field=field, r_max=6.0, **kw)
eng = GpuMovingSettlement(pos, vel, box_xy=SIDE, r_max=6.0, box_z=SIDE,
                          field=field)
gpu = eng.run(**kw)
same_hist = np.array_equal(cpu["n_settled"], gpu["n_settled"])
same_set = np.array_equal(cpu["settled"], gpu["settled"])
n_diff = int(np.sum(cpu["settled"] != gpu["settled"]))
checks.append(("G1 exact parity (deterministic, moving field)",
               same_hist and same_set,
               f"hist equal={same_hist}, set diff={n_diff}, "
               f"final n cpu={int(cpu['settled'].sum())} "
               f"gpu={int(gpu['settled'].sum())}"))

# --- G2: statistical parity, stochastic mode -----------------------------------
def t50_cpu(seed):
    out = run_settlement_moving(pos, vel, box_xy=SIDE, box_z=SIDE, field=field,
                                r_max=6.0, v_ship=10.0, launch_interval=0.5,
                                lifetime=1e12, recover=1.0, t_end=25.0, dt=0.1,
                                seed=seed, record_every=1)
    k = np.searchsorted(out["n_settled"], N // 2)
    return out["t"][min(k, len(out["t"]) - 1)]

def t50_gpu(seed):
    out = eng.run(v_ship=10.0, launch_interval=0.5, lifetime=1e12,
                  recover=1.0, t_end=25.0, dt=0.1, seed=seed, record_every=1)
    k = np.searchsorted(out["n_settled"], N // 2)
    return out["t"][min(k, len(out["t"]) - 1)]

seeds = [11, 22, 33, 44, 55]
c = np.array([t50_cpu(s) for s in seeds])
g = np.array([t50_gpu(s) for s in seeds])
se = np.sqrt(c.var(ddof=1) / len(c) + g.var(ddof=1) / len(g))
z = abs(c.mean() - g.mean()) / se
checks.append(("G2 statistical parity (t50 ensembles)", z < 3.0,
               f"cpu {c.mean():.2f}±{c.std():.2f}, "
               f"gpu {g.mean():.2f}±{g.std():.2f} Myr, z={z:.2f}"))

# --- G3: GPU determinism --------------------------------------------------------
kw3 = dict(v_ship=10.0, launch_interval=0.5, lifetime=20.0, recover=2.0,
           t_end=15.0, dt=0.1, seed=99, record_every=1)
a = eng.run(**kw3)
b = eng.run(**kw3)
ok3 = np.array_equal(a["n_settled"], b["n_settled"]) and \
    np.array_equal(a["settled"], b["settled"])
checks.append(("G3 GPU determinism (same seed twice)", ok3,
               f"final n={int(a['settled'].sum())}"))

# --- G4: performance on the full field ------------------------------------------
pq = ROOT / "data" / "starfield_box.parquet"
if pq.exists():
    import pandas as pd
    df = pd.read_parquet(pq)
    big_pos = df[["x", "y", "z"]].values.astype(np.float64)
    big_vel = df[["vx", "vy", "vz"]].values.astype(np.float64)
    bad = ~np.isfinite(big_vel).all(axis=1)
    if bad.any():
        pool = big_vel[~bad]
        fill = np.random.default_rng(42).integers(0, len(pool), bad.sum())
        big_vel[bad] = pool[fill]
        print(f"filled {bad.sum()} NaN velocity rows by resampling")
    big = GpuMovingSettlement(big_pos, big_vel, box_xy=1000.0, r_max=10.0)
    t_end, dt = 20.0, 0.1
    t0 = time.time()
    out = big.run(v_ship=10.0, launch_interval=1.0, lifetime=50.0,
                  recover=5.0, t_end=t_end, dt=dt, seed=42, record_every=50)
    wall = time.time() - t0
    steps = int(t_end / dt)
    print(f"\nG4 perf: {len(big_pos)} stars, {steps} steps in {wall:.1f} s "
          f"-> {steps/wall:.1f} steps/s, "
          f"{len(big_pos)*steps/wall:.2e} star-steps/s (static was 1.43e9); "
          f"settled at end: {int(out['settled'].sum())}")
else:
    print("\nG4 perf: starfield_box.parquet not found, skipped")

print()
failed = 0
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    failed += not ok
sys.exit(1 if failed else 0)
