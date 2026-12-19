#!/usr/bin/env python3
"""fermi-engine phase 2: GPU vs CPU parity + performance.

Run on srv-tesla-bme (needs cupy + the V100 pinned via CUDA_VISIBLE_DEVICES).

  T1 EXACT parity, deterministic mode: nearest-target, launch every step,
     immortal settlements -> zero randomness in the dynamics. The GPU history
     must equal the CPU history step for step, and the final settled sets
     must be identical.
  T2 STATISTICAL parity, stochastic mode: ensembles of t50 (CPU 5 seeds,
     GPU 5 seeds) must agree within 3 combined standard errors.
  T3 GPU determinism: same seed twice -> identical history.
  T4 Performance: full starfield_box.parquet (4.18M stars), stochastic
     scenario; reports steps/s and star-steps/s.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from settle_cpu import run_settlement
from settle_gpu import GpuSettlement

checks = []

# shared small field (float32 everywhere so CPU and GPU see identical bytes)
N = 2000
DENSITY = 0.00846
SIDE = (N / DENSITY) ** (1 / 3)
rng = np.random.default_rng(7)
pos = rng.uniform(-SIDE / 2, SIDE / 2, (N, 3)).astype(np.float32)

# --- T1: exact parity in the deterministic mode -------------------------------
kw = dict(v_ship=10.0, launch_interval=0.1, lifetime=1e12, recover=1.0,
          t_end=12.0, dt=0.1, seed=1, record_every=1, target_mode="nearest")
cpu = run_settlement(pos, r_max=10.0, **kw)
gpu = GpuSettlement(pos, r_max=10.0).run(**kw)
same_hist = np.array_equal(cpu["n_settled"], gpu["n_settled"])
same_set = np.array_equal(cpu["settled"], gpu["settled"])
n_diff = int(np.sum(cpu["settled"] != gpu["settled"]))
checks.append(("T1 exact parity (deterministic mode)", same_hist and same_set,
               f"hist equal={same_hist}, set diff={n_diff} stars, "
               f"final n cpu={int(cpu['settled'].sum())} gpu={int(gpu['settled'].sum())}"))

# --- T2: statistical parity in the stochastic mode ----------------------------
def t50_cpu(seed):
    out = run_settlement(pos, r_max=10.0, v_ship=10.0, launch_interval=0.5,
                         lifetime=1e12, recover=1.0, t_end=30.0, dt=0.1,
                         seed=seed, record_every=1)
    k = np.searchsorted(out["n_settled"], N // 2)
    return out["t"][k]

def t50_gpu(seed):
    out = GpuSettlement(pos, r_max=10.0).run(
        v_ship=10.0, launch_interval=0.5, lifetime=1e12, recover=1.0,
        t_end=30.0, dt=0.1, seed=seed, record_every=1)
    k = np.searchsorted(out["n_settled"], N // 2)
    return out["t"][k]

seeds = [11, 22, 33, 44, 55]
c = np.array([t50_cpu(s) for s in seeds])
g = np.array([t50_gpu(s) for s in seeds])
se = np.sqrt(c.var(ddof=1) / len(c) + g.var(ddof=1) / len(g))
z = abs(c.mean() - g.mean()) / se
checks.append(("T2 statistical parity (t50 ensembles)", z < 3.0,
               f"cpu {c.mean():.2f}±{c.std():.2f}, gpu {g.mean():.2f}±{g.std():.2f}, z={z:.2f}"))

# --- T3: GPU determinism ------------------------------------------------------
a = GpuSettlement(pos, r_max=10.0).run(
    v_ship=10.0, launch_interval=0.5, lifetime=20.0, recover=2.0,
    t_end=15.0, dt=0.1, seed=99, record_every=1)
b = GpuSettlement(pos, r_max=10.0).run(
    v_ship=10.0, launch_interval=0.5, lifetime=20.0, recover=2.0,
    t_end=15.0, dt=0.1, seed=99, record_every=1)
ok3 = np.array_equal(a["n_settled"], b["n_settled"]) and \
    np.array_equal(a["settled"], b["settled"])
checks.append(("T3 GPU determinism (same seed twice)", ok3,
               f"final n={int(a['settled'].sum())}"))

# --- T4: performance on the full field ----------------------------------------
pq = ROOT / "data" / "starfield_box.parquet"
if pq.exists():
    import pandas as pd
    field = pd.read_parquet(pq)
    big = field[["x", "y", "z"]].values.astype(np.float32)
    eng = GpuSettlement(big, r_max=10.0)
    t_end, dt = 20.0, 0.1
    t0 = time.time()
    out = eng.run(v_ship=10.0, launch_interval=1.0, lifetime=50.0,
                  recover=5.0, t_end=t_end, dt=dt, seed=42, record_every=50)
    wall = time.time() - t0
    steps = int(t_end / dt)
    print(f"\nT4 perf: {len(big)} stars, {steps} steps in {wall:.1f} s "
          f"-> {steps/wall:.1f} steps/s, {len(big)*steps/wall:.2e} star-steps/s; "
          f"settled at end: {int(out['settled'].sum())}")
else:
    print("\nT4 perf: starfield_box.parquet not found, skipped")

print()
failed = 0
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    failed += not ok
sys.exit(1 if failed else 0)
