#!/usr/bin/env python3
"""fermi-engine phase 3: moving-engine checks, CPU only.

  V1 Frozen-field reduction: with trajectories pinned to t = 0 positions
     and nearest targeting, the moving engine must reproduce the static
     engine bit for bit (RNG consumption is mirrored, the intercept
     degenerates to tau = d/v). A zero-UVW field is NOT static in a
     rotating sheet - zero peculiar velocity still shears at -2*A*x - so
     the engine-mechanics reduction uses an explicit frozen field; the
     motion physics itself is covered by motion_checks and V2.
  V2 Intercept residuals: every solved intercept satisfies
     |r_j(t+tau) - r_i(t)| = v*tau to < 1e-6 pc.
  V3 Aurora smoke test - the point of phase 3: at r_max = 3 pc the static
     field is below the percolation threshold (mean degree ~0.96, the front
     stalls in a finite component), while the same field with real disk
     kinematics keeps settling: stellar motion carries fresh stars through
     probe range. Test topology: fully periodic torus (box_z=SIDE) so the
     small test slab keeps its density while phase-mixing vertically.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import EpicyclicField
from settle_cpu import run_settlement
from settle_moving import _intercept_taus, run_settlement_moving

checks = []
DENSITY = 0.00846

# --- V1: zero velocities -> static engine, exactly ----------------------------
N1 = 2000
SIDE1 = (N1 / DENSITY) ** (1 / 3)
rng = np.random.default_rng(7)
pos1 = rng.uniform(-SIDE1 / 2, SIDE1 / 2, (N1, 3))
kw = dict(r_max=6.0, v_ship=10.0, launch_interval=0.5, lifetime=1e12,
          recover=1.0, t_end=15.0, dt=0.1, seed=1, record_every=1,
          target_mode="nearest")
class FrozenField:
    """positions(t) == positions(0): the motionless limit, for testing.
    Mirrors EpicyclicField.positions broadcasting (t x idx -> (..., 3))."""
    def __init__(self, pos):
        self.pos = np.asarray(pos, dtype=np.float64)
    def positions(self, t, idx=None):
        p = self.pos if idx is None else self.pos[idx]
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        shape = np.broadcast_shapes(np.asarray(t).shape, x.shape)
        return np.stack([np.broadcast_to(x, shape), np.broadcast_to(y, shape),
                         np.broadcast_to(z, shape)], axis=-1)

st = run_settlement(pos1, **kw)
mv = run_settlement_moving(pos1, None, box_xy=4 * SIDE1,
                           field=FrozenField(pos1), **kw)
same = np.array_equal(st["n_settled"], mv["n_settled"]) and \
    np.array_equal(st["settled"], mv["settled"])
checks.append(("V1 frozen-field reduction to static engine", same,
               f"hist equal={np.array_equal(st['n_settled'], mv['n_settled'])}, "
               f"final n static={int(st['settled'].sum())} "
               f"moving={int(mv['settled'].sum())}"))

# --- V2: intercept residuals ---------------------------------------------------
N = 10_000
SIDE = (N / DENSITY) ** (1 / 3)
pos = rng.uniform(-SIDE / 2, SIDE / 2, (N, 3))
vel = rng.normal(0, [35, 25, 18], (N, 3))
fld = EpicyclicField(pos, vel)
solved, tried, res = 0, 0, []
for i in rng.integers(0, N, 300):
    d = np.linalg.norm(pos - pos[i], axis=1)
    d[i] = np.inf
    cand = np.flatnonzero(d < 6.0)
    if not len(cand):
        continue
    tried += len(cand)
    taus = _intercept_taus(fld, cand, 0.0, pos[i],
                           np.zeros((len(cand), 3)), 10.0, 0.6)
    ok = np.isfinite(taus)
    solved += int(ok.sum())
    for j, tau in zip(cand[ok], taus[ok]):
        hit = fld.positions(tau, idx=int(j))
        res.append(abs(np.linalg.norm(hit - pos[i]) - 10.0 * tau))
res = np.array(res)
checks.append(("V2 intercept residuals", solved > 50 and res.max() < 1e-6,
               f"{solved}/{tried} in-range candidates interceptable "
               f"(ships slower than stars), max |f(tau)| = {res.max():.1e} pc"))

# --- V3: Aurora smoke test -----------------------------------------------------
kw3 = dict(r_max=3.0, v_ship=10.0, launch_interval=0.5, lifetime=1e12,
           recover=1.0, t_end=150.0, dt=0.1, seed=11, record_every=10)
static3 = run_settlement(pos, **kw3)
t0 = time.time()
moving3 = run_settlement_moving(pos, vel, box_xy=SIDE, box_z=SIDE, **kw3)
wall = time.time() - t0
ns, nm = int(static3["settled"].sum()), int(moving3["settled"].sum())
checks.append(("V3 Aurora regime: motion unlocks a subcritical field",
               nm >= 100 and ns <= 5,
               f"r_max 3 pc, 150 Myr: static plateau {ns} stars, "
               f"moving {nm} stars ({wall:.0f} s)"))

print()
failed = 0
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    failed += not ok
sys.exit(1 if failed else 0)
