#!/usr/bin/env python3
"""fermi-engine v1.1, review P1-03: does the 24-point intercept grid miss
short feasibility windows? CPU-only, independent of the parity tests
(which cannot catch this - CPU and GPU share the same grid).

Method: sample launcher/candidate pairs from a moving field at random
times, solve the intercept with the production grid (24 points) and with a
dense reference grid (1920 points, 80x finer). Report missed-feasible
pairs, spurious-feasible pairs, and tau errors. A Lipschitz argument bounds
when misses are possible: |df/dtau| <= v_rel + v_ship, so a window can hide
between nodes only if its depth min(f) > -(v_rel + v_ship) * dtau / 2.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import EpicyclicField
from settle_moving import _intercept_taus

# Audit the engine's PRODUCTION grid density against a 1920-point oracle.
# Historical result that motivated the v1.1 fix: the original 24-point
# grid missed 4.62% of feasible intercepts (27/585, zero spurious);
# density sweep 24/48/96/192 -> 4.62/1.71/0.17/0.00% missed.
import inspect
N_COARSE = inspect.signature(_intercept_taus).parameters["n_grid"].default

N = 20_000
DENSITY = 0.00846
SIDE = (N / DENSITY) ** (1 / 3)
R_MAX, V_SHIP = 3.0, 10.0
TAU_MAX = R_MAX / V_SHIP
rng = np.random.default_rng(13)
pos = rng.uniform(-SIDE / 2, SIDE / 2, (N, 3))
vel = rng.normal(0, [35, 25, 18], (N, 3))
fld = EpicyclicField(pos, vel)

from scipy.spatial import cKDTree

n_pairs = 0
missed, spurious, tau_err = [], [], []
for trial in range(60):
    t = rng.uniform(0, 200)
    p_t = fld.positions(t)
    # periodic torus, as the engines use (unwrapped coords disperse)
    w = p_t.copy()
    for ax in range(3):
        w[:, ax] = w[:, ax] % SIDE
    tree = cKDTree(w, boxsize=[SIDE, SIDE, SIDE])
    for i in rng.integers(0, N, 400):
        nb = [j for j in tree.query_ball_point(w[i], R_MAX) if j != i]
        if not nb:
            continue
        cand = np.array(nb, dtype=np.int64)
        n_pairs += len(cand)
        # minimum-image offset, frozen over the flight (engine convention)
        dw = w[cand] - w[i]
        dw -= SIDE * np.rint(dw / SIDE)
        img = (p_t[i] + dw) - p_t[cand]
        coarse = _intercept_taus(fld, cand, t, p_t[i], img, V_SHIP,
                                 TAU_MAX, n_grid=N_COARSE)
        fine = _intercept_taus(fld, cand, t, p_t[i], img, V_SHIP,
                               TAU_MAX, n_grid=1920)
        for k in range(len(cand)):
            c_ok, f_ok = np.isfinite(coarse[k]), np.isfinite(fine[k])
            if f_ok and not c_ok:
                missed.append((float(t), int(cand[k])))
            elif c_ok and not f_ok:
                spurious.append((float(t), int(cand[k])))
            elif c_ok and f_ok:
                tau_err.append(abs(coarse[k] - fine[k]))

tau_err = np.array(tau_err)
feasible = len(tau_err) + len(missed)
print(f"pairs tested: {n_pairs}, feasible (fine grid): {feasible} "
      f"({feasible / n_pairs * 100:.1f}%)")
print(f"missed by {N_COARSE}-point grid:   {len(missed)} "
      f"({len(missed) / max(1, feasible) * 100:.2f}% of feasible)")
print(f"spurious on {N_COARSE}-point grid: {len(spurious)}")
if len(tau_err):
    print(f"tau agreement where both solve: max |dtau| = {tau_err.max():.2e} Myr "
          f"(earlier-root differences would show as ~grid-step jumps)")
big = tau_err[tau_err > TAU_MAX / N_COARSE] if len(tau_err) else []
print(f"pairs where coarse found a LATER root than fine: {len(big)}")

verdict = len(missed) / max(1, feasible)
print(f"\nVERDICT: miss rate {verdict * 100:.2f}% "
      + (f"- {N_COARSE}-point production grid adequate "
         "(conservative bias only, documented in ch. 6)"
         if verdict < 0.01 else "- RAISE n_grid in production"))
