#!/usr/bin/env python3
"""fermi-engine phase 3: validation of the closed-form epicyclic propagator.

CPU-only, runs anywhere (srv-anaconda-01, conda env fermi-engine).

  M1 Closed form vs brute-force RK4 integration of the Hill + vertical
     equations: max relative error < 1e-8 over 500 Myr.
  M2 Shear limit: a star with zero peculiar velocity stays at its radius
     and drifts azimuthally at exactly -2*A*x0.
  M3 Long-term stability: velocity dispersions and <z^2> bounded over
     2 Gyr on a 100k synthetic sample (no disk evaporation, no heating -
     the propagator is exact, so this guards the algebra, not the ODE).
  M4 Phase mixing keeps the box statistically uniform in the plane:
     chi-square over a 10x10 grid of the wrapped positions at t = 1 Gyr.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import (A_OORT, B_OORT, KAPPA, KMS, NU, OMEGA0,
                    EpicyclicField, wrap_xy)

checks = []
rng = np.random.default_rng(42)

# --- M1: closed form vs RK4 ---------------------------------------------------
n = 100
pos = rng.uniform(-500, 500, (n, 3))
vel = rng.normal(0, [35, 25, 18], (n, 3))          # km/s, disk-like dispersions
fld = EpicyclicField(pos, vel)

# RK4 on the same equations, same initial state
state = np.concatenate([pos, vel * KMS], axis=1).astype(np.float64)
state[:, 4] -= 2.0 * A_OORT * state[:, 0]          # add shear to vy, as the field does

def deriv(s):
    d = np.empty_like(s)
    d[:, :3] = s[:, 3:]
    d[:, 3] = 2.0 * OMEGA0 * s[:, 4] + 4.0 * A_OORT * OMEGA0 * s[:, 0]
    d[:, 4] = -2.0 * OMEGA0 * s[:, 3]
    d[:, 5] = -NU**2 * s[:, 2]
    return d

T, dt = 500.0, 0.01
for _ in range(int(T / dt)):
    k1 = deriv(state)
    k2 = deriv(state + 0.5 * dt * k1)
    k3 = deriv(state + 0.5 * dt * k2)
    k4 = deriv(state + dt * k3)
    state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

closed = fld.positions(T)
err = np.abs(closed - state[:, :3]).max() / np.abs(state[:, :3]).max()
checks.append(("M1 closed form vs RK4 (500 Myr)", err < 1e-8,
               f"max relative error {err:.2e}"))

# --- M2: pure-shear limit ------------------------------------------------------
p2 = np.array([[300.0, 0.0, 0.0], [-200.0, 50.0, 0.0]])
f2 = EpicyclicField(p2, np.zeros((2, 3)))
t2 = 173.4
q = f2.positions(t2)
x_stays = np.abs(q[:, 0] - p2[:, 0]).max()
y_expect = p2[:, 1] - 2.0 * A_OORT * p2[:, 0] * t2
y_err = np.abs(q[:, 1] - y_expect).max()
checks.append(("M2 shear limit (zero peculiar velocity)",
               x_stays < 1e-9 and y_err < 1e-9,
               f"x drift {x_stays:.1e} pc, y error {y_err:.1e} pc"))

# --- M3: long-term stability ---------------------------------------------------
n3 = 100_000
p3 = np.column_stack([rng.uniform(-500, 500, n3), rng.uniform(-500, 500, n3),
                      -300.0 * np.sign(rng.random(n3) - 0.5)
                      * np.log(1 - rng.random(n3))])
p3[:, 2] = np.clip(p3[:, 2], -499, 499)
v3 = rng.normal(0, [35, 25, 18], (n3, 3))
f3 = EpicyclicField(p3, v3)

def peculiar_sigma(t):
    """Dispersions of velocities relative to the local shear flow at the
    star's own position - the physically meaningful quantity. Sheet-frame
    vy mixes in the shear across +-1 kpc of guiding centers and grows by
    construction; peculiar vy stays disk-like."""
    q, v = f3.positions(t), f3.velocities(t)
    v = v.copy()
    v[:, 1] += 2.0 * A_OORT * q[:, 0]
    return v.std(axis=0)

# Single shared kappa means ensemble dispersions OSCILLATE forever with the
# epicyclic period (~83 Myr band, +-8%) - there is no phase mixing across
# stars at one frequency. The secular invariant is the PERIOD-AVERAGED
# dispersion; that is what must not drift between 2 and 4 Gyr.
def period_avg_sigma(t0):
    ts = t0 + np.linspace(0.0, 2 * np.pi / KAPPA, 16, endpoint=False)
    var = np.mean([peculiar_sigma(t) ** 2 for t in ts], axis=0)
    return np.sqrt(var)

def period_avg_zrms(t0):
    ts = t0 + np.linspace(0.0, 2 * np.pi / NU, 16, endpoint=False)
    return np.sqrt(np.mean([(f3.positions(t)[:, 2] ** 2).mean() for t in ts]))

sig0 = peculiar_sigma(0.0)
sig2, sig4 = period_avg_sigma(2000.0), period_avg_sigma(4000.0)
z2, z4 = period_avg_zrms(2000.0), period_avg_zrms(4000.0)
secular = np.all(np.abs(sig4 - sig2) / sig2 < 0.01) and \
    abs(z4 - z2) / z2 < 0.01
bounded = np.all(sig2 < 1.5 * sig0) and np.all(sig2 > sig0 / 1.5)
checks.append(("M3 secular invariance (period-averaged, 2 vs 4 Gyr)",
               bool(secular and bounded),
               f"sigma_pec {sig0.round(1)} -> {sig2.round(1)} -> "
               f"{sig4.round(1)} pc/Myr, z_rms {z2:.0f} -> {z4:.0f} pc"))

# --- M4: in-plane uniformity after wrap ----------------------------------------
w = wrap_xy(f3.positions(1000.0), 1000.0)
H, _, _ = np.histogram2d(w[:, 0], w[:, 1], bins=10,
                         range=[[-500, 500], [-500, 500]])
expected = n3 / 100.0
chi2 = float(((H - expected) ** 2 / expected).sum())   # dof = 99
ok4 = chi2 < 160.0   # ~p=0.0001 cutoff for 99 dof
checks.append(("M4 wrapped box stays uniform (t = 1 Gyr)", ok4,
               f"chi2 = {chi2:.0f} on 99 dof (expect ~99)"))

print()
failed = 0
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    failed += not ok
sys.exit(1 if failed else 0)
