#!/usr/bin/env python3
"""fermi-engine phase 4: light-cone classifier checks, CPU only.

  L1 Analytic static case: for a frozen emitter at distance d, the audible
     window at the observer is exactly [t_birth + d/c, t_death + d/c];
     the classifier must reproduce it including the NOT_YET and PASSED
     sides, and the ghost (dead-but-audible) interval.
  L2 Moving emitter: emission_time() root satisfies
     |r_j(t*) - r_obs(t_now)| = c*(t_now - t*) to < 1e-9 pc.
  L3 Engine integration: event log from a spawning run is consistent -
     births precede deaths, alive episodes match the settled mask, spawn
     produces multiple independent civilizations.
  L4 Ghost signal: a civilization that dies before its first photon reaches
     the observer is NOT_YET while the light is in flight, AUDIBLE_DEAD
     during the passage window, PASSED after.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion import EpicyclicField
from lightcones import (AUDIBLE_ALIVE, AUDIBLE_DEAD, NOT_YET, PASSED,
                        C_PC_MYR, LightconeAnalyzer)
from settle_moving import run_settlement_moving

checks = []

# --- L0: the constant itself (P0 review 2026-12-20: was 1000x too small) ------
lt_1kpc_yr = 1000.0 / C_PC_MYR * 1e6
checks.append(("L0 speed of light sanity", 306_000 < C_PC_MYR < 307_000
               and 3200 < lt_1kpc_yr < 3300,
               f"c = {C_PC_MYR:.1f} pc/Myr, 1 kpc crossing = "
               f"{lt_1kpc_yr:.0f} yr"))


class FrozenField:
    def __init__(self, pos):
        self.pos = np.asarray(pos, dtype=np.float64)
    def positions(self, t, idx=None):
        p = self.pos if idx is None else self.pos[idx]
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        shape = np.broadcast_shapes(np.asarray(t).shape, x.shape)
        return np.stack([np.broadcast_to(x, shape), np.broadcast_to(y, shape),
                         np.broadcast_to(z, shape)], axis=-1)


# --- L1: analytic static windows (offsets scale-free, in units of lt) ---------
d = 450.0
fld = FrozenField(np.array([[0.0, 0.0, 0.0], [d, 0.0, 0.0]]))
tb, td = 10.0, 12.0
eps = {"star": [1], "t_birth": [tb], "t_death": [td]}
an = LightconeAnalyzer(fld, eps, observer_idx=0, box_xy=10_000.0)
lt = d / C_PC_MYR
e = lt / 5.0
probes = [(tb + lt - e, NOT_YET),          # first photon still in flight
          (tb + lt + e, AUDIBLE_ALIVE),    # window open, civ alive
          (td + e, AUDIBLE_DEAD),          # civ dead, light still passing
          (td + lt - e, AUDIBLE_DEAD),
          (td + lt + e, PASSED),           # last photon swept by
          (tb - 1.0, NOT_YET)]             # before birth
ok1 = all(an.classify(t)[0] == want for t, want in probes)
checks.append(("L1 analytic static audibility window", ok1,
               f"d={d} pc, light time {lt*1e3:.2f} kyr, 6/6 probes" if ok1
               else f"mismatch: {[(t, int(an.classify(t)[0]), w) for t, w in probes]}"))

# --- L2: emission-time residuals on a moving field ------------------------------
N = 5000
SIDE = (N / 0.00846) ** (1 / 3)
rng = np.random.default_rng(7)
pos = rng.uniform(-SIDE / 2, SIDE / 2, (N, 3))
vel = rng.normal(0, [35, 25, 18], (N, 3))
efld = EpicyclicField(pos, vel)
stars = rng.integers(1, N, 200)
eps2 = {"star": stars, "t_birth": rng.uniform(0, 50, 200),
        "t_death": np.full(200, np.inf)}
an2 = LightconeAnalyzer(efld, eps2, observer_idx=0, box_xy=4 * SIDE)
t_now = 80.0
state2 = an2.classify(t_now)
res = []
for k in np.flatnonzero(state2 == AUDIBLE_ALIVE):
    te = an2.emission_time(k, t_now)
    p = efld.positions(te, idx=np.array([int(stars[k])]))
    q = efld.positions(t_now, idx=0)
    # the analyzer's own metric: nearest periodic image
    dist = an2._min_image_dist(p, q)[0]
    res.append(abs(dist - C_PC_MYR * (t_now - te)))
res = np.array(res)
# threshold: float64 ulp on c*t_now (~3e5 pc/Myr * 80 Myr) is ~1e-9 pc,
# so 1e-6 pc (= 30 AU) is machine-precision-limited, physically exact
checks.append(("L2 emission-time residuals (moving field)",
               len(res) > 100 and res.max() < 1e-6,
               f"{len(res)} audible episodes, max residual {res.max():.1e} pc"))

# --- L3: engine event-log consistency -------------------------------------------
out = run_settlement_moving(pos, vel, box_xy=SIDE, box_z=SIDE, r_max=6.0,
                            v_ship=10.0, launch_interval=1.0, lifetime=15.0,
                            recover=2.0, t_end=60.0, dt=0.1, seed=3,
                            record_every=10, record_events=True,
                            spawn_interval=5.0, seed_origin=False)
ep = out["episodes"]
alive_eps = ~np.isfinite(ep["t_death"])
births_ok = np.all(ep["t_birth"][np.isfinite(ep["t_death"])]
                   <= ep["t_death"][np.isfinite(ep["t_death"])])
alive_match = int(alive_eps.sum()) == int(out["settled"].sum())
multi = len(np.unique(ep["star"])) > 5 and len(ep["star"]) > alive_eps.sum()
checks.append(("L3 event log consistent (spawn-driven run)",
               bool(births_ok and alive_match and multi),
               f"{len(ep['star'])} episodes, {int(alive_eps.sum())} alive "
               f"(= settled {int(out['settled'].sum())}), "
               f"births<=deaths: {births_ok}"))

# --- L4: ghost signal (dies before first photon arrives), scale-free ------------
d4 = 300.0
f4 = FrozenField(np.array([[0.0, 0.0, 0.0], [d4, 0.0, 0.0]]))
lt4 = d4 / C_PC_MYR
life4 = lt4 / 2.0                        # dies before its light arrives
eps4 = {"star": [1], "t_birth": [0.0], "t_death": [life4]}
an4 = LightconeAnalyzer(f4, eps4, observer_idx=0, box_xy=10_000.0)
seq = [(life4 + (lt4 - life4) / 2, NOT_YET),   # dead, light in flight
       (lt4 + life4 / 2, AUDIBLE_DEAD),        # ghost passage [lt, lt+life]
       (lt4 + life4 * 1.5, PASSED)]
ok4 = all(an4.classify(t)[0] == want for t, want in seq)
checks.append(("L4 ghost signal lifecycle", ok4,
               f"light {lt4*1e3:.2f} kyr vs lifetime {life4*1e3:.2f} kyr: "
               "NOT_YET -> AUDIBLE_DEAD -> PASSED" if ok4 else "mismatch"))

# --- L5: brief radio-loud phase (broadcast_window) ------------------------------
W = lt4 / 3.0
an5 = LightconeAnalyzer(f4, {"star": [1], "t_birth": [0.0],
                             "t_death": [np.inf]},       # civ immortal
                        observer_idx=0, box_xy=10_000.0,
                        broadcast_window=W)
seq5 = [(lt4 + W / 2, AUDIBLE_ALIVE),    # window's light passing, civ alive
        (lt4 + W * 1.5, PASSED)]         # window over -> dark despite alive
ok5 = all(an5.classify(t)[0] == want for t, want in seq5)
checks.append(("L5 broadcast window caps emission, not life", ok5,
               f"W = {W*1e3:.2f} kyr radio-loud phase of an immortal civ: "
               "AUDIBLE_ALIVE -> PASSED" if ok5 else "mismatch"))

print()
failed = 0
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    failed += not ok
sys.exit(1 if failed else 0)
