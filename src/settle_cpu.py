#!/usr/bin/env python3
"""fermi-engine phase 1: CPU reference settlement engine.

The correctness oracle for the GPU port (phase 2). Deliberately simple NumPy,
no spatial tricks beyond a prebuilt neighbor list - clarity over speed.

Model (fixed time step, units: pc and Myr):
  - a settled star launches a probe with probability dt/launch_interval per step,
    toward a uniformly chosen unsettled neighbor within r_max;
  - the probe arrives after distance/v_ship and settles the target if it is
    not settled and not in post-collapse recovery;
  - settlements die after an exponential lifetime (mean lifetime_myr);
    dead systems become settleable again after recover_myr.

run_settlement() is pure given its RNG: same field + same seed = same history.
"""

import numpy as np
from scipy.spatial import cKDTree


def run_settlement(pos, *, r_max, v_ship, launch_interval, lifetime,
                   recover, t_end, dt, seed=42, origin_idx=None,
                   record_every=10, target_mode="random"):
    """Returns dict with history arrays and final state."""
    rng = np.random.default_rng(seed)
    n = len(pos)
    tree = cKDTree(pos)
    neighbors = tree.query_ball_point(pos, r_max)
    neighbors = [np.array([j for j in nb if j != i], dtype=np.int64)
                 for i, nb in enumerate(neighbors)]

    settled = np.zeros(n, dtype=bool)
    t_death = np.full(n, np.inf)
    recover_at = np.full(n, -np.inf)
    arrival = np.full(n, np.inf)

    if origin_idx is None:
        origin_idx = int(np.argmin((pos ** 2).sum(axis=1)))
    settled[origin_idx] = True
    t_death[origin_idx] = rng.exponential(lifetime)

    hist_t, hist_n, hist_r = [], [], []
    launch_p = dt / launch_interval
    steps = int(np.ceil(t_end / dt))

    for step in range(steps):
        t = step * dt

        # deaths
        dying = settled & (t_death <= t)
        if dying.any():
            settled[dying] = False
            recover_at[dying] = t + recover

        # arrivals
        arriving = (arrival <= t) & ~settled & (recover_at <= t)
        if arriving.any():
            idx = np.flatnonzero(arriving)
            settled[idx] = True
            t_death[idx] = t + rng.exponential(lifetime, len(idx))
            arrival[idx] = np.inf

        # launches
        src = np.flatnonzero(settled)
        if len(src):
            launching = src[rng.random(len(src)) < launch_p]
            for i in launching:
                nb = neighbors[i]
                if not len(nb):
                    continue
                cand = nb[~settled[nb]]
                if not len(cand):
                    continue
                if target_mode == "nearest":
                    d2 = ((pos[cand] - pos[i]) ** 2).sum(axis=1)
                    j = cand[int(np.argmin(d2))]
                else:
                    j = cand[rng.integers(0, len(cand))]
                d = np.linalg.norm(pos[j] - pos[i])
                arrival[j] = min(arrival[j], t + d / v_ship)

        if step % record_every == 0:
            hist_t.append(t)
            hist_n.append(int(settled.sum()))
            if settled.any():
                r = np.linalg.norm(pos[settled] - pos[origin_idx], axis=1)
                hist_r.append(float(r.max()))
            else:
                hist_r.append(0.0)

    return {"t": np.array(hist_t), "n_settled": np.array(hist_n),
            "r_front": np.array(hist_r), "settled": settled,
            "origin_idx": origin_idx, "neighbors": neighbors}


def reachable_set(neighbors, origin_idx):
    """Connected component of the r_max graph containing the origin (BFS)."""
    seen = {int(origin_idx)}
    frontier = [int(origin_idx)]
    while frontier:
        nxt = []
        for i in frontier:
            for j in neighbors[i]:
                j = int(j)
                if j not in seen:
                    seen.add(j)
                    nxt.append(j)
        frontier = nxt
    return seen
