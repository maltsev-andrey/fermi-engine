#!/usr/bin/env python3
"""fermi-engine phase 3: CPU reference settlement engine on MOVING stars.

Same civilization model as settle_cpu.run_settlement, with two changes that
stellar motion forces:

  1. The neighbor structure is rebuilt per step (cKDTree with periodic
     boundaries in x, y; z periodic too when box_z is given - test topology -
     or physical when box_z=None, as in the production star field).
  2. A launch solves an INTERCEPT problem, not a lookup: flight time tau is
     the root of |r_target(t+tau) - r_launcher(t)| = v_ship * tau, with both
     trajectories closed-form epicyclic. The probe's range limit applies to
     the actual flight path, v*tau <= r_max, so tau_max = r_max / v_ship.
     A target receding faster than the ship can catch has no root - it is
     unreachable. This makes settlement encounter-driven in the Aurora
     regime (ships slower than stars).

RNG consumption mirrors the static engine exactly (exponential at origin,
exponential per arrival batch, one vector draw per step for launch gating),
so with zero stellar velocities and deterministic targeting the two engines
produce bit-identical histories - the reduction check in moving_checks.py.
"""

import numpy as np
from scipy.spatial import cKDTree

from motion import EpicyclicField

_BIGZ = 20000.0          # pseudo-period for the physical (non-periodic) z axis


def _intercept_taus(field, cand, t, origin, img, v_ship, tau_max, n_grid=96):
    # n_grid=96 since v1.1: the 24-point grid missed 4.6% of feasible
    # intercepts (short transversal windows between nodes; audited against
    # a 1920-point reference in tests/intercept_audit.py - 96 points leave
    # 0.17%, zero spurious, tau exact where both solve). Review P1-03.
    """Vectorized over candidates: first tau in (0, tau_max] with
    |pos_j(t+tau) + img_j - origin| = v_ship*tau, else inf (unreachable)."""
    taus = np.linspace(0.0, tau_max, n_grid + 1)
    traj = field.positions(t + taus[:, None], idx=cand) + img   # (g+1, m, 3)
    f = np.linalg.norm(traj - origin, axis=-1) - v_ship * taus[:, None]
    neg = f <= 0.0
    reach = neg.any(axis=0)
    out = np.full(len(cand), np.inf)
    if not reach.any():
        return out
    sel = np.flatnonzero(reach)
    k = np.argmax(neg[:, sel], axis=0)         # first grid index past the root
    lo, hi = taus[k - 1], taus[k]
    cj, imgj = cand[sel], img[sel]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p = field.positions(t + mid, idx=cj) + imgj
        hit = np.linalg.norm(p - origin, axis=-1) - v_ship * mid <= 0.0
        hi = np.where(hit, mid, hi)
        lo = np.where(hit, lo, mid)
    out[sel] = 0.5 * (lo + hi)
    return out


def run_settlement_moving(pos0, vel_kms, box_xy, *, r_max, v_ship,
                          launch_interval, lifetime, recover, t_end, dt,
                          seed=42, origin_idx=None, record_every=10,
                          target_mode="random", box_z=None, field=None,
                          record_events=False, spawn_interval=None,
                          seed_origin=True):
    """Settlement on an epicyclically moving star field. pos0/vel_kms define
    the field at t = 0; box_xy is the periodic in-plane box size (pc);
    box_z makes z periodic too (tests), None keeps z physical (production).
    field overrides the trajectory model (any object with positions(t, idx));
    the zero-velocity reduction test injects a frozen field here, because in
    a rotating sheet no configuration is truly static (zero peculiar velocity
    still shears at -2*A*x).

    Phase 4 additions (all default-off, so phase-3 parity is untouched):
    record_events=True returns per-settlement episodes (star, t_birth,
    t_death; inf while still alive at t_end) for light-cone analysis;
    spawn_interval=X spawns new civilizations on random unsettled stars as a
    Poisson process with mean X Myr between births (extra RNG draws only
    when enabled); seed_origin=False starts with no settlement at all -
    pure spawn-driven scenarios, with the origin star as a passive
    observer."""
    if field is None:
        field = EpicyclicField(pos0, vel_kms)
    n = len(pos0)
    rng = np.random.default_rng(seed)

    settled = np.zeros(n, dtype=bool)
    t_death = np.full(n, np.inf)
    recover_at = np.full(n, -np.inf)
    arrival = np.full(n, np.inf)

    if origin_idx is None:
        origin_idx = int(np.argmin((pos0 ** 2).sum(axis=1)))
    birth_t = np.full(n, np.nan)
    ep_star, ep_birth, ep_death = [], [], []
    if seed_origin:
        settled[origin_idx] = True
        t_death[origin_idx] = rng.exponential(lifetime)
        birth_t[origin_idx] = 0.0

    launch_p = dt / launch_interval
    tau_max = r_max / v_ship
    half = box_xy / 2.0
    bz = _BIGZ if box_z is None else box_z
    steps = int(np.ceil(t_end / dt))
    hist_t, hist_n = [], []

    for step in range(steps):
        t = step * dt

        dying = settled & (t_death <= t)
        if dying.any():
            if record_events:
                for i in np.flatnonzero(dying):
                    ep_star.append(i)
                    ep_birth.append(birth_t[i])
                    ep_death.append(t)
            settled[dying] = False
            recover_at[dying] = t + recover

        arriving = (arrival <= t) & ~settled & (recover_at <= t)
        if arriving.any():
            idx = np.flatnonzero(arriving)
            settled[idx] = True
            t_death[idx] = t + rng.exponential(lifetime, len(idx))
            arrival[idx] = np.inf
            birth_t[idx] = t

        if spawn_interval is not None:
            for _ in range(rng.poisson(dt / spawn_interval)):
                for _try in range(16):          # unsettled star, few retries
                    j = int(rng.integers(0, n))
                    if not settled[j]:
                        settled[j] = True
                        t_death[j] = t + rng.exponential(lifetime)
                        birth_t[j] = t
                        break

        src = np.flatnonzero(settled)
        if len(src):
            launching = src[rng.random(len(src)) < launch_p]
            if len(launching):
                unwrapped = field.positions(t)
                w = unwrapped.copy()
                w[:, 0] = (w[:, 0] + half) % box_xy
                w[:, 1] = (w[:, 1] + half) % box_xy
                if box_z is None:
                    w[:, 2] += _BIGZ / 2.0
                else:
                    w[:, 2] = (w[:, 2] + box_z / 2.0) % box_z
                tree = cKDTree(w, boxsize=[box_xy, box_xy, bz])
                neigh = tree.query_ball_point(w[launching], r_max)
                for i, nb in zip(launching, neigh):
                    cand = np.array([j for j in nb
                                     if j != i and not settled[j]],
                                    dtype=np.int64)
                    if not len(cand):
                        continue
                    # minimum-image offset, frozen over the (short) flight
                    dw = w[cand] - w[i]
                    dw[:, 0] = (dw[:, 0] + half) % box_xy - half
                    dw[:, 1] = (dw[:, 1] + half) % box_xy - half
                    if box_z is not None:
                        dw[:, 2] = (dw[:, 2] + box_z / 2.0) % box_z \
                            - box_z / 2.0
                    img = (unwrapped[i] + dw) - unwrapped[cand]
                    taus = _intercept_taus(field, cand, t, unwrapped[i], img,
                                           v_ship, tau_max)
                    ok = np.isfinite(taus)
                    if not ok.any():
                        continue
                    cand, taus = cand[ok], taus[ok]
                    if target_mode == "nearest":
                        k = int(np.argmin(taus))   # soonest arrival
                    else:
                        k = rng.integers(0, len(cand))
                    j = cand[k]
                    arrival[j] = min(arrival[j], t + taus[k])

        if step % record_every == 0:
            hist_t.append(t)
            hist_n.append(int(settled.sum()))

    out = {"t": np.array(hist_t), "n_settled": np.array(hist_n),
           "settled": settled, "origin_idx": origin_idx}
    if record_events:
        for i in np.flatnonzero(settled):       # still alive at t_end
            ep_star.append(i)
            ep_birth.append(birth_t[i])
            ep_death.append(np.inf)
        out["episodes"] = {"star": np.array(ep_star, dtype=np.int64),
                           "t_birth": np.array(ep_birth),
                           "t_death": np.array(ep_death)}
    return out
