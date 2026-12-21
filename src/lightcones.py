#!/usr/bin/env python3
"""fermi-engine phase 4: light-cone analysis of settlement event logs.

Every settlement broadcasts while alive. For an observer on star `obs` at
time t_now, a signal from an episode (star j, [t_birth, t_death]) exists at
the observer iff some emission time t_e in the broadcast window satisfies

    g(t_e) = |r_j(t_e) - r_obs(t_now)| - c * (t_now - t_e) = 0.

Stars move at <= ~50 pc/Myr << c = 306.6 pc/Myr, so g is strictly monotone
increasing in t_e and the whole classification reduces to endpoint sign
checks - no simulation, pure closed-form geometry:

    g(t_birth) > 0                       -> NOT_YET: first photon still in
                                            flight (or too far ever to have
                                            arrived)
    g(t_birth) <= 0 and alive            -> AUDIBLE_ALIVE: visible neighbor
    g(t_birth) <= 0 <= g(t_death), dead  -> AUDIBLE_DEAD: ghost signal -
                                            the civilization is gone, its
                                            light is still passing Earth
    g(t_death) < 0, dead                 -> PASSED: the last photon swept by,
                                            the system is dark again

Distances use the nearest periodic image in x, y (and z when box_z is set);
multi-wrap light echoes (~+3 Myr per crossing) are ignored, documented.
"""

import numpy as np

# speed of light: 299792.458 km/s (CODATA) * Julian Myr / pc
# = 306,601.39 pc/Myr. Light crosses the 1 kpc box in ~3262 YEARS, i.e.
# 0.0033 Myr - effectively instantaneous against Myr lifetimes. The ghost /
# not-yet regime therefore requires broadcast windows comparable to the
# light-crossing time (kyr-scale radio-loud phases), see broadcast_window.
# P0 review fix 2026-12-20: the previous value (306.6) was 1000x too small.
C_PC_MYR = 306601.39

NOT_YET, AUDIBLE_ALIVE, AUDIBLE_DEAD, PASSED = 0, 1, 2, 3
STATE_NAMES = {NOT_YET: "not_yet_arrived", AUDIBLE_ALIVE: "audible_alive",
               AUDIBLE_DEAD: "audible_dead_ghost", PASSED: "signal_passed"}


def poisson_bursts(episodes, rho, rng, t_end):
    """Vectorized radio-burst generation (review HPC item): for each
    settlement episode draw Poisson(rho * duration) burst start times
    uniform over the episode. Returns an episodes dict for the analyzer
    (t_death carries the civilization's death for ghost semantics).
    Replaces the per-episode Python loops (~100x faster at 1e5+ episodes)."""
    star = np.asarray(episodes["star"], dtype=np.int64)
    tb = np.asarray(episodes["t_birth"], dtype=np.float64)
    td = np.asarray(episodes["t_death"], dtype=np.float64)
    dur = np.clip(np.minimum(td, t_end) - tb, 0.0, None)
    n_b = rng.poisson(rho * dur)
    rep = np.repeat(np.arange(len(tb)), n_b)
    starts = tb[rep] + rng.random(len(rep)) * dur[rep]
    return {"star": star[rep], "t_birth": starts, "t_death": td[rep]}


def merge_intervals(iv):
    """(m,2) array -> merged disjoint union, sorted (k,2)."""
    iv = np.asarray(iv, dtype=np.float64).reshape(-1, 2)
    iv = iv[iv[:, 1] > iv[:, 0]]
    if not len(iv):
        return iv.reshape(0, 2)
    iv = iv[np.argsort(iv[:, 0])]
    out = [iv[0].copy()]
    for a, b in iv[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append(np.array([a, b]))
    return np.array(out)


def total_length(iv):
    iv = np.asarray(iv).reshape(-1, 2)
    return float((iv[:, 1] - iv[:, 0]).sum()) if len(iv) else 0.0


def intersect_unions(a, b):
    """Intersection of two merged unions -> merged (k,2)."""
    a, b = np.asarray(a).reshape(-1, 2), np.asarray(b).reshape(-1, 2)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo = max(a[i, 0], b[j, 0])
        hi = min(a[i, 1], b[j, 1])
        if hi > lo:
            out.append([lo, hi])
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return np.array(out).reshape(-1, 2)


class LightconeAnalyzer:
    def __init__(self, field, episodes, observer_idx, box_xy, box_z=None,
                 c=C_PC_MYR, broadcast_window=None, exclude_observer=True):
        """broadcast_window (Myr): each settlement broadcasts only for the
        first W Myr of its life (a brief radio-loud phase); None = while
        alive. Alive/dead labels always follow the civilization's t_death;
        the window caps only the EMISSION interval.
        exclude_observer (default True): episodes on the observer's own
        star are dropped from the source list - Earth does not detect
        itself (review P1-07); n_excluded_observer records how many."""
        self.field = field
        star = np.asarray(episodes["star"], dtype=np.int64)
        tb = np.asarray(episodes["t_birth"], dtype=np.float64)
        td = np.asarray(episodes["t_death"], dtype=np.float64)
        if exclude_observer:
            keep = star != int(observer_idx)
            self.n_excluded_observer = int((~keep).sum())
            star, tb, td = star[keep], tb[keep], td[keep]
        else:
            self.n_excluded_observer = 0
        self.star = star
        self.t_birth = tb
        self.t_death = td
        if broadcast_window is None:
            self.t_bend = self.t_death
        else:
            self.t_bend = np.minimum(self.t_death,
                                     self.t_birth + broadcast_window)
        self.obs = int(observer_idx)
        self.box = float(box_xy)
        self.box_z = box_z
        self.c = float(c)

    def _min_image_dist(self, p, q):
        """p: (m,3) emitter positions, q: (3,) observer position."""
        d = p - q
        d[:, 0] -= self.box * np.rint(d[:, 0] / self.box)
        d[:, 1] -= self.box * np.rint(d[:, 1] / self.box)
        if self.box_z is not None:
            d[:, 2] -= self.box_z * np.rint(d[:, 2] / self.box_z)
        return np.linalg.norm(d, axis=1)

    def _arrival(self, t_e, stars):
        """Arrival time at the observer of a signal emitted at t_e by each
        star: t_a = t_e + d(emitter at t_e, observer at t_a)/c, solved by
        fixed point (3 iterations; the correction is O(v*d/c^2) ~ 1e-9 Myr,
        so machine-exact for this problem). Vectorized."""
        t_e = np.asarray(t_e, dtype=np.float64)
        p = self.field.positions(t_e, idx=stars)
        t_a = t_e.copy()
        for _ in range(3):
            q = self.field.positions(t_a, idx=self.obs)
            t_a = t_e + self._min_image_dist(p, q) / self.c
        return t_a

    def audible_intervals(self, t_end):
        """Exact audibility windows at the observer for every episode whose
        broadcast interval [t_birth, min(t_bend, t_end)] is non-empty.
        Returns (episode_idx, a_start, a_end, ghost_start) with
        ghost_start = arrival moment after which the source civilization is
        dead (= a_end when no posthumous part, = a_start when all of it is).
        By monotonicity of arrival in emission time these windows are exact;
        epoch grids are not needed."""
        e_end = np.minimum(self.t_bend, t_end)
        valid = e_end > self.t_birth
        idx = np.flatnonzero(valid)
        stars = self.star[idx]
        a_s = self._arrival(self.t_birth[idx], stars)
        a_e = self._arrival(e_end[idx], stars)
        death = self.t_death[idx]
        ghost_start = np.clip(death, a_s, a_e)
        return idx, a_s, a_e, ghost_start

    def _g(self, t_e, t_now, ep_mask):
        """g(t_e) per selected episode; t_e array matches selection."""
        stars = self.star[ep_mask]
        q = self.field.positions(t_now, idx=self.obs)
        p = self.field.positions(t_e, idx=stars)
        return self._min_image_dist(p, q) - self.c * (t_now - t_e)

    def classify(self, t_now):
        """State of every episode at observer time t_now. Episodes born
        after t_now are NOT_YET by definition. Returns int array."""
        m = len(self.star)
        state = np.full(m, NOT_YET, dtype=np.int64)
        born = self.t_birth <= t_now
        if born.any():
            g_birth = self._g(self.t_birth[born], t_now, born)
            alive = ~np.isfinite(self.t_death) | (self.t_death > t_now)
            alive_b = alive[born]
            arrived = g_birth <= 0.0
            sub = np.full(born.sum(), NOT_YET, dtype=np.int64)
            if arrived.any():
                # last emission = end of the broadcast interval (capped by
                # the window); if its photon has passed, the signal era is
                # over regardless of whether the civilization survives
                idx_all = np.flatnonzero(born)
                ar_mask = np.zeros(m, dtype=bool)
                ar_mask[idx_all[arrived]] = True
                g_end = self._g(np.minimum(self.t_bend[ar_mask], t_now),
                                t_now, ar_mask)
                still = g_end >= 0.0
                sub_ar = np.where(still,
                                  np.where(alive_b[arrived],
                                           AUDIBLE_ALIVE, AUDIBLE_DEAD),
                                  PASSED)
                sub[arrived] = sub_ar
            state[born] = sub
        return state

    def emission_time(self, k, t_now, iters=60):
        """Emission time of the signal arriving at t_now from episode k
        (requires the episode to be audible). Bisection on monotone g."""
        lo = self.t_birth[k]
        hi = min(self.t_bend[k], t_now)
        sel = np.zeros(len(self.star), dtype=bool)
        sel[k] = True
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if self._g(np.array([mid]), t_now, sel)[0] <= 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def summary(self, t_now, n_settled_now=None):
        state = self.classify(t_now)
        counts = {STATE_NAMES[s]: int((state == s).sum())
                  for s in (NOT_YET, AUDIBLE_ALIVE, AUDIBLE_DEAD, PASSED)}
        n_audible = counts["audible_alive"] + counts["audible_dead_ghost"]
        out = {"t_now": float(t_now), **counts, "n_audible": n_audible,
               "silent": bool(n_audible == 0)}
        if n_settled_now is not None:
            out["n_settled_now"] = int(n_settled_now)
        return out

    def pairwise_causal_alive(self, t_now, max_civs=2000):
        """For civilizations alive at t_now: fraction of ordered pairs (i,j)
        where i's signal has reached j - the mutual-causal-contact matrix of
        the living (state 3 of the research questions). Capped at max_civs
        episodes for the O(k^2) evaluation."""
        alive = (self.t_birth <= t_now) & \
            (~np.isfinite(self.t_death) | (self.t_death > t_now))
        idx = np.flatnonzero(alive)[:max_civs]
        k = len(idx)
        if k < 2:
            return {"n_alive": int(k), "pairs_connected": 0,
                    "pairs_total": 0, "fraction_connected": np.nan}
        stars = self.star[idx]
        births = self.t_birth[idx]
        pos_now = self.field.positions(t_now, idx=stars)
        pos_birth = self.field.positions(births, idx=stars)
        conn = 0
        for a in range(k):
            # signal of a (emitted from birth onward) reached b by t_now?
            d = pos_birth[a] - pos_now
            d[:, 0] -= self.box * np.rint(d[:, 0] / self.box)
            d[:, 1] -= self.box * np.rint(d[:, 1] / self.box)
            if self.box_z is not None:
                d[:, 2] -= self.box_z * np.rint(d[:, 2] / self.box_z)
            g = np.linalg.norm(d, axis=1) - self.c * (t_now - births[a])
            conn += int((g[np.arange(k) != a] <= 0.0).sum())
        return {"n_alive": int(k), "pairs_connected": conn,
                "pairs_total": int(k * (k - 1)),
                "fraction_connected": conn / (k * (k - 1))}
