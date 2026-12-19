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

C_PC_MYR = 306.6     # speed of light, pc/Myr

NOT_YET, AUDIBLE_ALIVE, AUDIBLE_DEAD, PASSED = 0, 1, 2, 3
STATE_NAMES = {NOT_YET: "not_yet_arrived", AUDIBLE_ALIVE: "audible_alive",
               AUDIBLE_DEAD: "audible_dead_ghost", PASSED: "signal_passed"}


class LightconeAnalyzer:
    def __init__(self, field, episodes, observer_idx, box_xy, box_z=None,
                 c=C_PC_MYR):
        self.field = field
        self.star = np.asarray(episodes["star"], dtype=np.int64)
        self.t_birth = np.asarray(episodes["t_birth"], dtype=np.float64)
        self.t_death = np.asarray(episodes["t_death"], dtype=np.float64)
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
            sub[arrived & alive_b] = AUDIBLE_ALIVE
            dead_arrived = arrived & ~alive_b
            if dead_arrived.any():
                # among dead with first photon arrived: still shining or past?
                idx_all = np.flatnonzero(born)
                da_mask = np.zeros(m, dtype=bool)
                da_mask[idx_all[dead_arrived]] = True
                g_death = self._g(np.minimum(self.t_death[da_mask], t_now),
                                  t_now, da_mask)
                sub_da = np.where(g_death >= 0.0, AUDIBLE_DEAD, PASSED)
                sub[dead_arrived] = sub_da
            state[born] = sub
        return state

    def emission_time(self, k, t_now, iters=60):
        """Emission time of the signal arriving at t_now from episode k
        (requires the episode to be audible). Bisection on monotone g."""
        lo = self.t_birth[k]
        hi = min(self.t_death[k], t_now)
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
