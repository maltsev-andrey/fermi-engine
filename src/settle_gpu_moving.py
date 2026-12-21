#!/usr/bin/env python3
"""fermi-engine phase 3: GPU settlement engine on MOVING stars (CuPy + CUDA).

Mirror of settle_moving.run_settlement_moving at millions of stars:

  - closed-form epicyclic trajectories evaluated on device (orbit constants
    copied bit-for-bit from the CPU EpicyclicField, double precision);
  - the spatial hash is rebuilt every step from the wrapped positions
    (static cell layout tied to the periodic box, 27-cell scan with
    modular wrap in x and y; z physical or periodic via box_z);
  - the launch kernel solves the same intercept problem as the CPU oracle
    (24-point grid + 36 bisections on |r_j(t+tau) - r_i(t)| = v*tau,
    tau_max = r_max / v_ship), in double precision so the deterministic
    mode stays comparable with the float64 CPU reference;
  - arrival collisions via cupyx scatter_min, same min() semantics.

Parity contract (tests/gpu_moving_checks.py): exact history match with the
CPU oracle in the deterministic mode (nearest target, launch every step,
immortal - motion itself is deterministic, so it stays inside the exact
test); statistical parity in stochastic mode; GPU runs seed-reproducible.
"""

import cupy as cp
import cupyx
import numpy as np

from motion import KAPPA, NU, OMEGA0, EpicyclicField

_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void launch_moving(const double* __restrict__ wx,
                   const double* __restrict__ wy,
                   const double* __restrict__ wz,
                   const double* __restrict__ xg, const double* __restrict__ cx,
                   const double* __restrict__ sx, const double* __restrict__ y0,
                   const double* __restrict__ dr, const double* __restrict__ cz,
                   const double* __restrict__ sz,
                   const long long* __restrict__ launchers, const int n_launch,
                   const int* __restrict__ order,
                   const long long* __restrict__ cell_start,
                   const long long* __restrict__ cell_end,
                   const unsigned char* __restrict__ settled,
                   const double t, const double box, const double zbox,
                   const double z0g, const double cell,
                   const int nx, const int ny, const int nz,
                   const double kappa, const double nu, const double c2ok,
                   const double v_ship, const double tau_max,
                   const double r2max, const int nearest_mode,
                   const unsigned long long seed, const unsigned long long step,
                   long long* __restrict__ out_target,
                   double* __restrict__ out_tau)
{
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= n_launch) return;
    const long long i = launchers[tid];
    const double wxi = wx[i], wyi = wy[i], wzi = wz[i];

    // launcher's unwrapped position at t
    const double ckt = cos(kappa * t), skt = sin(kappa * t);
    const double cnt = cos(nu * t),    snt = sin(nu * t);
    const double ox = xg[i] + cx[i] * ckt + sx[i] * skt;
    const double oy = y0[i] + dr[i] * t - c2ok * (cx[i] * skt + sx[i] * (1.0 - ckt));
    const double oz = cz[i] * cnt + sz[i] * snt;

    const int cxi = (int)((wxi + box * 0.5) / cell);
    const int cyi = (int)((wyi + box * 0.5) / cell);
    int czi = (int)((wzi - z0g) / cell);
    if (czi < 0) czi = 0;
    if (czi >= nz) czi = nz - 1;
    const bool zper = zbox > 0.0;

    unsigned long long s = seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)(i + 1))
                                ^ (0xBF58476D1CE4E5B9ULL * (step + 1));
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;

    long long best = -1;
    double best_tau = 1e30;
    unsigned int count = 0;

    for (int dzc = -1; dzc <= 1; ++dzc) {
        int zc = czi + dzc;
        if (zper) { zc = (zc + nz) % nz; }
        else if (zc < 0 || zc >= nz) continue;
        for (int dyc = -1; dyc <= 1; ++dyc) {
            const int yc = (cyi + dyc + ny) % ny;
            for (int dxc = -1; dxc <= 1; ++dxc) {
                const int xc = (cxi + dxc + nx) % nx;
                const long long c = (long long)xc + (long long)nx *
                                    ((long long)yc + (long long)ny * (long long)zc);
                for (long long k = cell_start[c]; k < cell_end[c]; ++k) {
                    const long long j = order[k];
                    if (j == i || settled[j]) continue;
                    // minimum-image displacement on the wrapped torus
                    double dwx = wx[j] - wxi; dwx -= box * rint(dwx / box);
                    double dwy = wy[j] - wyi; dwy -= box * rint(dwy / box);
                    double dwz = wz[j] - wzi;
                    if (zper) dwz -= zbox * rint(dwz / zbox);
                    const double d2 = dwx * dwx + dwy * dwy + dwz * dwz;
                    if (d2 > r2max) continue;

                    // image offset, frozen over the flight:
                    // img = (origin + dw) - unwrapped_j(t)
                    const double jx0 = xg[j] + cx[j] * ckt + sx[j] * skt;
                    const double jy0 = y0[j] + dr[j] * t
                        - c2ok * (cx[j] * skt + sx[j] * (1.0 - ckt));
                    const double jz0 = cz[j] * cnt + sz[j] * snt;
                    const double imx = (ox + dwx) - jx0;
                    const double imy = (oy + dwy) - jy0;
                    const double imz = (oz + dwz) - jz0;

                    // first sign change of f(tau) on the 24-point grid
                    // 96-point grid since v1.1 (review P1-03): 24 points
                    // missed 4.6% of feasible intercepts; 96 leave 0.17%.
                    double lo = 0.0, hi = -1.0;
                    for (int g = 1; g <= 96; ++g) {
                        const double tau = tau_max * g / 96.0;
                        const double tg = t + tau;
                        const double ck = cos(kappa * tg), sk = sin(kappa * tg);
                        const double cn = cos(nu * tg),    sn = sin(nu * tg);
                        const double px = xg[j] + cx[j] * ck + sx[j] * sk + imx - ox;
                        const double py = y0[j] + dr[j] * tg
                            - c2ok * (cx[j] * sk + sx[j] * (1.0 - ck)) + imy - oy;
                        const double pz = cz[j] * cn + sz[j] * sn + imz - oz;
                        if (sqrt(px * px + py * py + pz * pz) - v_ship * tau <= 0.0) {
                            hi = tau;
                            lo = tau_max * (g - 1) / 96.0;
                            break;
                        }
                    }
                    if (hi < 0.0) continue;        // unreachable within range
                    for (int it = 0; it < 36; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        const double tg = t + mid;
                        const double ck = cos(kappa * tg), sk = sin(kappa * tg);
                        const double cn = cos(nu * tg),    sn = sin(nu * tg);
                        const double px = xg[j] + cx[j] * ck + sx[j] * sk + imx - ox;
                        const double py = y0[j] + dr[j] * tg
                            - c2ok * (cx[j] * sk + sx[j] * (1.0 - ck)) + imy - oy;
                        const double pz = cz[j] * cn + sz[j] * sn + imz - oz;
                        if (sqrt(px * px + py * py + pz * pz) - v_ship * mid <= 0.0)
                            hi = mid;
                        else
                            lo = mid;
                    }
                    const double tau = 0.5 * (lo + hi);

                    if (nearest_mode) {
                        if (tau < best_tau || (tau == best_tau && j < best)) {
                            best_tau = tau; best = j;
                        }
                    } else {
                        count += 1;
                        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                        const unsigned long long r = s * 0x2545F4914F6CDD1DULL;
                        if ((unsigned int)(r % count) == 0u) {
                            best_tau = tau; best = j;
                        }
                    }
                }
            }
        }
    }
    out_target[tid] = best;
    out_tau[tid] = best < 0 ? 0.0 : best_tau;
}
""", "launch_moving")


class GpuMovingSettlement:
    def __init__(self, pos0, vel_kms, box_xy, r_max, *, box_z=None,
                 field=None):
        """pos0 (n,3), vel_kms (n,3) float64 host arrays at t = 0.
        Orbit constants are taken from (or built exactly like) the CPU
        EpicyclicField, so both engines integrate identical orbits."""
        if field is None:
            field = EpicyclicField(np.asarray(pos0, dtype=np.float64),
                                   np.asarray(vel_kms, dtype=np.float64))
        self.n = len(field.x_g)
        self.box = float(box_xy)
        self.box_z = box_z
        self.r_max = float(r_max)

        self.xg = cp.asarray(field.x_g, dtype=cp.float64)
        self.cx = cp.asarray(field.cx, dtype=cp.float64)
        self.sx = cp.asarray(field.sx, dtype=cp.float64)
        self.y0 = cp.asarray(field.y0, dtype=cp.float64)
        self.dr = cp.asarray(field.drift, dtype=cp.float64)
        self.cz = cp.asarray(field.cz, dtype=cp.float64)
        self.sz = cp.asarray(field.sz, dtype=cp.float64)

        # cell layout: x,y tied to the periodic box; z from orbit amplitudes.
        # Resolution is capped at 200 cells per axis: cells may be larger
        # than r_max (the 27-cell scan then sees more candidates, the
        # accepted set is identical), which keeps cell_start/cell_end
        # arrays bounded for small r_max on a 1 kpc box.
        self.nx = max(1, min(int(self.box // self.r_max), 200))
        self.cell = self.box / self.nx          # >= r_max by construction
        if box_z is not None:
            # periodic z shares the cell size, so it must tile exactly:
            # the test topology is a cube (box_z == box_xy)
            assert abs(box_z - box_xy) < 1e-9, \
                "periodic z requires box_z == box_xy (cubic test torus)"
            self.zcell_box = float(box_z)
            self.z0g = -box_z / 2.0
            self.nzc = self.nx
        else:
            # z extent from the 99.9th percentile of orbit amplitudes, not
            # the maximum: outlier stars are clamped into the edge cells
            # (host and kernel both clamp), which is exact because
            # cell >= r_max - any pair within r_max maps to adjacent cells.
            amp_all = cp.sqrt(self.cz ** 2 + self.sz ** 2)
            amp = float(cp.percentile(amp_all, 99.9)) + 2 * self.cell
            self.z0g = -amp
            self.nzc = int(np.ceil(2 * amp / self.cell)) + 1
            self.zcell_box = -1.0

    def _wrapped(self, t):
        ck, sk = np.cos(KAPPA * t), np.sin(KAPPA * t)
        cn, sn = np.cos(NU * t), np.sin(NU * t)
        x = self.xg + self.cx * ck + self.sx * sk
        y = self.y0 + self.dr * t - (2.0 * OMEGA0 / KAPPA) * (
            self.cx * sk + self.sx * (1.0 - ck))
        z = self.cz * cn + self.sz * sn
        half = self.box / 2.0
        x = (x + half) % self.box - half
        y = (y + half) % self.box - half
        if self.box_z is not None:
            z = (z + self.box_z / 2.0) % self.box_z - self.box_z / 2.0
        return x, y, z

    def run(self, *, v_ship, launch_interval, lifetime, recover, t_end, dt,
            seed=42, origin_idx=None, record_every=10, target_mode="random",
            record_events=False, spawn_interval=None, seed_origin=True):
        """record_events / spawn_interval / seed_origin mirror the CPU
        engine's phase-4 additions; all default off, so phase-3 parity runs
        are byte-identical to before."""
        n = self.n
        rng = cp.random.default_rng(seed)
        settled = cp.zeros(n, dtype=cp.uint8)
        t_death = cp.full(n, cp.inf, dtype=cp.float64)
        recover_at = cp.full(n, -cp.inf, dtype=cp.float64)
        arrival = cp.full(n, cp.inf, dtype=cp.float64)
        birth_t = cp.full(n, cp.nan, dtype=cp.float64)
        ep_star, ep_birth, ep_death = [], [], []

        if origin_idx is None:
            x0, y0, z0 = self._wrapped(0.0)
            origin_idx = int(cp.argmin(x0 ** 2 + y0 ** 2 + z0 ** 2))
        immortal = not np.isfinite(lifetime) or lifetime > 1e11
        if seed_origin:
            settled[origin_idx] = 1
            birth_t[origin_idx] = 0.0
            if not immortal:
                t_death[origin_idx] = -lifetime * cp.log(1 - rng.random())

        launch_p = dt / launch_interval
        tau_max = self.r_max / v_ship
        steps = int(np.ceil(t_end / dt))
        nearest = 1 if target_mode == "nearest" else 0
        hist_t, hist_n = [], []

        for step in range(steps):
            t = step * dt
            if not immortal:
                dying = (settled == 1) & (t_death <= t)
                if bool(dying.any()):
                    if record_events:
                        idxd = cp.flatnonzero(dying)
                        ep_star.extend(cp.asnumpy(idxd).tolist())
                        ep_birth.extend(cp.asnumpy(birth_t[idxd]).tolist())
                        ep_death.extend([t] * int(len(idxd)))
                    settled[dying] = 0
                    recover_at[dying] = t + recover

            arriving = (arrival <= t) & (settled == 0) & (recover_at <= t)
            if bool(arriving.any()):
                idx = cp.flatnonzero(arriving)
                settled[idx] = 1
                if not immortal:
                    t_death[idx] = t - lifetime * cp.log(
                        1 - rng.random(len(idx), dtype=cp.float64))
                arrival[idx] = cp.inf
                birth_t[idx] = t

            if spawn_interval is not None:
                n_sp = int(rng.poisson(dt / spawn_interval))
                for _ in range(n_sp):
                    for _try in range(16):
                        j = int(rng.integers(0, n))
                        if int(settled[j]) == 0:
                            settled[j] = 1
                            birth_t[j] = t
                            if not immortal:
                                t_death[j] = t - lifetime * cp.log(
                                    1 - rng.random())
                            break

            src = cp.flatnonzero(settled == 1).astype(cp.int64)
            if len(src):
                if launch_p >= 1.0:
                    launchers = src
                else:
                    launchers = src[rng.random(len(src), dtype=cp.float64)
                                    < launch_p]
                if len(launchers):
                    wx, wy, wz = self._wrapped(t)
                    cxi = ((wx + self.box / 2.0) / self.cell).astype(cp.int64)
                    cyi = ((wy + self.box / 2.0) / self.cell).astype(cp.int64)
                    czi = ((wz - self.z0g) / self.cell).astype(cp.int64)
                    cp.clip(cxi, 0, self.nx - 1, out=cxi)
                    cp.clip(cyi, 0, self.nx - 1, out=cyi)
                    cp.clip(czi, 0, self.nzc - 1, out=czi)
                    cid = cxi + self.nx * (cyi + self.nx * czi)
                    order = cp.argsort(cid).astype(cp.int32)
                    cid_sorted = cid[order]
                    ncell = self.nx * self.nx * self.nzc
                    cell_start = cp.searchsorted(cid_sorted, cp.arange(ncell),
                                                 side="left")
                    cell_end = cp.searchsorted(cid_sorted, cp.arange(ncell),
                                               side="right")
                    m = len(launchers)
                    out_t = cp.empty(m, dtype=cp.int64)
                    out_tau = cp.empty(m, dtype=cp.float64)
                    block = 128
                    _KERNEL(((m + block - 1) // block,), (block,),
                            (wx, wy, wz, self.xg, self.cx, self.sx, self.y0,
                             self.dr, self.cz, self.sz,
                             launchers, np.int32(m), order, cell_start,
                             cell_end, settled,
                             np.float64(t), np.float64(self.box),
                             np.float64(self.zcell_box), np.float64(self.z0g),
                             np.float64(self.cell), np.int32(self.nx),
                             np.int32(self.nx), np.int32(self.nzc),
                             np.float64(KAPPA), np.float64(NU),
                             np.float64(2.0 * OMEGA0 / KAPPA),
                             np.float64(v_ship), np.float64(tau_max),
                             np.float64(self.r_max ** 2), np.int32(nearest),
                             np.uint64(seed), np.uint64(step),
                             out_t, out_tau))
                    ok = out_t >= 0
                    if bool(ok.any()):
                        tgt = out_t[ok]
                        new_t = t + out_tau[ok]
                        cupyx.scatter_min(arrival, tgt, new_t)

            if step % record_every == 0:
                hist_t.append(t)
                hist_n.append(int(settled.sum()))

        out = {"t": np.array(hist_t), "n_settled": np.array(hist_n),
               "settled": cp.asnumpy(settled).astype(bool),
               "origin_idx": origin_idx}
        if record_events:
            alive_idx = cp.asnumpy(cp.flatnonzero(settled == 1))
            bt = cp.asnumpy(birth_t)
            for i in alive_idx:
                ep_star.append(int(i))
                ep_birth.append(float(bt[i]))
                ep_death.append(np.inf)
            out["episodes"] = {"star": np.array(ep_star, dtype=np.int64),
                               "t_birth": np.array(ep_birth),
                               "t_death": np.array(ep_death)}
        return out
