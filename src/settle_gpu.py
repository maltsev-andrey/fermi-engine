#!/usr/bin/env python3
"""fermi-engine phase 2: GPU settlement engine (CuPy + spatial hash).

Same model as settle_cpu.run_settlement, built for millions of stars:
  - neighbor search via a uniform spatial hash (cell size = r_max, 27-cell
    scan) in a custom CUDA kernel - the one genuinely hot spot;
  - everything else (deaths, arrivals, launch masks) is vectorized CuPy;
  - arrival-time collisions resolved with cupyx scatter_min, matching the
    CPU engine's min() semantics.

Determinism: given (field, seed) the GPU run is reproducible run-to-run.
Target RNG inside the kernel is a counter-based xorshift seeded by
(seed, step, star index), so it does not depend on thread scheduling.

Exact CPU parity holds in the deterministic mode (target_mode="nearest",
launch every step, infinite lifetime): no randomness enters the dynamics.
Stochastic runs are compared to the CPU oracle statistically (see
tests/gpu_parity.py) - NumPy and CuPy RNG streams differ by design.
"""

import cupy as cp
import cupyx
import numpy as np

_PICK = cp.RawKernel(r"""
extern "C" __global__
void pick_targets(const float* __restrict__ px,
                  const float* __restrict__ py,
                  const float* __restrict__ pz,
                  const long long* __restrict__ launchers, const int n_launch,
                  const int* __restrict__ order,
                  const long long* __restrict__ cell_start,
                  const long long* __restrict__ cell_end,
                  const unsigned char* __restrict__ settled,
                  const float ox, const float oy, const float oz,
                  const float cell, const int nx, const int ny, const int nz,
                  const float r2max, const int nearest_mode,
                  const unsigned long long seed, const unsigned long long step,
                  long long* __restrict__ out_target,
                  float* __restrict__ out_dist)
{
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n_launch) return;
    long long i = launchers[t];
    float xi = px[i], yi = py[i], zi = pz[i];

    int cx = (int)((xi - ox) / cell);
    int cy = (int)((yi - oy) / cell);
    int cz = (int)((zi - oz) / cell);

    // counter-based xorshift64*: independent of scheduling
    unsigned long long s = seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)(i + 1))
                                ^ (0xBF58476D1CE4E5B9ULL * (step + 1));
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;

    long long best = -1;
    float best_d2 = 1e30f;
    unsigned int count = 0;

    for (int dz = -1; dz <= 1; ++dz) {
        int zc = cz + dz; if (zc < 0 || zc >= nz) continue;
        for (int dy = -1; dy <= 1; ++dy) {
            int yc = cy + dy; if (yc < 0 || yc >= ny) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int xc = cx + dx; if (xc < 0 || xc >= nx) continue;
                long long c = (long long)xc + (long long)nx *
                              ((long long)yc + (long long)ny * (long long)zc);
                for (long long k = cell_start[c]; k < cell_end[c]; ++k) {
                    long long j = order[k];
                    if (j == i || settled[j]) continue;
                    float ddx = px[j] - xi, ddy = py[j] - yi, ddz = pz[j] - zi;
                    float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (d2 > r2max) continue;
                    if (nearest_mode) {
                        if (d2 < best_d2 || (d2 == best_d2 && j < best)) {
                            best_d2 = d2; best = j;
                        }
                    } else {
                        // reservoir sampling: uniform among candidates
                        count += 1;
                        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                        unsigned long long r = s * 0x2545F4914F6CDD1DULL;
                        if ((unsigned int)(r % count) == 0u) {
                            best_d2 = d2; best = j;
                        }
                    }
                }
            }
        }
    }
    out_target[t] = best;
    out_dist[t] = best < 0 ? 0.0f : sqrtf(best_d2);
}
""", "pick_targets")


class GpuSettlement:
    def __init__(self, pos, r_max):
        """pos: (n,3) float32 host or device array; static field (phase 2)."""
        p = cp.asarray(pos, dtype=cp.float32)
        self.px, self.py, self.pz = cp.ascontiguousarray(p[:, 0]), \
            cp.ascontiguousarray(p[:, 1]), cp.ascontiguousarray(p[:, 2])
        self.n = len(p)
        self.r_max = float(r_max)
        self._build_grid()

    def _build_grid(self):
        cell = self.r_max
        self.ox = float(self.px.min()); self.oy = float(self.py.min())
        self.oz = float(self.pz.min())
        self.nx = int(cp.floor((self.px.max() - self.ox) / cell)) + 1
        self.ny = int(cp.floor((self.py.max() - self.oy) / cell)) + 1
        self.nz = int(cp.floor((self.pz.max() - self.oz) / cell)) + 1
        cx = ((self.px - self.ox) / cell).astype(cp.int64)
        cy = ((self.py - self.oy) / cell).astype(cp.int64)
        cz = ((self.pz - self.oz) / cell).astype(cp.int64)
        cid = cx + self.nx * (cy + self.ny * cz)
        self.order = cp.argsort(cid).astype(cp.int32)
        cid_sorted = cid[self.order]
        ncell = self.nx * self.ny * self.nz
        self.cell_start = cp.searchsorted(cid_sorted,
                                          cp.arange(ncell), side="left")
        self.cell_end = cp.searchsorted(cid_sorted,
                                        cp.arange(ncell), side="right")

    def run(self, *, v_ship, launch_interval, lifetime, recover, t_end, dt,
            seed=42, origin_idx=None, record_every=10, target_mode="random"):
        n = self.n
        rng = cp.random.default_rng(seed)
        settled = cp.zeros(n, dtype=cp.uint8)
        t_death = cp.full(n, cp.inf, dtype=cp.float32)
        recover_at = cp.full(n, -cp.inf, dtype=cp.float32)
        arrival = cp.full(n, cp.inf, dtype=cp.float32)

        if origin_idx is None:
            origin_idx = int(cp.argmin(self.px**2 + self.py**2 + self.pz**2))
        settled[origin_idx] = 1
        immortal = not np.isfinite(lifetime) or lifetime > 1e11
        if not immortal:
            t_death[origin_idx] = -lifetime * cp.log(1 - rng.random())

        hist_t, hist_n = [], []
        launch_p = dt / launch_interval
        steps = int(np.ceil(t_end / dt))
        nearest = 1 if target_mode == "nearest" else 0

        for step in range(steps):
            t = step * dt
            if not immortal:
                dying = (settled == 1) & (t_death <= t)
                if bool(dying.any()):
                    settled[dying] = 0
                    recover_at[dying] = t + recover

            arriving = (arrival <= t) & (settled == 0) & (recover_at <= t)
            if bool(arriving.any()):
                idx = cp.flatnonzero(arriving)
                settled[idx] = 1
                if not immortal:
                    t_death[idx] = t - lifetime * cp.log(1 - rng.random(len(idx),
                                                         dtype=cp.float32))
                arrival[idx] = cp.inf

            src = cp.flatnonzero(settled == 1).astype(cp.int64)
            if len(src):
                if launch_p >= 1.0:
                    launchers = src
                else:
                    launchers = src[rng.random(len(src), dtype=cp.float32)
                                    < launch_p]
                if len(launchers):
                    m = len(launchers)
                    out_t = cp.empty(m, dtype=cp.int64)
                    out_d = cp.empty(m, dtype=cp.float32)
                    block = 128
                    _PICK(((m + block - 1) // block,), (block,),
                          (self.px, self.py, self.pz, launchers, np.int32(m),
                           self.order, self.cell_start, self.cell_end, settled,
                           np.float32(self.ox), np.float32(self.oy),
                           np.float32(self.oz), np.float32(self.r_max),
                           np.int32(self.nx), np.int32(self.ny),
                           np.int32(self.nz),
                           np.float32(self.r_max * self.r_max),
                           np.int32(nearest), np.uint64(seed), np.uint64(step),
                           out_t, out_d))
                    ok = out_t >= 0
                    if bool(ok.any()):
                        tgt = out_t[ok]
                        new_t = (t + out_d[ok] / np.float32(v_ship)).astype(
                            cp.float32)
                        cupyx.scatter_min(arrival, tgt, new_t)

            if step % record_every == 0:
                hist_t.append(t)
                hist_n.append(int(settled.sum()))

        return {"t": np.array(hist_t), "n_settled": np.array(hist_n),
                "settled": cp.asnumpy(settled).astype(bool),
                "origin_idx": origin_idx}
