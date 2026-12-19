# Chapter 3 — GPU Engine (Phase 2)

**Goal:** the same settlement model at millions of stars — CuPy pipeline with a
custom CUDA kernel for the one hot spot, verified against the CPU oracle.

## Design

- **Spatial hash** replaces the CPU's prebuilt Python neighbor lists: uniform
  grid with cell size = r_max, stars sorted by cell id once (static field in
  this phase), cell ranges via searchsorted. A neighbor query scans 27 cells.
- **Target-selection kernel** (`cp.RawKernel`, CUDA C): one thread per launching
  star; scans the 27 cells, reservoir-samples a uniform unsettled candidate
  (stochastic mode) or takes the nearest with an index tie-break (deterministic
  mode). The in-kernel RNG is a counter-based xorshift seeded by
  (seed, step, star index) — results do not depend on thread scheduling, so GPU
  runs are reproducible.
- **Arrival collisions** via `cupyx.scatter_min` — the same min() semantics as
  the CPU engine when several probes race for one star.
- Everything else (deaths, arrivals, launch masks) is vectorized CuPy.

## Parity definition (refined from the plan's "bit-compatible")

NumPy (PCG64) and CuPy (Philox) RNG streams differ by design, so bitwise
equality of stochastic trajectories across backends is impossible in principle.
Parity is therefore proven on three axes:

1. **Exact** — deterministic mode (nearest target, launch every step, immortal):
   zero randomness in the dynamics, histories must match bit for bit.
2. **Statistical** — stochastic mode: seed ensembles of t50 must agree within
   3 combined standard errors.
3. **Reproducible** — same seed on the GPU gives the identical run.

## Results (2026-12-19, Tesla V100 16GB, srv-tesla-bme)

| Test | Result |
|---|---|
| T1 exact parity, deterministic mode (N=2000) | PASS — histories equal, settled-set diff 0 stars (1994/1994) |
| T2 statistical parity, t50 ensembles (5+5 seeds) | PASS — CPU 9.84±0.34 vs GPU 9.44±0.47 Myr, z = 1.38 |
| T3 GPU determinism (same seed twice) | PASS |
| T4 performance, full field | 4,115,685 stars x 200 steps in 0.6 s |

**Performance: 1.43e9 star-steps/s** (347.7 steps/s at 4.1M stars) against the
CPU reference's ~1e7 star-steps/s — a **~140x speedup**, comfortably past the
100x definition-of-done threshold. The anticipated FMA-contraction tie-break
risk in T1 did not materialize; the index tie-break in the kernel plus fp32
positions on both sides were sufficient.

## What phase 3 inherits

- The grid is built once because stars are static here; stellar motion (phase 3)
  makes the periodic grid rebuild the new hot spot.
- The engine API mirrors `settle_cpu.run_settlement`, so every scenario runs on
  either backend — the oracle stays in the loop for all future changes.

## Definition of done

- [x] Exact parity with the CPU oracle in the deterministic mode
- [x] Statistical parity in the stochastic mode; GPU runs seed-reproducible
- [x] >= 100x speedup at >= 1e6 stars (measured ~140x at 4.1M)
