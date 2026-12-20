# Chapter 6 — Scenario Sweeps (Phase 5)

**Goal:** map the parameter space with the validated engines and name the
parameters that dominate each outcome. One sweep = 34 GPU runs (~40 min on
the V100); all light-cone statistics are exact-interval post-processing.

## A. The Aurora grid: dispersion both feeds and steals

Velocity-scale s (multiplying the peculiar velocities; s = 0 is the cold
disk, pure differential shear through the identical code path) against
probe range r_max. Single origin, immortal settlements, launch attempt
every 2 Myr, 120 Myr. Settled systems at the end:

| s \\ r_max | 2 pc | 3 pc | 4.26 pc (~critical) | 6 pc |
|---|---|---|---|---|
| 0 (cold disk) | 12 | 506 | 37,388 | 291,641 |
| 0.25 | 143 | **242,601** | **3,062,944** | **3,912,747** (box full) |
| 0.5 | 1 | 7 | 3,467 | 2,495,382 |
| 1 (real disk) | 1 | 4 | 37 | 14,857 |

The surprise of the project: **settlement is non-monotonic in velocity
dispersion.** Dispersion carries fresh stars through probe range
(encounters), but at sigma >> v_ship the same motion makes targets
uncatchable - the intercept constraint of ch. 4 (phase 3) in action. The
optimum sits where sigma ~ v_ship: at s = 0.25 the in-plane dispersions
(~9 pc/Myr) match the 10 pc/Myr ships and even the deep-subcritical
r = 3 pc field explodes to 242k systems, while the real disk (s = 1,
sigma ~ 36 pc/Myr) throttles the SAME field to 4. The cold disk settles
everything slowly but surely: shear-fed encounters arrive at walking pace
and every one of them is catchable.

So the phase-3 statement gets its final, sharper form: stellar motion
unlocks percolation-locked fields, and the controlling parameter is the
RATIO sigma / v_ship, not motion per se. For slow ships, a dynamically
cold galaxy is friendlier than a hot one.

## B. The silence map and the ghost law

Spawn-driven runs (a birth per ~2 Myr), lifetime L x broadcast duty cycle
delta (3 kyr bursts), 3 seeds, exact intervals. P(Earth silent | box
inhabited), seed means:

| L \\ delta | 3e-4 | 3e-3 | 3e-2 |
|---|---|---|---|
| 1 Myr | 1.000 | 0.996 | 0.963 |
| 5 Myr | 0.999 | 0.991 | 0.915 |
| 25 Myr | 0.988 | 0.890 | 0.434 |

Duty cycle dominates (three decades of delta sweep silence from 100% to
43%); lifetime enters only through the standing population N_alive =
L / spawn_interval (the linear law 1 - P = delta * N_alive from ch. 5
holds across the whole map). Distance appears nowhere - at the real c it
cannot.

The ghost-share law, confirmed across two decades of lifetime in the
continuous-broadcast mode:

| L | measured ghost share | ⟨d⟩/c/L ≈ 1.3 kyr / L |
|---|---|---|
| 1 Myr | 1.49e-3 | 1.30e-3 |
| 5 Myr | 2.86e-4 | 2.60e-4 |
| 25 Myr | 5.72e-5 | 5.20e-5 |

A ~10% systematic from the box's true mean source distance - first
principles, not a fit.

## C. Three named scenarios (scenarios/*.yaml, 3 seeds each)

| Scenario | Inhabited fraction | Peak settled | P(silent at delta = 3e-3) |
|---|---|---|---|
| rare_earth (birth per 20 Myr) | 0.20 | 2-3 | 0.996 |
| silent_galaxy (per 2 Myr, L = 5) | 0.94 | 8-11 | 0.991 |
| living_galaxy (per 1 Myr, L = 25, r = 6) | 1.00 | ~128,000 | **0.225** (0.04-0.06 at delta = 3e-2) |

The three corners of the answer to "why is it quiet": a galaxy can be
quiet because it is EMPTY (rare_earth, silent whenever you look and
usually nobody home), quiet because broadcasts are BRIEF (silent_galaxy,
inhabited 94% of the time yet silent 99% of it), or it can stop being
quiet altogether - a living galaxy with a hundred thousand settled
systems cannot hide even at a 0.3% duty cycle. Observing sustained
silence is evidence against the living-galaxy corner, and says almost
nothing to separate the other two.

![Sweep](../figures/fig_sweep.png)

## Dominant parameters (the phase-4-of-exo-life style ranking)

1. **Settlement:** sigma / v_ship (non-monotonic, orders of magnitude),
   then r_max vs the percolation threshold, then launch rate.
2. **Silence:** broadcast duty cycle (orders of magnitude), then
   N_alive = L / spawn_interval, then nothing - distance and ghost
   physics are sub-permille at box scale.

## Scope notes

- Lifetimes are exponential throughout v1; log-uniform / heavy-tailed
  distributions are deferred (they reshape the N_alive distribution, not
  the mechanisms above).
- Launcher-relative delta-v (Hill-Lambert) remains in the backlog; under
  it the s = 1 column would soften, since co-moving targets become cheap.
- living_galaxy post-processing (~14 min/seed) is CPU-bound in Python
  burst generation over ~600k episodes; vectorizing it is a known
  optimization if the sweep grid ever grows.

## Definition of done

- [x] Three named scenarios swept (3 seeds each), YAML-defined
- [x] Dominant parameters identified: sigma/v_ship for settlement, duty
      cycle for silence
- [x] Report + wiki book + public repo (final report, this chapter,
      README)
