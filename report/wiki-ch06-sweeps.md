# Chapter 6 — Scenario Sweeps (Phase 5)

**Goal:** map the parameter space with the validated engines and name the
parameters that dominate each outcome.

> **History note.** The first version of this chapter (v1.0 sweep) carried
> a review-confirmed confound: scaling all velocity components coherently
> broke vertical equilibrium (one shared nu made the disk breathe, thickness
> ~4x at s = 0.25, near-collapse at s = 0), and the Aurora grid ran on a
> single seed. The grid below is the v1.1 rerun: phase-mixed initial
> conditions (every star resampled at a random phase of its own orbit,
> amplitudes preserved — ensemble thickness, density and neighbor degree
> measured stationary to <1% over 120 Myr), the scale axis applied to the
> IN-PLANE velocities only (identical vertical structure across rows), ten
> dynamics seeds per cell with random origin stars, and the phase-mixing
> seed separated from the dynamics seeds. The silence results (B, C) were
> not affected by the confound and are unchanged.

## A. The Aurora grid v2: the sigma/v_ship resonance, now clean

Settled systems after 120 Myr, median over 10 seeds [5-95% range]. Rows
s = 0..1 share identical vertical structure (z_rms = 250 pc, mean degree
at 3 pc = 0.55); the cold row (all peculiar velocities zero, pure
differential shear) is its own thinner equilibrium (z_rms = 161 pc, degree
1.04) and is not directly comparable to them on density.

| row \ r_max | 2 pc | 3 pc | 4.26 pc | 6 pc |
|---|---|---|---|---|
| cold (own equilibrium) | 28 [1..430] | 1,475 [625..13,876] | 37,795 [18k..117k] | 219,264 [127k..351k] |
| s_xy = 0 (W full) | 5 | 91 [9..829] | 3,347 [657..17,574] | 56,833 [23k..161k] |
| s_xy = 0.25 | 2 | **194** [10..994] | **433,489** [16k..1.14M] | **3,155,369** [2.53M..3.44M] |
| s_xy = 0.5 | 1 | 8 | 585 [82..19,753] | 1,677,465 |
| s_xy = 1 (real disk) | 1 | 1 | 6 [1..29] | 2,449 [430..13,080] |

**The non-monotonicity survived the clean experiment.** At identical
geometry, settlement peaks at s_xy = 0.25 — where the in-plane dispersions
(~9 and 6 pc/Myr) match the 10 pc/Myr ships — by two orders of magnitude
over both the shear-only and the real-disk ends at r >= 4.26 pc. The
mechanism stands as stated: dispersion feeds encounters but steals targets,
and sigma_xy / v_ship is the dominant parameter of settlement. The real
disk (s = 1) is the hardest regime for slow ships: locked below the
percolation range and ~1,300x below the optimum even at r = 6.

The cold disk remains remarkably settlement-friendly — pure shear plus its
naturally thinner, denser equilibrium settle every range, reaching takeoff
in 30% of seeds even at r = 2 pc — with the explicit caveat that its
strength mixes full catchability with doubled local density, both physical
properties of a dynamically cold population. (A note from the rerun:
a vertically "frozen" cold disk is not a physical control — a star at
height z with zero velocity must fall and oscillate; the phase-mixed cold
state is the honest one.)

Spread matters: cells that v1.0 reported as single numbers (e.g. 14,857 at
s = 1, r = 6) are wide distributions (median 2,449, 5-95% range
430..13,080) dominated by origin placement and early launch luck.

## B. The silence map and the ghost law

Spawn-driven runs (a birth per ~2 Myr), lifetime L x broadcast duty cycle
delta (3 kyr bursts), 3 seeds, exact intervals. P(Earth silent | box
inhabited), seed means:

| L \ delta | 3e-4 | 3e-3 | 3e-2 |
|---|---|---|---|
| 1 Myr | 1.000 | 0.996 | 0.963 |
| 5 Myr | 0.999 | 0.991 | 0.915 |
| 25 Myr | 0.988 | 0.890 | 0.434 |

Duty cycle dominates; lifetime enters through the standing population. The
linear law 1 - P = delta * N_alive holds where delta * N << 1 and visibly
fails once colonization pushes N(t) beyond L/spawn_interval; the honest
closed form is P(silent | inhabited) = E_t[exp(-delta * N(t)) | N(t) > 0]
on the actual settled-count history — validated against exact interval
measurements in the v1.1 addendum below. Distance appears nowhere — at
the real c it cannot.

The ghost-share law, confirmed across two decades of lifetime
(continuous-broadcast mode): measured 1.49e-3 / 2.86e-4 / 5.72e-5 at
L = 1 / 5 / 25 Myr against the first-principles ⟨d⟩/c/L = 1.3 kyr / L
(1.30e-3 / 2.60e-4 / 5.20e-5) — a ~10% systematic from the box's true
mean source distance, not a fit.

## C. Three named scenarios (scenarios/*.yaml, 3 seeds each)

| Scenario | Inhabited fraction | Peak settled | P(silent at delta = 3e-3) |
|---|---|---|---|
| rare_earth (birth per 20 Myr) | 0.20 | 2-3 | 0.996 |
| silent_galaxy (per 2 Myr, L = 5) | 0.94 | 8-11 | 0.991 |
| living_galaxy (per 1 Myr, L = 25, r = 6) | 1.00 | ~128,000 | 0.225 (0.46 at 3e-4, 0.05 at 3e-2) |

Three ways a sky can be quiet: EMPTY (rare_earth — usually nobody home),
BRIEF (silent_galaxy — inhabited 94% of the time, silent 99% of it), or
not really quiet at all — living_galaxy is heard in ~78% of epochs at a
0.3% duty cycle, yet still silent 46% of the time at 0.03%. Loudness is
gradual, and geometric audibility is not instrument detectability.
Sustained observed silence weighs against the living-galaxy corner (how
strongly depends on duty cycle) and is nearly powerless to separate the
other two.

![Sweep](../figures/fig_sweep.png)

## Dominant parameters

1. **Settlement:** sigma_xy / v_ship (non-monotonic, two orders of
   magnitude at fixed geometry, optimum at sigma ~ v_ship), then r_max vs
   the percolation threshold, then launch rate; origin placement sets the
   factor-of-30 within-cell spread.
2. **Silence:** broadcast duty cycle (orders of magnitude), then
   N_alive; distance and ghost physics are sub-permille at box scale.

## Scope notes

- Lifetimes are exponential throughout v1; distributions deferred.
- Launcher-relative delta-v (Hill-Lambert) remains in the backlog; under
  it the s = 1 column would soften, since co-moving targets become cheap.

## v1.1 validation addendum (post-review numerics)

Four review items affecting the validity of the numbers above were closed
after v1.0; none changed a published conclusion, one tightened the
engine.

**Intercept-grid audit (review P1-03).** An independent oracle
(`tests/intercept_audit.py`: torus KD-tree neighbor pairs on a 20k-star
field at random epochs, 1920-point reference grid + bisection) found the
production 24-point coarse grid missed **4.62%** of feasible intercepts
(27/585; zero spurious; agreeing roots exact to |dtau| ~ 3e-13). Both
engines shared the identical scan, so CPU/GPU parity was blind to it —
exactly the class of error the parity contract cannot catch. Grid-density
sweep: 24 / 48 / 96 / 192 points -> 4.62 / 1.71 / 0.17 / 0.00% missed.
Production raised to **96 points in both engines**; exact G1 parity
re-verified after the change (set diff = 0, final n 1785 -> 1900
consistently on both). Effect on results: +7% intercepts, +17% settlement
on the small test field — a conservative bias in the published medians,
well inside the Aurora-grid seed quantiles (factor 5–70), so no regrid.
Cost: moving-engine throughput 3.2e8 -> 1.9e8 star-steps/s.

**Moving-field dt study (review P1-04).** silent_galaxy config, 5 seeds
x dt in {0.1, 0.05, 0.025} Myr (`src/v11_dt_study.py`): episodes, mean
settled count, inhabited fraction and P(silent | delta = 3e-3) all agree
across dt within ensemble noise (|z| < 3 on every metric; P_sil =
0.991 +/- 0.002 at every dt). The production step dt = 0.1 stands.

**Nonlinear silence law (review P0-03).** For Poisson bursts the audible
count at an instant is Poisson with mean delta * N(t), so

    P(silent | inhabited) = E_t[ exp(-delta * N(t)) | N(t) > 0 ]

evaluated on each run's actual settled-count history — no stationarity
assumption. Measured (exact interval machinery) vs model, seed means
(`src/v11_silence_model.py`, 3 seeds, L x delta grid):

| L | delta | measured | exp model | linear |
|---|---|---|---|---|
| 5 Myr  | 3e-3 | 0.991 | 0.991 | 0.991 |
| 5 Myr  | 3e-2 | 0.916 | 0.917 | 0.912 |
| 25 Myr | 3e-3 | 0.848 | 0.848 | 0.826 |
| 25 Myr | 1e-2 | 0.617 | 0.616 | 0.420 |
| 25 Myr | 3e-2 | 0.339 | 0.340 | **0.000** |

The exponential form tracks measurement to ~0.002 across four decades of
duty cycle and both lifetimes; the linear law collapses exactly where
delta * N ~ 1. Silence now has a closed form, not a caveat.

![Silence model](../figures/fig_silence_model.png)

**Observer semantics (review P1-07).** The observer's own star is now
excluded from the episode log (`exclude_observer=True`), making the
passive-Earth convention exact; at box population ~170 episodes the
correction is sub-percent.

**HPC note.** Burst generation vectorized
(`lightcones.poisson_bursts`, numpy repeat pattern) — the ~14 min/seed
CPU bottleneck in living_galaxy post-processing is gone (now seconds at
~120M bursts).

## Definition of done

- [x] Three named scenarios swept (3 seeds each), YAML-defined
- [x] Dominant parameters identified, now on phase-mixed, multi-seed
      ground: sigma_xy/v_ship for settlement, duty cycle for silence
- [x] v1.1 numerics closed: intercept grid audited and fixed, dt
      convergence shown, silence law in closed form, observer excluded
- [x] Report + wiki book + public repo
