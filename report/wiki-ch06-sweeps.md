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
fails at L = 25, delta = 0.03 (measured 0.566 vs linear 0.375) — N(t)
grows beyond L/spawn_interval through colonization, and the honest model
is E[(1 - delta)^N(t)] on the actual N(t) (open v1.1 item). Distance
appears nowhere — at the real c it cannot.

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
- Nonlinear silence model on the actual N(t), intercept-grid miss-rate
  audit and moving-field dt study are the open v1.1 numerics items.
- living_galaxy post-processing is CPU-bound in Python burst generation
  (~14 min/seed at 600k episodes); vectorization is the known optimization.

## Definition of done

- [x] Three named scenarios swept (3 seeds each), YAML-defined
- [x] Dominant parameters identified, now on phase-mixed, multi-seed
      ground: sigma_xy/v_ship for settlement, duty cycle for silence
- [x] Report + wiki book + public repo
