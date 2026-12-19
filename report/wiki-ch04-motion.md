# Chapter 4 — Stellar Motion and the Aurora Effect (Phase 3)

**Goal:** add realistic stellar kinematics to the engines and reproduce the
qualitative claim of Carroll-Nellenback et al. 2019: stellar motion alone can
settle a galaxy that is unreachable standing still.

## Motion model: closed-form epicycles

Local shearing-sheet (Hill) approximation around the LSR, plus harmonic
vertical oscillation:

- Oort constants A = 15.3, B = -11.9 km/s/kpc (Bovy 2017) -> epicyclic
  frequency kappa = 36 km/s/kpc, period ~167 Myr;
- vertical: nu^2 = 4*pi*G*rho0 with rho0 = 0.10 Msun/pc^3 -> period ~84 Myr.

The equations have a closed-form solution: per-star orbit constants are
computed once from (x0, v0), and the position at ANY time is a single
vectorized sin/cos expression (`src/motion.py`). Consequences: zero
integration error on any horizon, no per-step state, O(1) evaluation from t —
ideal for the GPU. Differential rotation is emergent (guiding centers drift
at -2*A*x_g), not imposed.

Validation (`tests/motion_checks.py`, identical on both hosts):

| Check | Result |
|---|---|
| M1 closed form vs brute-force RK4, 500 Myr | max relative error 3.0e-14 |
| M2 shear limit (zero peculiar velocity) | exact: x fixed, y drifts at -2*A*x0 |
| M3 secular invariance, period-averaged, 2 vs 4 Gyr | sigma_pec and z_rms identical to 3 digits |
| M4 wrapped box uniformity at 1 Gyr | chi2 = 99 on 99 dof |

Two documented properties, not bugs: (1) all stars share one kappa, so
ensemble dispersions oscillate forever in a ±8% band with the epicyclic
period — there is no cross-star phase mixing in a local sheet; the secular
invariant is the period-averaged dispersion. (2) Resampled initial
velocities are not an epicyclic equilibrium; the ensemble relaxes into one
within ~0.5 Gyr (in-plane sigma (36, 26) -> (37, 25) pc/Myr period-averaged).

## Launches become intercepts

In the Aurora regime ships are slower than stars (v_ship = 10 pc/Myr vs
pair dispersions of ~50-70 pc/Myr), so "fly to the star" must be solved as an
intercept: flight time tau is the root of

    | r_target(t + tau) - r_launcher(t) | = v_ship * tau

with both trajectories closed-form. The probe's range limit applies to the
actual flight path (v*tau <= r_max, so tau_max = r_max/v_ship); a target
receding faster than the ship can catch has no root and is unreachable.
Measured consequence: only ~3% of candidates currently inside r_max are
interceptable at any instant (70/2277 in the V2 check) — settlement is
encounter-driven, which is exactly the Aurora-regime physics.

**Probe velocity frame (documented convention):** v_ship is the probe's
cruise speed in the local rest frame of the box (the LSR frame), and the
momentum of the home star is NOT inherited at launch. This is the
conservative convention - a probe cannot ride its star's ~30-50 pc/Myr
orbital motion - so settlement rates here are a lower bound, and the Aurora
conclusion only strengthens under the alternative. The physically richer
convention (a delta-v budget relative to the launcher; in Hill dynamics the
required launch velocity for a given flight time is a closed-form linear
boundary-value problem, a "Hill-Lambert" solve) is noted as a phase-5
scenario axis in the plan.

A subtlety worth recording: **no configuration of a rotating disk is
static** — zero peculiar velocity still means shear flow, with pairs
separating at -2*A*dx. The engine-mechanics reduction test therefore injects
an explicitly frozen field (V1: bit-exact match with the static engine),
while the motion physics is validated separately (M1-M4, V2).

## Engines

CPU oracle (`src/settle_moving.py`): cKDTree rebuilt per step with periodic
boundaries (torus in the plane; z physical in production, periodic in the
cubic test topology), vectorized 24-point-grid + 36-bisection intercept
solver, RNG consumption mirrored from the static engine.

GPU engine (`src/settle_gpu_moving.py`): orbit constants copied bit-for-bit
to device, spatial hash rebuilt every step (cell layout tied to the periodic
box, 27-cell scan with modular wrap), the intercept solved inside a CUDA
kernel in **double precision** so the deterministic mode stays comparable
with the float64 CPU reference. Arrival collisions via scatter_min.

Parity (`tests/gpu_moving_checks.py`, Tesla V100, 2026-12-19):

| Test | Result |
|---|---|
| G1 exact parity, deterministic mode WITH motion | PASS — histories equal, set diff 0 (1785/1785) |
| G2 statistical parity, t50 ensembles | PASS — CPU 23.88±0.24 vs GPU 23.74±1.56 Myr, z = 0.18 |
| G3 GPU determinism | PASS |
| G4 performance, full field (4.12M stars) | 3.20e8 star-steps/s (static engine: 1.43e9) |

The ~4.5x cost over the static engine buys the per-step grid rebuild and the
in-kernel trig-heavy intercepts; profiling headroom (Verlet-skin rebuilds,
fp32 fast path) is noted for later, not needed for phase 5 sweeps. Motion is
not just unlocked but accelerating: in the G4 scenario (r_max = 10 pc,
supercritical even when static) the moving field reaches 22,585 settled
systems where the static benchmark reached 3,396.

## The Aurora experiment

`src/aurora_experiment.py`, production star field (4,115,685 stars),
r_max = 3 pc — below the static percolation threshold (mean degree ~0.96 vs
the ~2.74 continuum-percolation critical value, reached near 4.3 pc).
v_ship = 10 pc/Myr, launch attempt every 0.5 Myr, immortal settlements,
200 Myr, seed 42.

| Run | Settled after 200 Myr |
|---|---|
| Static field (motionless baseline) | **1** (the origin has no neighbor within 3 pc) |
| Moving field (epicyclic kinematics) | **25,256**, exponential growth, late e-fold ~14 Myr, no saturation in sight |

![Aurora experiment](../figures/fig_aurora.png)

*Left: the same galaxy, the same probes — the only difference is that stars
move. Right: settled systems at t = 200 Myr are spread nearly uniformly over
the box, not clustered around the origin: epicyclic amplitudes are
~sigma_U/kappa ~ 950 pc, larger than the box, so in one epicyclic period
migration disperses settled systems across the torus. Settlement in the
Aurora regime is not a front — it is diffusion of riders on stars.*

Both halves of the Carroll-Nellenback picture are reproduced: motion unlocks
a subcritical galaxy, and the settled population is spread by stellar
migration rather than by an expanding front.

**The frame matters quantitatively.** Before the coordinate-convention fix
(ch. 1 post-review), heliocentric velocities gave the whole field a bulk
drift of ~18 pc/Myr relative to the box frame that v_ship is anchored to -
a headwind faster than the ships. The same experiment then yielded 2,912
settled systems; in the LSR frame it yields 25,256. With box-frame probes,
the choice of rest frame is physics, not bookkeeping - one more reason the
launcher-relative delta-v mode (phase 5) is worth having.

**Control conditions.** The static baseline ran in the non-periodic static
engine while the moving run used the periodic box. At this scenario the two
static topologies are exactly equivalent: the origin sits at the box center,
497 pc from the nearest boundary, and its settled component is {origin}
alone, so the nearest periodic image of anything reachable is ~990 pc away -
periodicity cannot add a neighbor within r_max = 3 pc. For phase-5 sweeps
the baseline moves into the SAME moving engine via a velocity-scale axis
s in [0, 1] on the peculiar velocities (s = 0 is the cold disk: pure
differential shear, identical topology, identical code path), which also
separates how much of the Aurora effect shear alone provides.

**Scope caveat.** Filling the periodic 1 kpc box is a statement about a
local patch of the disk, not a demonstration that the real Galaxy fills:
radial structure, spiral arms and the global geometry are outside this
model. The genre statement applies - scenario exploration, not measurement.

## Definition of done

- [x] Epicyclic drift + per-step grid rebuild in both engines
- [x] Qualitative Aurora reproduction: motion-driven filling with
      short-range probes (static 1 vs moving 2,912 at subcritical r_max)
- [x] GPU parity contract extended to the moving engine (exact in
      deterministic mode, statistical in stochastic mode, seed-reproducible)
