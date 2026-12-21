# fermi-engine — Final Report (v1.0)

GPU simulation of civilization settlement and signal propagation across a
realistic Milky Way star field. Follow-up to
[exo-life](https://github.com/maltsev-andrey/exo-life): where exo-life
measured how many habitable planets the galaxy holds, fermi-engine treats
the Fermi paradox as a space-time problem — civilizations appearing,
spreading at finite ship speed, dying, and broadcasting across a moving
star field. December 2026, Tesla V100, public data only.

**Genre statement:** scenario exploration grounded in real astronomy, not a
measurement. Every output is conditional on a named scenario; the project
maps the parameter space and never claims anything about real
civilizations.

## 1. What was built

| Layer | Content | Validation |
|---|---|---|
| Star field (ch. 1) | 4,115,685 GK dwarfs in a 1 kpc periodic box at true local density: 31,364 real Gaia DR3 stars within 100 pc + a synthetic layer calibrated to them, velocities resampled from measured UVW | density/NN/dispersion/seam validation json; external review fixed the astropy->sheet frame conversion (x/U mirror + LSR shift) |
| CPU settlement oracle (ch. 2) | neighbor-graph settlement with launches, deaths, recovery | 4 analytic checks; dt-convergence; hop-time front law v = eta·⟨d⟩/(⟨d⟩/v + beta·L), residuals < 5% |
| GPU engine (ch. 3) | CuPy + CUDA spatial-hash kernel | bit-exact vs the oracle in deterministic mode; 1.43e9 star-steps/s (static), ~140x CPU |
| Stellar motion (ch. 4) | closed-form epicyclic propagator (Hill sheet + vertical harmonic), probe launches as intercept problems | vs RK4 to 3e-14; exact GPU parity WITH motion (set diff 0); 3.2e8 star-steps/s moving |
| Light cones (ch. 5) | event logs, Poisson spawning, exact audibility intervals at the observer | classifier vs intervals pointwise (4,000 probes, 0 mismatches); dimension check L0 after a review-caught P0 (c was 1000x too small; results retracted and recomputed) |
| Sweeps (ch. 6) | parameter sweeps + three named YAML scenarios | 3 seeds in the silence map and scenarios; the Aurora grid redone in v1.1 with phase-mixed initial conditions, 10 seeds per cell and random origins |

Working method: every GPU result is held to a CPU oracle (exact parity in
deterministic modes, statistical parity otherwise), every phase ends with
analytic cross-checks, and two external review rounds produced three real
fixes (density calibration, coordinate frame, speed of light) — each
acknowledged in the chapters where it happened.

## 2. Headline findings (all scenario-conditional)

**F1. The Aurora effect is real and shear alone is enough to unlock a
percolation-locked galaxy.** A static field with probe range below the
continuum-percolation threshold (r_max = 3 pc at our density) never grows
past its origin. The same field with disk kinematics settles exponentially
(1 vs 25,256 systems in 200 Myr). The cold disk (its own thinner equilibrium — a vertically frozen disk is
not physical) settles every range through shear alone: median 1,475
systems at r = 3 pc over 10 seeds, takeoff in 30% of seeds even at 2 pc;
its strength mixes full catchability with the doubled density of a
dynamically cold population, both physical. The s = 1 headline (1 vs
25,256) is unaffected by the rerun.

**F2 (confirmed by the v1.1 rerun: phase-mixed initial conditions,
in-plane-only scaling at identical vertical structure, 10 seeds per cell).
Settlement is non-monotonic in velocity dispersion; sigma_xy/v_ship is the
dominant parameter.** Dispersion feeds encounters but steals targets: at
r = 4.26 pc the medians run 3,347 -> 433,489 -> 585 -> 6 across
s_xy = 0 / 0.25 / 0.5 / 1 — a two-orders-of-magnitude peak where the
in-plane dispersions match the 10 pc/Myr ships. The real disk is the
hardest regime for slow ships. Dispersion feeds encounters but steals targets —
at sigma >> v_ship most passing stars are uncatchable (only ~3% of
in-range candidates are interceptable by 10 pc/Myr ships in the real
disk). The optimum sits at sigma ~ v_ship, where a deep-subcritical field
explodes from 4 settled systems (real disk) to 242,601 (s = 0.25). For
slow ships, a dynamically cold galaxy is friendlier than a hot one
(ch. 6).

**F3. At the real speed of light, existence and audibility coincide
locally — silence is a duty-cycle statement.** Light crosses the box in
~3,262 years against Myr lifetimes: with continuous broadcasting,
P(Earth silent while the box is inhabited) = 5e-5 and only ~0.03% of
detection time comes from dead sources (the measured ghost share follows
⟨d⟩/c/L across two decades of lifetime to ~10%). With brief radio-loud
phases (3 kyr bursts), the same inhabited galaxy is silent 43-100% of the
time depending on duty cycle — and distance appears nowhere (ch. 5, 6).

**F4. Three ways to explain a quiet sky, and what silence can rule out.**
rare_earth is quiet because it is empty (inhabited 20% of the time);
silent_galaxy is quiet because broadcasts are brief (inhabited 94%, silent
99%); living_galaxy (~128,000 settled systems) is heard in ~78% of epochs at a
0.3% duty cycle, yet still silent 46% of the time at 0.03% - loudness is
gradual, not absolute, and geometric audibility is not instrument
detectability. Sustained observed silence weighs against the living-galaxy corner (the
strength of that evidence depends on duty cycle) and is nearly powerless
to separate the other two (ch. 6).

## 3. Honest limitations

- A 1 kpc periodic box is a local patch: filling the torus says nothing
  about the real Galaxy's global geometry; spiral arms, radial structure
  and kpc-scale light travel are out of scope (a full-galaxy follow-up is
  the natural v2).
- v_ship is cruise speed in the box frame; the home star's momentum is not
  inherited (conservative). The Hill-Lambert launcher-relative mode would
  soften F2's hot-disk penalty and stays in the backlog.
- One shared epicyclic frequency (local sheet): ensemble dispersions
  oscillate ±8% forever; secular invariants are period-averaged.
- Civilization parameters (birth rate, lifetime, duty cycle) have no
  empirical constraint — the same epistemic status as f_l in exo-life,
  inherited deliberately.
- Lifetimes are exponential; detectability is binary (no EIRP/sensitivity
  physics — v2 backlog).

## 3a. v1.1 numerics validation (post-review)

Closed after v1.0 without changing any conclusion above (full detail in
ch. 6, "v1.1 validation addendum"):

- **Intercept grid audited against an independent oracle:** the shared
  24-point scan missed 4.62% of feasible intercepts — invisible to
  CPU/GPU parity by construction; raised to 96 points in both engines
  (0.17% residual), exact parity re-verified, published medians carry a
  small conservative bias well inside seed quantiles.
- **dt convergence on the moving field:** 5 seeds x dt {0.1, 0.05,
  0.025}, all ensemble metrics within noise; dt = 0.1 stands.
- **Silence in closed form:** P(silent | inhabited) =
  E_t[exp(-delta N(t))] on the actual settled-count history matches exact
  interval measurements to ~0.002 over four decades of duty cycle; the
  linear law fails exactly where delta N ~ 1 (0.339 measured vs 0.000
  linear at L = 25, delta = 0.03). F3's duty-cycle conclusion is
  unchanged and now carries a formula.
- **Observer's own star excluded** from episode logs (exact passive-Earth
  semantics); burst post-processing vectorized (minutes -> seconds).

## 4. Reproducibility

Public data (Gaia DR3 TAP), public repo
`github.com/maltsev-andrey/fermi-engine`, deterministic seeds, every
figure regenerable from committed scripts; cross-host runs (conda RHEL
CPU host vs V100 venv host) reproduced every reference number digit for
digit at each phase gate. Chapters 0-6 in `report/`, scenario definitions
in `scenarios/`, run artifacts in `data/`.
