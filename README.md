# fermi-engine

**GPU simulation of civilization settlement and signal propagation across a realistic Milky Way star field — why a galaxy with life can still look silent.**

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Data](https://img.shields.io/badge/data-Gaia%20DR3-orange.svg)
![GPU](https://img.shields.io/badge/GPU-Tesla%20V100%20%2F%20CUDA-76b900.svg)
![Status](https://img.shields.io/badge/status-v1.1%20complete-blueviolet.svg)

![Star field validation](figures/fig_starfield_validation.png)

*Phase 0: the simulation substrate — 4.12M GK dwarfs at true stellar density in a 1000 x 1000 x ±500 pc box. The inner 100 pc are 31,364 real Gaia DR3 stars (orange core); the synthetic layer is calibrated to them, with velocities resampled from 15k measured UVW vectors — asymmetric drift and moving-group substructure inherited for free.*

## What this is

*Project intro and research framing: [report/wiki-ch00-intro.md](report/wiki-ch00-intro.md); each phase in the Status table links to its chapter.*

Follow-up to [exo-life](https://github.com/maltsev-andrey/exo-life): where exo-life measured how many habitable planets the galaxy holds (~3.4 billion around GK stars), fermi-engine explores the Fermi paradox as a space-time problem — civilizations appearing, spreading at finite ship speed, dying, and signaling across a moving star field.

Research questions:

1. **Aurora regime** — when does the galaxy fill despite slow, short-range probes, and when does settlement stall? Verification target: [Carroll-Nellenback et al. 2019](https://arxiv.org/abs/1902.04450).
2. **Silence** — in scenarios where civilizations exist, how often does Earth's light cone contain zero detectable signals right now?
3. **Sensitivity** — which scenario parameters dominate the outcome (variance decomposition, exo-life phase 4 style).

**Genre statement:** scenario exploration grounded in real astronomy, not a measurement. Every output is conditional on a named scenario file; the project maps the parameter space and never claims anything about real civilizations.

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | [Star field: Gaia DR3 local volume + calibrated synthetic layer](report/wiki-ch01-starfield.md) | **Done** |
| 1 | [CPU reference settlement engine, analytic validation](report/wiki-ch02-cpu-engine.md) | **Done** |
| 2 | [GPU port (CuPy + spatial hash), 1e6+ stars](report/wiki-ch03-gpu-engine.md) | **Done** |
| 3 | [Stellar motion, Aurora-regime reproduction](report/wiki-ch04-motion.md) | **Done** |
| 4 | [Light cones: Earth detectability, who-hears-whom](report/wiki-ch05-lightcones.md) | **Done** |
| 5 | [Scenario sweeps on the V100, report](report/wiki-ch06-sweeps.md) | **Done** |

**Engine:** the CPU reference (`src/settle_cpu.py`) is validated by dt-convergence and an analytic hop-time front model (v_front = eta·⟨d⟩/(⟨d⟩/v_ship + beta·L), eta = 0.74, beta = 0.92, residuals < 5%). The GPU port (`src/settle_gpu.py`, CuPy + a CUDA spatial-hash kernel) is bit-identical to the CPU oracle in deterministic mode, statistically equivalent in stochastic mode, and runs the full 4.1M-star field at **1.43e9 star-steps/s on the V100 (~140x the CPU reference)**. The moving engines (`src/settle_moving.py`, `src/settle_gpu_moving.py`) add closed-form epicyclic kinematics and solve probe launches as intercept problems; the GPU moving engine holds the same parity contract (set diff 0 vs the CPU oracle) at 1.9e8 star-steps/s. Parity is blind to errors both engines share, so v1.1 added an independent intercept oracle (`tests/intercept_audit.py`): it caught the shared 24-point intercept scan missing 4.6% of feasible windows, and the production grid is 96 points since (0.17% residual, parity re-verified).

## What the sweeps say (v1.0 bottom line)

![Sweep](figures/fig_sweep.png)

*Left (v1.1 rerun: phase-mixed initial conditions, in-plane-only scaling, 10 seeds per cell with random origins): settlement is **non-monotonic in velocity dispersion** — dispersion feeds encounters but steals targets from 10 pc/Myr ships, peaking two orders of magnitude where sigma_xy ~ v_ship (medians 3,347 → 433,489 → 585 → 6 across s_xy = 0/0.25/0.5/1 at r = 4.26 pc); the real disk is the hardest regime for slow ships, and the cold disk settles everything through shear alone. Right: P(Earth silent | box inhabited) across two decades of civilization lifetime — **duty cycle dominates, distance appears nowhere**. Three named scenarios: rare_earth is quiet because it is empty, silent_galaxy is quiet because broadcasts are brief (inhabited 94% of the time, silent 99% of it), living_galaxy (~128k settled systems) is heard in ~78% of epochs at a 0.3% duty cycle yet still silent 46% of the time at 0.03%. Full analysis: [final report](report/final-report.md), [ch. 6](report/wiki-ch06-sweeps.md).*

## The Aurora effect, reproduced

![Aurora experiment](figures/fig_aurora.png)

*The same galaxy, the same r_max = 3 pc probes — below the static percolation threshold. Motionless: 1 settled system in 200 Myr, forever. With real disk kinematics: 25,256 and growing exponentially (late e-fold ~14 Myr). Right panel: settled systems are spread by stellar migration across the whole box — settlement in this regime is not a front but diffusion of riders on stars (Carroll-Nellenback et al. 2019, reproduced qualitatively).*

## The Silent Galaxy

![Silent Galaxy](figures/fig_silent_galaxy.png)

*Phase 4, recomputed at the real speed of light after a review-caught units error (first version retracted, see [ch. 5](report/wiki-ch05-lightcones.md)). Light crosses the box in ~3,262 years against Myr lifetimes, so with continuous broadcasting existence and audibility coincide: P(Earth silent while the box is inhabited) = 5e-5, and only 0.03% of detection time comes from dead sources. With brief radio-loud phases (3 kyr bursts — humanity's radio age is ~a century) the same living galaxy goes quiet: at a broadcast duty cycle of 0.3% Earth is silent **99.1%** of the time (799 audible moments totaling 2.4 Myr out of 300 Myr, seed spread in the third digit). **Silence is a duty-cycle effect, not a distance effect.** All statistics are exact audibility intervals on closed-form trajectories, cross-checked pointwise against the cone classifier (L6: 4,000 probes, zero mismatches). v1.1 put the law in closed form: P(silent | inhabited) = E[exp(-delta N(t))] on the actual settled-count history matches the exact measurements to ~0.002 over four decades of duty cycle, where the naive linear law collapses (0.339 measured vs 0.000 linear at L = 25 Myr, delta = 3%) — [ch. 6 addendum](report/wiki-ch06-sweeps.md).*

## Known limitations (v0, phase 0)

- **Core-boundary density step ~10%** (`seam_check_density.ratio = 1.106` in
  `data/starfield_validation.json`): the real GK vertical distribution inside
  100 pc is locally flatter than the global exp(-|z|/300 pc) model, so the real
  core is slightly denser than the synthetic layer at the 100 pc boundary.
  Front-speed effect is ~3% locally (speed scales as density^1/3). Fix path if it
  ever matters: recalibrate the synthetic layer to the 80-100 pc shell.
- Smooth disk: no spiral arms, no clusters, uniform in-plane density across the box.
- GK dwarfs only — settlement targets; other stellar types are not waypoints.
- Stellar motion is the closed-form shearing-sheet approximation: one shared epicyclic frequency (ensemble dispersions oscillate ±8% with the 167 Myr period; no cross-star phase mixing), no spiral arms, no N-body.
- Civilization behavior parameters (launch rates, lifetimes) have no empirical
  constraint — same epistemic status as f_l in exo-life, labeled the same way.
- v_ship is the probe's cruise speed in the box rest frame (LSR); the home
  star's momentum is not inherited — a conservative convention, launcher-relative
  delta-v is a planned phase-5 scenario axis.
- The periodic 1 kpc box is a local patch of the disk: filling the torus is not
  a statement about the real Galaxy's global geometry.

## Data

| Source | Content | Access |
|---|---|---|
| [Gaia DR3](https://gea.esac.esa.int/archive/) | 266,536 stars within 100 pc (parallax SNR >= 10, RUWE < 1.4) | TAP async, plain urllib |
| Synthetic layer | Exponential vertical profile, midplane n_GK = 0.00846/pc³ calibrated to the Gaia layer | `src/starfield_build.py` |
| [exo-life](https://github.com/maltsev-andrey/exo-life) v1.1 | eta-Earth bracket 0.09-0.14 planets per GK star (birth-site weighting) | input artifact |

## Reproduce

```bash
conda env create -f environment.yml
conda activate fermi-engine
python src/starfield_gaia.py      # ESA TAP async pull, ~5 min
python src/starfield_build.py     # builds the box + validation json/figure
python tests/run_checks.py        # CPU engine: 4 analytic checks
python tests/phase1_validation.py # dt-convergence + hop-time front model fit
python tests/gpu_parity.py        # GPU vs CPU parity + perf (needs CUDA + cupy)
python tests/motion_checks.py     # epicyclic propagator vs RK4, invariants
python tests/moving_checks.py     # moving CPU engine: reduction, intercepts, Aurora smoke
python tests/gpu_moving_checks.py # moving GPU engine parity + perf (GPU)
python src/aurora_experiment.py   # the production Aurora experiment (GPU)
python tests/lightcone_checks.py  # light-cone classifier: analytic windows, ghosts
python src/silent_galaxy_experiment.py  # the Silent Galaxy experiment, 3 seeds (GPU)
python src/sweep.py               # phase-5 sweeps, ~40 min (GPU)
python src/sweep_figures.py       # fig_sweep + scenario summary (any host)
```

## References

- Carroll-Nellenback, Frank, Wright, Scharf 2019, AJ 158, 117 — [arXiv:1902.04450](https://arxiv.org/abs/1902.04450)
- Sandberg, Drexler, Ord 2018 — [arXiv:1806.02404](https://arxiv.org/abs/1806.02404)
- Gaia Collaboration, DR3 — [doi:10.1051/0004-6361/202243940](https://doi.org/10.1051/0004-6361/202243940)
