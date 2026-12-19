# Chapter 2 — CPU Reference Engine (Phase 1)

**Goal:** a deliberately simple, deterministic NumPy implementation of the
settlement model — the correctness oracle every GPU kernel of phase 2 must match.

## Model

Fixed time step (units pc, Myr). Per step:

1. **Deaths**: a settlement dies after an exponential lifetime (mean `lifetime`);
   the system becomes settleable again after `recover`.
2. **Arrivals**: a probe launched at t toward a star at distance d settles it at
   t + d / v_ship, unless the target is settled or in recovery.
3. **Launches**: each settled star launches with probability dt / launch_interval,
   toward a uniformly chosen unsettled neighbor within r_max (neighbor lists
   prebuilt with a k-d tree).

`run_settlement()` is pure given its seed: same field + same seed = identical
history, cross-host (verified: workstation and cluster runs agree to the last
settled star).

## Correctness checks (tests/run_checks.py)

| # | Check | Result |
|---|---|---|
| 1 | Immortal, eager settlement fills the entire reachable graph component | PASS (10,000/10,000) |
| 2 | Front speed never exceeds ship speed | PASS (4.57 vs 10.0 pc/Myr) |
| 3 | Sparse launches + short lifetimes drive extinction | PASS (0 settled) |
| 4 | Determinism: same seed, same history | PASS |

## Closure validation (tests/phase1_validation.py)

**A — dt-convergence.** Time to 50% settlement at dt = 0.2 / 0.1 / 0.05 Myr,
5 seeds each: 14.72 / 14.84 / 14.65 Myr, relative shifts 0.8% and 1.3% — well
inside the 5% tolerance. No hidden time-step bias; dt = 0.1 Myr is the working
default.

**B — analytic front-speed model.** Measured front speed vs launch interval L
over a 20x range (0.2 to 4 Myr) follows the hop-time law

```latex
v_{front} = \eta \cdot \frac{\langle d \rangle}{\langle d \rangle / v_{ship} + \beta L}
```

with mean hop length ⟨d⟩ = 3/4 r_max, fitted η = 0.74, β = 0.92, maximum
relative residual 4.4%. Both parameters are physically interpretable: η is the
geometric efficiency of random-direction hops; β ≈ 1 says a frontier system
waits essentially one full launch interval before its expansion-relevant launch.

Figure: `figures/fig_phase1_validation.png`. Numbers:
`data/phase1_validation.json`.

## Scope notes

- The engine optimizes for clarity, not speed (~10k stars, seconds). The 4.18M-star
  field is phase 2's job; the prebuilt Python neighbor lists are exactly what the
  GPU spatial hash replaces.
- Target selection is uniform among unsettled neighbors; distance-weighted or
  nearest-first strategies are scenario options for later phases.

## Definition of done

- [x] Filling behavior matches the analytic hop-time estimate (residuals < 5%)
- [x] dt-convergence protocol defined and passing (< 5% between levels)
- [x] Unit checks 1-4 passing; deterministic and cross-host reproducible
