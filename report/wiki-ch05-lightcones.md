# Chapter 5 — Light Cones: the Silent Galaxy (Phase 4)

**Goal:** separate three different questions the Fermi paradox mixes
together — does anyone exist, can Earth hear them, and can they hear each
other — by giving every settlement a broadcast history and querying Earth's
past light cone.

## Event log and spawning

Both moving engines gained three default-off parameters (phase-3 parity
runs are untouched, G1-G3 re-verified unchanged):

- `record_events=True` — every settlement episode is logged as
  (star, t_birth, t_death; inf while alive at t_end);
- `spawn_interval=X` — new civilizations are born on random unsettled stars
  as a Poisson process, mean X Myr between births. The rate is a scenario
  choice with the same epistemic status as f_l in exo-life, and is labeled
  so; exo-life's eta-Earth fixes how many habitable sites the box offers
  (~0.1 per GK star), not how often one wakes up;
- `seed_origin=False` — no settlement at t = 0; Earth (the origin star) is
  a passive observer riding its own epicyclic orbit.

## The classifier is geometry, not simulation

A signal from episode (star j, [t_birth, t_death]) exists at the observer
at time t_now iff some emission time t_e solves

    g(t_e) = | r_j(t_e) - r_obs(t_now) | - c * (t_now - t_e) = 0 .

Stars move at <= ~50 pc/Myr while c = 306.6 pc/Myr, so g is strictly
monotone in t_e and the full classification needs only endpoint signs:

| Condition | State |
|---|---|
| g(t_birth) > 0 | **not yet arrived** — the first photon is still in flight |
| g(t_birth) <= 0, source alive | **audible, alive** — a visible neighbor |
| g(t_birth) <= 0 <= g(t_death), source dead | **audible, dead** — a ghost signal |
| g(t_death) < 0, source dead | **passed** — the last photon swept by, dark again |

Distances use the nearest periodic image; multi-wrap light echoes
(+~3.3 Myr per crossing) are ignored, documented. Validation
(`tests/lightcone_checks.py`, identical on both hosts): L1 reproduces the
analytic audible window [t_birth + d/c, t_death + d/c] on a frozen pair
including both edges; L2 emission-time residuals < 6e-12 pc on a moving
field; L3 event-log consistency on a spawn-driven run; L4 the full ghost
lifecycle (dies at 0.5 Myr, light needs 0.98 Myr: NOT_YET -> AUDIBLE_DEAD
-> PASSED).

## The Silent Galaxy experiment

`src/silent_galaxy_experiment.py`, production field (4.12M stars), scenario
"ephemeral galaxy": a birth per ~2 Myr, lifetime ~5 Myr, recovery 5 Myr,
phase-3 expansion physics (r_max = 3 pc, v_ship = 10 pc/Myr), 300 Myr,
three seeds (42, 123, 7). Light across the box takes up to ~3.3 Myr —
comparable to a lifetime, which is what populates all the states.

| Metric (3 seeds) | Value |
|---|---|
| Settlement episodes per 300 Myr | 164-187 |
| Civilizations alive at any moment | ~2.8 on average, 0-8 range |
| P(Earth silent while the box is inhabited) | **0.026** (0.021-0.035) |
| Ghost share of all detections | **25.4%** (25.0-25.9%) |
| Causal contact among the living at t_end | 5/12, n/a (single), 40/42 — realization lottery |

![Silent Galaxy](../figures/fig_silent_galaxy.png)

*Left (seed 42): civilizations alive vs what Earth actually hears; teal
ticks mark epochs where the box is inhabited yet Earth hears nothing —
including a dark age around 190-210 Myr when the box empties, ghosts fade,
and silence precedes repopulation. Right: signal ages over all epochs,
stacked. Everything older than one lifetime (dashed) is necessarily a
ghost; in this scenario every fourth detection is one.*

Readings of the four research states:

1. **Alive, not yet heard** — a standing population of 0-4 at any epoch:
   civilizations within the box whose first photon is still traveling.
2. **Dead, still shining** — a quarter of all detections. A SETI positive
   in this regime says "someone existed", not "someone exists".
3. **Alive but causally disconnected** — at typical 1-8 civilizations the
   contact graph is dominated by shot noise: one seed ends with 42% of
   ordered pairs connected, another with 95%, another with a lone
   civilization that can hear nobody.
4. **Inhabited yet silent** — rare here (~2.6% of inhabited epochs),
   because light crosses the box faster than civilizations die. The ratio
   (c * box crossing time) / lifetime is the control knob; phase-5 sweeps
   will map P(silence) across it.

## Definition of done

- [x] Signal emission + Earth detectability from settlement event logs
- [x] P(signal at Earth) stable across seeds (0.021-0.035 over three seeds)
- [x] Edge cases covered by tests: dead-civilization signals in flight
      (L4), analytic window edges (L1), moving-field intercepts (L2)
- [x] Who-hears-whom statistics (pairwise causal matrix of the living)
