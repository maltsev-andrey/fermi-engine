# Chapter 5 — Light Cones: the Silent Galaxy (Phase 4)

**Goal:** separate three questions the Fermi paradox mixes together — does
anyone exist, can Earth hear them, and can they hear each other — by giving
every settlement a broadcast history and querying Earth's past light cone.

> **History note.** The first version of this chapter (2026-12-19) was
> retracted: a units error put the speed of light at 306.6 instead of
> 306,601.39 pc/Myr, and its headline numbers (ghost share 25%, silence 2.6%)
> described a slowed-light scenario. The self-consistent checks could not
> catch it — they were written in units of the same constant; an external
> dimensional audit did. The chapter below is the recompute at the real c,
> with an L0 dimension check added so this class of error cannot recur.

## Event log and spawning

Both moving engines gained three default-off parameters (phase-3 parity
re-verified unchanged): `record_events` logs every settlement episode as
(star, t_birth, t_death); `spawn_interval` births new civilizations as a
Poisson process (a scenario choice with the epistemic status of f_l —
exo-life's eta-Earth fixes how many habitable sites exist, not how often one
wakes up); `seed_origin=False` leaves Earth as a passive observer on its own
epicyclic orbit.

## Two decoupled timescales

Light crosses the 1 kpc box in at most **~3,262 years** (c = 306,601.39
pc/Myr), while settlement dynamics runs on Myr. This forces the analysis
design:

- **No epoch grid.** Audibility windows at Earth are kyr-sized; sampling
  every 2 Myr would miss nearly all of them. Instead the windows are
  computed EXACTLY: arrival time t_a = t_e + d/c solved by fixed point
  (3 iterations, machine-exact), and by monotonicity each broadcast
  interval maps to exactly one audibility interval [a(t_start), a(t_end)].
  All statistics are interval-set algebra (union, intersection, lengths).
- **The classifier and the intervals are two independent code paths** and
  are cross-checked pointwise: 4,000 random probe epochs, zero mismatches
  (check L6), on top of analytic-window and ghost-lifecycle checks (L1-L5).

## The experiment

`src/silent_galaxy_experiment.py`, production field (4.12M stars), scenario
as in phase 3's ephemeral galaxy (a birth per ~2 Myr, lifetime ~5 Myr,
phase-3 expansion), 300 Myr, seeds 42/123/7. One GPU run per seed
(~70 s); everything else is exact post-processing of the event log in two
broadcasting modes.

**Mode A — continuous broadcast (while alive):**

| Metric (3 seeds) | Value | First-principles estimate |
|---|---|---|
| P(Earth silent, box inhabited) | **5e-5** (4.1-5.4e-5) | light-crossing slivers at episode dawns |
| Ghost share of detection time | **2.8e-4** (2.8-2.9e-4) | mean d / c / L = 1.3 kyr / 5 Myr = 2.6e-4 |

At the real speed of light, **existence and audibility coincide** inside a
1 kpc volume for Myr-lived civilizations: if anyone is alive, Earth hears
them, and essentially everyone heard is still alive.

**Mode B — brief radio-loud phases:** each settlement emits Poisson bursts
of W = 3 kyr (humanity's radio age is ~a century) at rate rho per Myr of
settled life. Duty cycle delta = W * rho:

| delta | 3e-4 | 9e-4 | 3e-3 | 9e-3 | 3e-2 |
|---|---|---|---|---|---|
| P(silent, inhabited) | 0.999 | 0.997 | 0.991 | 0.973 | 0.915 |

Seed spread is in the third digit. The linear law 1 - P = delta * N_alive
(mean N_alive = 2.8) reproduces the measurements: at delta = 0.003 it
predicts 0.0084 against the measured 0.0086. In the seed-42, rho = 1 run
Earth gets **799 audible moments totaling 2.4 Myr out of 300 Myr** — a
galaxy continuously inhabited and almost always silent.

![Silent Galaxy](../figures/fig_silent_galaxy.png)

*Left: civilizations alive (at least one for 92% of the run) vs the moments
Earth actually hears something (orange ticks, 3 kyr each). Right: P(silence
while inhabited) against broadcast duty cycle; the dashed line is the
continuous-broadcast limit, indistinguishable from zero.*

## The honest conclusion

Within a 1 kpc neighborhood the Fermi question is NOT about light travel:
distance delays are thousands of years against civilization lifetimes of
millions. **Silence is a duty-cycle statement.** A silent sky over Earth is
compatible with a continuously inhabited local volume whenever radio-loud
phases are brief — and incompatible with continuously broadcasting
neighbors at any plausible occurrence rate. Ghost signals and causal
disconnection, dramatic at slowed light, are sub-permille effects here;
they become real again only at galactic distances (~30 kpc, 0.1 Myr light
time) against kyr-scale broadcast durations — the regime for a possible
full-galaxy follow-up.

## Definition of done

- [x] Signal emission + Earth detectability from settlement event logs
- [x] P(signal at Earth) stable across seeds (both modes, spread in the
      third digit)
- [x] Edge cases covered by tests: analytic windows (L1), moving-field
      intercepts (L2), ghost lifecycle (L4), broadcast windows (L5),
      intervals vs classifier pointwise (L6), dimension sanity (L0)
- [x] Who-hears-whom machinery (pairwise causal matrix of the living)
