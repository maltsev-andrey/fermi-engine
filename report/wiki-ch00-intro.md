# fermi-engine — Project Introduction

**GPU simulation of civilization settlement and signal propagation across a realistic
Milky Way star field.** Follow-up to exo-life: where exo-life measured how many
habitable planets the galaxy holds, fermi-engine explores what a galaxy with
civilizations would look like — and why it can still look silent from Earth.

## Research questions

1. **Aurora regime**: under which parameter combinations (probe range, launch rate,
   settlement lifetime) does the galaxy fill despite slow ships, and when does
   settlement stall? Verification target: Carroll-Nellenback et al. 2019
   (arXiv:1902.04450).
2. **Silence**: in scenarios where civilizations exist, how often does Earth's light
   cone contain zero detectable signals right now?
3. **Sensitivity**: which scenario parameters dominate the outcome, in the
   variance-decomposition style of exo-life phase 4.

## Genre statement

Scenario exploration grounded in real astronomy — the same genre as the published
settlement-front literature. Not a measurement. Every output is conditional on a
named scenario file; the project maps the parameter space, it never picks a point
in it and never claims anything about real civilizations.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Star field: Gaia local volume + synthetic layer at true density | **Done** (2026-12-18) |
| 1 | CPU reference settlement model, small N, analytic validation | Next |
| 2 | GPU port (CuPy + spatial hash), 1e6+ stars | Planned |
| 3 | Stellar motion, Aurora-regime reproduction | Planned |
| 4 | Light cones: Earth detectability, who-hears-whom | Planned |
| 5 | Scenario sweeps on the V100, report | Planned |

## Links

- Plan document: project workspace (Claude doc "fermi-engine: Project Plan")
- Repo: github.com/maltsev-andrey/fermi-engine
- Inputs from exo-life: eta-Earth bracket 0.09-0.14 planets per GK star (v1.1)
