# Chapter 1 — The Star Field (Phase 0)

**Goal:** a simulation substrate with physically meaningful inter-star distances —
real stars where Gaia is complete, calibrated synthetic stars beyond.

## Design decision: a local box at true density

Two candidate designs were weighed:

1. **Local box at true stellar density** (chosen): simulate ~1 kpc³ around the Sun
   with the real GK-dwarf density. Probe ranges in light years keep direct physical
   meaning; comparisons with Carroll-Nellenback 2019 stay honest.
2. Whole-galaxy with super-particles (each sim-star representing k real stars):
   looks impressive, but inter-star distances lose meaning and every range parameter
   needs rescaling. Deferred to a possible visualization mode.

A second decision inside the first: **raw Gaia alone is the wrong substrate.** Gaia
is magnitude-limited, so a large Gaia cut models the telescope's sensitivity, not
the galaxy. Hence two layers: real Gaia stars where the sample is complete (100 pc),
synthetic stars calibrated to them beyond.

## Layer 1 — Gaia DR3 local volume

Query: `gaiadr3.gaia_source`, parallax >= 10 mas (d <= 100 pc),
parallax_over_error >= 10, RUWE < 1.4. Async TAP job, plain urllib.

Results (2026-12-18): **266,536 stars**, 50.1% with radial velocity, 38.3% with
Teff+logg, **31,364 GK dwarfs** (Teff 4200-6100 K, logg >= 4).

Completeness check — number density by shell, stars/pc³:

| Shell [pc] | Density |
|---|---|
| 0-20 | 0.058 |
| 20-40 | 0.063 |
| 40-60 | 0.066 |
| 60-80 | 0.064 |
| 80-100 | 0.063 |

Flat to 100 pc, so the full 100 pc radius is used. The mild inner-shell deficit is
the known bright-star effect (the nearest bright stars fail Gaia quality cuts).

Engineering notes for the wiki record:

- astroquery's TAP client uses raw `http.client`, which bypasses proxy/DNS
  conventions that conda and urllib follow; the ingest therefore talks to the ESA
  TAP async endpoint with plain urllib.
- The first run silently truncated at exactly 50,000 rows (server-side default
  MAXREC) and produced a uniformly diluted sample — caught because the shell
  densities came out 7x below physical. MAXREC is now explicit (3e6) and the script
  refuses suspicious round row counts.

## Layer 2 — synthetic disk + stitching

- Calibration: sphere-averaged n_GK = 0.00749/pc³ unfolded through the vertical
  profile exp(-|z|/300 pc) gives **midplane n_GK = 0.00859/pc³**.
- Box: 1000 x 1000 pc in the plane, z within ±500 pc; uniform in-plane density,
  exponential vertical profile (inverse-CDF sampling).
- **Velocities are resampled from the ~133k measured Gaia UVW vectors**, not drawn
  from a fitted Gaussian. Payoff visible immediately: the synthetic field inherits
  the asymmetric drift and the moving-group substructure (e.g. the secondary bump
  near V ~ -45 km/s) for free.
- Stitching: real GK dwarfs fill the inner 100 pc sphere (Sun at the origin),
  synthetic stars fill the rest; the 1,343 real stars without radial velocity get
  resampled velocities.

Output: `data/starfield_box.parquet` — **4,180,409 GK stars**, float32, 91 MB.

## Validation (fig_starfield_validation.png)

- Vertical histogram matches exp(-|z|/300) with no visible deviation.
- Plane view: uniform field, real core at the center. The core looks sparser in
  projection because it occupies only |z| < 100 pc while surrounding columns
  integrate over ±500 pc — expected, not a density seam.
- Velocity dispersions sd(U, V, W) = 38.3 / 29.3 / 21.1 km/s — standard thin-disk
  values for a mixed-age GK population.

## Definition of done

- [x] Local density and GK fraction anchored to the Gaia layer
- [x] Validation figures pass (profile, uniformity, kinematics)
- [x] Reproducible: `starfield_gaia.py` then `starfield_build.py`, fixed seed

## Post-review fixes (2026-12-18, same day)

An external review caught three points, all accepted:

- **Calibration bias**: the Monte-Carlo sphere average weighted (r, z) uniformly in
  the plane instead of by volume, overestimating the midplane density by exactly
  +1.60% (verified analytically). Replaced by an exact volume-weighted integral;
  corrected midplane n_GK = 0.00846/pc³.
- **Velocity pool consistency**: synthetic velocities now resample GK-dwarf UVW only
  (not all stars), and every star carries a `velocity_measured` flag.
- **Numeric validation**: nearest-neighbor distance stats, core-boundary seam check
  (density 80-100 pc vs 100-120 pc), real-vs-synthetic velocity dispersions and a
  finite-values check now land in `data/starfield_validation.json` next to the
  figure.

## Post-review fix (2026-12-19, external review on phase 3)

**Coordinate convention.** Astropy's galactic cartesian frame has +X toward
the Galactic center and heliocentric velocities; the shearing-sheet model of
phase 3 wants +x radially outward and LSR velocities. The original build
passed astropy coordinates straight through, so the shear term -2*A*x entered
with a mirrored sign for the real Gaia core, and the whole field carried the
solar motion as a bulk offset. Fix in `starfield_build.py`: velocities
shifted by (U,V,W)_sun = (11.1, 12.24, 7.25) km/s (Schoenrich et al. 2010),
then x and U mirrored together. Field-structure invariants (density,
NN distances, dispersions, seam ratio) are unchanged by construction, and
pairwise dynamics is boost-invariant (Hill equations are linear). The
settlement results, however, were NOT invariant - the first impact estimate
("negligible") was wrong: v_ship is anchored to the box frame, so the
heliocentric velocities imposed a bulk ~18 pc/Myr headwind (the solar
motion) that 10 pc/Myr probes had to fight on every intercept. Removing it
raised the Aurora-run settlement by a factor ~8.7 (2,912 -> 25,256 at
200 Myr). It also explains why the small test boxes (zero-mean velocities)
always grew faster than the production field. Review points 6.1 and 6.2
interacted; credit to the reviewer for flagging both as high priority.

## Gotchas log

- NumPy 2.x renamed `np.trapz` to `np.trapezoid`.
- ESA TAP default MAXREC silently truncates; always set it and sanity-check row
  counts against expectations (local volume ~330k before cuts).
