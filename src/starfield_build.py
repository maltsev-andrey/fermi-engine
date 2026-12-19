#!/usr/bin/env python3
"""fermi-engine phase 0b: build the simulation star field.

Design (plan doc, decided 2026-12-18): a local box at TRUE stellar density.
GK dwarfs only (settlement targets). The inner 100 pc around the Sun (origin)
holds the real Gaia stars from phase 0a; the rest of the box is synthetic:
uniform in-plane density at the measured local value, exponential vertical
profile, velocities resampled from the measured Gaia UVW distribution.

Input:  data/gaia_100pc.parquet
Output: data/starfield_box.parquet (x,y,z [pc], vx,vy,vz [km/s], source)
        figures/fig_starfield_validation.png

Box size is set here; shrink BOX_XY for dev runs - density never changes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GAIA = ROOT / "data" / "gaia_100pc.parquet"
OUT = ROOT / "data" / "starfield_box.parquet"
FIGS = ROOT / "figures"

BOX_XY = 1000.0      # pc, full side length in x and y
BOX_Z = 500.0        # pc, half-extent in z
H_Z = 300.0          # pc, vertical scale height (thin disk)
R_GAIA = 100.0       # pc, radius of the real-star core
SEED = 42

rng = np.random.default_rng(SEED)
FIGS.mkdir(exist_ok=True)

gaia = pd.read_parquet(GAIA)
gk = gaia[gaia.gk_dwarf].copy()
print(f"real GK dwarfs within {R_GAIA:.0f} pc: {len(gk)}")

# --- frame conversion: astropy galactic -> shearing sheet + LSR ---------------
# astropy's galactic cartesian has +X toward the Galactic CENTER and
# heliocentric velocities; the sheet model (src/motion.py) wants +x radially
# OUTWARD and velocities w.r.t. the LSR. So: add the solar motion
# (U,V,W)_sun = (11.1, 12.24, 7.25) km/s (Schoenrich, Binney & Dehnen 2010),
# then mirror the x axis (position and U together). y (rotation) and z keep
# their sense. External review 2026-12-19 caught the missing flip.
U_SUN, V_SUN, W_SUN = 11.1, 12.24, 7.25
gk["x_pc"] = -gk.x_pc
gk["u_kms"] = -(gk.u_kms + U_SUN)
gk["v_kms"] = gk.v_kms + V_SUN
gk["w_kms"] = gk.w_kms + W_SUN
print("frame: x/U mirrored to sheet convention (+x outward), "
      "velocities shifted to LSR")

# --- midplane density calibration -------------------------------------------
# measured density is a sphere average over the vertical profile; undo that
n_sphere = len(gk) / (4 / 3 * np.pi * R_GAIA**3)
# volume-weighted mean of the vertical profile over the sphere, exact:
# weight of height z inside a sphere is the disk area ~ (R^2 - z^2)
zg = np.linspace(-R_GAIA, R_GAIA, 200_001)
w = R_GAIA**2 - zg**2
profile_mean = np.trapezoid(np.exp(-np.abs(zg) / H_Z) * w, zg) / np.trapezoid(w, zg)
n_mid = n_sphere / profile_mean
print(f"n_GK sphere-average: {n_sphere:.5f} /pc^3 -> midplane: {n_mid:.5f} /pc^3")

# --- synthetic layer ----------------------------------------------------------
# expected count in the box under the vertical profile, minus the real core
vol_eff = BOX_XY**2 * 2 * H_Z * (1 - np.exp(-BOX_Z / H_Z))
n_target = int(n_mid * vol_eff)
print(f"box {BOX_XY:.0f}x{BOX_XY:.0f}x±{BOX_Z:.0f} pc, "
      f"effective volume {vol_eff:.3e} pc^3 -> target {n_target} stars")

x = rng.uniform(-BOX_XY / 2, BOX_XY / 2, n_target)
y = rng.uniform(-BOX_XY / 2, BOX_XY / 2, n_target)
# exponential |z| truncated at BOX_Z, via inverse CDF
u = rng.uniform(0, 1 - np.exp(-BOX_Z / H_Z), n_target)
z = -H_Z * np.log(1 - u) * rng.choice([-1, 1], n_target)

# velocities: resample measured UVW of GK dwarfs only (population-consistent)
uvw = gk[["u_kms", "v_kms", "w_kms"]].dropna().values
print(f"UVW resampling pool (GK dwarfs with RV): {len(uvw)}")
idx = rng.integers(0, len(uvw), n_target)
v_syn = uvw[idx]

syn = pd.DataFrame({"x": x, "y": y, "z": z,
                    "vx": v_syn[:, 0], "vy": v_syn[:, 1], "vz": v_syn[:, 2],
                    "source": "synthetic", "velocity_measured": False})
# carve out the real core
core = np.sqrt(syn.x**2 + syn.y**2 + syn.z**2) <= R_GAIA
syn = syn[~core]
print(f"synthetic stars outside the {R_GAIA:.0f} pc core: {len(syn)}")

# real core: GK dwarfs, measured velocities where present, resampled where not
real = pd.DataFrame({"x": gk.x_pc.values, "y": gk.y_pc.values, "z": gk.z_pc.values,
                     "vx": gk.u_kms.values, "vy": gk.v_kms.values,
                     "vz": gk.w_kms.values, "source": "gaia",
                     "velocity_measured": True})
miss = real.vx.isna()
fill = uvw[rng.integers(0, len(uvw), miss.sum())]
real.loc[miss, ["vx", "vy", "vz"]] = fill
real.loc[miss, "velocity_measured"] = False
print(f"real core: {len(real)} stars ({miss.sum()} velocities resampled)")

field = pd.concat([real, syn], ignore_index=True)
for c in ("x", "y", "z", "vx", "vy", "vz"):
    field[c] = field[c].astype(np.float32)
field.to_parquet(OUT, index=False)
print(f"wrote {OUT}: {len(field)} stars ({OUT.stat().st_size/1e6:.1f} MB)")

# --- numeric validation -> starfield_validation.json -------------------------
import json
from scipy.spatial import cKDTree

pos = field[["x", "y", "z"]].values.astype(np.float64)
tree = cKDTree(pos)
sample = rng.choice(len(pos), 50_000, replace=False)
d_nn, _ = tree.query(pos[sample], k=2)
d_nn = d_nn[:, 1]

r3 = np.sqrt((field.x**2 + field.y**2 + field.z**2).values)
zcap = np.abs(field.z.values)
def shell_density(lo, hi):
    n = int(((r3 >= lo) & (r3 < hi)).sum())
    return n / (4 / 3 * np.pi * (hi**3 - lo**3))
rho_in = shell_density(80, 100)
rho_out = shell_density(100, 120)

real_v = field[(field.source == "gaia") & field.velocity_measured]
syn_v = field[field.source == "synthetic"].sample(50_000, random_state=1)
vel_cmp = {c: {"real_sd": round(float(real_v[c].std()), 2),
               "syn_sd": round(float(syn_v[c].std()), 2)}
           for c in ("vx", "vy", "vz")}

finite = bool(np.isfinite(field[["x", "y", "z", "vx", "vy", "vz"]].values).all())
validation = {
    "n_stars": int(len(field)),
    "n_mid_calibrated": round(float(n_mid), 6),
    "nn_distance_pc": {"median": round(float(np.median(d_nn)), 3),
                       "p5": round(float(np.percentile(d_nn, 5)), 3),
                       "p95": round(float(np.percentile(d_nn, 95)), 3)},
    "seam_check_density": {"inside_80_100": round(rho_in, 6),
                           "outside_100_120": round(rho_out, 6),
                           "ratio": round(rho_in / rho_out, 4)},
    "velocity_real_vs_synthetic_sd": vel_cmp,
    "all_values_finite": finite,
}
(ROOT / "data" / "starfield_validation.json").write_text(
    json.dumps(validation, indent=2))
print("validation:", json.dumps(validation, indent=2))

# --- validation figure --------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))

ax = axes[0]
bins = np.linspace(-BOX_Z, BOX_Z, 41)
ax.hist(field.z, bins=bins, color=BLUE, alpha=0.8, density=True)
zz = np.linspace(-BOX_Z, BOX_Z, 200)
prof = np.exp(-np.abs(zz) / H_Z)
ax.plot(zz, prof / np.trapezoid(prof, zz), color=ORANGE, lw=2,
        label=f"exp(-|z|/{H_Z:.0f} pc)")
ax.set_title("Vertical profile", loc="left", fontweight="bold")
ax.set_xlabel("z [pc]")
ax.legend(frameon=False, fontsize=9)

ax = axes[1]
sel = field.sample(min(len(field), 40_000), random_state=1)
colors = np.where(sel.source == "gaia", ORANGE, BLUE)
ax.scatter(sel.x, sel.y, s=1.5, c=colors, alpha=0.4, linewidths=0)
ax.set_title("Plane view (orange = real Gaia core)", loc="left",
             fontweight="bold")
ax.set_xlabel("x [pc]")
ax.set_ylabel("y [pc]")
ax.set_aspect("equal")

ax = axes[2]
for col, name, c in (("vx", "U", BLUE), ("vy", "V", ORANGE), ("vz", "W", AQUA)):
    ax.hist(field[col], bins=np.linspace(-120, 120, 61), histtype="step",
            lw=1.6, color=c, label=f"{name}: sd={field[col].std():.1f} km/s",
            density=True)
ax.set_title("Velocity components", loc="left", fontweight="bold")
ax.set_xlabel("v [km/s]")
ax.legend(frameon=False, fontsize=9)

fig.tight_layout()
fig.savefig(FIGS / "fig_starfield_validation.png", dpi=150)
print("figure written: fig_starfield_validation.png")
