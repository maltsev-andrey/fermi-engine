#!/usr/bin/env python3
"""fermi-engine phase 0a: pull the Gaia DR3 local volume (d <= 100 pc).

Network layer: plain urllib against the ESA TAP async endpoint (urllib honors
the host's proxy environment variables; astroquery's raw http.client does not,
which is why the first attempt failed with a DNS error).

Quality cuts: parallax_over_error >= 10, RUWE < 1.4.
Output: data/gaia_100pc.parquet with galactic cartesian XYZ [pc] and,
where radial velocity exists, UVW velocities [km/s].
"""

import io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "gaia_100pc.parquet"
TAP = "https://gea.esac.esa.int/tap-server/tap"

QUERY = """SELECT source_id, ra, dec, parallax, parallax_error,
       pmra, pmdec, radial_velocity,
       phot_g_mean_mag, bp_rp, teff_gspphot, logg_gspphot
FROM gaiadr3.gaia_source
WHERE parallax >= 10
  AND parallax_over_error >= 10
  AND ruwe < 1.4"""


def tap_async(query: str, poll_s: float = 5.0, timeout_s: float = 1800) -> pd.DataFrame:
    data = urllib.parse.urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
        "MAXREC": "3000000", "PHASE": "RUN", "QUERY": query}).encode()
    with urllib.request.urlopen(TAP + "/async", data=data, timeout=120) as r:
        job_url = r.geturl()
    print(f"job: {job_url}")

    t0 = time.time()
    while True:
        with urllib.request.urlopen(job_url + "/phase", timeout=60) as r:
            phase = r.read().decode().strip()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            with urllib.request.urlopen(job_url + "/error", timeout=60) as r:
                raise RuntimeError(f"TAP job {phase}: {r.read().decode()[:2000]}")
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"TAP job still {phase} after {timeout_s}s")
        print(f"  phase={phase}, waiting...")
        time.sleep(poll_s)

    with urllib.request.urlopen(job_url + "/results/result", timeout=600) as r:
        raw = r.read().decode()
    return pd.read_csv(io.StringIO(raw))


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("launching async job at the ESA archive...")
    df = tap_async(QUERY)
    df.columns = [c.lower() for c in df.columns]
    print(f"rows: {len(df)}")

    df["dist_pc"] = 1000.0 / df.parallax
    has_rv = df.radial_velocity.notna()

    c = SkyCoord(ra=df.ra.values * u.deg, dec=df.dec.values * u.deg,
                 distance=df.dist_pc.values * u.pc)
    gal = c.galactic.cartesian
    df["x_pc"], df["y_pc"], df["z_pc"] = (gal.x.value, gal.y.value, gal.z.value)

    crv = SkyCoord(ra=df.ra[has_rv].values * u.deg,
                   dec=df.dec[has_rv].values * u.deg,
                   distance=df.dist_pc[has_rv].values * u.pc,
                   pm_ra_cosdec=df.pmra[has_rv].values * u.mas / u.yr,
                   pm_dec=df.pmdec[has_rv].values * u.mas / u.yr,
                   radial_velocity=df.radial_velocity[has_rv].values * u.km / u.s)
    vel = crv.galactic.velocity
    for col, v in zip(("u_kms", "v_kms", "w_kms"),
                      (vel.d_x.value, vel.d_y.value, vel.d_z.value)):
        df[col] = np.nan
        df.loc[has_rv, col] = v

    df["gk_dwarf"] = (df.teff_gspphot.between(4200, 6100)
                      & (df.logg_gspphot >= 4.0))

    if len(df) in (50, 2000, 50000):
        raise RuntimeError(f"suspicious row count {len(df)}: looks like a "
                           "server-side row cap, not the full local volume")
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")

    print("\n--- EDA ---")
    print(f"with radial velocity: {has_rv.sum()} ({has_rv.mean()*100:.1f}%)")
    print(f"with teff+logg:       {df.teff_gspphot.notna().sum()} "
          f"({df.teff_gspphot.notna().mean()*100:.1f}%)")
    print(f"GK dwarfs:            {df.gk_dwarf.sum()}")
    print("\nnumber density by shell [stars/pc^3] (completeness falloff check):")
    edges = [0, 20, 40, 60, 80, 100]
    for lo, hi in zip(edges[:-1], edges[1:]):
        n = ((df.dist_pc >= lo) & (df.dist_pc < hi)).sum()
        vol = 4 / 3 * np.pi * (hi**3 - lo**3)
        print(f"  {lo:3d}-{hi:3d} pc: n={n:7d}  density={n/vol:.4f}")


if __name__ == "__main__":
    main()
