#!/usr/bin/env python3
"""fermi-engine phase 3: closed-form epicyclic stellar motion.

Local shearing-sheet (Hill) approximation of the galactic disk around the
LSR, plus harmonic vertical oscillation:

    x''  - 2*Omega*y' = 4*A*Omega*x        (radial, pc)
    y''  + 2*Omega*x' = 0                  (azimuthal, pc)
    z''              = -nu^2 * z           (vertical, pc)

has the closed-form solution (kappa^2 = -4*B*Omega):

    x(t) = x_g + Cx*cos(kappa t) + Sx*sin(kappa t)
    y(t) = y0 - 2*A*x_g*t - (2*Omega/kappa)*(Cx*sin(kappa t) + Sx*(1-cos(kappa t)))
    z(t) = Cz*cos(nu t) + Sz*sin(nu t)

with x_g = -(vy0 + 2*Omega*x0) / (2*B), Cx = x0 - x_g, Sx = vx0/kappa,
Cz = z0, Sz = vz0/nu. Positions at ANY absolute time come from one
vectorized evaluation - no integration, no accumulated error, no per-step
state. The guiding center drifts at -2*A*x_g: differential rotation is
emergent, not imposed.

Frame note: the sheet's vy must include the shear flow. Measured/resampled
UVW are peculiar velocities, so the propagator adds -2*A*x0 at init. For
the real Gaia core (|x| < 100 pc) the measured V already carries the true
local shear of <= 2 pc/Myr - double-counted, negligible against
sigma_V ~ 25 pc/Myr, documented in wiki ch. 4.

Units: pc, Myr, pc/Myr. Works on NumPy or CuPy arrays alike.
"""

import numpy as np

KMS = 1.02271          # 1 km/s in pc/Myr

# Oort constants (Bovy 2017), converted to 1/Myr
A_OORT = 15.3 * KMS / 1000.0     # 0.01565 / Myr
B_OORT = -11.9 * KMS / 1000.0    # -0.01217 / Myr
OMEGA0 = A_OORT - B_OORT
KAPPA = float(np.sqrt(-4.0 * B_OORT * OMEGA0))   # epicyclic frequency

# vertical frequency: nu^2 = 4 pi G rho0, rho0 = 0.10 Msun/pc^3 (McKee+ 2015)
_G = 4.30091e-3                   # pc (km/s)^2 / Msun
NU = float(np.sqrt(4.0 * np.pi * _G * 0.10)) * KMS  # 1/Myr


def _xp(a):
    if type(a).__module__.split(".")[0] == "numpy":
        return np
    import cupy
    return cupy


class EpicyclicField:
    """Precomputes per-star orbit constants; positions(t) is one expression."""

    def __init__(self, pos, vel_kms, *, shear_in_vy=False):
        """pos (n,3) pc; vel_kms (n,3) UVW in km/s (peculiar velocities).
        shear_in_vy=True means vy already contains the -2*A*x shear term."""
        xp = _xp(pos)
        x0, y0, z0 = pos[:, 0], pos[:, 1], pos[:, 2]
        v = vel_kms * KMS
        vx0, vy0, vz0 = v[:, 0], v[:, 1], v[:, 2]
        if not shear_in_vy:
            vy0 = vy0 - 2.0 * A_OORT * x0

        self.x_g = -(vy0 + 2.0 * OMEGA0 * x0) / (2.0 * B_OORT)
        self.cx = x0 - self.x_g
        self.sx = vx0 / KAPPA
        self.y0 = y0
        self.drift = -2.0 * A_OORT * self.x_g
        self.cz = z0
        self.sz = vz0 / NU
        self.xp = xp

    def positions(self, t, idx=None):
        """Unwrapped coordinates at absolute time t (Myr), shape (n, 3).
        idx selects a subset of stars; t may then also be an array
        (one star + many times, for intercept solving)."""
        xp = self.xp
        xg, cx, sx = self.x_g, self.cx, self.sx
        y0, dr, cz, sz = self.y0, self.drift, self.cz, self.sz
        if idx is not None:
            xg, cx, sx = xg[idx], cx[idx], sx[idx]
            y0, dr, cz, sz = y0[idx], dr[idx], cz[idx], sz[idx]
        ck, sk = xp.cos(KAPPA * t), xp.sin(KAPPA * t)
        cn, sn = xp.cos(NU * t), xp.sin(NU * t)
        x = xg + cx * ck + sx * sk
        y = y0 + dr * t - (2.0 * OMEGA0 / KAPPA) * (cx * sk + sx * (1.0 - ck))
        z = cz * cn + sz * sn
        return xp.stack(xp.broadcast_arrays(x, y, z), axis=-1)

    def velocities(self, t):
        """Sheet-frame velocities at time t (pc/Myr), shape (n, 3)."""
        xp = self.xp
        ck, sk = xp.cos(KAPPA * t), xp.sin(KAPPA * t)
        cn, sn = xp.cos(NU * t), xp.sin(NU * t)
        vx = KAPPA * (-self.cx * sk + self.sx * ck)
        vy = self.drift - 2.0 * OMEGA0 * (self.cx * ck + self.sx * sk)
        vz = NU * (-self.cz * sn + self.sz * cn)
        return xp.stack([vx, vy, vz], axis=1)


def phase_mixed_field(pos, vel_kms, seed=777, t_span=1000.0):
    """EpicyclicField with every star resampled at an independent random
    phase of its OWN orbit: positions/velocities evaluated at per-star
    random times tau_i ~ U[0, t_span]. Amplitudes (and so the velocity
    distribution) are preserved exactly; cross-star phase coherence is
    destroyed, so ensemble thickness, density and dispersions are
    stationary. This removes the artificial coherent breathing that raw
    velocity-scaled initial conditions produce (one shared nu/kappa means
    z(t) = z0 cos(nu t) + s (W0/nu) sin(nu t) collapses the whole disk at
    quarter-periods when velocities are scaled down) - review P0-01."""
    base = EpicyclicField(np.asarray(pos, dtype=np.float64),
                          np.asarray(vel_kms, dtype=np.float64))
    rng = np.random.default_rng(seed)
    tau = rng.uniform(0.0, t_span, len(base.x_g))
    p = base.positions(tau)          # elementwise: star i at its own tau_i
    v_sheet = base.velocities(tau)   # pc/Myr, sheet frame (shear included)
    return EpicyclicField(p, v_sheet / KMS, shear_in_vy=True)


def wrap_xy(pos, box_xy):
    """Map unwrapped coordinates onto the periodic box (x, y only) for
    neighbor queries. z stays physical (bounded by the oscillation)."""
    out = pos.copy()
    half = box_xy / 2.0
    out[:, 0] = (out[:, 0] + half) % box_xy - half
    out[:, 1] = (out[:, 1] + half) % box_xy - half
    return out
