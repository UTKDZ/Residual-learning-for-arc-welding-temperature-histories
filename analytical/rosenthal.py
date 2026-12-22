"""Rosenthal moving point-source solution (the cheap physics backbone).

Thick-plate (semi-infinite solid) with a point source moving on the surface
along +x at speed v. Constant properties, no surface losses.

    T - T0 = q / (2 pi k R) * exp( -v (xi + R) / (2 alpha) )

with xi = x - v t (moving coordinate, xi<0 behind the source) and
R = sqrt(xi^2 + y^2 + z^2).  q is NET power (eta * U * I) [W].

Singular at R = 0, so never evaluate at the source itself.
"""
import numpy as np


def rosenthal_thick(xi, y, z, q, v, k, alpha, T0=20.0):
    """Temperature [C] at moving-frame coords (xi, y, z) [m]."""
    R = np.sqrt(xi**2 + y**2 + z**2)
    R = np.maximum(R, 1e-9)
    return T0 + q / (2.0 * np.pi * k * R) * np.exp(-v * (xi + R) / (2.0 * alpha))


def rosenthal_history(tau, y, z, q, v, k, alpha, T0=20.0):
    """Thermal history at a fixed point as the source passes.

    tau = t - t_pass  [s]; the source is directly above the point at tau = 0
    (singular there), so xi = -v * tau.
    """
    tau = np.asarray(tau, dtype=float)
    return rosenthal_thick(-v * tau, y, z, q, v, k, alpha, T0)


def t85(tau, T, lo=500.0, hi=800.0):
    """Cooling time t8/5: time spent cooling from `hi` to `lo` C. NaN if not crossed."""
    tau = np.asarray(tau); T = np.asarray(T)
    peak = int(np.argmax(T))
    if T[peak] < hi:
        return np.nan
    tc, Tc = tau[peak:], T[peak:]
    # first downward crossing of each level after the peak
    def cross(level):
        idx = np.where(Tc <= level)[0]
        if len(idx) == 0:
            return np.nan
        i = idx[0]
        if i == 0:
            return tc[0]
        return np.interp(level, [Tc[i], Tc[i - 1]], [tc[i], tc[i - 1]])
    return cross(lo) - cross(hi)
