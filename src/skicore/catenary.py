# Copyright (c) 2026 Michael Medek
"""The exact catenary through two anchors, its parameter solved for the design mid-span sag below the chord."""

from dataclasses import dataclass
from typing import Final

import numpy as np

from skicore.geo import F64

# ENG: Newton's method converges quadratically and its small-sag start 4 sag / sqrt(1 + r^2) lies within 0.48 % of the
# root for every design sag up to 0.06 and any chord slope r (worst on a level span at sag 0.06), so three steps reach
# double precision (0.5 % -> 1e-5 -> 1e-10 -> 1e-16).
SAG_NEWTON_STEPS: Final = 3


@dataclass(frozen=True)
class Catenary:
    """The curve z(x) = z_c + a cosh((x - x_m) / a)."""

    a: float
    x_m: float
    z_c: float

    def z(self, *, x: F64) -> F64:
        """Height of the curve at x.

        Args:
            x: Positions along the span, m.

        Returns:
            The heights, m.
        """
        return height(a=np.asarray(self.a), x_m=np.asarray(self.x_m), z_c=np.asarray(self.z_c), x=np.asarray(x))


def height(*, a: F64, x_m: F64, z_c: F64, x: F64) -> F64:
    """Vectorised height z_c + a cosh((x - x_m) / a) of catenaries at x, each position on its own curve.

    Args:
        a: The parameter of each position's curve, m.
        x_m: Its vertex position, m.
        z_c: Its vertex height offset, m.
        x: The positions along the spans, m.
    """
    return np.asarray(z_c + a * np.cosh((x - x_m) / a))


def _half_angle(*, r: F64, sag: float) -> F64:
    """The root t = L / 2a of (cosh t - 1) / t * sqrt(1 + (r t / sinh t)^2) = 2 sag, the mid-span sag over L / 2.

    Args:
        r: The chord slope (z1 - z0) / L of each span.
        sag: Design mid-span sag below the chord as a share of the span.
    """
    t = 4.0 * sag / np.sqrt(1.0 + r**2)  # the small-sag limit
    for _ in range(SAG_NEWTON_STEPS):
        sh, ch = np.sinh(t), np.cosh(t)
        q = t / sh
        root = np.sqrt(1.0 + (r * q) ** 2)
        lead = (ch - 1.0) / t
        d_lead = (sh - lead) / t
        d_root = r**2 * q * (sh - t * ch) / (sh**2 * root)
        t -= (lead * root - 2.0 * sag) / (d_lead * root + lead * d_root)
    return np.asarray(t)


def params(*, x0: F64, z0: F64, x1: F64, z1: F64, sag: float) -> tuple[F64, F64, F64]:
    """Vectorised (a, x_m, z_c) of catenaries through (x0, z0) and (x1, z1) whose mid-span sag below the chord is sag L.

    Args:
        x0: First anchor positions, m.
        z0: First anchor heights, m.
        x1: Second anchor positions, m.
        z1: Second anchor heights, m.
        sag: Design mid-span sag below the chord as a share of the span.

    Returns:
        The parameter, vertex position and vertex height offset of each span, m.
    """
    span = np.asarray(x1) - np.asarray(x0)
    r = (np.asarray(z1) - np.asarray(z0)) / span
    t = _half_angle(r=r, sag=sag)
    a = span / (2.0 * t)
    x_m = x0 + span / 2 - a * np.arcsinh(r * t / np.sinh(t))
    z_c = z0 - a * np.cosh((x0 - x_m) / a)
    return np.asarray(a), np.asarray(x_m), np.asarray(z_c)


def fit(*, x0: float, z0: float, x1: float, z1: float, sag: float) -> Catenary:
    """The catenary through (x0, z0) and (x1, z1) with the design mid-span sag below the chord.

    Args:
        x0: First anchor position, m.
        z0: First anchor height, m.
        x1: Second anchor position, m.
        z1: Second anchor height, m.
        sag: Design mid-span sag below the chord as a share of the span.
    """
    a, x_m, z_c = params(x0=np.asarray(x0), z0=np.asarray(z0), x1=np.asarray(x1), z1=np.asarray(z1), sag=sag)
    return Catenary(a=float(a), x_m=float(x_m), z_c=float(z_c))
