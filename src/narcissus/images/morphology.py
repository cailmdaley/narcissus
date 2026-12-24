"""Two-component bulge-plus-disk galaxy morphology with wavelength-dependent bulge fractions.

Splits a single-Sérsic galaxy into a smaller, rounder, redder bulge and a larger, flatter,
bluer disk while conserving the galaxy's total flux in every band and approximately
preserving its effective size and ellipticity in the reference ``r`` band. Both components
share the galaxy's position angle and experience the same cosmic shear.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

__all__ = [
    "BULGE_DISK_COLOR_OFFSETS",
    "band_bulge_fraction",
    "bulge_disk_parameters",
    "shear_ellipticity",
]

# @sc [decision:images_and_psf.bulge_disk_morphology]
# Bulge minus disk color offset ``(m_band - m_r)_bulge - (m_band - m_r)_disk`` [mag].
# Positive in u, g (bulge fainter relative to disk in blue bands); negative in i, z (bulge redder).
BULGE_DISK_COLOR_OFFSETS: dict[str, float] = {
    "u": 1.00,
    "g": 0.55,
    "r": 0.00,
    "i": -0.20,
    "z": -0.35,
}


# @sc [decision:images_and_psf.bulge_disk_morphology]
def bulge_disk_parameters(
    hlr: np.ndarray,
    sersic_n: np.ndarray,
    q: np.ndarray,
    pa_deg: np.ndarray,
    *,
    size_ratio: float = 0.50,
    bulge_thickness: float = 0.65,
    disk_thickness: float = 0.20,
    min_bulge_frac: float = 0.10,
    max_bulge_frac: float = 0.90,
    min_bulge_n: float = 2.5,
    max_bulge_n: float = 4.5,
) -> dict[str, np.ndarray]:
    """Decompose single-Sérsic galaxies into a redder, rounder bulge and a bluer, flatter disk.

    Parameters
    ----------
    hlr : np.ndarray
        Reference ``r``-band half-light radius [arcsec].
    sersic_n : np.ndarray
        Single-Sérsic index of each galaxy.
    q : np.ndarray
        Projected axis ratio ``b / a`` in ``(0, 1]``.
    pa_deg : np.ndarray
        Position angle [deg] of the major axis, matching `truth.py`.
    size_ratio : float, optional
        Ratio ``bulge_hlr / disk_hlr``.
    bulge_thickness, disk_thickness : float, optional
        Intrinsic 3D oblate thickness ``c / a`` of the bulge and disk.
    min_bulge_frac, max_bulge_frac : float, optional
        Reference ``r``-band bulge-to-total fraction bounds across ``sersic_n in [0.6, 4.5]``.
    min_bulge_n, max_bulge_n : float, optional
        Bounds on the bulge Sérsic index.

    Returns
    -------
    dict[str, np.ndarray]
        ``bulge_frac_r``, ``bulge_hlr``, ``disk_hlr``, ``bulge_n``, ``disk_n``,
        ``bulge_e1``, ``bulge_e2``, ``disk_e1``, ``disk_e2``.
    """
    hlr_a = np.asarray(hlr, dtype=np.float64)
    n_a = np.asarray(sersic_n, dtype=np.float64)
    q_a = np.clip(np.asarray(q, dtype=np.float64), 0.05, 1.0)
    ang = np.radians(2.0 * np.asarray(pa_deg, dtype=np.float64))
    c2, s2 = np.cos(ang), np.sin(ang)

    # Smooth r-band bulge fraction from Sérsic index.
    t = (np.log(np.clip(n_a, 0.5, 5.0)) - np.log(0.6)) / (np.log(4.5) - np.log(0.6))
    bulge_frac_r = np.clip(min_bulge_frac + (max_bulge_frac - min_bulge_frac) * t, 0.0, 1.0)

    # Preserve r-band second-moment area: hlr^2 = f_r * hlr_b^2 + (1 - f_r) * hlr_d^2.
    disk_hlr = hlr_a / np.sqrt((1.0 - bulge_frac_r) + bulge_frac_r * size_ratio * size_ratio)
    bulge_hlr = size_ratio * disk_hlr

    disk_n = np.clip(n_a, 0.5, 1.0)
    bulge_n = np.clip(np.maximum(n_a, min_bulge_n), min_bulge_n, max_bulge_n)

    # Inclination-coupled oblate bulge axis ratio; bulge-dominated early types keep q_a.
    cos2_i = np.clip((q_a * q_a - disk_thickness**2) / (1.0 - disk_thickness**2), 0.0, 1.0)
    q_bulge_obl = np.sqrt(bulge_thickness**2 + (1.0 - bulge_thickness**2) * cos2_i)
    w_ell = bulge_frac_r * bulge_frac_r
    q_bulge = (1.0 - w_ell) * q_bulge_obl + w_ell * q_a

    e_cat = (1.0 - q_a) / (1.0 + q_a)
    e_bulge = (1.0 - q_bulge) / (1.0 + q_bulge)
    # Match r-band flux-weighted ellipticity: f_r * e_bulge + (1 - f_r) * e_disk = e_cat.
    e_disk = np.where(
        bulge_frac_r < 0.99,
        np.clip((e_cat - bulge_frac_r * e_bulge) / np.maximum(1.0 - bulge_frac_r, 1e-3), 0.0, 0.88),
        e_cat,
    )

    return dict(
        bulge_frac_r=bulge_frac_r,
        bulge_hlr=bulge_hlr,
        disk_hlr=disk_hlr,
        bulge_n=bulge_n,
        disk_n=disk_n,
        bulge_e1=e_bulge * c2,
        bulge_e2=e_bulge * s2,
        disk_e1=e_disk * c2,
        disk_e2=e_disk * s2,
    )


def band_bulge_fraction(
    bulge_frac_r: np.ndarray,
    band: str,
    color_offsets: Mapping[str, float] = BULGE_DISK_COLOR_OFFSETS,
) -> np.ndarray:
    """Bulge flux fraction ``B/T`` in ``band``, conserving total galaxy flux in every band."""
    fr = np.clip(np.asarray(bulge_frac_r, dtype=np.float64), 0.0, 1.0)
    delta_mag = float(color_offsets[band])
    if delta_mag == 0.0:
        return fr
    scale = 10.0 ** (-0.4 * delta_mag)
    num = fr * scale
    return num / (num + (1.0 - fr))


def shear_ellipticity(
    e1: np.ndarray,
    e2: np.ndarray,
    g1: np.ndarray | float,
    g2: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose reduced shear ``(g1, g2)`` onto intrinsic reduced ellipticity ``(e1, e2)``."""
    e = np.asarray(e1, dtype=np.float64) + 1j * np.asarray(e2, dtype=np.float64)
    g = np.asarray(g1, dtype=np.float64) + 1j * np.asarray(g2, dtype=np.float64)
    out = (e + g) / (1.0 + np.conj(g) * e)
    return out.real, out.imag
