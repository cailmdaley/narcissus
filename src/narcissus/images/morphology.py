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


# Share of the ``r`` light in the bulge, by the galaxy's Sérsic index: a single-Sérsic fit to the drawn bulge plus
# disk, seen with Euclid's PSF, returns that index. A galaxy of index 1 or less is a disk alone, and an index 4 or
# higher elliptical is a pure spheroid.
# @sc [decision:images_and_psf.bulge_disk_morphology]
BULGE_SHARE: dict[float, float] = {1.0: 0.0, 1.25: 0.12, 1.5: 0.22, 2.0: 0.41, 2.5: 0.62, 3.0: 0.82, 4.0: 1.00}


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
    min_bulge_n: float = 2.5,
    max_bulge_n: float = 6.2,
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
    q_a = np.clip(np.asarray(q, dtype=np.float64), 0.04, 1.0)
    ang = np.radians(2.0 * np.asarray(pa_deg, dtype=np.float64))
    c2, s2 = np.cos(ang), np.sin(ang)

    bulge_frac_r = np.interp(n_a, list(BULGE_SHARE), list(BULGE_SHARE.values()))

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
    # Match r-band second-moment-weighted ellipticity: w_b * e_bulge + (1 - w_b) * e_disk = e_cat,
    # where the bulge carries size_ratio^2 of the disk's second-moment area per unit flux.
    r2 = size_ratio * size_ratio
    w_b = bulge_frac_r * r2 / (bulge_frac_r * r2 + (1.0 - bulge_frac_r))
    e_disk = np.where(
        bulge_frac_r < 1.0 - 1e-6,
        np.clip((e_cat - w_b * e_bulge) / np.maximum(1.0 - w_b, 1e-6), 0.0, 0.93),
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
