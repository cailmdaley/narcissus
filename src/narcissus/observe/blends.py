"""Merge the galaxies of a catalogue that a ground-based image cannot separate.

A lightcone gives every galaxy its own row. An image does not: a faint galaxy close to a brighter one stays inside the
brighter one's detection, takes away its own row, and leaves its light, its colors, and part of its shear there.

- `split_probability`: how often a companion gets a detection of its own.
- `merge_unresolved`: for every galaxy, the row of the detection that holds it.
- `merged_sum`, `merged_mean`: what each detection holds, summed or weighted by light.

Not differentiable: which galaxies merge is discrete. The rule merges; it does not decide which companions noise hides, so cut
the catalog at the survey's depth before or after.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["DETECTION_FILTER", "SplitModel", "SEP_UNIONS", "split_probability", "merge_unresolved", "merged_sum", "merged_mean"]


# @sc [decision:observe_and_transfer.unresolved_blend_rule]
DETECTION_FILTER = 0.6
"""FWHM [arcsec] of the Gaussian that UNIONS's detection smooths images with: 3 pixels. It blurs as the seeing does."""


class SplitModel(NamedTuple):
    """Separation at which a companion is split off, over the blurred size of the brighter galaxy.

    The blurred size is ``sqrt(psf_fwhm^2 + DETECTION_FILTER^2 + (size hlr)^2)``. Half of the companions ``dmag`` magnitudes
    fainter are split at ``half exp(slope dmag + faint (mag - 23))`` blurred sizes, with ``mag`` the companion's, and ``width``
    is the scale of the logistic rise around it in the log of separation.
    """

    half: float
    slope: float
    width: float
    size: float
    faint: float


# @sc [decision:observe_and_transfer.unresolved_blend_rule]
SEP_UNIONS = SplitModel(half=1.511, slope=0.227, width=0.104, size=0.108, faint=-0.085)
"""Fitted to 20,000 pairs of r = 20 to 24.5 drawn at UNIONS depth and found with SEP at UNIONS's settings (`validation/blends/pairs.py`)."""


def split_probability(separation, mag, dmag, hlr, psf_fwhm, model: SplitModel = SEP_UNIONS) -> np.ndarray:
    """Probability that a companion of AB magnitude ``mag`` at ``separation`` [arcsec] has its own detection.

    It is ``dmag >= 0`` magnitudes fainter than the brighter galaxy, whose half-light radius is ``hlr``. ``hlr`` and the seeing
    ``psf_fwhm`` are in arcsec."""
    blurred = np.sqrt(np.square(psf_fwhm) + DETECTION_FILTER**2 + np.square(model.size * np.asarray(hlr)))
    shift = model.slope * np.asarray(dmag) + model.faint * (np.asarray(mag) - 23)
    t = (np.log(np.maximum(separation, 1e-6) / blurred / model.half) - shift) / model.width
    return np.asarray(1 / (1 + np.exp(-np.clip(t, -60, 60))))


def _unit(ra, dec) -> np.ndarray:
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def merge_unresolved(ra, dec, mag, hlr, psf_fwhm, rng: np.random.Generator, model: SplitModel = SEP_UNIONS, *, radius: float = 4.0) -> np.ndarray:
    """Row of the galaxy whose detection holds each galaxy, ``(N,)``. A galaxy with its own detection holds itself.

    Galaxies are visited from bright to faint. One that already lies in a brighter detection holds nothing; any other takes
    each fainter galaxy within ``radius`` that `split_probability` does not split off, so no galaxy is held twice and
    faint galaxies do not chain bright ones together.

    Parameters
    ----------
    ra, dec
        Positions in degrees.
    mag
        AB magnitude in the detection band.
    hlr
        Half-light radii in arcsec.
    psf_fwhm
        Seeing in arcsec: one number, or one per galaxy for seeing that varies over the sky.
    """
    mag, hlr = np.asarray(mag, float), np.asarray(hlr, float)
    seeing = np.broadcast_to(np.asarray(psf_fwhm, float), mag.shape)
    xyz = _unit(ra, dec)
    pairs = cKDTree(xyz).query_pairs(2 * np.sin(np.radians(radius / 3600) / 2), output_type="ndarray")
    swap = mag[pairs[:, 0]] > mag[pairs[:, 1]]
    pairs[swap] = pairs[swap, ::-1]
    bright, faint = pairs.T
    separation = np.degrees(2 * np.arcsin(np.linalg.norm(xyz[bright] - xyz[faint], axis=1) / 2)) * 3600
    split = split_probability(separation, mag[faint], mag[faint] - mag[bright], hlr[bright], seeing[bright], model)
    merged = rng.random(len(split)) > split
    bright, faint = bright[merged], faint[merged]
    order = np.lexsort((separation[merged], mag[bright]))
    host = np.arange(len(mag))
    for b, f in zip(bright[order].tolist(), faint[order].tolist()):
        if host[b] == b and host[f] == f:
            host[f] = b
    return host


def merged_sum(host: np.ndarray, values) -> np.ndarray:
    """Sum of ``values`` ``(N, ...)`` over what each detection holds: the detection's row has the sum, other rows zero."""
    values = np.asarray(values, float)
    out = np.zeros_like(values)
    np.add.at(out, host, values)
    return out


def merged_mean(host: np.ndarray, flux, values) -> np.ndarray:
    """Mean of ``values`` ``(N, ...)`` over what each detection holds, weighted by ``flux``. Other rows are NaN."""
    values, flux = np.asarray(values, float), np.asarray(flux, float)
    weight = flux.reshape(-1, *[1] * (values.ndim - 1))
    total = merged_sum(host, flux).reshape(weight.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, merged_sum(host, weight * values) / total, np.nan)
