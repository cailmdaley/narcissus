"""True neighbours of a detected source, and whether each was detected separately.

- `companion_census`: every truth companion of every detected object, with its separation, flux
  ratio and whether it was detected separately.
- `expected_companions`: the number of such companions that unclustered sources would give.

Not differentiable: pair finding is discrete.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from narcissus.contracts import MatchedTable, TruthCatalog

from .match import _arcsec_to_chord, _chord_to_arcsec, _extract_truth_flux, _radec_to_xyz

__all__ = ["CompanionCensus", "companion_census", "expected_companions"]


class CompanionCensus(NamedTuple):
    """Pairs of a detected truth object (primary) and another truth object near it (companion).

    Attributes
    ----------
    primary, companion
        Row indices into the truth catalogue, one entry per pair, `(P,)`.
    separation
        Angular separation [arcsec].
    flux_ratio
        Companion flux over primary flux, both lensed.
    deblended
        Whether the companion has a detection of its own.
    """

    primary: np.ndarray
    companion: np.ndarray
    separation: np.ndarray
    flux_ratio: np.ndarray
    deblended: np.ndarray


def companion_census(
    truth: TruthCatalog,
    matched: MatchedTable,
    *,
    band: str,
    max_sep_arcsec: float,
    min_flux_ratio: float,
) -> CompanionCensus:
    """List the truth companions of every detected object, and whether each was deblended.

    An object counts as detected when `match` gave it a detection as that detection's best truth
    entry. A companion without one, next to a primary with one, is an undeblended companion: its
    light is in the primary's measurement and nothing in the measured catalogue says so. A
    companion near two detected objects is listed under both.

    Parameters
    ----------
    truth
        The injected or simulated objects.
    matched
        `match(truth, measured)`, in the same row order. Rows that were not injected are ignored.
    band
        Band of the flux ratio.
    max_sep_arcsec
        Largest separation of a pair.
    min_flux_ratio
        Smallest companion-to-primary flux ratio of a pair.
    """
    rows = np.flatnonzero(matched["injected"])
    xyz = _radec_to_xyz(truth["ra"][rows], truth["dec"][rows])
    flux = _extract_truth_flux(truth, band)[rows]
    detected = (matched["detected"] & matched["is_unique_truth_entry"])[rows]

    pairs = cKDTree(xyz).query_pairs(_arcsec_to_chord(max_sep_arcsec), output_type="ndarray")
    primary, companion = np.concatenate([pairs, pairs[:, ::-1]]).T
    keep = detected[primary] & (flux[companion] >= min_flux_ratio * flux[primary])
    primary, companion = primary[keep], companion[keep]
    return CompanionCensus(
        primary=rows[primary],
        companion=rows[companion],
        separation=_chord_to_arcsec(np.linalg.norm(xyz[primary] - xyz[companion], axis=1)),
        flux_ratio=flux[companion] / flux[primary],
        deblended=detected[companion],
    )


def expected_companions(
    flux: np.ndarray | Sequence[float],
    flux_all: np.ndarray | Sequence[float],
    area_arcsec2: float,
    *,
    max_sep_arcsec: float,
    min_flux_ratio: float,
) -> np.ndarray:
    """Mean number of companions of each object if sources were placed at random on the sky.

    `lambda_i = pi max_sep^2 n(f >= min_flux_ratio f_i)`, with `n` the surface density of
    `flux_all`. An object then has at least one companion with probability `1 - exp(-lambda_i)`.

    Parameters
    ----------
    flux
        Fluxes of the primaries, `(N,)`.
    flux_all
        Fluxes of every source in the field, in the same units.
    area_arcsec2
        Area the sources of `flux_all` cover.
    max_sep_arcsec, min_flux_ratio
        Pair definition, as in `companion_census`.
    """
    flux_all = np.sort(flux_all)
    n_brighter = len(flux_all) - np.searchsorted(flux_all, min_flux_ratio * np.asarray(flux), side="left")
    return np.pi * max_sep_arcsec**2 * n_brighter / area_arcsec2
