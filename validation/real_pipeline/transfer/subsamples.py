"""Twenty fixed observable-cut subsamples for Track M closure testing (Item 3).

Committed before any shear-bias model is fitted. Every subsample is defined
strictly from single-branch observables allowed by ``schema.BRANCH_OBSERVABLE_KEYS``
and wraps the release DES weight candidate so the referee's ``score_candidate``
evaluates the exact sheared-arm metacalibration m (including full per-branch
selection response) on each subsample.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from ..baselines import DESWeightTable
from ..scorer import metacal_select, preselect_mask


@dataclass(frozen=True)
class SubsampleSpec:
    """One fixed observable-cut subsample definition."""

    name: str
    category: str
    description: str
    mask_fn: Callable[[Mapping[str, np.ndarray]], np.ndarray]
    required_columns: tuple[str, ...] = ()
    uses_neighbours: bool = False


def _m_snr_10_15(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    snr = np.asarray(obs["snr"], dtype=np.float64)
    return (snr > 10.0) & (snr <= 15.0)


def _m_snr_15_30(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    snr = np.asarray(obs["snr"], dtype=np.float64)
    return (snr > 15.0) & (snr <= 30.0)


def _m_snr_gt_30(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    snr = np.asarray(obs["snr"], dtype=np.float64)
    return snr > 30.0


def _m_size_04_07(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    size = np.asarray(obs["size"], dtype=np.float64)
    return (size > 0.4) & (size <= 0.7)


def _m_size_07_15(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    size = np.asarray(obs["size"], dtype=np.float64)
    return (size > 0.7) & (size <= 1.5)


def _m_size_gt_15(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    size = np.asarray(obs["size"], dtype=np.float64)
    return size > 1.5


def _m_faint_compact(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    snr = np.asarray(obs["snr"], dtype=np.float64)
    size = np.asarray(obs["size"], dtype=np.float64)
    return (snr <= 18.0) & (size <= 0.8)


def _m_faint_extended(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    snr = np.asarray(obs["snr"], dtype=np.float64)
    size = np.asarray(obs["size"], dtype=np.float64)
    return (snr <= 18.0) & (size > 1.0)


def _m_bright_extended(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    snr = np.asarray(obs["snr"], dtype=np.float64)
    size = np.asarray(obs["size"], dtype=np.float64)
    return (snr > 30.0) & (size > 1.2)


def _m_mag_bright(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    mag = np.asarray(obs["MAG_AUTO"], dtype=np.float64)
    return np.isfinite(mag) & (mag < 22.5)


def _m_mag_faint(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    mag = np.asarray(obs["MAG_AUTO"], dtype=np.float64)
    return np.isfinite(mag) & (mag >= 24.0)


def _m_flux_radius_large(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    fr = np.asarray(obs["FLUX_RADIUS"], dtype=np.float64)
    return np.isfinite(fr) & (fr > 4.0)


def _m_aper_ratio_extended(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    fa = np.asarray(obs["FLUX_AUTO"], dtype=np.float64)
    fp = np.asarray(obs["FLUX_APER"], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = fa / fp
    return np.isfinite(ratio) & (fp > 0.0) & (ratio > 3.8)


def _m_neigh_close_3arcsec(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    d = np.asarray(obs["NEIGH_DIST_ARCSEC"], dtype=np.float64)
    return np.isfinite(d) & (d < 3.0)


def _m_neigh_bright_close(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    d = np.asarray(obs["NEIGH_DIST_ARCSEC"], dtype=np.float64)
    dm = np.asarray(obs["NEIGH_DMAG"], dtype=np.float64)
    return np.isfinite(d) & np.isfinite(dm) & (d < 5.0) & (dm < 0.0)


def _m_neigh_isolated_5arcsec(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    c5 = np.asarray(obs["NEIGH_COUNT_5ARCSEC"], dtype=np.int64)
    return c5 == 0


def _m_seeing_sharp(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    s = np.asarray(obs["TILE_SEEING_FWHM"], dtype=np.float64)
    return np.isfinite(s) & (s < 0.65)


def _m_seeing_broad(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    s = np.asarray(obs["TILE_SEEING_FWHM"], dtype=np.float64)
    return np.isfinite(s) & (s >= 0.75)


def _m_depth_shallow(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    dm = np.asarray(obs["TILE_DEPTH_MAG"], dtype=np.float64)
    return np.isfinite(dm) & (dm < 24.42)


def _m_density_crowded(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    dens = np.asarray(obs["TILE_DET_DENSITY"], dtype=np.float64)
    return np.isfinite(dens) & (dens >= 125_000.0)


SUBSAMPLE_SPECS: tuple[SubsampleSpec, ...] = (
    SubsampleSpec("snr_10_15", "snr", "10 < S/N <= 15", _m_snr_10_15),
    SubsampleSpec("snr_15_30", "snr", "15 < S/N <= 30", _m_snr_15_30),
    SubsampleSpec("snr_gt_30", "snr", "S/N > 30", _m_snr_gt_30),
    SubsampleSpec("size_04_07", "size", "0.4 < T/T_PSF <= 0.7", _m_size_04_07),
    SubsampleSpec("size_07_15", "size", "0.7 < T/T_PSF <= 1.5", _m_size_07_15),
    SubsampleSpec("size_gt_15", "size", "T/T_PSF > 1.5", _m_size_gt_15),
    SubsampleSpec("faint_compact", "snr_size", "S/N <= 18 and T/T_PSF <= 0.8", _m_faint_compact),
    SubsampleSpec("faint_extended", "snr_size", "S/N <= 18 and T/T_PSF > 1.0", _m_faint_extended),
    SubsampleSpec("bright_extended", "snr_size", "S/N > 30 and T/T_PSF > 1.2", _m_bright_extended),
    SubsampleSpec("mag_bright", "photometry", "MAG_AUTO < 22.5", _m_mag_bright, ("MAG_AUTO",)),
    SubsampleSpec("mag_faint", "photometry", "MAG_AUTO >= 24.0", _m_mag_faint, ("MAG_AUTO",)),
    SubsampleSpec("flux_radius_large", "morphology", "FLUX_RADIUS > 4.0 px", _m_flux_radius_large, ("FLUX_RADIUS",)),
    SubsampleSpec(
        "aper_ratio_extended",
        "morphology",
        "FLUX_AUTO / FLUX_APER > 3.8",
        _m_aper_ratio_extended,
        ("FLUX_AUTO", "FLUX_APER"),
    ),
    SubsampleSpec(
        "neigh_close_3arcsec",
        "neighbour",
        "NEIGH_DIST_ARCSEC < 3.0",
        _m_neigh_close_3arcsec,
        ("NEIGH_DIST_ARCSEC",),
        uses_neighbours=True,
    ),
    SubsampleSpec(
        "neigh_bright_close",
        "neighbour",
        "NEIGH_DIST_ARCSEC < 5.0 and NEIGH_DMAG < 0",
        _m_neigh_bright_close,
        ("NEIGH_DIST_ARCSEC", "NEIGH_DMAG"),
        uses_neighbours=True,
    ),
    SubsampleSpec(
        "neigh_isolated_5arcsec",
        "neighbour",
        "NEIGH_COUNT_5ARCSEC == 0",
        _m_neigh_isolated_5arcsec,
        ("NEIGH_COUNT_5ARCSEC",),
        uses_neighbours=True,
    ),
    SubsampleSpec(
        "seeing_sharp",
        "condition",
        "TILE_SEEING_FWHM < 0.65 arcsec",
        _m_seeing_sharp,
        ("TILE_SEEING_FWHM",),
    ),
    SubsampleSpec(
        "seeing_broad",
        "condition",
        "TILE_SEEING_FWHM >= 0.75 arcsec",
        _m_seeing_broad,
        ("TILE_SEEING_FWHM",),
    ),
    SubsampleSpec(
        "depth_shallow",
        "condition",
        "TILE_DEPTH_MAG < 24.42",
        _m_depth_shallow,
        ("TILE_DEPTH_MAG",),
    ),
    SubsampleSpec(
        "density_crowded",
        "condition",
        "TILE_DET_DENSITY >= 125000 deg^-2",
        _m_density_crowded,
        ("TILE_DET_DENSITY",),
    ),
)

assert len(SUBSAMPLE_SPECS) == 20


def make_subsample_candidate(
    des_table: DESWeightTable,
    spec: SubsampleSpec,
    *,
    sky_mask: str = "mask4",
):
    """Build a referee-compatible release-weighted candidate restricted to ``spec``."""

    def candidate(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        sel = (
            preselect_mask(obs, sky_mask=sky_mask)
            & metacal_select(obs, snr_min=10.0, snr_max=500.0, size_min=0.4, size_max=9.0)
            & spec.mask_fn(obs)
        )
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            w[sel] = des_table.evaluate(obs["snr"][sel], obs["size"][sel])
        return w

    candidate.name = f"sub_{spec.name}"  # type: ignore[attr-defined]
    candidate.required_columns = spec.required_columns  # type: ignore[attr-defined]
    candidate.params = {  # type: ignore[attr-defined]
        "subsample": spec.name,
        "description": spec.description,
        "sky_mask": sky_mask,
        "w_sum": float(des_table.w.sum()),
    }
    return candidate
