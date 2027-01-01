"""Five-band wiring for physical close companions (`narcissus.images.companions`).

Applies `place_companions` to the square SKiLLS tangent-plane patch right after deep-count
remapping and before `near_exposures`, conserving magnitude number counts while giving
physical companions realistic pairwise velocity offsets (`sigma_v_kms = 300 km/s`) so they
fall into the same shear group and receive redshift-consistent colors and Galactic dust.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from narcissus.images.companions import (
    DEFAULT_COMPANION_MODEL,
    CompanionModel,
    place_companions,
)

__all__ = ["apply_five_band_companions", "resolve_companion_model"]


def resolve_companion_model(
    companions: bool | CompanionModel | dict[str, Any] = False,
) -> CompanionModel | None:
    """Resolve a ``companions`` flag or specification into a `CompanionModel` or ``None``."""
    if not companions:
        return None
    if isinstance(companions, CompanionModel):
        return companions
    if isinstance(companions, bool):
        return DEFAULT_COMPANION_MODEL
    if isinstance(companions, dict):
        return CompanionModel(**companions)
    raise TypeError(f"companions must be bool, CompanionModel, or dict; got {type(companions).__name__}")


def apply_five_band_companions(
    galaxies: dict[str, np.ndarray],
    x_deg: np.ndarray,
    y_deg: np.ndarray,
    rng: np.random.Generator,
    *,
    model: CompanionModel = DEFAULT_COMPANION_MODEL,
    faint_limit: float = 26.0,
    area_arcsec2: float | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Place physical close companions on a tangent-plane patch in degrees.

    Parameters
    ----------
    galaxies : dict[str, np.ndarray]
        SKiLLS galaxy dictionary containing at least ``"MAG"`` and ``"Z"``.
    x_deg, y_deg : np.ndarray
        Tangent-plane positions [deg] (e.g. the square ``[-half, half]`` patch from
        `read_skills` / `like_deep_counts` before `near_exposures`).
    rng : np.random.Generator
        Dedicated random number generator so stars, sky noise, and deep-count draws stay
        identical to a baseline run without companions.
    model : CompanionModel, optional
        Parametric companion excess model (`DEFAULT_COMPANION_MODEL` by default).
    faint_limit : float, optional
        Faintest companion magnitude to place (default ``26.0``).
    area_arcsec2 : float, optional
        Occupied patch area [arcsec^2]; defaults to the patch bounding box ``ptp(x) * ptp(y)``,
        which is exact on the pre-cut square patch.

    Returns
    -------
    galaxies_out : dict[str, np.ndarray]
        Shallow copy of ``galaxies`` with updated ``"Z"`` for moved companions.
    x_out_deg, y_out_deg : np.ndarray
        Updated tangent-plane positions [deg].
    moved_idx, host_idx : np.ndarray
        Integer indices of moved companions and their hosts.
    """
    x_arcsec = np.asarray(x_deg, dtype=np.float64) * 3600.0
    y_arcsec = np.asarray(y_deg, dtype=np.float64) * 3600.0
    x_new, y_new, z_new, moved_idx, host_idx = place_companions(
        x_arcsec,
        y_arcsec,
        galaxies["MAG"],
        galaxies["Z"],
        rng,
        model=model,
        faint_limit=faint_limit,
        area_arcsec2=area_arcsec2,
    )
    out = dict(galaxies)
    out["Z"] = z_new.astype(galaxies["Z"].dtype, copy=False)
    return out, x_new / 3600.0, y_new / 3600.0, moved_idx, host_idx
