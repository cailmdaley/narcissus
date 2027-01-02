"""Physical close companions for simulated galaxy catalogues.

Moves existing galaxies from the same narrow redshift slice next to brighter hosts so that
small-scale (0.3 to 4 arcsec) pair counts match Euclid Q1 and Hubble COSMOS while conserving
magnitude number counts exactly. Placed companions receive a realistic physical pairwise
velocity offset (default 300 km/s) so they belong to the same group and shear coherently
under `narcissus.images.pairing.shear_in_groups`.

Default parameters were fitted to five Euclid Q1 tiles (model-fit fluxes, completeness-clean
bins: theta >= 1.25" for dm < 1 mag and theta >= 2.0" for dm >= 1 mag) and validated blind on
four held-out Euclid Q1 tiles and Hubble COSMOS (Zurich catalogue).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "DEFAULT_COMPANION_MODEL",
    "CompanionModel",
    "companion_excess",
    "place_companions",
]

# Light speed [km/s] for converting pairwise velocity dispersion to dz / (1 + z).
_C_KMS: float = 299_792.458


# @sc [decision:images_and_psf.close_companions]
@dataclass(frozen=True)
class CompanionModel:
    """Parametric model of physical close-pair excess beyond the baseline catalogue.

    Attributes
    ----------
    log_amp : tuple[float, float, float, float]
        Log excess amplitude at ``theta = 2"``, ``m_host = 23.5`` for magnitude-difference
        nodes ``dm = (0.25, 0.75, 1.4, 2.1)`` mag.
    gamma_eq : float
        Radial power-law slope for like-bright pairs (``dm <= 0.5``).
    gamma_uneq : float
        Radial power-law slope for unequal pairs (``dm >= 1.5``).
    beta_mag : float
        Host-magnitude scaling ``10**(-beta_mag * (clip(m_host, 22, 25) - 23.5))``.
    theta_core : float
        Physical inner softening core [arcsec] preventing divergence below 1 arcsec.
    theta_min, theta_max : float
        Placement separation range [arcsec].
    placement_scale : float
        Global calibration factor correcting for multi-companion / neighbor cascade.
    sigma_v_kms : float
        Pairwise line-of-sight velocity dispersion [km/s] for placed physical companions.
    dz_slice : float
        Half-width in ``|dz| / (1 + z)`` of the donor redshift slice.
    """

    log_amp: tuple[float, float, float, float] = (-1.030, -1.463, -2.276, -2.919)
    gamma_eq: float = 2.445
    gamma_uneq: float = 2.127
    beta_mag: float = 0.433
    theta_core: float = 0.50
    theta_min: float = 0.30
    theta_max: float = 4.00
    placement_scale: float = 0.75
    sigma_v_kms: float = 300.0
    dz_slice: float = 0.03


DEFAULT_COMPANION_MODEL = CompanionModel()
_DM_NODES = np.array([0.25, 0.75, 1.4, 2.1], dtype=np.float64)


def _radial_profile(theta: np.ndarray, gamma: np.ndarray | float, theta_core: float) -> np.ndarray:
    """Softened angular profile normalized to unity at ``theta = 2.0`` arcsec."""
    return np.asarray(
        ((theta * theta + theta_core * theta_core) / (4.0 + theta_core * theta_core)) ** (-0.5 * gamma),
        dtype=np.float64,
    )


def companion_excess(
    m_host: np.ndarray | float,
    dmag: np.ndarray | float,
    theta: np.ndarray | float,
    model: CompanionModel = DEFAULT_COMPANION_MODEL,
) -> np.ndarray:
    """Expected physical pair excess over chance (beyond baseline) at ``(m_host, dmag, theta)``."""
    m_arr = np.asarray(m_host, dtype=np.float64)
    dm_arr = np.asarray(dmag, dtype=np.float64)
    th_arr = np.asarray(theta, dtype=np.float64)
    log_a = np.interp(dm_arr, _DM_NODES, np.asarray(model.log_amp, dtype=np.float64))
    w_uneq = np.clip((dm_arr - 0.5) / 1.0, 0.0, 1.0)
    gamma = (1.0 - w_uneq) * model.gamma_eq + w_uneq * model.gamma_uneq
    m_eff = np.clip(m_arr, 22.0, 25.0) - 23.5
    return np.asarray(
        np.exp(log_a) * _radial_profile(th_arr, gamma, model.theta_core) * (10.0 ** (-model.beta_mag * m_eff)),
        dtype=np.float64,
    )


def place_companions(
    x: np.ndarray,
    y: np.ndarray,
    mag: np.ndarray,
    z: np.ndarray,
    rng: np.random.Generator,
    *,
    model: CompanionModel = DEFAULT_COMPANION_MODEL,
    faint_limit: float = 26.0,
    area_arcsec2: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Move galaxies from the same redshift slice next to brighter hosts to add physical pairs.

    Number counts as a function of magnitude are conserved identically (no galaxies are added
    or removed). Placed companions are drawn from ``|z - z_host| < model.dz_slice * (1 + z_host)``
    and assigned ``z_host + Normal(0, (sigma_v_kms / c) * (1 + z_host))``.

    Parameters
    ----------
    x, y : np.ndarray
        Galaxy positions [arcsec] on the tangent plane.
    mag : np.ndarray
        Reference-band (e.g. ``r``) apparent magnitudes.
    z : np.ndarray
        True galaxy redshifts.
    rng : np.random.Generator
        Random number generator.
    model : CompanionModel, optional
        Fitted excess pair model.
    faint_limit : float, optional
        Faintest magnitude of companions to place.
    area_arcsec2 : float, optional
        Survey area [arcsec^2]; defaults to bounding box ``ptp(x) * ptp(y)``. Pass explicitly
        for non-rectangular footprints (a bounding box can overestimate occupied area by >10%).

    Returns
    -------
    x_out, y_out, z_out : np.ndarray
        Updated positions [arcsec] and redshifts.
    moved_idx, host_idx : np.ndarray
        Integer indices of moved companion galaxies and their hosts.
    """
    x_in = np.asarray(x, dtype=np.float64)
    y_in = np.asarray(y, dtype=np.float64)
    r = np.asarray(mag, dtype=np.float64)
    z_in = np.asarray(z, dtype=np.float64)
    n_gal = len(r)

    x_out = x_in.copy()
    y_out = y_in.copy()
    z_out = z_in.copy()
    if n_gal < 2:
        empty = np.empty(0, dtype=np.int64)
        return x_out, y_out, z_out, empty, empty

    area = float(np.ptp(x_in) * np.ptp(y_in)) if area_arcsec2 is None else float(area_arcsec2)
    if area <= 0.0:
        empty = np.empty(0, dtype=np.int64)
        return x_out, y_out, z_out, empty, empty

    mb = np.arange(17.0, faint_limit + 0.01, 0.25)
    dens = np.histogram(r, mb)[0] / area
    mc = mb[:-1] + 0.125

    tb = np.geomspace(model.theta_min, model.theta_max, 200)
    tm = np.sqrt(tb[1:] * tb[:-1])
    ring = np.pi * np.diff(tb * tb)
    p_eq = ring * _radial_profile(tm, model.gamma_eq, model.theta_core)
    p_un = ring * _radial_profile(tm, model.gamma_uneq, model.theta_core)
    int_eq, int_un = float(p_eq.sum()), float(p_un.sum())
    cdf_eq = np.cumsum(p_eq / int_eq)
    cdf_un = np.cumsum(p_un / int_un)

    hosts_list, bins_list, uneq_list = [], [], []
    for q in range(len(mc)):
        if dens[q] <= 0.0:
            continue
        k = np.flatnonzero((r < mc[q] + 0.125) & (r > mc[q] - 2.5))
        if len(k) == 0:
            continue
        in_same_bin = r[k] >= mc[q] - 0.125
        dm = np.maximum(mc[q] - r[k], 0.05)
        w_u = np.clip((dm - 0.5) / 1.0, 0.0, 1.0)
        area_int = (1.0 - w_u) * int_eq + w_u * int_un
        lam = model.placement_scale * dens[q] * companion_excess(r[k], dm, 2.0, model) * area_int
        lam = np.where(in_same_bin, 0.5 * lam, lam)
        cnt = rng.poisson(np.maximum(lam, 0.0))
        h = np.repeat(k, cnt)
        if len(h):
            hosts_list.append(h)
            bins_list.append(np.full(len(h), q, dtype=np.int64))
            uneq_list.append(np.repeat(w_u > 0.5, cnt))

    if not hosts_list:
        empty = np.empty(0, dtype=np.int64)
        return x_out, y_out, z_out, empty, empty

    h_all = np.concatenate(hosts_list)
    q_all = np.concatenate(bins_list)
    u_all = np.concatenate(uneq_list)
    order = rng.permutation(len(h_all))
    h_all, q_all, u_all = h_all[order], q_all[order], u_all[order]

    bin_idx = np.digitize(r, mb) - 1
    busy = np.zeros(n_gal, dtype=bool)
    busy[h_all] = True

    lists = []
    z_lists = []
    for kb in range(len(mc)):
        j = np.flatnonzero(bin_idx == kb)
        js = j[np.argsort(z_in[j])]
        lists.append(js)
        z_lists.append(z_in[js])

    moved_idx, host_idx = [], []
    sig_dz = model.sigma_v_kms / _C_KMS
    for a, kb, is_uneq in zip(h_all, q_all, u_all):
        L = lists[kb]
        if len(L) == 0:
            continue
        dz_win = model.dz_slice * (1.0 + z_in[a])
        lo, hi = np.searchsorted(z_lists[kb], [z_in[a] - dz_win, z_in[a] + dz_win])
        cand = L[lo:hi]
        cand = cand[~busy[cand]]
        if len(cand) == 0:
            continue
        c = int(cand[rng.integers(len(cand))])
        busy[c] = True
        cdf = cdf_un if is_uneq else cdf_eq
        t_sep = float(tm[min(int(np.searchsorted(cdf, rng.uniform())), len(tm) - 1)])
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        x_out[c] = x_in[a] + t_sep * np.cos(phi)
        y_out[c] = y_in[a] + t_sep * np.sin(phi)
        z_out[c] = max(0.005, float(z_in[a] + rng.normal(0.0, sig_dz * (1.0 + z_in[a]))))
        moved_idx.append(c)
        host_idx.append(int(a))

    return (
        x_out,
        y_out,
        z_out,
        np.asarray(moved_idx, dtype=np.int64),
        np.asarray(host_idx, dtype=np.int64),
    )
