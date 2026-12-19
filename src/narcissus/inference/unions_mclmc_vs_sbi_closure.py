"""Field-level Bayesian MCLMC vs pseudo-C_ell vs beyond-2pt Flow SBI closure on UNIONS-mask S1-S4 shear fields.

Provides a matched, strictly synthetic forward-model benchmark built directly on
`narcissus.recipes.shear`, `narcissus.inference.sample`, and `narcissus.inference.fit_posterior`:

1. UNIONS northern-cap `f_sky ≈ 0.111` footprint mask (`dec >= 30 deg`, `|b_gal| >= 27.3 deg`)
   with realistic `S1-S4` tomographic `n(z)`, per-bin `n_eff`, `sigma_e`, and `(m_b, dz_b)`
   nuisance priors.
2. Three matched inference engines operating on the exact same mock shear maps `f_hat`:
   - Exact 2-point pseudo-`C_ell` Gaussian likelihood sampled with NUTS (`method="nuts"`).
   - Beyond-2pt (`C_ell` + multi-scale KS `kappa_E` moments & peak counts) conditional
     normalizing-flow SBI ensemble (`narcissus.inference.fit_posterior`).
   - Exact field-level Bayesian MCLMC (`narcissus.inference.sample(..., method="mclmc")`)
     jointly sampling `(omega_m, sigma_8, m_b, dz_b)` and all 3D matter field latents.
3. Calibration & stress diagnostics:
   - SBC marginal PIT ranks, 68%/95% coverage, 2D `(S_8, omega_m)` TARP expected coverage,
     and `(S_8, omega_m)` Figure of Merit (`FoM = 1 / sqrt(det Cov)`).
   - Model-misspecification stress injectors for unmodeled baryonic power suppression and
     additive spin-2 PSF residual (`alpha_PSF`, `M_31`).
   - Multi-resolution `nside` scaling law (`ESS/sec`, wall-clock per step, extrapolation to
     `nside=128-256`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import ducc0
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray
import numpy as np
import numpyro.distributions as dist
from scipy.stats import kstest

from ..cosmology import spectra, theory
from ..fields import alignments, lensing, lognormal, sht
from ..observe import analytic
from ..recipes import shear
from .posterior import Posterior, fit_posterior
from .sample import sample
from .transforms import unconstrain

__all__ = [
    "COSMO_FIXED",
    "UNIONS_S1_S4_NEFF_ARCMIN2",
    "UNIONS_S1_S4_SIGMA_E",
    "UNIONS_S1_S4_Z_CENTERS",
    "UNIONS_S1_S4_Z_WIDTHS",
    "UNIONS_M_PRIOR_STD",
    "UNIONS_DZ_PRIOR_STD",
    "OM_PRIOR",
    "S8_PRIOR",
    "build_unions_footprint_mask",
    "build_unions_s1_s4_cond",
    "extract_beyond2pt_summaries",
    "CalibratedPseudoClModel",
    "calibrate_pseudo_cl_model",
    "build_jitted_pseudo_cl_nuts",
    "run_pseudo_cl_nuts",
    "FlowSBIEnsemble",
    "train_beyond2pt_flow_sbi",
    "build_jitted_mclmc_runner",
    "run_field_level_mclmc",
    "simulate_misspecified_sky",
    "compute_fom",
    "compute_tarp_coverage",
    "compute_sbc_summary",
    "fit_nside_scaling_law",
]

COSMO_FIXED: dict[str, float] = {
    "omega_b": 0.049,
    "h": 0.674,
    "n_s": 0.965,
    "m_nu": 0.06,
}

# Realistic UNIONS S1-S4 tomographic bin specifications (synthetic mock setup only).
UNIONS_S1_S4_Z_CENTERS: tuple[float, ...] = (0.35, 0.56, 0.78, 1.08)
UNIONS_S1_S4_Z_WIDTHS: tuple[float, ...] = (0.12, 0.13, 0.15, 0.22)
UNIONS_S1_S4_NEFF_ARCMIN2: tuple[float, ...] = (2.10, 2.20, 2.10, 1.80)
UNIONS_S1_S4_SIGMA_E: tuple[float, ...] = (0.26, 0.27, 0.28, 0.29)
UNIONS_M_PRIOR_STD: float = 0.015
UNIONS_DZ_PRIOR_STD: float = 0.020

# Cosmological priors: (mean, std, low, high)
OM_PRIOR: tuple[float, float, float, float] = (0.315, 0.06, 0.15, 0.55)
S8_PRIOR: tuple[float, float, float, float] = (0.811, 0.09, 0.45, 1.25)

_FULL_SKY_ARCMIN2: float = 4.0 * math.pi * (180.0 * 60.0 / math.pi) ** 2
# J2000 North Galactic Pole coordinates (degrees)
_NGP_RA_RAD: float = math.radians(192.85948)
_NGP_DEC_RAD: float = math.radians(27.12825)


def build_unions_footprint_mask(
    nside: int,
    *,
    dec_min_deg: float = 30.0,
    abs_gal_b_min_deg: float = 27.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic UNIONS-like northern-cap + Galactic-cut HEALPix mask (`f_sky ≈ 0.111`).

    Returns `(mask_bool, obs_pix)` in RING ordering.
    """
    nside_i = int(nside)
    npix = sht.nside2npix(nside_i)
    ang = ducc0.healpix.Healpix_Base(nside_i, "RING").pix2ang(np.arange(npix))
    dec = 0.5 * math.pi - ang[:, 0]
    ra = ang[:, 1]
    sin_b = (
        np.sin(dec) * math.sin(_NGP_DEC_RAD)
        + np.cos(dec) * math.cos(_NGP_DEC_RAD) * np.cos(ra - _NGP_RA_RAD)
    )
    gal_b_deg = np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))
    dec_deg = np.degrees(dec)
    mask = (dec_deg >= float(dec_min_deg)) & (np.abs(gal_b_deg) >= float(abs_gal_b_min_deg))
    obs_pix = np.flatnonzero(mask).astype(np.int64)
    return mask, obs_pix


def build_unions_s1_s4_cond(
    *,
    nside: int = 32,
    lmax: int = 32,
    n_shells: int = 4,
    n_bins: int = 4,
    n_ell_bands: int = 4,
    dec_min_deg: float = 30.0,
    abs_gal_b_min_deg: float = 27.3,
    neff_arcmin2: Sequence[float] = UNIONS_S1_S4_NEFF_ARCMIN2,
    sigma_e_gal: Sequence[float] = UNIONS_S1_S4_SIGMA_E,
    response: float = 0.85,
    sigma_meas_frac: float = 0.05,
    m_prior_std: float = UNIONS_M_PRIOR_STD,
    dz_prior_std: float = UNIONS_DZ_PRIOR_STD,
    a_ia_fid: float = 0.5,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Construct static `recipes.shear` survey conditions for UNIONS-mask `S1-S4` mocks.

    Per-pixel shape noise is computed from realistic per-bin galaxy density and intrinsic
    ellipticity dispersion: ``sigma_pix[b] = sigma_e_gal[b] / sqrt(neff[b] * A_pix)``.
    """
    nside_i = int(nside)
    lmax_i = int(lmax)
    n_bins_i = int(n_bins)
    if n_bins_i < 1 or n_bins_i > len(UNIONS_S1_S4_Z_CENTERS):
        raise ValueError(f"n_bins must be in [1, {len(UNIONS_S1_S4_Z_CENTERS)}], got {n_bins_i}")

    cosmo_fid = theory.Cosmology(omega_m=OM_PRIOR[0], sigma_8=S8_PRIOR[0], A_s=None, **COSMO_FIXED)
    zb = theory.distance_grid(cosmo_fid, 0.0, 1.8, num=int(n_shells) + 1)
    shells = theory.linear_windows(zb)

    z_nz = np.linspace(0.02, 1.75, 120)
    nz_list = []
    for b in range(n_bins_i):
        z0 = UNIONS_S1_S4_Z_CENTERS[b]
        zw = UNIONS_S1_S4_Z_WIDTHS[b]
        prof = np.exp(-0.5 * ((z_nz - z0) / zw) ** 2)
        prof /= np.trapezoid(prof, z_nz)
        nz_list.append(prof)
    nz = np.stack(nz_list, axis=0)

    mask, obs_pix = build_unions_footprint_mask(
        nside_i,
        dec_min_deg=dec_min_deg,
        abs_gal_b_min_deg=abs_gal_b_min_deg,
    )
    npix = sht.nside2npix(nside_i)
    ang = ducc0.healpix.Healpix_Base(nside_i, "RING").pix2ang(np.arange(npix))
    dec_pix = 90.0 - np.degrees(ang[:, 0])
    ra_pix = np.degrees(ang[:, 1])

    ra = np.concatenate([ra_pix[obs_pix] for _ in range(n_bins_i)])
    dec = np.concatenate([dec_pix[obs_pix] for _ in range(n_bins_i)])
    tomo_bin = np.concatenate([np.full(obs_pix.size, b, dtype=np.int64) for b in range(n_bins_i)])

    pix_area_arcmin2 = _FULL_SKY_ARCMIN2 / float(npix)
    neff_arr = np.asarray(neff_arcmin2[:n_bins_i], dtype=np.float64)
    se_arr = np.asarray(sigma_e_gal[:n_bins_i], dtype=np.float64)
    # Per-pixel per-component shape noise matching UNIONS n_eff and sigma_e.
    sigma_pix_bin = se_arr / np.sqrt(neff_arr * pix_area_arcmin2)
    sigma_meas_bin = float(sigma_meas_frac) * sigma_pix_bin

    ell_edges = np.linspace(2, lmax_i + 1, int(n_ell_bands) + 1, dtype=np.int64)
    # Ensure strictly increasing edges for small lmax in unit tests.
    ell_edges = np.unique(ell_edges)
    if ell_edges.size < 2:
        ell_edges = np.array([2, lmax_i + 1], dtype=np.int64)

    cond: dict[str, Any] = {
        "shells": shells,
        "z_nz": z_nz,
        "nz": nz,
        "nside": nside_i,
        "lmax": lmax_i,
        "ra": ra,
        "dec": dec,
        "tomo_bin": tomo_bin,
        "weight": np.ones(ra.size, dtype=np.float64),
        "ell_edges": ell_edges,
        "sigma_e": sigma_pix_bin,
        "sigma_meas": sigma_meas_bin,
        "response": float(response),
        "observe": analytic.observe,
        "draw_observe_latents": analytic.draw_latents,
        "cosmo_fixed": dict(COSMO_FIXED),
        "a_ia_fid": float(a_ia_fid),
        "m_prior_std": float(m_prior_std),
        "dz_prior_std": float(dz_prior_std),
        "priors": {
            "omega_m": dist.Normal(OM_PRIOR[0], OM_PRIOR[1]),
            "sigma_8": dist.Normal(S8_PRIOR[0], S8_PRIOR[1]),
            "m": dist.Normal(np.zeros(n_bins_i, dtype=np.float64), np.full(n_bins_i, float(m_prior_std))),
            "dz": dist.Normal(np.zeros(n_bins_i, dtype=np.float64), np.full(n_bins_i, float(dz_prior_std))),
        },
    }
    return cond, mask, obs_pix


def _gaussian_beam_fl(lmax: int, fwhm_deg: float) -> np.ndarray:
    """Harmonic Gaussian smoothing kernel `exp(-0.5 * ell*(ell+1) * sigma^2)`."""
    sigma_rad = math.radians(float(fwhm_deg)) / math.sqrt(8.0 * math.log(2.0))
    ell = np.arange(int(lmax) + 1, dtype=np.float64)
    return np.exp(-0.5 * ell * (ell + 1.0) * sigma_rad * sigma_rad)


def _healpix_neighbor_table(nside: int, obs_pix: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build 8-neighbor index table for interior observed pixels (all 8 neighbors inside mask)."""
    base = ducc0.healpix.Healpix_Base(int(nside), "RING")
    nbrs = np.asarray(base.neighbors(obs_pix), dtype=np.int64)  # (n_obs, 8), -1 for missing 8th
    valid_slot = nbrs >= 0
    safe_nbrs = np.where(valid_slot, nbrs, obs_pix[:, None])
    in_mask = np.where(valid_slot, mask[safe_nbrs], True)
    interior = np.all(in_mask, axis=1)
    if not np.any(interior):
        # Fallback for tiny masks in unit tests: keep all observed pixels.
        interior = np.ones(obs_pix.size, dtype=bool)
    return obs_pix[interior], safe_nbrs[interior]


def extract_beyond2pt_summaries(
    f_hat: ArrayLike,
    cond: Mapping[str, Any],
    mask: np.ndarray,
    obs_pix: np.ndarray,
    *,
    smooth_fwhm_deg: tuple[float, ...] = (2.0, 4.0),
    peak_snr_edges: tuple[float, ...] = (-1.0, 0.0, 1.0, 2.0, 3.0),
    neighbor_cache: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Extract matched 2-point pseudo-`C_ell` and beyond-2pt (moments + peaks) summaries.

    Returns a dictionary containing:
    - `cell`: flat E-mode pseudo-`C_ell` bandpowers `(n_pairs * n_bands,)`
    - `moments`: multi-scale masked KS `kappa_E` (std, skewness, excess kurtosis) per bin
    - `peaks`: multi-scale masked KS `kappa_E` local-maximum peak-count histograms per bin
    - `beyond2pt`: concatenation of `[cell, moments, peaks]`
    """
    nside = int(cond["nside"])
    lmax = int(cond["lmax"])
    ell_edges = cond["ell_edges"]
    f_arr = jnp.asarray(f_hat)
    n_bins = int(f_arr.shape[0])

    # 1. Exact E-mode pseudo-C_ell bandpowers
    d_cl = np.asarray(
        sht.pseudo_cl_bandpowers(f_arr, ell_edges, lmax, spin=2),
        dtype=np.float64,
    ).ravel()

    # 2. Masked Kaiser-Squires E-mode convergence maps (via exact narcissus.sht + lensing)
    e_alms = [sht.map2alm(f_arr[b], lmax, spin=2, niter=0)[0] for b in range(n_bins)]
    kappa_alms = [lensing.shear_alm_to_kappa_alm(a, lmax=lmax) for a in e_alms]

    if neighbor_cache is None:
        interior_pix, interior_nbrs = _healpix_neighbor_table(nside, obs_pix, mask)
    else:
        interior_pix, interior_nbrs = neighbor_cache

    moments_list: list[float] = []
    peaks_list: list[float] = []
    edges_arr = np.asarray(peak_snr_edges, dtype=np.float64)

    for fwhm in smooth_fwhm_deg:
        fl = jnp.asarray(_gaussian_beam_fl(lmax, fwhm), dtype=f_arr.dtype)
        for b in range(n_bins):
            alm_s = sht.almxfl(kappa_alms[b], fl, lmax=lmax)
            k_map = np.asarray(sht.alm2map(alm_s, nside, lmax=lmax, spin=0), dtype=np.float64)
            vals = k_map[obs_pix]
            mu = float(np.mean(vals))
            centered = vals - mu
            var = float(np.mean(centered * centered))
            std = math.sqrt(max(var, 1e-24))
            z_vals = centered / std
            skew = float(np.mean(z_vals ** 3))
            kurt = float(np.mean(z_vals ** 4) - 3.0)
            moments_list.extend([std, skew, kurt])

            # Local maxima on interior UNIONS mask pixels
            k_int = k_map[interior_pix]
            nbr_max = np.max(k_map[interior_nbrs], axis=1)
            is_peak = k_int > nbr_max
            snr_peaks = (k_int[is_peak] - mu) / std
            counts, _ = np.histogram(snr_peaks, bins=edges_arr)
            # Normalize by interior pixel count for resolution stability
            peaks_list.extend((counts / max(float(interior_pix.size), 1.0)).tolist())

    moments_arr = np.asarray(moments_list, dtype=np.float64)
    peaks_arr = np.asarray(peaks_list, dtype=np.float64)
    beyond2pt = np.concatenate([d_cl, moments_arr, peaks_arr], axis=0)
    return {
        "cell": d_cl,
        "moments": moments_arr,
        "peaks": peaks_arr,
        "beyond2pt": beyond2pt,
    }


def _interp2d_shell_cls(
    om: jax.Array,
    s8: jax.Array,
    om_grid: jax.Array,
    s8_grid: jax.Array,
    table: jax.Array,
) -> jax.Array:
    """Smooth differentiable bilinear interpolation in `(omega_m, sigma_8)` of `shell_cls / s8^2`."""
    n_om = om_grid.shape[0]
    n_s8 = s8_grid.shape[0]
    u_om = (om - om_grid[0]) / (om_grid[-1] - om_grid[0]) * (n_om - 1)
    u_s8 = (s8 - s8_grid[0]) / (s8_grid[-1] - s8_grid[0]) * (n_s8 - 1)
    u_om = jnp.clip(u_om, 0.0, float(n_om - 1) - 1e-7)
    u_s8 = jnp.clip(u_s8, 0.0, float(n_s8 - 1) - 1e-7)
    i0 = jnp.floor(u_om).astype(jnp.int32)
    j0 = jnp.floor(u_s8).astype(jnp.int32)
    t_om = u_om - i0
    t_s8 = u_s8 - j0
    c00 = table[i0, j0]
    c10 = table[i0 + 1, j0]
    c01 = table[i0, j0 + 1]
    c11 = table[i0 + 1, j0 + 1]
    norm_cls = (
        (1.0 - t_om) * (1.0 - t_s8) * c00
        + t_om * (1.0 - t_s8) * c10
        + (1.0 - t_om) * t_s8 * c01
        + t_om * t_s8 * c11
    )
    return norm_cls * (s8 * s8)


def _theory_fullsky_shear_cls(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
    *,
    shell_cls_override: Float[Array, "n_shells n_shells lmax_p1"] | None = None,
) -> Float[Array, "n_pairs lmax_p1"]:
    """Exact differentiable full-sky tomographic shear+IA E-mode `C_ell` for `recipes.shear`."""
    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    shells = cond["shells"]
    lmax = int(cond["lmax"])
    rdtype = jnp.asarray(theta["omega_m"]).dtype

    shell_cls = (
        theory.shell_cls_from_pk(cosmo, shells, lmax, theory.nonlinear_matter_power)
        if shell_cls_override is None
        else shell_cls_override
    )
    z_nz = jnp.asarray(cond["z_nz"], dtype=rdtype)
    nz = spectra.shift_stretch_nz(z_nz, jnp.asarray(cond["nz"], dtype=rdtype), shift=theta["dz"])

    n_shells = len(shells)
    w_born = lensing.born_tomographic_convergence(
        cosmo, shells, jnp.eye(n_shells, dtype=rdtype), z_nz, nz
    )  # (n_bins, n_shells)
    z_eff = jnp.asarray([s.zeff for s in shells], dtype=rdtype)
    p_bs = alignments.shell_nz_weights(shells, np.asarray(cond["z_nz"]), nz)
    a_ia = alignments.nla_amplitude(cosmo, z_eff, a_ia=theta["a_ia"])
    w_tot = w_born + p_bs * a_ia[None, :]  # (n_bins, n_shells)

    # Full-sky kappa+IA angular power spectrum: (n_bins, n_bins, lmax+1)
    cl_kappa = jnp.einsum("is,jt,stl->ijl", w_tot, w_tot, shell_cls)

    ell = jnp.arange(lmax + 1, dtype=rdtype)
    # Spin-2 kappa -> shear E-mode factor: sqrt((l+2)(l-1)/(l(l+1))) squared
    f_l2 = jnp.where(
        ell >= 2.0,
        (ell + 2.0) * (ell - 1.0) / jnp.maximum(ell * (ell + 1.0), 1.0),
        0.0,
    )
    m_scale = 1.0 + jnp.asarray(theta["m"], dtype=rdtype)
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    pairs = [
        (m_scale[i] * m_scale[j]) * f_l2 * cl_kappa[i, j]
        for i in range(n_bins)
        for j in range(i, n_bins)
    ]
    return jnp.stack(pairs, axis=0)


@dataclass(frozen=True)
class CalibratedPseudoClModel:
    """Mock-calibrated exact differentiable pseudo-`C_ell` Gaussian likelihood model."""

    transfer: np.ndarray  # (n_pairs, n_bands) mapping band-averaged full-sky C_ell -> pseudo-C_ell
    noise_bias: np.ndarray  # (n_pairs, n_bands) exact shape+meas noise pseudo-C_ell bias
    cov: np.ndarray  # (n_data, n_data) mock covariance
    prec: np.ndarray  # (n_data, n_data) Hartlap-corrected precision matrix
    ell_window: np.ndarray  # (n_bands, lmax + 1) tophat bandpower window
    om_grid: np.ndarray  # (n_om,)
    s8_grid: np.ndarray  # (n_s8,)
    shell_cls_over_s8sq_table: np.ndarray  # (n_om, n_s8, n_shells, n_shells, lmax + 1)
    n_cov_mocks: int
    n_cal_mocks: int
    fiducial_chi2_per_dof: float


def calibrate_pseudo_cl_model(
    cond: Mapping[str, Any],
    key: PRNGKeyArray,
    *,
    n_cov_mocks: int = 256,
    n_cal_mocks: int = 128,
    n_cosmo_grid: int = 7,
) -> CalibratedPseudoClModel:
    """Calibrate exact pseudo-`C_ell` transfer, noise bias, covariance, and 2D shell-Cl table."""
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    lmax = int(cond["lmax"])
    ell_edges = np.asarray(cond["ell_edges"], dtype=np.int64)
    ell = np.arange(lmax + 1)
    inside = (ell[None, :] >= ell_edges[:-1, None]) & (ell[None, :] < ell_edges[1:, None])
    ell_window = inside / np.maximum(inside.sum(axis=1, keepdims=True), 1)

    th_fid = {
        "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
        "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
        "a_ia": jnp.asarray(cond["a_ia_fid"], dtype=jnp.float64),
        "m": jnp.zeros(n_bins, dtype=jnp.float64),
        "dz": jnp.zeros(n_bins, dtype=jnp.float64),
    }

    # Precompute smooth (omega_m, sigma_8) table of shell_cls / sigma_8^2 for fast NUTS
    om_grid = np.linspace(OM_PRIOR[2], OM_PRIOR[3], int(n_cosmo_grid))
    s8_grid = np.linspace(S8_PRIOR[2], S8_PRIOR[3], int(n_cosmo_grid))
    shells = cond["shells"]
    shell_cls_jit = jax.jit(
        lambda om, s8: theory.shell_cls_from_pk(
            theory.cosmology_from_theta({"omega_m": om, "sigma_8": s8}, cond["cosmo_fixed"]),
            shells,
            lmax,
            theory.nonlinear_matter_power,
        )
    )
    table_rows = []
    for om_v in om_grid:
        row_s8 = []
        for s8_v in s8_grid:
            sc = np.asarray(shell_cls_jit(jnp.asarray(om_v, dtype=jnp.float64), jnp.asarray(s8_v, dtype=jnp.float64)), dtype=np.float64)
            row_s8.append(sc / (s8_v * s8_v))
        table_rows.append(row_s8)
    shell_table = np.asarray(table_rows, dtype=np.float64)

    # Theory full-sky bandpowers at fiducial cosmology
    cl_th_fid = np.asarray(_theory_fullsky_shear_cls(th_fid, cond), dtype=np.float64)
    d_th_fid = cl_th_fid @ ell_window.T  # (n_pairs, n_bands)

    # 1. Pure-noise mocks (matter = 0) -> exact additive noise bias N_b
    k_noise, _, k_cov = jax.random.split(key, 3)
    sim_jit = jax.jit(lambda z: shear.simulate(th_fid, z, cond)["d"])

    noise_draws = []
    for k in jax.random.split(k_noise, n_cal_mocks):
        z = shear.draw_latents(k, cond)
        z_noise = {**z, "matter": jnp.zeros_like(z["matter"])}
        noise_draws.append(np.asarray(sim_jit(z_noise), dtype=np.float64))
    noise_bias = np.mean(np.stack(noise_draws, axis=0), axis=0)

    # 2. Full signal+noise mocks at fiducial -> transfer T = (E[d] - N) / d_th_fid and covariance
    cov_draws = []
    for k in jax.random.split(k_cov, n_cov_mocks):
        z = shear.draw_latents(k, cond)
        cov_draws.append(np.asarray(sim_jit(z), dtype=np.float64))
    cov_stack = np.stack(cov_draws, axis=0)  # (n_cov_mocks, n_pairs, n_bands)
    mean_d = np.mean(cov_stack, axis=0)
    sig_est = mean_d - noise_bias
    transfer = np.where(np.abs(d_th_fid) > 1e-20, sig_est / np.where(np.abs(d_th_fid) > 1e-20, d_th_fid, 1.0), 0.0)

    flat_draws = cov_stack.reshape(n_cov_mocks, -1)
    n_data = flat_draws.shape[1]
    cov = np.cov(flat_draws, rowvar=False, ddof=1)
    diag_scale = float(np.mean(np.diag(cov)))
    cov_reg = cov + 1e-8 * diag_scale * np.eye(n_data)
    hartlap = max(float(n_cov_mocks - n_data - 2) / max(float(n_cov_mocks - 1), 1.0), 0.2)
    prec = hartlap * np.linalg.inv(cov_reg)

    mu_flat = (transfer * d_th_fid + noise_bias).ravel()
    resid = flat_draws - mu_flat[None, :]
    chi2s = np.einsum("ni,ij,nj->n", resid, prec, resid)
    chi2_per_dof = float(np.mean(chi2s) / max(n_data, 1))

    return CalibratedPseudoClModel(
        transfer=transfer,
        noise_bias=noise_bias,
        cov=cov_reg,
        prec=prec,
        ell_window=ell_window,
        om_grid=om_grid,
        s8_grid=s8_grid,
        shell_cls_over_s8sq_table=shell_table,
        n_cov_mocks=int(n_cov_mocks),
        n_cal_mocks=int(n_cal_mocks),
        fiducial_chi2_per_dof=chi2_per_dof,
    )


def build_jitted_pseudo_cl_nuts(
    cond: Mapping[str, Any],
    cl_model: CalibratedPseudoClModel,
    *,
    num_warmup: int = 300,
    num_samples: int = 500,
    num_chains: int = 4,
):
    """Build a single-compile jitted NUTS runner for the calibrated 2-point pseudo-`C_ell` likelihood."""
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    transfer_j = jnp.asarray(cl_model.transfer, dtype=jnp.float64)
    noise_j = jnp.asarray(cl_model.noise_bias, dtype=jnp.float64)
    prec_j = jnp.asarray(cl_model.prec, dtype=jnp.float64)
    win_j = jnp.asarray(cl_model.ell_window, dtype=jnp.float64)
    om_grid_j = jnp.asarray(cl_model.om_grid, dtype=jnp.float64)
    s8_grid_j = jnp.asarray(cl_model.s8_grid, dtype=jnp.float64)
    table_j = jnp.asarray(cl_model.shell_cls_over_s8sq_table, dtype=jnp.float64)
    a_ia_j = jnp.asarray(cond["a_ia_fid"], dtype=jnp.float64)

    example = {
        "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
        "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
        "m": jnp.zeros(n_bins, dtype=jnp.float64),
        "dz": jnp.zeros(n_bins, dtype=jnp.float64),
    }
    bounds = {
        "omega_m": (OM_PRIOR[2], OM_PRIOR[3]),
        "sigma_8": (S8_PRIOR[2], S8_PRIOR[3]),
    }

    def _log_post_for_data(q: dict[str, Any], d_flat: jax.Array) -> jax.Array:
        th = {
            "omega_m": q["omega_m"],
            "sigma_8": q["sigma_8"],
            "a_ia": a_ia_j,
            "m": q["m"],
            "dz": q["dz"],
        }
        sc = _interp2d_shell_cls(q["omega_m"], q["sigma_8"], om_grid_j, s8_grid_j, table_j)
        cl_th = _theory_fullsky_shear_cls(th, cond, shell_cls_override=sc)
        d_pred = (transfer_j * (cl_th @ win_j.T) + noise_j).ravel()
        diff = d_flat - d_pred
        log_like = -0.5 * (diff @ prec_j @ diff)
        log_pr = (
            cond["priors"]["omega_m"].log_prob(q["omega_m"])
            + cond["priors"]["sigma_8"].log_prob(q["sigma_8"])
            + jnp.sum(cond["priors"]["m"].log_prob(q["m"]))
            + jnp.sum(cond["priors"]["dz"].log_prob(q["dz"]))
        )
        return log_like + log_pr

    dummy_d = jnp.zeros(cl_model.prec.shape[0], dtype=jnp.float64)
    _, to_params, to_u = unconstrain(lambda q: _log_post_for_data(q, dummy_d), bounds, example)
    u0 = to_u(example)

    def _sample_nuts_once(d_flat: jax.Array, key: PRNGKeyArray):
        log_p_u, _, _ = unconstrain(lambda q: _log_post_for_data(q, d_flat), bounds, example)
        return sample(
            log_p_u,
            u0,
            key,
            method="nuts",
            num_warmup=int(num_warmup),
            num_samples=int(num_samples),
            num_chains=int(num_chains),
        )

    def _run(d_obs: ArrayLike, key: PRNGKeyArray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        u_samps, diag = _sample_nuts_once(jnp.asarray(d_obs, dtype=jnp.float64).ravel(), key)
        jax.block_until_ready(u_samps)
        p_samps = to_params(u_samps)
        om = np.asarray(p_samps["omega_m"], dtype=np.float64).ravel()
        s8 = np.asarray(p_samps["sigma_8"], dtype=np.float64).ravel()
        S8 = s8 * np.sqrt(om / 0.3)
        out = {
            "omega_m": om,
            "sigma_8": s8,
            "S_8": S8,
            "m": np.asarray(p_samps["m"], dtype=np.float64).reshape(-1, n_bins),
            "dz": np.asarray(p_samps["dz"], dtype=np.float64).reshape(-1, n_bins),
        }
        rhat_u = np.asarray(diag["rhat"], dtype=np.float64)
        ess_u = np.asarray(diag["ess"], dtype=np.float64)
        diag_clean = {
            "rhat_max": float(np.nanmax(rhat_u)),
            "ess_min": float(np.nanmin(ess_u)),
            "divergences": int(diag.get("divergences", 0)),
            "acceptance_rate": float(diag.get("acceptance_rate", 0.0)),
        }
        return out, diag_clean

    return _run


def run_pseudo_cl_nuts(
    d_obs: ArrayLike,
    cond: Mapping[str, Any],
    cl_model: CalibratedPseudoClModel,
    key: PRNGKeyArray,
    *,
    num_warmup: int = 300,
    num_samples: int = 500,
    num_chains: int = 4,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Sample `(omega_m, sigma_8, m, dz)` from the calibrated 2-point pseudo-`C_ell` likelihood via NUTS."""
    runner = build_jitted_pseudo_cl_nuts(
        cond,
        cl_model,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
    )
    return runner(d_obs, key)


@dataclass(frozen=True)
class FlowSBIEnsemble:
    """Ensemble of conditional normalizing flows with PCA/whitening summary compression."""

    flows: tuple[Posterior, ...]
    feat_mean: np.ndarray
    feat_std: np.ndarray
    proj_matrix: np.ndarray  # (n_feat, n_comp)
    n_train: int

    def compress(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        x_norm = (x_arr - self.feat_mean) / self.feat_std
        return x_norm @ self.proj_matrix

    def sample_posterior(
        self,
        key: PRNGKeyArray,
        summary_vec: np.ndarray,
        *,
        num_samples: int = 2000,
    ) -> dict[str, np.ndarray]:
        """Draw `(omega_m, sigma_8, S_8)` posterior samples from the flow ensemble."""
        z_cond = jnp.asarray(self.compress(summary_vec), dtype=jnp.float64)
        n_flows = len(self.flows)
        per_flow = max(int(math.ceil(num_samples / n_flows)), 1)
        keys = jax.random.split(key, n_flows)
        chunks = [
            np.asarray(
                f.sample(k, z_cond, sample_shape=(per_flow,)),
                dtype=np.float64,
            )
            for f, k in zip(self.flows, keys)
        ]
        draws = np.concatenate(chunks, axis=0)[:num_samples]
        om = np.clip(draws[:, 0], OM_PRIOR[2] + 1e-6, OM_PRIOR[3] - 1e-6)
        s8 = np.clip(draws[:, 1], S8_PRIOR[2] + 1e-6, S8_PRIOR[3] - 1e-6)
        S8 = s8 * np.sqrt(om / 0.3)
        return {"omega_m": om, "sigma_8": s8, "S_8": S8}


def train_beyond2pt_flow_sbi(
    theta_train: np.ndarray,
    summaries_train: np.ndarray,
    key: PRNGKeyArray,
    *,
    n_components: int = 24,
    n_ensemble: int = 3,
    flow_layers: int = 4,
    nn_width: int = 64,
    nn_depth: int = 1,
    max_epochs: int = 120,
    max_patience: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
) -> FlowSBIEnsemble:
    """Train a PCA-compressed conditional MAF ensemble (`narcissus.inference.fit_posterior`)."""
    th = np.asarray(theta_train, dtype=np.float64)
    x = np.asarray(summaries_train, dtype=np.float64)
    if th.ndim != 2 or th.shape[1] != 2:
        raise ValueError(f"Expected theta_train shape (n, 2), got {th.shape}")

    feat_mean = np.mean(x, axis=0)
    feat_std = np.maximum(np.std(x, axis=0), 1e-12)
    x_norm = (x - feat_mean) / feat_std

    # Keep top PCA modes (captures full variance while preventing high-dim MAF overfitting).
    _, _, vt = np.linalg.svd(x_norm, full_matrices=False)
    k_comp = min(int(n_components), x.shape[1], max(x.shape[0] - 1, 1))
    proj = vt[:k_comp].T  # (n_feat, k_comp)
    x_comp = x_norm @ proj

    flows: list[Posterior] = []
    for k_f in jax.random.split(key, int(n_ensemble)):
        post = fit_posterior(
            jnp.asarray(th, dtype=jnp.float64),
            jnp.asarray(x_comp, dtype=jnp.float64),
            k_f,
            flow_layers=int(flow_layers),
            nn_width=int(nn_width),
            nn_depth=int(nn_depth),
            learning_rate=float(learning_rate),
            max_epochs=int(max_epochs),
            max_patience=int(max_patience),
            batch_size=int(batch_size),
            val_prop=0.1,
            show_progress=False,
        )
        flows.append(post)

    return FlowSBIEnsemble(
        flows=tuple(flows),
        feat_mean=feat_mean,
        feat_std=feat_std,
        proj_matrix=proj,
        n_train=int(th.shape[0]),
    )


def build_jitted_mclmc_runner(
    cond: Mapping[str, Any],
    *,
    num_warmup: int = 500,
    num_samples: int = 750,
    num_chains: int = 4,
    desired_energy_var: float = 2e-7,
    diagonal_preconditioning: bool = False,
    marginalize_nuisances: bool = True,
):
    """Build a single-compile jitted field-level MCLMC runner ``fn(f_hat, key) -> (samples, diag)``."""
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    n_shells = len(cond["shells"])
    lmax = int(cond["lmax"])
    n_modes = (lmax + 1) ** 2
    a_ia_j = jnp.asarray(cond["a_ia_fid"], dtype=jnp.float64)

    example: dict[str, Any] = {
        "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
        "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
        "matter": jnp.zeros((n_shells, n_modes), dtype=jnp.float64),
    }
    if marginalize_nuisances:
        example["m"] = jnp.zeros(n_bins, dtype=jnp.float64)
        example["dz"] = jnp.zeros(n_bins, dtype=jnp.float64)

    bounds = {
        "omega_m": (OM_PRIOR[2], OM_PRIOR[3]),
        "sigma_8": (S8_PRIOR[2], S8_PRIOR[3]),
    }

    def _log_post_for_data(q: dict[str, Any], data_j: jax.Array) -> jax.Array:
        th = {
            "omega_m": q["omega_m"],
            "sigma_8": q["sigma_8"],
            "a_ia": a_ia_j,
            "m": q["m"] if marginalize_nuisances else jnp.zeros(n_bins, dtype=jnp.float64),
            "dz": q["dz"] if marginalize_nuisances else jnp.zeros(n_bins, dtype=jnp.float64),
        }
        return shear.log_density(th, {"matter": q["matter"]}, data_j, cond)

    dummy_data = jnp.zeros((n_bins, 2, sht.nside2npix(int(cond["nside"]))), dtype=jnp.float64)
    _, to_params, to_u = unconstrain(lambda q: _log_post_for_data(q, dummy_data), bounds, example)
    u0 = to_u(example)

    scale_tree = jax.tree.map(lambda a: jnp.ones_like(a, dtype=jnp.float64), example)
    scale_tree["omega_m"] = jnp.asarray(0.25, dtype=jnp.float64)
    scale_tree["sigma_8"] = jnp.asarray(0.10, dtype=jnp.float64)
    if marginalize_nuisances:
        scale_tree["m"] = jnp.full(n_bins, float(cond["m_prior_std"]), dtype=jnp.float64)
        scale_tree["dz"] = jnp.full(n_bins, float(cond["dz_prior_std"]), dtype=jnp.float64)

    precond_scale, _ = ravel_pytree(scale_tree)
    log_det_scale = jnp.sum(jnp.log(precond_scale))
    v0 = u0 / precond_scale

    idx_tree = jax.tree.map(lambda a: jnp.zeros_like(a, dtype=jnp.int32), example)
    idx_tree["omega_m"] = jnp.asarray(1, dtype=jnp.int32)
    idx_tree["sigma_8"] = jnp.asarray(2, dtype=jnp.int32)
    if marginalize_nuisances:
        idx_tree["m"] = jnp.full(n_bins, 3, dtype=jnp.int32)
        idx_tree["dz"] = jnp.full(n_bins, 4, dtype=jnp.int32)
    idx_flat = np.asarray(ravel_pytree(idx_tree)[0])
    i_om = int(np.flatnonzero(idx_flat == 1)[0])
    i_s8 = int(np.flatnonzero(idx_flat == 2)[0])
    i_mat = idx_flat == 0
    i_m = idx_flat == 3
    i_dz = idx_flat == 4

    @jax.jit
    def _sample_jit(data_j: jax.Array, key: PRNGKeyArray):
        log_p_u, _, _ = unconstrain(lambda q: _log_post_for_data(q, data_j), bounds, example)
        log_p_v = lambda v: log_p_u(precond_scale * v) + log_det_scale
        v_samps, diag = sample(
            log_p_v,
            v0,
            key,
            method="mclmc",
            num_warmup=int(num_warmup),
            num_samples=int(num_samples),
            num_chains=int(num_chains),
            desired_energy_var=float(desired_energy_var),
            diagonal_preconditioning=bool(diagonal_preconditioning),
        )
        return v_samps * precond_scale, diag

    def _run(f_hat_obs: ArrayLike, key: PRNGKeyArray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        u_samps, diag = _sample_jit(jnp.asarray(f_hat_obs, dtype=jnp.float64), key)
        jax.block_until_ready(u_samps)
        p_samps = to_params(u_samps)
        om = np.asarray(p_samps["omega_m"], dtype=np.float64).ravel()
        s8 = np.asarray(p_samps["sigma_8"], dtype=np.float64).ravel()
        S8 = s8 * np.sqrt(om / 0.3)

        rhat_u = np.asarray(diag["rhat"], dtype=np.float64)
        ess_u = np.asarray(diag["ess"], dtype=np.float64)
        out: dict[str, np.ndarray] = {"omega_m": om, "sigma_8": s8, "S_8": S8}
        if marginalize_nuisances:
            out["m"] = np.asarray(p_samps["m"], dtype=np.float64).reshape(-1, n_bins)
            out["dz"] = np.asarray(p_samps["dz"], dtype=np.float64).reshape(-1, n_bins)

        diag_clean: dict[str, Any] = {
            "n_dim": int(idx_flat.size),
            "rhat_omega_m": float(rhat_u[i_om]),
            "rhat_sigma_8": float(rhat_u[i_s8]),
            "rhat_matter_median": float(np.nanmedian(rhat_u[i_mat])),
            "rhat_matter_p95": float(np.nanpercentile(rhat_u[i_mat], 95)),
            "ess_omega_m": float(ess_u[i_om]),
            "ess_sigma_8": float(ess_u[i_s8]),
            "ess_matter_median": float(np.nanmedian(ess_u[i_mat])),
            "step_size_mean": float(np.mean(np.asarray(diag["step_size"]))),
            "L_mean": float(np.mean(np.asarray(diag["L"]))),
            "desired_energy_var": float(desired_energy_var),
            "diagonal_preconditioning": bool(diagonal_preconditioning),
        }
        if marginalize_nuisances:
            diag_clean["rhat_m_max"] = float(np.nanmax(rhat_u[i_m]))
            diag_clean["rhat_dz_max"] = float(np.nanmax(rhat_u[i_dz]))
            diag_clean["ess_m_min"] = float(np.nanmin(ess_u[i_m]))
            diag_clean["ess_dz_min"] = float(np.nanmin(ess_u[i_dz]))
        return out, diag_clean

    return _run


def run_field_level_mclmc(
    f_hat_obs: ArrayLike,
    cond: Mapping[str, Any],
    key: PRNGKeyArray,
    *,
    num_warmup: int = 500,
    num_samples: int = 750,
    num_chains: int = 4,
    desired_energy_var: float = 2e-7,
    diagonal_preconditioning: bool = False,
    marginalize_nuisances: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run exact field-level Bayesian MCLMC (`narcissus.inference.sample`) on `recipes.shear`."""
    runner = build_jitted_mclmc_runner(
        cond,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        desired_energy_var=desired_energy_var,
        diagonal_preconditioning=diagonal_preconditioning,
        marginalize_nuisances=marginalize_nuisances,
    )
    return runner(f_hat_obs, key)


def simulate_misspecified_sky(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Any],
    cond: Mapping[str, Any],
    mask: np.ndarray,
    *,
    baryon_suppression_amp: float = 0.0,
    psf_alpha: float = 0.0,
    psf_m31_amp: float = 0.0,
    psf_seed: int = 777,
) -> dict[str, Any]:
    """Simulate a UNIONS-mask `S1-S4` mock shear sky with optional unmodeled systematics.

    - `baryon_suppression_amp > 0`: multiplies shell power spectrum by
      `S_bar(ell) = 1 - A_bar * (ell / lmax)^2` (AGN-like small-scale suppression).
    - `psf_alpha > 0` or `psf_m31_amp > 0`: adds a coherent spin-2 PSF residual field
      `alpha_PSF * e_PSF(n) + M_31(n)` inside the UNIONS footprint to `f_hat`.
    """
    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    shells = cond["shells"]
    nside, lmax = int(cond["nside"]), int(cond["lmax"])
    shell_cls = theory.shell_cls_from_pk(cosmo, shells, lmax, theory.nonlinear_matter_power)

    if baryon_suppression_amp != 0.0:
        ell = jnp.arange(lmax + 1, dtype=shell_cls.dtype)
        s_bar = jnp.clip(1.0 - float(baryon_suppression_amp) * (ell / max(float(lmax), 1.0)) ** 2, 0.2, 1.5)
        shell_cls = shell_cls * s_bar[None, None, :]

    delta = lognormal.lognormal_shells(shell_cls, latents["matter"], nside, lmax=lmax)
    fields, *alms = shear._source_fields(cosmo, shells, delta, theta, cond)
    e_mod, rotation_angle = shear._intrinsic_shapes(latents, cond, fields["delta"].dtype)
    c, c_hat, f_hat, _ = shear._paint_and_observe(
        theta, tuple(alms), e_mod, rotation_angle, latents["observe"], cond
    )

    if psf_alpha != 0.0 or psf_m31_amp != 0.0:
        # Build a realistic coherent spin-2 PSF ellipticity pattern + M_31 residual on the mask.
        rng = np.random.default_rng(int(psf_seed))
        npix = sht.nside2npix(nside)
        ell = np.arange(lmax + 1, dtype=np.float64)
        # Coherent PSF power concentrated at ell in [4, lmax/2]
        cl_psf = np.where((ell >= 4) & (ell <= max(lmax // 2, 6)), 1.0 / (ell + 2.0) ** 2, 0.0)
        z_e = rng.standard_normal((lmax + 1) ** 2)
        z_b = rng.standard_normal((lmax + 1) ** 2)
        alm_e = sht.almxfl(sht.real_to_complex_alm(jnp.asarray(z_e), lmax), jnp.sqrt(jnp.asarray(cl_psf)), lmax=lmax)
        alm_b = sht.almxfl(sht.real_to_complex_alm(jnp.asarray(z_b), lmax), jnp.sqrt(jnp.asarray(0.5 * cl_psf)), lmax=lmax)
        psf_map = np.asarray(sht.alm2map(jnp.stack([alm_e, alm_b], axis=0), nside, lmax=lmax, spin=2), dtype=np.float64)
        # Normalize PSF ellipticity RMS on UNIONS mask to realistic MegaCam RMS = 0.025
        rms_psf = float(np.sqrt(np.mean(psf_map[:, mask] ** 2)))
        psf_map = psf_map * (0.025 / max(rms_psf, 1e-12))

        # Small-scale M_31-like focal-plane residual concentrated at high ell
        cl_m31 = np.where(ell >= max(lmax // 2, 4), 1.0, 0.0)
        z_m1 = rng.standard_normal((lmax + 1) ** 2)
        z_m2 = rng.standard_normal((lmax + 1) ** 2)
        alm_m1 = sht.almxfl(sht.real_to_complex_alm(jnp.asarray(z_m1), lmax), jnp.sqrt(jnp.asarray(cl_m31)), lmax=lmax)
        alm_m2 = sht.almxfl(sht.real_to_complex_alm(jnp.asarray(z_m2), lmax), jnp.sqrt(jnp.asarray(cl_m31)), lmax=lmax)
        m31_map = np.asarray(sht.alm2map(jnp.stack([alm_m1, alm_m2], axis=0), nside, lmax=lmax, spin=2), dtype=np.float64)
        rms_m31 = float(np.sqrt(np.mean(m31_map[:, mask] ** 2)))
        m31_map = m31_map * (1.0 / max(rms_m31, 1e-12))

        delta_gamma = float(psf_alpha) * psf_map + float(psf_m31_amp) * m31_map
        delta_gamma[:, ~mask] = 0.0
        # Slight chromatic scaling across S1-S4 (0.85, 0.95, 1.05, 1.15)
        n_bins = int(f_hat.shape[0])
        chrom = np.linspace(0.85, 1.15, n_bins)[:, None, None]
        f_hat = f_hat + jnp.asarray(chrom * delta_gamma[None, :, :], dtype=f_hat.dtype)

    d = sht.pseudo_cl_bandpowers(f_hat, cond["ell_edges"], lmax, spin=2)
    return {"f": fields, "c": c, "c_hat": c_hat, "f_hat": f_hat, "d": d}


def compute_fom(s8_draws: ArrayLike, om_draws: ArrayLike) -> float:
    """Compute `(S_8, omega_m)` Figure of Merit `FoM = 1 / sqrt(det Cov(S_8, omega_m))`."""
    arr = np.vstack([np.asarray(s8_draws, dtype=np.float64), np.asarray(om_draws, dtype=np.float64)])
    cov = np.cov(arr, ddof=1)
    det = float(np.linalg.det(cov))
    if det <= 0.0 or not math.isfinite(det):
        return 0.0
    return float(1.0 / math.sqrt(det))


def compute_tarp_coverage(
    posterior_samples: np.ndarray,
    truths: np.ndarray,
    *,
    num_levels: int = 21,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 2D TARP (Tests of Accuracy with Random Points; Lemos+2023) expected coverage.

    Parameters
    ----------
    posterior_samples
        Array of shape `(n_trials, n_draws, n_dim)`.
    truths
        Array of shape `(n_trials, n_dim)`.
    """
    samps = np.asarray(posterior_samples, dtype=np.float64)
    th = np.asarray(truths, dtype=np.float64)
    if samps.ndim != 3 or th.ndim != 2 or samps.shape[0] != th.shape[0] or samps.shape[2] != th.shape[1]:
        raise ValueError(f"Incompatible TARP shapes: samples={samps.shape}, truths={th.shape}")

    n_trials, _, n_dim = samps.shape
    rng = np.random.default_rng(int(seed))
    # Normalize coordinates across trials so random reference points span the parameter box evenly.
    lo = np.min(th, axis=0)
    hi = np.max(th, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    samps_n = (samps - lo[None, None, :]) / span[None, None, :]
    th_n = (th - lo[None, :]) / span[None, :]

    refs = rng.uniform(0.0, 1.0, size=(n_trials, n_dim))
    d_true = np.linalg.norm(th_n - refs, axis=-1)  # (n_trials,)
    d_samp = np.linalg.norm(samps_n - refs[:, None, :], axis=-1)  # (n_trials, n_draws)
    f_vals = np.mean(d_samp < d_true[:, None], axis=-1)  # (n_trials,)

    nominal = np.linspace(0.0, 1.0, int(num_levels))
    empirical = np.mean(f_vals[:, None] <= nominal[None, :], axis=0)
    ks_stat, ks_p = kstest(f_vals, "uniform")
    return {
        "nominal": nominal.tolist(),
        "empirical": empirical.tolist(),
        "f_values": f_vals.tolist(),
        "ks_stat": float(ks_stat),
        "ks_pte": float(ks_p),
        "max_abs_err": float(np.max(np.abs(empirical - nominal))),
        "rms_err": float(np.sqrt(np.mean((empirical - nominal) ** 2))),
        "cov68": float(np.mean(f_vals <= 0.68)),
        "cov95": float(np.mean(f_vals <= 0.95)),
    }


def compute_sbc_summary(
    draws_list: Sequence[ArrayLike],
    truths: Sequence[float] | ArrayLike,
) -> dict[str, float | int]:
    """Compute marginal SBC PIT KS p-value, 68%/95% coverage, and z-score statistics."""
    n = len(draws_list)
    if n == 0 or n != len(truths):
        raise ValueError("draws_list and truths must be non-empty and equal length.")
    pits = np.empty(n, dtype=np.float64)
    in68 = np.empty(n, dtype=bool)
    in95 = np.empty(n, dtype=bool)
    zs = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)
    for i, (dr, tr) in enumerate(zip(draws_list, truths)):
        a = np.asarray(dr, dtype=np.float64).ravel()
        mu = float(np.mean(a))
        sd = float(np.std(a, ddof=1))
        q025, q16, q84, q975 = np.quantile(a, [0.025, 0.16, 0.84, 0.975])
        pits[i] = float(np.mean(a <= float(tr)))
        in68[i] = bool(q16 <= float(tr) <= q84)
        in95[i] = bool(q025 <= float(tr) <= q975)
        zs[i] = (float(tr) - mu) / max(sd, 1e-12)
        stds[i] = sd
    ks_stat, ks_p = kstest(pits, "uniform")
    return {
        "n_trials": int(n),
        "coverage_68": float(np.mean(in68)),
        "coverage_95": float(np.mean(in95)),
        "ks_stat": float(ks_stat),
        "ks_pte": float(ks_p),
        "mean_z": float(np.mean(zs)),
        "std_z": float(np.std(zs, ddof=1)) if n > 1 else 0.0,
        "mean_post_std": float(np.mean(stds)),
    }


def fit_nside_scaling_law(
    nsides: Sequence[int],
    sec_per_step: Sequence[float],
    ess_per_sec: Sequence[float],
    *,
    target_nsides: Sequence[int] = (128, 256),
    target_ess: float = 1000.0,
) -> dict[str, Any]:
    """Fit power laws `t_step ~ nside^alpha` and `ESS/s ~ nside^-beta` and extrapolate compute budgets."""
    ns = np.asarray(nsides, dtype=np.float64)
    ts = np.asarray(sec_per_step, dtype=np.float64)
    es = np.asarray(ess_per_sec, dtype=np.float64)
    if ns.size < 2 or ts.size != ns.size or es.size != ns.size:
        raise ValueError("Need at least 2 matching nside points to fit scaling law.")

    log_n = np.log(ns)
    alpha, c_t = np.polyfit(log_n, np.log(np.maximum(ts, 1e-12)), 1)
    neg_beta, c_e = np.polyfit(log_n, np.log(np.maximum(es, 1e-12)), 1)
    beta = -neg_beta

    extrap: dict[str, dict[str, float]] = {}
    for nt in target_nsides:
        t_pred = float(math.exp(c_t + alpha * math.log(float(nt))))
        ess_s_pred = float(math.exp(c_e - beta * math.log(float(nt))))
        hours_for_target = float(target_ess) / max(ess_s_pred, 1e-12) / 3600.0
        extrap[f"nside_{int(nt)}"] = {
            "nside": int(nt),
            "pred_sec_per_step": t_pred,
            "pred_ess_per_sec": ess_s_pred,
            "hours_for_target_ess": hours_for_target,
        }

    return {
        "step_time_exponent_alpha": float(alpha),
        "ess_rate_exponent_beta": float(beta),
        "target_ess": float(target_ess),
        "extrapolations": extrap,
    }
