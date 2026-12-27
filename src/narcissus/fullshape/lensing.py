"""Galaxy-galaxy lensing of a clustering sample, with the bias parameters of `fullshape.eft`.

`delta_sigma` predicts the excess surface density around the galaxies whose redshift-space
multipoles `eft.eft_multipoles_from_cosmology` predicts, from the same `Cosmology` and the same
`EFTParams`. With `delta_sigma_covariance`, `pk_delta_sigma_covariance` and
`covariance.gaussian_pk_covariance` it gives the data vector and the covariance of clustering
and lensing together:

    [[C(P, P), C(P, DS)], [C(P, DS)^T, C(DS, DS)]]

Units are those of `eft`: wavenumbers in h/Mpc, comoving separations in Mpc/h, power in
(Mpc/h)^3, and surface densities in comoving h Msun / pc^2.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.special import j0, j1

from ..cosmology.spectra import WeakLensing, _interp_cubic, angular_cls, one_loop_pk
from ..cosmology.theory import C_KMS, RHO_CRIT_H2, Cosmology, comoving_distance, linear_matter_power, nonlinear_matter_power
from .eft import EFTParams

__all__ = [
    "delta_sigma",
    "delta_sigma_covariance",
    "galaxy_matter_power",
    "mean_inverse_sigma_crit",
    "pk_delta_sigma_covariance",
]

_RHO_CRIT = 1e-12 * RHO_CRIT_H2  # critical density today, 2.775e11 h^2 Msun / Mpc^3, as h Msun / pc^2 per Mpc/h of depth
_LOOP_K = np.geomspace(1e-4, 100.0, 480)  # Mpc^-1, fine enough to interpolate the BAO
_ELL = np.unique(np.geomspace(2, 2e5, 120).astype(int))


def _galaxy_spectra(cosmo: Cosmology, z: ArrayLike, k: jax.Array, params: EFTParams) -> tuple[jax.Array, jax.Array]:
    """Real-space `(P_gg, P_gm)` in (Mpc/h)^3, `P_gg` without shot noise or counterterms."""
    h, b = cosmo.h, params
    k_mpc = k * h
    p_cb = nonlinear_matter_power(cosmo, k_mpc, z, matter_type="cb")
    p_cross = jnp.sqrt(p_cb * nonlinear_matter_power(cosmo, k_mpc, z, matter_type="total"))
    lin = linear_matter_power(cosmo, jnp.asarray(_LOOP_K), z, matter_type="cb")
    ln_k = jnp.log(jnp.clip(k_mpc, _LOOP_K[0], _LOOP_K[-1]))
    t = {
        name: _interp_cubic(ln_k, np.log(_LOOP_K), value)
        for name, value in one_loop_pk(_LOOP_K, lin, ("d1d2", "d2d2", "d1s2", "d2s2", "s2s2", "sigma3")).items()
    }
    loop_gm = 0.5 * b.b2 * t["d1d2"] + 0.5 * b.bs2 * t["d1s2"] + b.b3nl * t["sigma3"]
    loop_gg = 2.0 * b.b1 * loop_gm + 0.25 * (
        b.b2**2 * t["d2d2"] + 2.0 * b.b2 * b.bs2 * t["d2s2"] + b.bs2**2 * t["s2s2"]
    )
    counterterm = b.c_gm * k**2 * linear_matter_power(cosmo, k_mpc, z, matter_type="cb")
    return h**3 * (b.b1**2 * p_cb + loop_gg), h**3 * (b.b1 * p_cross + loop_gm + counterterm)


def galaxy_matter_power(cosmo: Cosmology, z: ArrayLike, k: ArrayLike, params: EFTParams) -> jax.Array:
    """Real-space galaxy-matter power spectrum `P_gm(k)` in (Mpc/h)^3 at `k` in h/Mpc.

        P_gm = b1 P + b2 P_d1d2 / 2 + bs2 P_d1s2 / 2 + b3nl sigma_3^2 P_lin + c_gm k^2 P_lin

    with `P` the nonlinear matter power (galaxies follow CDM and baryons, lensing all the
    matter) and the templates of `cosmology.spectra.one_loop_pk`: the model of
    `spectra.NumberCounts` with `bk2 = c_gm / h^2`.
    """
    return _galaxy_spectra(cosmo, z, jnp.asarray(k), params)[1]


@lru_cache(maxsize=16)
def _annulus_j2(k: tuple[float, ...], r_edges: tuple[float, ...]) -> np.ndarray:
    """`J_2(k R)` averaged over the area of each annulus, `(n_r, n_k)`."""
    x = np.asarray(r_edges)[:, None] * np.asarray(k)[None, :]
    # int_0^x t J_2(t) dt, by its series where the closed form cancels
    series = x**4 / 32 - x**6 / 576 + x**8 / 24576 - x**10 / 1843200
    integral = np.where(x < 0.3, series, 2.0 - x * j1(x) - 2.0 * j0(x))
    return 2.0 * np.diff(integral, axis=0) / np.diff(x**2, axis=0)


def _hankel(r_edges: ArrayLike, k_max: float = 100.0, n_k: int = 8192) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Wavenumbers, weights of `int k dk / (2 pi)`, and annulus-averaged `J_2`."""
    k = np.geomspace(1e-4, k_max, n_k)
    weights = k**2 / (2.0 * np.pi) * np.log(k[1] / k[0])
    j2 = _annulus_j2(tuple(k), tuple(float(r) for r in np.asarray(r_edges)))
    return jnp.asarray(k), jnp.asarray(weights), jnp.asarray(j2)


def delta_sigma(cosmo: Cosmology, z: ArrayLike, r_edges: ArrayLike, params: EFTParams) -> jax.Array:
    """Excess surface density around galaxies at redshift `z`, in comoving h Msun / pc^2.

        DeltaSigma(R) = rho_m int k dk / (2 pi) P_gm(k) J_2(k R)

    averaged over the area of each annulus between `r_edges` (comoving Mpc/h, static), which
    is what pairs of lenses and sources measure.
    """
    k, w, j2 = _hankel(r_edges)
    return _RHO_CRIT * cosmo.omega_m * (j2 @ (w * galaxy_matter_power(cosmo, z, k, params)))


def mean_inverse_sigma_crit(cosmo: Cosmology, z_lens: ArrayLike, z_src: ArrayLike, nz_src: ArrayLike) -> jax.Array:
    """Comoving `<1 / Sigma_crit>` over the sources, in pc^2 / (h Msun), for lenses at `z_lens`.

    `gamma_t(R / chi(z_lens)) = mean_inverse_sigma_crit * delta_sigma(R)`. Sources in front of
    the lens count with zero.
    """
    z_src, nz_src = jnp.asarray(z_src), jnp.asarray(nz_src)
    chi_l, chi_s = comoving_distance(cosmo, z_lens), comoving_distance(cosmo, z_src)
    ratio = jnp.where(z_src > z_lens, 1.0 - chi_l / jnp.where(chi_s > 0, chi_s, 1.0), 0.0)
    mean_ratio = jnp.trapezoid(nz_src * ratio, z_src) / jnp.trapezoid(nz_src, z_src)
    four_pi_g = 1.5 * (100.0 / C_KMS) ** 2 / _RHO_CRIT  # 4 pi G / c^2 in these units
    return four_pi_g * (1.0 + z_lens) * chi_l * cosmo.h * mean_ratio


def delta_sigma_covariance(
    cosmo: Cosmology,
    z: ArrayLike,
    r_edges: ArrayLike,
    params: EFTParams,
    *,
    z_src: ArrayLike,
    nz_src: ArrayLike,
    n_src: ArrayLike,
    sigma_e: ArrayLike,
    area_deg2: ArrayLike,
    depth: ArrayLike,
    shot_noise: ArrayLike,
) -> jax.Array:
    """Gaussian covariance of `delta_sigma`, `(n_r, n_r)` in (h Msun / pc^2)^2 (Singh et al. 2017).

        C_ij = 1/A int k dk / (2 pi) J_i J_j [P_gS^2 + (P_gg + N_g) (P_SS + N_S)]

    with the spectra of the projected galaxy density and of the surface density. The product
    `N_g N_S`, which is the shape noise of the pairs, is integrated exactly: one over the area
    of the annulus, on the diagonal.

    Parameters
    ----------
    z_src, nz_src, n_src, sigma_e
        Redshift distribution, number per arcmin^2, and ellipticity dispersion per component
        of the sources.
    area_deg2
        Area where lenses and sources overlap.
    depth
        Comoving line-of-sight extent of the lens sample in Mpc/h.
    shot_noise
        `1 / nbar` of the lenses in (Mpc/h)^3.
    """
    k, w, j2 = _hankel(r_edges)
    chi = comoving_distance(cosmo, z) * cosmo.h
    area = area_deg2 * (math.pi / 180.0) ** 2 * chi**2

    p_gg, p_gm = _galaxy_spectra(cosmo, z, k, params)
    p_gg, n_g = p_gg / depth, shot_noise / depth
    p_gs = _RHO_CRIT * cosmo.omega_m * p_gm

    sources = WeakLensing(jnp.asarray(z_src), jnp.asarray(nz_src)[None])
    cl = angular_cls(cosmo, [sources], _ELL, nonlinear_matter_power, ell_limber=-1)[0, 0]
    to_surface_density = (chi / mean_inverse_sigma_crit(cosmo, z, z_src, nz_src)) ** 2
    p_ss = to_surface_density * jnp.exp(jnp.interp(jnp.log(k * chi), np.log(_ELL), jnp.log(cl)))
    n_s = to_surface_density * sigma_e**2 / (n_src * (180.0 * 60.0 / math.pi) ** 2)

    cov = jnp.einsum("ik,jk,k->ij", j2, j2, w * (p_gs**2 + p_gg * (p_ss + n_s) + n_g * p_ss))
    annuli = math.pi * np.diff(np.asarray(r_edges) ** 2)
    return (cov + n_g * n_s * jnp.diag(1.0 / annuli)) / area


def pk_delta_sigma_covariance(
    cosmo: Cosmology,
    z: ArrayLike,
    k_edges: ArrayLike,
    r_edges: ArrayLike,
    params: EFTParams,
    *,
    volume: ArrayLike,
    shot_noise: ArrayLike,
    overlap: ArrayLike = 1.0,
    ells: Sequence[int] = (0, 2, 4),
) -> jax.Array:
    """Gaussian covariance of the multipoles `P_ell(k)` with `delta_sigma`, `(n_ell n_k, n_r)`.

    The two share the galaxy modes transverse to the line of sight, whose multipole weight is
    `(2 ell + 1) L_ell(0)`:

        C = (2 ell + 1) L_ell(0) 2 / N_k int_shell k dk / (2 pi) J_2(k R) (P_gg + 1/nbar) P_gS

    with `N_k` the number of modes of the shell in `volume`, (Mpc/h)^3. `overlap` is the fraction
    of the volume that has sources behind it; rows are ordered as `(ell, k)`.
    """
    edges = np.asarray(k_edges, dtype=np.float64)
    x, gauss = np.polynomial.legendre.leggauss(16)
    half = 0.5 * np.diff(edges)[:, None]
    k = (0.5 * (edges[1:] + edges[:-1])[:, None] + half * x).ravel()
    w = jnp.asarray((half * gauss).ravel() * k / (2.0 * np.pi))
    j2 = jnp.asarray(_annulus_j2(tuple(k), tuple(float(r) for r in np.asarray(r_edges))))
    p_gg, p_gm = _galaxy_spectra(cosmo, z, jnp.asarray(k), params)
    integrand = w * (p_gg + shot_noise) * _RHO_CRIT * cosmo.omega_m * p_gm
    shells = (j2 * integrand).reshape(j2.shape[0], half.size, x.size).sum(-1).T
    n_modes = volume * jnp.asarray(np.diff(edges**3)) / (6.0 * math.pi**2)
    transverse = jnp.asarray([(2 * ell + 1) * np.polynomial.legendre.legval(0.0, [0] * ell + [1]) for ell in ells])
    block = 2.0 * overlap * shells / n_modes[:, None]
    return (transverse[:, None, None] * block).reshape(-1, block.shape[1])
