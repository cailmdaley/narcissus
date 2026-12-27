"""CMB-lensing forward-model recipe: cosmology and latents to map and bandpowers.

Chain:
    theta -> shell spectra (`cosmology.theory`)
          -> lognormal matter shells (`fields.lognormal`)
          -> Born CMB-lensing convergence with high-z Gaussian tail (`fields.lensing`)
          -> observed masked noisy map `f_hat`
          -> spin-0 pseudo-C_l bandpowers `d` (`fields.sht`)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray
import numpy as np
import numpyro.distributions as dist

from ..cosmology import spectra, theory
from ..fields import lensing, lognormal, sht

__all__ = ["draw_latents", "simulate", "log_density"]


def _forward_signal(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> tuple[Float[Array, "n_shells npix"], Float[Array, "npix"]]:
    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    shells = cond["shells"]
    nside, lmax = int(cond["nside"]), int(cond["lmax"])

    shell_cls = theory.shell_cls_from_pk(cosmo, shells, lmax, theory.nonlinear_matter_power)
    delta = lognormal.lognormal_shells(shell_cls, latents["matter"], nside, lmax=lmax)
    cl_cmb_full = spectra.angular_cls(
        cosmo,
        [spectra.CMBLensing()],
        np.arange(lmax + 1),
        theory.nonlinear_matter_power,
        n_z=101,
    )[0, 0]
    kappa = lensing.born_cmb_lensing(
        cosmo,
        shells,
        delta,
        cl_cmb_full=cl_cmb_full,
        shell_cls=shell_cls,
        tail_latents=jnp.asarray(latents["tail"], dtype=delta.dtype),
        lmax=lmax,
    )
    return delta, kappa


def draw_latents(key: PRNGKeyArray, cond: Mapping[str, Any]) -> dict[str, Float[Array, "..."]]:
    """Draw unit-normal latents for matter shells, high-z tail, and pixel noise."""
    nside, lmax = int(cond["nside"]), int(cond["lmax"])
    n_shells = len(cond["shells"])
    n_real = (lmax + 1) ** 2
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    k_matter, k_tail, k_noise = jax.random.split(key, 3)
    return {
        "matter": jax.random.normal(k_matter, (n_shells, n_real), dtype=dtype),
        "tail": jax.random.normal(k_tail, (n_real,), dtype=dtype),
        "noise": jax.random.normal(k_noise, (sht.nside2npix(nside),), dtype=dtype),
    }


def simulate(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the deterministic CMB-lensing forward model and return the full trace."""
    delta, kappa = _forward_signal(theta, latents, cond)
    mask = jnp.asarray(cond["mask"], dtype=kappa.dtype)
    noise_sigma = jnp.asarray(cond["noise_sigma"], dtype=kappa.dtype)
    f_hat = mask * (kappa + noise_sigma * jnp.asarray(latents["noise"], dtype=kappa.dtype))
    d = sht.pseudo_cl_bandpowers(f_hat, cond["ell_edges"], int(cond["lmax"]), spin=0)
    return {"f": {"delta": delta, "kappa": kappa}, "f_hat": f_hat, "d": d}


def log_density(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    data: Float[ArrayLike, "npix"],
    cond: Mapping[str, Any],
) -> Float[Array, ""]:
    """Field-level log posterior of `theta` and field latents given an observed kappa map."""
    priors = cond["priors"]
    log_prior = sum(
        (jnp.sum(priors[name].log_prob(jnp.asarray(val))) for name, val in theta.items() if name in priors),
        jnp.asarray(0.0),
    )
    z_matter = jnp.asarray(latents["matter"])
    z_tail = jnp.asarray(latents["tail"])
    log_latents = -0.5 * (jnp.sum(z_matter * z_matter) + jnp.sum(z_tail * z_tail))

    _, kappa = _forward_signal(theta, latents, cond)
    mask = jnp.asarray(cond["mask"], dtype=kappa.dtype)
    noise_sigma = jnp.asarray(cond["noise_sigma"], dtype=kappa.dtype)
    observed = mask > 0.0
    scale = jnp.where(observed, mask * noise_sigma, 1.0)
    log_like = jnp.where(
        observed,
        dist.Normal(mask * kappa, scale).log_prob(jnp.asarray(data, dtype=kappa.dtype)),
        0.0,
    ).sum()
    return log_prior + log_latents + log_like
