"""Tomographic cosmic-shear forward-model recipe: cosmology and latents to catalogue, maps, and bandpowers.

Chain:
    theta -> shell spectra (`cosmology.theory`) -> lognormal shells (`fields.lognormal`)
          -> Born lensing + NLA alignments (`fields.lensing`, `fields.alignments`)
          -> true catalogue `c` (`galaxies.catalog.paint_sources`)
          -> measured catalogue `c_hat = cond["observe"](c, cond, latents["observe"])`
          -> weighted shear maps `f_hat` (`galaxies.catalog.weighted_shear_maps`)
          -> E-mode pseudo-C_l bandpowers `d` (`fields.sht.pseudo_cl_bandpowers`)
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray
import numpy as np
import numpyro.distributions as dist

from ..cosmology import spectra, theory
from ..fields import alignments, lensing, lognormal, nbody, sht
from ..galaxies import catalog, sources
from ..observe import selection

__all__ = ["draw_latents", "simulate", "log_density"]


def _log_prior(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    priors: Mapping[str, Any],
) -> Float[Array, ""]:
    return sum(
        (jnp.sum(priors[name].log_prob(jnp.asarray(val))) for name, val in theta.items() if name in priors),
        jnp.asarray(0.0),
    )


def _source_fields(
    cosmo: theory.Cosmology,
    shells: Any,
    delta: Float[Array, "n_shells npix"],
    theta: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> tuple[dict[str, Array], Array, Array, Array]:
    nside, lmax = int(cond["nside"]), int(cond["lmax"])
    rdtype = delta.dtype
    z_nz = jnp.asarray(cond["z_nz"], dtype=rdtype)
    nz = spectra.shift_stretch_nz(z_nz, jnp.asarray(cond["nz"], dtype=rdtype), shift=theta["dz"])
    # Shells of given comoving edges (`cond["chi_edges"]`, Mpc) are lensed as those cells.
    edges = cond.get("chi_edges")
    if edges is not None:
        edges = jnp.asarray(nbody.ramp_centres(edges, cond.get("ramp", 0.0)), dtype=rdtype) * (100.0 * cosmo.h / theory.C_KMS)
    kappa = lensing.born_tomographic_convergence(cosmo, shells, delta, z_nz, nz, chi_edges=edges)

    z_eff = jnp.asarray([s.zeff for s in shells], dtype=rdtype)
    p_bs = theory.partition_nz(np.asarray(cond["z_nz"]), nz, shells, method="restrict", normalize=True).T
    f_nla = alignments.nla_amplitude(cosmo, z_eff, a_ia=theta["a_ia"])
    kappa_ia = alignments.intrinsic_convergence(delta, f_nla, weights=p_bs)

    kappa_alm = jnp.stack([lensing.kappa_to_alm(k, lmax=lmax, niter=1, weights="uniform") for k in kappa], axis=0)

    source_bias = theta.get("source_bias", cond.get("source_bias"))
    source_mag_alpha = theta.get("source_mag_alpha", cond.get("source_mag_alpha"))
    if source_bias is not None or source_mag_alpha is not None:
        z_eff_l, w_lens, chi, e_z = lensing.shell_lensing_geometry(cosmo, shells, dtype=rdtype)
        kappa_s = lensing.born_lensing(
            delta, z_eff_l, w_lens, chi, e_z, cosmo.omega_m, quadrature=True, chi_edges=edges, return_shells=True,
        ).kappa_shells
        gamma_s = jnp.stack(
            [
                sht.alm2map(lensing.kappa_to_shear_alm(k, lmax=lmax, niter=1, weights="uniform"), nside, lmax=lmax, spin=2)
                for k in kappa_s
            ],
            axis=0,
        )
        d_alm = jnp.stack([sht.map2alm(d, lmax, spin=0, niter=1) for d in delta], axis=0)
        ia_s_alm = alignments.intrinsic_shear_alm(d_alm, f_nla)
        ia_s = jnp.stack([sht.alm2map(a, nside, lmax=lmax, spin=2) for a in ia_s_alm], axis=0)
        src = sources.source_shear_maps(
            kappa_s,
            gamma_s,
            p_bs,
            reduced_shear=True,
            delta_shells=delta,
            bias=source_bias,
            mag_alpha=source_mag_alpha,
            intrinsic_shells=ia_s,
        )
        eff_shear_alm = jnp.stack([sht.map2alm(m, lmax, spin=2, niter=1) for m in src.mean], axis=0)
        fields = {
            "delta": delta,
            "kappa": kappa,
            "kappa_ia": kappa_ia,
            "shear_alm": eff_shear_alm,
            "source_mean": src.mean,
            "source_number": src.number,
        }
        return fields, kappa_alm, eff_shear_alm, jnp.zeros_like(eff_shear_alm)

    shear_alm = jnp.stack([lensing.kappa_alm_to_shear_alm(a, lmax=lmax) for a in kappa_alm], axis=0)
    ia_alm = jnp.stack([lensing.kappa_to_shear_alm(k, lmax=lmax, niter=1, weights="uniform") for k in kappa_ia], axis=0)
    fields = {"delta": delta, "kappa": kappa, "kappa_ia": kappa_ia, "shear_alm": shear_alm + ia_alm}
    return fields, kappa_alm, shear_alm, ia_alm


def _forward_fields(
    theta: Mapping[str, Float[ArrayLike, "..."]], latents: Mapping[str, Float[ArrayLike, "..."]], cond: Mapping[str, Any],
) -> tuple[dict[str, Array], Array, Array, Array]:
    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    shells = cond["shells"]
    nside, lmax = int(cond["nside"]), int(cond["lmax"])
    shell_cls = theory.shell_cls_from_pk(cosmo, shells, lmax, theory.nonlinear_matter_power)
    delta = lognormal.lognormal_shells(shell_cls, latents["matter"], nside, lmax=lmax)
    return _source_fields(cosmo, shells, delta, theta, cond)


def _intrinsic_shapes(
    latents: Mapping[str, Any], cond: Mapping[str, Any], rdtype: Any,
) -> tuple[Float[Array, "n_gal"], Float[Array, "n_gal"]]:
    n_gal = int(np.shape(cond["ra"])[0])
    sigma_e = catalog.per_galaxy(cond["sigma_e"], cond["tomo_bin"], n_gal, rdtype)
    u_mod = jnp.clip(jnp.asarray(latents["e_mod"], dtype=rdtype), 1e-12, 1.0 - 1e-12)
    e_mod = sigma_e * jnp.sqrt(-2.0 * jnp.log(u_mod))
    rotation_angle = (2.0 * math.pi) * jnp.asarray(latents["rotation"], dtype=rdtype)
    return e_mod, rotation_angle


def _paint_and_observe(
    theta: Mapping[str, Float[ArrayLike, "..."]], alms: tuple[Array, Array, Array], e_mod: Array,
    rotation_angle: Array, obs_latents: Mapping[str, ArrayLike], cond: Mapping[str, Any],
    *, source_number: Array | None = None,
) -> tuple[dict[str, Array], dict[str, Array], Float[Array, "n_bins 2 npix"], Float[Array, "n_bins"]]:
    kappa_alm, shear_alm, ia_alm = alms
    tomo_bin = np.asarray(cond["tomo_bin"], dtype=np.int64)
    has_src_effects = source_number is not None
    gamma_ia = None if has_src_effects else alignments.intrinsic_shear_at(cond["ra"], cond["dec"], ia_alm, index=tomo_bin)
    weight = jnp.asarray(cond["weight"], dtype=e_mod.dtype)
    if has_src_effects and cond.get("modulate_source_weights", False):
        n_at_gal = selection._pixel_values(source_number, cond["ra"], cond["dec"])[tomo_bin, np.arange(tomo_bin.size)]
        weight = weight * n_at_gal
    c = catalog.paint_sources(
        cond["ra"], cond["dec"], e_mod, weight=weight, kappa_alm=kappa_alm,
        shear_alm=shear_alm, tomo_bin=tomo_bin, rotation_angle=rotation_angle,
        intrinsic_shear=gamma_ia, reduced_shear=not has_src_effects, composition="seitz_schneider",
        spin2="IAU", lmax=int(cond["lmax"]),
    ).as_dict()
    if has_src_effects:
        # `eff_shear_alm` holds reduced shear `g`, so `paint_sources(..., reduced_shear=False).as_dict()`
        # places `g` in `c["gamma"]`; restore shear `gamma = g * (1 - kappa)` so observers never divide twice.
        c["gamma"] = c["gamma"] * (1.0 - c["kappa"])[:, None]
    c_hat = cond["observe"](c, {**cond, "m": theta["m"]}, obs_latents)
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    f_hat, norms = catalog.weighted_shear_maps(
        cond["ra"], cond["dec"], c_hat["e"], c_hat["weight"], cond["tomo_bin"],
        int(cond["nside"]), n_bins, response=cond["response"], spin2="IAU",
    )
    return c, c_hat, f_hat, norms


def draw_latents(key: PRNGKeyArray, cond: Mapping[str, Any]) -> dict[str, Any]:
    """Draw unit-normal and uniform-[0, 1) latents for matter, intrinsic shapes, and observation."""
    lmax, n_shells, n_gal = int(cond["lmax"]), len(cond["shells"]), int(np.shape(cond["ra"])[0])
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    k_matter, k_emod, k_rot, k_obs = jax.random.split(key, 4)
    return {
        "matter": jax.random.normal(k_matter, (n_shells, (lmax + 1) ** 2), dtype=dtype),
        "e_mod": jax.random.uniform(k_emod, (n_gal,), dtype=dtype),
        "rotation": jax.random.uniform(k_rot, (n_gal,), dtype=dtype),
        "observe": cond["draw_observe_latents"](k_obs, cond, n_gal, dtype=dtype),
    }


def _source_log_like(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    alms: tuple[Array, Array, Array],
    rdtype: Any,
    data: Float[ArrayLike, "n_bins 2 npix"],
    cond: Mapping[str, Any],
    latents: Mapping[str, Any],
    *,
    source_number: Array | None = None,
) -> Float[Array, ""]:
    n_gal = int(np.shape(cond["ra"])[0])
    zeros_gal = jnp.zeros(n_gal, dtype=rdtype)
    if "observe" in latents:
        zero_obs = jax.tree.map(jnp.zeros_like, latents["observe"])
    elif "draw_observe_latents" in cond:
        obs_shapes = jax.eval_shape(
            lambda: cond["draw_observe_latents"](jax.random.key(0), cond, n_gal, dtype=rdtype)
        )
        zero_obs = jax.tree.map(lambda s: jnp.zeros(s.shape, dtype=s.dtype), obs_shapes)
    else:
        zero_obs = {"z_shape": jnp.zeros((n_gal, 2), dtype=rdtype)}
    _, c_hat_sig, model_f_hat, norms = _paint_and_observe(
        theta, alms, zeros_gal, zeros_gal, zero_obs, cond, source_number=source_number,
    )

    sigma_e = catalog.per_galaxy(cond["sigma_e"], cond["tomo_bin"], n_gal, rdtype)
    sigma_meas = catalog.per_galaxy(cond["sigma_meas"], cond["tomo_bin"], n_gal, rdtype)
    gal_var = sigma_e * sigma_e + sigma_meas * sigma_meas
    if source_number is not None and cond.get("modulate_source_weights", False):
        tomo_bin = np.asarray(cond["tomo_bin"], dtype=np.int64)
        n_at_gal = selection._pixel_values(source_number, cond["ra"], cond["dec"])[tomo_bin, np.arange(tomo_bin.size)]
        gal_var = gal_var / jnp.where(n_at_gal > 0.0, n_at_gal, 1.0)
    var_pix = catalog.weighted_shear_variance(
        cond["ra"], cond["dec"], gal_var,
        c_hat_sig["weight"], cond["tomo_bin"], int(cond["nside"]), int(np.asarray(cond["nz"]).shape[0]), norms,
    )
    observed = var_pix > 0.0
    sigma_pix = jnp.sqrt(jnp.where(observed, var_pix, 1.0))[:, None, :]
    return jnp.where(
        observed[:, None, :],
        dist.Normal(model_f_hat, sigma_pix).log_prob(jnp.asarray(data, dtype=rdtype)),
        0.0,
    ).sum()


def simulate(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Any],
    cond: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the deterministic tomographic cosmic-shear forward model and return the full trace."""
    fields, *alms = _forward_fields(theta, latents, cond)
    e_mod, rotation_angle = _intrinsic_shapes(latents, cond, fields["delta"].dtype)
    c, c_hat, f_hat, _ = _paint_and_observe(
        theta, tuple(alms), e_mod, rotation_angle, latents["observe"], cond,
        source_number=fields.get("source_number"),
    )
    d = sht.pseudo_cl_bandpowers(f_hat, cond["ell_edges"], int(cond["lmax"]), spin=2)
    return {"f": fields, "c": c, "c_hat": c_hat, "f_hat": f_hat, "d": d}


def log_density(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Any],
    data: Float[ArrayLike, "n_bins 2 npix"],
    cond: Mapping[str, Any],
) -> Float[Array, ""]:
    """Field-level log posterior of `theta` and `latents['matter']` given weighted shear maps."""
    z_matter = jnp.asarray(latents["matter"])
    log_latents = -0.5 * jnp.sum(z_matter * z_matter)
    fields, *alms = _forward_fields(theta, latents, cond)
    log_like = _source_log_like(
        theta, tuple(alms), fields["delta"].dtype, data, cond, latents,
        source_number=fields.get("source_number"),
    )
    return _log_prior(theta, cond["priors"]) + log_latents + log_like
