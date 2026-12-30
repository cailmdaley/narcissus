"""Tomographic 3x2pt forward-model recipe with per-bin galaxy bias in `theta`.

Chain:
    theta -> shell spectra (`cosmology.theory`) -> lognormal shells (`fields.lognormal`)
          -> lens operator basis + projected `galaxies.clustering.hybrid_bias`
          -> expected lens count maps `i`, noisy count maps `i_hat`, weighted
             overdensity maps `f_hat["lens"]`
          -> shared source chain from `recipes.shear` (Born lensing, NLA alignments,
             `paint_sources`, `cond["observe"]`, `weighted_shear_maps`)
          -> 3x2pt pseudo-C_l bandpowers `d = {"gg", "gs", "ss"}` (`fields.sht`)

Bias coefficients (`b1`, `b2`, `bs`, `bnabla` per lens bin) follow the Lagrangian
convention of `galaxies.clustering.hybrid_bias`: `delta_g = delta_m + b1 O_delta +
(b2 / 2) O_delta2 + bs O_s2 + bnabla O_nabla2delta`, so the large-scale Eulerian
linear bias is `1 + b1` and `bnabla` has units of Mpc^2. On lognormal shells, the
operator basis uses the angular tidal field `clustering.tidal_field` and the Limber
angular Laplacian `-ell (ell + 1) / chi_eff^2` in place of advected particle
operators (which `nbody.pm_shells(..., operators=nbody.SCALAR_OPERATORS)` supplies
in the HOD closure check).

With `cond["gravity"] = "lpt"` or `"pm"` the matter comes from one initial density field
instead: `latents["matter"]` is white noise on an `(n, n, n)` lattice, `nbody.linear_field`
gives it the linear spectrum of `theta`, and `nbody.lpt_shells` or `nbody.pm_shells` moves the
particles to their lightcone crossing and paints the shells. Lens counts, convergence, shear
and alignments are then functions of that one field. `cond` needs `n_particles`, `box_size`
(Mpc), `chi_edges` (Mpc), `k_lin` (Mpc^-1) and `shells = nbody.shell_windows(cosmo, chi_edges)`;
`observer`, `periodic` and `gravity_kwargs` are passed on. To sample the field, or to follow
any gradient of `log_density`, also give `ramp` (Mpc), the width across which neighbouring
shells share their particles, to `cond` and to `nbody.shell_windows`: without it each particle
is in one shell, `log_density` jumps when a particle crosses an edge, and the gradient does
not see the jumps. Two limits. `k_lin` must span
the box's modes: outside it the spectrum is held at its end value. `shells` stay at the
cosmology they were made with, so redshift distributions and lensing cells drift from the
matter if `omega_m` is sampled far from it.

Lens galaxies are represented on a fixed HEALPix grid as a count map multiplied by
a pixel weight (mask times selection), keeping shapes static and differentiable.
`simulate` adds unit-normal Gaussian shot noise with variance `max(lambda, 0)`; for
discrete Poisson counts outside the differentiable path, draw
`jax.random.poisson(key, trace["i"])`. `log_density` evaluates a joint field-level
posterior using a pixel-space Gaussian count likelihood `Normal(lambda, sqrt(lambda))`
on observed lens pixels (`data["lens"]`) plus the pixel-space Gaussian shear
likelihood of `recipes.shear` on `data["shear"]`.

The galaxy-galaxy lensing cross-spectra `d["gs"]` negate the HEALPix spin-2 E-mode
cross-spectrum (`-alm2cl(g_alm, E_alm)`) so that positive `C_ell^{g kappa}` produces
positive `d["gs"]`, matching `cosmology.spectra.angular_cls`.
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
from ..fields import lensing, lognormal, nbody, sht
from ..galaxies import clustering
from . import shear

__all__ = ["draw_latents", "simulate", "log_density"]


def _shells(cond: Mapping[str, Any]) -> Any:
    """The shells that redshift distributions are divided among.

    `nbody.shell_windows` weights each shell by volume, `chi^2 / E`, which is right for its
    spectrum. A galaxy at redshift `z` belongs to the shell that holds `z`, whatever the
    volume there, so the division uses windows of height one. With `cond["ramp"]` the windows
    overlap, and a galaxy on a ramp is shared as a particle there is: each window over the
    sum of all, in which the volume cancels.
    """
    if cond.get("gravity") is None:
        return cond["shells"]
    # NumPy, not JAX: `theory.partition_nz` needs the windows concrete when `log_density` is compiled.
    if cond.get("ramp", 0.0):
        if any(np.asarray(near.za)[-1] <= np.asarray(far.za)[0] for near, far in zip(cond["shells"][:-1], cond["shells"][1:])):
            raise ValueError('cond["shells"] have hard edges but cond["ramp"] is set: build them with nbody.shell_windows(..., ramp=ramp)')
        out = []
        for s in cond["shells"]:
            total = sum(np.interp(s.za, t.za, t.wa, left=0.0, right=0.0) for t in cond["shells"])
            share = np.divide(np.asarray(s.wa), total, out=np.ones_like(total), where=total > 0.0)
            out.append(theory.RadialWindow(za=s.za, wa=share, zeff=s.zeff))
        return out
    return [theory.RadialWindow(za=s.za, wa=np.ones(len(s.wa)), zeff=s.zeff) for s in cond["shells"]]


def _forward_matter(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Any],
    cond: Mapping[str, Any],
) -> tuple[theory.Cosmology, Float[Array, "n_shells npix"]]:
    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    nside, lmax = int(cond["nside"]), int(cond["lmax"])
    gravity = cond.get("gravity")
    if gravity is None:
        shell_cls = theory.shell_cls_from_pk(cosmo, cond["shells"], lmax, theory.nonlinear_matter_power)
        return cosmo, lognormal.lognormal_shells(shell_cls, latents["matter"], nside, lmax=lmax)
    k = jnp.asarray(cond["k_lin"])
    linear = nbody.linear_field(
        jnp.asarray(latents["matter"]), float(cond["box_size"]), k, theory.linear_matter_power(cosmo, k, 0.0),
    )
    shells_fn = {"lpt": nbody.lpt_shells, "pm": nbody.pm_shells}[gravity]
    delta = shells_fn(
        cosmo, linear, box_size=float(cond["box_size"]), chi_edges=cond["chi_edges"], nside=nside, ramp=float(cond.get("ramp", 0.0)),
        observer=cond.get("observer", (0.0, 0.0, 0.0)), periodic=cond.get("periodic", True),
        **cond.get("gravity_kwargs", {}),
    )
    # Particles are single precision; the likelihood sums over pixels in the session's precision.
    return cosmo, delta.astype(jnp.float64 if jax.config.jax_enable_x64 else delta.dtype)


def _lens_fields(
    cosmo: theory.Cosmology,
    delta: Float[Array, "n_shells npix"],
    theta: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> tuple[Float[Array, "n_lens npix"], dict[str, Array], Float[Array, "n_lens npix"], Float[Array, "n_lens npix"], Float[Array, "n_lens npix"] | None]:
    shells = _shells(cond)
    nside, lmax = int(cond["nside"]), int(cond["lmax"])
    rdtype = delta.dtype
    z_eff = jnp.asarray([s.zeff for s in shells], dtype=rdtype)
    chi_eff = theory.comoving_distance(cosmo, z_eff)
    ell = jnp.arange(lmax + 1, dtype=rdtype)

    delta_alm = jnp.stack([sht.map2alm(d, lmax, spin=0, niter=1) for d in delta], axis=0)
    s2 = jnp.stack([clustering.tidal_field(a, nside, lmax=lmax) for a in delta_alm], axis=0)
    lap = jnp.stack(
        [
            sht.alm2map(
                sht.almxfl(delta_alm[s], -ell * (ell + 1.0) / (chi_eff[s] * chi_eff[s]), lmax=lmax),
                nside, lmax=lmax, spin=0,
            )
            for s in range(delta.shape[0])
        ],
        axis=0,
    )
    basis = {
        "1": 1.0 + delta,
        "delta": delta,
        "delta2": delta * delta - jnp.mean(delta * delta, axis=-1, keepdims=True),
        "s2": s2 - jnp.mean(s2, axis=-1, keepdims=True),
        "nabla2delta": lap,
    }

    z_lens = jnp.asarray(cond["z_lens"], dtype=rdtype)
    nz_lens = spectra.shift_stretch_nz(z_lens, jnp.asarray(cond["nz_lens"], dtype=rdtype), shift=theta["dz_lens"])
    p_lens = theory.partition_nz(np.asarray(cond["z_lens"]), nz_lens, shells, method="restrict", normalize=True).T
    proj_basis = {name: p_lens @ field for name, field in basis.items()}
    delta_g = clustering.hybrid_bias(
        proj_basis, b1=theta["b1"], b2=theta["b2"], bs=theta["bs"], bnabla=theta["bnabla"],
    )

    n_lens, npix = delta_g.shape
    ngal = jnp.broadcast_to(jnp.asarray(cond["ngal_lens"], dtype=rdtype), (n_lens,))[:, None]
    w_lens = jnp.broadcast_to(jnp.asarray(cond["lens_weight"], dtype=rdtype), (n_lens, npix))
    mean_counts = ngal * (clustering.ARCMIN2_SPHERE / npix) * w_lens
    lam = mean_counts * jnp.maximum(1.0 + delta_g, 0.0)
    lens_mag_alpha = theta.get("lens_mag_alpha", cond.get("lens_mag_alpha"))
    kappa_lens = None
    if lens_mag_alpha is not None:
        edges = cond.get("chi_edges")
        if edges is not None:
            edges = jnp.asarray(nbody.ramp_centres(edges, cond.get("ramp", 0.0)), dtype=rdtype) * (100.0 * cosmo.h / theory.C_KMS)
        kappa_lens = lensing.born_tomographic_convergence(cosmo, shells, delta, z_lens, nz_lens, chi_edges=edges)
        alpha_l = jnp.broadcast_to(jnp.asarray(lens_mag_alpha, dtype=rdtype), (n_lens,))[:, None]
        lam = lam * jnp.maximum(1.0 + 2.0 * (alpha_l - 1.0) * kappa_lens, 0.0)
    return delta_g, proj_basis, lam, mean_counts, kappa_lens


def draw_latents(key: PRNGKeyArray, cond: Mapping[str, Any]) -> dict[str, Any]:
    """Draw unit-normal and uniform-[0, 1) latents for matter, lens shot noise, shapes, and observation."""
    k_shear, k_lens = jax.random.split(key, 2)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    n_lens = int(np.asarray(cond["nz_lens"]).shape[0])
    latents = shear.draw_latents(k_shear, cond)
    if cond.get("gravity") is not None:
        n = int(cond["n_particles"])
        latents["matter"] = jax.random.normal(jax.random.fold_in(key, 2), (n, n, n), dtype=jnp.float32)
    latents["lens"] = jax.random.normal(k_lens, (n_lens, sht.nside2npix(int(cond["nside"]))), dtype=dtype)
    return latents


# @sc [decision:spin2_convention,label:coupling] threextwopt-ggl-sign-flip
# d['gs'] = -alm2cl(g_alm, E_alm) compensates the HEALPix spin-2 E-mode sign so positive C_l^{g kappa} produces positive galaxy-galaxy lensing.
def simulate(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Any],
    cond: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the deterministic tomographic 3x2pt forward model and return the full trace."""
    cosmo, delta = _forward_matter(theta, latents, cond)
    fields, *alms = shear._source_fields(cosmo, _shells(cond), delta, theta, cond)
    delta_g, proj_basis, lam, mean_counts, kappa_lens = _lens_fields(cosmo, delta, theta, cond)
    fields = {**fields, "delta_g": delta_g, "basis": proj_basis}
    if kappa_lens is not None:
        fields["kappa_lens"] = kappa_lens

    obs_lens = lam > 0.0
    sigma_lens = jnp.where(obs_lens, jnp.sqrt(jnp.where(obs_lens, lam, 1.0)), 0.0)
    counts = lam + sigma_lens * jnp.asarray(latents["lens"], dtype=delta.dtype)
    delta_hat = (counts - mean_counts) / jnp.mean(mean_counts, axis=-1, keepdims=True)

    e_mod, rotation_angle = shear._intrinsic_shapes(latents, cond, delta.dtype)
    c, c_hat, shear_maps, _ = shear._paint_and_observe(
        theta, tuple(alms), e_mod, rotation_angle, latents["observe"], cond,
        source_number=fields.get("source_number"),
    )

    lmax = int(cond["lmax"])
    ell_edges = cond["ell_edges"]
    g_alm = jnp.stack([sht.map2alm(m, lmax, spin=0, niter=0) for m in delta_hat], axis=0)
    e_alm = jnp.stack([sht.map2alm(m, lmax, spin=2, niter=0)[0] for m in shear_maps], axis=0)
    win = jnp.asarray(sht._tophat_bandpower_windows(ell_edges, lmax), dtype=delta.dtype)
    d = {
        "gg": sht.alm_bandpowers(g_alm, ell_edges, lmax=lmax),
        "gs": jnp.stack(
            [win @ (-sht.alm2cl(g_alm[i], e_alm[j], lmax=lmax)) for i in range(g_alm.shape[0]) for j in range(e_alm.shape[0])],
            axis=0,
        ),
        "ss": sht.alm_bandpowers(e_alm, ell_edges, lmax=lmax),
    }
    return {
        "f": fields, "c": c, "i": lam, "i_hat": counts, "c_hat": c_hat,
        "f_hat": {"lens": delta_hat, "shear": shear_maps}, "d": d,
    }


def log_density(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Any],
    data: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
) -> Float[Array, ""]:
    """Field-level log posterior of `theta` and `latents['matter']` given lens counts and shear maps.

    Expects `data = {"lens": counts, "shear": shear_maps}` matching `trace["i_hat"]` and
    `trace["f_hat"]["shear"]`. Evaluates a Gaussian lens-count likelihood on observed footprint
    pixels (`mean_counts > 0`) with variance floored at `0.01 * mean_counts` so negative
    `1 + delta_g` proposals remain penalized and differentiable, plus the pixel-space Gaussian
    shear likelihood from `recipes.shear`.
    """
    z_matter = jnp.asarray(latents["matter"])
    log_latents = -0.5 * jnp.sum(z_matter * z_matter)
    cosmo, delta = _forward_matter(theta, latents, cond)
    fields, *alms = shear._source_fields(cosmo, _shells(cond), delta, theta, cond)
    delta_g, _, lam, mean_counts, kappa_lens = _lens_fields(cosmo, delta, theta, cond)

    obs_lens = mean_counts > 0.0
    mu_lens = mean_counts * (1.0 + delta_g)
    if kappa_lens is not None:
        lens_mag_alpha = theta.get("lens_mag_alpha", cond.get("lens_mag_alpha"))
        alpha_l = jnp.broadcast_to(jnp.asarray(lens_mag_alpha, dtype=delta.dtype), (delta_g.shape[0],))[:, None]
        mu_lens = mu_lens * (1.0 + 2.0 * (alpha_l - 1.0) * kappa_lens)
    var_lens = jnp.maximum(lam, 1e-2 * mean_counts)
    sigma_lens = jnp.sqrt(jnp.where(obs_lens, var_lens, 1.0))
    log_like_lens = jnp.where(
        obs_lens,
        dist.Normal(mu_lens, sigma_lens).log_prob(jnp.asarray(data["lens"], dtype=delta.dtype)),
        0.0,
    ).sum()
    log_like_shear = shear._source_log_like(
        theta, tuple(alms), delta.dtype, data["shear"], cond, latents,
        source_number=fields.get("source_number"),
    )
    return shear._log_prior(theta, cond["priors"]) + log_latents + log_like_lens + log_like_shear
