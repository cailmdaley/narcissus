"""Differentiable Born multi-plane convergence and spherical kappa-to-shear transforms.

Matches GLASS's `MultiPlaneConvergence`, `multi_plane_matrix`, and
`from_convergence(..., shear=True)` conventions while keeping the forward
pipeline pure JAX and end-to-end differentiable.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import importlib
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float
import numpy as np

from ..cosmology import theory


class _LazySubmodule:
    """Defer optional SHT/CMB imports (`jaxbind`/`ducc0`) until map transforms run."""

    def __init__(self, name: str):
        self._name = name
        self._mod = None

    def __getattr__(self, attr: str):
        if self._mod is None:
            self._mod = importlib.import_module(f".{self._name}", __package__)
        return getattr(self._mod, attr)


_gpu_sht = _LazySubmodule("_gpu_sht")
cmb = _LazySubmodule("cmb")
lognormal = _LazySubmodule("lognormal")
sht = _LazySubmodule("sht")


def shell_lensing_weight(za: ArrayLike, wa: ArrayLike, zeff: ArrayLike) -> jax.Array:
    """Effective redshift width `integral(wa dz) / wa(zeff)` matching GLASS `add_window`."""
    za = jnp.asarray(za)
    wa = jnp.asarray(wa)
    return jnp.trapezoid(wa, za) / jnp.interp(zeff, za, wa)


def flat_lcdm_background(
    z: ArrayLike,
    omega_m0: ArrayLike,
    omega_de0: ArrayLike | None = None,
    omega_r0: ArrayLike = 0.0,
    *,
    n_quad: int = 32,
) -> tuple[jax.Array, jax.Array]:
    """Return dimensionless `(chi(z), H(z)/H0)` for flat LCDM via Gauss-Legendre quadrature.

    Integrates in `u = (1 + z)^(-1/2)` so the integrand is smooth and bounded
    from `z = 0` through recombination (`z_* ~ 1090`).
    """
    z = jnp.asarray(z)
    dtype = z.dtype
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    or0 = jnp.asarray(omega_r0, dtype=dtype)
    ode0 = (1.0 - om0 - or0) if omega_de0 is None else jnp.asarray(omega_de0, dtype=dtype)

    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    nodes_j = jnp.asarray(nodes, dtype=dtype)
    weights_j = jnp.asarray(weights, dtype=dtype)

    # Substitute u = (1 + z)^(-1/2): dz / E(z) = 2 du / sqrt(or0 / u^2 + om0 + ode0 * u^6)
    u_min = (1.0 + z) ** (-0.5)
    half_du = 0.5 * (1.0 - u_min)
    u_grid = u_min[..., None] + half_du[..., None] * (nodes_j + 1.0)
    integrand = 2.0 / jnp.sqrt(or0 / (u_grid * u_grid) + om0 + ode0 * (u_grid**6))
    chi = jnp.sum(weights_j * integrand, axis=-1) * half_du

    zp1 = 1.0 + z
    h_over_h0 = jnp.sqrt(or0 * (zp1**4) + om0 * (zp1**3) + ode0)
    return chi, h_over_h0


def _transverse_distance_between(
    x1: jax.Array, x2: jax.Array, omega_k0: jax.Array
) -> jax.Array:
    """Dimensionless transverse comoving distance D_M(z1, z2) / D_H from D_M(z)/D_H."""
    return x2 * jnp.sqrt(1.0 + omega_k0 * x1 * x1) - x1 * jnp.sqrt(1.0 + omega_k0 * x2 * x2)


def born_recurrence_coeffs(
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-shell `(t_i, f_i)` coefficients of the Born three-term recurrence.

    Matches `glass.MultiPlaneConvergence.add_plane`:
        kappa[i] = (1 - t_i) * kappa[i - 2] + t_i * kappa[i - 1] + f_i * delta[i - 1]
    with `kappa[-1] = kappa[-2] = 0`, `delta[-1] = 0`.
    """
    z_eff = jnp.asarray(z_eff)
    dtype = z_eff.dtype
    w_lens = jnp.asarray(w_lens, dtype=dtype)
    chi = jnp.asarray(chi, dtype=dtype)
    h_over_h0 = jnp.asarray(h_over_h0, dtype=dtype)
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    ok0 = jnp.asarray(omega_k0, dtype=dtype)

    n_shells = z_eff.shape[0]
    t_list = []
    f_list = []

    z2 = jnp.asarray(0.0, dtype=dtype)
    z3 = jnp.asarray(0.0, dtype=dtype)
    x2 = jnp.asarray(0.0, dtype=dtype)
    x3 = jnp.asarray(0.0, dtype=dtype)
    e2 = jnp.asarray(1.0, dtype=dtype)
    e3 = jnp.asarray(1.0, dtype=dtype)
    w2 = jnp.asarray(0.0, dtype=dtype)
    w3 = jnp.asarray(0.0, dtype=dtype)
    r23 = jnp.asarray(1.0, dtype=dtype)

    for i in range(n_shells):
        x1, x2, x3 = x2, x3, chi[i]
        z2, z3 = z3, z_eff[i]
        e2, e3 = e3, h_over_h0[i]
        w2, w3 = w3, w_lens[i]

        r12 = r23
        r13 = _transverse_distance_between(x1, x3, ok0) / x3
        r23 = _transverse_distance_between(x2, x3, ok0) / x3
        t_i = r13 / r12

        f_i = 1.5 * om0 * (x2 * r23) * ((1.0 + z2) / e2) * w2
        t_list.append(t_i)
        f_list.append(f_i)

    return jnp.stack(t_list), jnp.stack(f_list)


_born_recurrence_coeffs = born_recurrence_coeffs


def born_convergence(
    delta_shells: ArrayLike,
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
) -> jax.Array:
    """Compute multi-plane Born convergence maps `(S, ...)` from matter shells `(S, ...)`.

    Parameters
    ----------
    delta_shells
        Matter overdensity shells with leading axis of length `n_shells`.
    z_eff
        Effective redshift of each shell (strictly increasing).
    w_lens
        Lensing weight of each shell (`integral(wa dz) / wa(zeff)`).
    chi
        Dimensionless transverse comoving distance `D_M(z_eff) / D_H` per shell.
    h_over_h0
        Dimensionless Hubble rate `H(z_eff) / H_0` per shell.
    omega_m0
        Present-day total matter density parameter `Omega_m0` for total-matter
        shells `delta_tot` (e.g. from `camb_matter_shell_cls(..., target="delta_tot")`).
        Note that `glass.ext.camb.matter_cls` returns CAMB `"counts"` (CDM-only
        `delta_cdm`) spectra, which inflate lensing power by `(1 - f_nu)^-2` at
        `k >> k_fs` plus a redshift-dependent CDM-vs-baryon lag (`+0.2–0.7%`) when
        weighted by total `Omega_m0`.
    omega_k0
        Present-day curvature density parameter `Omega_k0` (default `0.0`).

    Returns
    -------
    kappa_shells
        Born convergence field at each shell's source plane, same shape as `delta_shells`.
    """
    delta_shells = jnp.asarray(delta_shells)
    t_arr, f_arr = born_recurrence_coeffs(
        z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0
    )
    map_dtype = delta_shells.dtype
    t_arr = t_arr.astype(map_dtype)
    f_arr = f_arr.astype(map_dtype)
    one = jnp.asarray(1.0, dtype=map_dtype)
    n_shells = delta_shells.shape[0]
    delta_list = [x[0] for x in jnp.split(delta_shells, n_shells, axis=0)]
    zeros = jnp.zeros_like(delta_list[0])
    kappa2 = zeros
    kappa3 = zeros
    delta3 = zeros
    kappas = []
    for i in range(n_shells):
        delta2, delta3 = delta3, delta_list[i]
        kappa_next = (one - t_arr[i]) * kappa2 + t_arr[i] * kappa3 + f_arr[i] * delta2
        kappa2, kappa3 = kappa3, kappa_next
        kappas.append(kappa3)
    return jnp.stack(kappas, axis=0)


def born_weights_matrix(
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
) -> jax.Array:
    """Return strictly lower-triangular `(S, S)` Born transfer matrix `W` (`kappa = W @ delta`).

    Matches `glass.multi_plane_matrix`.
    """
    n_shells = jnp.asarray(z_eff).shape[0]
    eye = jnp.eye(n_shells, dtype=jnp.asarray(z_eff).dtype)
    return born_convergence(eye, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0)


def _z_of_chi(
    chi_q: jax.Array, z_eff: jax.Array, chi: jax.Array, h_over_h0: jax.Array, omega_k0: jax.Array
) -> jax.Array:
    """Cubic Hermite interpolation of `z(D_M)` through the origin and the shell centres.

    Slopes are `dz / dD_M = E(z) / sqrt(1 + Omega_k D_M^2)`, with `E(0) = 1`; beyond the
    last shell centre the last cubic is extrapolated.
    """
    zero = jnp.zeros((1,), dtype=chi.dtype)
    knots = jnp.concatenate([zero, chi])
    z_k = jnp.concatenate([zero, z_eff])
    slope = jnp.concatenate([zero + 1.0, h_over_h0]) / jnp.sqrt(1.0 + omega_k0 * knots**2)
    k = jnp.clip(jnp.searchsorted(knots, chi_q) - 1, 0, chi.shape[0] - 1)
    x0, x1 = knots[k], knots[k + 1]
    h = x1 - x0
    t = (chi_q - x0) / h
    return (
        (1.0 + 2.0 * t) * (1.0 - t) ** 2 * z_k[k]
        + t * (1.0 - t) ** 2 * h * slope[k]
        + t**2 * (3.0 - 2.0 * t) * z_k[k + 1]
        + t**2 * (t - 1.0) * h * slope[k + 1]
    )


def shell_cells(chi: jax.Array) -> jax.Array:
    """Quadrature cells `(S + 1,)` for shells centred at `chi`: midpoints between neighbouring centres.

    The first cell starts at the observer and the last extends half a spacing beyond the
    last centre. For top-hat shells on a uniform distance grid these are the shell edges;
    for GLASS linear windows they are the midpoints between window peaks.
    """
    chi = jnp.asarray(chi)
    mid = 0.5 * (chi[1:] + chi[:-1])
    top = 2.0 * chi[-1:] if chi.shape[0] == 1 else chi[-1:] + 0.5 * (chi[-1:] - chi[-2:-1])
    return jnp.concatenate([jnp.zeros((1,), dtype=chi.dtype), mid, top])


# @sc [decision:lightcone_engine.born_integration]
def born_quadrature_weights(
    chi_sources: ArrayLike,
    z_eff: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
    *,
    chi_edges: ArrayLike | None = None,
    n_quad: int = 16,
) -> jax.Array:
    """Born weights `(*chi_sources.shape, S)` from the lensing kernel integrated over each shell's cell.

    Shell `j` stands for the matter in its cell `[chi_lo, chi_hi]` (`chi_edges`, default
    `shell_cells(chi)`). Its weight for a source at `chi_s` is

        1.5 * omega_m0 * integral_{chi_lo}^{min(chi_hi, chi_s)} (1 + z) D_M D_M(chi, chi_s) / D_M(chi_s) dchi_r,

    evaluated with `n_quad`-node Gauss-Legendre quadrature on the truncated cell, so the
    integrand never crosses the kink at `chi_s` and a source inside a cell is lensed by
    the matter in front of it in that cell. Distances are `D_M / D_H` as in `chi`;
    `dchi_r = dD_M / sqrt(1 + Omega_k D_M^2)` is the radial element, and `z(D_M)` is
    interpolated through the shell centres (`_z_of_chi`), so the caller's background is used.
    """
    chi = jnp.asarray(chi)
    dtype = chi.dtype
    z_eff = jnp.asarray(z_eff, dtype=dtype)
    h_over_h0 = jnp.asarray(h_over_h0, dtype=dtype)
    edges = shell_cells(chi) if chi_edges is None else jnp.asarray(chi_edges, dtype=dtype)
    chi_s = jnp.asarray(chi_sources, dtype=dtype)
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    ok0 = jnp.asarray(omega_k0, dtype=dtype)
    nodes, gl_w = np.polynomial.legendre.leggauss(int(n_quad))

    xs = chi_s[..., None]
    lo, hi = edges[:-1], edges[1:]
    upper = jnp.clip(xs, lo, hi)
    half = 0.5 * (upper - lo)
    chi_q = (0.5 * (upper + lo))[..., None] + half[..., None] * jnp.asarray(nodes, dtype=dtype)
    z_q = _z_of_chi(chi_q, z_eff, chi, h_over_h0, ok0)
    xs_q = jnp.where(xs > 0.0, xs, 1.0)[..., None]  # a source at the observer has zero weight
    r_q = _transverse_distance_between(chi_q, xs_q, ok0) / xs_q
    integrand = (1.0 + z_q) * chi_q * r_q / jnp.sqrt(1.0 + ok0 * chi_q**2)
    return 1.5 * om0 * half * jnp.sum(jnp.asarray(gl_w, dtype=dtype) * integrand, axis=-1)


def born_weights(
    chi_sources: ArrayLike,
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
    *,
    quadrature: bool = True,
    chi_edges: ArrayLike | None = None,
) -> jax.Array:
    """Born weights `(*chi_sources.shape, S)`: convergence of a source at `chi_s` is `w @ delta`.

    With `quadrature=True` (default), `born_quadrature_weights`. With `quadrature=False`,
    GLASS's point weights, which put each shell's matter at `chi_j`:
    `1.5 * omega_m0 * chi_j * D_M(chi_j, chi_s) / D_M(chi_s) * (1 + z_j) / E_j * w_lens_j`
    for `chi_j < chi_s`; at the shell planes (`chi_sources = chi`) this is
    `born_weights_matrix`, and at `chi_cmb` it is `MultiPlaneConvergence.add_plane(zeros, z_*)`.
    """
    if quadrature:
        return born_quadrature_weights(
            chi_sources, z_eff, chi, h_over_h0, omega_m0, omega_k0, chi_edges=chi_edges
        )
    chi = jnp.asarray(chi)
    dtype = chi.dtype
    xs = jnp.asarray(chi_sources, dtype=dtype)[..., None]
    ok0 = jnp.asarray(omega_k0, dtype=dtype)
    xs_safe = jnp.where(xs > 0.0, xs, 1.0)
    r = _transverse_distance_between(chi, xs_safe, ok0) / xs_safe
    w = 1.5 * jnp.asarray(omega_m0, dtype=dtype) * chi * r * (1.0 + jnp.asarray(z_eff, dtype=dtype))
    w = w / jnp.asarray(h_over_h0, dtype=dtype) * jnp.asarray(w_lens, dtype=dtype)
    return jnp.where(chi < xs, w, 0.0)


def born_source_weights(
    nz_weights: ArrayLike,
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
    *,
    chi_sources: ArrayLike | None = None,
    quadrature: bool = True,
    chi_edges: ArrayLike | None = None,
) -> jax.Array:
    """Effective Born shell weights `(..., S)` of source bins `nz_weights` `(..., M)`.

    `nz_weights` weight sources at distances `chi_sources` `(M,)`, by default the shell
    planes `chi` (`M = S`, as `glass.partition` gives); they are normalised to sum to one
    along the last axis, as in `glass.multi_plane_weights`, and contracted with `born_weights`.
    """
    src = chi if chi_sources is None else chi_sources
    w_mat = born_weights(
        src, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0, quadrature=quadrature, chi_edges=chi_edges
    )
    nw = jnp.asarray(nz_weights, dtype=w_mat.dtype)
    nw = nw / jnp.sum(nw, axis=-1, keepdims=True)
    return jnp.tensordot(nw, w_mat, axes=(-1, 0))


def born_cmb_weights(
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    chi_cmb: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
    *,
    quadrature: bool = True,
    chi_edges: ArrayLike | None = None,
) -> jax.Array:
    """Born weights `(S,)` for a CMB source plane at `chi_cmb = D_M(z_*) / D_H`; see `born_weights`."""
    return born_weights(
        chi_cmb, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0, quadrature=quadrature, chi_edges=chi_edges
    )


def born_cmb_convergence(
    delta_shells: ArrayLike,
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    chi_cmb: ArrayLike,
    omega_m0: ArrayLike,
    omega_k0: ArrayLike = 0.0,
    *,
    quadrature: bool = True,
    chi_edges: ArrayLike | None = None,
    cl_cmb_full: ArrayLike | None = None,
    shell_cls: ArrayLike | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    cl_tail: ArrayLike | None = None,
    tail_latents: ArrayLike | None = None,
    tail_key: jax.Array | None = None,
    lmax: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """CMB-lensing convergence at `chi_cmb`: the shells weighted by `born_cmb_weights`, plus a tail.

    The tail is an independent Gaussian field for the power beyond the shells. Pass the
    full `kappa_CMB` spectrum `cl_cmb_full` and the shell spectra `shell_cls`, with the
    `ncorr` and `ncorr_full_below_ell` the shells were drawn with, and its spectrum is
    `cmb.tail_power_spectrum` of them: shells plus tail then have the full power. Or pass
    `cl_tail` directly. Draw it from `tail_latents` or `tail_key`. Works on HEALPix
    `(npix,)` and GL `(ntheta, nphi)` maps.
    """
    delta_shells = jnp.asarray(delta_shells)
    w_cmb = born_cmb_weights(
        z_eff, w_lens, chi, h_over_h0, chi_cmb, omega_m0, omega_k0, quadrature=quadrature, chi_edges=chi_edges
    )
    kappa = jnp.tensordot(w_cmb.astype(delta_shells.dtype), delta_shells, axes=(0, 0))
    return _add_cmb_tail(
        kappa, w_cmb, cl_cmb_full=cl_cmb_full, shell_cls=shell_cls, ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell, cl_tail=cl_tail, tail_latents=tail_latents,
        tail_key=tail_key, lmax=lmax, nthreads=nthreads,
    )


def _add_cmb_tail(
    kappa, w_cmb, *, cl_cmb_full, shell_cls, ncorr, ncorr_full_below_ell, cl_tail, tail_latents, tail_key, lmax, nthreads
):
    """Add the Gaussian tail of `born_cmb_convergence` to a HEALPix or GL `kappa_cmb` map."""
    if cl_cmb_full is not None:
        cl_tail = cmb.tail_power_spectrum(
            cl_cmb_full, shell_cls, w_cmb, ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell
        )
    if cl_tail is None:
        return kappa
    if kappa.ndim == 1:
        tail = cmb.gaussian_map(
            cl_tail, sht.npix2nside(kappa.shape[0]), latents=tail_latents, key=tail_key,
            lmax=lmax, dtype=kappa.dtype, nthreads=nthreads,
        )
    else:
        tail_alm = cmb.gaussian_alm(cl_tail, latents=tail_latents, key=tail_key, lmax=lmax, dtype=kappa.dtype)
        tail = sht.alm2map_gl(
            tail_alm, lmax=sht.alm_size_to_lmax(tail_alm.shape[-1]), spin=0,
            ntheta=kappa.shape[0], nphi=kappa.shape[1], nthreads=nthreads,
        )
    return kappa + tail


class BornLensingResult(NamedTuple):
    """Output pytree of `born_lensing`: per-shell, projected-source, and CMB convergence."""

    kappa_shells: jax.Array | None
    kappa_sources: jax.Array | None = None
    kappa_cmb: jax.Array | None = None


# @sc [decision:lightcone_engine.born_integration]
def born_lensing(
    delta_shells: ArrayLike,
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    *,
    omega_k0: ArrayLike = 0.0,
    quadrature: bool = True,
    chi_edges: ArrayLike | None = None,
    chi_sources: ArrayLike | None = None,
    nz_weights: ArrayLike | None = None,
    chi_cmb: ArrayLike | None = None,
    cl_cmb_full: ArrayLike | None = None,
    shell_cls: ArrayLike | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    cl_tail: ArrayLike | None = None,
    tail_latents: ArrayLike | None = None,
    tail_key: jax.Array | None = None,
    lmax: int | None = None,
    nthreads: int = 1,
    return_shells: bool = True,
) -> BornLensingResult:
    """Born convergence of matter shells at each shell plane, for source bins, and for the CMB.

    Parameters
    ----------
    delta_shells
        Matter overdensity shells `(S, npix)` (HEALPix) or `(S, ntheta, nphi)` (GL).
    z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0
        Shell effective redshifts, GLASS lensing weights (`shell_lensing_weight`),
        distances `D_M / D_H`, Hubble rates `H / H0`, and density parameters.
    quadrature, chi_edges
        Born weights (`born_weights`): kernel integrated over each shell's cell (default),
        or GLASS's point weights with `quadrature=False`; `chi_edges` overrides the cells.
    nz_weights, chi_sources
        Source-bin weights `(M,)` or `(B, M)` at distances `chi_sources` `(M,)`, by default
        the shell planes (`M = S`); normalised to sum to one along the last axis.
    chi_cmb
        Distance `D_M(z_*) / D_H` of the last-scattering surface, for `kappa_cmb`.
    cl_cmb_full, shell_cls, ncorr, ncorr_full_below_ell, cl_tail, tail_latents, tail_key, lmax, nthreads
        The CMB tail; see `born_cmb_convergence`.
    return_shells
        If `False`, skips the `(S, ...)` per-shell convergence stack.
    """
    delta = jnp.asarray(delta_shells)
    kappa_shells = None
    if return_shells:
        if quadrature:
            w_mat = born_weights(chi, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0, chi_edges=chi_edges)
            kappa_shells = jnp.tensordot(w_mat.astype(delta.dtype), delta, axes=(1, 0))
        else:
            kappa_shells = born_convergence(delta, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0)
    kappa_sources = None
    if nz_weights is not None:
        if kappa_shells is not None and chi_sources is None:
            nw = jnp.asarray(nz_weights, dtype=kappa_shells.dtype)
            kappa_sources = jnp.tensordot(nw / jnp.sum(nw, axis=-1, keepdims=True), kappa_shells, axes=(-1, 0))
        else:
            w_src = born_source_weights(
                nz_weights, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0,
                chi_sources=chi_sources, quadrature=quadrature, chi_edges=chi_edges,
            )
            kappa_sources = jnp.tensordot(w_src.astype(delta.dtype), delta, axes=(-1, 0))
    kappa_cmb = None
    if chi_cmb is not None:
        kappa_cmb = born_cmb_convergence(
            delta, z_eff, w_lens, chi, h_over_h0, chi_cmb, omega_m0, omega_k0,
            quadrature=quadrature, chi_edges=chi_edges, cl_cmb_full=cl_cmb_full, shell_cls=shell_cls,
            ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell, cl_tail=cl_tail,
            tail_latents=tail_latents, tail_key=tail_key, lmax=lmax, nthreads=nthreads,
        )
    return BornLensingResult(kappa_shells=kappa_shells, kappa_sources=kappa_sources, kappa_cmb=kappa_cmb)


def shell_lensing_geometry(
    cosmo: theory.Cosmology,
    shells: Sequence[Any],
    *,
    dtype: Any = None,
) -> tuple[Float[Array, "n_shells"], Float[Array, "n_shells"], Float[Array, "n_shells"], Float[Array, "n_shells"]]:
    """Return `(z_eff, w_lens, chi, h_over_h0)` for Born lensing through `shells`.

    `chi` is dimensionless `D_M(z_eff) / D_H` and `w_lens` is `shell_lensing_weight`.
    """
    rdtype = jnp.float64 if (dtype is None and jax.config.jax_enable_x64) else (jnp.float32 if dtype is None else dtype)
    z_eff = jnp.asarray([s.zeff for s in shells], dtype=rdtype)
    w_lens = jnp.stack([shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells]).astype(rdtype)
    d_h = jnp.asarray(theory.C_KMS / 100.0, dtype=rdtype) / jnp.asarray(cosmo.h, dtype=rdtype)
    chi = theory.comoving_distance(cosmo, z_eff) / d_h
    h_over_h0 = theory.hubble_e(cosmo, z_eff)
    return z_eff, w_lens, chi, h_over_h0


def born_tomographic_convergence(
    cosmo: theory.Cosmology,
    shells: Sequence[Any],
    delta_shells: Float[ArrayLike, "n_shells ..."],
    z_nz: Float[ArrayLike, "n_z"],
    nz: Float[ArrayLike, "n_bins n_z"],
    *,
    quadrature: bool = True,
) -> Float[Array, "n_bins ..."]:
    """Project matter shells onto `n(z)`-weighted tomographic convergence maps.

    Evaluates comoving distances and trapezoid integration weights on `z_nz`
    and calls `born_lensing` with `return_shells=False`.
    """
    delta = jnp.asarray(delta_shells)
    rdtype = delta.dtype
    z_eff, w_lens, chi, h_over_h0 = shell_lensing_geometry(cosmo, shells, dtype=rdtype)
    z_grid = jnp.asarray(z_nz, dtype=rdtype)
    d_h = jnp.asarray(theory.C_KMS / 100.0, dtype=rdtype) / jnp.asarray(cosmo.h, dtype=rdtype)
    chi_nz = theory.comoving_distance(cosmo, z_grid) / d_h
    dz = jnp.diff(z_grid)
    trap_w = 0.5 * (
        jnp.concatenate([dz, jnp.zeros(1, dtype=rdtype)])
        + jnp.concatenate([jnp.zeros(1, dtype=rdtype), dz])
    )
    nz_weights = jnp.asarray(nz, dtype=rdtype) * trap_w[None, :]
    return born_lensing(
        delta,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        cosmo.omega_m,
        quadrature=quadrature,
        nz_weights=nz_weights,
        chi_sources=chi_nz,
        return_shells=False,
    ).kappa_sources


# @sc [decision:lightcone_engine.born_integration]
def born_cmb_lensing(
    cosmo: theory.Cosmology,
    shells: Sequence[Any],
    delta_shells: Float[ArrayLike, "n_shells ..."],
    *,
    z_cmb: float = 1089.9,
    cl_cmb_full: Float[ArrayLike, "nl"] | None = None,
    shell_cls: Float[ArrayLike, "n_shells n_shells nl"] | None = None,
    tail_latents: Float[ArrayLike, "n_real"] | None = None,
    lmax: int | None = None,
    quadrature: bool = True,
    nthreads: int = 1,
) -> Float[Array, "..."]:
    """Project matter shells onto CMB-lensing convergence with optional high-z Gaussian tail."""
    delta = jnp.asarray(delta_shells)
    rdtype = delta.dtype
    z_eff, w_lens, chi, h_over_h0 = shell_lensing_geometry(cosmo, shells, dtype=rdtype)
    d_h = jnp.asarray(theory.C_KMS / 100.0, dtype=rdtype) / jnp.asarray(cosmo.h, dtype=rdtype)
    chi_cmb = theory.comoving_distance(cosmo, jnp.asarray(z_cmb, dtype=rdtype), n_quad=256) / d_h
    return born_cmb_convergence(
        delta,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        chi_cmb,
        cosmo.omega_m,
        quadrature=quadrature,
        cl_cmb_full=cl_cmb_full,
        shell_cls=shell_cls,
        tail_latents=tail_latents,
        lmax=lmax,
        nthreads=nthreads,
    )


def _band_limit_maps(
    kappa_out: jax.Array,
    *,
    single_out: bool,
    is_gl: bool,
    lmax: int,
    nside: int | None,
    out_gl_dims: tuple[int, int] | None,
    nthreads: int,
) -> jax.Array:
    """Band-limit oversampled GL convergence map(s) to `lmax` on the output grid."""
    def _band_limit(k_hi: jax.Array) -> jax.Array:
        k_alm = sht.map2alm_gl(k_hi, lmax, spin=0, nthreads=nthreads)
        if is_gl:
            return sht.alm2map_gl(
                k_alm, lmax=lmax, spin=0, ntheta=out_gl_dims[0], nphi=out_gl_dims[1], nthreads=nthreads
            )
        return sht.alm2map(k_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)

    if single_out:
        return _band_limit(kappa_out)
    return jnp.stack([_band_limit(k) for k in kappa_out], axis=0)


def _assemble_stream_weights(
    z_eff: jax.Array,
    w_lens: jax.Array,
    chi: jax.Array,
    h_over_h0: jax.Array,
    omega_m0: float | jax.Array,
    omega_k0: float | jax.Array,
    *,
    quadrature: bool,
    chi_edges: jax.Array | None,
    chi_sources: jax.Array | None,
    nz_weights: jax.Array | None,
    chi_cmb: float | jax.Array | None,
    rdtype,
) -> tuple[jax.Array, int, bool, jax.Array | None]:
    """Assemble stacked Born shell weights `(K, S)` for source bins and/or CMB plane."""
    geometry = (z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0)
    rows = []
    w_src_1d = False
    if nz_weights is not None:
        w_src = born_source_weights(
            nz_weights, *geometry, chi_sources=chi_sources, quadrature=quadrature, chi_edges=chi_edges
        )
        w_src_1d = w_src.ndim == 1
        rows.append(jnp.atleast_2d(w_src))
    elif chi_cmb is None:
        w_src = born_weights(jnp.asarray(chi)[-1], *geometry, quadrature=quadrature, chi_edges=chi_edges)
        w_src_1d = True
        rows.append(w_src[None, :])
    n_src = rows[0].shape[0] if rows else 0
    w_cmb = None
    if chi_cmb is not None:
        w_cmb = born_cmb_weights(*geometry[:4], chi_cmb, *geometry[4:], quadrature=quadrature, chi_edges=chi_edges)
        rows.append(w_cmb[None, :])
    return jnp.concatenate(rows, axis=0).astype(rdtype), n_src, w_src_1d, w_cmb


def _prepare_ring_weights(
    gls_use: jax.Array,
    ncorr: int | None,
    l_cut: int,
    rdtype,
) -> tuple[jax.Array, jax.Array | None, int, bool]:
    """Compute per-shell self weights `(S, nl)` and ring-slot weights `(S, nl, k)`."""
    n_shells, _, nl = gls_use.shape
    if ncorr is None or ncorr >= n_shells - 1 or l_cut >= nl:
        k = n_shells - 1
        chol = lognormal._safe_cholesky_per_ell(gls_use).astype(rdtype)  # (nl, S, S)
        w_self = jnp.diagonal(chol, axis1=1, axis2=2).T  # (S, nl)
        if k == 0:
            return w_self, None, 0, False
        tril_strict = jnp.tril(jnp.ones((n_shells, k), dtype=rdtype), k=-1)
        w_slot = jnp.moveaxis(chol[:, :, :k], 0, 1) * tril_strict[:, None, :]
        return w_self, w_slot, k, False

    k = int(ncorr)
    use_low_splice = l_cut > 0
    weights_hi = lognormal.iternorm_weights(gls_use[:, :, l_cut:], k)
    w_self_list = []
    w_slot_list = []
    for i in range(n_shells):
        w_i = weights_hi[i].astype(rdtype)
        n_used = w_i.shape[-1]
        if n_used < k + 1:
            w_i = jnp.pad(w_i, ((0, 0), (k + 1 - n_used, 0)))
        if use_low_splice:
            w_i = jnp.pad(w_i, ((l_cut, 0), (0, 0)))
        w_self_list.append(w_i[:, k])
        if k > 0:
            perm = np.asarray([(s - i) % k for s in range(k)], dtype=np.int32)
            w_slot_list.append(w_i[:, perm])
    w_self = jnp.stack(w_self_list, axis=0)
    w_slot = jnp.stack(w_slot_list, axis=0) if k > 0 else None
    return w_self, w_slot, k, use_low_splice


def stream_born_convergence(
    alms: jax.Array,
    variances: jax.Array,
    weights: jax.Array,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    checkpoint: bool = True,
    nthreads: int = 1,
) -> jax.Array:
    """Stream correlated Gaussian `alms` `(S, nalm)` through the lognormal transform into weighted sums.

    Synthesises one shell at a time inside `jax.lax.scan` (checkpointed by default), so
    reverse mode never holds `(S, *map_shape)` arrays.

    Parameters
    ----------
    alms
        Correlated Gaussian shell `alm` `(S, nalm)`; their band limit is the synthesis band limit.
    variances
        Gaussian point variance of each shell `(S,)`.
    weights
        Shell weights `(S,)` (returns one map) or `(K, S)` (returns `K` maps from one pass).
    nside
        HEALPix resolution, for `grid="healpix"`.
    lmax
        Output band limit (default: that of `alms`). When the `alms` reach higher, the
        shells are exponentiated on a Gauss-Legendre grid fine enough that the products
        do not alias below `lmax` (see `lognormal.gaussian_alms_to_lognormal_shells`),
        and each weighted sum is band-limited to `lmax` once at the end.
    shifts, grid, gl_oversample, checkpoint, nthreads
        Lognormal shift, output grid (`"healpix"` or `"GL"`), GL oversampling, per-shell
        checkpointing, and `ducc0` threads.
    """
    alms = jnp.asarray(alms)
    n_shells = alms.shape[0]
    gen_lmax = sht.alm_size_to_lmax(alms.shape[-1])
    lmax = gen_lmax if lmax is None else int(lmax)
    rdtype = sht._real_dtype(alms.dtype)
    variances_arr = jnp.asarray(variances, dtype=rdtype)
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (n_shells,))
    weights_arr = jnp.asarray(weights, dtype=rdtype)
    single_out = weights_arr.ndim == 1
    w_scan = weights_arr if single_out else jnp.swapaxes(weights_arr, 0, 1)  # (S,) or (S, K)

    is_gl = grid.lower() == "gl"
    out_gl_dims = sht.gl_shape(lmax, oversample=gl_oversample) if is_gl else None
    if gen_lmax > lmax:
        scan_gl_dims = lognormal._oversampled_gl_shape(lmax, gen_lmax, gl_oversample)
    else:
        scan_gl_dims = out_gl_dims
    scan_map_shape = scan_gl_dims if scan_gl_dims is not None else (sht.nside2npix(nside),)

    half = jnp.asarray(0.5, dtype=rdtype)
    acc_shape = scan_map_shape if single_out else (weights_arr.shape[0],) + scan_map_shape

    def _step(kappa_acc, xs):
        alm_i, var_i, shift_i, w_i = xs
        if scan_gl_dims is not None:
            g_map = sht.alm2map_gl(
                alm_i, lmax=gen_lmax, spin=0, ntheta=scan_gl_dims[0], nphi=scan_gl_dims[1], nthreads=nthreads
            )
        else:
            g_map = sht.alm2map(alm_i, nside, lmax=lmax, spin=0, nthreads=nthreads)
        delta_i = shift_i * jnp.expm1(g_map - half * var_i)
        if single_out:
            return kappa_acc + w_i * delta_i, None
        return kappa_acc + w_i.reshape((-1,) + (1,) * len(scan_map_shape)) * delta_i[None, ...], None

    scan_body = jax.checkpoint(_step) if checkpoint else _step
    kappa_out, _ = jax.lax.scan(
        scan_body, jnp.zeros(acc_shape, dtype=rdtype), (alms, variances_arr, shifts_arr, w_scan)
    )
    if gen_lmax == lmax:
        return kappa_out
    return _band_limit_maps(
        kappa_out, single_out=single_out, is_gl=is_gl, lmax=lmax, nside=nside,
        out_gl_dims=out_gl_dims, nthreads=nthreads,
    )


def _add_cmb_tail_alm(
    kappa_alm, w_cmb, *, cl_cmb_full, shell_cls, ncorr, ncorr_full_below_ell, cl_tail, tail_latents, tail_key, lmax, rdtype
):
    """Add the Gaussian CMB tail directly in harmonic space to `kappa_cmb` `alm`."""
    if cl_cmb_full is not None:
        cl_tail = cmb.tail_power_spectrum(
            cl_cmb_full, shell_cls, w_cmb, ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell
        )
    if cl_tail is None:
        return kappa_alm
    tail_alm = cmb.gaussian_alm(
        cl_tail, latents=tail_latents, key=tail_key, lmax=lmax, dtype=rdtype
    )
    return kappa_alm + tail_alm


@lru_cache(maxsize=16)
def _get_gpu_draw_batch_fn(
    gen_lmax: int, k: int, use_low_splice: bool, rdtype_name: str, generator: str
):
    """Cached JIT kernel drawing and correlating a batch of shells in VRAM."""
    rdtype = jnp.float32 if rdtype_name == "float32" else jnp.float64
    donate = []
    if k > 0:
        donate.append(5)
    if use_low_splice:
        donate.append(6)

    @partial(jax.jit, donate_argnums=tuple(donate))
    def draw_batch(
        keys_b, idx_b, ws_b, wsl_b, chol_low_b, u_prev, u_low_buf, ell_j, low_idx_j, ell_low
    ):
        def step(carry, xs):
            u_p, u_low_b = carry
            key_i, idx_i, ws_i, wsl_i, chol_low_i = xs
            z_i = lognormal.white_noise_latents(
                key_i, gen_lmax, dtype=rdtype, generator=generator
            )
            u_i = sht.real_to_complex_alm(z_i, gen_lmax)
            alm_i = u_i * ws_i[ell_j]
            if k > 0:
                if k <= 8:
                    for s in range(k):
                        alm_i = alm_i + u_p[s] * wsl_i[ell_j, s]
                else:
                    n_act = jnp.minimum(idx_i, k)
                    alm_i = jax.lax.fori_loop(
                        0, n_act, lambda s, acc: acc + u_p[s] * wsl_i[ell_j, s], alm_i
                    )
                u_p = u_p.at[idx_i % k].set(u_i)
            if use_low_splice:
                u_low_b = u_low_b.at[idx_i].set(u_i[low_idx_j])
                alm_low_i = jnp.sum(chol_low_i[ell_low].T * u_low_b, axis=0)
                alm_i = alm_i.at[low_idx_j].set(alm_low_i)
            return (u_p, u_low_b), alm_i

        (u_p_out, u_low_out), alms_b = jax.lax.scan(
            step, (u_prev, u_low_buf), (keys_b, idx_b, ws_b, wsl_b, chol_low_b)
        )
        return alms_b, u_p_out, u_low_out

    return draw_batch


@partial(jax.jit, static_argnames=("ntheta", "nphi", "lmax", "single_out"), donate_argnums=(0,))
def _gpu_irfft_expm1_accum(
    kappa_acc: jax.Array,
    fr_i: jax.Array,
    fi_i: jax.Array,
    var_i: jax.Array,
    shift_i: jax.Array,
    w_i: jax.Array,
    *,
    ntheta: int,
    nphi: int,
    lmax: int,
    single_out: bool,
) -> jax.Array:
    """In-place donated GPU IRFFT + lognormal `expm1` + Born weight accumulation for one shell."""
    g_map = _gpu_sht._fourier_to_gl_map(fr_i, fi_i, ntheta=ntheta, nphi=nphi, lmax=lmax)
    half = jnp.asarray(0.5, dtype=kappa_acc.dtype)
    delta_i = shift_i * jnp.expm1(g_map - half * var_i)
    if single_out:
        return kappa_acc + w_i * delta_i
    return kappa_acc + w_i[:, None, None] * delta_i[None, :, :]


def _stream_born_convergence_eager_gpu(
    *,
    n_shells: int,
    keys: jax.Array,
    w_self: jax.Array,
    w_slot: jax.Array | None,
    k: int,
    use_low_splice: bool,
    chol_low_scan: jax.Array | None,
    low_idx_j: jax.Array | None,
    ell_low: jax.Array | None,
    ell_j: jax.Array,
    nalm_gen: int,
    variances_arr: jax.Array,
    shifts_arr: jax.Array,
    w_scan: jax.Array,
    single_out: bool,
    is_gl: bool,
    lmax_eff: int,
    gen_lmax_eff: int,
    nside: int | None,
    scan_gl_dims: tuple[int, int],
    out_gl_dims: tuple[int, int] | None,
    rdtype,
    cdtype,
    generator: str,
    nthreads: int,
    return_alm: bool,
) -> jax.Array:
    """Batched VRAM-optimal GPU streaming synthesis on a Gauss-Legendre grid."""
    ntheta, nphi_scan = scan_gl_dims
    # When internal grid is analyzed away, use a 2/3/5-smooth nphi for peak cuFFT throughput.
    nphi = _gpu_sht._gpu_smooth_nphi(nphi_scan) if (return_alm or gen_lmax_eff > lmax_eff) else nphi_scan
    map_bytes = ntheta * nphi * np.dtype(rdtype).itemsize
    batch_size = 4 if map_bytes <= 1_500_000_000 else 2

    rdtype_name = "float32" if rdtype == jnp.float32 else "float64"
    draw_batch = _get_gpu_draw_batch_fn(gen_lmax_eff, k, use_low_splice, rdtype_name, generator)

    u_prev = jnp.zeros((k, nalm_gen), dtype=cdtype) if k > 0 else None
    u_low_buf = (
        jnp.zeros((n_shells, int(low_idx_j.shape[0])), dtype=cdtype)
        if use_low_splice and low_idx_j is not None
        else None
    )
    acc_shape = (ntheta, nphi) if single_out else (int(w_scan.shape[1]), ntheta, nphi)
    kappa_acc = jnp.zeros(acc_shape, dtype=rdtype)

    w_scan_np = np.asarray(w_scan)
    shell_idx = jnp.arange(n_shells, dtype=jnp.int32)
    dummy_slot = jnp.empty((n_shells, 0, 0), dtype=rdtype) if w_slot is None else w_slot
    dummy_chol = jnp.empty((n_shells, 0, 0), dtype=rdtype) if chol_low_scan is None else chol_low_scan

    for s0 in range(0, n_shells, batch_size):
        s1 = min(n_shells, s0 + batch_size)
        bs = s1 - s0
        alms_b, u_prev, u_low_buf = draw_batch(
            keys[s0:s1],
            shell_idx[s0:s1],
            w_self[s0:s1],
            dummy_slot[s0:s1],
            dummy_chol[s0:s1],
            u_prev,
            u_low_buf,
            ell_j,
            low_idx_j,
            ell_low,
        )
        active = [
            j
            for j in range(bs)
            if (w_scan_np[s0 + j] != 0.0 if single_out else np.any(w_scan_np[s0 + j] != 0.0))
        ]
        if not active:
            del alms_b
            continue
        alms_act = alms_b if len(active) == bs else alms_b[jnp.asarray(active, dtype=jnp.int32)]
        fr_b, fi_b = _gpu_sht.alm2map_gl_spin0_batch_gpu(
            alms_act, lmax=gen_lmax_eff, ntheta=ntheta, nphi=nphi
        )
        del alms_b, alms_act
        for pos, j in enumerate(active):
            s = s0 + j
            kappa_acc = _gpu_irfft_expm1_accum(
                kappa_acc,
                fr_b[pos],
                fi_b[pos],
                variances_arr[s],
                shifts_arr[s],
                w_scan[s],
                ntheta=ntheta,
                nphi=nphi,
                lmax=gen_lmax_eff,
                single_out=single_out,
            )
        del fr_b, fi_b

    if return_alm:
        if single_out:
            return _gpu_sht.map2alm_gl_gpu(kappa_acc, lmax=lmax_eff, spin=0)
        n_out = int(kappa_acc.shape[0])
        b_ana = 4 if map_bytes < 500_000_000 else (2 if map_bytes <= 1_500_000_000 else 1)
        parts = [
            _gpu_sht.map2alm_gl_spin0_batch_gpu(kappa_acc[b0 : b0 + b_ana], lmax=lmax_eff)
            for b0 in range(0, n_out, b_ana)
        ]
        return jnp.concatenate(parts, axis=0)

    if gen_lmax_eff == lmax_eff:
        return kappa_acc

    # Band-limit oversampled GL accumulator back to lmax_eff on the requested output grid.
    if single_out:
        k_alm = _gpu_sht.map2alm_gl_gpu(kappa_acc, lmax=lmax_eff, spin=0)
        if is_gl:
            assert out_gl_dims is not None
            return _gpu_sht.alm2map_gl_gpu(
                k_alm, lmax=lmax_eff, spin=0, ntheta=out_gl_dims[0], nphi=out_gl_dims[1]
            )
        return sht.alm2map(k_alm, nside, lmax=lmax_eff, spin=0, nthreads=nthreads)

    n_out = int(kappa_acc.shape[0])
    b_ana = 4 if map_bytes < 500_000_000 else (2 if map_bytes <= 1_500_000_000 else 1)
    k_alms = jnp.concatenate(
        [
            _gpu_sht.map2alm_gl_spin0_batch_gpu(kappa_acc[b0 : b0 + b_ana], lmax=lmax_eff)
            for b0 in range(0, n_out, b_ana)
        ],
        axis=0,
    )
    if is_gl:
        assert out_gl_dims is not None
        return jnp.stack(
            [
                _gpu_sht.alm2map_gl_gpu(
                    k_alms[b], lmax=lmax_eff, spin=0, ntheta=out_gl_dims[0], nphi=out_gl_dims[1]
                )
                for b in range(n_out)
            ],
            axis=0,
        )
    return jnp.stack(
        [sht.alm2map(k_alms[b], nside, lmax=lmax_eff, spin=0, nthreads=nthreads) for b in range(n_out)],
        axis=0,
    )


def _stream_born_convergence_eager_cpu(
    *,
    n_shells: int,
    keys: jax.Array,
    w_self: jax.Array,
    w_slot: jax.Array | None,
    k: int,
    use_low_splice: bool,
    chol_low_scan: jax.Array | None,
    low_idx_np: np.ndarray | None,
    ell_np: np.ndarray,
    nalm_gen: int,
    variances_arr: jax.Array,
    shifts_arr: jax.Array,
    w_scan: jax.Array,
    single_out: bool,
    is_gl: bool,
    lmax_eff: int,
    gen_lmax_eff: int,
    nside: int | None,
    scan_gl_dims: tuple[int, int] | None,
    out_gl_dims: tuple[int, int] | None,
    scan_map_shape: tuple[int, ...],
    rdtype,
    generator: str,
    nthreads: int,
    return_alm: bool,
) -> jax.Array:
    """Zero-temp-alloc multi-threaded eager CPU streaming synthesis with overlapped RNG."""
    import ducc0

    nt = max(1, int(nthreads))
    np_rdtype = np.dtype(rdtype)
    np_cdtype = np.dtype(np.complex64 if np_rdtype == np.float32 else np.complex128)
    inv_sqrt2 = np_rdtype.type(math.sqrt(0.5))

    w_self_np = np.asarray(w_self, dtype=np_rdtype)
    w_slot_np = np.asarray(w_slot, dtype=np_rdtype) if w_slot is not None else None
    chol_low_np = np.asarray(chol_low_scan, dtype=np_rdtype) if chol_low_scan is not None else None
    var_np = np.asarray(variances_arr, dtype=np_rdtype)
    shift_np = np.asarray(shifts_arr, dtype=np_rdtype)
    w_scan_np = np.asarray(w_scan, dtype=np_rdtype)

    ell_low_np = ell_np[low_idx_np] if (use_low_splice and low_idx_np is not None) else None
    u_prev = np.zeros((k, nalm_gen), dtype=np_cdtype) if k > 0 else None
    u_low = (
        np.zeros((n_shells, low_idx_np.shape[0]), dtype=np_cdtype)
        if (use_low_splice and low_idx_np is not None)
        else None
    )
    alm_buf = np.empty(nalm_gen, dtype=np_cdtype)
    g_map = np.empty(scan_map_shape, dtype=np_rdtype)
    acc_shape = scan_map_shape if single_out else (int(w_scan_np.shape[1]),) + scan_map_shape
    kappa_acc = np.zeros(acc_shape, dtype=np_rdtype)
    g_flat = g_map.ravel()
    k_flats = [kappa_acc.ravel()] if single_out else [kappa_acc[b].ravel() for b in range(acc_shape[0])]

    hpx = sht._hpx_sht_info(int(nside)) if scan_gl_dims is None else None

    # Flat cache-friendly chunks for correlation (nalm) and map expm1/AXPY (npix).
    corr_chunks = (
        [(lo, min(lo + max(65536, (nalm_gen + nt - 1) // nt), nalm_gen))
         for lo in range(0, nalm_gen, max(65536, (nalm_gen + nt - 1) // nt))]
        if nt > 1 and nalm_gen >= 131072
        else [(0, nalm_gen)]
    )
    n_pix = g_flat.size
    pix_chunk_sz = max(262144, min(1_048_576, (n_pix + nt - 1) // nt)) if nt > 1 else n_pix
    pix_chunks = (
        [(lo, min(lo + pix_chunk_sz, n_pix)) for lo in range(0, n_pix, pix_chunk_sz)]
        if nt > 1 and n_pix >= 524288
        else [(0, n_pix)]
    )

    def _draw_u(idx: int) -> np.ndarray:
        z_i = np.asarray(
            lognormal.white_noise_latents(keys[idx], gen_lmax_eff, dtype=rdtype, generator=generator)
        )
        u_i = np.empty(nalm_gen, dtype=np_cdtype)
        u_i[: gen_lmax_eff + 1] = z_i[: gen_lmax_eff + 1]
        u_i[gen_lmax_eff + 1 :] = z_i[gen_lmax_eff + 1 :].view(np_cdtype) * inv_sqrt2
        return u_i

    overlap_rng = nt >= 4 and nalm_gen >= 100_000 and n_shells > 1
    sht_threads = max(1, nt - 1) if overlap_rng else nt

    work_pool = ThreadPoolExecutor(max_workers=nt) if nt > 1 else None
    rng_pool = ThreadPoolExecutor(max_workers=1) if overlap_rng else None
    try:
        fut_u = rng_pool.submit(_draw_u, 0) if rng_pool is not None else None
        for i in range(n_shells):
            u_i = fut_u.result() if fut_u is not None else _draw_u(i)
            if rng_pool is not None and i + 1 < n_shells:
                fut_u = rng_pool.submit(_draw_u, i + 1)
            else:
                fut_u = None

            ws_i = w_self_np[i]
            wsl_i = w_slot_np[i] if w_slot_np is not None else None
            n_act = min(i, k) if k > 0 else 0

            def _corr_chunk(bounds, _u=u_i, _ws=ws_i, _wsl=wsl_i, _na=n_act, _up=u_prev, _alm=alm_buf):
                lo, hi = bounds
                e = ell_np[lo:hi]
                acc = _u[lo:hi] * _ws[e]
                if _na > 0 and _up is not None and _wsl is not None:
                    for s in range(_na):
                        acc += _up[s, lo:hi] * _wsl[e, s]
                _alm[lo:hi] = acc

            if work_pool is not None and len(corr_chunks) > 1:
                list(work_pool.map(_corr_chunk, corr_chunks))
            else:
                _corr_chunk((0, nalm_gen))

            if k > 0 and u_prev is not None:
                u_prev[i % k] = u_i

            if use_low_splice and low_idx_np is not None and u_low is not None and chol_low_np is not None and ell_low_np is not None:
                u_low[i] = u_i[low_idx_np]
                # chol_low_np[i] has shape (l_cut, S); entries s > i are zero.
                alm_buf[low_idx_np] = np.sum(
                    chol_low_np[i, ell_low_np, : i + 1].T * u_low[: i + 1], axis=0
                )

            if single_out:
                w_val = float(w_scan_np[i])
                active_terms = [(0, np_rdtype.type(float(shift_np[i]) * w_val))] if w_val != 0.0 else []
            else:
                s_val = float(shift_np[i])
                active_terms = [
                    (b, np_rdtype.type(s_val * float(w_scan_np[i, b])))
                    for b in range(w_scan_np.shape[1])
                    if w_scan_np[i, b] != 0.0
                ]
            if not active_terms:
                continue

            if scan_gl_dims is not None:
                ducc0.sht.synthesis_2d(
                    alm=alm_buf[None, :],
                    map=g_map[None, :, :],
                    spin=0,
                    lmax=gen_lmax_eff,
                    mmax=gen_lmax_eff,
                    geometry="GL",
                    nthreads=sht_threads,
                )
            else:
                assert hpx is not None
                ducc0.sht.synthesis(
                    alm=alm_buf[None, :],
                    map=g_map[None, :],
                    theta=hpx["theta"],
                    phi0=hpx["phi0"],
                    nphi=hpx["nphi"],
                    ringstart=hpx["ringstart"],
                    spin=0,
                    lmax=lmax_eff,
                    mmax=lmax_eff,
                    nthreads=sht_threads,
                )

            half_var = np_rdtype.type(0.5 * float(var_np[i]))

            def _accum_chunk(bounds, _hv=half_var, _terms=active_terms):
                lo, hi = bounds
                sub = g_flat[lo:hi]
                sub -= _hv
                np.expm1(sub, out=sub)
                for b, coeff in _terms:
                    k_flats[b][lo:hi] += coeff * sub

            if work_pool is not None and len(pix_chunks) > 1:
                list(work_pool.map(_accum_chunk, pix_chunks))
            else:
                _accum_chunk((0, n_pix))
    finally:
        if rng_pool is not None:
            rng_pool.shutdown(wait=True)
        if work_pool is not None:
            work_pool.shutdown(wait=True)

    del g_map, alm_buf, u_prev, u_low

    if return_alm:
        if scan_gl_dims is not None:
            if single_out:
                alm_out = ducc0.sht.analysis_2d(
                    map=kappa_acc[None, :, :],
                    spin=0,
                    lmax=lmax_eff,
                    mmax=lmax_eff,
                    geometry="GL",
                    nthreads=nt,
                )[0]
                return jnp.asarray(alm_out)
            alms_out = np.stack(
                [
                    ducc0.sht.analysis_2d(
                        map=kappa_acc[b : b + 1],
                        spin=0,
                        lmax=lmax_eff,
                        mmax=lmax_eff,
                        geometry="GL",
                        nthreads=nt,
                    )[0]
                    for b in range(kappa_acc.shape[0])
                ],
                axis=0,
            )
            return jnp.asarray(alms_out)
        if single_out:
            return sht.map2alm(jnp.asarray(kappa_acc), lmax_eff, spin=0, nthreads=nt)
        return jnp.stack(
            [sht.map2alm(jnp.asarray(kappa_acc[b]), lmax_eff, spin=0, nthreads=nt) for b in range(kappa_acc.shape[0])],
            axis=0,
        )

    if gen_lmax_eff == lmax_eff:
        return jnp.asarray(kappa_acc)

    # Band-limit oversampled GL maps back to lmax_eff on the requested output grid.
    def _bl_one(k_hi: np.ndarray) -> np.ndarray:
        k_alm = ducc0.sht.analysis_2d(
            map=k_hi[None, :, :], spin=0, lmax=lmax_eff, mmax=lmax_eff, geometry="GL", nthreads=nt
        )
        if is_gl:
            assert out_gl_dims is not None
            return ducc0.sht.synthesis_2d(
                alm=k_alm,
                spin=0,
                lmax=lmax_eff,
                mmax=lmax_eff,
                geometry="GL",
                ntheta=out_gl_dims[0],
                nphi=out_gl_dims[1],
                nthreads=nt,
            )[0]
        hpx_out = sht._hpx_sht_info(int(nside))
        return ducc0.sht.synthesis(
            alm=k_alm,
            theta=hpx_out["theta"],
            phi0=hpx_out["phi0"],
            nphi=hpx_out["nphi"],
            ringstart=hpx_out["ringstart"],
            spin=0,
            lmax=lmax_eff,
            mmax=lmax_eff,
            nthreads=nt,
        )[0]

    if single_out:
        return jnp.asarray(_bl_one(kappa_acc))
    return jnp.asarray(np.stack([_bl_one(kappa_acc[b]) for b in range(kappa_acc.shape[0])], axis=0))


def _stream_born_convergence_from_keys(
    gls: jax.Array,
    keys: jax.Array,
    weights: jax.Array,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    variances: jax.Array | None = None,
    nside: int | None = None,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    checkpoint: bool = True,
    nthreads: int = 1,
    generator: str = "philox",
    return_alm: bool = False,
    device: str = "auto",
) -> jax.Array:
    """Core ring-buffered streaming synthesis given pre-split per-shell PRNG `keys`."""
    gls = jnp.asarray(gls)
    n_shells, _, nl = gls.shape
    gen_lmax_eff = nl - 1 if gen_lmax is None else int(gen_lmax)
    lmax_eff = gen_lmax_eff if lmax is None else int(lmax)
    rdtype = sht._real_dtype(gls.dtype if dtype is None else dtype)
    cdtype = sht._complex_dtype(rdtype)

    gls_use = gls[:, :, : gen_lmax_eff + 1]
    if variances is None:
        variances_arr = lognormal.cl2var(jnp.diagonal(gls_use, axis1=0, axis2=1).T).astype(rdtype)
    else:
        variances_arr = jnp.asarray(variances, dtype=rdtype)
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (n_shells,))
    weights_arr = jnp.asarray(weights, dtype=rdtype)
    single_out = weights_arr.ndim == 1
    w_scan = weights_arr if single_out else jnp.swapaxes(weights_arr, 0, 1)

    l_cut = max(0, min(int(ncorr_full_below_ell), gen_lmax_eff + 1))
    w_self, w_slot, k, use_low_splice = _prepare_ring_weights(gls_use, ncorr, l_cut, rdtype)

    ell, _ = sht.alm_ell_m(gen_lmax_eff)
    ell_j = jnp.asarray(ell)
    nalm_gen = sht.nalm(gen_lmax_eff)

    if use_low_splice:
        low_idx = np.flatnonzero(ell < l_cut)
        low_idx_j = jnp.asarray(low_idx)
        ell_low = jnp.asarray(ell[low_idx])
        # (S, l_cut, S): row i is lower-triangular so entries s > i are zero.
        chol_low_scan = jnp.swapaxes(
            lognormal._safe_cholesky_per_ell(gls_use[:, :, :l_cut]).astype(rdtype), 0, 1
        )
        init_u_low = jnp.zeros((n_shells, low_idx.shape[0]), dtype=cdtype)
    else:
        low_idx = None
        low_idx_j = None
        ell_low = None
        chol_low_scan = None
        init_u_low = None

    is_gl = grid.lower() == "gl"
    out_gl_dims = sht.gl_shape(lmax_eff, oversample=gl_oversample) if is_gl else None
    if gen_lmax_eff > lmax_eff:
        scan_gl_dims = lognormal._oversampled_gl_shape(lmax_eff, gen_lmax_eff, gl_oversample)
    else:
        scan_gl_dims = out_gl_dims
    scan_map_shape = scan_gl_dims if scan_gl_dims is not None else (sht.nside2npix(nside),)

    is_traced = any(
        isinstance(x, jax.core.Tracer)
        for x in (gls, keys, weights_arr, variances_arr, shifts_arr)
    )
    if not is_traced:
        resolved_dev = _gpu_sht.resolve_device(device)
        if resolved_dev == "gpu" and scan_gl_dims is not None:
            return _stream_born_convergence_eager_gpu(
                n_shells=n_shells,
                keys=keys,
                w_self=w_self,
                w_slot=w_slot,
                k=k,
                use_low_splice=use_low_splice,
                chol_low_scan=chol_low_scan,
                low_idx_j=low_idx_j,
                ell_low=ell_low,
                ell_j=ell_j,
                nalm_gen=nalm_gen,
                variances_arr=variances_arr,
                shifts_arr=shifts_arr,
                w_scan=w_scan,
                single_out=single_out,
                is_gl=is_gl,
                lmax_eff=lmax_eff,
                gen_lmax_eff=gen_lmax_eff,
                nside=nside,
                scan_gl_dims=scan_gl_dims,
                out_gl_dims=out_gl_dims,
                rdtype=rdtype,
                cdtype=cdtype,
                generator=generator,
                nthreads=nthreads,
                return_alm=return_alm,
            )
        return _stream_born_convergence_eager_cpu(
            n_shells=n_shells,
            keys=keys,
            w_self=w_self,
            w_slot=w_slot,
            k=k,
            use_low_splice=use_low_splice,
            chol_low_scan=chol_low_scan,
            low_idx_np=low_idx,
            ell_np=ell,
            nalm_gen=nalm_gen,
            variances_arr=variances_arr,
            shifts_arr=shifts_arr,
            w_scan=w_scan,
            single_out=single_out,
            is_gl=is_gl,
            lmax_eff=lmax_eff,
            gen_lmax_eff=gen_lmax_eff,
            nside=nside,
            scan_gl_dims=scan_gl_dims,
            out_gl_dims=out_gl_dims,
            scan_map_shape=scan_map_shape,
            rdtype=rdtype,
            generator=generator,
            nthreads=nthreads,
            return_alm=return_alm,
        )

    half = jnp.asarray(0.5, dtype=rdtype)
    acc_shape = scan_map_shape if single_out else (weights_arr.shape[0],) + scan_map_shape
    shell_idx = jnp.arange(n_shells, dtype=jnp.int32)

    def _step(carry, xs):
        kappa_acc, u_prev, u_low_buf = carry
        i, key_i, w_self_i, w_slot_i, chol_low_i, var_i, shift_i, w_i = xs
        z_i = lognormal.white_noise_latents(key_i, gen_lmax_eff, dtype=rdtype, generator=generator)
        u_i = sht.real_to_complex_alm(z_i, gen_lmax_eff)
        alm_i = u_i * w_self_i[ell_j]
        if k > 0:
            if k <= 8:
                for s in range(k):
                    alm_i = alm_i + u_prev[s] * w_slot_i[ell_j, s]
            else:
                n_act = jnp.minimum(i, k)
                alm_i = jax.lax.fori_loop(
                    0, n_act, lambda s, acc: acc + u_prev[s] * w_slot_i[ell_j, s], alm_i
                )
            u_prev = u_prev.at[i % k].set(u_i)
        if use_low_splice:
            u_low_buf = u_low_buf.at[i].set(u_i[low_idx_j])
            alm_low_i = jnp.sum(chol_low_i[ell_low].T * u_low_buf, axis=0)
            alm_i = alm_i.at[low_idx_j].set(alm_low_i)
        if scan_gl_dims is not None:
            g_map = sht.alm2map_gl(
                alm_i, lmax=gen_lmax_eff, spin=0, ntheta=scan_gl_dims[0], nphi=scan_gl_dims[1], nthreads=nthreads
            )
        else:
            g_map = sht.alm2map(alm_i, nside, lmax=lmax_eff, spin=0, nthreads=nthreads)
        delta_i = shift_i * jnp.expm1(g_map - half * var_i)
        if single_out:
            kappa_next = kappa_acc + w_i * delta_i
        else:
            kappa_next = kappa_acc + w_i.reshape((-1,) + (1,) * len(scan_map_shape)) * delta_i[None, ...]
        return (kappa_next, u_prev, u_low_buf), None

    scan_body = jax.checkpoint(_step) if checkpoint else _step
    init_u_prev = jnp.zeros((k, nalm_gen), dtype=cdtype) if k > 0 else None
    init_carry = (jnp.zeros(acc_shape, dtype=rdtype), init_u_prev, init_u_low)
    xs = (shell_idx, keys, w_self, w_slot, chol_low_scan, variances_arr, shifts_arr, w_scan)
    (kappa_out, _, _), _ = jax.lax.scan(scan_body, init_carry, xs)

    if return_alm:
        def _to_alm(k_map: jax.Array) -> jax.Array:
            if scan_gl_dims is not None:
                return sht.map2alm_gl(k_map, lmax_eff, spin=0, nthreads=nthreads)
            return sht.map2alm(k_map, lmax_eff, spin=0, nthreads=nthreads)

        if single_out:
            return _to_alm(kappa_out)
        return jnp.stack([_to_alm(k_m) for k_m in kappa_out], axis=0)

    if gen_lmax_eff == lmax_eff:
        return kappa_out
    return _band_limit_maps(
        kappa_out, single_out=single_out, is_gl=is_gl, lmax=lmax_eff, nside=nside,
        out_gl_dims=out_gl_dims, nthreads=nthreads,
    )


def stream_born_convergence_from_key(
    gls: jax.Array,
    key: jax.Array,
    weights: jax.Array,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    variances: jax.Array | None = None,
    nside: int | None = None,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    checkpoint: bool = True,
    nthreads: int = 1,
    generator: str = "philox",
    return_alm: bool = False,
    device: str = "auto",
) -> jax.Array:
    """Draw, correlate, lognormal-transform and sum shells from a PRNG `key` with an `O(ncorr + 1)` ring buffer.

    Splits `key` into `S` per-shell keys (`jax.random.split(key, S)`), draws each shell's
    white-noise latent in the isometric packing of `lognormal.correlate_latents`, and
    correlates it keeping only the previous `ncorr` white-noise harmonic vectors in memory.
    Matches `lognormal.correlate_latents` followed by `stream_born_convergence` identically
    on the same per-shell draws while avoiding materializing `(S, n_real)` latents and
    `(S, nalm)` correlated `alms`. When called eagerly, runs a batched GPU path on CUDA
    (for `grid="GL"`) or a zero-temporary-allocation multi-threaded CPU path; when
    `return_alm=True`, analyzes the accumulated fields into harmonic space before returning.

    Parameters
    ----------
    gls
        Symmetric Gaussian shell spectra `(S, S, gen_lmax + 1)` from `lognormal.solve_gaussian_spectra`.
    key
        JAX PRNG key, deterministically split into one key per shell.
    weights
        Shell weights `(S,)` (returns one map/alm) or `(K, S)` (returns `K` maps/alms from one pass).
    ncorr, ncorr_full_below_ell
        Banded shell correlation lag and optional low-`ell` full-Cholesky cutoff, as in
        `lognormal.correlate_latents`.
    variances
        Optional Gaussian shell point variances `(S,)` (default: `lognormal.cl2var` of `diag(gls)`).
    nside, lmax, gen_lmax, shifts, grid, gl_oversample, dtype, checkpoint, nthreads
        Output resolution, band limits (`gen_lmax` defaults to `gls.shape[-1] - 1`, `lmax` to
        `gen_lmax`), lognormal shift, grid, precision (`dtype` defaults to `gls.dtype`),
        checkpointing, and `ducc0` threads.
    return_alm
        If `True`, analyze the accumulated output field(s) to harmonic `alm` up to `lmax`.
    device
        `"auto"` (GPU on CUDA for GL grids, else CPU), `"cpu"`, or `"gpu"`.
    """
    gls = jnp.asarray(gls)
    keys = jax.random.split(key, gls.shape[0])
    return _stream_born_convergence_from_keys(
        gls, keys, weights, ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell,
        variances=variances, nside=nside, lmax=lmax, gen_lmax=gen_lmax, shifts=shifts,
        grid=grid, gl_oversample=gl_oversample, dtype=dtype, checkpoint=checkpoint, nthreads=nthreads,
        generator=generator, return_alm=return_alm, device=device,
    )


def stream_born_lensing(
    alms: jax.Array,
    variances: jax.Array,
    z_eff: jax.Array,
    w_lens: jax.Array,
    chi: jax.Array,
    h_over_h0: jax.Array,
    omega_m0: float | jax.Array,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    omega_k0: float | jax.Array = 0.0,
    quadrature: bool = True,
    chi_edges: jax.Array | None = None,
    chi_sources: jax.Array | None = None,
    nz_weights: jax.Array | None = None,
    chi_cmb: float | jax.Array | None = None,
    cl_cmb_full: jax.Array | None = None,
    shell_cls: jax.Array | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    cl_tail: jax.Array | None = None,
    tail_latents: jax.Array | None = None,
    tail_key: jax.Array | None = None,
    checkpoint: bool = True,
    nthreads: int = 1,
) -> BornLensingResult:
    """`born_lensing` from correlated Gaussian `alms`, one shell at a time (`stream_born_convergence`).

    Returns `kappa_sources` and `kappa_cmb` as `born_lensing` does, without holding the
    `(S, *map_shape)` shell stack; without `nz_weights` or `chi_cmb`, `kappa_sources` is the
    convergence at the last shell plane. Arguments are those of `born_lensing` and
    `stream_born_convergence`; `alms` reaching above `lmax` oversample as described there.
    """
    alms = jnp.asarray(alms)
    rdtype = sht._real_dtype(alms.dtype)
    w_all, n_src, w_src_1d, w_cmb = _assemble_stream_weights(
        z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0,
        quadrature=quadrature, chi_edges=chi_edges, chi_sources=chi_sources,
        nz_weights=nz_weights, chi_cmb=chi_cmb, rdtype=rdtype,
    )
    if lmax is None:
        lmax = sht.alm_size_to_lmax(alms.shape[-1])
    shifts = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (alms.shape[0],))
    if not quadrature and chi_cmb is None and alms.shape[0] > 1:
        # Point weights give the last shell no weight unless there is a CMB plane behind it.
        alms, variances, shifts, w_all = alms[:-1], jnp.asarray(variances)[:-1], shifts[:-1], w_all[:, :-1]
    maps = stream_born_convergence(
        alms, variances, w_all, nside=nside, lmax=lmax,
        shifts=shifts, grid=grid, gl_oversample=gl_oversample, checkpoint=checkpoint, nthreads=nthreads,
    )
    kappa_sources = None
    if n_src:
        kappa_sources = maps[0] if w_src_1d else maps[:n_src]
    kappa_cmb = None
    if chi_cmb is not None:
        kappa_cmb = _add_cmb_tail(
            maps[-1], w_cmb, cl_cmb_full=cl_cmb_full, shell_cls=shell_cls, ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell, cl_tail=cl_tail, tail_latents=tail_latents,
            tail_key=tail_key, lmax=lmax, nthreads=nthreads,
        )
    return BornLensingResult(kappa_shells=None, kappa_sources=kappa_sources, kappa_cmb=kappa_cmb)


def stream_born_lensing_from_key(
    gls: jax.Array,
    key: jax.Array,
    z_eff: jax.Array,
    w_lens: jax.Array,
    chi: jax.Array,
    h_over_h0: jax.Array,
    omega_m0: float | jax.Array,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    variances: jax.Array | None = None,
    nside: int | None = None,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    omega_k0: float | jax.Array = 0.0,
    quadrature: bool = True,
    chi_edges: jax.Array | None = None,
    chi_sources: jax.Array | None = None,
    nz_weights: jax.Array | None = None,
    chi_cmb: float | jax.Array | None = None,
    cl_cmb_full: jax.Array | None = None,
    shell_cls: jax.Array | None = None,
    cl_tail: jax.Array | None = None,
    tail_latents: jax.Array | None = None,
    tail_key: jax.Array | None = None,
    checkpoint: bool = True,
    nthreads: int = 1,
    generator: str = "philox",
    return_alm: bool = False,
    device: str = "auto",
) -> BornLensingResult:
    """`stream_born_lensing` directly from Gaussian shell spectra `gls` and a PRNG `key`.

    Streams white-noise harmonic draws through an `O(ncorr + 1)` ring buffer
    (`stream_born_convergence_from_key`), avoiding both `(S, n_real)` latents and
    `(S, nalm)` correlated `alms` in memory. Returns `kappa_sources` and `kappa_cmb`
    identically to `lognormal.correlate_latents` + `stream_born_lensing` on per-shell
    draws from `jax.random.split(key, S)`. When `return_alm=True`, returns harmonic
    `alm` directly (adding any CMB tail in harmonic space without an extra SHT).
    """
    gls = jnp.asarray(gls)
    n_shells = gls.shape[0]
    rdtype = sht._real_dtype(gls.dtype if dtype is None else dtype)
    w_all, n_src, w_src_1d, w_cmb = _assemble_stream_weights(
        z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0,
        quadrature=quadrature, chi_edges=chi_edges, chi_sources=chi_sources,
        nz_weights=nz_weights, chi_cmb=chi_cmb, rdtype=rdtype,
    )
    gen_lmax_eff = gls.shape[-1] - 1 if gen_lmax is None else int(gen_lmax)
    lmax_eff = gen_lmax_eff if lmax is None else int(lmax)
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (n_shells,))
    keys = jax.random.split(key, n_shells)
    if not quadrature and chi_cmb is None and n_shells > 1:
        # Point weights give the last shell no weight unless there is a CMB plane behind it.
        gls = gls[:-1, :-1]
        keys = keys[:-1]
        shifts_arr = shifts_arr[:-1]
        w_all = w_all[:, :-1]
        if variances is not None:
            variances = jnp.asarray(variances)[:-1]
    maps = _stream_born_convergence_from_keys(
        gls, keys, w_all, ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell,
        variances=variances, nside=nside, lmax=lmax_eff, gen_lmax=gen_lmax_eff,
        shifts=shifts_arr, grid=grid, gl_oversample=gl_oversample, dtype=rdtype,
        checkpoint=checkpoint, nthreads=nthreads, generator=generator,
        return_alm=return_alm, device=device,
    )
    kappa_sources = None
    if n_src:
        kappa_sources = maps[0] if w_src_1d else maps[:n_src]
    kappa_cmb = None
    if chi_cmb is not None:
        if return_alm:
            kappa_cmb = _add_cmb_tail_alm(
                maps[-1], w_cmb, cl_cmb_full=cl_cmb_full, shell_cls=shell_cls, ncorr=ncorr,
                ncorr_full_below_ell=ncorr_full_below_ell, cl_tail=cl_tail, tail_latents=tail_latents,
                tail_key=tail_key, lmax=lmax_eff, rdtype=rdtype,
            )
        else:
            kappa_cmb = _add_cmb_tail(
                maps[-1], w_cmb, cl_cmb_full=cl_cmb_full, shell_cls=shell_cls, ncorr=ncorr,
                ncorr_full_below_ell=ncorr_full_below_ell, cl_tail=cl_tail, tail_latents=tail_latents,
                tail_key=tail_key, lmax=lmax_eff, nthreads=nthreads,
            )
    return BornLensingResult(kappa_shells=None, kappa_sources=kappa_sources, kappa_cmb=kappa_cmb)


# @sc [decision:spin2_convention,label:coupling] ks-healpix-negative-sign
# E_lm = -sqrt((l+2)(l-1)/(l(l+1))) * kappa_lm (negative sign matches HEALPix/GLASS and couples to raytrace._plane_fields and nbody._operator_channels).
def kappa_to_shear_factor(
    lmax: int,
    *,
    pixwin_ratio: jax.Array | None = None,
    dtype=jnp.float64,
) -> jax.Array:
    """Spherical spin-2 Kaiser-Squires factor `-sqrt((l+2)(l-1) / (l(l+1)))` for `l >= 2`.

    Uses the HEALPix spin-2 sign convention matching `glass.from_convergence(..., shear=True)`
    and `KaRMMa` (`transforms.py`). Note that `jax-fli` (`_src/lensing/_kaiser_squires.py`)
    uses the opposite `+` sign (`+sqrt((l+2)(l-1) / (l(l+1)))`). When `pixwin_ratio`
    (`pw2 / pw0`) is provided, multiplies by it to match
    `glass.from_convergence(..., discretized=True)`.
    """
    ell = jnp.arange(lmax + 1, dtype=dtype)
    valid = ell >= 2.0
    ell_safe = jnp.where(valid, ell, 2.0)
    fl = jnp.where(
        valid,
        -jnp.sqrt((ell_safe + 2.0) * (ell_safe - 1.0) / (ell_safe * (ell_safe + 1.0))),
        0.0,
    )
    if pixwin_ratio is not None:
        fl = fl * jnp.asarray(pixwin_ratio, dtype=dtype)[: lmax + 1]
    return fl


def kappa_alm_to_shear_alm(
    kappa_alm: jax.Array,
    *,
    lmax: int | None = None,
    pixwin_ratio: jax.Array | None = None,
) -> jax.Array:
    """Convert scalar convergence `kappa_alm` `(nalm,)` to spin-2 `[E_lm, B_lm]` `(2, nalm)`.

    Applies `E_lm = -sqrt((l+2)(l-1) / (l(l+1))) * kappa_lm` for `l >= 2` and `B_lm = 0`,
    matching `GLASS` and `KaRMMa` in the HEALPix spin-2 convention. Note that `jax-fli`
    uses the opposite `+` sign in curved-sky Kaiser-Squires (`E_lm = +sqrt(...) * kappa_lm`);
    account for this sign flip when cross-checking against `jax-fli` or `BornRaytrace`.
    """
    if lmax is None:
        lmax = sht.alm_size_to_lmax(kappa_alm.shape[-1])
    rdtype = jnp.float32 if kappa_alm.dtype == jnp.complex64 else jnp.float64
    fl = kappa_to_shear_factor(lmax, pixwin_ratio=pixwin_ratio, dtype=rdtype)
    e_alm = sht.almxfl(kappa_alm, fl, lmax=lmax)
    b_alm = jnp.zeros_like(e_alm)
    return jnp.stack([e_alm, b_alm], axis=0)


def _resolve_hpx_analysis(
    nside: int,
    niter: int | None,
    weights: jax.Array | str | None,
) -> tuple[jax.Array | np.ndarray | None, int]:
    """Resolve HEALPix `map2alm` quadrature weights and iteration count.

    Default (`weights="pixel"`) uses HEALPix full pixel weights with `niter=1`
    (3 SHTs; shear relative RMS error 4.3e-6 at nside 256, 9.3e-7 at nside 1024) when pixel weights are available on
    disk, and falls back to uniform weights with `niter=3` otherwise.
    """
    if isinstance(weights, str):
        key = weights.lower()
        if key == "pixel":
            if sht.has_pixel_weights(nside):
                w = sht.load_pixel_weights(nside)
                return w, (1 if niter is None else int(niter))
            return None, (3 if niter is None else int(niter))
        if key == "uniform":
            return None, (3 if niter is None else int(niter))
        raise ValueError(f"Unsupported weights={weights!r}; expected 'pixel', 'uniform', None, or array")
    return weights, (3 if niter is None else int(niter))


def _gl_backend_for_device(device: str) -> str:
    d = device.lower()
    if d == "cpu":
        return "ducc0"
    if d in ("gpu", "auto"):
        return d
    raise ValueError(f"Unsupported device={device!r}; expected 'auto', 'cpu', or 'gpu'")


def kappa_to_alm(
    kappa: jax.Array,
    *,
    lmax: int | None = None,
    niter: int | None = None,
    weights: jax.Array | str | None = "pixel",
    nthreads: int = 1,
    device: str = "auto",
) -> jax.Array:
    """Analyze a convergence map (2D GL `(ntheta, nphi)` or 1D HEALPix `(npix,)`) to `kappa_alm`."""
    kappa = jnp.asarray(kappa)
    if kappa.ndim == 2:
        if lmax is None:
            lmax = kappa.shape[0] - 1
        return sht.map2alm_gl(
            kappa, lmax, spin=0, nthreads=nthreads, backend=_gl_backend_for_device(device)
        )
    if kappa.ndim == 1:
        nside = sht.npix2nside(kappa.shape[0])
        if lmax is None:
            lmax = 3 * nside - 1
        w, eff_niter = _resolve_hpx_analysis(nside, niter, weights)
        w_j = None if w is None else jnp.asarray(w, dtype=kappa.dtype)
        return sht.map2alm(kappa, lmax, spin=0, niter=eff_niter, weights=w_j, nthreads=nthreads)
    raise ValueError(f"Expected 1D HEALPix or 2D GL kappa map, got shape {kappa.shape}")


def kappa_to_shear_alm(
    kappa: jax.Array,
    *,
    lmax: int | None = None,
    niter: int | None = None,
    weights: jax.Array | str | None = "pixel",
    pixwin_ratio: jax.Array | None = None,
    nthreads: int = 1,
    device: str = "auto",
) -> jax.Array:
    """Transform a convergence map (2D GL or 1D HEALPix) directly to spin-2 `[E_lm, B_lm]` `(2, nalm)`."""
    kappa_alm = kappa_to_alm(
        kappa, lmax=lmax, niter=niter, weights=weights, nthreads=nthreads, device=device
    )
    lmax_eff = sht.alm_size_to_lmax(kappa_alm.shape[-1])
    return kappa_alm_to_shear_alm(kappa_alm, lmax=lmax_eff, pixwin_ratio=pixwin_ratio)


def kappa_to_shear(
    kappa: jax.Array,
    *,
    lmax: int | None = None,
    nside: int | None = None,
    niter: int | None = None,
    weights: jax.Array | str | None = "pixel",
    pixwin_ratio: jax.Array | None = None,
    nthreads: int = 1,
    device: str = "auto",
) -> jax.Array:
    """Transform a convergence map to spin-2 shear (`[gamma1, gamma2]` in HEALPix convention).

    Accepts either a 1D HEALPix map `(npix,)` or a 2D Gauss-Legendre map `(ntheta, nphi)`.
    - For HEALPix input, defaults to pixel-weighted analysis (`weights="pixel"`, `niter=1`,
      3 SHTs, relative RMS error 4.3e-6 at nside 256 and 9.3e-7 at nside 1024; pass `niter=0`
      for 1-pass GLASS-equivalent analysis or
      `weights="uniform"` for uniform-weight Richardson iteration).
    - For GL input, performs exact 1-pass `sht.map2alm_gl`, then synthesizes onto HEALPix
      if `nside` is given, or onto the input GL grid if `nside is None`.
    """
    kappa = jnp.asarray(kappa)
    shear_alm = kappa_to_shear_alm(
        kappa,
        lmax=lmax,
        niter=niter,
        weights=weights,
        pixwin_ratio=pixwin_ratio,
        nthreads=nthreads,
        device=device,
    )
    lmax_eff = sht.alm_size_to_lmax(shear_alm.shape[-1])
    if nside is not None:
        return sht.alm2map(shear_alm, nside, lmax=lmax_eff, spin=2, nthreads=nthreads)
    if kappa.ndim == 1:
        return sht.alm2map(
            shear_alm, sht.npix2nside(kappa.shape[0]), lmax=lmax_eff, spin=2, nthreads=nthreads
        )
    return sht.alm2map_gl(
        shear_alm,
        lmax=lmax_eff,
        spin=2,
        ntheta=kappa.shape[0],
        nphi=kappa.shape[1],
        nthreads=nthreads,
        backend=_gl_backend_for_device(device),
    )


def shear_alm_to_kappa_alm(shear_alm: jax.Array, *, lmax: int | None = None) -> jax.Array:
    """Kaiser-Squires inverse of `kappa_alm_to_shear_alm`: `[E_lm, B_lm]` `(..., nalm)` to convergence.

    Divides both by `-sqrt((l+2)(l-1) / (l(l+1)))`, so the first axis of the result holds the
    convergence and, from the B modes, the curl-like `kappa_B` that lensing alone leaves at zero.
    The multipoles `l < 2`, which shear does not carry, are zero.
    """
    if lmax is None:
        lmax = sht.alm_size_to_lmax(shear_alm.shape[-1])
    rdtype = jnp.float32 if shear_alm.dtype == jnp.complex64 else jnp.float64
    fl = kappa_to_shear_factor(lmax, dtype=rdtype)
    inverse = jnp.where(fl != 0.0, 1.0 / jnp.where(fl != 0.0, fl, 1.0), 0.0)
    return sht.almxfl(shear_alm, inverse, lmax=lmax)


def shear_to_kappa(
    shear: jax.Array,
    *,
    lmax: int | None = None,
    niter: int | None = None,
    weights: jax.Array | str | None = "pixel",
    nthreads: int = 1,
) -> jax.Array:
    """Kaiser-Squires convergence `[kappa_E, kappa_B]` of a full-sky shear map, on the same grid.

    Parameters
    ----------
    shear
        `[gamma1, gamma2]` in the HEALPix spin-2 convention, HEALPix `(2, npix)` or
        Gauss-Legendre `(2, ntheta, nphi)`.
    lmax, niter, weights
        Analysis of the map, as in `kappa_to_alm`.

    Returns
    -------
    Convergence maps of the shape of `shear`, without their monopole and dipole. Differentiable.
    """
    shear = jnp.asarray(shear)
    if shear.ndim == 3:
        ntheta, nphi = shear.shape[1:]
        lmax = ntheta - 1 if lmax is None else lmax
        kappa_alm = shear_alm_to_kappa_alm(sht.map2alm_gl(shear, lmax, spin=2, nthreads=nthreads), lmax=lmax)
        return jnp.stack(
            [sht.alm2map_gl(a, lmax, ntheta=ntheta, nphi=nphi, nthreads=nthreads) for a in kappa_alm]
        )
    nside = sht.npix2nside(shear.shape[-1])
    lmax = 3 * nside - 1 if lmax is None else lmax
    w, niter = _resolve_hpx_analysis(nside, niter, weights)
    shear_alm = sht.map2alm(shear, lmax, spin=2, niter=niter, weights=w, nthreads=nthreads)
    kappa_alm = shear_alm_to_kappa_alm(shear_alm, lmax=lmax)
    return jnp.stack([sht.alm2map(a, nside, lmax=lmax, nthreads=nthreads) for a in kappa_alm])


# @sc [decision:theory_and_spectra.camb_matter_species]
def camb_matter_shell_cls(
    pars,
    lmax: int,
    shells,
    *,
    target: str = "delta_tot",
    limber: bool = True,
    limber_lmin: int = 100,
    kmax: float = 20.0,
    n_k: int = 200,
) -> np.ndarray:
    """Compute symmetric `(S, S, lmax + 1)` matter shell `C_ell` via CAMB for a chosen perturbation variable.

    CAMB's `SplinedSourceWindow(source_type="counts")` with `counts_density=True`
    (used by `glass.ext.camb.matter_cls`) projects synchronous-gauge CDM overdensity
    `delta_cdm` rather than total matter `delta_tot` or CDM+baryon `delta_nonu`.
    For `target != "delta_cdm"`, this attaches the exact scale- and redshift-dependent
    transfer ratio `bias_kz(k, z) = sqrt(P_target(k, z) / P_cdm(k, z))` to each
    `SplinedSourceWindow`, producing true `delta_tot` (for lensing with total
    `Omega_m0`) or `delta_nonu` (CDM+baryon) shell spectra across all scales and
    redshifts, including the neutrino free-streaming transition.

    Parameters
    ----------
    pars
        Configured `camb.CAMBparams` instance.
    lmax
        Maximum multipole (inclusive).
    shells
        Sequence of radial windows, each either a GLASS `RadialWindow` (with `.za`,
        `.wa`) or a `(za, wa)` tuple.
    target
        CAMB transfer variable to project: `"delta_tot"` (default, total matter for
        lensing), `"delta_nonu"` (CDM + baryons), or `"delta_cdm"` (matches
        `glass.ext.camb.matter_cls`).
    limber, limber_lmin
        Passed to `pars.SourceTerms.limber_windows` and `limber_phi_lmin`.
    kmax, n_k
        Maximum wavenumber `[Mpc^-1]` and log-spaced grid size for `bias_kz(k, z)`.
        The high-`k` asymptotic ratio at `kmax` is extended flat to `1e4 Mpc^-1` so
        low-redshift shells never exceed the `k_bias` table bounds.
    """
    import camb

    def _densify_window(za: np.ndarray, wa: np.ndarray, max_dz: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
        if za.size >= 16 and float(np.max(np.diff(za))) <= 5.0 * max_dz:
            return za, wa
        span = float(za[-1] - za[0])
        n_pts = max(16, math.ceil(span / max_dz) + 1)
        z_fine = np.union1d(za, np.linspace(float(za[0]), float(za[-1]), n_pts))
        return z_fine, np.interp(z_fine, za, wa)

    windows_zw = [
        _densify_window(
            np.asarray(w.za, dtype=np.float64), np.asarray(w.wa, dtype=np.float64)
        )
        if hasattr(w, "za")
        else _densify_window(
            np.asarray(w[0], dtype=np.float64), np.asarray(w[1], dtype=np.float64)
        )
        for w in shells
    ]
    n_shells = len(windows_zw)

    want_nl = pars.NonLinear in (camb.model.NonLinear_pk, camb.model.NonLinear_both)
    z_max_shells = max(float(np.max(za)) for za, _ in windows_zw)

    if target != "delta_cdm":
        pk_target = camb.get_matter_power_interpolator(
            pars,
            nonlinear=want_nl,
            hubble_units=False,
            k_hunit=False,
            kmax=kmax,
            zmax=z_max_shells + 0.1,
            var1=target,
            var2=target,
        )
        pk_cdm = camb.get_matter_power_interpolator(
            pars,
            nonlinear=want_nl,
            hubble_units=False,
            k_hunit=False,
            kmax=kmax,
            zmax=z_max_shells + 0.1,
            var1="delta_cdm",
            var2="delta_cdm",
        )
        k_lo = max(float(pk_target.kmin), float(pk_cdm.kmin), 1e-5)
        k_hi = min(float(pk_target.kmax), float(pk_cdm.kmax), kmax)
        k_eval = np.geomspace(k_lo, k_hi, n_k)
        # Pad ends flat so SetTable2DBias covers any k required by low-z or high-l shells
        k_bias = np.concatenate([[1e-6], k_eval, [1e4]])

    p = pars.copy()
    p.WantTransfer = False
    p.WantCls = True
    p.Want_CMB = False
    p.min_l = 1
    p.set_for_lmax(lmax, lens_potential_accuracy=0)
    p.NonLinear = pars.NonLinear
    p.SourceTerms.limber_windows = limber
    p.SourceTerms.limber_phi_lmin = limber_lmin
    p.SourceTerms.counts_density = True
    p.SourceTerms.counts_redshift = False
    p.SourceTerms.counts_lensing = False
    p.SourceTerms.counts_velocity = False
    p.SourceTerms.counts_radial = False
    p.SourceTerms.counts_timedelay = False
    p.SourceTerms.counts_ISW = False
    p.SourceTerms.counts_potential = False
    p.SourceTerms.counts_evolve = False

    source_windows = []
    for za, wa in windows_zw:
        if target == "delta_cdm":
            sw = camb.sources.SplinedSourceWindow(z=za, W=wa, source_type="counts")
        else:
            p_t = pk_target.P(za, k_eval, grid=True).T  # (n_k, n_z)
            p_c = pk_cdm.P(za, k_eval, grid=True).T
            ratio = np.sqrt(np.maximum(p_t, 0.0) / np.maximum(p_c, 1e-300))
            bkz = np.ascontiguousarray(
                np.vstack([ratio[:1, :], ratio, ratio[-1:, :]]),
                dtype=np.float64,
            )
            sw = camb.sources.SplinedSourceWindow(
                z=za, W=wa, k_bias=k_bias, bias_kz=bkz, source_type="counts"
            )
        source_windows.append(sw)
    p.SourceWindows = source_windows

    d = camb.get_results(p).get_source_cls_dict(lmax=lmax, raw_cl=True)
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(i + 1):
            c_ij = np.asarray(d[f"W{i + 1}xW{j + 1}"], dtype=np.float64)[: lmax + 1]
            cls[i, j] = c_ij
            cls[j, i] = c_ij
    return cls
