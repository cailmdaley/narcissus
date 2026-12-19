"""Differentiable CMB lensing synthesis, lensed CMB remapping, and full-sky quadratic estimator.

Pure JAX functions with explicit harmonic latents or explicit PRNG keys (never
hidden RNG), composable under `jax.jit`, `jax.grad`, and `jax.vmap`.
"""

from __future__ import annotations

import math
from functools import lru_cache

import ducc0
import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from . import lognormal, raytrace, sht


def _resolve_latents(
    latents: jax.Array | None,
    key: jax.Array | None,
    lmax: int,
    dtype,
) -> jax.Array:
    if (latents is None) == (key is None):
        raise ValueError("Provide exactly one of 'latents' or 'key'")
    if latents is not None:
        return jnp.asarray(latents, dtype=dtype)
    return lognormal.white_noise_latents(key, lmax, dtype=dtype)


def _infer_lmax_from_real_latents(latents: jax.Array) -> int:
    n_real = latents.shape[-1]
    root = math.isqrt(n_real)
    if root * root != n_real or root < 1:
        raise ValueError(f"Real harmonic latent length {n_real} must equal (lmax + 1)^2")
    return root - 1


def gaussian_alm(
    cl: ArrayLike,
    *,
    latents: ArrayLike | None = None,
    key: jax.Array | None = None,
    lmax: int | None = None,
    dtype=None,
) -> jax.Array:
    """Synthesize isotropic complex HEALPix `alm` with power spectrum `cl`.

    Uses explicit real white-noise `latents` (shape `(..., (lmax + 1)^2)`) or an
    explicit JAX PRNG `key`. Differentiable with respect to both `cl` and `latents`,
    with finite zero gradient where `cl <= 0`.
    """
    cl = jnp.asarray(cl)
    if lmax is None:
        lmax = _infer_lmax_from_real_latents(latents) if latents is not None else (cl.shape[0] - 1)
    if dtype is not None:
        rdtype = sht._real_dtype(dtype)
    elif latents is not None:
        rdtype = sht._real_dtype(jnp.asarray(latents).dtype)
    else:
        rdtype = cl.dtype
    z = _resolve_latents(latents, key, lmax, rdtype)
    cl_use = cl[: lmax + 1].astype(rdtype)
    if cl_use.shape[0] <= lmax:
        cl_use = jnp.pad(cl_use, (0, lmax + 1 - cl_use.shape[0]))
    pos = cl_use > 0.0
    sqrt_cl = jnp.where(pos, jnp.sqrt(jnp.where(pos, cl_use, jnp.asarray(1.0, dtype=rdtype))), 0.0)
    u = sht.real_to_complex_alm(z, lmax)
    return sht.almxfl(u, sqrt_cl, lmax=lmax)


def gaussian_map(
    cl: ArrayLike,
    nside: int,
    *,
    latents: ArrayLike | None = None,
    key: jax.Array | None = None,
    lmax: int | None = None,
    dtype=None,
    nthreads: int = 1,
) -> jax.Array:
    """Synthesize a real HEALPix RING map `(npix,)` from isotropic spectrum `cl`."""
    cl = jnp.asarray(cl)
    if lmax is None:
        lmax = _infer_lmax_from_real_latents(latents) if latents is not None else (cl.shape[0] - 1)
    alm = gaussian_alm(cl, latents=latents, key=key, lmax=lmax, dtype=dtype)
    return sht.alm2map(alm, nside, lmax=lmax, spin=0, nthreads=nthreads)


def tail_power_spectrum(
    cl_full: ArrayLike,
    cls_shells: ArrayLike,
    w_cmb: ArrayLike,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
) -> jax.Array:
    """Compute exact power-matched residual `z > z_max` tail spectrum `max(0, C_full - w^T C_shells w)`.

    When `ncorr` is given, only shell pairs retained by banded correlation
    (`|i - j| <= ncorr`, plus all pairs for `ell < ncorr_full_below_ell`) contribute
    to the shell convergence spectrum so `C_shells + C_tail == C_full` wherever
    `C_shells <= C_full`.
    """
    cl_full = jnp.asarray(cl_full)
    cls_shells = jnp.asarray(cls_shells, dtype=cl_full.dtype)
    w_cmb = jnp.asarray(w_cmb, dtype=cl_full.dtype)
    nl = min(cl_full.shape[0], cls_shells.shape[-1])
    cls_eff = cls_shells[:, :, :nl]
    if ncorr is not None:
        n_shells = cls_eff.shape[0]
        idx = np.arange(n_shells)
        in_band = np.abs(idx[:, None] - idx[None, :]) <= int(ncorr)
        ell_mask = np.arange(nl) < int(ncorr_full_below_ell)
        keep = jnp.asarray(in_band[:, :, None] | ell_mask[None, None, :])
        cls_eff = jnp.where(keep, cls_eff, jnp.asarray(0.0, dtype=cl_full.dtype))
    cl_shells = jnp.einsum("i,j,ijl->l", w_cmb, w_cmb, cls_eff)
    return jnp.maximum(cl_full[:nl] - cl_shells, 0.0)


def observe_cmb(
    kappa_cmb: ArrayLike,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    response_ell: ArrayLike | None = None,
    filter_ell: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    noise_cl: ArrayLike | None = None,
    noise_latents: ArrayLike | None = None,
    key: jax.Array | None = None,
    noise_mask: ArrayLike | None = None,
    input_is_alm: bool = False,
    niter: int = 3,
    weights: ArrayLike | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Apply CMB lensing observation model: harmonic response, filter, mask, and reconstruction noise.

    Models the observed convergence map as:
      - When `noise_mask is None` (shared spatial mask):
            kappa_obs = mask * alm2map(F_l * (R_l * kappa_lm + n_lm))
        so on the full sky the auto-spectrum is `F_l^2 * (R_l^2 * C_l + N_l)` and
        cross-spectra with any LSS tracer `X` are `F_l * R_l * C_l^{kappa X}`.
      - When `noise_mask is not None` (separate spatial envelopes for signal and noise,
        such as SPT-3G `S * B^6` signal vs `S * B^4.69` noise or inhomogeneous local RMS):
            kappa_obs = mask * alm2map(F_l * R_l * kappa_lm)
                        + noise_mask * alm2map(F_l * n_lm)

    Parameters
    ----------
    kappa_cmb
        True CMB convergence HEALPix RING map `(npix,)` (default) or complex `alm`
        `(nalm,)` when `input_is_alm=True`.
    nside
        Output HEALPix resolution (inferred from `kappa_cmb` map when `input_is_alm=False`).
    lmax
        Maximum multipole for harmonic operations and noise synthesis.
    response_ell
        Optional harmonic signal response `R_l` multiplying the signal `kappa_lm` only.
    filter_ell
        Optional harmonic analysis filter `F_l` multiplying both signal and noise.
    mask
        Optional pixel-space mask `(npix,)` applied to the signal (and noise if `noise_mask is None`).
    noise_cl
        Optional reconstruction noise power spectrum `N_l`. Requires exactly one of
        `noise_latents` or `key`.
    noise_latents, key
        Explicit real harmonic white-noise latents or JAX PRNG key for the noise realization.
    noise_mask
        Optional separate pixel-space mask / RMS envelope `(npix,)` applied to the noise map.
    input_is_alm
        Set `True` when `kappa_cmb` is already in complex HEALPix `alm` form.
    niter, weights
        Richardson iteration count and quadrature weights for `sht.map2alm` when `kappa_cmb`
        is a map and harmonic filtering/response is requested.
    nthreads
        Number of threads passed to `ducc0`.

    Returns
    -------
    kappa_obs
        Observed CMB convergence HEALPix RING map of shape `(npix,)`.
    """
    kappa_cmb = jnp.asarray(kappa_cmb)
    if input_is_alm:
        if nside is None:
            raise ValueError("nside must be specified when input_is_alm=True")
        if lmax is None:
            lmax = sht.alm_size_to_lmax(kappa_cmb.shape[-1])
    else:
        nside_map = sht.npix2nside(kappa_cmb.shape[-1])
        if nside is None:
            nside = nside_map
        elif nside != nside_map:
            raise ValueError(f"nside={nside} does not match map nside={nside_map}")
        if lmax is None:
            if noise_latents is not None:
                lmax = _infer_lmax_from_real_latents(noise_latents)
            else:
                lmax = 3 * nside - 1

    noise_alm = None
    if noise_cl is not None:
        noise_alm = gaussian_alm(noise_cl, latents=noise_latents, key=key, lmax=lmax)

    has_harmonic_op = input_is_alm or (response_ell is not None) or (filter_ell is not None)

    if noise_mask is None:
        if has_harmonic_op:
            sig_alm = (
                kappa_cmb
                if input_is_alm
                else sht.map2alm(
                    kappa_cmb, lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads
                )
            )
            if response_ell is not None:
                sig_alm = sht.almxfl(sig_alm, response_ell, lmax=lmax)
            total_alm = sig_alm if noise_alm is None else (sig_alm + noise_alm)
            if filter_ell is not None:
                total_alm = sht.almxfl(total_alm, filter_ell, lmax=lmax)
            out = sht.alm2map(total_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)
        else:
            out = (
                kappa_cmb
                if noise_alm is None
                else (kappa_cmb + sht.alm2map(noise_alm, nside, lmax=lmax, spin=0, nthreads=nthreads))
            )
        if mask is not None:
            out = out * jnp.asarray(mask, dtype=out.dtype)
        return out

    # Separate spatial envelopes for signal and noise
    if has_harmonic_op:
        sig_alm = (
            kappa_cmb
            if input_is_alm
            else sht.map2alm(
                kappa_cmb, lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads
            )
        )
        if response_ell is not None:
            sig_alm = sht.almxfl(sig_alm, response_ell, lmax=lmax)
        if filter_ell is not None:
            sig_alm = sht.almxfl(sig_alm, filter_ell, lmax=lmax)
        sig_map = sht.alm2map(sig_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)
    else:
        sig_map = kappa_cmb

    if mask is not None:
        sig_map = sig_map * jnp.asarray(mask, dtype=sig_map.dtype)

    if noise_alm is None:
        return sig_map

    if filter_ell is not None:
        noise_alm = sht.almxfl(noise_alm, filter_ell, lmax=lmax)
    noise_map = sht.alm2map(noise_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)
    return sig_map + noise_map * jnp.asarray(noise_mask, dtype=sig_map.dtype)


# ---------------------------------------------------------------------------
# Unlensed CMB synthesis, gravitational lensing remapping, and observation
# ---------------------------------------------------------------------------


def _pad_or_trim(arr: ArrayLike, lmax: int, dtype) -> jax.Array:
    x = jnp.asarray(arr, dtype=dtype)[: lmax + 1]
    if x.shape[0] <= lmax:
        x = jnp.pad(x, (0, lmax + 1 - x.shape[0]))
    return x


def _safe_sqrt(x: jax.Array) -> jax.Array:
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, jnp.asarray(1.0, dtype=x.dtype))), 0.0)


def cmb_alm(
    cl_tt: ArrayLike,
    cl_ee: ArrayLike | None = None,
    cl_te: ArrayLike | None = None,
    cl_bb: ArrayLike | None = None,
    *,
    latents: ArrayLike | None = None,
    key: jax.Array | None = None,
    lmax: int | None = None,
    dtype=None,
) -> jax.Array:
    """Synthesize isotropic Gaussian CMB `alm` for temperature or correlated `(T, E, B)`.

    When all of `cl_ee`, `cl_te`, and `cl_bb` are `None`, returns a single
    temperature `alm` of shape `(nalm,)`. Otherwise returns `[T, E, B]` of shape
    `(3, nalm)` with exact `(T, E)` Cholesky correlation and independent `B`.
    Explicit real white-noise `latents` (shape `((lmax + 1)^2,)` or
    `(3, (lmax + 1)^2)`) or an explicit JAX PRNG `key` must be supplied.
    Differentiable with respect to all input spectra and latents, with zero
    gradient where a conditional variance is non-positive.
    """
    pol = (cl_ee is not None) or (cl_te is not None) or (cl_bb is not None)
    if not pol:
        return gaussian_alm(cl_tt, latents=latents, key=key, lmax=lmax, dtype=dtype)
    if (latents is None) == (key is None):
        raise ValueError("Provide exactly one of 'latents' or 'key'")

    cl_tt_a = jnp.asarray(cl_tt)
    if lmax is None:
        lmax = _infer_lmax_from_real_latents(latents) if latents is not None else (cl_tt_a.shape[0] - 1)
    if dtype is not None:
        rdtype = sht._real_dtype(dtype)
    elif latents is not None:
        rdtype = sht._real_dtype(jnp.asarray(latents).dtype)
    else:
        rdtype = cl_tt_a.dtype

    n_real = (lmax + 1) ** 2
    if latents is not None:
        z = jnp.asarray(latents, dtype=rdtype)
        if z.shape != (3, n_real):
            raise ValueError(f"Expected polarized latents shape {(3, n_real)}, got {z.shape}")
    else:
        z = jax.random.normal(key, (3, n_real), dtype=rdtype)

    tt = _pad_or_trim(cl_tt_a, lmax, rdtype)
    zeros = jnp.zeros(lmax + 1, dtype=rdtype)
    ee = zeros if cl_ee is None else _pad_or_trim(cl_ee, lmax, rdtype)
    te = zeros if cl_te is None else _pad_or_trim(cl_te, lmax, rdtype)
    bb = zeros if cl_bb is None else _pad_or_trim(cl_bb, lmax, rdtype)

    s_tt = _safe_sqrt(tt)
    tt_pos = tt > 0.0
    l_et = jnp.where(tt_pos, te / jnp.where(tt_pos, s_tt, jnp.asarray(1.0, dtype=rdtype)), 0.0)
    l_ee = _safe_sqrt(ee - l_et * l_et)
    l_bb = _safe_sqrt(bb)

    u = sht.real_to_complex_alm(z, lmax)
    t_lm = sht.almxfl(u[0], s_tt, lmax=lmax)
    e_lm = sht.almxfl(u[0], l_et, lmax=lmax) + sht.almxfl(u[1], l_ee, lmax=lmax)
    b_lm = sht.almxfl(u[2], l_bb, lmax=lmax)
    return jnp.stack([t_lm, e_lm, b_lm], axis=0)


def lens_cmb(
    unlensed_alm: ArrayLike,
    kappa_cmb: ArrayLike,
    *,
    nside: int | None = None,
    lmax_cmb: int | None = None,
    lmax_kappa: int | None = None,
    kappa_is_alm: bool = False,
    epsilon: float | None = None,
    niter: int = 3,
    weights: ArrayLike | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Remap unlensed CMB `alm` by the deflection field of convergence `kappa_cmb`.

    Evaluates `T_len(n) = T(n')` and (for polarized inputs) the parallel-transported
    Stokes parameters `P_len(n) = exp(-2i gamma) P(n')` at the deflected direction
    `n' = exp_n(grad phi)` on the unit sphere, where `phi_lm = 2 kappa_lm / (l(l+1))`
    solves `laplacian(phi) = -2 kappa` (matching `lenspyx` and `raytrace`). Uses
    on-grid spin-1 synthesis for the deflection and `ducc0.sht.synthesis_general`
    (via `raytrace._field`) for off-grid evaluation.

    Differentiable with respect to both `unlensed_alm` and `kappa_cmb`.

    Parameters
    ----------
    unlensed_alm
        Unlensed complex HEALPix `alm`: `(nalm,)` for temperature only, or
        `(3, nalm)` (`[T, E, B]`) for temperature and polarization.
    kappa_cmb
        CMB-lensing convergence HEALPix RING map `(npix,)` or complex `alm`
        `(nalm,)` when `kappa_is_alm=True`.
    nside
        Output HEALPix resolution (inferred from `kappa_cmb` when `kappa_is_alm=False`).
    lmax_cmb, lmax_kappa
        Band limits of `unlensed_alm` and `kappa_cmb` (inferred from array sizes).
    kappa_is_alm
        Set `True` when `kappa_cmb` is already in complex `alm` form.
    epsilon
        Accuracy of the off-grid synthesis (default `1e-10` in `float64`, `1e-5`
        in `float32`).
    niter, weights
        Richardson iterations and quadrature weights when transforming a `kappa_cmb` map.
    nthreads
        Number of `ducc0` threads.

    Returns
    -------
    lensed_maps
        Lensed HEALPix RING map `(npix,)` (`T`) or `(3, npix)` (`[T, Q, U]`).
    """
    unl = jnp.asarray(unlensed_alm)
    pol = unl.ndim == 2
    if pol and unl.shape[0] != 3:
        raise ValueError(f"Expected unlensed_alm shape (nalm,) or (3, nalm), got {unl.shape}")
    lmax_cmb = sht.alm_size_to_lmax(unl.shape[-1]) if lmax_cmb is None else int(lmax_cmb)

    kap = jnp.asarray(kappa_cmb)
    if kappa_is_alm:
        if nside is None:
            raise ValueError("nside must be specified when kappa_is_alm=True")
        lmax_kappa = sht.alm_size_to_lmax(kap.shape[-1]) if lmax_kappa is None else int(lmax_kappa)
        kappa_alm = kap
    else:
        nside_map = sht.npix2nside(kap.shape[-1])
        nside = nside_map if nside is None else int(nside)
        if nside != nside_map and lmax_kappa is None:
            lmax_kappa = 3 * nside_map - 1
        elif lmax_kappa is None:
            lmax_kappa = 3 * nside - 1
        kappa_alm = sht.map2alm(kap, lmax_kappa, spin=0, niter=niter, weights=weights, nthreads=nthreads)
    nside = int(nside)

    rdtype = sht._real_dtype(unl.dtype)
    eps = sht._default_epsilon(rdtype, epsilon)
    nt = int(nthreads)

    # d_lm = sqrt(l(l+1)) * phi_lm = 2 * kappa_lm / sqrt(l(l+1))
    ell_k = jnp.arange(lmax_kappa + 1, dtype=sht._real_dtype(kappa_alm.dtype))
    ell_safe = jnp.maximum(ell_k, 1.0)
    k2d = jnp.where(ell_k >= 1, 2.0 / jnp.sqrt(ell_safe * (ell_safe + 1.0)), 0.0)
    dlm = sht.almxfl(kappa_alm, k2d, lmax=lmax_kappa)
    d1 = sht.alm2map(jnp.stack([dlm, jnp.zeros_like(dlm)], axis=0), nside, lmax=lmax_kappa, spin=1, nthreads=nt)

    theta0, phi0 = raytrace._healpix_centres(nside)
    n0 = raytrace._unit_vector(theta0, phi0)
    e_theta0, e_phi0 = raytrace._local_basis(n0)
    d_vec = d1[0, :, None].astype(jnp.float64) * e_theta0 + d1[1, :, None].astype(jnp.float64) * e_phi0
    n1 = raytrace._exp_map(n0, d_vec)
    loc = raytrace._loc(n1)

    t_alm = unl[0] if pol else unl
    t_len = raytrace._field(t_alm[None], loc, 0, lmax_cmb, eps, nt)[0].astype(rdtype)
    if not pol:
        return t_len

    qu_u = raytrace._field(unl[1:], loc, 2, lmax_cmb, eps, nt)
    e1_t = raytrace._transport(e_theta0, n0, n1)
    e_theta1, e_phi1 = raytrace._local_basis(n1)
    c = jnp.sum(e1_t * e_theta1, axis=-1)
    s = jnp.sum(e1_t * e_phi1, axis=-1)
    c2 = (c * c - s * s).astype(rdtype)
    s2 = (2.0 * c * s).astype(rdtype)
    q_len = qu_u[0].astype(rdtype) * c2 + qu_u[1].astype(rdtype) * s2
    u_len = -qu_u[0].astype(rdtype) * s2 + qu_u[1].astype(rdtype) * c2
    return jnp.stack([t_len, q_len, u_len], axis=0)


def observe_cmb_maps(
    cmb_maps: ArrayLike,
    *,
    beam_ell: ArrayLike | None = None,
    beam_pol_ell: ArrayLike | None = None,
    foreground: ArrayLike | None = None,
    foreground_is_alm: bool = False,
    noise_cl: ArrayLike | None = None,
    noise_cl_pol: ArrayLike | None = None,
    noise_latents: ArrayLike | None = None,
    key: jax.Array | None = None,
    lmax: int | None = None,
    niter: int = 3,
    weights: ArrayLike | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Add foregrounds, apply beam smoothing, and add instrumental noise to CMB maps.

    Models `m_obs = B * (m_cmb + m_fg) + n` on a HEALPix RING grid for temperature
    `(npix,)` or `[T, Q, U]` `(3, npix)`. Foregrounds are added before beam
    convolution. When `beam_pol_ell` is omitted, `beam_ell` is used for polarization.
    Differentiable with respect to `cmb_maps`, `foreground`, `beam_ell`, and noise.
    """
    maps = jnp.asarray(cmb_maps)
    pol = maps.ndim == 2
    if pol and maps.shape[0] != 3:
        raise ValueError(f"Expected cmb_maps shape (npix,) or (3, npix), got {maps.shape}")
    nside = sht.npix2nside(maps.shape[-1])
    rdtype = maps.dtype
    nt = int(nthreads)

    has_beam = (beam_ell is not None) or (pol and beam_pol_ell is not None)
    has_noise = (noise_cl is not None) or (pol and noise_cl_pol is not None)
    if lmax is None:
        if noise_latents is not None:
            lmax = _infer_lmax_from_real_latents(noise_latents)
        else:
            lmax = 3 * nside - 1
    lmax = int(lmax)

    if foreground is not None:
        fg = jnp.asarray(foreground)
        if foreground_is_alm:
            fg_lmax = sht.alm_size_to_lmax(fg.shape[-1])
            if pol and fg.ndim == 2:
                fg_t = sht.alm2map(fg[0], nside, lmax=fg_lmax, spin=0, nthreads=nt)
                fg_qu = sht.alm2map(fg[1:], nside, lmax=fg_lmax, spin=2, nthreads=nt)
                fg = jnp.stack([fg_t, fg_qu[0], fg_qu[1]], axis=0)
            else:
                fg = sht.alm2map(fg, nside, lmax=fg_lmax, spin=0, nthreads=nt)
        if pol and fg.ndim == 1:
            maps = maps.at[0].add(fg.astype(rdtype))
        else:
            maps = maps + fg.astype(rdtype)

    if has_beam:
        if pol:
            bt = None if beam_ell is None else jnp.asarray(beam_ell, dtype=rdtype)
            bp = bt if beam_pol_ell is None else jnp.asarray(beam_pol_ell, dtype=rdtype)
            t_out = maps[0]
            if bt is not None:
                t_alm = sht.map2alm(t_out, lmax, spin=0, niter=niter, weights=weights, nthreads=nt)
                t_out = sht.alm2map(sht.almxfl(t_alm, bt, lmax=lmax), nside, lmax=lmax, spin=0, nthreads=nt)
            qu_out = maps[1:]
            if bp is not None:
                eb_alm = sht.map2alm(qu_out, lmax, spin=2, niter=niter, weights=weights, nthreads=nt)
                eb_alm = jnp.stack(
                    [sht.almxfl(eb_alm[0], bp, lmax=lmax), sht.almxfl(eb_alm[1], bp, lmax=lmax)],
                    axis=0,
                )
                qu_out = sht.alm2map(eb_alm, nside, lmax=lmax, spin=2, nthreads=nt)
            maps = jnp.stack([t_out, qu_out[0], qu_out[1]], axis=0)
        else:
            t_alm = sht.map2alm(maps, lmax, spin=0, niter=niter, weights=weights, nthreads=nt)
            maps = sht.alm2map(
                sht.almxfl(t_alm, jnp.asarray(beam_ell, dtype=rdtype), lmax=lmax),
                nside,
                lmax=lmax,
                spin=0,
                nthreads=nt,
            )

    if has_noise:
        if pol:
            nl_t = jnp.zeros(lmax + 1, dtype=rdtype) if noise_cl is None else jnp.asarray(noise_cl, dtype=rdtype)
            nl_p = (
                jnp.zeros(lmax + 1, dtype=rdtype)
                if noise_cl_pol is None
                else jnp.asarray(noise_cl_pol, dtype=rdtype)
            )
            n_alm = cmb_alm(
                nl_t, nl_p, None, nl_p, latents=noise_latents, key=key, lmax=lmax, dtype=rdtype
            )
            n_t = sht.alm2map(n_alm[0], nside, lmax=lmax, spin=0, nthreads=nt)
            n_qu = sht.alm2map(n_alm[1:], nside, lmax=lmax, spin=2, nthreads=nt)
            maps = maps + jnp.stack([n_t, n_qu[0], n_qu[1]], axis=0)
        else:
            n_alm = gaussian_alm(noise_cl, latents=noise_latents, key=key, lmax=lmax, dtype=rdtype)
            maps = maps + sht.alm2map(n_alm, nside, lmax=lmax, spin=0, nthreads=nt)

    return maps


# ---------------------------------------------------------------------------
# Full-sky quadratic lensing estimator: Wigner-d response, N0, and reconstruction
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _gl_nodes_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    theta = np.asarray(ducc0.misc.GL_thetas(int(n)), dtype=np.float64)
    w = np.asarray(ducc0.misc.GL_weights(int(n), 1), dtype=np.float64) / (2.0 * math.pi)
    theta.setflags(write=False)
    w.setflags(write=False)
    return theta, w


def _wigner_pos(cl: np.ndarray, theta: np.ndarray, s1: int, s2: int, nthreads: int = 1) -> np.ndarray:
    """Evaluate `sum_l (2l + 1) / (4 pi) * cl[l] * d^l_{s1, s2}(theta)` via `ducc0`."""
    if s1 == 0 and s2 != 0:
        sgn = 1.0 if (s2 < 0 or s2 % 2 == 0) else -1.0
        return sgn * _wigner_pos(cl, theta, abs(s2), 0, nthreads=nthreads)
    lmax = len(cl) - 1
    s1_pos = s1 >= 0
    sgn_s1 = 1.0 if s1_pos else (1.0 if (s1 + s2) % 2 == 0 else -1.0)
    prefac = np.sqrt(np.arange(1, 2 * lmax + 3, 2, dtype=np.float64)) * (sgn_s1 / math.sqrt(4.0 * math.pi))
    alm = np.ascontiguousarray((prefac * cl)[None, :], dtype=np.complex128)
    mval = np.array([abs(s1)], dtype=np.uint64)
    mstart = np.array([0], dtype=np.uint64)
    if s2 == 0:
        leg = ducc0.sht.experimental.alm2leg(
            alm=alm, spin=0, lmax=lmax, mval=mval, mstart=mstart, theta=theta, mode="STANDARD", nthreads=nthreads
        )
        return np.asarray(leg[0, :, 0].real, dtype=np.float64)
    leg = ducc0.sht.experimental.alm2leg(
        alm=alm, spin=abs(s2), lmax=lmax, mval=mval, mstart=mstart, theta=theta, mode="GRAD_ONLY", nthreads=nthreads
    )
    leg0 = leg[0, :, 0]
    leg1 = leg[1, :, 0]
    s_sgn = 1.0 if s2 % 2 == 0 else -1.0
    w_pos = -(leg0.real + leg1.imag)
    w_neg = -s_sgn * (leg0.real - leg1.imag)
    use_pos = (s2 >= 0) if s1_pos else (s2 < 0)
    return np.asarray(w_pos if use_pos else w_neg, dtype=np.float64)


def _wigner_coeff(
    xi_w: np.ndarray, theta: np.ndarray, s1: int, s2: int, lmax: int, nthreads: int = 1
) -> np.ndarray:
    """Evaluate `2 pi * sum_theta xi_w(theta) * d^l_{s1, s2}(theta)` via `ducc0`."""
    if s1 < 0:
        sgn = 1.0 if (s1 + s2) % 2 == 0 else -1.0
        return _wigner_coeff(sgn * xi_w, theta, -s1, -s2, lmax, nthreads=nthreads)
    if s1 == 0 and s2 != 0:
        sgn = 1.0 if (s1 + s2) % 2 == 0 else -1.0
        return _wigner_coeff(sgn * xi_w, theta, s2, s1, lmax, nthreads=nthreads)
    mval = np.array([abs(s1)], dtype=np.uint64)
    mstart = np.array([0], dtype=np.uint64)
    fac = (2.0 * math.pi * math.sqrt(4.0 * math.pi)) / np.sqrt(np.arange(1, 2 * lmax + 3, 2, dtype=np.float64))
    lmin = max(abs(s1), abs(s2))
    xis = np.asarray(xi_w, dtype=np.complex128)
    if s2 == 0:
        out = ducc0.sht.experimental.leg2alm(
            leg=xis.reshape(1, -1, 1),
            spin=0,
            lmax=lmax,
            mval=mval,
            mstart=mstart,
            theta=theta,
            mode="STANDARD",
            nthreads=nthreads,
        ).reshape(lmax + 1).real
        sgn = 1.0 if s1 > 0 else (1.0 if abs(s1) % 2 == 0 else -1.0)
        out[:lmin] = 0.0
        return sgn * out * fac
    leg_in = np.ascontiguousarray(np.stack([xis, (1j * math.copysign(1.0, s2)) * xis]).reshape(2, -1, 1))
    out = ducc0.sht.experimental.leg2alm(
        leg=leg_in,
        spin=abs(s2),
        lmax=lmax,
        mval=mval,
        mstart=mstart,
        theta=theta,
        mode="GRAD_ONLY",
        nthreads=nthreads,
    ).reshape(lmax + 1).real
    sgn = -1.0 if s2 > 0 else (-1.0 if abs(s2) % 2 == 0 else 1.0)
    out[:lmin] = 0.0
    return sgn * out * fac


def _wigner_conv(
    cl1: np.ndarray,
    cl2: np.ndarray,
    sp1: int,
    s1: int,
    sp2: int,
    s2: int,
    lmax_out: int,
    nthreads: int = 1,
) -> np.ndarray:
    """Exact Gauss-Legendre Wigner-d convolution matching `plancklens.utils_spin.wignerc`."""
    if not (np.any(cl1) and np.any(cl2)):
        return np.zeros(lmax_out + 1, dtype=np.float64)
    lmax_tot = (len(cl1) - 1) + (len(cl2) - 1) + lmax_out
    n_gl = (lmax_tot + 2 - (lmax_tot % 2)) // 2
    theta, w = _gl_nodes_weights(n_gl)
    xi1 = _wigner_pos(np.asarray(cl1, dtype=np.float64), theta, sp1, s1, nthreads=nthreads)
    xi2 = _wigner_pos(np.asarray(cl2, dtype=np.float64), theta, sp2, s2, nthreads=nthreads)
    return _wigner_coeff(xi1 * xi2 * w, theta, sp1 + sp2, s1 + s2, lmax_out, nthreads=nthreads)


def _spin_raise(s: int, lmax: int) -> np.ndarray:
    out = np.zeros(lmax + 1, dtype=np.float64)
    ls = np.arange(abs(s), lmax + 1, dtype=np.float64)
    out[abs(s) :] = np.sqrt((ls - s) * (ls + s + 1.0))
    return out


def _spin_lower(s: int, lmax: int) -> np.ndarray:
    out = np.zeros(lmax + 1, dtype=np.float64)
    ls = np.arange(abs(s), lmax + 1, dtype=np.float64)
    out[abs(s) :] = -np.sqrt((ls + s) * (ls - s + 1.0))
    return out


def _get_cl_np(cls: dict, key: str, lmax: int) -> np.ndarray:
    out = np.zeros(lmax + 1, dtype=np.float64)
    if key in cls and cls[key] is not None:
        arr = np.asarray(cls[key], dtype=np.float64)
        n = min(len(arr), lmax + 1)
        out[:n] = arr[:n]
    return out


def _spin_cls(s1: int, s2: int, cls: dict, lmax: int) -> np.ndarray:
    """Spin-weighted spectrum `_{s1}X_{lm} _{s2}X^*_{lm}` for parity-even `(T, E, B)`."""
    if s1 < 0:
        sgn = 1.0 if (s1 + s2) % 2 == 0 else -1.0
        return sgn * _spin_cls(-s1, -s2, cls, lmax)
    if s1 == 0:
        return _get_cl_np(cls, "tt", lmax) if s2 == 0 else -_get_cl_np(cls, "te", lmax)
    if s2 == 0:
        return -_get_cl_np(cls, "te", lmax)
    ee = _get_cl_np(cls, "ee", lmax)
    bb = _get_cl_np(cls, "bb", lmax)
    return (ee + bb) if s2 == 2 else (ee - bb)


def _spin_filter(sout: int, sin: int, fal: dict, lmax: int) -> np.ndarray:
    if sin == 0:
        return _get_cl_np(fal, "tt", lmax) if sout == 0 else -_get_cl_np(fal, "te", lmax)
    if sout == 0:
        return -0.5 * _get_cl_np(fal, "te", lmax)
    ee = _get_cl_np(fal, "ee", lmax)
    bb = _get_cl_np(fal, "bb", lmax)
    return 0.5 * ((ee + bb) if sout == sin else (ee - bb))


def _build_ivf_filter_np(
    cls_total: dict, lmin_cmb: int, lmax_cmb: int, estimator: str
) -> dict[str, np.ndarray]:
    """Compute isotropic inverse-variance filter spectra `fal = C_tot^{-1}`."""
    mask = np.zeros(lmax_cmb + 1, dtype=bool)
    mask[max(int(lmin_cmb), 0) :] = True
    zeros = np.zeros(lmax_cmb + 1, dtype=np.float64)
    if estimator == "tt":
        tt = _get_cl_np(cls_total, "tt", lmax_cmb)
        ok = mask & np.isfinite(tt) & (tt > 0.0)
        return {"tt": np.where(ok, 1.0 / np.where(ok, tt, 1.0), 0.0)}
    if estimator == "pol":
        ee = _get_cl_np(cls_total, "ee", lmax_cmb)
        bb = _get_cl_np(cls_total, "bb", lmax_cmb)
        ok_e = mask & (np.arange(lmax_cmb + 1) >= 2) & (ee > 0.0)
        ok_b = mask & (np.arange(lmax_cmb + 1) >= 2) & (bb > 0.0)
        return {
            "ee": np.where(ok_e, 1.0 / np.where(ok_e, ee, 1.0), 0.0),
            "bb": np.where(ok_b, 1.0 / np.where(ok_b, bb, 1.0), 0.0),
        }
    if estimator == "gmv":
        tt = _get_cl_np(cls_total, "tt", lmax_cmb)
        ee = _get_cl_np(cls_total, "ee", lmax_cmb)
        te = _get_cl_np(cls_total, "te", lmax_cmb)
        bb = _get_cl_np(cls_total, "bb", lmax_cmb)
        ell = np.arange(lmax_cmb + 1)
        mask_p = mask & (ell >= 2)
        det = tt * ee - te * te
        ok_both = mask_p & (det > 0.0) & (tt > 0.0) & (ee > 0.0)
        ok_t_only = mask & (~ok_both) & (tt > 0.0)
        safe_det = np.where(ok_both, det, 1.0)
        safe_tt = np.where(ok_t_only, tt, 1.0)
        f_tt = np.where(ok_both, ee / safe_det, np.where(ok_t_only, 1.0 / safe_tt, 0.0))
        f_ee = np.where(ok_both, tt / safe_det, zeros)
        f_te = np.where(ok_both, -te / safe_det, zeros)
        ok_b = mask_p & (bb > 0.0)
        f_bb = np.where(ok_b, 1.0 / np.where(ok_b, bb, 1.0), 0.0)
        return {"tt": f_tt, "ee": f_ee, "te": f_te, "bb": f_bb}
    raise ValueError(f"estimator must be 'tt', 'pol', or 'gmv', got {estimator!r}")


def _qe_terms(estimator: str, cls_weight: dict, lmax_cmb: int) -> list[tuple[int, int, np.ndarray, int, int, np.ndarray]]:
    """Return `(si, so, cl_a, ti, to, cl_b)` spin-weighted QE leg pairs (matching `plancklens`)."""
    spins = [0] if estimator == "tt" else ([-2, 2] if estimator == "pol" else [0, -2, 2])
    terms = []
    for s_left in spins:
        cl_a = np.full(lmax_cmb + 1, 1.0 if s_left == 0 else 0.5, dtype=np.float64)
        sout = -s_left
        mr_r = -0.5 * _spin_raise(sout, lmax_cmb)
        for s_in in spins:
            cl_s = mr_r * _spin_cls(sout, s_in, cls_weight, lmax_cmb)
            if np.any(cl_s):
                cl_b = (2.0 if s_in == 0 else 1.0) * cl_s
                terms.append((s_left, s_left, cl_a, s_in, sout + 1, cl_b))
    return terms


def _infer_qe_lmax_cmb(cls_weight: dict, cls_total: dict, estimator: str, lmax_cmb: int | None) -> int:
    if lmax_cmb is not None:
        return int(lmax_cmb)
    keys = ("tt",) if estimator == "tt" else (("ee",) if estimator == "pol" else ("tt", "ee"))
    lens = [len(d[k]) - 1 for d in (cls_weight, cls_total) for k in keys if k in d and d[k] is not None]
    if not lens:
        raise ValueError(f"Missing required spectra {keys} in cls_weight / cls_total")
    return min(lens)


def _tt_lensing_response_n0_np(
    cl_w: np.ndarray,
    cl_cmb: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    ivf_11: np.ndarray,
    ivf_22: np.ndarray,
    ivf_12: np.ndarray,
    lmax_o: int,
    nthreads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Unnormalized `(R_L^phi, N_L^{(0),phi})` for the unsymmetrized two-map TT lensing QE."""
    lmax_c = len(cl_w) - 1
    ls_c = np.arange(lmax_c + 1, dtype=np.float64)
    s01 = np.sqrt(ls_c * (ls_c + 1.0))
    cl_b = -s01 * cl_w
    mr = -0.5 * s01 * cl_cmb
    pr = 0.5 * s01 * cl_cmb
    ls_o = np.arange(lmax_o + 1, dtype=np.float64)
    c2 = ls_o * (ls_o + 1.0)

    r_pr = _wigner_conv(f1, cl_b * f2 * mr, 0, 0, 1, 1, lmax_o, nthreads)
    r_pr += _wigner_conv(f1 * mr, cl_b * f2, 0, 1, 1, 0, lmax_o, nthreads)
    r_mr = _wigner_conv(f1, cl_b * f2 * pr, 0, 0, 1, -1, lmax_o, nthreads)
    r_mr += _wigner_conv(f1 * pr, cl_b * f2, 0, -1, 1, 0, lmax_o, nthreads)
    r_phi = c2 * (r_pr - r_mr)

    c_bb = cl_b * cl_b * ivf_22
    c_ab = cl_b * ivf_12
    r_sutv = _wigner_conv(ivf_11, c_bb, 0, 0, 1, 1, lmax_o, nthreads)
    r_sutv += _wigner_conv(c_ab, c_ab, 0, 1, 1, 0, lmax_o, nthreads)
    r_msmt = _wigner_conv(ivf_11, c_bb, 0, 0, -1, 1, lmax_o, nthreads)
    r_msmt += _wigner_conv(c_ab, c_ab, 0, 1, -1, 0, lmax_o, nthreads)
    return r_phi, 0.5 * c2 * (r_sutv + r_msmt)


def _phi_to_kappa_response_n0(
    r_phi: np.ndarray, n0_unnorm: np.ndarray, lmax_o: int
) -> tuple[np.ndarray, np.ndarray]:
    ls = np.arange(lmax_o + 1, dtype=np.float64)
    f_l = 0.5 * ls * (ls + 1.0)
    ok_l = (ls >= 2.0) & (r_phi != 0.0)
    r_kappa = np.where(ok_l, r_phi / np.where(ok_l, f_l, 1.0), 0.0)
    n0_kappa = np.where(ok_l, n0_unnorm / np.where(ok_l, r_kappa * r_kappa, 1.0), 0.0)
    return r_kappa, n0_kappa


def _profile_array_np(profile_ell: jax.Array | np.ndarray | None, lmax_c: int) -> np.ndarray:
    if profile_ell is None:
        return np.ones(lmax_c + 1, dtype=np.float64)
    out = np.zeros(lmax_c + 1, dtype=np.float64)
    arr = np.asarray(profile_ell, dtype=np.float64)
    n = min(len(arr), lmax_c + 1)
    out[:n] = arr[:n]
    return out


def qe_response_n0(
    cls_weight: dict[str, jax.Array | np.ndarray],
    cls_total: dict[str, jax.Array | np.ndarray],
    *,
    lmax_cmb: int | None = None,
    lmin_cmb: int = 2,
    lmax_out: int | None = None,
    estimator: str = "gmv",
    cls_cmb: dict[str, jax.Array | np.ndarray] | None = None,
    cls_ivfs: dict[str, jax.Array | np.ndarray] | None = None,
    cls_total_grad: dict[str, jax.Array | np.ndarray] | None = None,
    cls_total_cross: dict[str, jax.Array | np.ndarray] | None = None,
    nthreads: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytic full-sky QE response and Gaussian `N0` noise for convergence `kappa`.

    Evaluates the isotropic full-sky lensing gradient response `R_L^kappa` and
    normalized Gaussian reconstruction noise `N_L^{(0),kappa}` via exact
    Gauss-Legendre Wigner-small-d convolutions (matching `plancklens.qresp` and
    `plancklens.nhl` up to the `kappa_LM = L(L+1)/2 * phi_LM` conversion).

    When `cls_total_grad` and `cls_total_cross` are supplied with `estimator='tt'`,
    computes the response and `N0` for the unsymmetrized two-map gradient-cleaned
    estimator (Madhavacheril & Hill 2018), where the non-gradient leg uses
    `cls_total` and the gradient leg uses `cls_total_grad`.

    Relations to the lensing-potential `phi` convention:
      - `R_L^phi = (L (L + 1) / 2) * R_L^kappa`
      - `N_L^{(0),phi} = N_L^{(0),kappa} / (L (L + 1) / 2)^2`

    Parameters
    ----------
    cls_weight
        Fiducial CMB spectra in the QE weights (`'tt'`, and `'ee'`, `'te'`, optional
        `'bb'`; typically lensed gradient spectra).
    cls_total
        Beam-deconvolved total CMB + noise spectra `C_l + N_l / B_l^2` defining the
        isotropic inverse-variance filter (`'tt'`, and `'ee'`, `'te'`, `'bb'`).
    lmax_cmb, lmin_cmb
        CMB multipole range included in the estimator.
    lmax_out
        Maximum reconstructed multipole `L` (default: `lmax_cmb`).
    estimator
        One of `'tt'` (temperature only), `'pol'` (polarization-only MV), or `'gmv'`
        (joint global minimum-variance `T + E + B`).
    cls_cmb
        True lensed CMB spectra in the signal response (defaults to `cls_weight`).
    cls_ivfs
        True spectra of the inverse-variance filtered maps `X_bar` (defaults to the
        matched-filter inverse covariance `fal = C_tot^{-1}`).
    cls_total_grad
        Optional beam-deconvolved total spectrum dict (`'tt'`) of the separate
        temperature map feeding the gradient leg (`estimator='tt'` only).
    cls_total_cross
        Optional beam-deconvolved cross-spectrum dict (`'tt'`) between the
        non-gradient and gradient-leg temperature maps (required with
        `cls_total_grad`).
    nthreads
        Number of `ducc0` threads.

    Returns
    -------
    response, n0
        Real `float64` arrays of shape `(lmax_out + 1,)`: the convergence response
        `R_L^kappa` (so `kappa_hat_LM = g_LM / response[L]`) and normalized Gaussian
        noise `N_L^{(0),kappa}`. Entries at `L < 2` (or where `R_L == 0`) are zero.
    """
    lmax_c = _infer_qe_lmax_cmb(cls_weight, cls_total, estimator, lmax_cmb)
    lmax_o = lmax_c if lmax_out is None else int(lmax_out)
    nt = int(nthreads)
    fal = _build_ivf_filter_np(cls_total, lmin_cmb, lmax_c, estimator)
    cmb_true = cls_weight if cls_cmb is None else cls_cmb

    if cls_total_grad is not None or cls_total_cross is not None:
        if estimator != "tt":
            raise ValueError("cls_total_grad / cls_total_cross are only supported for estimator='tt'")
        if cls_total_grad is None or cls_total_cross is None:
            raise ValueError("Provide both cls_total_grad and cls_total_cross for the two-map estimator")
        f1 = fal["tt"]
        f2 = _build_ivf_filter_np(cls_total_grad, lmin_cmb, lmax_c, "tt")["tt"]
        ivf_11 = f1 if cls_ivfs is None else _get_cl_np(cls_ivfs, "tt", lmax_c)
        ivf_12 = f1 * f2 * _get_cl_np(cls_total_cross, "tt", lmax_c)
        r_phi, n0_unnorm = _tt_lensing_response_n0_np(
            _get_cl_np(cls_weight, "tt", lmax_c),
            _get_cl_np(cmb_true, "tt", lmax_c),
            f1,
            f2,
            ivf_11,
            f2,
            ivf_12,
            lmax_o,
            nt,
        )
        return _phi_to_kappa_response_n0(r_phi, n0_unnorm, lmax_o)

    ivfs_true = fal if cls_ivfs is None else cls_ivfs

    terms = _qe_terms(estimator, cls_weight, lmax_c)
    ls = np.arange(lmax_o + 1, dtype=np.float64)
    c_l = np.sqrt(ls * (ls + 1.0))

    r_phi = np.zeros(lmax_o + 1, dtype=np.float64)
    spins_all = (0,) if estimator == "tt" else ((-2, 2) if estimator == "pol" else (0, -2, 2))
    for si, so, cl_a, ti, to, cl_b in terms:
        for s2 in spins_all:
            fa = _spin_filter(si, s2, fal, lmax_c)
            if not np.any(fa):
                continue
            for t2 in spins_all:
                fb = _spin_filter(ti, t2, fal, lmax_c)
                if not np.any(fb):
                    continue
                coupl_st = _spin_cls(-s2, t2, cmb_true, lmax_c)
                coupl_ts = _spin_cls(-t2, s2, cmb_true, lmax_c)
                pr_st = -0.5 * _spin_lower(-s2, lmax_c) * coupl_st
                mr_st = -0.5 * _spin_raise(-s2, lmax_c) * coupl_st
                pr_ts = -0.5 * _spin_lower(-t2, lmax_c) * coupl_ts
                mr_ts = -0.5 * _spin_raise(-t2, lmax_c) * coupl_ts

                r_pr = _wigner_conv(cl_a * fa, cl_b * fb * mr_st, so, s2, to, -s2 + 1, lmax_o, nt)
                r_pr += _wigner_conv(cl_a * fa * mr_ts, cl_b * fb, so, -t2 + 1, to, t2, lmax_o, nt)
                r_mr = _wigner_conv(cl_a * fa, cl_b * fb * pr_st, so, s2, to, -s2 - 1, lmax_o, nt)
                r_mr += _wigner_conv(cl_a * fa * pr_ts, cl_b * fb, so, -t2 - 1, to, t2, lmax_o, nt)
                r_phi += (c_l * c_l) * (r_pr - r_mr)

    if cls_ivfs is None and cls_cmb is None:
        # Matched optimal filter: unnormalized N0 equals R_L^phi
        n0_unnorm = r_phi.copy()
    else:
        n0_unnorm = np.zeros(lmax_o + 1, dtype=np.float64)
        for si, so, cla1, ti, to, clb1 in terms:
            sgn_ms = 1.0 if (si + so) % 2 == 0 else -1.0
            sgn_mt = 1.0 if (ti + to) % 2 == 0 else -1.0
            for ui, uo, cla2, vi, vo, clb2 in terms:
                c_su = cla1 * cla2 * _spin_cls(si, ui, ivfs_true, lmax_c)
                c_tv = clb1 * clb2 * _spin_cls(ti, vi, ivfs_true, lmax_c)
                c_sv = cla1 * clb2 * _spin_cls(si, vi, ivfs_true, lmax_c)
                c_tu = clb1 * cla2 * _spin_cls(ti, ui, ivfs_true, lmax_c)
                r_sutv = _wigner_conv(c_su, c_tv, so, uo, to, vo, lmax_o, nt)
                r_sutv += _wigner_conv(c_sv, c_tu, so, vo, to, uo, lmax_o, nt)

                cm_su = sgn_ms * cla1 * cla2 * _spin_cls(-si, ui, ivfs_true, lmax_c)
                cm_tv = sgn_mt * clb1 * clb2 * _spin_cls(-ti, vi, ivfs_true, lmax_c)
                cm_sv = sgn_ms * cla1 * clb2 * _spin_cls(-si, vi, ivfs_true, lmax_c)
                cm_tu = sgn_mt * clb1 * cla2 * _spin_cls(-ti, ui, ivfs_true, lmax_c)
                r_msmt = _wigner_conv(cm_su, cm_tv, -so, uo, -to, vo, lmax_o, nt)
                r_msmt += _wigner_conv(cm_sv, cm_tu, -so, vo, -to, uo, lmax_o, nt)

                n0_unnorm += 0.5 * (c_l * c_l) * (r_sutv - r_msmt)

    return _phi_to_kappa_response_n0(r_phi, n0_unnorm, lmax_o)


def qe_hardened_response_n0(
    cls_weight: dict[str, jax.Array | np.ndarray],
    cls_total: dict[str, jax.Array | np.ndarray],
    *,
    profile_ell: jax.Array | np.ndarray | None = None,
    lmax_cmb: int | None = None,
    lmin_cmb: int = 2,
    lmax_out: int | None = None,
    cls_cmb: dict[str, jax.Array | np.ndarray] | None = None,
    cls_ivfs: dict[str, jax.Array | np.ndarray] | None = None,
    nthreads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute response matrix, effective response, and `N0` for a bias-hardened TT QE.

    Hardens the temperature-only lensing estimator against a point-source
    (`profile_ell=None`, Namikawa et al. 2013; Osborne et al. 2014) or azimuthally
    symmetric extended-profile foreground (`profile_ell`, Sailer et al. 2020) with
    beam-deconvolved harmonic profile `u_l` and covariance perturbation
    `delta <T T^dagger> = u diag(s) u`.

    The 2x2 response matrix `R` follows `plancklens.qresp` (`s` / `stt`) conventions
    with index 0 for convergence `kappa` and index 1 for the profile-squared field `s`:
    `g_phi = R[0, 0] kappa + R[0, 1] s` and `g_s = R[1, 0] kappa + R[1, 1] s`, where
    `g_s = -0.5 * map2alm((u T_bar)^2)`. With `alpha_L = R[0, 1] / R[1, 1]`, the
    hardened estimator is `kappa_hat = (g_phi - alpha_L g_s) / response`, and its
    normalization is `1 / response`.

    Returns
    -------
    response_matrix, response, n0
        `response_matrix` has shape `(2, 2, lmax_out + 1)` (`float64`). `response`
        is the effective hardened convergence response `R_L^{BH}` and `n0` is the
        normalized Gaussian reconstruction noise `N_L^{(0),BH}`, both of shape
        `(lmax_out + 1,)` and zero for `L < 2` (or where `R_L^{BH} == 0`).
    """
    lmax_c = _infer_qe_lmax_cmb(cls_weight, cls_total, "tt", lmax_cmb)
    lmax_o = lmax_c if lmax_out is None else int(lmax_out)
    nt = int(nthreads)

    cl_w = _get_cl_np(cls_weight, "tt", lmax_c)
    cl_cmb = cl_w if cls_cmb is None else _get_cl_np(cls_cmb, "tt", lmax_c)
    fal = _build_ivf_filter_np(cls_total, lmin_cmb, lmax_c, "tt")["tt"]
    ivf = fal if cls_ivfs is None else _get_cl_np(cls_ivfs, "tt", lmax_c)
    u = _profile_array_np(profile_ell, lmax_c)

    ls_c = np.arange(lmax_c + 1, dtype=np.float64)
    s01 = np.sqrt(ls_c * (ls_c + 1.0))
    ls_o = np.arange(lmax_o + 1, dtype=np.float64)
    c_l = np.sqrt(ls_o * (ls_o + 1.0))
    f_l = 0.5 * ls_o * (ls_o + 1.0)
    ok_l = ls_o >= 2.0
    safe_f = np.where(ok_l, f_l, 1.0)

    r_pp, n_pp = _tt_lensing_response_n0_np(cl_w, cl_cmb, fal, fal, ivf, ivf, ivf, lmax_o, nt)
    uf = u * fal
    r_ps = c_l * _wigner_conv(uf, -s01 * cl_w * uf, 0, 0, 1, 0, lmax_o, nt)
    r_sp = r_ps if cls_cmb is None else c_l * _wigner_conv(uf, -s01 * cl_cmb * uf, 0, 0, 1, 0, lmax_o, nt)
    u2f = u * uf
    r_ss = 0.5 * _wigner_conv(u2f, u2f, 0, 0, 0, 0, lmax_o, nt)

    if cls_ivfs is None:
        n_ps = r_ps
        n_ss = r_ss
    else:
        uivf = u * ivf
        n_ps = c_l * _wigner_conv(uivf, -s01 * cl_w * uivf, 0, 0, 1, 0, lmax_o, nt)
        u2ivf = u * uivf
        n_ss = 0.5 * _wigner_conv(u2ivf, u2ivf, 0, 0, 0, 0, lmax_o, nt)

    r_mat = np.zeros((2, 2, lmax_o + 1), dtype=np.float64)
    r_mat[0, 0] = np.where(ok_l, r_pp / safe_f, 0.0)
    r_mat[0, 1] = r_ps
    r_mat[1, 0] = np.where(ok_l, r_sp / safe_f, 0.0)
    r_mat[1, 1] = r_ss

    ok_s = r_ss != 0.0
    alpha = np.where(ok_s, r_ps / np.where(ok_s, r_ss, 1.0), 0.0)
    r_bh = np.where(ok_l, r_mat[0, 0] - alpha * r_mat[1, 0], 0.0)
    n_bh_unnorm = n_pp - 2.0 * alpha * n_ps + alpha * alpha * n_ss
    ok_bh = ok_l & (r_bh != 0.0)
    n0_bh = np.where(ok_bh, n_bh_unnorm / np.where(ok_bh, r_bh * r_bh, 1.0), 0.0)
    return r_mat, r_bh, n0_bh


def _truncate_alm(alm: jax.Array, lmax_in: int, lmax_out: int) -> jax.Array:
    if lmax_in == lmax_out:
        return alm
    if lmax_out < lmax_in:
        idx = []
        pos = 0
        for m in range(lmax_in + 1):
            n_m = lmax_in - m + 1
            if m <= lmax_out:
                idx.append(np.arange(pos, pos + (lmax_out - m + 1), dtype=np.int64))
            pos += n_m
        return alm[..., np.concatenate(idx)]
    out = jnp.zeros(alm.shape[:-1] + (sht.nalm(lmax_out),), dtype=alm.dtype)
    src_idx = []
    dst_idx = []
    ps = pd = 0
    for m in range(lmax_out + 1):
        nd = lmax_out - m + 1
        if m <= lmax_in:
            ns = lmax_in - m + 1
            src_idx.append(np.arange(ps, ps + ns, dtype=np.int64))
            dst_idx.append(np.arange(pd, pd + ns, dtype=np.int64))
            ps += ns
        pd += nd
    return out.at[..., np.concatenate(dst_idx)].set(alm[..., np.concatenate(src_idx)])


def _qe_gl_shape(lmax_cmb: int, lmax_out: int) -> tuple[int, int]:
    """Gauss-Legendre grid with exact quadrature for a quadratic product of `lmax_cmb` projected to `lmax_out`."""
    l_eff = (2 * lmax_cmb + lmax_out + 1) // 2 + 1
    ntheta = max(l_eff, lmax_cmb + 1, lmax_out + 1)
    ntheta = -(-ntheta // 4) * 4
    nphi = int(ducc0.fft.good_size(max(2 * l_eff, 2 * lmax_cmb + 1, 2 * lmax_out + 1, 2 * ntheta - 1), True))
    while nphi % 2:
        nphi = int(ducc0.fft.good_size(nphi + 1, True))
    return int(ntheta), int(nphi)


def _make_qe_sht(
    grid: str,
    lmax_c: int,
    lmax_o: int,
    nside_in: int | None,
    nside_qe: int | None,
    weights: jax.Array | None,
    nt: int,
):
    if grid == "gl":
        ntheta, nphi = _qe_gl_shape(lmax_c, lmax_o)

        def _syn(a, spin):
            return sht.alm2map_gl(a, lmax=lmax_c, spin=spin, ntheta=ntheta, nphi=nphi, nthreads=nt)

        def _ana0(m):
            return sht.map2alm_gl(m, lmax_o, spin=0, nthreads=nt)

        def _ana1(d_re, d_im):
            return sht.map2alm_gl(jnp.stack([d_re, d_im], axis=0), lmax_o, spin=1, nthreads=nt)

        return _syn, _ana0, _ana1

    ns_qe = nside_in if nside_qe is None else int(nside_qe)
    if ns_qe is None:
        raise ValueError("nside_qe must be specified when grid='healpix' and input_is_alm=True")

    def _syn(a, spin):
        return sht.alm2map(a, ns_qe, lmax=lmax_c, spin=spin, nthreads=nt)

    def _ana0(m):
        return sht.map2alm(m, lmax_o, spin=0, niter=0, weights=weights, nthreads=nt)

    def _ana1(d_re, d_im):
        return sht.map2alm(
            jnp.stack([d_re, d_im], axis=0), lmax_o, spin=1, niter=0, weights=weights, nthreads=nt
        )

    return _syn, _ana0, _ana1


def _extract_t_alm(
    data: ArrayLike,
    lmax_c: int,
    rdtype,
    *,
    beam_ell: ArrayLike | None,
    input_is_alm: bool,
    niter: int,
    weights: ArrayLike | None,
    nt: int,
) -> jax.Array:
    if input_is_alm:
        t_in = data[0] if data.ndim == 2 else data
        t_alm = _truncate_alm(t_in, sht.alm_size_to_lmax(data.shape[-1]), lmax_c)
    else:
        t_map = data[0] if data.ndim == 2 else data
        t_alm = sht.map2alm(t_map, lmax_c, spin=0, niter=niter, weights=weights, nthreads=nt)
    if beam_ell is not None:
        bt = _pad_or_trim(beam_ell, lmax_c, rdtype)
        inv_bt = jnp.where(bt != 0.0, 1.0 / jnp.where(bt != 0.0, bt, 1.0), 0.0)
        t_alm = sht.almxfl(t_alm, inv_bt, lmax=lmax_c)
    return t_alm


# @sc [decision:astrophysics_and_cmb.cmb_lensing_estimator]
def reconstruct_cmb_lensing(
    cmb_maps: ArrayLike,
    cls_weight: dict[str, jax.Array | np.ndarray],
    cls_total: dict[str, jax.Array | np.ndarray],
    *,
    lmax_cmb: int | None = None,
    lmin_cmb: int = 2,
    lmax_out: int | None = None,
    estimator: str = "gmv",
    beam_ell: ArrayLike | None = None,
    beam_pol_ell: ArrayLike | None = None,
    response: ArrayLike | None = None,
    grad_map: ArrayLike | None = None,
    cls_total_grad: dict[str, jax.Array | np.ndarray] | None = None,
    beam_grad_ell: ArrayLike | None = None,
    input_is_alm: bool = False,
    return_alm: bool = False,
    nside_out: int | None = None,
    grid: str = "gl",
    nside_qe: int | None = None,
    niter: int = 3,
    weights: ArrayLike | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Reconstruct the CMB-lensing convergence with a full-sky quadratic estimator.

    Applies isotropic inverse-variance filtering `X_bar = C_tot^{-1} (X_obs / B_l)`
    (joint 2x2 `(T, E)` inverse plus `B` for `'gmv'`), forms the real-space
    spin-1 quadratic product in 3 (`'tt'`), 4 (`'pol'`), or 6 (`'gmv'`) SHTs,
    extracts the gradient mode, and divides by the analytic convergence response
    `R_L^kappa` from `qe_response_n0`.

    When `grad_map` is passed with `estimator='tt'`, computes the unsymmetrized
    two-map gradient-cleaned estimator (Madhavacheril & Hill 2018): `cmb_maps`
    supplies the non-gradient leg (filtered with `cls_total`) and `grad_map`
    supplies the gradient leg (filtered with `cls_total_grad`, which defaults to
    `cls_total`).

    Differentiable with respect to `cmb_maps` and `grad_map` (and therefore
    upstream convergence and foreground maps). When calling under `jax.grad` or
    `jax.jit` with traced inputs, pass a precomputed `response` from
    `qe_response_n0`.

    Parameters
    ----------
    cmb_maps
        Observed CMB HEALPix RING map: `(npix,)` (`T`) for `'tt'`, `(3, npix)`
        (`[T, Q, U]`) for `'gmv'` or `'pol'` (or `(2, npix)` `[Q, U]` for `'pol'`).
        When `input_is_alm=True`, pass complex `alm` (`(nalm,)`, `(3, nalm)`
        `[T, E, B]`, or `(2, nalm)` `[E, B]`).
    cls_weight, cls_total
        Fiducial weight spectra and beam-deconvolved total spectra as in `qe_response_n0`.
    lmax_cmb, lmin_cmb
        CMB multipole range entering the estimator.
    lmax_out
        Maximum reconstructed multipole `L` (default: `lmax_cmb`).
    estimator
        One of `'tt'`, `'pol'`, or `'gmv'`.
    beam_ell, beam_pol_ell
        Optional beam transfer functions deconvolved before filtering (`beam_pol_ell`
        defaults to `beam_ell`).
    response
        Optional precomputed convergence response `R_L^kappa` from `qe_response_n0`.
        Computed automatically when `None`.
    grad_map
        Optional separate temperature map (or `alm` when `input_is_alm=True`)
        supplying the gradient leg of the two-map `'tt'` estimator.
    cls_total_grad
        Optional beam-deconvolved total spectrum dict (`'tt'`) filtering `grad_map`
        (defaults to `cls_total`).
    beam_grad_ell
        Optional beam transfer function deconvolved from `grad_map` before filtering.
    input_is_alm
        Set `True` when `cmb_maps` are complex `alm`.
    return_alm
        Return complex `kappa_hat` `alm` `(nalm(lmax_out),)` instead of a HEALPix map.
    nside_out
        Output HEALPix resolution when `return_alm=False` (inferred from input map).
    grid
        Real-space grid for the quadratic product: `'gl'` (default, exact single-pass
        Gauss-Legendre quadrature) or `'healpix'` (HEALPix at `nside_qe`).
    nside_qe
        HEALPix resolution used when `grid='healpix'` (defaults to input map `nside`).
    niter, weights
        Richardson iterations and quadrature weights for input `map2alm`. When
        `grid='healpix'`, the spin-1 projection of the quadratic product is a
        single weighted adjoint pass (`niter=0`), matching `plancklens`.
    nthreads
        Number of `ducc0` threads.

    Returns
    -------
    kappa_hat
        Reconstructed convergence HEALPix RING map `(npix,)` or `alm` `(nalm,)`.
    """
    if estimator not in ("tt", "pol", "gmv"):
        raise ValueError(f"estimator must be 'tt', 'pol', or 'gmv', got {estimator!r}")
    if grid not in ("gl", "healpix"):
        raise ValueError(f"grid must be 'gl' or 'healpix', got {grid!r}")
    if (grad_map is not None or cls_total_grad is not None) and estimator != "tt":
        raise ValueError("grad_map and cls_total_grad are only supported for estimator='tt'")

    data = jnp.asarray(cmb_maps)
    rdtype = sht._real_dtype(data.dtype)
    nt = int(nthreads)

    nside_in = None if input_is_alm else sht.npix2nside(data.shape[-1])
    if lmax_cmb is None:
        lmax_c = _infer_qe_lmax_cmb(cls_weight, cls_total, estimator, None)
        if input_is_alm:
            lmax_c = min(lmax_c, sht.alm_size_to_lmax(data.shape[-1]))
        else:
            lmax_c = min(lmax_c, 3 * nside_in - 1)
    else:
        lmax_c = int(lmax_cmb)
    lmax_o = lmax_c if lmax_out is None else int(lmax_out)

    # Extract T, E, B alm up to lmax_c
    t_alm = e_alm = b_alm = None
    if input_is_alm:
        lmax_in = sht.alm_size_to_lmax(data.shape[-1])
        if estimator == "tt":
            t_in = data[0] if data.ndim == 2 else data
            t_alm = _truncate_alm(t_in, lmax_in, lmax_c)
        elif estimator == "pol":
            eb_in = data[1:] if (data.ndim == 2 and data.shape[0] == 3) else data
            e_alm = _truncate_alm(eb_in[0], lmax_in, lmax_c)
            b_alm = _truncate_alm(eb_in[1], lmax_in, lmax_c)
        else:
            if data.ndim != 2 or data.shape[0] != 3:
                raise ValueError(f"GMV estimator expects (3, nalm) [T, E, B], got {data.shape}")
            t_alm = _truncate_alm(data[0], lmax_in, lmax_c)
            e_alm = _truncate_alm(data[1], lmax_in, lmax_c)
            b_alm = _truncate_alm(data[2], lmax_in, lmax_c)
    else:
        if estimator == "tt":
            t_map = data[0] if data.ndim == 2 else data
            t_alm = sht.map2alm(t_map, lmax_c, spin=0, niter=niter, weights=weights, nthreads=nt)
        elif estimator == "pol":
            qu_map = data[1:] if (data.ndim == 2 and data.shape[0] == 3) else data
            eb_alm = sht.map2alm(qu_map, lmax_c, spin=2, niter=niter, weights=weights, nthreads=nt)
            e_alm, b_alm = eb_alm[0], eb_alm[1]
        else:
            if data.ndim != 2 or data.shape[0] != 3:
                raise ValueError(f"GMV estimator expects (3, npix) [T, Q, U], got {data.shape}")
            t_alm = sht.map2alm(data[0], lmax_c, spin=0, niter=niter, weights=weights, nthreads=nt)
            eb_alm = sht.map2alm(data[1:], lmax_c, spin=2, niter=niter, weights=weights, nthreads=nt)
            e_alm, b_alm = eb_alm[0], eb_alm[1]

    # Optional beam deconvolution
    if beam_ell is not None or beam_pol_ell is not None:
        if t_alm is not None and beam_ell is not None:
            bt = _pad_or_trim(beam_ell, lmax_c, rdtype)
            inv_bt = jnp.where(bt != 0.0, 1.0 / jnp.where(bt != 0.0, bt, 1.0), 0.0)
            t_alm = sht.almxfl(t_alm, inv_bt, lmax=lmax_c)
        bp_src = beam_ell if beam_pol_ell is None else beam_pol_ell
        if e_alm is not None and bp_src is not None:
            bp = _pad_or_trim(bp_src, lmax_c, rdtype)
            inv_bp = jnp.where(bp != 0.0, 1.0 / jnp.where(bp != 0.0, bp, 1.0), 0.0)
            e_alm = sht.almxfl(e_alm, inv_bp, lmax=lmax_c)
            b_alm = sht.almxfl(b_alm, inv_bp, lmax=lmax_c)

    # Isotropic inverse-variance filtering and Wiener-filtered legs
    fal = {k: jnp.asarray(v, dtype=rdtype) for k, v in _build_ivf_filter_np(cls_total, lmin_cmb, lmax_c, estimator).items()}
    w_tt = jnp.asarray(_get_cl_np(cls_weight, "tt", lmax_c), dtype=rdtype) if estimator in ("tt", "gmv") else None
    w_ee = jnp.asarray(_get_cl_np(cls_weight, "ee", lmax_c), dtype=rdtype) if estimator in ("pol", "gmv") else None
    w_bb = jnp.asarray(_get_cl_np(cls_weight, "bb", lmax_c), dtype=rdtype) if estimator in ("pol", "gmv") else None
    w_te = jnp.asarray(_get_cl_np(cls_weight, "te", lmax_c), dtype=rdtype) if estimator == "gmv" else None

    if estimator == "tt":
        t_bar = sht.almxfl(t_alm, fal["tt"], lmax=lmax_c)
        if grad_map is not None or cls_total_grad is not None:
            t_g_alm = (
                t_alm
                if grad_map is None
                else _extract_t_alm(
                    jnp.asarray(grad_map),
                    lmax_c,
                    rdtype,
                    beam_ell=beam_grad_ell,
                    input_is_alm=input_is_alm,
                    niter=niter,
                    weights=weights,
                    nt=nt,
                )
            )
            fal_g = (
                fal["tt"]
                if cls_total_grad is None
                else jnp.asarray(_build_ivf_filter_np(cls_total_grad, lmin_cmb, lmax_c, "tt")["tt"], dtype=rdtype)
            )
            t_wf = sht.almxfl(sht.almxfl(t_g_alm, fal_g, lmax=lmax_c), w_tt, lmax=lmax_c)
        else:
            t_wf = sht.almxfl(t_bar, w_tt, lmax=lmax_c)
    elif estimator == "pol":
        e_bar = sht.almxfl(e_alm, fal["ee"], lmax=lmax_c)
        b_bar = sht.almxfl(b_alm, fal["bb"], lmax=lmax_c)
        e_wf = sht.almxfl(e_bar, w_ee, lmax=lmax_c)
        b_wf = sht.almxfl(b_bar, w_bb, lmax=lmax_c)
    else:
        t_bar = sht.almxfl(t_alm, fal["tt"], lmax=lmax_c) + sht.almxfl(e_alm, fal["te"], lmax=lmax_c)
        e_bar = sht.almxfl(t_alm, fal["te"], lmax=lmax_c) + sht.almxfl(e_alm, fal["ee"], lmax=lmax_c)
        b_bar = sht.almxfl(b_alm, fal["bb"], lmax=lmax_c)
        t_wf = sht.almxfl(t_bar, w_tt, lmax=lmax_c) + sht.almxfl(e_bar, w_te, lmax=lmax_c)
        e_wf = sht.almxfl(t_bar, w_te, lmax=lmax_c) + sht.almxfl(e_bar, w_ee, lmax=lmax_c)
        b_wf = sht.almxfl(b_bar, w_bb, lmax=lmax_c)

    _syn, _, _ana1 = _make_qe_sht(grid, lmax_c, lmax_o, nside_in, nside_qe, weights, nt)

    ell_c = jnp.arange(lmax_c + 1, dtype=rdtype)
    d_re = d_im = None

    if estimator in ("tt", "gmv"):
        f01 = jnp.sqrt(ell_c * (ell_c + 1.0))
        t_bar_m = _syn(t_bar, 0)
        gt = _syn(jnp.stack([sht.almxfl(t_wf, f01, lmax=lmax_c), jnp.zeros_like(t_wf)], axis=0), 1)
        d_re = t_bar_m * gt[0]
        d_im = t_bar_m * gt[1]

    if estimator in ("pol", "gmv"):
        f23 = jnp.sqrt(jnp.maximum((ell_c - 2.0) * (ell_c + 3.0), 0.0))
        f21 = jnp.sqrt(jnp.maximum((ell_c + 2.0) * (ell_c - 1.0), 0.0))
        p_bar = _syn(jnp.stack([e_bar, b_bar], axis=0), 2)
        p3 = _syn(
            jnp.stack([sht.almxfl(e_wf, f23, lmax=lmax_c), sht.almxfl(b_wf, f23, lmax=lmax_c)], axis=0), 3
        )
        p1 = _syn(
            jnp.stack([sht.almxfl(e_wf, f21, lmax=lmax_c), sht.almxfl(b_wf, f21, lmax=lmax_c)], axis=0), 1
        )
        qb, ub = p_bar[0], p_bar[1]
        # -0.5 * (qb - i ub) * (p3[0] + i p3[1]) + 0.5 * (qb + i ub) * (p1[0] - i p1[1])
        half = jnp.asarray(0.5, dtype=rdtype)
        dp_re = half * (-(qb * p3[0] + ub * p3[1]) + (qb * p1[0] + ub * p1[1]))
        dp_im = half * (-(qb * p3[1] - ub * p3[0]) + (ub * p1[0] - qb * p1[1]))
        d_re = dp_re if d_re is None else (d_re + dp_re)
        d_im = dp_im if d_im is None else (d_im + dp_im)

    g_lm = _ana1(d_re, d_im)[0]
    ell_o = jnp.arange(lmax_o + 1, dtype=rdtype)
    g_phi = sht.almxfl(g_lm, jnp.sqrt(ell_o * (ell_o + 1.0)), lmax=lmax_o)

    if response is None:
        if cls_total_grad is not None:
            resp_np, _ = qe_response_n0(
                cls_weight,
                cls_total,
                lmax_cmb=lmax_c,
                lmin_cmb=lmin_cmb,
                lmax_out=lmax_o,
                estimator="tt",
                cls_total_grad=cls_total_grad,
                cls_total_cross=cls_weight,
                nthreads=nt,
            )
        else:
            resp_np, _ = qe_response_n0(
                cls_weight, cls_total, lmax_cmb=lmax_c, lmin_cmb=lmin_cmb, lmax_out=lmax_o, estimator=estimator, nthreads=nt
            )
        resp = jnp.asarray(resp_np, dtype=rdtype)
    else:
        resp = _pad_or_trim(response, lmax_o, rdtype)

    ok = (ell_o >= 2.0) & (resp != 0.0)
    inv_resp = jnp.where(ok, 1.0 / jnp.where(ok, resp, jnp.asarray(1.0, dtype=rdtype)), 0.0)
    kappa_hat_alm = sht.almxfl(g_phi, inv_resp, lmax=lmax_o)

    if return_alm:
        return kappa_hat_alm
    ns_out = nside_in if nside_out is None else int(nside_out)
    if ns_out is None:
        raise ValueError("nside_out must be specified when input_is_alm=True and return_alm=False")
    return sht.alm2map(kappa_hat_alm, ns_out, lmax=lmax_o, spin=0, nthreads=nt)


# @sc [decision:astrophysics_and_cmb.cmb_lensing_estimator]
def reconstruct_cmb_lensing_hardened(
    cmb_map: ArrayLike,
    cls_weight: dict[str, jax.Array | np.ndarray],
    cls_total: dict[str, jax.Array | np.ndarray],
    *,
    profile_ell: ArrayLike | None = None,
    lmax_cmb: int | None = None,
    lmin_cmb: int = 2,
    lmax_out: int | None = None,
    beam_ell: ArrayLike | None = None,
    response_matrix: ArrayLike | None = None,
    input_is_alm: bool = False,
    return_alm: bool = False,
    nside_out: int | None = None,
    grid: str = "gl",
    nside_qe: int | None = None,
    niter: int = 3,
    weights: ArrayLike | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Reconstruct CMB-lensing convergence with a bias-hardened TT quadratic estimator.

    Forms the unnormalized TT lensing estimator `g_phi` and the point-source
    (`profile_ell=None`, 4 SHTs total) or profile (`profile_ell`, 5 SHTs total)
    estimator `g_s = -0.5 * map2alm((u T_bar)^2)`, subtracts
    `(R[0, 1] / R[1, 1]) * g_s`, and divides by the effective hardened response
    `R[0, 0] - (R[0, 1] / R[1, 1]) * R[1, 0]` from `qe_hardened_response_n0`.

    Differentiable with respect to `cmb_map` (and `profile_ell` / `beam_ell` when
    a precomputed `response_matrix` is passed).
    """
    if grid not in ("gl", "healpix"):
        raise ValueError(f"grid must be 'gl' or 'healpix', got {grid!r}")

    data = jnp.asarray(cmb_map)
    rdtype = sht._real_dtype(data.dtype)
    nt = int(nthreads)

    nside_in = None if input_is_alm else sht.npix2nside(data.shape[-1])
    if lmax_cmb is None:
        lmax_c = _infer_qe_lmax_cmb(cls_weight, cls_total, "tt", None)
        lmax_c = min(lmax_c, sht.alm_size_to_lmax(data.shape[-1]) if input_is_alm else (3 * nside_in - 1))
    else:
        lmax_c = int(lmax_cmb)
    lmax_o = lmax_c if lmax_out is None else int(lmax_out)

    t_alm = _extract_t_alm(
        data, lmax_c, rdtype, beam_ell=beam_ell, input_is_alm=input_is_alm, niter=niter, weights=weights, nt=nt
    )
    fal = jnp.asarray(_build_ivf_filter_np(cls_total, lmin_cmb, lmax_c, "tt")["tt"], dtype=rdtype)
    w_tt = jnp.asarray(_get_cl_np(cls_weight, "tt", lmax_c), dtype=rdtype)
    t_bar = sht.almxfl(t_alm, fal, lmax=lmax_c)
    t_wf = sht.almxfl(t_bar, w_tt, lmax=lmax_c)

    _syn, _ana0, _ana1 = _make_qe_sht(grid, lmax_c, lmax_o, nside_in, nside_qe, weights, nt)
    ell_c = jnp.arange(lmax_c + 1, dtype=rdtype)
    f01 = jnp.sqrt(ell_c * (ell_c + 1.0))

    t_bar_m = _syn(t_bar, 0)
    gt = _syn(jnp.stack([sht.almxfl(t_wf, f01, lmax=lmax_c), jnp.zeros_like(t_wf)], axis=0), 1)
    g_lm = _ana1(t_bar_m * gt[0], t_bar_m * gt[1])[0]

    src_m = t_bar_m if profile_ell is None else _syn(sht.almxfl(t_bar, _pad_or_trim(profile_ell, lmax_c, rdtype), lmax=lmax_c), 0)
    g_s = jnp.asarray(-0.5, dtype=rdtype) * _ana0(src_m * src_m)

    ell_o = jnp.arange(lmax_o + 1, dtype=rdtype)
    g_phi = sht.almxfl(g_lm, jnp.sqrt(ell_o * (ell_o + 1.0)), lmax=lmax_o)

    if response_matrix is None:
        r_mat_np, _, _ = qe_hardened_response_n0(
            cls_weight,
            cls_total,
            profile_ell=profile_ell,
            lmax_cmb=lmax_c,
            lmin_cmb=lmin_cmb,
            lmax_out=lmax_o,
            nthreads=nt,
        )
        r_mat = jnp.asarray(r_mat_np, dtype=rdtype)
    else:
        r_mat = jnp.asarray(response_matrix, dtype=rdtype)[..., : lmax_o + 1]

    r_kk, r_ks, r_sk, r_ss = r_mat[0, 0], r_mat[0, 1], r_mat[1, 0], r_mat[1, 1]
    one = jnp.asarray(1.0, dtype=rdtype)
    ok_s = r_ss != 0.0
    alpha = jnp.where(ok_s, r_ks / jnp.where(ok_s, r_ss, one), 0.0)
    r_bh = r_kk - alpha * r_sk
    ok_bh = (ell_o >= 2.0) & (r_bh != 0.0)
    inv_r_bh = jnp.where(ok_bh, 1.0 / jnp.where(ok_bh, r_bh, one), 0.0)

    kappa_hat_alm = sht.almxfl(g_phi - sht.almxfl(g_s, alpha, lmax=lmax_o), inv_r_bh, lmax=lmax_o)
    if return_alm:
        return kappa_hat_alm
    ns_out = nside_in if nside_out is None else int(nside_out)
    if ns_out is None:
        raise ValueError("nside_out must be specified when input_is_alm=True and return_alm=False")
    return sht.alm2map(kappa_hat_alm, ns_out, lmax=lmax_o, spin=0, nthreads=nt)
