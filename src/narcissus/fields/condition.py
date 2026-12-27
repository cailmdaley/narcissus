"""Constrained Gaussian (Hoffman-Ribak) and gradient-based lognormal realizations.

Provides two conditioning layers built on `narcissus.fields.sht`, `narcissus.fields.lognormal`,
and `narcissus.fields.lensing`, all as pure functions with explicit white-noise latents
and no internal RNG:

1. `condition_hr` (+ `condition_hr_operators`, `min_norm_cross_cov`): exact
   per-ell harmonic-space Hoffman-Ribak conditioning of correlated Gaussian
   shell alms given either
   - noisy observed alms of a linear combination `d_lm = W_l a_lm + n_lm`, or
   - an external observed field with explicit target cross-covariance `cross_cov`
     and total auto-covariance `obs_cov` (with optional realizability cap
     `f_cond_cap`), plus `min_norm_cross_cov` for observable-space minimum-norm
     Stein's-lemma conditioning.

2. `condition_hr_masked_resid`: 1-step pixel-masked residual Hoffman-Ribak
   conditioning on masked HEALPix maps with homogeneous noise. Masks the
   pixel-space residual `mask * (obs_map - d_sim_map)` before applying the
   harmonic Wiener gain `K_l`, preserving unconstrained prior variance outside
   the mask at ~30x lower cost than iterative masked RTO.

3. `solve_map_latents` / `masked_convergence_neg_log_posterior`: gradient-based
   MAP and Perturbed-Data MAP (Randomize-then-Optimize, RTO) conditioning of
   the Gaussian or lognormal + Born convergence forward model on masked, noisy
   pixel-space convergence maps via `jax.value_and_grad` and L-BFGS-B.
   Exact posterior sampling on inhomogeneous-noise or complex masks uses
   `model="gaussian"` (followed by `lognormal.gaussian_alms_to_lognormal_shells`
   for `G-RTO->LN`); pure `LN-MAP` and uncorrected `LN-RTO` are biased and must
   not be used as posterior samples (feed `masked_convergence_neg_log_posterior`
   into an external HMC/NUTS sampler for exact non-Gaussian posterior draws).
"""

from __future__ import annotations

import math
from functools import lru_cache, partial
import time
from typing import NamedTuple
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import lognormal, sht


class ConditionOperators(NamedTuple):
    """Per-ell Hoffman-Ribak conditioning operators and realizability diagnostics."""

    gain: jax.Array            # (S, M, nl) Wiener gain K_l = C_ad S_obs^{-1}
    cond_cov: jax.Array | None # (S, S, nl) conditional covariance C - K C_ad^T (None if skipped)
    projection: jax.Array      # (S, M, nl) projection H_l = C^{-1} C_ad (= W^T for linear model)
    residual_cov: jax.Array    # (M, M, nl) residual covariance R_l = S_obs - H^T C_ad (= N for linear)
    scale: jax.Array           # (nl,) per-ell cross-covariance shrink factor s_l in (0, 1]
    f_pre: jax.Array           # (nl,) pre-cap realizability fraction lambda_max(S^{-1/2} F S^{-1/2})
    f_cond: jax.Array          # (nl,) post-cap realizability fraction s_l^2 * f_pre


@lru_cache(maxsize=64)
def _alm_transfer_indices(lmax_src: int, lmax_dst: int, lmin: int, lmax_cond: int) -> tuple[np.ndarray, np.ndarray]:
    """Return index pairs mapping `(ell, m)` with `lmin <= ell <= lmax_cond` between two triangular alm packings."""
    src_list = []
    dst_list = []
    for m in range(lmax_cond + 1):
        ell_lo = max(m, lmin)
        if ell_lo > lmax_cond:
            continue
        ells = np.arange(ell_lo, lmax_cond + 1, dtype=np.int64)
        src_base = m * (2 * lmax_src + 1 - m) // 2
        dst_base = m * (2 * lmax_dst + 1 - m) // 2
        src_list.append(src_base + ells)
        dst_list.append(dst_base + ells)
    if not src_list:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(src_list), np.concatenate(dst_list)


def _embed_alm(alm: jax.Array, lmax_src: int, lmax_dst: int, lmin: int, lmax_cond: int) -> jax.Array:
    """Copy modes `lmin <= ell <= lmax_cond` from `lmax_src` packing into zero-initialized `lmax_dst` packing."""
    src_idx, dst_idx = _alm_transfer_indices(lmax_src, lmax_dst, lmin, lmax_cond)
    out = jnp.zeros(alm.shape[:-1] + (sht.nalm(lmax_dst),), dtype=alm.dtype)
    if src_idx.size == 0:
        return out
    return out.at[..., jnp.asarray(dst_idx)].set(alm[..., jnp.asarray(src_idx)])


def _safe_solve_spd(a: jax.Array, b: jax.Array) -> jax.Array:
    """Solve `a @ x = b` batched over leading axis, zeroing rows/cols where `diag(a) <= 0`."""
    # a: (nl, n, n), b: (nl, n, k)
    n = a.shape[-1]
    diag = jnp.diagonal(a, axis1=-2, axis2=-1)  # (nl, n)
    active = diag > 0.0
    active_2d = active[:, :, None] & active[:, None, :]
    eye = jnp.eye(n, dtype=a.dtype)[None, :, :]
    a_safe = jnp.where(active_2d, a, 0.0) + jnp.where(active[:, :, None], 0.0, eye)
    b_safe = jnp.where(active[:, :, None], b, 0.0)
    x = jnp.linalg.solve(a_safe, b_safe)
    return jnp.where(active[:, :, None], x, 0.0)


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _safe_pinv_spd(a: jax.Array, b: jax.Array, rtol: float = 1e-12) -> jax.Array:
    """Pseudoinverse solve `a^+ b` for batched symmetric PSD matrices `(nl, n, n)`."""
    a_sym = 0.5 * (a + jnp.swapaxes(a, -1, -2))
    eigvals, eigvecs = jnp.linalg.eigh(a_sym)  # ascending eigenvalues
    max_eig = jnp.maximum(eigvals[:, -1:], 0.0)
    tol = max_eig * jnp.asarray(rtol, dtype=a.dtype)
    keep = eigvals > tol
    inv_eig = jnp.where(keep, 1.0 / jnp.where(keep, eigvals, 1.0), 0.0)
    vt_b = jnp.einsum("lji,ljk->lik", eigvecs, b)
    return jnp.einsum("lij,lj,ljk->lik", eigvecs, inv_eig, vt_b)


@_safe_pinv_spd.defjvp
def _safe_pinv_spd_jvp(rtol: float, primals, tangents):
    """Exact constant-rank Moore-Penrose JVP avoiding `eigh` eigenvector NaNs on repeated/zero eigenvalues."""
    a, b = primals
    da, db = tangents
    a_sym = 0.5 * (a + jnp.swapaxes(a, -1, -2))
    da_sym = 0.5 * (da + jnp.swapaxes(da, -1, -2))
    eigvals, eigvecs = jnp.linalg.eigh(a_sym)
    max_eig = jnp.maximum(eigvals[:, -1:], 0.0)
    tol = max_eig * jnp.asarray(rtol, dtype=a.dtype)
    keep = eigvals > tol
    inv_eig = jnp.where(keep, 1.0 / jnp.where(keep, eigvals, 1.0), 0.0)
    keep_f = keep.astype(a.dtype)

    def apply_pinv(v):
        vt_v = jnp.einsum("lji,ljk->lik", eigvecs, v)
        return jnp.einsum("lij,lj,ljk->lik", eigvecs, inv_eig, vt_v)

    def apply_proj(v):
        vt_v = jnp.einsum("lji,ljk->lik", eigvecs, v)
        return jnp.einsum("lij,lj,ljk->lik", eigvecs, keep_f, vt_v)

    x = apply_pinv(b)
    y = apply_pinv(x)
    r = b - apply_proj(b)
    da_x = jnp.einsum("lij,ljk->lik", da_sym, x)
    da_r = jnp.einsum("lij,ljk->lik", da_sym, r)
    da_y = jnp.einsum("lij,ljk->lik", da_sym, y)
    dx = apply_pinv(db - da_x) + apply_pinv(apply_pinv(da_r)) + (da_y - apply_proj(da_y))
    return x, dx


def _safe_cholesky_batch(a: jax.Array) -> jax.Array:
    """Lower-triangular Cholesky of `(nl, n, n)` SPD matrices, zeroing inactive zero-diagonal axes."""
    n = a.shape[-1]
    diag = jnp.diagonal(a, axis1=-2, axis2=-1)
    active = diag > 0.0
    active_2d = active[:, :, None] & active[:, None, :]
    eye = jnp.eye(n, dtype=a.dtype)[None, :, :]
    a_safe = jnp.where(active_2d, a, 0.0) + jnp.where(active[:, :, None], 0.0, eye)
    chol = lognormal._batched_cholesky(a_safe)
    return jnp.where(active[:, :, None], chol, 0.0)


def _canonicalize_weights(obs_weights: jax.Array, n_shells: int, nl: int, dtype) -> jax.Array:
    """Normalize `obs_weights` to shape `(nl, M, S)`."""
    w = jnp.asarray(obs_weights, dtype=dtype)
    if w.ndim == 1:
        w = w[None, :]
    if w.ndim == 2:
        if w.shape[1] != n_shells:
            raise ValueError(f"Expected obs_weights trailing dim {n_shells}, got {w.shape}")
        return jnp.broadcast_to(w[None, :, :], (nl, w.shape[0], n_shells))
    if w.ndim == 3:
        if w.shape[1] != n_shells or w.shape[2] < nl:
            raise ValueError(
                f"Expected obs_weights shape (M, {n_shells}, >={nl}), got {w.shape}"
            )
        return jnp.moveaxis(w[:, :, :nl], -1, 0)
    raise ValueError(f"obs_weights must have 1, 2, or 3 dims, got {w.ndim}")


def _canonicalize_obs_cov(cov: jax.Array, n_obs: int, nl: int, dtype) -> jax.Array:
    """Normalize diagonal `(nl,)`, `(M, nl)` or full `(M, M, nl)` covariance to `(nl, M, M)`."""
    c = jnp.asarray(cov, dtype=dtype)
    if c.ndim == 1:
        if n_obs != 1:
            raise ValueError(f"1D covariance requires M=1 observable, got M={n_obs}")
        return c[:nl, None, None]
    if c.ndim == 2:
        if c.shape[0] != n_obs or c.shape[1] < nl:
            raise ValueError(f"Expected diagonal cov shape ({n_obs}, >={nl}), got {c.shape}")
        diag = jnp.moveaxis(c[:, :nl], -1, 0)  # (nl, M)
        return jnp.einsum("lm,mn->lmn", diag, jnp.eye(n_obs, dtype=dtype))
    if c.ndim == 3:
        if c.shape[0] != n_obs or c.shape[1] != n_obs or c.shape[2] < nl:
            raise ValueError(f"Expected full cov shape ({n_obs}, {n_obs}, >={nl}), got {c.shape}")
        return jnp.moveaxis(c[:, :, :nl], -1, 0)
    raise ValueError(f"Covariance array must have 1, 2, or 3 dims, got {c.ndim}")


def _mask_gls_ncorr(gls: jax.Array, ncorr: int | None) -> jax.Array:
    """Zero shell pairs beyond `ncorr` to match the banded Gaussian covariance of `iternorm`."""
    if ncorr is None:
        return gls
    n_shells = gls.shape[0]
    idx = jnp.arange(n_shells)
    band = jnp.abs(idx[:, None] - idx[None, :]) <= int(ncorr)
    return jnp.where(band[:, :, None], gls, 0.0)


def min_norm_cross_cov(
    gls: jax.Array,
    obs_weights: jax.Array,
    target_cross: jax.Array,
    *,
    ncorr: int | None = None,
    eigenvalue_rtol: float | None = None,
    return_projection: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Compute minimum-norm field cross-covariance reproducing observable cross-spectra.

    Given Gaussian shell covariance `C_l` (`gls`), observable projection matrix
    `A` (`obs_weights`, shape `(K, S)` or `(K, S, nl)`), and desired observable
    cross-spectra `t_l` (`target_cross`, shape `(K, nl)` or `(K, M, nl)`), returns
    `C_ad = C_l A^T (A C_l A^T)^{-1} t_l` with shape `(S, M, nl)` (or `(S, nl)`
    when `target_cross` is 2D).

    When `eigenvalue_rtol` is set (e.g. `1e-12`), solves `(A C_l A^T)^+ t_l`
    via symmetric eigendecomposition discarding modes with `eig <= rtol * eig_max`,
    supporting rank-deficient observable projections cleanly.

    When `return_projection=True`, returns `(cross_cov, projection)` where
    `projection = A^T (A C_l A^T)^+ t_l = C_l^{-1} C_ad` has the same shape as
    `cross_cov`. Passing `projection` into `condition_hr_operators` / `condition_hr`
    avoids inverting the `(S, S)` shell covariance `C_l`.

    Used for Stein's-lemma conditioning of lognormal shells on external Gaussian
    fields (such as CMB lensing kappa_in) without inflating degenerate field modes.
    """
    gls = jnp.asarray(gls)
    n_shells, _, nl = gls.shape
    dtype = gls.dtype
    c_l = jnp.moveaxis(_mask_gls_ncorr(gls, ncorr), -1, 0)  # (nl, S, S)
    a_l = _canonicalize_weights(obs_weights, n_shells, nl, dtype)  # (nl, K, S)

    t = jnp.asarray(target_cross, dtype=dtype)
    squeeze_m = t.ndim == 2
    if squeeze_m:
        t = t[:, None, :]  # (K, 1, nl)
    t_l = jnp.moveaxis(t[:, :, :nl], -1, 0)  # (nl, K, M)

    ca_t = jnp.einsum("lsr,lkr->lsk", c_l, a_l)  # (nl, S, K)
    m_mat = jnp.einsum("lks,lsj->lkj", a_l, ca_t)  # (nl, K, K)
    if eigenvalue_rtol is None:
        alpha = _safe_solve_spd(m_mat, t_l)  # (nl, K, M)
    else:
        alpha = _safe_pinv_spd(m_mat, t_l, rtol=float(eigenvalue_rtol))
    c_ad_l = jnp.einsum("lsk,lkm->lsm", ca_t, alpha)  # (nl, S, M)
    c_ad = jnp.moveaxis(c_ad_l, 0, -1)  # (S, M, nl)
    c_ad_out = c_ad[:, 0, :] if squeeze_m else c_ad
    if not return_projection:
        return c_ad_out
    h_l = jnp.einsum("lks,lkm->lsm", a_l, alpha)  # (nl, S, M)
    h = jnp.moveaxis(h_l, 0, -1)  # (S, M, nl)
    h_out = h[:, 0, :] if squeeze_m else h
    return c_ad_out, h_out


def condition_hr_operators(
    gls: jax.Array,
    *,
    obs_weights: jax.Array | None = None,
    noise_cov: jax.Array | None = None,
    cross_cov: jax.Array | None = None,
    obs_cov: jax.Array | None = None,
    projection: jax.Array | None = None,
    f_cond_cap: float | None = None,
    lmin: int = 0,
    lmax_cond: int | None = None,
    ncorr: int | None = None,
    return_cond_cov: bool = True,
) -> ConditionOperators:
    """Compute per-ell Hoffman-Ribak gain, conditional covariance, and realizability audit.

    Specify either:
    - Linear observation model `d = W a + n`: pass `obs_weights` (and optional `noise_cov`).
    - External cross-covariance model: pass `cross_cov` (`C_ad`) and `obs_cov` (`S_obs`),
      optionally with analytic `projection` (`H_l = C^{-1} C_ad`, e.g. from
      `min_norm_cross_cov(..., return_projection=True)`) to avoid inverting `C_l`,
      and optional `f_cond_cap` (e.g. `0.98`) to enforce positive-semidefinite residual
      covariance `S_obs - C_ad^T C^{-1} C_ad`.
    """
    gls = jnp.asarray(gls)
    n_shells, _, nl = gls.shape
    dtype = gls.dtype
    lmax = nl - 1
    if lmax_cond is None:
        lmax_cond = lmax
    ell_idx = jnp.arange(nl)
    ell_active = (ell_idx >= int(lmin)) & (ell_idx <= int(lmax_cond))

    linear_mode = obs_weights is not None
    external_mode = cross_cov is not None or obs_cov is not None
    if linear_mode == external_mode:
        raise ValueError("Specify either `obs_weights` (+ optional `noise_cov`) or both `cross_cov` and `obs_cov`.")
    if linear_mode and projection is not None:
        raise ValueError("`projection` is only valid in external (`cross_cov`, `obs_cov`) mode.")

    need_c_l = linear_mode or (projection is None) or return_cond_cov
    c_l = jnp.moveaxis(_mask_gls_ncorr(gls, ncorr), -1, 0) if need_c_l else None  # (nl, S, S)

    if linear_mode:
        w_l = _canonicalize_weights(obs_weights, n_shells, nl, dtype)  # (nl, M, S)
        n_obs = w_l.shape[1]
        h_l = jnp.swapaxes(w_l, -1, -2)  # (nl, S, M)
        c_ad_l = jnp.einsum("lsr,lmr->lsm", c_l, w_l)  # (nl, S, M)
        f_mat = jnp.einsum("lms,lsn->lmn", w_l, c_ad_l)  # (nl, M, M) = W C W^T
        if noise_cov is None:
            n_l = jnp.zeros((nl, n_obs, n_obs), dtype=dtype)
        else:
            n_l = _canonicalize_obs_cov(noise_cov, n_obs, nl, dtype)
        s_obs_l = f_mat + n_l
    else:
        if cross_cov is None or obs_cov is None:
            raise ValueError("External mode requires both `cross_cov` and `obs_cov`.")
        cc = jnp.asarray(cross_cov, dtype=dtype)
        if cc.ndim == 2:
            cc = cc[:, None, :]  # (S, 1, nl)
        n_obs = cc.shape[1]
        c_ad_l = jnp.moveaxis(cc[:, :, :nl], -1, 0)  # (nl, S, M)
        s_obs_l = _canonicalize_obs_cov(obs_cov, n_obs, nl, dtype)  # (nl, M, M)
        if projection is not None:
            pr = jnp.asarray(projection, dtype=dtype)
            if pr.ndim == 2:
                pr = pr[:, None, :]
            if pr.shape[0] != n_shells or pr.shape[1] != n_obs or pr.shape[2] < nl:
                raise ValueError(
                    f"Expected projection shape ({n_shells}, {n_obs}, >={nl}), got {pr.shape}"
                )
            h_l = jnp.moveaxis(pr[:, :, :nl], -1, 0)  # (nl, S, M)
        else:
            h_l = _safe_solve_spd(c_l, c_ad_l)  # (nl, S, M) = C^{-1} C_ad
        f_mat = jnp.einsum("lsm,lsn->lmn", h_l, c_ad_l)  # (nl, M, M) = C_ad^T C^{-1} C_ad

    # Zero out inactive multipoles (outside [lmin, lmax_cond])
    c_ad_l = jnp.where(ell_active[:, None, None], c_ad_l, 0.0)
    h_l = jnp.where(ell_active[:, None, None], h_l, 0.0)
    f_mat = jnp.where(ell_active[:, None, None], f_mat, 0.0)

    # Realizability fraction f_pre(ell) = lambda_max(S_obs^{-1/2} F S_obs^{-1/2})
    if n_obs == 1:
        s0 = s_obs_l[:, 0, 0]
        f0 = f_mat[:, 0, 0]
        s_pos = (s0 > 0.0) & ell_active
        f_pre = jnp.where(s_pos, f0 / jnp.where(s_pos, s0, 1.0), 0.0)
    else:
        chol_s = _safe_cholesky_batch(s_obs_l)  # (nl, M, M)
        s_diag_pos = jnp.diagonal(s_obs_l, axis1=-2, axis2=-1) > 0.0
        eye_m = jnp.eye(n_obs, dtype=dtype)[None, :, :]
        chol_safe = jnp.where(s_diag_pos[:, :, None], chol_s, 0.0) + jnp.where(
            s_diag_pos[:, :, None], 0.0, eye_m
        )
        # Solve L_S X = F, then B = (L_S^{-1} F) L_S^{-T}
        y = jax.lax.linalg.triangular_solve(chol_safe, f_mat, left_side=True, lower=True)
        b_mat = jax.lax.linalg.triangular_solve(
            chol_safe, y, left_side=False, lower=True, transpose_a=True
        )
        b_mat = 0.5 * (b_mat + jnp.swapaxes(b_mat, -1, -2))
        b_mat = jnp.where(s_diag_pos[:, :, None] & s_diag_pos[:, None, :] & ell_active[:, None, None], b_mat, 0.0)
        f_pre = jnp.linalg.eigvalsh(b_mat)[:, -1]

    if f_cond_cap is not None:
        cap = jnp.asarray(f_cond_cap, dtype=dtype)
        over = f_pre > cap
        scale = jnp.where(over, jnp.sqrt(cap / jnp.where(over, f_pre, 1.0)), 1.0)
    else:
        scale = jnp.ones((nl,), dtype=dtype)

    c_ad_l = c_ad_l * scale[:, None, None]
    h_l = h_l * scale[:, None, None]
    f_mat_scaled = f_mat * (scale * scale)[:, None, None]
    f_cond = f_pre * (scale * scale)

    if linear_mode and f_cond_cap is None:
        r_l = jnp.where(ell_active[:, None, None], n_l, 0.0)
    else:
        r_l = jnp.where(ell_active[:, None, None], s_obs_l - f_mat_scaled, 0.0)
        r_l = 0.5 * (r_l + jnp.swapaxes(r_l, -1, -2))

    # Wiener gain K_l = C_ad S_obs^{-1} = (S_obs^{-1} C_ad^T)^T
    s_inv_cad_t = _safe_solve_spd(s_obs_l, jnp.swapaxes(c_ad_l, -1, -2))  # (nl, M, S)
    gain_l = jnp.swapaxes(s_inv_cad_t, -1, -2)  # (nl, S, M)
    gain_l = jnp.where(ell_active[:, None, None], gain_l, 0.0)

    # Conditional covariance C_cond = C - K C_ad^T (optional; skipped inside condition_hr to save RAM)
    if return_cond_cov:
        cond_cov_l = c_l - jnp.einsum("lsm,lrm->lsr", gain_l, c_ad_l)
        cond_cov_l = 0.5 * (cond_cov_l + jnp.swapaxes(cond_cov_l, -1, -2))
        cond_cov_out = jnp.moveaxis(cond_cov_l, 0, -1)
    else:
        cond_cov_out = None

    return ConditionOperators(
        gain=jnp.moveaxis(gain_l, 0, -1),
        cond_cov=cond_cov_out,
        projection=jnp.moveaxis(h_l, 0, -1),
        residual_cov=jnp.moveaxis(r_l, 0, -1),
        scale=scale,
        f_pre=f_pre,
        f_cond=f_cond,
    )


def _project_sim_alms(a_sim: jax.Array, projection: jax.Array, ell_j: jax.Array) -> jax.Array:
    """Compute `d_sim = H_l^T a_sim` of shape `(M, nalm)` via a memory-safe shell scan."""
    n_obs = projection.shape[1]

    def _proj_step(d_acc, inputs):
        a_s, h_s = inputs  # a_s: (nalm,), h_s: (M, nl)
        return d_acc + a_s[None, :] * h_s[:, ell_j], None

    d_sim, _ = jax.lax.scan(
        _proj_step,
        jnp.zeros((n_obs, a_sim.shape[-1]), dtype=a_sim.dtype),
        (a_sim, projection),
    )
    return d_sim


def _draw_harmonic_residual(
    residual_cov: jax.Array,
    noise_latents: jax.Array,
    lmax: int,
    lmin: int,
    lmax_cond: int,
    ell_j: jax.Array,
    out_dtype,
) -> jax.Array:
    """Draw correlated harmonic residual `L_{R,l} u_noise` of shape `(M, nalm)`."""
    n_obs = residual_cov.shape[0]
    nl_arr = jnp.asarray(noise_latents)
    if nl_arr.ndim == 1:
        nl_arr = nl_arr[None, :]
    lmax_nl = math.isqrt(nl_arr.shape[-1]) - 1
    if (lmax_nl + 1) ** 2 != nl_arr.shape[-1]:
        raise ValueError(f"Invalid noise_latents length {nl_arr.shape[-1]}; expected (lmax+1)^2")
    u_noise = sht.real_to_complex_alm(nl_arr, lmax_nl).astype(out_dtype)  # (M, nalm_nl)
    if lmax_nl != lmax:
        u_noise = _embed_alm(u_noise, lmax_nl, lmax, int(lmin), int(lmax_cond))
    rdtype = sht._real_dtype(out_dtype)
    r_l = jnp.moveaxis(residual_cov, -1, 0)  # (nl, M, M)
    if n_obs == 1:
        r0 = r_l[:, 0, 0]
        r_pos = r0 > 0.0
        lr = jnp.where(r_pos, jnp.sqrt(jnp.where(r_pos, r0, 1.0)), 0.0).astype(rdtype)  # (nl,)
        return u_noise * lr[ell_j][None, :]
    chol_r = _safe_cholesky_batch(r_l).astype(rdtype)  # (nl, M, M)
    return jnp.einsum("pmk,kp->mp", chol_r[ell_j], u_noise)


def _apply_hr_gain(
    a_sim: jax.Array, gain: jax.Array, delta_d: jax.Array, ell_j: jax.Array
) -> jax.Array:
    """Compute `a_cond = a_sim + K_l delta_d` of shape `(S, nalm)` via a memory-safe shell scan."""
    def _corr_step(_, inputs):
        a_s, k_s = inputs  # a_s: (nalm,), k_s: (M, nl)
        return None, a_s + jnp.sum(delta_d * k_s[:, ell_j], axis=0)

    _, a_cond = jax.lax.scan(_corr_step, None, (a_sim, gain))
    return a_cond


def condition_hr(
    gls: jax.Array,
    obs_alm: jax.Array,
    latents: jax.Array,
    *,
    obs_weights: jax.Array | None = None,
    noise_cov: jax.Array | None = None,
    cross_cov: jax.Array | None = None,
    obs_cov: jax.Array | None = None,
    projection: jax.Array | None = None,
    noise_latents: jax.Array | None = None,
    f_cond_cap: float | None = None,
    lmin: int = 0,
    lmax: int | None = None,
    lmax_cond: int | None = None,
    ncorr: int | None = None,
) -> jax.Array:
    """Generate Hoffman-Ribak constrained Gaussian shell alms from explicit white-noise latents.

    Pure JAX function, differentiable with respect to `gls`, `obs_alm`, `latents`,
    `noise_latents`, `obs_weights`/`cross_cov`, and `noise_cov`/`obs_cov`.

    Computes:
        a_sim  = correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
        d_sim  = H_l^T a_sim + L_{R,l} u_noise
        a_cond = a_sim + K_l (d_obs - d_sim)

    Parameters
    ----------
    gls
        Symmetric `(S, S, nl)` Gaussian shell power spectra.
    obs_alm
        Observed complex spherical harmonic coefficients of shape `(M, nalm_obs)`
        or `(nalm_obs,)` for a single observable.
    latents
        Independent standard-normal real harmonic latents of shape `(S, n_real)`,
        where `n_real = 2 * sht.nalm(lmax) - lmax - 1`.
    obs_weights
        Linear observation weights of shape `(M, S)`, `(S,)`, or `(M, S, nl)`
        for the model `d = W a + n`. Mutually exclusive with `(cross_cov, obs_cov)`.
    noise_cov
        Noise covariance for the linear model: `None` (noiseless), `(nl,)`,
        `(M, nl)` (diagonal), or `(M, M, nl)` (full per-ell matrix).
    cross_cov
        Explicit shell-to-observable cross-covariance `C_ad` of shape `(S, M, nl)`
        or `(S, nl)` for external-field conditioning.
    obs_cov
        Total observable auto-covariance `S_obs` of shape `(nl,)`, `(M, nl)`, or
        `(M, M, nl)` for external-field conditioning.
    noise_latents
        Independent standard-normal real harmonic latents of shape `(M, n_real)`
        (or `(n_real,)` for `M=1`) used to draw the simulated residual `L_R u`.
        Required whenever the residual covariance `R_l` is non-zero; omitted or
        `None` only for noiseless linear observations (`noise_cov is None`).
    f_cond_cap
        Optional realizability ceiling (e.g. `0.98`) scaling `C_ad` by
        `sqrt(f_cond_cap / f_pre)` at multipoles where `f_pre > f_cond_cap`.
    lmin, lmax, lmax_cond
        Conditioning multipole range `[lmin, lmax_cond]` and output `lmax`.
        `lmax` defaults to `gls.shape[-1] - 1`; `lmax_cond` defaults to
        `min(lmax, lmax_obs)`.
    ncorr
        Optional maximum shell lag passed to `lognormal.correlate_latents`.

    Returns
    -------
    constrained_alms
        Complex HEALPix shell alms of shape `(S, sht.nalm(lmax))`.
    """
    gls = jnp.asarray(gls)
    if lmax is None:
        lmax = gls.shape[-1] - 1
    gls_use = gls[:, :, : lmax + 1]

    obs = jnp.asarray(obs_alm)
    if obs.ndim == 1:
        obs = obs[None, :]
    lmax_obs = sht.alm_size_to_lmax(obs.shape[-1])
    if lmax_cond is None:
        lmax_cond = min(lmax, lmax_obs)
    else:
        lmax_cond = min(int(lmax_cond), lmax, lmax_obs)

    ops = condition_hr_operators(
        gls_use,
        obs_weights=obs_weights,
        noise_cov=noise_cov,
        cross_cov=cross_cov,
        obs_cov=obs_cov,
        projection=projection,
        f_cond_cap=f_cond_cap,
        lmin=lmin,
        lmax_cond=lmax_cond,
        ncorr=ncorr,
        return_cond_cov=False,
    )

    a_sim = lognormal.correlate_latents(gls_use, latents, lmax=lmax, ncorr=ncorr)  # (S, nalm)
    ell, _ = sht.alm_ell_m(lmax)
    ell_j = jnp.asarray(ell)

    # Embed observed alms on [lmin, lmax_cond] into target lmax packing
    d_obs = _embed_alm(obs, lmax_obs, lmax, int(lmin), int(lmax_cond)).astype(a_sim.dtype)
    d_sim = _project_sim_alms(a_sim, ops.projection, ell_j)

    has_residual = (obs_weights is None) or (noise_cov is not None) or (f_cond_cap is not None)
    if has_residual:
        if noise_latents is None:
            raise ValueError(
                "`noise_latents` must be provided when residual/noise covariance is non-zero."
            )
        d_sim = d_sim + _draw_harmonic_residual(
            ops.residual_cov, noise_latents, lmax, int(lmin), int(lmax_cond), ell_j, a_sim.dtype
        )

    return _apply_hr_gain(a_sim, ops.gain, d_obs - d_sim, ell_j)


def condition_hr_masked_resid(
    gls: jax.Array,
    obs_map: jax.Array,
    mask: jax.Array,
    latents: jax.Array,
    *,
    obs_weights: jax.Array | None = None,
    noise_cov: jax.Array | None = None,
    cross_cov: jax.Array | None = None,
    obs_cov: jax.Array | None = None,
    projection: jax.Array | None = None,
    noise_latents: jax.Array | None = None,
    pix_noise_std: jax.Array | None = None,
    sigma_pix: float | jax.Array | None = None,
    f_cond_cap: float | None = None,
    lmin: int = 0,
    lmax: int | None = None,
    lmax_cond: int | None = None,
    ncorr: int | None = None,
    niter: int = 3,
    weights: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """One-step pixel-masked residual Hoffman-Ribak (`HR-masked-resid`) conditioning.

    Fixes naive masked HR's outside-mask zero-pull by masking the pixel-space
    residual before applying the harmonic Wiener gain:

        a_sim     = correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
        d_sim_map = alm2map(H_l^T a_sim [+ L_{R,l} u_noise]) [+ sigma_pix * pix_noise_std]
        resid_alm = map2alm(mask * (obs_map - d_sim_map))
        a_cond    = a_sim + K_l resid_alm

    Preserves unconstrained prior variance and skewness outside the mask and
    agrees within ~1% with exact masked Gaussian RTO (`G-RTO->LN`) on
    homogeneous-noise masks at ~30x lower cost. For spatially inhomogeneous
    noise or complex disconnected masks where no scalar harmonic `N_l` exists,
    use `solve_map_latents(..., model="gaussian")` instead.

    Pure JAX function, differentiable with respect to `gls`, `obs_map`, `mask`,
    `latents`, `obs_weights`/`cross_cov`, `noise_cov`/`obs_cov`/`sigma_pix`,
    and `pix_noise_std`/`noise_latents`.

    Parameters
    ----------
    gls
        Symmetric `(S, S, nl)` Gaussian shell power spectra.
    obs_map
        Observed HEALPix RING map of shape `(npix,)` or `(M, npix)`.
    mask
        HEALPix RING mask (0 outside footprint, 1 inside, or apodized) of shape
        `(npix,)` or `(M, npix)`.
    latents
        Independent standard-normal real harmonic latents of shape `(S, n_real)`.
    obs_weights, noise_cov, cross_cov, obs_cov, projection, f_cond_cap
        Observation model arguments forwarded to `condition_hr_operators`.
        In linear mode (`obs_weights` set), if `noise_cov is None` and scalar
        or `(M,)` `sigma_pix` is given, `noise_cov` defaults to the homogeneous
        white-noise spectrum `(4 * pi / npix) * sigma_pix^2`.
    pix_noise_std, sigma_pix
        Pixel-space standard-normal noise draw `(npix,)` / `(M, npix)` and pixel
        noise RMS `sigma_pix` for simulated pixel noise `sigma_pix * pix_noise_std`.
        Mutually exclusive with `noise_latents`.
    noise_latents
        Harmonic-space standard-normal latents `(M, n_real)` / `(n_real,)` for
        colored or external-field residual covariance `R_l`. Mutually exclusive
        with `pix_noise_std`.
    lmin, lmax, lmax_cond, ncorr
        Conditioning multipole range, output `lmax`, and shell-lag truncation.
    niter, weights, nthreads
        `sht.map2alm` Richardson iteration count, quadrature weights, and threads.

    Returns
    -------
    constrained_alms
        Complex HEALPix shell alms of shape `(S, sht.nalm(lmax))`.
    """
    gls = jnp.asarray(gls)
    if lmax is None:
        lmax = gls.shape[-1] - 1
    else:
        lmax = int(lmax)
    gls_use = gls[:, :, : lmax + 1]
    lmax_cond_eff = lmax if lmax_cond is None else min(int(lmax_cond), lmax)

    obs = jnp.asarray(obs_map)
    if obs.ndim == 1:
        obs = obs[None, :]
    n_obs, npix = obs.shape
    nside = sht.npix2nside(npix)

    mask_j = jnp.asarray(mask, dtype=obs.dtype)
    if mask_j.ndim == 1:
        mask_j = mask_j[None, :]

    if pix_noise_std is not None and noise_latents is not None:
        raise ValueError("Specify at most one of `pix_noise_std` or `noise_latents`.")
    if pix_noise_std is not None and sigma_pix is None:
        raise ValueError("`sigma_pix` is required when `pix_noise_std` is provided.")

    noise_cov_eff = noise_cov
    if obs_weights is not None and noise_cov_eff is None and sigma_pix is not None:
        sig_arr = jnp.asarray(sigma_pix, dtype=gls.dtype)
        omega_pix = jnp.asarray(4.0 * math.pi / npix, dtype=gls.dtype)
        if sig_arr.ndim == 0:
            noise_cov_eff = jnp.ones((n_obs, lmax + 1), dtype=gls.dtype) * (omega_pix * sig_arr * sig_arr)
        elif sig_arr.ndim == 1 and sig_arr.shape[0] == n_obs:
            noise_cov_eff = (omega_pix * sig_arr * sig_arr)[:, None] * jnp.ones(
                (1, lmax + 1), dtype=gls.dtype
            )
        else:
            raise ValueError(
                "Pass `noise_cov` explicitly when `sigma_pix` is spatially varying; "
                f"got sigma_pix shape {sig_arr.shape} for n_obs={n_obs}."
            )

    has_residual = (obs_weights is None) or (noise_cov_eff is not None) or (f_cond_cap is not None)
    if has_residual and pix_noise_std is None and noise_latents is None:
        raise ValueError(
            "Provide `pix_noise_std` (with `sigma_pix`) or `noise_latents` "
            "when residual/noise covariance is non-zero."
        )

    ops = condition_hr_operators(
        gls_use,
        obs_weights=obs_weights,
        noise_cov=noise_cov_eff,
        cross_cov=cross_cov,
        obs_cov=obs_cov,
        projection=projection,
        f_cond_cap=f_cond_cap,
        lmin=lmin,
        lmax_cond=lmax_cond_eff,
        ncorr=ncorr,
        return_cond_cov=False,
    )

    a_sim = lognormal.correlate_latents(gls_use, latents, lmax=lmax, ncorr=ncorr)  # (S, nalm)
    ell, _ = sht.alm_ell_m(lmax)
    ell_j = jnp.asarray(ell)

    d_sim_alm = _project_sim_alms(a_sim, ops.projection, ell_j)
    if noise_latents is not None:
        d_sim_alm = d_sim_alm + _draw_harmonic_residual(
            ops.residual_cov, noise_latents, lmax, int(lmin), int(lmax_cond_eff), ell_j, a_sim.dtype
        )

    d_sim_map = jnp.stack(
        [sht.alm2map(d_sim_alm[m], nside, lmax=lmax, spin=0, nthreads=nthreads) for m in range(n_obs)],
        axis=0,
    )

    if pix_noise_std is not None:
        pn = jnp.asarray(pix_noise_std, dtype=d_sim_map.dtype)
        if pn.ndim == 1:
            pn = pn[None, :]
        sig = jnp.asarray(sigma_pix, dtype=d_sim_map.dtype)
        if sig.ndim == 1 and sig.shape[0] == n_obs and n_obs != npix:
            sig = sig[:, None]
        elif sig.ndim == 1 and sig.shape[0] == npix:
            sig = sig[None, :]
        d_sim_map = d_sim_map + sig * pn

    resid_map = mask_j.astype(d_sim_map.dtype) * (obs.astype(d_sim_map.dtype) - d_sim_map)
    resid_alm = jnp.stack(
        [
            sht.map2alm(resid_map[m], lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads)
            for m in range(n_obs)
        ],
        axis=0,
    ).astype(a_sim.dtype)

    return _apply_hr_gain(a_sim, ops.gain, resid_alm, ell_j)


def forward_convergence_map(
    latents: jax.Array,
    gls: jax.Array,
    variances: jax.Array,
    born_weights: jax.Array,
    nside: int,
    *,
    lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    ncorr: int | None = None,
    model: str = "lognormal",
    nthreads: int = 1,
) -> jax.Array:
    """Map explicit white-noise shell `latents` `(S, n_real)` to a Born convergence map `(npix,)`.

    `model="lognormal"` applies the lognormal shell transform before Born projection;
    `model="gaussian"` skips the exponential transform (linear Gaussian control).
    """
    if lmax is None:
        lmax = gls.shape[-1] - 1
    alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
    if model == "lognormal":
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside, lmax=lmax, shifts=shifts, nthreads=nthreads
        )
    elif model == "gaussian":
        n_shells = alms.shape[0]
        deltas = jnp.stack(
            [sht.alm2map(alms[i], nside, lmax=lmax, spin=0, nthreads=nthreads) for i in range(n_shells)],
            axis=0,
        )
    else:
        raise ValueError(f"Unknown model={model!r}; expected 'lognormal' or 'gaussian'")
    return jnp.einsum("s,sp->p", jnp.asarray(born_weights, dtype=deltas.dtype), deltas)


def masked_convergence_neg_log_posterior(
    latents: jax.Array,
    data_map: jax.Array,
    inv_var_map: jax.Array,
    gls: jax.Array,
    variances: jax.Array,
    born_weights: jax.Array,
    nside: int,
    *,
    prior_mean: jax.Array | None = None,
    pix_noise_std: jax.Array | None = None,
    lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    ncorr: int | None = None,
    model: str = "lognormal",
    nthreads: int = 1,
) -> jax.Array:
    """Negative log-posterior for MAP (`prior_mean=None, pix_noise_std=None`) or RTO.

    Evaluates:
        0.5 * sum_p (sqrt(inv_var_p) * (data_p - kappa_p) + 1_{inv_var_p > 0} * eps_p)^2
        + 0.5 * ||latents - prior_mean||^2

    where `inv_var_map` is `mask / sigma_pix^2` (zero outside the mask) and
    `pix_noise_std` is a standard-normal pixel noise perturbation `eps ~ N(0, 1)`
    for Randomize-then-Optimize (RTO) perturbed-data MAP draws.

    Warning
    -------
    With `model="lognormal"`, minimizing this objective returns either `LN-MAP`
    (which collapses unobserved variance and induces a negative outside-mask
    offset `~ -0.5 * sum_s w_s sigma_s^2`) or uncorrected `LN-RTO` (which omits
    the non-constant Jacobian determinant and biases inside-mask power and
    skewness high). Neither is a valid posterior sample; feed this function and
    its `jax.value_and_grad` into an external HMC/NUTS sampler for exact
    lognormal posterior draws, or use `model="gaussian"` (`G-RTO->LN`) or
    `condition_hr_masked_resid`.
    """
    kappa = forward_convergence_map(
        latents,
        gls,
        variances,
        born_weights,
        nside,
        lmax=lmax,
        shifts=shifts,
        ncorr=ncorr,
        model=model,
        nthreads=nthreads,
    )
    w = jnp.asarray(inv_var_map, dtype=kappa.dtype)
    active = w > 0.0
    sqrt_w = jnp.where(active, jnp.sqrt(jnp.where(active, w, 1.0)), 0.0)
    resid = sqrt_w * (jnp.asarray(data_map, dtype=kappa.dtype) - kappa)
    if pix_noise_std is not None:
        resid = resid + jnp.where(active, jnp.asarray(pix_noise_std, dtype=kappa.dtype), 0.0)
    data_term = 0.5 * jnp.sum(resid * resid)

    diff_z = latents if prior_mean is None else (latents - jnp.asarray(prior_mean, dtype=latents.dtype))
    prior_term = 0.5 * jnp.sum(diff_z * diff_z)
    return data_term + prior_term


# @sc [decision:lightcone_engine.constrained_realization_solver,label:invariant] map-rto-lognormal-not-posterior
# model='lognormal' MAP/RTO omits the lognormal Jacobian volume term; valid posterior sampling requires model='gaussian' or HMC/NUTS.
def solve_map_latents(
    data_map: jax.Array,
    inv_var_map: jax.Array,
    gls: jax.Array,
    variances: jax.Array,
    born_weights: jax.Array,
    nside: int,
    *,
    init_latents: jax.Array | None = None,
    prior_mean: jax.Array | None = None,
    pix_noise_std: jax.Array | None = None,
    lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    ncorr: int | None = None,
    model: str = "gaussian",
    maxiter: int = 80,
    gtol: float = 1e-5,
    ftol: float = 0.0,
    maxcor: int = 10,
    nthreads: int = 1,
    _vg_fn=None,
) -> tuple[jax.Array, dict]:
    """Find MAP (or RTO perturbed-data MAP) white-noise shell latents by L-BFGS-B.

    With `prior_mean=None` and `pix_noise_std=None`, returns the posterior mode
    (MAP). With `prior_mean = z_0 ~ N(0, I)` and `pix_noise_std = eps_0 ~ N(0, I)`,
    returns an RTO perturbed-data MAP draw, an exact posterior sample for the default
    `model="gaussian"`; transform it with `lognormal.gaussian_alms_to_lognormal_shells`.

    Warning
    -------
    Do **not** use `model="lognormal"` outputs (`LN-MAP` or uncorrected `LN-RTO`)
    as posterior samples:

    - `LN-MAP` (`prior_mean=None, pix_noise_std=None`) collapses small-scale and
      outside-mask variance (`~0.001x`) and induces a negative outside-mask mean
      offset `~ -0.5 * sum_s w_s sigma_s^2` that inflates outside-mask skewness.
    - Uncorrected `LN-RTO` (`model="lognormal"` with `prior_mean` / `pix_noise_std`)
      omits the non-constant Riemannian volume factor
      `sqrt(det(I + J_f(z)^T W J_f(z)))`, biasing Gaussian shell means positive
      inside the mask (`+1.6%` to `+4.3%` in small-scale power and `+9%` to `+14%`
      in skewness) and degrading low-ell cross-correlation.

    For valid constrained realizations, use `condition_hr_masked_resid` on
    homogeneous-noise masks, `solve_map_latents(..., model="gaussian")` followed
    by `lognormal.gaussian_alms_to_lognormal_shells` (`G-RTO->LN`) on
    inhomogeneous-noise or complex masks, or external HMC/NUTS consuming
    `masked_convergence_neg_log_posterior`.

    Pass a pre-compiled `_vg_fn` from `make_map_value_and_grad(...)` to amortize
    JIT compilation across an ensemble of realizations.
    """
    if model == "lognormal":
        if prior_mean is None and pix_noise_std is None:
            warnings.warn(
                "solve_map_latents(model='lognormal') without perturbations returns the "
                "LN-MAP mode, not a posterior sample: unobserved variance collapses and "
                "outside-mask convergence shifts negative by ~-0.5 * sum(w_s * sigma_s^2). "
                "Use condition_hr_masked_resid, model='gaussian' RTO (G-RTO->LN), or HMC/NUTS "
                "on masked_convergence_neg_log_posterior for posterior samples.",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                "Uncorrected LN-RTO (solve_map_latents with model='lognormal' and "
                "prior_mean/pix_noise_std) omits the lognormal Jacobian volume factor and "
                "biases power (+1.6-4.3%) and skewness (+9-14%). Do not use as posterior "
                "samples; use condition_hr_masked_resid, model='gaussian' RTO (G-RTO->LN), "
                "or HMC/NUTS on masked_convergence_neg_log_posterior.",
                UserWarning,
                stacklevel=2,
            )
    gls_j = jnp.asarray(gls)
    vars_j = jnp.asarray(variances)
    bw_j = jnp.asarray(born_weights)
    data_j = jnp.asarray(data_map)
    iv_j = jnp.asarray(inv_var_map)
    n_shells = gls_j.shape[0]
    if lmax is None:
        lmax = gls_j.shape[-1] - 1
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    shape = (n_shells, n_real)

    if init_latents is None:
        x0 = np.zeros(shape, dtype=np.float64) if prior_mean is None else np.asarray(prior_mean, dtype=np.float64).copy()
    else:
        x0 = np.asarray(init_latents, dtype=np.float64).copy()

    pm_j = None if prior_mean is None else jnp.asarray(prior_mean, dtype=gls_j.dtype)
    pn_j = None if pix_noise_std is None else jnp.asarray(pix_noise_std, dtype=gls_j.dtype)

    if _vg_fn is None:
        _vg_fn = make_map_value_and_grad(
            gls_j,
            vars_j,
            bw_j,
            nside,
            lmax=lmax,
            shifts=shifts,
            ncorr=ncorr,
            model=model,
            nthreads=nthreads,
        )

    t0 = time.perf_counter()
    pm_arg = jnp.zeros(shape, dtype=gls_j.dtype) if pm_j is None else pm_j
    pn_arg = jnp.zeros_like(iv_j) if pn_j is None else pn_j

    loss_init, grad_init = _vg_fn(jnp.asarray(x0), data_j, iv_j, pm_arg, pn_arg)
    loss_init_f = float(loss_init)
    grad_init_norm = float(jnp.linalg.norm(grad_init))

    def fun_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        val, g = _vg_fn(jnp.asarray(x_flat.reshape(shape)), data_j, iv_j, pm_arg, pn_arg)
        return float(val), np.asarray(g, dtype=np.float64).ravel()

    res = minimize(
        fun_and_grad,
        x0.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "gtol": float(gtol), "ftol": float(ftol), "maxcor": int(maxcor)},
    )
    wall_s = time.perf_counter() - t0
    latents_opt = jnp.asarray(res.x.reshape(shape), dtype=gls_j.dtype)
    info = {
        "success": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "loss_init": loss_init_f,
        "loss_final": float(res.fun),
        "grad_norm_init": grad_init_norm,
        "grad_norm_final": float(np.linalg.norm(res.jac)),
        "wall_s": float(wall_s),
    }
    return latents_opt, info


def make_map_value_and_grad(
    gls: jax.Array,
    variances: jax.Array,
    born_weights: jax.Array,
    nside: int,
    *,
    lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    ncorr: int | None = None,
    model: str = "gaussian",
    nthreads: int = 1,
):
    """Return a JIT-compiled `value_and_grad(latents, data_map, inv_var_map, prior_mean, pix_noise_std)`."""
    gls_j = jnp.asarray(gls)
    vars_j = jnp.asarray(variances)
    bw_j = jnp.asarray(born_weights)
    if lmax is None:
        lmax = gls_j.shape[-1] - 1

    def loss_fn(latents, data_map, inv_var_map, prior_mean, pix_noise_std):
        return masked_convergence_neg_log_posterior(
            latents,
            data_map,
            inv_var_map,
            gls_j,
            vars_j,
            bw_j,
            nside,
            prior_mean=prior_mean,
            pix_noise_std=pix_noise_std,
            lmax=lmax,
            shifts=shifts,
            ncorr=ncorr,
            model=model,
            nthreads=nthreads,
        )

    return jax.jit(jax.value_and_grad(loss_fn, argnums=0))
